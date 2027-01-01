#!/usr/bin/env python3
"""Milestone M1: Isolated gfx1201 ROCm/HIP hardware microbenchmark for MoE expert handoff.

Measures over 500 warm iterations (after 50 warmup iterations):
  1. SDMA `hipMemcpyAsync` H2D on a dedicated non-blocking `hipStream_t`
     (1, 4, 8, 16 x 998,400 B packed pinned host buffers -> VRAM pool).
  2. GPU Shader Zero-Copy `int4` copy kernel reading from
     `hipHostRegister(..., hipHostRegisterPortable | hipHostRegisterMapped)` +
     `hipHostGetDevicePointer` (1, 4, 8, 16 x 998,400 B -> VRAM pool) with
     exact SHA-256 + byte-for-byte verification against SDMA.
  3. `hipStreamWaitValue64` + `stg_release_sys_u64` GPU->CPU->GPU null round-trip
     (`hipStreamWaitValueGte, ~0ull` on 64-byte-strided `uint64_t` flag in mapped
     pinned memory with a spin-polling `std::thread`), reporting p50/p95/p99 us
     and whether `hipStreamWaitValue64` returns `hipSuccess` vs needing the
     `moe_flag_wait_kernel` fallback.
  4. Concurrent SDMA + Compute Kernel Overlap Ratio: ~250 us VRAM-bandwidth
     compute kernel on `compute_stream` simultaneously with 4 and 8 x 998,400 B
     `hipMemcpyAsync` on `sdma_stream`, computing
     `overlap_pct = (T_comp + T_sdma - T_both) / T_sdma * 100`.
"""
from __future__ import annotations

import argparse
import ctypes
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import shutil
import statistics
import subprocess
import sys
import tempfile
from typing import Any

REPO = Path(__file__).resolve().parents[1]
EXPERT_PAYLOAD_BYTES = 998400  # 640 KiB + 320 KiB + 15 KiB = 62,400 int4 elements
BATCH_SIZES = (1, 4, 8, 16)
OVERLAP_BATCHES = (4, 8)
DEFAULT_SO_PATH = Path(tempfile.gettempdir()) / "exl3_rdna4_moe_handoff_bench.so"

HIP_CPP_SOURCE = r"""
#include <hip/hip_runtime.h>
#include <atomic>
#include <chrono>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <thread>
#include <vector>

static constexpr size_t kExpertBytes = 998400;
static constexpr size_t kMaxBatch = 16;
static constexpr size_t kMaxBytes = kExpertBytes * kMaxBatch;
static constexpr size_t kBwFloat4Elems = (32u * 1024u * 1024u) / sizeof(float4); // 32 MiB

struct BenchState {
    int device_id = 0;
    bool initialized = false;
    hipStream_t compute_stream = nullptr;
    hipStream_t sdma_stream = nullptr;

    uint8_t* h_pinned = nullptr;
    uint8_t* d_sdma_pool = nullptr;

    uint8_t* h_zerocopy = nullptr;
    uint8_t* h_zerocopy_dev = nullptr;
    uint8_t* d_zerocopy_pool = nullptr;

    uint8_t* flag_host_raw = nullptr;
    uint8_t* flag_dev_raw = nullptr;

    float4* d_bw_src = nullptr;
    float4* d_bw_dst = nullptr;
    int bw_loops = 1;

    int wait64_probe_err = 0;
    bool wait64_supported = false;
};

static BenchState g_st;

__global__ void __launch_bounds__(256)
zerocopy_int4_copy_kernel(int4* __restrict__ dst, const int4* __restrict__ src, size_t n_int4) {
    size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    size_t stride = static_cast<size_t>(gridDim.x) * blockDim.x;
    for (size_t i = idx; i < n_int4; i += stride) {
        dst[i] = src[i];
    }
}

__global__ void stg_release_sys_u64_kernel(uint64_t* req_flag, uint64_t seq) {
    if (threadIdx.x == 0 && blockIdx.x == 0) {
        __hip_atomic_store(req_flag, seq, __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_SYSTEM);
    }
}

__global__ void moe_flag_wait_kernel(const uint64_t* ack_flag, uint64_t seq) {
    if (threadIdx.x == 0 && blockIdx.x == 0) {
        while (__hip_atomic_load(ack_flag, __ATOMIC_ACQUIRE, __HIP_MEMORY_SCOPE_SYSTEM) < seq) {
            __builtin_amdgcn_s_sleep(1);
        }
    }
}

__global__ void __launch_bounds__(256)
vram_bw_compute_kernel(float4* __restrict__ dst, const float4* __restrict__ src, size_t n, int loops) {
    size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    size_t stride = static_cast<size_t>(gridDim.x) * blockDim.x;
    for (int l = 0; l < loops; ++l) {
        for (size_t i = idx; i < n; i += stride) {
            float4 v = src[i];
            v.x = v.x * 1.0001f + 0.5f;
            v.y = v.y * 1.0001f + 0.5f;
            v.z = v.z * 1.0001f + 0.5f;
            v.w = v.w * 1.0001f + 0.5f;
            dst[i] = v;
        }
    }
}

#define HIP_CHECK(expr) do { \
    hipError_t _e = (expr); \
    if (_e != hipSuccess) return static_cast<int>(_e); \
} while (0)

extern "C" {

const char* bench_hip_err_str(int err) {
    return hipGetErrorName(static_cast<hipError_t>(err));
}

int bench_init(int device_id) {
    if (g_st.initialized) return 0;
    g_st.device_id = device_id;
    HIP_CHECK(hipSetDevice(device_id));
    HIP_CHECK(hipStreamCreateWithFlags(&g_st.compute_stream, hipStreamNonBlocking));
    HIP_CHECK(hipStreamCreateWithFlags(&g_st.sdma_stream, hipStreamNonBlocking));

    HIP_CHECK(hipHostMalloc(reinterpret_cast<void**>(&g_st.h_pinned), kMaxBytes, hipHostMallocDefault));
    HIP_CHECK(hipMalloc(reinterpret_cast<void**>(&g_st.d_sdma_pool), kMaxBytes));

    if (posix_memalign(reinterpret_cast<void**>(&g_st.h_zerocopy), 4096, kMaxBytes) != 0) {
        return -100;
    }
    HIP_CHECK(hipHostRegister(g_st.h_zerocopy, kMaxBytes, hipHostRegisterPortable | hipHostRegisterMapped));
    HIP_CHECK(hipHostGetDevicePointer(reinterpret_cast<void**>(&g_st.h_zerocopy_dev), g_st.h_zerocopy, 0));
    HIP_CHECK(hipMalloc(reinterpret_cast<void**>(&g_st.d_zerocopy_pool), kMaxBytes));

    // Deterministic pattern in both host buffers
    for (size_t i = 0; i < kMaxBytes; ++i) {
        uint8_t val = static_cast<uint8_t>((i * 131u + (i >> 8) * 17u + 0x5Au) & 0xFFu);
        g_st.h_pinned[i] = val;
        g_st.h_zerocopy[i] = val;
    }

    // 64-byte-strided uint64_t flags (req at +0, ack at +64) in mapped pinned memory
    if (posix_memalign(reinterpret_cast<void**>(&g_st.flag_host_raw), 4096, 4096) != 0) {
        return -101;
    }
    std::memset(g_st.flag_host_raw, 0, 4096);
    HIP_CHECK(hipHostRegister(g_st.flag_host_raw, 4096, hipHostRegisterPortable | hipHostRegisterMapped));
    HIP_CHECK(hipHostGetDevicePointer(reinterpret_cast<void**>(&g_st.flag_dev_raw), g_st.flag_host_raw, 0));

    HIP_CHECK(hipMalloc(reinterpret_cast<void**>(&g_st.d_bw_src), kBwFloat4Elems * sizeof(float4)));
    HIP_CHECK(hipMalloc(reinterpret_cast<void**>(&g_st.d_bw_dst), kBwFloat4Elems * sizeof(float4)));
    HIP_CHECK(hipMemset(g_st.d_bw_src, 1, kBwFloat4Elems * sizeof(float4)));
    HIP_CHECK(hipMemset(g_st.d_bw_dst, 0, kBwFloat4Elems * sizeof(float4)));

    // Probe hipStreamWaitValue64 support on this device/driver
    volatile uint64_t* ack_host = reinterpret_cast<volatile uint64_t*>(g_st.flag_host_raw + 64);
    uint64_t* ack_dev = reinterpret_cast<uint64_t*>(g_st.flag_dev_raw + 64);
    *ack_host = 1ULL;
    hipError_t probe = hipStreamWaitValue64(
        g_st.compute_stream, ack_dev, 1ULL, hipStreamWaitValueGte, ~0ULL
    );
    if (probe == hipSuccess) {
        probe = hipStreamSynchronize(g_st.compute_stream);
    }
    g_st.wait64_probe_err = static_cast<int>(probe);
    g_st.wait64_supported = (probe == hipSuccess);
    *ack_host = 0ULL;

    // Auto-tune vram_bw_compute_kernel to ~250 us
    int loops = 1;
    hipEvent_t ev0, ev1;
    HIP_CHECK(hipEventCreate(&ev0));
    HIP_CHECK(hipEventCreate(&ev1));
    const int threads = 256;
    const int blocks = 256;
    for (int attempt = 0; attempt < 8; ++attempt) {
        // Warmup
        for (int w = 0; w < 5; ++w) {
            hipLaunchKernelGGL(vram_bw_compute_kernel, dim3(blocks), dim3(threads), 0, g_st.compute_stream,
                               g_st.d_bw_dst, g_st.d_bw_src, kBwFloat4Elems, loops);
        }
        HIP_CHECK(hipStreamSynchronize(g_st.compute_stream));
        float total_ms = 0.0f;
        for (int i = 0; i < 10; ++i) {
            HIP_CHECK(hipEventRecord(ev0, g_st.compute_stream));
            hipLaunchKernelGGL(vram_bw_compute_kernel, dim3(blocks), dim3(threads), 0, g_st.compute_stream,
                               g_st.d_bw_dst, g_st.d_bw_src, kBwFloat4Elems, loops);
            HIP_CHECK(hipEventRecord(ev1, g_st.compute_stream));
            HIP_CHECK(hipEventSynchronize(ev1));
            float ms = 0.0f;
            HIP_CHECK(hipEventElapsedTime(&ms, ev0, ev1));
            total_ms += ms;
        }
        double avg_us = (total_ms / 10.0) * 1000.0;
        if (avg_us >= 200.0) {
            break;
        }
        int next_loops = static_cast<int>(loops * (250.0 / (avg_us > 1.0 ? avg_us : 1.0)));
        loops = (next_loops > loops) ? next_loops : (loops * 2);
        if (loops > 64) { loops = 64; break; }
    }
    g_st.bw_loops = loops;
    HIP_CHECK(hipEventDestroy(ev0));
    HIP_CHECK(hipEventDestroy(ev1));

    g_st.initialized = true;
    return 0;
}

int bench_get_wait64_info(int* out_supported, int* out_probe_err, int* out_bw_loops) {
    if (!g_st.initialized) return -1;
    *out_supported = g_st.wait64_supported ? 1 : 0;
    *out_probe_err = g_st.wait64_probe_err;
    *out_bw_loops = g_st.bw_loops;
    return 0;
}

int bench_sdma_h2d(int batch_size, int warmup, int iters, double* out_us) {
    if (!g_st.initialized || batch_size <= 0 || batch_size > static_cast<int>(kMaxBatch)) return -1;
    size_t nbytes = static_cast<size_t>(batch_size) * kExpertBytes;
    hipEvent_t ev0, ev1;
    HIP_CHECK(hipEventCreate(&ev0));
    HIP_CHECK(hipEventCreate(&ev1));

    for (int i = 0; i < warmup; ++i) {
        HIP_CHECK(hipMemcpyAsync(g_st.d_sdma_pool, g_st.h_pinned, nbytes, hipMemcpyHostToDevice, g_st.sdma_stream));
    }
    HIP_CHECK(hipStreamSynchronize(g_st.sdma_stream));

    for (int i = 0; i < iters; ++i) {
        HIP_CHECK(hipEventRecord(ev0, g_st.sdma_stream));
        HIP_CHECK(hipMemcpyAsync(g_st.d_sdma_pool, g_st.h_pinned, nbytes, hipMemcpyHostToDevice, g_st.sdma_stream));
        HIP_CHECK(hipEventRecord(ev1, g_st.sdma_stream));
        HIP_CHECK(hipEventSynchronize(ev1));
        float ms = 0.0f;
        HIP_CHECK(hipEventElapsedTime(&ms, ev0, ev1));
        out_us[i] = static_cast<double>(ms) * 1000.0;
    }

    HIP_CHECK(hipEventDestroy(ev0));
    HIP_CHECK(hipEventDestroy(ev1));
    return 0;
}

int bench_zerocopy_int4(int batch_size, int warmup, int iters, double* out_us) {
    if (!g_st.initialized || batch_size <= 0 || batch_size > static_cast<int>(kMaxBatch)) return -1;
    size_t nbytes = static_cast<size_t>(batch_size) * kExpertBytes;
    size_t n_int4 = nbytes / sizeof(int4);
    const int threads = 256;
    size_t blocks_sz = (n_int4 + threads - 1) / threads;
    int blocks = static_cast<int>(blocks_sz > 2048 ? 2048 : blocks_sz);

    hipEvent_t ev0, ev1;
    HIP_CHECK(hipEventCreate(&ev0));
    HIP_CHECK(hipEventCreate(&ev1));

    int4* dst = reinterpret_cast<int4*>(g_st.d_zerocopy_pool);
    const int4* src = reinterpret_cast<const int4*>(g_st.h_zerocopy_dev);

    for (int i = 0; i < warmup; ++i) {
        hipLaunchKernelGGL(zerocopy_int4_copy_kernel, dim3(blocks), dim3(threads), 0, g_st.compute_stream,
                           dst, src, n_int4);
    }
    HIP_CHECK(hipStreamSynchronize(g_st.compute_stream));

    for (int i = 0; i < iters; ++i) {
        HIP_CHECK(hipEventRecord(ev0, g_st.compute_stream));
        hipLaunchKernelGGL(zerocopy_int4_copy_kernel, dim3(blocks), dim3(threads), 0, g_st.compute_stream,
                           dst, src, n_int4);
        HIP_CHECK(hipEventRecord(ev1, g_st.compute_stream));
        HIP_CHECK(hipEventSynchronize(ev1));
        float ms = 0.0f;
        HIP_CHECK(hipEventElapsedTime(&ms, ev0, ev1));
        out_us[i] = static_cast<double>(ms) * 1000.0;
    }

    HIP_CHECK(hipEventDestroy(ev0));
    HIP_CHECK(hipEventDestroy(ev1));
    return 0;
}

int bench_readback_verify(int batch_size, uint8_t* out_sdma, uint8_t* out_zc) {
    if (!g_st.initialized || batch_size <= 0 || batch_size > static_cast<int>(kMaxBatch)) return -1;
    size_t nbytes = static_cast<size_t>(batch_size) * kExpertBytes;
    HIP_CHECK(hipMemcpy(out_sdma, g_st.d_sdma_pool, nbytes, hipMemcpyDeviceToHost));
    HIP_CHECK(hipMemcpy(out_zc, g_st.d_zerocopy_pool, nbytes, hipMemcpyDeviceToHost));
    return 0;
}

int bench_roundtrip_wait64(int warmup, int iters, double* out_us) {
    if (!g_st.initialized) return -1;
    volatile uint64_t* req_host = reinterpret_cast<volatile uint64_t*>(g_st.flag_host_raw);
    volatile uint64_t* ack_host = reinterpret_cast<volatile uint64_t*>(g_st.flag_host_raw + 64);
    uint64_t* req_dev = reinterpret_cast<uint64_t*>(g_st.flag_dev_raw);
    uint64_t* ack_dev = reinterpret_cast<uint64_t*>(g_st.flag_dev_raw + 64);

    __atomic_store_n(req_host, 0ULL, __ATOMIC_RELEASE);
    __atomic_store_n(ack_host, 0ULL, __ATOMIC_RELEASE);

    std::atomic<bool> stop{false};
    std::thread poller([&]() {
        uint64_t next_seq = 1ULL;
        while (!stop.load(std::memory_order_relaxed)) {
            uint64_t seen = __atomic_load_n(req_host, __ATOMIC_ACQUIRE);
            if (seen >= next_seq) {
                __atomic_store_n(ack_host, seen, __ATOMIC_RELEASE);
                next_seq = seen + 1ULL;
            }
        }
    });

    const int total = warmup + iters;
    for (int i = 0; i < total; ++i) {
        uint64_t seq = static_cast<uint64_t>(i + 1);
        auto t0 = std::chrono::steady_clock::now();
        hipLaunchKernelGGL(stg_release_sys_u64_kernel, dim3(1), dim3(1), 0, g_st.compute_stream,
                           req_dev, seq);
        if (g_st.wait64_supported) {
            hipError_t werr = hipStreamWaitValue64(
                g_st.compute_stream, ack_dev, seq, hipStreamWaitValueGte, ~0ULL
            );
            if (werr != hipSuccess) {
                stop.store(true, std::memory_order_relaxed);
                poller.join();
                return static_cast<int>(werr);
            }
        } else {
            hipLaunchKernelGGL(moe_flag_wait_kernel, dim3(1), dim3(1), 0, g_st.compute_stream,
                               ack_dev, seq);
        }
        hipError_t serr = hipStreamSynchronize(g_st.compute_stream);
        auto t1 = std::chrono::steady_clock::now();
        if (serr != hipSuccess) {
            stop.store(true, std::memory_order_relaxed);
            poller.join();
            return static_cast<int>(serr);
        }
        if (i >= warmup) {
            out_us[i - warmup] = std::chrono::duration<double, std::micro>(t1 - t0).count();
        }
    }

    stop.store(true, std::memory_order_relaxed);
    poller.join();
    return 0;
}

int bench_compute_only(int warmup, int iters, double* out_us) {
    if (!g_st.initialized) return -1;
    const int threads = 256;
    const int blocks = 256;
    hipEvent_t ev0, ev1;
    HIP_CHECK(hipEventCreate(&ev0));
    HIP_CHECK(hipEventCreate(&ev1));

    for (int i = 0; i < warmup; ++i) {
        hipLaunchKernelGGL(vram_bw_compute_kernel, dim3(blocks), dim3(threads), 0, g_st.compute_stream,
                           g_st.d_bw_dst, g_st.d_bw_src, kBwFloat4Elems, g_st.bw_loops);
    }
    HIP_CHECK(hipStreamSynchronize(g_st.compute_stream));

    for (int i = 0; i < iters; ++i) {
        HIP_CHECK(hipEventRecord(ev0, g_st.compute_stream));
        hipLaunchKernelGGL(vram_bw_compute_kernel, dim3(blocks), dim3(threads), 0, g_st.compute_stream,
                           g_st.d_bw_dst, g_st.d_bw_src, kBwFloat4Elems, g_st.bw_loops);
        HIP_CHECK(hipEventRecord(ev1, g_st.compute_stream));
        HIP_CHECK(hipEventSynchronize(ev1));
        float ms = 0.0f;
        HIP_CHECK(hipEventElapsedTime(&ms, ev0, ev1));
        out_us[i] = static_cast<double>(ms) * 1000.0;
    }

    HIP_CHECK(hipEventDestroy(ev0));
    HIP_CHECK(hipEventDestroy(ev1));
    return 0;
}

int bench_concurrent_overlap(int batch_size, int warmup, int iters, double* out_both_us) {
    if (!g_st.initialized || batch_size <= 0 || batch_size > static_cast<int>(kMaxBatch)) return -1;
    size_t nbytes = static_cast<size_t>(batch_size) * kExpertBytes;
    const int threads = 256;
    const int blocks = 256;

    hipEvent_t ev_start, ev_sdma_done, ev_end;
    HIP_CHECK(hipEventCreate(&ev_start));
    HIP_CHECK(hipEventCreate(&ev_sdma_done));
    HIP_CHECK(hipEventCreate(&ev_end));

    for (int i = 0; i < warmup; ++i) {
        HIP_CHECK(hipEventRecord(ev_start, g_st.compute_stream));
        HIP_CHECK(hipStreamWaitEvent(g_st.sdma_stream, ev_start, 0));
        hipLaunchKernelGGL(vram_bw_compute_kernel, dim3(blocks), dim3(threads), 0, g_st.compute_stream,
                           g_st.d_bw_dst, g_st.d_bw_src, kBwFloat4Elems, g_st.bw_loops);
        HIP_CHECK(hipMemcpyAsync(g_st.d_sdma_pool, g_st.h_pinned, nbytes, hipMemcpyHostToDevice, g_st.sdma_stream));
        HIP_CHECK(hipEventRecord(ev_sdma_done, g_st.sdma_stream));
        HIP_CHECK(hipStreamWaitEvent(g_st.compute_stream, ev_sdma_done, 0));
        HIP_CHECK(hipEventRecord(ev_end, g_st.compute_stream));
        HIP_CHECK(hipEventSynchronize(ev_end));
    }

    for (int i = 0; i < iters; ++i) {
        HIP_CHECK(hipEventRecord(ev_start, g_st.compute_stream));
        HIP_CHECK(hipStreamWaitEvent(g_st.sdma_stream, ev_start, 0));
        hipLaunchKernelGGL(vram_bw_compute_kernel, dim3(blocks), dim3(threads), 0, g_st.compute_stream,
                           g_st.d_bw_dst, g_st.d_bw_src, kBwFloat4Elems, g_st.bw_loops);
        HIP_CHECK(hipMemcpyAsync(g_st.d_sdma_pool, g_st.h_pinned, nbytes, hipMemcpyHostToDevice, g_st.sdma_stream));
        HIP_CHECK(hipEventRecord(ev_sdma_done, g_st.sdma_stream));
        HIP_CHECK(hipStreamWaitEvent(g_st.compute_stream, ev_sdma_done, 0));
        HIP_CHECK(hipEventRecord(ev_end, g_st.compute_stream));
        HIP_CHECK(hipEventSynchronize(ev_end));
        float ms = 0.0f;
        HIP_CHECK(hipEventElapsedTime(&ms, ev_start, ev_end));
        out_both_us[i] = static_cast<double>(ms) * 1000.0;
    }

    HIP_CHECK(hipEventDestroy(ev_start));
    HIP_CHECK(hipEventDestroy(ev_sdma_done));
    HIP_CHECK(hipEventDestroy(ev_end));
    return 0;
}

void bench_cleanup() {
    if (!g_st.initialized) return;
    if (g_st.d_bw_src) hipFree(g_st.d_bw_src);
    if (g_st.d_bw_dst) hipFree(g_st.d_bw_dst);
    if (g_st.flag_host_raw) {
        hipHostUnregister(g_st.flag_host_raw);
        std::free(g_st.flag_host_raw);
    }
    if (g_st.d_zerocopy_pool) hipFree(g_st.d_zerocopy_pool);
    if (g_st.h_zerocopy) {
        hipHostUnregister(g_st.h_zerocopy);
        std::free(g_st.h_zerocopy);
    }
    if (g_st.d_sdma_pool) hipFree(g_st.d_sdma_pool);
    if (g_st.h_pinned) hipHostFree(g_st.h_pinned);
    if (g_st.sdma_stream) hipStreamDestroy(g_st.sdma_stream);
    if (g_st.compute_stream) hipStreamDestroy(g_st.compute_stream);
    g_st = BenchState{};
}

} // extern "C"
"""


def _percentile(values: list[float], pct: float) -> float:
    if not values:
        return 0.0
    ordered = sorted(values)
    idx = min(len(ordered) - 1, max(0, int(round((pct / 100.0) * (len(ordered) - 1)))))
    return ordered[idx]


def _find_hipcc() -> tuple[Path, dict[str, str]]:
    """Auto-discover hipcc via ROCm SDK packages, /opt/rocm, or PATH."""
    env = os.environ.copy()

    # 1. Check _rocm_sdk_devel (preferred: includes libamdhip64.so symlink + headers) then _rocm_sdk_core
    for pkg_name in ("_rocm_sdk_devel", "_rocm_sdk_core"):
        spec = importlib.util.find_spec(pkg_name)
        if spec is None:
            continue
        # Try spec.origin (single-file package)
        if spec.origin:
            candidate = Path(spec.origin).parent / "bin" / "hipcc"
            if candidate.is_file():
                sdk_root = candidate.parents[1]
                env["ROCM_PATH"] = str(sdk_root)
                env["HIP_PATH"] = str(sdk_root)
                return candidate, env
        # Try submodule_search_locations (namespace/package dirs)
        if spec.submodule_search_locations:
            for loc in spec.submodule_search_locations:
                candidate = Path(loc) / "bin" / "hipcc"
                if candidate.is_file():
                    sdk_root = candidate.parents[1]
                    env["ROCM_PATH"] = str(sdk_root)
                    env["HIP_PATH"] = str(sdk_root)
                    return candidate, env

    # 1b. Fallback: glob python site-packages for the package
    for pkg_name in ("_rocm_sdk_devel", "_rocm_sdk_core"):
        for candidate in sorted(
            Path(sys.prefix).glob(f"lib/python*/site-packages/{pkg_name}/bin/hipcc")
        ):
            sdk_root = candidate.parents[1]
            env["ROCM_PATH"] = str(sdk_root)
            env["HIP_PATH"] = str(sdk_root)
            return candidate, env

    # 2. Check /opt/rocm/bin/hipcc
    opt_hipcc = Path("/opt/rocm/bin/hipcc")
    if opt_hipcc.is_file():
        return opt_hipcc, env

    # 3. Fall back to PATH
    which_hipcc = shutil.which("hipcc")
    if which_hipcc:
        return Path(which_hipcc), env

    raise RuntimeError(
        "Could not locate hipcc via _rocm_sdk_devel/_rocm_sdk_core packages, "
        "/opt/rocm/bin, or PATH"
    )


def _compile_or_load_so(so_path: Path, arch: str = "gfx1201") -> ctypes.CDLL:
    so_path.parent.mkdir(parents=True, exist_ok=True)
    src_path = so_path.with_suffix(".hip")
    hash_path = so_path.with_suffix(".sha256")
    src_hash = hashlib.sha256(f"{arch}\n{HIP_CPP_SOURCE}".encode("utf-8")).hexdigest()

    needs_build = not so_path.is_file() or not hash_path.is_file()
    if not needs_build:
        needs_build = hash_path.read_text(encoding="utf-8").strip() != src_hash

    if needs_build:
        hipcc_bin, env = _find_hipcc()
        src_path.write_text(HIP_CPP_SOURCE, encoding="utf-8")
        rocm_root = Path(env.get("ROCM_PATH", str(hipcc_bin.parents[1])))
        bitcode_dir = rocm_root / "lib/llvm/amdgcn/bitcode"
        lib_dir = rocm_root / "lib"
        cmd = [
            str(hipcc_bin),
            f"--offload-arch={arch}",
            f"--rocm-path={rocm_root}",
        ]
        if bitcode_dir.is_dir():
            cmd.append(f"--rocm-device-lib-path={bitcode_dir}")
        cmd.extend(
            [
                "-O3",
                "-shared",
                "-fPIC",
                str(src_path),
                f"-L{lib_dir}",
                f"-Wl,-rpath,{lib_dir}",
                "-lamdhip64",
                "-o",
                str(so_path),
            ]
        )
        res = subprocess.run(cmd, env=env, capture_output=True, text=True)
        if res.returncode != 0:
            raise RuntimeError(
                f"hipcc compilation failed ({res.returncode}):\nSTDOUT:\n{res.stdout}\nSTDERR:\n{res.stderr}"
            )
        hash_path.write_text(src_hash, encoding="utf-8")

    lib = ctypes.CDLL(str(so_path))
    lib.bench_hip_err_str.argtypes = [ctypes.c_int]
    lib.bench_hip_err_str.restype = ctypes.c_char_p
    lib.bench_init.argtypes = [ctypes.c_int]
    lib.bench_init.restype = ctypes.c_int
    lib.bench_get_wait64_info.argtypes = [
        ctypes.POINTER(ctypes.c_int),
        ctypes.POINTER(ctypes.c_int),
        ctypes.POINTER(ctypes.c_int),
    ]
    lib.bench_get_wait64_info.restype = ctypes.c_int
    lib.bench_sdma_h2d.argtypes = [
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_int,
        ctypes.POINTER(ctypes.c_double),
    ]
    lib.bench_sdma_h2d.restype = ctypes.c_int
    lib.bench_zerocopy_int4.argtypes = [
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_int,
        ctypes.POINTER(ctypes.c_double),
    ]
    lib.bench_zerocopy_int4.restype = ctypes.c_int
    lib.bench_readback_verify.argtypes = [
        ctypes.c_int,
        ctypes.POINTER(ctypes.c_uint8),
        ctypes.POINTER(ctypes.c_uint8),
    ]
    lib.bench_readback_verify.restype = ctypes.c_int
    lib.bench_roundtrip_wait64.argtypes = [
        ctypes.c_int,
        ctypes.c_int,
        ctypes.POINTER(ctypes.c_double),
    ]
    lib.bench_roundtrip_wait64.restype = ctypes.c_int
    lib.bench_compute_only.argtypes = [
        ctypes.c_int,
        ctypes.c_int,
        ctypes.POINTER(ctypes.c_double),
    ]
    lib.bench_compute_only.restype = ctypes.c_int
    lib.bench_concurrent_overlap.argtypes = [
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_int,
        ctypes.POINTER(ctypes.c_double),
    ]
    lib.bench_concurrent_overlap.restype = ctypes.c_int
    lib.bench_cleanup.argtypes = []
    lib.bench_cleanup.restype = None
    return lib


def _check_rc(lib: ctypes.CDLL, rc: int, label: str) -> None:
    if rc != 0:
        err_name = lib.bench_hip_err_str(rc).decode("utf-8", errors="replace") if rc > 0 else str(rc)
        raise RuntimeError(f"{label} failed with code {rc} ({err_name})")


def run_microbenchmark(
    iters: int = 500,
    warmup: int = 50,
    arch: str = "gfx1201",
    so_path: Path = DEFAULT_SO_PATH,
    device_id: int = 0,
    out_json: Path | None = None,
) -> dict[str, Any]:
    import torch

    if not torch.cuda.is_available():
        raise RuntimeError("ROCm/HIP GPU device not available in PyTorch")

    device_name = torch.cuda.get_device_name(device_id)
    lib = _compile_or_load_so(so_path, arch=arch)
    _check_rc(lib, lib.bench_init(device_id), "bench_init")

    try:
        supported_c = ctypes.c_int()
        probe_err_c = ctypes.c_int()
        bw_loops_c = ctypes.c_int()
        _check_rc(
            lib,
            lib.bench_get_wait64_info(
                ctypes.byref(supported_c), ctypes.byref(probe_err_c), ctypes.byref(bw_loops_c)
            ),
            "bench_get_wait64_info",
        )
        wait64_supported = bool(supported_c.value)
        wait64_probe_err = int(probe_err_c.value)
        wait64_probe_name = lib.bench_hip_err_str(wait64_probe_err).decode("utf-8", errors="replace")

        buf_t = ctypes.c_double * iters
        samples = buf_t()

        # 1. SDMA hipMemcpyAsync H2D
        sdma_results: list[dict[str, Any]] = []
        sdma_med_by_batch: dict[int, float] = {}
        for batch in BATCH_SIZES:
            _check_rc(lib, lib.bench_sdma_h2d(batch, warmup, iters, samples), f"bench_sdma_h2d({batch})")
            vals = [samples[i] for i in range(iters)]
            med_us = statistics.median(vals)
            nbytes = batch * EXPERT_PAYLOAD_BYTES
            gbps = (nbytes / (med_us * 1e-6)) / 1e9 if med_us > 0 else 0.0
            sdma_med_by_batch[batch] = med_us
            sdma_results.append(
                {
                    "batch_size": batch,
                    "payload_bytes": nbytes,
                    "median_us": round(med_us, 3),
                    "p95_us": round(_percentile(vals, 95.0), 3),
                    "gbps": round(gbps, 3),
                }
            )

        # 2. GPU Shader Zero-Copy int4 Copy Kernel + SHA-256 / byte-for-byte match vs SDMA
        zerocopy_results: list[dict[str, Any]] = []
        zerocopy_med_by_batch: dict[int, float] = {}
        for batch in BATCH_SIZES:
            _check_rc(
                lib, lib.bench_zerocopy_int4(batch, warmup, iters, samples), f"bench_zerocopy_int4({batch})"
            )
            vals = [samples[i] for i in range(iters)]
            med_us = statistics.median(vals)
            nbytes = batch * EXPERT_PAYLOAD_BYTES
            gbps = (nbytes / (med_us * 1e-6)) / 1e9 if med_us > 0 else 0.0
            zerocopy_med_by_batch[batch] = med_us

            rb_sdma = (ctypes.c_uint8 * nbytes)()
            rb_zc = (ctypes.c_uint8 * nbytes)()
            _check_rc(lib, lib.bench_readback_verify(batch, rb_sdma, rb_zc), f"bench_readback_verify({batch})")
            b_sdma = bytes(rb_sdma)
            b_zc = bytes(rb_zc)
            sha_sdma = hashlib.sha256(b_sdma).hexdigest()
            sha_zc = hashlib.sha256(b_zc).hexdigest()
            byte_match = b_sdma == b_zc

            zerocopy_results.append(
                {
                    "batch_size": batch,
                    "payload_bytes": nbytes,
                    "median_us": round(med_us, 3),
                    "p95_us": round(_percentile(vals, 95.0), 3),
                    "gbps": round(gbps, 3),
                    "sha256_match": sha_sdma == sha_zc,
                    "byte_match": byte_match,
                    "sha256": sha_zc,
                }
            )

        # 3. hipStreamWaitValue64 + stg_release_sys_u64 GPU->CPU->GPU Null Round-Trip
        _check_rc(lib, lib.bench_roundtrip_wait64(warmup, iters, samples), "bench_roundtrip_wait64")
        rt_vals = [samples[i] for i in range(iters)]
        roundtrip_result = {
            "hipStreamWaitValue64_supported": wait64_supported,
            "hipStreamWaitValue64_status": wait64_probe_name,
            "hipStreamWaitValue64_err_code": wait64_probe_err,
            "needs_kernel_fallback": not wait64_supported,
            "fallback_kernel": "moe_flag_wait_kernel" if not wait64_supported else None,
            "p50_us": round(_percentile(rt_vals, 50.0), 3),
            "p95_us": round(_percentile(rt_vals, 95.0), 3),
            "p99_us": round(_percentile(rt_vals, 99.0), 3),
        }

        # 4. Concurrent SDMA + Compute Kernel Overlap Ratio
        _check_rc(lib, lib.bench_compute_only(warmup, iters, samples), "bench_compute_only")
        t_comp_us = statistics.median([samples[i] for i in range(iters)])
        overlap_results: list[dict[str, Any]] = []
        for batch in OVERLAP_BATCHES:
            _check_rc(
                lib, lib.bench_concurrent_overlap(batch, warmup, iters, samples), f"bench_concurrent_overlap({batch})"
            )
            t_both_us = statistics.median([samples[i] for i in range(iters)])
            t_sdma_us = sdma_med_by_batch[batch]
            overlap_pct = ((t_comp_us + t_sdma_us - t_both_us) / t_sdma_us) * 100.0 if t_sdma_us > 0 else 0.0
            overlap_results.append(
                {
                    "batch_size": batch,
                    "payload_bytes": batch * EXPERT_PAYLOAD_BYTES,
                    "bw_loops": int(bw_loops_c.value),
                    "t_comp_us": round(t_comp_us, 3),
                    "t_sdma_us": round(t_sdma_us, 3),
                    "t_both_us": round(t_both_us, 3),
                    "overlap_pct": round(overlap_pct, 2),
                }
            )

        # Recommendation: Path 3A (SDMA + stream wait) vs Path 3B (GPU shader zero-copy)
        sdma_8 = next(r for r in sdma_results if r["batch_size"] == 8)
        zc_8 = next(r for r in zerocopy_results if r["batch_size"] == 8)
        ov_8 = next(r for r in overlap_results if r["batch_size"] == 8)

        if ov_8["overlap_pct"] >= 50.0 and sdma_8["gbps"] >= zc_8["gbps"] * 0.85:
            path_rec = "Path 3A"
            rec_reason = (
                f"SDMA achieves {sdma_8['gbps']:.2f} GB/s with {ov_8['overlap_pct']:.1f}% compute overlap "
                f"at batch=8 (vs Zero-Copy {zc_8['gbps']:.2f} GB/s), preserving CU bandwidth for decode/prefill."
            )
        elif zc_8["gbps"] > sdma_8["gbps"] * 1.15 and ov_8["overlap_pct"] < 50.0:
            path_rec = "Path 3B"
            rec_reason = (
                f"GPU Shader Zero-Copy int4 reaches {zc_8['gbps']:.2f} GB/s vs SDMA {sdma_8['gbps']:.2f} GB/s "
                f"while SDMA overlap is only {ov_8['overlap_pct']:.1f}%."
            )
        else:
            path_rec = "Path 3A"
            rec_reason = (
                f"SDMA ({sdma_8['gbps']:.2f} GB/s, overlap {ov_8['overlap_pct']:.1f}%) avoids shader CU contention "
                f"compared to Zero-Copy ({zc_8['gbps']:.2f} GB/s)."
            )

        report = {
            "device": device_name,
            "arch": arch,
            "expert_payload_bytes": EXPERT_PAYLOAD_BYTES,
            "warmup": warmup,
            "iters": iters,
            "sdma_h2d": sdma_results,
            "zerocopy_int4": zerocopy_results,
            "gpu_cpu_gpu_roundtrip": roundtrip_result,
            "concurrent_overlap": overlap_results,
            "recommendation": {
                "recommended_path": path_rec,
                "reason": rec_reason,
                "wait64_mode": "native_hipStreamWaitValue64" if wait64_supported else "moe_flag_wait_kernel_fallback",
            },
        }

        if out_json is not None:
            out_json.parent.mkdir(parents=True, exist_ok=True)
            out_json.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")

        _print_summary(report)
        return report
    finally:
        lib.bench_cleanup()


def _print_summary(report: dict[str, Any]) -> None:
    print(f"\n=== M1 ROCm MoE Handoff Microbenchmark ({report['device']}, {report['arch']}) ===")
    print(f"iters={report['iters']} warmup={report['warmup']} expert_bytes={report['expert_payload_bytes']}")

    print("\n1. SDMA hipMemcpyAsync H2D vs 2. GPU Shader Zero-Copy int4:")
    print(f"{'Batch':>6} {'Bytes':>10} {'SDMA us':>10} {'SDMA GB/s':>10} {'ZC us':>10} {'ZC GB/s':>10} {'ExactMatch':>11}")
    print("-" * 74)
    for s, z in zip(report["sdma_h2d"], report["zerocopy_int4"]):
        match_str = "PASS" if (z["sha256_match"] and z["byte_match"]) else "FAIL"
        print(
            f"{s['batch_size']:>6} {s['payload_bytes']:>10} {s['median_us']:>10.2f} {s['gbps']:>10.3f} "
            f"{z['median_us']:>10.2f} {z['gbps']:>10.3f} {match_str:>11}"
        )

    rt = report["gpu_cpu_gpu_roundtrip"]
    print("\n3. GPU->CPU->GPU Null Round-Trip (stg_release_sys_u64 + wait):")
    print(
        f"  hipStreamWaitValue64={rt['hipStreamWaitValue64_status']} "
        f"(supported={rt['hipStreamWaitValue64_supported']}, fallback={rt['fallback_kernel']})"
    )
    print(f"  p50={rt['p50_us']:.2f} us | p95={rt['p95_us']:.2f} us | p99={rt['p99_us']:.2f} us")

    print("\n4. Concurrent SDMA + VRAM-Bandwidth Compute Overlap:")
    print(f"{'Batch':>6} {'T_comp us':>11} {'T_sdma us':>11} {'T_both us':>11} {'Overlap %':>11}")
    print("-" * 55)
    for o in report["concurrent_overlap"]:
        print(
            f"{o['batch_size']:>6} {o['t_comp_us']:>11.2f} {o['t_sdma_us']:>11.2f} "
            f"{o['t_both_us']:>11.2f} {o['overlap_pct']:>10.2f}%"
        )

    rec = report["recommendation"]
    print(f"\nRecommendation: {rec['recommended_path']} ({rec['wait64_mode']})")
    print(f"  {rec['reason']}")
    print("\nJSON:")
    print(json.dumps(report))


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    ap = argparse.ArgumentParser(description="Milestone M1: gfx1201 ROCm MoE handoff microbenchmark")
    ap.add_argument("--iters", type=int, default=500)
    ap.add_argument("--warmup", type=int, default=50)
    ap.add_argument("--arch", default="gfx1201")
    ap.add_argument("--so-path", type=Path, default=DEFAULT_SO_PATH)
    ap.add_argument("--device", type=int, default=0)
    ap.add_argument("--out-json", type=Path, default=None)
    return ap.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    run_microbenchmark(
        iters=args.iters,
        warmup=args.warmup,
        arch=args.arch,
        so_path=args.so_path,
        device_id=args.device,
        out_json=args.out_json,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
