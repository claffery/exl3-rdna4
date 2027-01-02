"""Standalone batch-adaptive speculative decoding and engine batching presets.

Reusable engine controller that works directly with any ExLlamaV3 Generator exposing `draft_max_rows`.
"""
from __future__ import annotations

from dataclasses import dataclass
import os
from pathlib import Path
import subprocess
import sys
from typing import Any


@dataclass(frozen=True)
class EngineProfile:
    """Validated single-GPU RX 9070 XT (16 GiB VRAM) engine configuration preset."""

    name: str
    description: str
    ctx: int
    kv_bits: int
    mtp_depth: int
    max_batch: int
    draft_max_rows: int
    sparse_head: int
    chunk_size: int
    shared_chunk_size: int
    prefill_cooldown: int
    cpu_cache_mib: int
    state_cache_mib: int
    checkpoint_interval: int
    moe_fused_rows: int
    qsa_compact_raw_k: bool = True
    qsa_shared_single_seq: bool = True
    gdn_single_fence: bool = True
    moe_offload_policy: str = "none"
    moe_offload_budget_gib: float = 0.0
    moe_offload_pool_slots: int | None = None
    moe_offload_per_layer_reserved: int = 0
    spec_disable_at_batch: int = 0
    max_agent_slots: int = 12

    def env_overrides(self, backend: str = "auto") -> dict[str, str]:
        """Return recommended ExLlamaV3 RDNA 4 environment variables for this profile."""
        env = {
            "EXL3_ROCM_GDN_FUSE_OP3": "1",
            "EXL3_QSA_COMPACT_RAW_K": "1" if self.qsa_compact_raw_k else "0",
            "EXL3_QSA_SHARED_SINGLE_SEQ": "1" if self.qsa_shared_single_seq else "0",
            "EXL3_MOE_FUSED_ROWS": str(self.moe_fused_rows),
            "EXL3_MOE_OFFLOAD": "1" if self.moe_offload_policy not in ("", "none", "resident", "off") else "0",
            "EXL3_MOE_CPP_RESIDENCY": "1",
            "EXL3_MOE_PREFILL_ISOLATE": "1",
            "EXL3_MOE_SPLIT_OVERLAP": "1",
            "EXL3_GDN_ASYNC_FENCE": "1" if self.gdn_single_fence else "0",
        }
        rocm_only_keys = {
            "EXL3_ROCM_FUSED_SHGATE": "1",
            "EXL3_ROCM_GR_FOLD": "1",
            "EXL3_ROCM_FUSED_SHMLP": "1",
            "EXL3_ROCM_DECODE_MAX_BSZ": "16" if self.draft_max_rows > 8 or self.max_batch >= 4 else "8",
            "EXL3_ROCM_MOE_CONC_PROBE": "1",
        }
        if backend != "cuda":
            env.update(rocm_only_keys)
        return env


PROFILES: dict[str, EngineProfile] = {
    "balanced": EngineProfile(
        name="balanced",
        description="4-stream resident Q4 KV profile (49K shared pool, max prefill & decode speed)",
        ctx=49152,
        kv_bits=4,
        mtp_depth=4,
        max_batch=4,
        draft_max_rows=16,
        sparse_head=8192,
        chunk_size=1024,
        shared_chunk_size=256,
        prefill_cooldown=1,
        cpu_cache_mib=4096,
        state_cache_mib=1536,
        checkpoint_interval=16384,
        moe_fused_rows=512,
        max_agent_slots=12,
    ),
    "swarm6": EngineProfile(
        name="swarm6",
        description="6-stream 448K Q2 KV profile using zero-sync C++/HIP hybrid_pin_lru MoE offload, split hit/miss overlap, and per-layer cache reservations",
        ctx=458752,
        kv_bits=2,
        mtp_depth=4,
        max_batch=6,
        draft_max_rows=16,
        sparse_head=8192,
        chunk_size=1024,
        shared_chunk_size=1024,
        prefill_cooldown=6,
        cpu_cache_mib=3072,
        state_cache_mib=2048,
        checkpoint_interval=32768,
        moe_fused_rows=512,
        moe_offload_policy="hybrid_pin_lru",
        moe_offload_budget_gib=6.75,
        moe_offload_pool_slots=1536,
        moe_offload_per_layer_reserved=34,
        spec_disable_at_batch=0,
        max_agent_slots=12,
    ),
    "long": EngineProfile(
        name="long",
        description="2-stream resident 128K Q4 KV profile",
        ctx=131072,
        kv_bits=4,
        mtp_depth=4,
        max_batch=2,
        draft_max_rows=8,
        sparse_head=8192,
        chunk_size=1024,
        shared_chunk_size=256,
        prefill_cooldown=1,
        cpu_cache_mib=4096,
        state_cache_mib=1536,
        checkpoint_interval=32768,
        moe_fused_rows=512,
        max_agent_slots=4,
    ),
    "max-context": EngineProfile(
        name="max-context",
        description="Single-stream resident 256K Q2 KV profile",
        ctx=262144,
        kv_bits=2,
        mtp_depth=4,
        max_batch=1,
        draft_max_rows=8,
        sparse_head=8192,
        chunk_size=512,
        shared_chunk_size=256,
        prefill_cooldown=1,
        cpu_cache_mib=4096,
        state_cache_mib=2048,
        checkpoint_interval=32768,
        moe_fused_rows=512,
        max_agent_slots=2,
    ),
    "rtx4070ti-12g": EngineProfile(
        name="rtx4070ti-12g",
        description="NVIDIA RTX 4070 Ti 12 GiB (sm_89) profile with zero-sync MoE expert offloading (32K Q4 KV)",
        ctx=32768,
        kv_bits=4,
        mtp_depth=4,
        max_batch=2,
        draft_max_rows=8,
        sparse_head=8192,
        chunk_size=1024,
        shared_chunk_size=256,
        prefill_cooldown=1,
        cpu_cache_mib=4096,
        state_cache_mib=1024,
        checkpoint_interval=16384,
        moe_fused_rows=512,
        qsa_compact_raw_k=True,
        qsa_shared_single_seq=True,
        gdn_single_fence=True,
        moe_offload_policy="hybrid_pin_lru",
        moe_offload_budget_gib=5.5,
        moe_offload_pool_slots=1024,
        moe_offload_per_layer_reserved=20,
        spec_disable_at_batch=0,
        max_agent_slots=6,
    ),
    "oversized-80b-16g": EngineProfile(
        name="oversized-80b-16g",
        description="Experimental 16 GiB VRAM recipe for ~80B-class MoE (aggressive offload + striped SDMA + 32K Q2 KV)",
        ctx=32768,
        kv_bits=2,
        mtp_depth=2,
        max_batch=1,
        draft_max_rows=4,
        sparse_head=4096,
        chunk_size=512,
        shared_chunk_size=256,
        prefill_cooldown=4,
        cpu_cache_mib=4096,
        state_cache_mib=1024,
        checkpoint_interval=16384,
        moe_fused_rows=256,
        qsa_compact_raw_k=True,
        qsa_shared_single_seq=True,
        gdn_single_fence=True,
        moe_offload_policy="hybrid_pin_lru",
        moe_offload_budget_gib=9.5,
        moe_offload_pool_slots=256,
        moe_offload_per_layer_reserved=64,
        spec_disable_at_batch=2,
        max_agent_slots=2,
    ),
    "qwen4-highbpw-16g": EngineProfile(
        name="qwen4-highbpw-16g",
        description="Experimental 16 GiB VRAM recipe for 3.5-4.0 bpw Qwen4-35B-A3B with dynamic MoE offload + 128K Q2 KV",
        ctx=131072,
        kv_bits=2,
        mtp_depth=4,
        max_batch=2,
        draft_max_rows=8,
        sparse_head=8192,
        chunk_size=1024,
        shared_chunk_size=512,
        prefill_cooldown=2,
        cpu_cache_mib=4096,
        state_cache_mib=1536,
        checkpoint_interval=32768,
        moe_fused_rows=512,
        qsa_compact_raw_k=True,
        qsa_shared_single_seq=True,
        gdn_single_fence=True,
        moe_offload_policy="hybrid_pin_lru",
        moe_offload_budget_gib=9.0,
        moe_offload_pool_slots=768,
        moe_offload_per_layer_reserved=96,
        spec_disable_at_batch=0,
        max_agent_slots=4,
    ),
}


class AdaptiveSpeculativeController:
    """Dynamically adjusts ExLlamaV3 `generator.draft_max_rows` by active batch size.

    Empirical findings on RDNA 4 (RX 9070 XT, Qwen4-35B-A3B EXL3 with MTP4):
    - At 1-2 active streams, capping `draft_max_rows=8` (d=3 for 2 streams) avoids
      crossing the 8-row decode kernel boundary while preserving high acceptance.
    - At 3+ active streams, lifting `draft_max_rows=16` (using Patch 0003's R=16
      decode path) maximizes aggregate multi-stream throughput.
    - To cleanly disable speculative drafting above a batch threshold, `draft_max_rows`
      must be set to `1` (NOT `0`, because upstream `Generator.row_limited()` treats
      `0` as "disable the row ceiling").
    """

    def __init__(
        self,
        generator: Any,
        *,
        base_draft_max_rows: int | None = None,
        adaptive: bool | None = None,
        low_concurrency_cap: int = 8,
        low_concurrency_max_jobs: int = 2,
        spec_disable_at_batch: int = 0,
        per_stream_controller: Any = None,
        enable_per_stream: bool | None = None,
    ) -> None:
        self.generator = generator
        if base_draft_max_rows is None:
            base_draft_max_rows = int(getattr(generator, "draft_max_rows", 0) or 0)
        self.base_draft_max_rows = max(0, int(base_draft_max_rows))
        if adaptive is None:
            adaptive = os.environ.get("EXL3_ADAPTIVE_DRAFT_ROWS", "1") != "0"
        self.adaptive = bool(adaptive)
        self.low_concurrency_cap = max(1, int(low_concurrency_cap))
        self.low_concurrency_max_jobs = max(1, int(low_concurrency_max_jobs))
        self.spec_disable_at_batch = max(0, int(spec_disable_at_batch))
        if per_stream_controller is not None:
            self.per_stream_controller = per_stream_controller
        elif enable_per_stream is True:
            from .hybrid_spec import PerStreamSpecController

            self.per_stream_controller = PerStreamSpecController()
        elif enable_per_stream is None:
            from .hybrid_spec import (
                PerStreamSpecController,
                adaptive_per_stream_depth_enabled,
            )

            self.per_stream_controller = (
                PerStreamSpecController()
                if adaptive_per_stream_depth_enabled()
                else None
            )
        else:
            self.per_stream_controller = None

    def target_draft_max_rows(
        self,
        active_jobs: int,
        active_job_ids: list[Any] | tuple[Any, ...] | None = None,
    ) -> int:
        jobs = max(0, int(active_jobs))
        if self.spec_disable_at_batch > 0 and jobs >= self.spec_disable_at_batch:
            # In ExLlamaV3 Generator.row_limited(), draft_max_rows=0 disables the
            # ceiling; draft_max_rows=1 forces floor(1/rows)-1 = 0 (disables drafting).
            return 1
        if self.per_stream_controller is not None and active_job_ids is not None:
            return int(
                self.per_stream_controller.batch_draft_max_rows(
                    active_job_ids,
                    base_draft_max_rows=self.base_draft_max_rows,
                    low_concurrency_cap=self.low_concurrency_cap,
                )
            )
        if self.adaptive and self.base_draft_max_rows > self.low_concurrency_cap:
            if jobs <= self.low_concurrency_max_jobs:
                return self.low_concurrency_cap
        return self.base_draft_max_rows

    def update(
        self,
        active_jobs: int,
        active_job_ids: list[Any] | tuple[Any, ...] | None = None,
    ) -> int | None:
        """Apply the target `draft_max_rows` to `self.generator` if supported."""
        if not hasattr(self.generator, "draft_max_rows"):
            return None
        target = self.target_draft_max_rows(active_jobs, active_job_ids=active_job_ids)
        if getattr(self.generator, "draft_max_rows", None) != target:
            self.generator.draft_max_rows = target
        return target

    def telemetry(self) -> dict[str, Any]:
        """Return speculative controller telemetry snapshot."""
        return {
            "adaptive": self.adaptive,
            "base_draft_max_rows": self.base_draft_max_rows,
            "low_concurrency_cap": self.low_concurrency_cap,
            "low_concurrency_max_jobs": self.low_concurrency_max_jobs,
            "spec_disable_at_batch": self.spec_disable_at_batch,
            "per_stream_enabled": self.per_stream_controller is not None,
            "per_stream": (
                self.per_stream_controller.telemetry()
                if self.per_stream_controller is not None
                else None
            ),
        }


def read_amd_gpu_memory_mib(sysfs_device: Path | str | None = None) -> dict[str, float]:
    """Read Linux AMDGPU VRAM and GTT telemetry from sysfs when available."""
    base = Path(sysfs_device or os.environ.get("EXL3_AMDGPU_SYSFS", "/sys/class/drm/renderD128/device"))
    mib = float(1 << 20)
    out: dict[str, float] = {}
    for prefix, total_name, used_name in (
        ("vram", "mem_info_vram_total", "mem_info_vram_used"),
        ("gtt", "mem_info_gtt_total", "mem_info_gtt_used"),
    ):
        try:
            total = int((base / total_name).read_text(encoding="ascii").strip())
            used = int((base / used_name).read_text(encoding="ascii").strip())
            out[f"{prefix}_total_mib"] = round(total / mib, 1)
            out[f"{prefix}_used_mib"] = round(used / mib, 1)
            if prefix == "vram":
                out["vram_free_mib"] = round((total - used) / mib, 1)
        except OSError:
            continue
    return out


def read_nvidia_smi_memory_mib(device_index: int = 0) -> dict[str, float]:
    """Read NVIDIA VRAM telemetry via nvidia-smi without initializing a CUDA context."""
    try:
        kwargs: dict[str, Any] = {
            "capture_output": True,
            "text": True,
            "timeout": 2,
            "check": False,
        }
        if os.name == "nt":
            kwargs["creationflags"] = getattr(subprocess, "CREATE_NO_WINDOW", 0x08000000)
        proc = subprocess.run(
            [
                "nvidia-smi",
                f"--id={device_index}",
                "--query-gpu=memory.total,memory.used,memory.free",
                "--format=csv,noheader,nounits",
            ],
            **kwargs,
        )
        if proc.returncode != 0 or not proc.stdout.strip():
            return {}
        parts = [p.strip() for p in proc.stdout.strip().splitlines()[0].split(",")]
        if len(parts) != 3:
            return {}
        total_mib, used_mib, free_mib = (float(p) for p in parts)
        return {
            "vram_total_mib": round(total_mib, 1),
            "vram_used_mib": round(used_mib, 1),
            "vram_free_mib": round(free_mib, 1),
        }
    except Exception:
        return {}


def read_gpu_memory_mib(device_index: int = 0, sysfs_device: Path | str | None = None) -> dict[str, float]:
    """Read GPU VRAM statistics, trying AMD sysfs, nvidia-smi (when torch unloaded), then CUDA fallback."""
    if os.name != "nt":
        amd_stats = read_amd_gpu_memory_mib(sysfs_device)
        if amd_stats:
            return amd_stats
    if "torch" not in sys.modules:
        smi_stats = read_nvidia_smi_memory_mib(device_index)
        if smi_stats:
            return smi_stats
    try:
        import torch
        if torch.cuda.is_available():
            free_bytes, total_bytes = torch.cuda.mem_get_info(device_index)
            mib = 1024 ** 2
            used_bytes = total_bytes - free_bytes
            return {
                "vram_total_mib": round(total_bytes / mib, 1),
                "vram_used_mib": round(used_bytes / mib, 1),
                "vram_free_mib": round(free_bytes / mib, 1),
            }
    except Exception:
        pass
    return {}
