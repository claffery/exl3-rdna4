# exl3-rdna4

**RDNA 4 (`gfx1201`) ROCm/HIP kernel optimizations, QSA compact KV caching, and adaptive MoE expert residency for ExLlamaV3.**

> [!WARNING]
> **Heavily Vibe-Coded & Fast-Moving — Expect Breakage and Regressions**
>
> - **Vibe-coded to all hell:** Almost the entire codebase — HIP/C++ kernel patches, residency managers, server/scheduler code, benchmarks, and docs — is heavily vibe-coded with AI coding agents iterating rapidly on live hardware. Do not expect clean, hand-crafted, battle-hardened production engineering.
> - **Fast-moving pushes & expected regressions:** `main` receives frequent, aggressive pushes as new functionality, kernels, and multi-agent features are bolted on and refactored. **Regressions (performance drops, broken flags, VRAM/GTT spikes, server bugs, or broken builds) are expected** as capabilities expand.
> - **Use at your own risk:** Pin a known-good commit/tag if you need repeatability, keep an eye on the environment-variable kill-switches below when something acts up, and treat everything here as an experimental sandbox.

`exl3-rdna4` is a standalone, MIT-licensed set of experimental ROCm/HIP patches (pinned to upstream [ExLlamaV3 `v1.7.1`](https://github.com/turboderp-org/exllamav3), commit `0ae901ba08387d3b5d4237af0bd2d798ad75d22c`) and portable Python engine modules targeting **AMD Radeon RX 9070 XT (16 GiB VRAM, `gfx1201`)**.

It contains **only** reusable inference engine improvements, build/patch tooling, benchmarks, and unit tests.

---

## Key Capabilities

- **RDNA 4 Decode & Prefill HIP Kernels (`patches/0001..0004, 0008`):**
  - Fused `shared_gate` merge, `GatedResidual` decode folding, fused routed + shared-expert MLP decode up to `R=16` rows, fused GatedDeltaNet `op3 + conv1d` decode (removing 30 launches and 30 global round-trips per step), and half-rate `H2` MoE prefill occupancy probing (`C=4 -> 8`, `+12–20%` prefill).
- **8× QSA `raw_k` Ring Compaction & Kernel Sharing (`patches/0005, 0007`):**
  - Compacts QSA `raw_k` from `(num_pages, 256, D)` to a 32-row intra-page ring (`800 -> 100 MiB` at 320K, `1,280 -> 160 MiB` at 512K) with bit-exact pooled keys, and cuts cold single-request MTP Triton compile stalls (`2,999 -> 1,266 ms`).
- **Zero-Sync GPU-Autonomous MoE Expert Residency, Split Hit/Miss Overlap & Hardware SDMA Prefill Prefetch (`patches/0006, 0009, 0011, 0012, 0013` + `src/exl3_rdna4/moe_residency.py`):**
  - Zero-pruning dynamic expert offloading (`EXL3_MOE_OFFLOAD=0` default kill-switch) with compacted per-layer pinned GPU slabs (reclaiming `+1.49 to +2.77 GiB` real VRAM), **per-layer cache reservations**, **prefill transient-slot isolation (`EXL3_MOE_PREFILL_ISOLATE=1`)**, **pure GPU-autonomous C++/HIP clock-LRU + multi-WGP `int4` zero-copy PCIe fills (`12.5–14.34 GB/s`, completely eliminating `selected_experts.cpu()`)**, **bit-exact split hit/miss decode overlap (`0012`)**, and **Hardware SDMA contiguous double-buffered layer-ahead MoE prefill prefetching (`0013`, `EXL3_MOE_PREFILL_SDMA=1`)** — streaming Layer `L+1`'s entire offloaded expert slab via `0`-WGP hardware SDMA while Layer `L` runs uncontended 32-WGP `exl3_moe` + Layer `L+1` Attention/GDN (cutting exposed 42K prefill PCIe stall by **99.75%**, `10,828 ms -> 26.8 ms`, lifting 42K prefill from `1,608 -> 3,683 tok/s`, **2.29× faster** with 100% bit-exact parity).
- **Swarm Context Scaling, Live Hybrid Speculation, Resident HIP Graphs & Optional GDN Compression (`patches/0010, 0014` + `src/exl3_rdna4/`):**
  - Hardware-agnostic `AdaptiveCapacityManager` (`adaptive_capacity.py`) with exact target+draft KV/GDN cache geometry (`4,576 B/tok` VRAM / `4,224 B/tok` RAM for Q2 QSA; `7,392` / `7,040 B/tok` for Q4), geometry-aware auto-sized host RAM caches, configurable `--gpu-batch-oversubscription`, persistent `AgentSlotTracker` (`agent_slots.py`), and loopback-only OpenAI-compatible `exl3-rdna4-server` (`server.py`, `tool_parser.py`).
  - **`SwarmRestoreManager` (`swarm_restore.py`, default ON):** Per-agent GDN checkpoint compaction (retaining latest checkpoint + shared prefixes), off-loop page hashing, batched asynchronous `restore_stream` KV DMA + deferred-sync GPU GDN upload (`gdn_restore.py`), and 3-tier cache-affinity scheduling (`vram_hot` > `ram_warm` > `cold`) — validated at **`50 × 30K` (`1.51M`) and `64 × 30K` (`1.93M`)** logical distributed context tokens across 6 active slots (`192/192` genuine cached restorations, `0` re-prefills, `0` leaks).
  - **Opt-in Adaptive Workload-Aware Scheduler (`workload_estimator.py`, `adaptive_scheduler.py`, `EXL3_ADAPTIVE_SCHEDULER=0`):** Zero-LLM self-tuning request cost estimator, hybrid SRPT + cache-affinity + fast-lane + dependency-DAG + aging/fairness scheduler, safe cooperative chunked prefill (`512/1024/2048/4096`) between `Generator.iterate()` steps, OpenAI-compatible optional metadata (`priority`, `expected_output_tokens`, `latency_sensitive`, `preemptible`, `blocking_dependencies`), and versioned telemetry (`schema_version: "1.0"`). See [docs/adaptive_scheduler.md](docs/adaptive_scheduler.md).
  - **Opt-in Experimental Accelerators (all `0`/`off` by default):** Live `ModelForwardHIPGraphHook` bucketed HIP graph capture/replay (`hip_graphs.py`, strictly resident-only unless `EXL3_HIP_GRAPH_ALLOW_OFFLOAD=1`), live `LiveHybridSpecHook` prompt-lookup n-gram + per-stream adaptive speculative decoding (`hybrid_spec.py`), GPU-side compressed GDN checkpoints (`gdn_compress.py`, `int8_per_channel` / `fp8_e4m3`, `~2.0×` smaller, opt-in lossy), RDNA 4 QSA split-K auto-tuner (`qsa_tuner.py`), oversized MoE planner (`oversized_moe.py`), and Patch `0014` decode speculative MoE prefetch (`decode_prefetch.py`).

---

## Verified RX 9070 XT (16 GiB) Highlights

Tested on **Qwen4-35B-A3B EXL3 (`2.5 bpw` H2 MoE, MTP4)**, Linux 7.4, PyTorch `2.13.0+rocm10.0.0`, ROCm `10.0.0` (see [docs/benchmarking.md](docs/benchmarking.md) and [benchmarks/results/rx9070xt_verified.json](benchmarks/results/rx9070xt_verified.json) for full conditions):

| Benchmark | Conditions | Result |
|---|---|---|
| Single-stream decode (MTP0 / MTP4) | 4K / 16K, Q4 KV, resident | **89.4 tok/s** (4K; stock 16K `60.2`) / **201.3 tok/s** (4K; 16K **200.3**, `+41.6%` vs stock 16K `141.4`; **272.2** coding) |
| Prefill throughput | 4K / 16K, Q8 KV, MTP0 (`C=8`) | **4,734.1 / 4,466.4 tok/s** (**4,406.2 / 4,226.5** with MTP4) |
| Multi-stream resident (49K Q4, MTP4) | 2 / 4 / 8 streams (4,096 tok sustained) | **243.9** / **311.2** (`350.3` @ 280) / **377.3 tok/s** (`417.9` @ 280) |
| 320K Q4 & 512K Q2 single-stream unlock | `hybrid_pin_lru` (`7.0G` / `7.5G`), QSA compact | **327,424 pop** (`971 MiB` free, `106.2 tok/s`) & **524,032 pop** (`336 MiB` free, `65.7 tok/s`), 90% needle **PASS** |
| **42K prefill with MoE offload (`0013` SDMA)** | `262K` Q2 (`7.25G`), `chunk=2048`, `fused_rows=2048`, MTP4 | **3,675–3,683 tok/s** (`11.41 s`, **2.29×** vs `1,608` baseline; exposed DMA `10.83 s -> 26.8 ms`, `452 MiB` free VRAM, exact SHA-256) |
| **4-batch 400K VRAM / 1.17M warm (`swarm4`)** | `409,600` VRAM + `762K` RAM, `6.70G`, `c=2048, f=2048` (`0013`) | **3,140–3,543 tok/s** live HTTP 52.8K prefill (`100K × 4` VRAM, `100%` prefill hit, `0` GTT spillover) |
| **2-batch 320K VRAM / 1.34M warm (`deep2`)** | `327,680` VRAM + `4 GiB` RAM (~1.01M tok), `7.1G`, `oversub=6` (`0013`) | **3,634 tok/s** 42K prefill (`492 MiB` free VRAM, 12 RAM-backed agent slots, exact SHA-256) |
| **6-stream 256K–448K Q2 (`swarm6`)** | 6 slots (`262K` default @ `7.25G`; `448K` decode @ `6.75G`), `pool=1536`, MTP4 (`0011..0013`) | **300.9–312.6 tok/s** sustained (**`50.2–52.7`/agent**, `320.4–336.2` 4s, Jain `0.9999–1.0000`, P95 `39.2–41.4 ms`, 0 GTT spillover) |
| **6 × 64K independent populated contexts** | `393,216` live tokens across 6 slots, Q2 KV (`0011`) | **259.9 tok/s** (`44.2`/agent, P95 `38.7 ms`, `98.30%` dec hit), **6/6** deep needles PASS, **0** leaks |
| **8 × 64K RAM-tier overflow (`524K > 458.7K`)** | `2,048 MiB` `CPUPageCache`, `ckpt=32768`, `EXL3_GDN_ASYNC_FENCE=1` | **0.299–0.348 s TTFT** (`196.5–204.9 ms` RAM restore, `512` RAM pages, `0.107 s` VRAM, **0** SSD bytes) (measured vs uncached 64K prefill baseline; see docs/benchmarking.md) |
| **50 × 30K / 64 × 30K Swarm (`SwarmRestoreManager`)** | 6 active slots, `8 GiB` Q2 RAM KV + `1.5 GiB` `int8` GDN, `30K` exact tok/agent | **`1.51M` / `1.93M` logical tok**, **`192/192` (`100%`)** genuine cached restores, `0` re-prefills, `P50 4.00–4.17 s` / `P95 6.90–7.53 s`, `48/49 (98.0%)` 30K tool calls, `0` leaks, `9.61–9.86 GiB` RAM free |
| **Live Hybrid Spec + Resident HIP Graphs** | Opt-in (`EXL3_HYBRID_SPEC=1`; `EXL3_HIP_GRAPH_DECODE=1` resident 32K Q2) | Hybrid spec offload: **`228.1` (`+7.8%`)** 1s code (exact SHA) / **`112.3` (`+20.0%`)** prose; resident + HIP graphs: **`237.7`** 1s code / **`247.0`** isolated (`+73.3%` A/B), `0.166 ms` avg replay |
| **Adaptive Workload-Aware Scheduler** | Opt-in (`--adaptive-scheduler`), live `swarm6` A/B (63.9K + bursts) | **`1.75×–2.02×`** lower short P95 TTFT (`2.19→1.25 s`, `3.22→1.59 s`), **`109.3%`** uncontended 63.9K prefill (`2,872 tok/s`), `0.795 s` MAE, `100%` bit-exact SHA-256 & `18/18` soak needles, `0` leaks/swap/GTT spill |
| Zero-sync + split-overlap + SDMA parity | 10/10 single-stream arms + 6/6 multi-stream `6×32K` SDMA A/B | **100% bit-exact SHA-256** (`8.0G` = **197.2 tok/s**, `92.9%` of resident; `6×32K` SDMA = **6/6 exact stream match**) |

---

## Quick Start

```bash
# 1. Install exl3-rdna4 Python engine modules (inside your ROCm PyTorch venv)
pip install --no-build-isolation --no-deps -e .

# 2. Checkout pinned ExLlamaV3 v1.7.1 (0ae901ba) and apply patches 0001..0013
python3 scripts/apply_patches.py --dest ./third_party/exllamav3

# 3. Build & install patched ExLlamaV3 for RDNA 4 (gfx1201)
python3 scripts/build_rocm.py --src ./third_party/exllamav3 --arch gfx1201 --install

# 4. Verify install & run CPU unit tests
python3 scripts/verify_install.py --check-gpu
python3 -B -m unittest discover -s tests -p 'test_*.py' -v
```

Full environment details are in [docs/installation.md](docs/installation.md), and 16 GiB VRAM / multi-agent profile recipes are in [docs/tuning.md](docs/tuning.md).

---

## Environment Switches (Upstream Fallbacks)

Every behavior-changing patch preserves the original upstream ExLlamaV3 path behind an explicit environment variable (see [patches/README.md](patches/README.md)):

| Variable | Default | Effect |
|---|---|---|
| `EXL3_ROCM_FUSED_SHGATE` | `1` | Fused shared-gate merge HIP kernel (`0` = upstream ATen path) |
| `EXL3_ROCM_GR_FOLD` | `1` | ROCm `GatedResidual` decode + `hc_apply` folding |
| `EXL3_ROCM_FUSED_SHMLP` | `1` | Fused routed + shared-expert RDNA 4 decode |
| `EXL3_ROCM_DECODE_MAX_BSZ` | `8` | Set `16` to enable `R=16` fast decode for 4–8 stream MTP batching |
| `EXL3_ROCM_MOE_CONC_PROBE` | `1` | Probe actual half-rate `H2` occupancy (`C=8` on `gfx1201`) |
| `EXL3_ROCM_GDN_FUSE_OP3` | `1` | Fused GatedDeltaNet `op3 + conv1d` decode kernel |
| `EXL3_QSA_COMPACT_RAW_K` | `0` | Set `1` for 8× smaller QSA `raw_k` intra-page ring |
| `EXL3_QSA_SHARED_SINGLE_SEQ` | `0` | Set `1` to share single-request QSA Triton kernels across `q_len` |
| `EXL3_MOE_OFFLOAD` | `0` | Set `1` to enable dynamic MoE expert residency hooks (`0` = 100% resident) |
| `EXL3_MOE_CPP_RESIDENCY` | `1` | Pure GPU-autonomous C++/HIP MoE residency + zero-copy fills (`0` = Python fallback) |
| `EXL3_MOE_PREFILL_ISOLATE` | `1` | Isolate prefill expert loads to transient pool slots protecting decode reservations |
| `EXL3_MOE_SPLIT_OVERLAP` | `1` | Bit-exact split hit/miss overlap on `zc_copy_stream` (`0` = sequential Path 3B) |
| `EXL3_MOE_ZC_BLOCKS` | `16` | GPU block count for `zc_copy_stream` zero-copy miss fills (`1..128`) |
| `EXL3_MOE_SPLIT_MIN_BSZ` | `2` | Minimum batch size for split overlap (`bsz=1` uses sequential Path 3B) |
| `EXL3_MOE_PREFILL_PREFETCH` | `1` | Layer-ahead double-buffered MoE prefill prefetching (`0` = sequential) |
| `EXL3_MOE_PREFILL_SDMA` | `1` | Hardware SDMA contiguous double-buffered prefill (`0` WGPs; `0` = shader ZC fallback) |
| `EXL3_MOE_PREFILL_PREFETCH_WRAP` | `0` | Set `1` to wrap Layer `N-1 -> 0` prefetch across multi-chunk prefills |
| `EXL3_MOE_PREFILL_PREFETCH_MIN_BSZ` | `64` | Minimum chunk size to trigger layer-ahead prefill prefetching |
| `EXL3_MOE_PREFILL_ZC_BLOCKS` | `16` | Shader ZC block count when `EXL3_MOE_PREFILL_SDMA=0` (`1..128`) |
| `EXL3_MOE_FUSED_ROWS` | `512` | Set `>= chunk_size` (e.g. `2048` for `chunk=2048`) to eliminate 40 GPU→CPU syncs/chunk |
| `EXL3_GPU_BATCH_OVERSUBSCRIPTION` | `4` | Adaptive agent-slot multiplier over `max_batch` (e.g. `6` for 12 RAM agents on `max_batch=2`) |
| `EXL3_GDN_ASYNC_FENCE` | `1` | Event-fenced 2-slot pinned staging ring for GDN unstash (`0` = blocking sync) |
| `EXL3_SWARM_COMPACT_CKPTS` | `1` | Per-agent GDN checkpoint compaction preserving shared prefixes (`0` = disabled) |
| `EXL3_SWARM_ASYNC_RESTORE` | `1` | Batched async `restore_stream` KV DMA + deferred-sync GDN upload (`0` = sync) |
| `EXL3_GDN_CKPT_COMPRESS` | `off` | Opt-in lossy GDN RAM checkpoint compression (`off` / `int8_per_channel` / `fp8_e4m3`) |
| `EXL3_HYBRID_SPEC` | `0` | Opt-in live prompt-lookup + per-stream adaptive speculative decoding (`1` = enable) |
| `EXL3_HIP_GRAPH_DECODE` | `0` | Opt-in live bucketed HIP graph decode capture/replay (resident-only by default) |
| `EXL3_HIP_GRAPH_ALLOW_OFFLOAD` | `0` | Keep `0`: blocks HIP graphs when `EXL3_MOE_OFFLOAD=1` to prevent offload regressions |
| `EXL3_QSA_GFX1201_TUNE` | `0` | Opt-in RDNA 4 QSA split-K auto-tuner (`1` = enable) |
| `EXL3_MOE_DECODE_SPEC_PREFETCH` | `0` | Opt-in Patch `0014` layer-ahead decode speculative MoE prefetch (`1` = enable) |
| `EXL3_ADAPTIVE_SCHEDULER` | `0` | Opt-in Adaptive Workload-Aware Scheduler & cooperative chunked prefill (`1` = enable) |

---

## Repository Structure

```text
exl3-rdna4/
├── README.md
├── LICENSE
├── THIRD_PARTY_NOTICES.md
├── CHANGELOG.md
├── pyproject.toml
├── patches/          # Verified patches 0001..0014 + UPSTREAM_PIN (v1.7.1 / 0ae901ba)
├── src/exl3_rdna4/   # Continuous-batching server, SwarmRestoreManager, live HIP graphs, hybrid spec, GDN compress, adaptive capacity, agent slots, MoE residency, QSA tuner, oversized MoE
├── scripts/          # apply_patches.py, build_rocm.py, verify_install.py
├── benchmarks/       # Reproducible GPU benchmarks + verified RX 9070 XT JSON summary
├── tests/            # CPU unit tests for engine modules & patch integrity
└── docs/             # architecture.md, adaptive_scheduler.md, installation.md, tuning.md, benchmarking.md, limitations.md
```

---

## Attribution, License & Disclosure

- **License:** MIT License ([LICENSE](LICENSE)).
- **Upstream ExLlamaV3:** Patches modify [ExLlamaV3](https://github.com/turboderp-org/exllamav3) `v1.7.1` (`0ae901ba08387d3b5d4237af0bd2d798ad75d22c`), MIT License, Copyright (c) 2025 Turboderp. See [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md).
- **Experimental & heavily vibe-coded:** This project is vibe-coded to all hell and moves fast on `main`. Functionality is actively expanding and regressions, broken edge cases, and API/flag churn are expected — performance, correctness, and stability are not guaranteed. See [docs/limitations.md](docs/limitations.md) for full caveats and disclosure.
