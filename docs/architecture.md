# Architecture & Engine Optimizations

`exl3-rdna4` layers fourteen targeted, opt-out-safe ROCm/HIP and cross-platform build patches onto upstream ExLlamaV3 `v1.7.1` (`0ae901ba08387d3b5d4237af0bd2d798ad75d22c`) plus standalone Python engine modules under `src/exl3_rdna4/`.

## 1. Upstream Boundary

- **Upstream ExLlamaV3 (`v1.7.1`):** Provides the EXL3 quantization format, trellis dequantization, paged KV cache, QSA sparse attention, GatedDeltaNet (GDN), MTP speculative drafting, and continuous-batching `Generator`.
- **`exl3-rdna4` Patches (`patches/0001..0014`):** Narrow C++/HIP/Triton/Python diffs that target measured RDNA 4 (`gfx1201`) bottlenecks plus Windows ROCm/MSVC build support. Every behavior-changing patch exposes an environment-variable kill-switch restoring upstream behavior.
- **`exl3-rdna4` Engine Modules (`src/exl3_rdna4/`):** Pure Python engine extensions that attach directly to an upstream `Model`, `Cache`, or `Generator`.

## 2. RDNA 4 (`gfx1201`) Kernel & Execution-Path Patches

### Decode Launch & Memory Round-Trip Reduction (`0001`, `0002`, `0003`, `0008`)
Profiling Qwen4-35B-A3B EXL3 (`2.5 bpw`, 40 target layers: 30 GDN + 10 QSA attention, `E=256`, `top_k=8` MoE) on RX 9070 XT showed decode was heavily bottlenecked by small-batch launch overhead and intermediate global-memory round-trips:

1. **Patch `0001` (`EXL3_ROCM_FUSED_SHGATE=1`):** Upstream `BC_BlockSparseMLP::run_bszN_rdna` executed 6 eager ATen operations per layer (`to(fp32)` × 2, hipBLAS SGEMM, `sigmoid`, `copy_`, `addcmul_`) costing ~125 µs/layer (~5.0 ms/pass). Replacing them with a single fused `exl3_rocm_shared_gate_merge` HIP kernel cut Layer-0 `run_bszN` by `2.48×` (`bsz=1`) and `1.98×` (`bsz=5`).
2. **Patch `0002` (`EXL3_ROCM_GR_FOLD=1`):** Enabled `GatedResidual` fast decode and `hc_apply` folding on ROCm (`R <= 8`), eliminating ~85 kernel launches and residual buffer copies per decode round.
3. **Patch `0003` (`EXL3_ROCM_FUSED_SHMLP=1`, `EXL3_ROCM_DECODE_MAX_BSZ=16`):** Fused the shared-expert MLP into the RDNA 4 routed-MoE decode path and extended fast decode / `GatedResidual` paths from `R <= 8` up to `R <= 16` rows, unlocking 4-to-8 stream MTP batching without falling back to slow multi-launch paths.
4. **Patch `0008` (`EXL3_ROCM_GDN_FUSE_OP3=1`):** Fused `gated_delta_net_fused_op_3_gr` directly into `causal_conv1d_update_gr`, removing 30 HIP launches and 30 global-memory round-trips per decode step (`8/8` bit-exact SHA-256 parity).

### Prefill Occupancy Fix (`0004`)
- Upstream `exl3_moe_max_concurrency()` queried HSA occupancy using an integer `K=2` FP16 proxy kernel (`bps=1` -> `C=4` concurrent blocks), starving `2.5 bpw` half-rate `H2` prefill kernels whose actual occupancy on `gfx1201` (32 WGPs) is `bps=2` (`C=8`, 64 co-resident blocks).
- Patch `0004` (`EXL3_ROCM_MOE_CONC_PROBE=1`) probes the actual half-rate kernel occupancy while preserving `launch_rocm()` per-kernel clamping, increasing 4K/16K prefill throughput by `+12–20%` with bit-exact parity.

### QSA Compact `raw_k` Ring & Shared Single-Request Kernels (`0005`, `0007`)
- **Patch `0005` (`EXL3_QSA_COMPACT_RAW_K=1`):** Upstream `QSAPlanes` allocates full-context FP16 `raw_k` of shape `(num_pages, 256, 128)` across 10 full-attention layers (`800 MiB` at 320K, `1,280 MiB` at 512K), even though completed 256-token pages only read `pooled`. Compacting `raw_k` to a 32-row intra-page ring reduces `raw_k` VRAM by **8×** (`800 -> 100 MiB` at 320K, `1,280 -> 160 MiB` at 512K) with bit-exact pooled keys (`897,536 / 897,536` elements verified on `gfx1201`).
- **Patch `0007` (`EXL3_QSA_SHARED_SINGLE_SEQ=1`):** Shares Triton AOT cache keys across single-request `q_len` in sparse QSA, reducing cold MTP sparse attention compile calls (`9 -> 3`) and compile stall time (`2,999 -> 1,266 ms`).

## 3. Zero-Sync GPU-Autonomous MoE Residency & Split Hit/Miss Overlap (`0009`, `0011`, `0012` + `moe_residency.py`)

To fit both a 35B MoE model (`~13.3 GiB` weights) and mega-contexts (320K Q4, 448K 6-slot Q2, or 512K Q2) inside 16 GiB VRAM without pruning experts or altering router decisions:

1. **Compacted Per-Layer Pinned GPU Slabs (`0009` + `moe_residency.py`):** Bypassing the 128 MiB safetensors loader arena for `.experts.` (only when `EXL3_MOE_OFFLOAD=1`) and repacking pinned experts into contiguous per-layer GPU slabs eliminates PyTorch caching-allocator fragmentation, reclaiming the exact theoretical VRAM (`+1.49 GiB` at `8.0G`, `+2.51 GiB` at `7.0G`, `+2.77 GiB` at `6.75G`).
2. **Per-Layer Cache Reservations & Prefill Isolation (`per_layer_reserved`, `EXL3_MOE_PREFILL_ISOLATE=1`):** Reserving a guaranteed quota of dynamic slots per layer inside the shared VRAM pool (`per_layer_reserved=34` inside `pool_slots=1536`) eliminates cyclic 40-layer LRU thrashing (`-50–56%` PCIe miss traffic at zero extra VRAM). Marking prefill-loaded slots as transient prevents long uncached prefills from evicting active decode working sets (`6×` smoother mixed-workload P95 ITL).
3. **Pure GPU-Autonomous Zero-Sync Residency (`0011`, `EXL3_MOE_CPP_RESIDENCY=1`):** Completely eliminates `selected_experts.cpu()` synchronization. A single contiguous host slab is registered once via `hipHostRegister(..., PORTABLE | MAPPED)` + `hipHostGetDevicePointer`. Each layer launches a 1-block GPU `moe_gpu_residency_resolve_kernel` (LDS bitmasks + 256-thread parallel 64-bit min-reduction eviction + direct in-kernel patching of all 12–15 GPU pointer tables) followed by a multi-WGP striped `int4` zero-copy fill kernel (`12.51–14.34 GB/s` on `gfx1201`, beating SDMA at batch 1–4 with 0 CPU syncs and 0 CPU threads), re-enabling `BC_BlockSparseMLP::run_bszN_routed()`.
4. **Bit-Exact Split Hit/Miss Compute–Copy Overlap (`0012`, `EXL3_MOE_SPLIT_OVERLAP=1`):** `moe_gpu_residency_resolve_kernel` records `d_slot_is_miss[0..S-1]` before mutating slot mappings and signals `ev_resolve_done`. A non-blocking `zc_copy_stream` executes `moe_gpu_zero_copy_fill_kernel<<<16, 256>>>` concurrently while `compute_stream` runs **Full Shared MLP (Gate|Up + Act + Down) + Hit-Only Routed Gate|Up + Act**. After a GPU-to-GPU event wait (`ev_fill_done`), `compute_stream` runs **Miss-Only Routed Gate|Up + Act** (`*d_fill_count == 0` instant skip) followed by the **unchanged full unmasked Routed Down GEMV** — guaranteeing 100% bit-exact SHA-256 parity while pushing 6-stream `swarm6` over `300+ tok/s`.

## 4. RAM-First Caching, Async Event-Fenced GDN Restore & 7-Phase Telemetry (`0010`, `gdn_restore.py`, `cache_persistence.py`, `adaptive_spec.py`)

- **Honest 7-Phase Telemetry (`0010`):** Separates `time_prefix_lookup`, `time_kv_ram_restore`, `time_kv_ssd_restore`, and `time_gdn_unstash` from uncached prompt prefill time.
- **`gdn_restore.py` (`EXL3_GDN_ASYNC_FENCE=1`):** Copies stashed `HostPool` GDN checkpoints into a lazy-allocated 2-slot pinned host staging ring, enqueues async H2D copies, and fences via `torch.cuda.Event` only on ring wrap — eliminating `compute_stream.synchronize()` while remaining 100% safe against immediate `HostPool` buffer recycling (`EXL3_GDN_ASYNC_FENCE=0` falls back to single-fence blocking upload).
- **`cache_persistence.py` & `checkpoint_interval`:** Keeps routine KV/state caching in GPU + host RAM (`checkpoint_interval=32768`, `state_cache_mib=2048` on long/swarm profiles so 64K prefills do not evict other sessions' GDN checkpoints). Disk persistence is opt-in and checkpoint-only (`DailyBudget` enforces a strict UTC byte quota).
- **`adaptive_spec.py`:** `AdaptiveSpeculativeController` dynamically caps `draft_max_rows=8` at 1–2 active streams and expands to `draft_max_rows=16` at 3+ streams (`draft_max_rows=1` safely disables drafting).

For concrete 16 GiB VRAM budgeting formulas, profile recipes (`balanced`, `swarm6`, `swarm4`, `swarm3`, `deep2`), and live troubleshooting, see [docs/tuning.md](tuning.md).
