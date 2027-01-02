# ExLlamaV3 ROCm/HIP Patch Stack (`0001..0014`)

> [!WARNING]
> **Heavily vibe-coded & fast-moving:** These patches are vibe-coded aggressively with AI coding agents and pushed rapidly as features expand. Expect rough edges, rebase friction, and occasional performance or correctness regressions on `main` — every behavior-changing patch includes an environment-variable kill-switch below so you can bisect or fall back to upstream if something breaks.

- **Upstream Repository:** `https://github.com/turboderp-org/exllamav3`
- **Pinned Tag / Commit:** `v1.7.1` (`0ae901ba08387d3b5d4237af0bd2d798ad75d22c`)
- **Upstream License:** MIT License (Copyright (c) 2025 Turboderp)

Every patch below is an independent unified diff against pinned upstream ExLlamaV3 `v1.7.1`, preserving original upstream behavior behind an explicit environment-variable fallback kill-switch.

| # | Patch | Kill-Switch / Flag (Default) | Scope & Purpose |
|---|---|---|---|
| `0001` | `0001-rocm-fused-shared-gate-merge.patch` | `EXL3_ROCM_FUSED_SHGATE=1` (`0` disables) | Fuses 6 eager ATen ops (`to(fp32)` × 2, hipBLAS SGEMM, `sigmoid`, `copy_`, `addcmul_`) in `BC_BlockSparseMLP` shared-gate merge into one HIP kernel (`~5.0 ms/pass` saved across 40 layers). |
| `0002` | `0002-rocm-gr-decode-fold.patch` | `EXL3_ROCM_GR_FOLD=1` (`0` disables) | Enables `GatedResidual` fast decode + `hc_apply` folding on ROCm (`R <= 8`), eliminating ~85 kernel launches and residual copies per step. |
| `0003` | `0003-rocm-fused-shmlp-and-r16-decode.patch` | `EXL3_ROCM_FUSED_SHMLP=1`, `EXL3_ROCM_DECODE_MAX_BSZ=8` (`16` unlocks R=16) | Fuses routed + shared-expert MLP decode on RDNA 4 and extends fast decode/GR paths up to `R=16` rows for 4-to-8 stream MTP batching. |
| `0004` | `0004-rocm-moe-prefill-conc-and-slice-gemv.patch` | `EXL3_ROCM_MOE_CONC_PROBE=1`, `EXL3_ROCM_SLICE_GEMV=1` | Fixes `exl3_moe_max_concurrency()` probing integer `K=2` (`bps=1` -> `C=4`) instead of actual `2.5 bpw` half-rate `H2` (`bps=2` -> `C=8`), boosting prefill `+12–20%`; adds opt-in ROCm sliced GEMV. |
| `0005` | `0005-qsa-compact-raw-k-ring.patch` | `EXL3_QSA_COMPACT_RAW_K=0` (`1` enables) | Compacts QSA `raw_k` from `(num_pages, 256, D)` to a 32-row intra-page ring (`8×` smaller: `800 MiB -> 100 MiB` at 320K, `1,280 MiB -> 160 MiB` at 512K) with bit-exact pooled keys. |
| `0006` | `0006-moe-passive-router-trace.patch` | Disabled unless callback attached | Zero-overhead passive router telemetry hook on `BC_BlockSparseMLP` for offline utilization analytics and shadow-mode prediction (never modifies routing). |
| `0007` | `0007-qsa-share-single-request-kernels.patch` | `EXL3_QSA_SHARED_SINGLE_SEQ=0` (`1` enables) | Shares Triton AOT cache keys across single-request `q_len` in sparse QSA, cutting cold MTP attention compile stalls (`9 -> 3` sparse compiles, `2,999 -> 1,266 ms`). |
| `0008` | `0008-rocm-gdn-fused-op3-conv1d.patch` | `EXL3_ROCM_GDN_FUSE_OP3=1` (`0` disables) | Fuses `gated_delta_net_fused_op_3_gr` into `causal_conv1d_update_gr`, removing 30 HIP launches and 30 global-memory round-trips per decode step (`8/8` bit-exact parity). |
| `0009` | `0009-rocm-adaptive-moe-residency-hooks.patch` | `EXL3_MOE_OFFLOAD=0` (`1` enables) | Adds single-launch `moe_patch_expert_ptrs` HIP kernel (`<3 µs`), `release_expert_refs`, zero-copy `at::from_blob` `expert_view()` for >256-row prefill DQ, and `.experts.` arena bypass for dynamic MoE expert residency. |
| `0010` | `0010-job-restore-phase-timings.patch` | Always-on (read-only metrics) | Adds fine-grained restoration phase timings (`time_prefix_lookup`, `time_kv_ram_restore`, `time_kv_ssd_restore`, `time_gdn_unstash`, `time_cache_restore`, `ram_pages_restored`) to `Job` / `PageTable` so cache restoration is reported independently of uncached prefill. |
| `0011` | `0011-rocm-zero-sync-gpu-moe-residency.patch` | `EXL3_MOE_CPP_RESIDENCY=1` (`0` = Python fallback), `EXL3_MOE_PREFILL_ISOLATE=1` | Pure GPU-autonomous C++/HIP `BC_MoEResidencyManager` (`moe_residency.{h,cu}`): eliminates `selected_experts.cpu()` via GPU clock-LRU with `per_layer_reserved` + prefill transient-slot isolation, direct in-kernel GPU pointer-table patching, and multi-WGP `int4` zero-copy PCIe fills (`12.5–14.34 GB/s`). |
| `0012` | `0012-rocm-moe-split-hit-miss-overlap.patch` | `EXL3_MOE_SPLIT_OVERLAP=1` (`0` = sequential), `EXL3_MOE_ZC_BLOCKS=16`, `EXL3_MOE_SPLIT_MIN_BSZ=2` | Overlaps non-blocking `zc_copy_stream` zero-copy miss fills against Full Shared MLP + Hit-Only Routed Gate\|Up+Act, then waits via GPU-to-GPU event and runs Miss Gate\|Up+Act + Unchanged Full Unmasked Routed Down GEMV (`100%` bit-exact SHA-256 parity; breaks `300+ tok/s` 6-stream sustained). |
| `0013` | `0013-rocm-moe-prefill-layer-ahead-prefetch.patch` | `EXL3_MOE_PREFILL_PREFETCH=1` (`0` = sequential), `EXL3_MOE_PREFILL_SDMA=1` (`0` = shader ZC fallback), `EXL3_MOE_PREFILL_PREFETCH_WRAP=0`, `EXL3_MOE_PREFILL_PREFETCH_MIN_BSZ=64`, `EXL3_MOE_PREFILL_ZC_BLOCKS=16`, `EXL3_MOE_PREFILL_PREFETCH_ALLOW_BORROW=0` | Layer-ahead double-buffered MoE prefill prefetching on `zc_copy_stream_`: issues contiguous hardware SDMA (`hipMemcpyAsync` H2D, `0` WGPs, `14.35 GB/s`) into two disjoint tail staging slices of `pool_tensor_` (with automatic decode pointer repair and one-pass shader ZC fallback), overlapping Layer `L+1`'s offloaded experts with uncontended 32-WGP Layer `L` MoE compute + Layer `L+1` Attn/GDN (cuts exposed 42K prefill DMA stall `10,828 -> 26.8 ms`, lifting 42K prefill `1,608 -> 3,683 tok/s`, `100%` bit-exact SHA-256 parity). |
| `0014` | `0014-rocm-decode-spec-prefetch-and-repin.patch` | `EXL3_MOE_DECODE_SPEC_PREFETCH=0` (`1` enables), `EXL3_MOE_ONLINE_FREQ=1` (`0` disables), `EXL3_MOE_DECODE_SPEC_MAX_PREFETCH=4`, `EXL3_MOE_DECODE_SPEC_MAX_BSZ=16`, `EXL3_MOE_DECODE_SPEC_ZC_BLOCKS=8` | Zero-extra-launch GPU decode expert frequency counters (`d_expert_hits_` updated via `atomicAdd` inside `moe_gpu_residency_resolve_kernel` + out-of-band `snapshot_and_decay_expert_hits`), compact GPU transition table (`d_trans_next_`), and 1-block `moe_gpu_decode_spec_prefetch_kernel` on `zc_copy_stream_` overlapping Layer `L+1` speculative cold-expert fills with Layer `L` decode compute while reporting exact `spec_prefetch_issued` / `spec_prefetch_hits` telemetry (100% unchanged default behavior when disabled). |

## Applying and Verifying

```bash
python3 scripts/apply_patches.py --dest ./third_party/exllamav3
python3 scripts/build_rocm.py --src ./third_party/exllamav3 --arch gfx1201 --install
```
