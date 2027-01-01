# Changelog

All notable changes to `exl3-rdna4` are documented in this file.

## [0.1.0] - 2027-01-01

Experimental preview release extracted from RDNA 4 (`gfx1201`) ExLlamaV3 optimization work, pinned to upstream ExLlamaV3 `v1.7.1` (`0ae901ba08387d3b5d4237af0bd2d798ad75d22c`). Adds zero-sync GPU-autonomous C++/HIP MoE residency, bit-exact split hit/miss compute–copy overlap, non-blocking event-fenced GDN unstash, honest 7-phase cache restoration telemetry, and multi-session `checkpoint_interval` fix.

### ROCm/HIP Kernel & Execution-Path Patches (`patches/0001..0012`)
- **0001 (`EXL3_ROCM_FUSED_SHGATE`):** Fused shared-gate merge HIP kernel in `BC_BlockSparseMLP`, replacing 6 eager ATen launches per layer (~5.0 ms/pass saved across 40 layers).
- **0002 (`EXL3_ROCM_GR_FOLD`):** Enabled ROCm `GatedResidual` fast decode and `hc_apply` folding (`R <= 8`), removing ~85 launches and residual copies per decode step.
- **0003 (`EXL3_ROCM_FUSED_SHMLP`, `EXL3_ROCM_DECODE_MAX_BSZ=16`):** Fused routed + shared-expert MLP decode on RDNA 4 and extended fast decode/GR paths up to `R = 16` rows for 4-to-8 stream MTP batching.
- **0004 (`EXL3_ROCM_MOE_CONC_PROBE`, `EXL3_ROCM_SLICE_GEMV`):** Fixed `exl3_moe_max_concurrency()` half-rate `H2` occupancy probe (`bps=2 -> C=8`, +12–20% prefill throughput) and added opt-in ROCm sliced GEMV.
- **0005 (`EXL3_QSA_COMPACT_RAW_K`):** 8× intra-page ring compaction for QSA `raw_k` (`800 -> 100 MiB` at 320K, `1,280 -> 160 MiB` at 512K) with bit-exact pooled keys.
- **0006:** Zero-overhead passive router telemetry hook on `BC_BlockSparseMLP`.
- **0007 (`EXL3_QSA_SHARED_SINGLE_SEQ`):** Shared single-request QSA Triton AOT cache keys across `q_len`, cutting cold MTP sparse attention compile stalls (`2,999 -> 1,266 ms`).
- **0008 (`EXL3_ROCM_GDN_FUSE_OP3`):** Fused `gated_delta_net_fused_op_3_gr` into `causal_conv1d_update_gr`, eliminating 30 HIP launches and 30 global-memory round-trips per decode step (`8/8` bit-exact parity; single-stream decode >200 tok/s).
- **0009 (`EXL3_MOE_OFFLOAD`):** Single-launch `moe_patch_expert_ptrs` HIP kernel (`<3 µs`), `release_expert_refs`, zero-copy `at::from_blob` `expert_view()` for heavy-prefill DQ, and opt-in `.experts.` safetensors arena bypass.
- **0010 (`0010-job-restore-phase-timings.patch`):** Exposes fine-grained restoration timings (`time_prefix_lookup`, `time_kv_ram_restore`, `time_kv_ssd_restore`, `time_gdn_unstash`, `time_cache_restore`, `ram_pages_restored`) on `Job` / `PageTable`.
- **0011 (`EXL3_MOE_CPP_RESIDENCY=1`, `EXL3_MOE_PREFILL_ISOLATE=1`):** Pure GPU-autonomous `BC_MoEResidencyManager` (`moe_residency.{h,cu}`) eliminating `selected_experts.cpu()` completely via GPU clock-LRU (`per_layer_reserved` + prefill transient-slot isolation), direct in-kernel GPU pointer-table patching, and multi-WGP `int4` zero-copy PCIe fills (`12.51–14.34 GB/s`, faster than SDMA at batch 1–4 with 100% SHA-256 parity). Lifts `swarm6` 6-stream sustained from `245.3 -> 295.5 tok/s` (`+20.5%`) and `6×64K` from `216.2 -> 259.9 tok/s` (`+20.2%`).
- **0012 (`EXL3_MOE_SPLIT_OVERLAP=1`, `EXL3_MOE_ZC_BLOCKS=16`, `EXL3_MOE_SPLIT_MIN_BSZ=2`):** Bit-exact split hit/miss overlap running `zc_copy_stream` miss fills concurrently with Full Shared MLP + Hit-Only Routed Gate|Up+Act, followed by GPU-to-GPU event wait and Miss Gate|Up+Act + Unchanged Full Unmasked Routed Down GEMV (`10/10` exact SHA-256 parity). Pushes `swarm6` sustained 4K decode to **`300.9–303.6 tok/s`** (6-stream, `50.2–50.6`/agent, P95 `41.4 ms`) and **`320.4–336.2 tok/s`** (4-stream, `+10.3%` same-window A/B).

### Standalone Python Engine Modules (`src/exl3_rdna4/`)
- `server.py` & `tool_parser.py` (`exl3-rdna4-server` CLI entry point): Packaged the loopback-only OpenAI / Open WebUI-compatible continuous-batching HTTP server with Qwen4 native tool calling and reasoning controls, `/v1/completions`, `/v1/models` and `/v1/models/{id}`, `OPTIONS` loopback CORS (`localhost`, `127.0.0.1`, `::1`, `*.localhost`), `--vision-pinned` base64 `image_url` support (SSRF-guarded), `response_format` (`text`/`json_object`/`json_schema` via `LLGuidanceFilter`), `logprobs`/`top_logprobs`, sampling controls (`seed`, penalties, `top_k`, `min_p`, `logit_bias`, `n`), `tool_choice` (`auto`/`none`/`required`/named), `null` optional-parameter tolerance, `streaming_load`, and JSON status at `/` (no custom HTML dashboard). Wires `AdaptiveSpeculativeController` directly from `adaptive_spec.py` and lazy-exports `ContinuousBatchEngine`, `make_server`, and `QwenStreamParser` from `exl3_rdna4`.
- `moe_residency.py`: Adaptive MoE expert residency manager with 256B-aligned pinned host backing store, compacted per-layer pinned GPU slabs, global LRU slot pool, **per-layer cache reservations (`per_layer_reserved`)**, two-way GPU event handshake for async prefetch, `streaming_load` context manager (per-layer stream-offload during `model.load()` to eliminate full-model peak VRAM spikes, with CPU parity and exception-safe hook restoration tests), and `EXL3_MOE_OFFLOAD=0` default kill-switch.
- `moe_shadow.py` & `moe_trace.py`: Strictly observational zero-GIL shadow-mode MoE predictor, bounded router trace capture, and compact gzip persistence.
- `moe_sim.py` & `moe_report.py`: Offline MoE routing utilization report and adaptive residency policy simulator.
- `cache_persistence.py`: RAM-first checkpoint-only budgeted disk persistence (`DailyBudget`, `Persistence`) with single-open CRC32-verified fast page restoration.
- `gdn_restore.py`: Single-fence GatedDeltaNet recurrent state GPU upload (`EXL3_GDN_ASYNC_FENCE=1` non-blocking 2-slot pinned host staging ring + `torch.cuda.Event`, eliminating `compute_stream.synchronize()` while remaining 100% safe against `HostPool` recycling).
- `adaptive_spec.py`: Extracted standalone `AdaptiveSpeculativeController` (`draft_max_rows` concurrency scaling and safe `draft_max_rows=1` drafting disable) plus validated `EngineProfile` presets (`balanced`, `swarm6`, `long`, `max-context`); `PROFILES` updated to fix `checkpoint_interval` (`256 -> 16384/32768`) and `state_cache_mib=2048` (`swarm6`, `max-context`), stopping 64K prefills from thrashing `RecurrentCache` and invalidating other sessions' KV caches (verified `8×64K` RAM-tier overflow: `29.54–30.64 s -> 0.299–0.348 s` TTFT, `85×–102×` faster, `512` RAM pages restored, `3/3` needles, `0` leaks, `0` SSD bytes).

### Tooling, Benchmarks & Verification
- Added portable `scripts/apply_patches.py`, `scripts/build_rocm.py`, and `scripts/verify_install.py`.
- Added `benchmarks/microbench_moe_handoff_rocm.py` and `benchmarks/bench_swarm6_ram_tier.py`.
- Included standalone engine benchmarks, verified RX 9070 XT benchmark summary (`benchmarks/results/rx9070xt_verified.json`), and CPU unit test suite (`tests/`).
