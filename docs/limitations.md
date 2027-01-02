# Limitations, Scope & Development Disclosure

## 1. Model-Specific vs. General RDNA 4 (`gfx1201`) Scope

Many of the largest measured gains in `exl3-rdna4` target the specific architecture and quantization geometry of **Qwen4-35B-A3B EXL3** (`2.5 bpw` half-rate `H2` MoE with `E=256, top_k=8`, `shared_gate` + shared expert MLP, `GatedResidual`, 30 GatedDeltaNet layers + 10 QSA full-attention layers, and MTP4):

- **Broadly applicable on RDNA 4 (`gfx1201`):**
  - Patch `0002` (`GatedResidual` decode folding), Patch `0003` (`R=16` multi-row decode), Patch `0004` (half-rate `H2` prefill occupancy probe), Patch `0006` (passive router trace), Patches `0009`, `0011`, `0012`, `0013` + `moe_residency.py` (adaptive MoE residency with compacted pinned slabs, per-layer reservations, pure GPU-autonomous zero-sync resolution + zero-copy fills, split hit/miss overlap, and hardware SDMA layer-ahead prefill prefetching), Patch `0010` (7-phase cache restoration timings), `cache_persistence.py`, `adaptive_spec.py`, `adaptive_capacity.py`, `agent_slots.py`.
- **Architecture-specific (Qwen4 / GDN / QSA / Shared-Expert MoE):**
  - Patch `0001` (`shared_gate` merge), Patch `0003` (fused shared-expert MLP), Patch `0005` & `0007` (QSA compact `raw_k` ring and shared single-request QSA kernels), Patch `0008` & `gdn_restore.py` (GatedDeltaNet decode fusion and single-fence state upload).
- **Hardware scope:** Tested exclusively on **AMD Radeon RX 9070 XT (`gfx1201`, 16 GiB VRAM, Linux ROCm 10.0)**. Other RDNA 4 SKUs (e.g., RX 9070) share `gfx1201`, while RDNA 3 (`gfx1100`) and CDNA GPUs have not been tested and may have different VGPR/LDS occupancy characteristics.

## 2. Known Performance & Resource Limitations

1. **Python fallback MoE offload paths (`pool_slots > 4096` or `adaptive_predictive`):**
   - Patches `0011` and `0012` eliminate `selected_experts.cpu()` synchronization completely for `hybrid_pin_lru`, `static_pin`, and `lru` with `pool_slots <= 4096` (including `swarm6`). Configurations with `pool_slots > 4096`, `adaptive_predictive`, or `EXL3_MOE_CPP_RESIDENCY=0` fall back to the Python residency manager, which still incurs per-layer host synchronization.
2. **Cold prefill throughput with heavy MoE offload:**
   - When ~44% of experts are offloaded (`6.75 GiB` budget in `swarm6`), cold prefill activates nearly all 256 experts per layer. Patch `0013` (hardware SDMA double-buffered layer-ahead prefill prefetch) combined with `--chunk 2048` and `EXL3_MOE_FUSED_ROWS=2048` closes most of this gap (`1,608 -> 3,683 tok/s` on 42K prompts). Resident mode (`EXL3_MOE_OFFLOAD=0`) remains strictly faster whenever the entire active working set fits inside VRAM (e.g., `<= 49K` Q4), and `EXL3_MOE_BATCH_RECON=0` (ROCm default) should be kept when C++ residency is active.
3. **16 GiB VRAM & GTT spillover sensitivity:**
   - Combining large KV pools (448K–512K) with high concurrency and too generous an expert budget (e.g., `7.5 GiB` at 448K × 6 slots) can exceed physical VRAM and spill into Linux AMDGPU GTT, severely degrading latency. Tune `vram_budget_gib`, `cpu_cache_mib`, and `state_cache_mib` together and monitor `gtt_used_mib` (`read_amd_gpu_memory_mib()`).
4. **KV cache & lossy GDN checkpoint quantization trade-offs:**
   - `Q2` KV cache unlocks 320K–512K VRAM and 1.5M–1.93M RAM swarm capacity (`48/49 = 98.0%` tool calls at `30K`, `6/6` deep needles at `6×64K`, `90%` depth at `512K`), but at `39K` strict single-turn tool-call evaluation `Q2` scored `2/4` vs `4/4 (100%)` for `Q4` KV. Use `Q4` KV when maximum structured-output / tool-call fidelity matters more than maximum RAM token density.
   - Optional `int8_per_channel` / `fp8_e4m3` GDN checkpoint compression (`EXL3_GDN_CKPT_COMPRESS`) matched uncompressed GDN on 39K coding (`4/4`) and 154/154 Phase 4 coding agents, but exhibited a `1/8` miss on repetitive synthetic filler under `Q2 + QSA`. It therefore remains **strictly opt-in (`off` by default)**.
5. **HIP graphs under MoE offload:**
   - Bucketed HIP graph decode (`EXL3_HIP_GRAPH_DECODE=1`) provides large speedups when weights are 100% VRAM-resident (`EXL3_MOE_OFFLOAD=0`), but causes regressions under dynamic MoE expert offloading. The default guard (`EXL3_HIP_GRAPH_ALLOW_OFFLOAD=0`) automatically disables graph capture when MoE offload is active.
6. **Upstream version coupling:**
   - Patches `0001..0014` are pinned strictly to upstream ExLlamaV3 `v1.7.1` (`0ae901ba08387d3b5d4237af0bd2d798ad75d22c`). Newer upstream commits may require rebasing.
7. **Single-GPU focus:**
   - `cache_persistence.py`, `gdn_restore.py`, and `swarm_restore.py` intentionally target single-GPU setups (`tp == False`). Multi-GPU tensor parallelism is out of scope.
8. **Text-only verification & multimodal safety:**
   - Although Qwen4-35B-A3B EXL3 checkpoints may include vision projector weights (`model.visual.*`), all patches and benchmarks in this release were validated on text-only inference (`SwarmRestoreManager` explicitly bypasses off-loop hash caching for multimodal jobs).

## 3. Vibe-Coded Development & Fast-Moving Release Cadence

Be fully aware going in: **this repository is vibe-coded to all hell.** The vast majority of the C++/HIP kernel patches, profiling harnesses, Python engine modules, continuous-batching server, unit tests, and documentation were written and iterated rapidly using AI coding agents (frontier reasoning models and local coding models).

- **Expect fast-moving pushes and regressions:** New capabilities, kernel experiments, and multi-agent features are pushed rapidly to `main`. Breakage, edge-case bugs, CLI/API churn, and temporary performance or memory regressions are to be expected as functionality expands.
- **Verification is point-in-time, not a stability guarantee:** Retained patches and engine features are compiled for `gfx1201`, checked with unit tests and GPU parity/benchmark runs on an RX 9070 XT when introduced, and guarded with environment-variable fallbacks where possible — but fast iteration means things can still regress between commits. Pin a commit or tag if you want a fixed snapshot.
