# RDNA 4 (`gfx1201`) Performance & Memory Tuning Guide

This guide explains how to size VRAM, host RAM, MoE residency, prefill chunks, and multi-agent capacity on **16 GiB RDNA 4 GPUs (RX 9070 / RX 9070 XT)** running `exl3-rdna4` with **Qwen4-35B-A3B EXL3 (`~2.5 bpw`, Q2/Q4 QSA + GDN, MTP4)**.

---

## 1. The 16 GiB VRAM Budget & Golden Headroom Rule

On Linux ROCm (`amdgpu`), exceeding physical VRAM silently spills allocations into system **GTT** over PCIe, cutting prefill and decode speed by **2–3×**. Always budget for the **post-warmup steady state**, not just startup free VRAM.

### Exact Per-Component VRAM Footprint (Qwen4-35B-A3B EXL3, `Q2` QSA Compact Ring)
| Component | Exact Cost | Notes |
|---|---:|---|
| Routed MoE expert (`packed_bytes`) | `998,400 B` (`0.952 MiB`) | `10,240` experts across 40 layers; controlled by `--moe-offload-budget-gib` |
| VRAM KV cache (`Q2` + compact `raw_k`) | `4,576 B/tok` (`1.117 MiB/page`) | 10 target + 1 MTP draft full-attention layers (`PAGE_SIZE=256`); **100% pre-allocated at startup** |
| Active GPU batch GDN slot (`--max-batch`) | `~75–160 MiB / slot` | Live recurrent state + MTP4 rollback history across 30 GDN layers |
| `EXL3_MOE_FUSED_ROWS` persistent buffers | `40 / 80 / 160 MiB` | For `R = 512 / 1024 / 2048` (`C=8` on RX 9070 XT) |
| First-prefill `chunk=2048` workspace | `~210 MiB` one-time | MoE `FUSED_DET` scratch (`128 MiB`) + GDN/Attn temps + lazy `32 MiB` QSA `dsa_stile`; retained and reused by PyTorch's caching allocator |

### Golden Headroom Rule
- Target **`>= 400–500 MiB` driver-free VRAM at startup** (`free_vram_mib` in `/health`).
- After the first `chunk=2048` prefill warms PyTorch's caching allocator, steady-state `vram_free_mib` settles ~`210 MiB` lower (**`~250–350 MiB`**) and **does not continue shrinking as context fills up** (only ~`10 MiB` of QSA index scratch grows up to 360K, plus ~`20–40 MiB` on first multi-stream decode).
- Keep steady-state `vram_free_mib` comfortably **above `128 MiB`**: `AdaptiveCapacityManager` treats `< 128 MiB` driver-free VRAM as `vram_critical` and temporarily clamps adaptive agent slots to protect against GTT spillover.

---

## 2. Recommended Profiles (RX 9070 XT 16 GiB + 32 GiB RAM)

All offload profiles below use `kv=2`, `mtp=4`, `chunk=2048`, `shared_chunk=1024`, `EXL3_MOE_FUSED_ROWS=2048`, `pool_slots=1536`, `per_layer_reserved=31`, `checkpoint_interval=8192`, and Patch `0013` Hardware SDMA (`EXL3_MOE_PREFILL_PREFETCH=1 EXL3_MOE_PREFILL_SDMA=1 EXL3_MOE_PREFILL_PREFETCH_WRAP=1`):

| Profile | `--max-batch` | VRAM KV (`--ctx`) | Per-Stream VRAM | Host RAM KV (`4,224 B/tok`) | Total Warm Context | MoE Budget | Startup / Post-Prefill Free VRAM | Adaptive Agent Slots | Verified 42K–52K Prefill | Best For |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| **`balanced`** *(resident)* | 4 | 49K (`Q4`) | ~12K × 4 | 4 GiB (~500K Q4) | ~550K | Resident (off) | ~430+ MiB | 12 | **~4,200+ tok/s** | Max single-stream / short-context speed (200+ tok/s 1s, 311–350 tok/s 4s) |
| **`swarm6`** | 6 | `262,144` (256K) | 43K × 6 | auto 3 GiB (762K) | **1.02M** | `7.25 GiB` | `572 / 433 MiB` | 12 | **3,675–3,683 tok/s** | Highest concurrent throughput (6 active streams, 300–313 tok/s agg) |
| **`swarm3`** *(sweet spot)* | 3 | `368,640` (360K) | **120K × 3** | auto 3 GiB (762K) | **1.13M** | `6.95 GiB` | `506 / 297 MiB` | **12** | **3,505 tok/s** (52.8K HTTP) | Deep 120K/agent coding swarms with large VRAM safety margin |
| **`swarm4`** | 4 | `409,600` (400K) | 100K × 4 | auto 3 GiB (762K) | **1.17M** | `6.70 GiB` | ~450 / ~230 MiB | 12 | **3,140–3,543 tok/s** (52.8K HTTP) | 4 active ~100K streams in VRAM |
| **`deep2`** | 2 | `327,680` (320K) | **160K × 2** | 4 GiB (1.01M) | **1.34M** | `7.10 GiB` | `687 / 492 MiB` | **12** (`oversub=6`) | **3,634 tok/s** | Very long per-agent contexts (160K–320K solo) + 1M RAM warm pool |

### Ready-to-Run `exl3-rdna4-server` Example (`swarm3`)

```bash
EXL3_QSA_COMPACT_RAW_K=1 \
EXL3_QSA_SHARED_SINGLE_SEQ=1 \
EXL3_ROCM_DECODE_MAX_BSZ=16 \
EXL3_ROCM_FUSED_SHMLP=1 \
EXL3_MOE_OFFLOAD=1 \
EXL3_MOE_FUSED_ROWS=2048 \
EXL3_MOE_PREFILL_PREFETCH=1 \
EXL3_MOE_PREFILL_SDMA=1 \
EXL3_MOE_PREFILL_PREFETCH_WRAP=1 \
exl3-rdna4-server \
  --model-dir /path/to/Qwen4-35B-A3B-EXL3 \
  --port 8081 \
  --ctx 368640 --kv 2 --mtp 4 --max-batch 3 --draft-max-rows 12 \
  --chunk 2048 --shared-chunk 1024 --prefill-cooldown 4 \
  --checkpoint-interval 8192 --gdn-single-fence \
  --moe-offload-policy hybrid_pin_lru --moe-offload-budget-gib 6.95 \
  --moe-offload-pool-slots 1536 --moe-offload-per-layer-reserved 31
```

For `deep2` (12 RAM-backed agent slots on `max_batch=2`), add `--max-batch 2 --draft-max-rows 8 --ctx 327680 --cpu-cache-mib 4096 --state-mib 2048 --moe-offload-budget-gib 7.1 --gpu-batch-oversubscription 6`.

---

## 3. Prefill Tuning Knobs (Ranked by Measured ROI)

1. **Right-size `--ctx` + `--moe-offload-budget-gib` FIRST:**
   - Larger chunks (`2048`) need ~`210 MiB` of transient workspace. Running `--chunk 2048` on a VRAM-starved `458K` pool spilled into GTT and dropped prefill from `1,608 -> 991 tok/s`; right-sizing VRAM first turned the exact same chunk size into a huge win.
2. **Raise `--chunk` from `1024 -> 2048` and set `EXL3_MOE_FUSED_ROWS=2048` (`>= chunk_size`):**
   - Halves cold-expert PCIe sweeps across long prompts.
   - Doubles average rows per expert (`32 -> 64`), pushing the majority of experts past the `49`-row threshold into RDNA 4's **2×-rate INT8 WMMA** mainloop.
   - Hits GDN's `EXL3_GDN_SUB_CHUNK=2048` scan sweet spot.
   - Matching `EXL3_MOE_FUSED_ROWS >= chunk_size` guarantees no expert can exceed `fused_rows`, **eliminating 40 GPU→CPU `expert_count.cpu()` syncs and 40 H2D table copies per chunk** (`+66%` prefill even before Patch `0013`).
   - Keep `--shared-chunk 1024` (or `512`) so interleaved prefill chunks do not cause decode ITL spikes.
   - *Note on `--chunk 4096`:* doubles `FUSED_DET` scratch to `256 MiB` and GDN splits at `2048` anyway; if experimenting with `4096`, pair with `EXL3_PREFILL_SUB_CHUNK=2048` to cap Attn/GDN transient VRAM.
3. **Enable Hardware SDMA Layer-Ahead Prefill (`0013`):**
   - `EXL3_MOE_PREFILL_PREFETCH=1` + `EXL3_MOE_PREFILL_SDMA=1` (defaults) + `EXL3_MOE_PREFILL_PREFETCH_WRAP=1` (recommended for multi-chunk prefills).
   - Uses hardware SDMA (`0` WGPs, `14.35 GB/s`) instead of shader copy blocks, hiding **99.75%** of exposed MoE PCIe DMA (`10,828 ms -> 26.8 ms`) without contending with `exl3_moe`'s 64-block cooperative grid.
   - Because SDMA hides `~5.5–6.2 s` of PCIe behind `~11.5 s` of compute (~2× headroom), tuning `--moe-offload-budget-gib` between `6.70` and `7.25 GiB` has **<3% impact on prefill speed** — choose the budget primarily for decode hit rate and VRAM safety margin.
4. **Knobs to leave at defaults:**
   - Leave `EXL3_ROCM_MOE_INT8_MIN_ROWS=49` (default; lowering to `1` was neutral at `chunk=2048`: `3,666` vs `3,683 tok/s`).
   - Leave `EXL3_MOE_BATCH_RECON=0` (ROCm default) whenever C++ GPU residency (`EXL3_MOE_CPP_RESIDENCY=1`) is enabled.

---

## 4. MoE Pool, Host RAM Tier & Multi-Agent Shared-Prefix Reuse

### MoE Pool Sizing (`pool_slots` & `per_layer_reserved`)
- **`pool_slots=1536`, `per_layer_reserved=31`** (`1,240` reserved + `296` shared overflow) is the verified default across `swarm6`, `swarm4`, `swarm3`, and `deep2`:
  - Gives `~97–98.8%` decode hit rates under concurrent load with zero cyclic 40-layer thrashing.
  - Provides ample pool size (`>= 2 × max_off_per_layer = 512`) for Patch `0013`'s two disjoint SDMA staging slices at the tail of `pool_tensor_` (borrowed only during prefill, reclaimed immediately by decode as tier-0 victims).
- **Seed with passive shadow telemetry (`--moe-shadow` / `--moe-offload-shadow-state`):** frequency-seeded `hybrid_pin_lru` pins the hottest experts globally across layers, keeping decode hit rates high even at `6.70–7.00 GiB`.

### Host RAM KV Tier & GDN Checkpoints
- **RAM KV (`--cpu-cache-mib`):** `4,224 B/tok` for Q2 QSA (`7,040 B/tok` for Q4 QSA, 11 layers omitting `raw_k`):
  - `2,048 MiB` → `~508K` Q2 RAM tokens (`~770K` total with 262K VRAM)
  - `3,072 MiB` → `~762K` Q2 RAM tokens (auto-sized baseline on 32 GiB RAM)
  - `4,096 MiB` → `~1.016M` Q2 RAM tokens (`~1.28M` total with 262K VRAM)
  - `8,192 MiB` → `~2.03M` Q2 RAM tokens (`~2.30M` total — verified up to `64 × 30K = 1.93M` logical tokens with `9.61 GiB` host RAM free)
  - Set `--cpu-cache-mib 0 --state-mib 0` to let `auto_size_host_caches()` scale automatically using exact discovered KV/GDN geometry (`adaptive_capacity.py`).
- **GDN Recurrent State (`--state-mib`, `--checkpoint-interval` & `SwarmRestoreManager`):**
  - Each uncompressed Qwen4 GDN checkpoint is **`32.01 MiB`** (`1,280 MiB` holds ~`40` checkpoints; `2,048 MiB` holds ~`63`). With `SwarmRestoreManager` (`EXL3_SWARM_COMPACT_CKPTS=1`, default ON), superseded intermediate per-agent checkpoints are automatically compacted while keeping each agent's latest checkpoint and shared prefixes intact.
  - Opt-in lossy GDN compression (`EXL3_GDN_CKPT_COMPRESS=int8_per_channel` or `fp8_e4m3`) cuts checkpoint size nearly in half (`17.18` / `16.94 MiB`, `~5.1–5.9 ms` GPU unstash) for 50–64+ persistent agents, but remains **off by default** (`off`) so production stays lossless unless explicitly opted in.
  - Hybrid GDN models can only resume cached KV prefixes up to the latest page that **also has a stashed GDN checkpoint**.
  - **`--checkpoint-interval 8192`** is the sweet spot for multi-agent swarms: it cuts worst-case shared-prefix replay from `32K -> 8K` tokens (and fits `6 × 64K` independent sessions inside `2,048 MiB`), whereas `256` thrashes `RecurrentCache` and `32768` misses 12K–30K shared prefixes.

### Opt-In Experimental Accelerators (Live HIP Graphs & Hybrid Speculation)
- **Live Hybrid Speculative Decoding (`EXL3_HYBRID_SPEC=1`):** Enables prompt-lookup n-gram drafting + per-stream adaptive depth inside `Generator.iterate()` (`+7.8%` 1s code / `+20.0%` 1s prose with exact greedy SHA-256 parity). Safe on both resident and MoE-offload profiles.
- **Live Bucketed HIP Graph Decode (`EXL3_HIP_GRAPH_DECODE=1`):** Recommended **only on 100% resident profiles (`EXL3_MOE_OFFLOAD=0`)**, where it delivers up to `+73.3%` 1s / `+11.8%` 4s isolated steady-state decode gains (`0.166 ms` avg replay). Leave `EXL3_HIP_GRAPH_ALLOW_OFFLOAD=0` (default) so MoE-offload servers automatically guard against graph replay regressions.

### Ephemeral UI Helpers & Agent Slot Cleanup
- Stateless background helper calls without an explicit agent ID (such as Open WebUI's `### Task:` title, tags, follow-up, search-query, autocomplete, and emoji generators) are automatically detected and released immediately upon completion (`agent_slots.ephemeral_auto_released_total`), keeping **1 chat = 1 warm agent slot** instead of 4.
- Callers can also opt in explicitly with `X-Agent-Ephemeral: true` / `X-Agent-Release: true` (or `{"ephemeral": true}` / `{"release_agent": true}`), or bulk-clear idle warm slots via `DELETE /v1/agents` (optional `?implicit_only=true` or `?include_processing=true`).

### Shared-Prefix Reuse Across Swarm Agents
- Keep the **shared prefix (system prompt + tool schemas + shared repository context) byte-identical** at the start of every agent's message list, placing agent-specific task instructions **after** the shared prefix.
- With `--max-concurrent-prefills 1`, Agent 0 prefills and checkpoints the shared prefix once; `ContinuousBatchEngine` automatically re-checks queued requests against live `PageTable` + `RecurrentCache` and promotes Agents `1..N` from `heavy` → `warm` (`scheduler.shared_prefix_promotions_total` in `/v1/exl3/telemetry`) so they batch concurrently instead of serializing one-by-one.
- For low-`--max-batch` servers with a large RAM tier (e.g. `max_batch=2` + `4,096 MiB` RAM KV), set **`--gpu-batch-oversubscription 6`** (or `EXL3_GPU_BATCH_OVERSUBSCRIPTION=6`) to raise the adaptive concurrency ceiling from `max_batch × 4` (8) to `12` RAM-backed agent slots.

---

## 5. Live Diagnostics & Troubleshooting

Inspect live health and telemetry at any time:

```bash
curl -s http://127.0.0.1:8081/health | python3 -m json.tool
curl -s http://127.0.0.1:8081/v1/exl3/telemetry | python3 -m json.tool
```

| Symptom | Where to Look | Fix |
|---|---|---|
| Prefill drops to `< 1,500 tok/s` or decode stutters | `memory.vram_free_mib < 50` and rising `memory.gtt_used_mib` | **GTT spillover.** Trim `--ctx` (e.g. `458K -> 368K/262K`) or lower `--moe-offload-budget-gib` by `0.2–0.3 GiB`. |
| `agent_slots_total` drops unexpectedly after a big prompt | `capacity.limiting_resource == "gpu_vram"` & `memory.vram_free_mib < 64` | PyTorch caching allocator pushed driver-free VRAM below the `64 MiB` critical floor. Free `150–250 MiB` via smaller `--ctx`, lower `--max-batch`, or `-0.2 GiB` MoE budget. |
| `prefill_sdma_enabled` is `false` or prefill stuck ~`1.7–2.8k` | `moe_residency.prefill_sdma_enabled`, `moe_residency.cpp_zero_sync` | Ensure Patch `0013` is compiled, `pool_slots >= 2 * max_off_per_layer` (`1536` covers up to 256/layer), `EXL3_MOE_PREFILL_PREFETCH=1`, `EXL3_MOE_PREFILL_SDMA=1`, and `EXL3_MOE_FUSED_ROWS >= chunk`. |
| Swarm agents re-prefill a shared prefix instead of hitting cache | `scheduler.shared_prefix_promotions_total == 0`, low `cached_tokens` | Verify shared system/tool prefix is byte-identical (no per-agent timestamps/IDs in prefix) and `--checkpoint-interval` is `<=` shared prefix length (use `8192`, not `32768`). |
| OOM during model load | Server startup log | Use `exl3-rdna4-server` (uses `MoEExpertResidencyManager.streaming_load()` automatically to offload layer-by-layer during `model.load()`). |
