# Benchmarking & Verified RX 9070 XT Results

All results below were measured on an **AMD Radeon RX 9070 XT (16 GiB VRAM / `16,304 MiB`, `gfx1201`)**, 32 GiB system RAM, Linux 7.4 (CachyOS), PyTorch `2.13.0+rocm10.0.0`, ROCm `10.0.0`, Python `3.14.10`, using **Qwen4-35B-A3B EXL3** (`~2.5 bpw` half-rate `H2` MoE, 40 target layers, `E=256`, `top_k=8`, MTP4).

## Methodology & Fairness Rules

- **Measured vs. theoretical estimates:** All numbers in the tables below and in `benchmarks/results/rx9070xt_verified.json` are physically measured on the RX 9070 XT testbed (including zero-copy/SDMA PCIe transfer benchmarks of `12.51–14.34 GB/s`). The offline simulator in `src/exl3_rdna4/moe_sim.py` is analytical and configurable: it assumes a theoretical PCIe bandwidth floor (default `26.0 GB/s`) and is flagged `measured_pcie: false` in its output.
- **GPU isolation:** No competing GPU inference workloads run during timing windows (`>= 15,000 MiB` free VRAM before starting).
- **Warmup separated from steady-state:** Triton AOT compilation and allocator warmup are excluded from steady-state decode/prefill timing (cold compile stalls are reported separately).
- **Allocated vs. populated context:** Capacity claims specify **both** allocated KV pool size and **actually populated** prompt tokens, verified with deep needle retrieval (85–90% depth).
- **Correctness gates:** Kernel optimizations and MoE offload policies are gated on **bit-exact greedy SHA-256 token parity** against upstream / resident baselines (where exact), needle accuracy, and zero cross-session contamination.

---

## 1. Single-Stream Resident Performance (Stock `v1.7.1` vs. Patched `0001..0008`)

| Workload | Context / KV | MTP | Stock `v1.7.1` | Patched (`exl3-rdna4`) | Gain |
|---|---|---:|---:|---:|---:|
| Standard decode (non-spec) | 4K (patched) / 16K (stock), Q4 | 0 | 60.2 tok/s | **89.4 tok/s** | — |
| Standard decode (MTP4) | 4K, Q4 | 4 | — | **201.3 tok/s** | — |
| Standard decode (MTP4) | 16K, Q4 | 4 | 141.4 tok/s | **200.3 tok/s** | `+41.6%` |
| High-accept coding decode | 4K, Q4 | 4 | ~200.3 tok/s* | **272.2 tok/s** | `+35.9%` |
| Prefill (non-spec, `C=8`, `f2048`) | 4K / 16K, Q8 | 0 | 3,684 / 3,776* | **4,734.1 / 4,466.4 tok/s** | `+18–28%` |
| Prefill (with MTP4, `C=8`, `f2048`) | 4K / 16K, Q8 | 4 | 3,684.1 / 3,776.4 (`C=4`) | **4,406.2 / 4,226.5 tok/s** | `+19.6% / +11.9%` |

*\*Stock `C=4` prefill comparison measured with MTP4 enabled (`EXL3_ROCM_MOE_CONC_PROBE=0` vs `1`); coding decode baseline measured with `EXL3_ROCM_GR_FOLD=0` vs `1`.*

---

## 2. Multi-Stream Resident Scaling (`balanced`: 49K Shared Pool, Q4 KV, MTP4, `R=16`)

Measured with `benchmarks/bench_sustained_swarm.py` (`EXL3_ROCM_DECODE_MAX_BSZ=16`, `EXL3_QSA_COMPACT_RAW_K=1`, `>= 430 MiB` free VRAM floor):

| Concurrent Streams | `draft_max_rows` | 280-Token Aggregate | 4,096-Token Sustained Aggregate | Per-Stream (4K) | Jain Fairness |
|---:|---:|---:|---:|---:|---:|
| 2 streams | 8 (`d=3`) | **286.3 tok/s** | **243.9 tok/s** | 120–122 tok/s | 0.9999 |
| 4 streams | 16 (`d=3`) | **350.3 tok/s** (362.4 peak) | **311.2 tok/s** (312.4 peak) | 76–84 tok/s | 0.9983 |
| 8 streams | 16 (`d=1`) | **417.9 tok/s** | **377.3 tok/s** (381.0 peak) | 46–50 tok/s | 0.9997 |

---

## 3. Adaptive MoE Expert Offload & Mega-Context Unlock (`0009` + `moe_residency.py`)

### Gate 1 — Bit-Exact Greedy Parity & Real VRAM Reclaim (16K Q4, `MTP=4` & `MTP=0`)
All **12/12** policy/budget/MTP arms produced **100% bit-exact greedy SHA-256 parity** vs. the 100% resident baseline (`205.9 tok/s` decode / `2,504.7 tok/s` prefill at 16K Q4 MTP4):

| Policy | Budget | Reclaimed VRAM | Decode Hit Rate | Prefill Hit Rate | Decode Speed | Prefill Speed | Parity |
|---|---:|---:|---:|---:|---:|---:|---|
| `hybrid_pin_lru` | 8.0 GiB | **+1,490 MiB** | 97.80% | 86.23% | 163.0 tok/s | 1,754.9 tok/s | EXACT |
| `static_pin` | 8.0 GiB | **+1,480 MiB** | 97.10% | 88.35% | 159.8 tok/s | 1,947.3 tok/s | EXACT |
| `hybrid_pin_lru` | 7.0 GiB | **+2,514 MiB** | 93.29% | 75.73% | 141.4 tok/s | 1,618.1 tok/s | EXACT |
| `adaptive_predictive` | 7.0 GiB | **+2,528 MiB** | 92.70% | — | 132.8 tok/s | 1,541.7 tok/s | EXACT |

### Gate 2 — Single-Stream Mega-Context Capacity (90%-Depth Needle Verified)

| Configuration | Allocated Pool | Populated Tokens | 90% Needle | Min Free VRAM | Prefill | Decode | Decode Expert Hit |
|---|---:|---:|---|---:|---:|---:|---:|
| Resident + QSA Compact (`0005`) | 327,680 (Q2) | 320,016 | **PASS** | 655 MiB | 2,769.3 tok/s | 132.5 tok/s | 100% (resident) |
| `hybrid_pin_lru @ 7.0 GiB` | 327,680 (Q4) | **327,424** | **PASS** | **971 MiB** | 2,345.0 tok/s | 106.2 tok/s | 95.13% |
| `hybrid_pin_lru @ 7.5 GiB` | 524,288 (Q2) | **524,032** | **PASS** | **336 MiB** | 2,330.2 tok/s | 65.7 tok/s | 96.55% |

---

## 4. Six-Slot 448K Q2 Swarm (`swarm6`) & Per-Layer Cache Reservations

Shared GPU pool: **`458,752` tokens (448K) Q2 KV**, **6 concurrent slots**, `hybrid_pin_lru @ 6.75 GiB` (`+2,774 MiB` reclaimed), MTP4 (`draft_max_rows=16`), passive shadow ON, **zero GTT spillover (`gtt_d <= 0`)**, **zero swap-outs**:

### Per-Layer Cache Reservations A/B (Identical `6.75 GiB` VRAM Budget)

| Pool / Per-Layer Reserved | 4-Stream 4K Decode | 4s Miss Volume | 6-Stream 4K Decode | Per-Agent (6s) | 6s Miss Volume | 6s Dec Hit | P95 ITL (6s) |
|---|---:|---:|---:|---:|---:|---:|---:|
| `pool=512, res=0` (global LRU) | 218.0 tok/s | 334.9 GiB | 211.7 tok/s | 35.3 tok/s | 410.9 GiB | 90.12% | 59.4 ms |
| `pool=512, res=10` | 227.5 tok/s | 302.8 GiB | 215.4 tok/s | 35.9 tok/s | 395.0 GiB | — | — |
| `pool=1024, res=22` | 257.3 tok/s | 192.9 GiB | 233.5 tok/s | 38.9 tok/s | 271.5 GiB | — | — |
| **`pool=1536, res=34`** | **270.4 tok/s (`+24.0%`)** | **148.1 GiB (`-55.8%`)** | **245.3 tok/s (`+15.9%`)** | **40.9 tok/s** | **206.5 GiB (`-49.7%`)** | **95.24%** | **52.1 ms** |

### Six Independent Populated Contexts (18/18 Deep Needles, 0 Cross-Session Contamination)

| Workload | Live Populated Tokens | Aggregate Decode | Per-Agent | Jain Fairness | P95 ITL | Needles | Leaks | Min Free VRAM |
|---|---:|---:|---:|---:|---:|---|---:|---:|
| 6 × 32K | 196,608 | 195.5 tok/s | 33.6 tok/s | 0.9995 | 55.5 ms | 6/6 PASS | 0 | 241 MiB |
| 6 × 48K | 294,912 | 213.4 tok/s | 36.1 tok/s | 0.9998 | 50.1 ms | 6/6 PASS | 0 | 236 MiB |
| **6 × 64K** | **393,216** | **216.2 tok/s** | **37.0 tok/s** | **0.9995** | **50.0 ms** | **6/6 PASS** | **0** | **42 MiB** (`gtt_d -109 MiB`) |

### Zero-Sync C++/HIP Residency (`0011`) + Bit-Exact Split Hit/Miss Overlap (`0012`) Progression

Eliminating `selected_experts.cpu()` via Path 3B (`0011`) and overlapping `zc_copy_stream` zero-copy fills (`EXL3_MOE_ZC_BLOCKS=16`) with Hit-Only Gate|Up+Act & Shared MLP (`0012`) lifted `swarm6` (`448K` Q2, `6.75 GiB`, `pool=1536, res=34`, MTP4) past `300+ tok/s` sustained with **10/10 exact SHA-256 parity**:

| Stage / Configuration | 1s 4K | 2s 4K | 4s 4K | 6s 4K | Per-Agent (6s) | P95 ITL (6s) | `6 × 64K` (`393K` live) |
|---|---:|---:|---:|---:|---:|---:|---:|
| Python offload (`0009`, `pool=512, res=0`) | 145.1 | 197.9 | 218.0 | 211.7 | 35.3 | 59.4 ms | 216.2 (`6/6` needles) |
| + Per-layer reservations (`pool=1536, res=34`) | — | — | 270.4 | 245.3 | 40.9 | 52.1 ms | — |
| + Path 3B zero-sync C++/HIP (`0011`) | **205.2** | **278.9** | **329.8** | **295.5** | **49.3** (derived: `295.5 / 6` across 6 streams) | **43.2 ms** | **259.9** (`44.2`/ag, `6/6` needles) |
| + M5 Split Hit/Miss Overlap (`0012`, `b=16`, same-window A/B vs `SPLIT=0` `304.9 / 287.5`) | 183.8* | 270.9* | **336.2** (`320.4`*) | **303.6** (`300.9`*) | **50.6** (`50.2`*) | **41.4 ms** | — |

*\*Baked-in default full `1/2/4/6` confirmation run after 15-minute thermal soak (`gtt_d = -36 MiB`, `swap = 0`, `Jain = 1.0000`).*

### `8 × 64K` (`524K > 458.7K` VRAM) RAM-Tier Overflow & Async GDN Unstash (`0010` + `gdn_restore.py`)

Populating 8 independent `65,536`-token sessions (`524,288` tokens > `458,752` VRAM) with `2,048 MiB` `CPUPageCache`, `2,048 MiB` `RecurrentCache`, `checkpoint_interval=32768`, `EXL3_GDN_ASYNC_FENCE=1`, and **0 disk cache** (`benchmarks/bench_swarm6_ram_tier.py`):

| Re-Queried Session (`65,536` tok) | Before (`ckpt=256`) | **After (`ckpt=32768` + Async GDN)** | Restore Breakdown (`lookup / kv_ram / gdn`) | Needles / Leaks |
|---|---:|---:|---|---|
| `s=0` (RAM-evicted, `256` pages) | 29.54 s TTFT (`0` cached) | **0.348 s TTFT (`85×` faster)** | `204.9 ms` (`95.2 / 53.4 / 56.3 ms`) | PASS / 0 |
| `s=1` (RAM-evicted, `256` pages) | 30.64 s TTFT (`0` cached) | **0.299 s TTFT (`102×` faster)** | `196.5 ms` (`96.8 / 52.8 / 47.0 ms`) | PASS / 0 |
| `s=7` (VRAM-resident) | 31.05 s TTFT (`0` cached) | **0.107 s TTFT (`290×` faster)** | `8.1 ms` (`2.5 / 0.0 / 5.6 ms`) | PASS / 0 |

Totals: `alloc_tier_pages = 512`, `ram_hit_rate = 18.23%`, `3/3` needles PASS, `0` leaks, **`0` bytes SSD written**, `gtt_delta = -144.7 MiB`.

---

## 5. Layer-Ahead Hardware SDMA Prefill Optimization (`0013`) & Right-Sized Profiles

Verified 42K-token prefill progression on RX 9070 XT (`gfx1201`) comparing baseline `swarm6`, shader zero-copy prefetch, and Patch `0013` hardware SDMA double-buffered prefetch (all rows verified with exact greedy SHA-256 `dbfd9e7bab1da13c` unless noted):

| Configuration | Prefill Time | Throughput | Speedup | Exposed DMA | MoE Compute | Min Free VRAM | Notes |
|---|---:|---:|---:|---:|---:|---:|---|
| Baseline `swarm6` (`458K, 6.75G, c=1024, f=512`) | `26.12 s` | **`1,608 tok/s`** | `1.00×` | `10,828 ms` (41.5%) | `7,383 ms` (28.3%) | `169 MiB` | Q2 Attn `3,309 ms` (12.7%), GDN `1,503 ms` (5.8%) |
| Original `swarm6` + Patch `0013` SDMA (`458K, 6.75G, c=1024, f=512`) | `18.23 s` | **`2,304 tok/s`** | **1.43×** | `445 ms` (2.4%) | — | — | `100%` hit, `169.8 tok/s` decode, exact SHA-256 |
| Tuned `262K, 7.25G, c=2048, f=2048` (Patch `0013` OFF) | `15.71 s` | **`2,673 tok/s`** | **1.66×** | `5,156 ms` | `3,732 ms` | `167 MiB` | Exact SHA-256 |
| Tuned `262K, 7.25G, c=2048, f=2048` + Patch `0013` v1 shader ZC (`16` blocks) | `14.59 s` | **`2,878 tok/s`** | **1.79×** | `31.5 ms` | `7,750 ms` | — | WGP contention with 64-block `exl3_moe`, exact SHA-256 |
| **Tuned `262K, 7.25G, c=2048, f=2048` + Patch `0013` Hardware SDMA** | **`11.58 s`** (HIP) / **`11.41 s`** (wall) | **`3,627 tok/s`** (HIP) / **`3,683 tok/s`** (wall) | **2.29×** | **`26.8 ms`** (0.2%) | `4,102 ms` | **`452 MiB`** | `0` evictions, `0` borrows, exact SHA-256 |
| **`deep2` (`slots=2, 327K, 7.10G, c=2048, f=2048`) + Patch `0013` SDMA** | **`11.56 s`** | **`3,634 tok/s`** | — | `32.5 ms` | — | **`492 MiB`** | Exact SHA-256 |
| **`swarm4` (`slots=4, 416K VRAM + 762K RAM = 1.19M warm, c=2048, f=2048`)** | — | **`3,543 tok/s`** (`7.0G`) / **`3,140 tok/s`** (`6.8G`) | — | — | — | `330 MiB` idle / `89 MiB` peak | Live HTTP `52,804`-token prefill, `0` GTT spillover, `100%` prefill hit |

**Multi-stream decode & parity verification under Patch `0013` SDMA:**
- `scale_g280_s6`: **312.6 tok/s**, Jain `0.9999`, P95 `39.2 ms`, `dec_hr=97.1%`, `gtt_d=0`.
- `indep_32k_s6`: **3,733 tok/s** sustained prefill across 6 streams, **6/6 exact stream SHA-256 parity** (`PREFETCH=0` vs `PREFETCH=1`).

---

## 6. Context Cache Restoration

- **RAM-first branch switching (22K × 2, 32K pool):** `75.4–77.1 ms` steady-state, 0 SSD writes.
- **RAM host restore (128K context, 468 pages):** `509.2 ms` (`76.8×` faster than cold prefill, exact parity).
- **Budgeted cross-restart disk restoration (single-open CRC32 `fast_read` + single-fence GDN):** `278.7 ms` at 16K, `324.0 ms` at 32K (`32.5×` faster than cold prefill, exact parity, 0 bytes written on unchanged shutdown).

---

## 7. Phase 3–5 Live Experimental Optimizations & 1.5M–1.93M Swarm Scaling (Measured vs. Projected)

All numbers in sections 7.1–7.3 were **physically measured** on the RX 9070 XT testbed (`Qwen4-35B-A3B EXL3 2.5 bpw`, `32 GiB` host RAM, 6 active slots). Section 7.4 explicitly separates **unmeasured projections**.

### 7.1 Phase 3 Combined Optimization Matrix (`benchmarks/bench_experimental_phase3.py`)

| Configuration | 1s Code | 1s Prose | 2s Agg | 4s Agg | 6s Agg | 16K–128K Prefill | Exact Greedy Parity / Notes |
|---|---:|---:|---:|---:|---:|---:|---|
| Production baseline (`main` `swarm6`) | `211.5` | `93.6` | `162.7` | `208.5` | `159.7` | `3,451–3,693 tok/s` | Baseline SHA-256 `d2894c8ca70bdde2` |
| `hybrid_spec_only` (`EXL3_HYBRID_SPEC=1`) | **`228.1`** (`+7.8%`) | **`112.3`** (`+20.0%`) | **`202.5`** | `198.2` | **`164.2`** | `3,647.6 tok/s` (16K) | Exact SHA-256, `85.6%` lookup accept |
| `all_experimental` (offload, HIP auto-guarded) | **`227.0`** (`+7.3%`) | **`112.6`** | — | — | — | **`3,511–3,677 tok/s`** | Exact SHA-256, `1.969×` GDN compress |
| `resident_hip_and_hybrid` (`EXL3_MOE_OFFLOAD=0`, 32K Q2) | **`237.7`** (`0.186 s` TTFT) | **`133.2`** | — | **`239.7`** | — | **`3,995.8 tok/s`** (16K) | Exact SHA-256; `9` captures, `186` replays (`0.166 ms` avg); isolated steady-state HIP graph A/B: `+73.3%` 1s (`142.5 -> 247.0`), `+11.8%` 4s (`308.3 -> 344.8`) |

### 7.2 Phase 4 & Phase 5 Correctness and KV/GDN Geometry (`benchmarks/bench_experimental_phase4_swarm.py`, `phase5_correctness_and_kv.py`)

- **Measured byte geometry (Qwen4-35B-A3B, 55 archive tensors/page):**
  - `Q2` KV: `4,576 B/tok` VRAM, `4,224 B/tok` RAM (`1,081,344 B/page`).
  - `Q4` KV: `7,392 B/tok` VRAM, `7,040 B/tok` RAM (`1,802,240 B/page`).
  - GDN checkpoint: `32.01 MiB` uncompressed, `17.18 MiB` `int8_per_channel` (`1.969×`), `16.94 MiB` `fp8_e4m3` (`2.000×`).
- **Phase 4 swarm (`6 -> 64` persistent agents, mean `6.45K` tok, `413K` aggregate):** `154/154 (100%)` retrieval, `0` leaks, `0` GTT spillover, verified HTTP `429` + `Retry-After: 30` admission control.
- **Phase 5A correctness matrix (`39,285` actual tokenizer-measured tokens):**

| Variant | 39K Retrieval | 34.5K Needle | Strict Tool Calls (39K) | Turn-2 Wall | Cached Prefix |
|---|---:|---|---:|---:|---:|
| `uncompressed_gdn_q2` | `4/4` | PASS | `2/4` | `0.703 s` | `39,168 / 39,285` (`99.7%`) |
| `int8_gdn_q2` | `4/4` | PASS | `2/4` | `0.914 s` | `39,168 / 39,285` (`99.7%`) |
| `fp8_gdn_q2` | `4/4` | PASS | `2/4` | `0.818 s` | `39,168 / 39,285` (`99.7%`) |
| **`uncompressed_gdn_q4`** | **`4/4`** | **PASS** | **`4/4` (`100%`)** | `0.854 s` | `39,168 / 39,285` (`99.7%`) |

- **Phase 5B progressive RAM KV sweep (`Q2`, 38.9K cached restore, 152 pages):**

| RAM KV Budget | Total Retained Capacity | Batched Async KV DMA | GPU GDN Unstash | Host RAM Free |
|---:|---:|---:|---:|---:|
| `2 GiB` | `770K` tokens | `30.2–32.4 ms` | `5.1–5.9 ms` | `17.28 GiB` |
| `4 GiB` | `1.28M` tokens | `30.2–32.4 ms` | `5.1–5.9 ms` | `15.17 GiB` |
| `6 GiB` | `1.79M` tokens | `30.2–32.4 ms` | `5.1–5.9 ms` | `13.12 GiB` |
| `8 GiB` | `2.30M` tokens | `30.2–32.4 ms` | `5.1–5.9 ms` | `11.06 GiB` |

### 7.3 Phase 5C Long-Context Swarm (`benchmarks/bench_experimental_phase5_1p5m_swarm.py`)

Six active execution slots (`--max-batch 6`), `262K` VRAM Q2 KV + `8 GiB` RAM Q2 KV + `1.5 GiB` `int8_per_channel` GDN checkpoints + `SwarmRestoreManager`, with unique realistic coding histories of `~30,000` **actual tokenizer-measured tokens** per agent and randomized multi-turn switching:

| Swarm Tier | Logical Context | Retained KV | Genuine Cached Restores | Full Re-Prefills | Cached Hit % | Restore Latency (P50 / P95 / P99) | Tool Calls | Leaks | Host RAM Free |
|---|---:|---:|---:|---:|---:|---|---:|---:|---:|
| **`50 × 30K`** | **`1,509,549` tok** | `1,545,728` tok | **`50/50` (`100%`)** | **`0`** | `99.39%` | `4.00 s` / `7.53 s` / `7.81 s` | `13/13` (`100%`) | `0` | `9.86 GiB` |
| **`64 × 30K`** | **`1,934,459` tok** | `1,969,408` tok | **`64/64` (`100%`)** (`192/192` all tiers) | **`0`** | `99.42%` | `4.17 s` / `6.90 s` / `10.72 s` | `48/49` (`98.0%` overall) | `0` | `9.61 GiB` |

*Note: Restore wall-clock latencies above include end-to-end HTTP queueing across 6 concurrent slots, ~180–200 uncached new-turn tokens, KV/GDN DMA (`~35–40 ms`), and generation of the response tokens (`max_tokens=128`).*

### 7.4 Projected Configurations (Not Hardware-Measured)

The following configurations are **arithmetic projections** derived from measured per-token byte densities (`7,040 B/tok` RAM for Q4, `4,224 B/tok` RAM for Q2) and have **not** yet been run end-to-end on hardware:
- **`50 × 30K` with lossless `Q4` KV + uncompressed GDN:** Requires `~10.1 GiB` RAM KV (`1.5M × 7,040 B`) + `~1.6 GiB` GDN (`50 × 32 MiB`), feasible on 32 GiB RAM with higher tool-call precision (`4/4` at 39K vs `2/4` for Q2) at slightly lower total agent headroom.
- **`10 GiB` Q2 RAM KV (~`2.8M` tokens):** Projected ~`85–90 × 30K` agents on 32 GiB RAM while retaining `>= 6–7 GiB` desktop headroom.
- **`3 × 120K` multi-turn warm-RAM switching (`swarm3` + `4–8 GiB` RAM KV):** Projected to hold 3 active 120K VRAM sessions plus 6–16 additional 120K sessions in host RAM (~`120 ms` projected async DMA per 120K restore).
