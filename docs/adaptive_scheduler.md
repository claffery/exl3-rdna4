# Adaptive Workload-Aware Scheduler (Experimental — CPU-Validated)

> [!NOTE]
> **Validation Status:** This document separates **CPU-only discrete-event simulations** (`simulated: true, hardware_measured: false`, Section 5) from **live AMD Radeon RX 9070 XT hardware A/B measurements** (`hardware_measured: true`, Section 6). The adaptive scheduler remains opt-in (`EXL3_ADAPTIVE_SCHEDULER=0` default) on `experimental` pending explicit authorization to merge into `main`.

---

## 1. Architecture & Safe Cooperative Boundaries

The Adaptive Workload-Aware Scheduler is implemented as a modular, pure-Python scheduling layer behind an explicit opt-in feature flag (`--adaptive-scheduler` / `EXL3_ADAPTIVE_SCHEDULER=1`, default **OFF** so the existing verified scheduler in `server.py` remains the fallback).

```text
HTTP Request (/v1/chat/completions or /v1/completions)
  │  Optional metadata (body or headers): agent_id, priority,
  │  expected_output_tokens, latency_sensitive, preemptible, blocking_dependencies
  ▼
WorkloadCostEstimator (src/exl3_rdna4/workload_estimator.py)
  │  Self-tuning zero-LLM cost model:
  │  • tokenizer prompt_tokens & uncached_tokens
  │  • cache tier (vram_hot / ram_warm / ssd_warm / cold) + KV/GDN restore latency
  │  • online EWMA prefill & decode tok/s + context/batch/spec/MoE/pressure factors
  │  • learned per-agent & per-bucket expected output length (bounded by max_tokens)
  │  • client-hint reliability decay (resilient to mispredicted expected_output_tokens)
  ▼
AdaptiveWorkloadScheduler (src/exl3_rdna4/adaptive_scheduler.py)
  │  Boundary A — Queue Admission (_pop_next_admissible_locked):
  │  • Hybrid SRPT + cache affinity + fast-lane slot reservation + explicit priority
  │  • Dependency DAG ordering (with cycle breaking + upstream blocker boost)
  │  • Continuous aging + hard starvation promotion + per-agent fairness guard
  │  • Memory-pressure admission deferral for cold heavy prefills
  │  • Switching-cost & adaptive dwell-time guards for cooperative yielding
  ▼
CooperativeChunkController (src/exl3_rdna4/adaptive_scheduler.py)
  │  Boundary B — Pre-Generator.iterate() Dynamic Chunk Sizing:
  │  • Selects chunk size in {512, 1024, 2048, 4096} + prefill_cooldown
  │  • Uncontended: retains largest efficient chunk (2048/4096, cooldown=0)
  │  • Contended / interactive pending / high pressure: shrinks to 512/1024 + yields
  │  • ZERO arbitrary GPU kernel interruption — strictly between iterate() steps
  ▼
ContinuousBatchEngine._loop() -> Generator.iterate()
  │  Boundary C — Post-iterate() progress & EOS calibration:
  │  • Live remaining-work updates (update_progress)
  │  • Self-tuning EWMA & predicted-vs-actual error logging (complete_request)
```

### Preserved Invariants
- **Zero GPU kernel interruption:** All scheduling and chunk changes happen strictly between `Generator.iterate()` steps.
- **Preserved KV/GDN/Spec/Cancellation safety:** `SwarmRestoreManager`, `AdaptiveCapacityManager`, `AgentSlotTracker`, shared-prefix queue promotion (`shared_prefix_promotions_total`), and all cancellation/error cleanup paths remain intact.

---

## 2. Configuration & Feature Flags

| Switch | Default | Description |
|---|---:|---|
| `EXL3_ADAPTIVE_SCHEDULER` | `0` | Master opt-in feature flag (`1` enables adaptive scheduler; `0` uses existing scheduler) |
| `--adaptive-scheduler` / `--no-adaptive-scheduler` | `None` (env) | CLI flag on `exl3-rdna4-server` |
| `--max-concurrent-prefills` | `1` | Maximum concurrent heavy cold prefills in active GPU batch |
| `--heavy-prefill-tokens` | `4096` | Uncached token threshold for heavy cold prefill classification |

---

## 3. Optional HTTP Request Metadata (OpenAI-Compatible)

Standard OpenAI clients require **zero** changes; all metadata fields are optional and accepted either in the JSON request body (top-level, `metadata`, or `exl3_scheduling`) or as HTTP headers:

| JSON Field | HTTP Header | Type / Values | Default |
|---|---|---|---|
| `agent_id` | `X-Agent-Id` | string | auto-assigned |
| `priority` | `X-Priority` | int `[-10, 10]` or `"critical"`, `"high"`, `"normal"`, `"low"`, `"background"` | `0` (`"normal"`) |
| `expected_output_tokens` | `X-Expected-Output-Tokens` | positive integer (clamped to `max_tokens`) | learned online |
| `latency_sensitive` | `X-Latency-Sensitive` | boolean | `false` |
| `preemptible` | `X-Preemptible` | boolean | `true` |
| `blocking_dependencies` | `X-Blocking-Dependencies` | list of request/agent IDs (or comma-separated header) | `[]` |

---

## 4. Versioned Telemetry Schema (`/v1/exl3/telemetry`)

Exposed under the additive top-level key `"adaptive_scheduler"` with `"schema_version": "1.0"` (backward-compatible with all existing consumers; when disabled returns `{"schema_version": "1.0", "enabled": false}`):

- `agents`: `{active, queued, suspended, persistent, active_requests, queued_requests, suspended_requests}`
- `active_requests`: per-request `estimated_cost_s`, `remaining_work_s`, `confidence`, `cache_tier`, `priority`, `phase`, `preemption_count`
- `cost_estimator`: `prefill_tps_ewma`, `decode_tps_single_ewma`, `kv_ram_ms_per_1k_ewma`, `gdn_unstash_ms_ewma`, `workload_buckets`, `predicted_vs_actual` (`samples`, `mae_s`, `mape`, `bias_s`, lifetime stats)
- `queue_delays_ms`: `{count, mean, p50, p95, p99, max}`
- `ttft_ms`: `{count, mean, p50, p95, p99, max, short_p95, large_p95}`
- `decisions`: `{total, by_reason, recent}`
- `chunked_prefill`: `{current_chunk_size, current_shared_chunk_size, current_prefill_cooldown, last_reason, decisions_total, yields_total, resumptions_total, chunk_histogram}`
- `cache_affinity`: `{vram_hot_admissions, ram_warm_admissions, cold_admissions, affinity_wins_total}`
- `switching_costs`: `{preemptions_total, rejected_by_cost_total, rejected_by_dwell_total, total_switching_cost_ms}`
- `starvation_prevention`: `{aging_boosts_total, starvation_promotions_total, dependency_boosts_total, dependency_cycles_broken, memory_deferrals_total, max_wait_s, jain_fairness}`
- `priority_distribution`: `{critical, high, normal, low, background}`
- `capacity`: `{max_batch_size, active_slots, fast_lane_reserved_slots, estimated_available_slots, memory_pressure}`

---

## 5. CPU-Only Discrete-Event Simulation Results (Seed 42 — SIMULATED, NOT GPU-MEASURED)

Reproduce via:
```bash
python3 -B benchmarks/sim_adaptive_scheduler.py --seed 42
```

| Scenario | Baseline Short P95 *(sim)* | Adaptive Short P95 *(sim)* | Short P95 Speedup *(sim)* | Baseline TTFT P95 *(sim)* | Adaptive TTFT P95 *(sim)* | Switches | Jain |
|---|---:|---:|---:|---:|---:|---:|---:|
| `01_120k_cold_then_short_200` | `36,174.3 ms` | **`520.0 ms`** | **`69.57×`** | `36,503.0 ms` | `36,412.2 ms` | `1` | `0.9837` |
| `02_6_coding_agents_interactive` | `14,119.1 ms` | **`2,435.5 ms`** | **`5.80×`** | `52,498.1 ms` | `66,336.4 ms` | `0` | `0.7337` |
| `03_mixed_warm_cold_4k_120k` | `12,647.3 ms` | **`3,807.0 ms`** | **`3.32×`** | `56,429.4 ms` | `85,542.3 ms` | `0` | `0.7582` |
| `04_64_persistent_agents_6_slots` | `88,857.5 ms` | **`25,640.6 ms`** | **`3.47×`** | `87,211.4 ms` | **`57,399.2 ms`** | `2` | `1.0000` |
| `05_continuous_short_vs_long` | `18,151.6 ms` | **`1,839.5 ms`** | **`9.87×`** | `40,033.9 ms` | `66,719.5 ms` | `0` | `0.5867` |
| `06_dependency_blocked_agents` | `31,214.8 ms` | **`24,826.0 ms`** | **`1.26×`** | `33,404.0 ms` | **`32,173.1 ms`** | `0` | `0.7523` |
| `07_mispredicted_request_costs` | `16,024.3 ms` | `18,608.8 ms` | `0.86×`* | `13,769.5 ms` | `16,847.8 ms` | `1` | `0.5795` |
| `08_cancel_disconnect_mem_pressure` | `16,904.2 ms` | **`2,417.0 ms`** | **`6.99×`** | `102,621.8 ms` | `119,239.9 ms` | `0` | `0.8991` |
| `09_arrival_burst_overload` | `20,943.4 ms` | **`4,432.8 ms`** | **`4.72×`** | `87,896.7 ms` | `110,812.1 ms` | `1` | `0.5888` |
| `10_randomized_stress_concurrency` | `271,809.9 ms` | **`51,984.0 ms`** | **`5.23×`** | `271,186.1 ms` | **`253,618.0 ms`** | `3` | `0.7050` |

*\*Scenario 07 intentionally feeds 100% 10×-inverted client hints on every turn; the online hint-error tracker detects and discounts mispredicting agents after initial warm-up turns.*

### Simulated Acceptance Gates (All 4 PASS in CPU Simulation)
- **Short-request P95 under heavy prefill contention (`>= 5×` target):** **`69.57×`** (Scenario 1) and **`9.87×`** (Scenario 5) — **PASS (simulated)**
- **Uncontended prefill throughput retention (`>= 95%` target):** **`100.96%`** (`3,319.68` vs `3,287.96 tok/s`, using `4096` uncontended chunks) — **PASS (simulated)**
- **Large-request starvation:** **`0` starvation events** — **PASS (simulated)**
- **State-machine & resource invariants:** **`0` leaks, `0` invalid state transitions, `0` deadlocks, `0` dependency violations** — **PASS (simulated)**

---

## 6. Live RX 9070 XT Hardware A/B Measurements (`hardware_measured: true`)

Measured on an isolated **AMD Radeon RX 9070 XT (16 GiB VRAM, `gfx1201`)** running `Qwen4-35B-A3B-EXL3` (`swarm6`: `--ctx 262144 --kv 2 --mtp 4 --max-batch 6 --chunk 2048 --shared-chunk 1024 --prefill-cooldown 6`, Patch `0013` SDMA enabled) via `benchmarks/bench_adaptive_scheduler_gpu.py`.

### 6.1 Pass A (Baseline `EXL3_ADAPTIVE_SCHEDULER=0`) vs. Pass B (Adaptive `--adaptive-scheduler`)

| Gate / Metric (Live RX 9070 XT) | Baseline (`0`) | **Adaptive (`1`)** | Live Result |
|---|---:|---:|---|
| **Gate 1 — 63.9K Uncontended Prefill** | `24.34 s` (`2,626.6 tok/s`, Pass A1)* | **`22.26 s` (`2,872.0 tok/s`)** | **`109.3%`** of clean baseline (`>= 95%` PASS), exact SHA-256 `17a27ff1da12b705`, needle **PASS** |
| **Gate 2 — 63.9K + 8 Short (Short TTFT P50 / P95)** | `1.655 s` / `2.191 s` | **`1.102 s` / `1.253 s`** | **`1.75×` lower P95 TTFT** (`1.81×` P95 wall `2.266 → 1.254 s`), heavy wall `21.23 → 21.39 s` (`+0.76%`), exact SHA-256 `4d0424d2cf9cf276` |
| **Gate 3 — Heavy Burst 2×32K + 12 Short (Short TTFT P50 / P95)** | `2.143 s` / `3.215 s` | **`1.265 s` / `1.588 s`** | **`2.02×` lower P95 TTFT** (`1.87×` P95 wall `3.712 → 1.989 s`), all heavy needles **PASS** |
| **Gate 4 — 63.7K Warm Cache Restore** | `0.388 s` TTFT / `0.482 s` wall | **`0.381 s` TTFT / `0.438 s` wall** | `63,744` cached tokens, needle **PASS** |
| **Gate 5 — Mid-Stream Cancellation Cleanup** | `0` busy slots | **`0` busy slots** | **PASS (0 leaks)** |
| **Cost Estimator Accuracy (`mae_s`)** | — | **`0.795 s` MAE** (`2,627 tok/s` EWMA) | Down `21×` after post-warmup calibration reset |
| **Live Dynamic Chunk Histogram** | Static `2048/1024` | **`{"512": 8, "1024": 25, "2048": 89}`** | Verified live `512 ↔ 1024 ↔ 2048` + `yields=1, resumptions=1` |
| **VRAM / GTT / Swap** | `73.5 MiB` free, `200.5 MiB` GTT, `1,132 MiB` swap | **`94.0 MiB` free, `202.2 MiB` GTT, `0.0 MiB` swap** | **0 GTT spillover, 0 swap** |

*\*In Pass A2, baseline Gate 1 incurred `1,132 MiB` host swap (`32.97 s`, `1,939 tok/s`); comparing against Pass A1's clean `0`-swap run (`24.34 s`, `2,626.6 tok/s`) still yields `109.3%` throughput retention for Adaptive.*

### 6.2 Live Dependency DAG & 6-Agent Multi-Turn Mixed Coding Soak (Adaptive)
- **Live HTTP Dependency DAG (`blocking_dependencies: ["dag-planner"]`):** Upstream finished at `6.561 s`, downstream completed at `6.701 s` (`ordered_correctly: true`, `16` deferred ticks while waiting on dependency, `upstream_needle_pass: true`).
- **6-Agent × 3-Turn Coding Soak + 12 Interactive Short Bursts (`44.83 s` wall):**
  - `18/18 (100%)` agent needles PASS; `12/12 (100%)` Turn-2/3 cached prefix hits.
  - `12/12` short interactive queries: `P50 = 1.012 s`, `P95 = 1.391 s`.
  - Live chunk histogram: `{"512": 45, "1024": 54, "2048": 10}`; `queue_aging = 4`, `starvation_prevention = 1`; `cost_estimator.mae_s = 0.768 s`.
  - `0` errors, `0` busy slots / active / queued requests after completion, `vram_free_after_mib = 110.4 MiB`, `gtt_delta_mib = +0.4 MiB`.

### 6.3 Remaining Caveats & Differences vs. Simulation
1. **Live `max_batch=6` speedup (`1.75×–2.02×`) vs. simulated `5×–69×`:** Baseline `swarm6` already includes `max_concurrent_prefills=1`, warm bypass, and `shared_chunk=1024 / prefill_cooldown=6`, so live baseline short P95 was `2.19–3.22 s` (blocked by 1–2 chunks rather than a full 33 s cold prefill). The largest `>5×` live wins occur on saturated low-batch / single-slot profiles or when a non-destructive `Generator.suspend(job)` hook is added to upstream ExLlamaV3.
2. **Live `chunk` ceiling:** `server.py` intentionally clamps `max_chunk_size <= self._base_chunk_size` (`2048` on `swarm6`) so live chunks never exceed `EXL3_MOE_FUSED_ROWS=2048` or pre-allocated model workspaces.
3. **Adversarial initial hints:** Blatantly inverted client `expected_output_tokens` hints cause ~16% short-latency drag on the first 1–2 turns before online hint-error decay converges (Scenario 07).

---

## 7. Reproducible GPU Hardware Validation Procedure

When the RX 9070 XT is idle (`>= 15,000 MiB` free VRAM, no competing GPU workload):

1. **Baseline Pass A (`EXL3_ADAPTIVE_SCHEDULER=0`):**
   - Start `exl3-rdna4-server` on an isolated test port (e.g., `:8082`, keeping production `:8081` untouched or using a controlled maintenance window) with `swarm6` settings (`--ctx 262144 --kv 2 --mtp 4 --max-batch 6 --chunk 2048`).
   - Run:
     ```bash
     python3 benchmarks/bench_adaptive_scheduler_gpu.py \
       --url http://127.0.0.1:8082 \
       --heavy-tokens 32768 --short-burst 8 \
       --out /tmp/hw_sched_baseline.json
     ```
2. **Adaptive Pass B (`EXL3_ADAPTIVE_SCHEDULER=1 --adaptive-scheduler`):**
   - Restart the test server with identical flags plus `--adaptive-scheduler`.
   - Run:
     ```bash
     python3 benchmarks/bench_adaptive_scheduler_gpu.py \
       --url http://127.0.0.1:8082 \
       --heavy-tokens 32768 --short-burst 8 \
       --out /tmp/hw_sched_adaptive.json
     ```
3. **Verify All Hardware Gates:**
   - [ ] **Uncontended prefill parity:** Pass B `1_uncontended_prefill.approx_prefill_tps >= 0.95 ×` Pass A.
   - [ ] **Mixed-workload TTFT & short P95:** Verify real hardware short-request TTFT / wall speedup under active 32K–120K cold prefill.
   - [ ] **Cooperative chunk histogram:** Confirm `telemetry_after.adaptive_scheduler.chunked_prefill.chunk_histogram` dynamically transitions between `512`/`1024` during contention and `2048` when uncontended.
   - [ ] **Output parity & retrieval accuracy:** Confirm identical `greedy_sha256` hashes between Pass A and Pass B and `needle_pass: true` on Gates 1, 2, and 4.
   - [ ] **Cache restoration overhead:** Confirm Gate 4 reports `cached_tokens > 30000` and fast `context_restore` latency with zero GPU event ordering errors (`SwarmRestoreManager` clean).
   - [ ] **Cancellation & memory stability:** Confirm `busy_slots_after_cancel == 0`, `gtt_used_mib` does not spike, `vram_free_mib >= 128 MiB`, and `active_requests == 0` after completion.
   - [ ] **Sustained soak:** Run a 15-minute mixed 6-agent + short-interactive soak test monitoring `/v1/exl3/telemetry` for `mae_s` convergence, zero memory leaks, and zero scheduler stalls.
   - [ ] **Restore production `:8081`** and report measured hardware results separately from CPU simulations before considering any merge into `main`.
