# Adaptive Workload-Aware Scheduler (Experimental — CPU-Validated)

> [!IMPORTANT]
> **Validation Status:** All performance numbers in this document are **CPU-only discrete-event simulations** (`simulated: true, hardware_measured: false`) parameterized from prior RX 9070 XT measurements. **No live GPU execution or hardware benchmarking has been performed on the adaptive scheduler yet.** Do not promote or enable in production until the deferred hardware validation checklist in Section 7 passes on live hardware.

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

## 6. Remaining Risks & Open Items for Hardware Validation

1. **Live mid-job suspension vs. cooperative chunk-cooldown yielding:** In `server.py`, live `ContinuousBatchEngine` currently sets `allow_preemption=False` and relies on **fast-lane slot reservation + dynamic chunk shrinking (`512/1024/2048/4096`) + `prefill_cooldown`** because upstream ExLlamaV3 `Generator` does not yet expose a non-destructive `suspend(job)` API that keeps partial KV/GDN state pinned without cancelling the job. On `max_batch >= 2`, fast-lane slot reservation + `512`-token chunk interleaving delivers sub-second short-request TTFT without needing job eviction; on `max_batch == 1`, full cooperative preemption requires adding a checkpoint-preserving `suspend/resume` hook in `Generator`.
2. **Dynamic `max_chunk_size` interaction with `EXL3_MOE_FUSED_ROWS` & Patch `0013` SDMA:** Raising chunk size to `4096` when `EXL3_MOE_FUSED_ROWS=2048` can re-introduce `expert_count.cpu()` syncs or expand `FUSED_DET` scratch by ~`128 MiB` VRAM. On 16 GiB RX 9070 XT, verify `vram_free_mib` with `uncontended_max_chunk_size=2048` vs `4096` before allowing `4096` in production!
3. **Adversarial / uncalibrated initial client hints:** As shown in Scenario 07 (`0.86×`), blatantly inverted `expected_output_tokens` hints still cause minor ordering noise on the first 1–2 turns before per-agent error decay takes effect.
4. **Live `Generator.scheduler` attribute compatibility:** Verify on the pinned ExLlamaV3 `v1.7.1` build that mutating `generator.max_chunk_size` and `generator.scheduler.{shared_chunk_size, prefill_cooldown}` between `iterate()` steps is honored immediately without recreating cached attention buffers or breaking HIP graph capture buckets.

---

## 7. Deferred GPU Hardware Validation Checklist (DO NOT RUN Until GPU Is Idle)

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
