#!/usr/bin/env python3
"""Deterministic CPU-only discrete-event simulator for EXL3 scheduling evaluation.

IMPORTANT: All metrics produced by this module are CPU-simulated estimates
parameterized from prior RX 9070 XT measurements (see docs/benchmarking.md).
They are NOT live hardware measurements and must never be presented as such.

Compares:
  - ``baseline``: Existing ContinuousBatchEngine admission policy (warm vs. heavy
    binary split, static chunk=2048, no SRPT output-length model, no fast-lane
    reservation, no cooperative chunk-boundary yielding, no dependency boost).
  - ``adaptive``: AdaptiveWorkloadScheduler + WorkloadCostEstimator +
    CooperativeChunkController (512/1024/2048/4096 dynamic chunks, SRPT,
    cache affinity, fast-lane reservation, dependency boost, queue aging,
    switching-cost-aware cooperative yielding, and memory-pressure control).

Runs all 10 required validation scenarios with fixed seeds and strict state-machine
invariant verification (zero resource leaks, zero deadlocks, zero invalid transitions).
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass, field
import json
import math
from pathlib import Path
import random
import sys
from typing import Any

# Allow standalone script execution from repository root without editable install
_SRC_DIR = Path(__file__).resolve().parents[1] / "src"
if str(_SRC_DIR) not in sys.path:
    sys.path.insert(0, str(_SRC_DIR))

from exl3_rdna4.adaptive_scheduler import (
    AdaptiveWorkloadScheduler,
    CooperativeChunkController,
    RequestMetadata,
    SchedulerConfig,
)
from exl3_rdna4.workload_estimator import EstimatorConfig, RequestCostInput, WorkloadCostEstimator


# ---------------------------------------------------------------------------
# Measured RX 9070 XT hardware model constants (for CPU simulation only)
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class SimHardwareProfile:
    """Simulated RX 9070 XT parameters calibrated to recorded Phase 3-5 measurements."""

    max_batch_size: int = 6
    prefill_tps_4096: float = 3640.0
    decode_tps_single: float = 211.0
    kv_ram_ms_per_1k: float = 0.85
    kv_ssd_ms_per_1k: float = 6.0
    gdn_unstash_ms: float = 6.0
    vram_hot_restore_ms: float = 2.0
    baseline_chunk_size: int = 2048
    heavy_prefill_tokens: int = 4096
    vram_kv_budget_tokens: int = 262144  # 256K VRAM KV pool (swarm6)

    def chunk_prefill_efficiency(self, chunk_size: int) -> float:
        if chunk_size >= 4096:
            return 1.00
        if chunk_size >= 2048:
            return 0.99
        if chunk_size >= 1024:
            return 0.93
        return 0.85

    def prefill_rate_tps(self, chunk_size: int, prompt_tokens: int, pressure: float) -> float:
        ctx_pen = 1.0 + 0.0008 * (prompt_tokens / 1000.0)
        pres_pen = 1.0 + (0.45 * max(0.0, pressure - 0.5))
        return (self.prefill_tps_4096 * self.chunk_prefill_efficiency(chunk_size)) / (ctx_pen * pres_pen)

    def decode_rate_per_stream_tps(self, active_decodes: int, prompt_tokens: int, pressure: float) -> float:
        b = max(1, active_decodes)
        batch_scale = 1.0 / (1.0 + 0.42 * (b - 1))
        ctx_pen = 1.0 + 0.0025 * (prompt_tokens / 1000.0)
        pres_pen = 1.0 + (0.45 * max(0.0, pressure - 0.5))
        return max(12.0, (self.decode_tps_single * batch_scale) / (ctx_pen * pres_pen))

    def restore_time_s(self, cached_tokens: int, cache_tier: str) -> float:
        if cached_tokens <= 0 or cache_tier == "cold":
            return 0.0
        if cache_tier == "vram_hot":
            return self.vram_hot_restore_ms / 1000.0
        if cache_tier == "ram_warm":
            return ((cached_tokens / 1000.0) * self.kv_ram_ms_per_1k + self.gdn_unstash_ms) / 1000.0
        return ((cached_tokens / 1000.0) * self.kv_ssd_ms_per_1k + self.gdn_unstash_ms * 1.5) / 1000.0


@dataclass
class SimRequestSpec:
    """Deterministic workload event specification."""

    req_id: str
    arrival_s: float
    prompt_tokens: int
    uncached_tokens: int
    max_tokens: int
    actual_output_tokens: int
    cache_tier: str = "cold"
    agent_id: str | None = None
    priority: int = 0
    expected_output_tokens: int | None = None
    latency_sensitive: bool = False
    preemptible: bool = True
    blocking_dependencies: tuple[str, ...] = ()
    is_short: bool = False
    deadline_s: float | None = None
    cancel_after_s: float | None = None
    workload_type: str | None = None


@dataclass
class _SimJob:
    spec: SimRequestSpec
    state: str = "pending_arrival"  # pending_arrival | queued | active | suspended | completed | cancelled
    admitted_at: float | None = None
    first_token_at: float | None = None
    completed_at: float | None = None
    restore_remaining_s: float = 0.0
    prefill_done_tokens: int = 0
    decode_done_tokens: float = 0.0
    prefill_time_s: float = 0.0
    decode_time_s: float = 0.0
    restore_time_s: float = 0.0
    switches: int = 0
    last_admitted_at: float | None = None
    predicted_total_s: float | None = None


@dataclass
class PressureWindow:
    start_s: float
    end_s: float
    pressure: float


@dataclass
class ScenarioSpec:
    name: str
    description: str
    requests: list[SimRequestSpec]
    hardware: SimHardwareProfile = field(default_factory=SimHardwareProfile)
    pressure_windows: list[PressureWindow] = field(default_factory=list)


def _pct(vals: list[float], p: float) -> float:
    if not vals:
        return 0.0
    s = sorted(vals)
    idx = (len(s) - 1) * max(0.0, min(100.0, p)) / 100.0
    lo = int(idx)
    hi = min(len(s) - 1, lo + 1)
    f = idx - lo
    return s[lo] * (1.0 - f) + s[hi] * f


def _jain(vals: list[float]) -> float:
    pos = [v for v in vals if v > 0]
    if len(pos) < 2:
        return 1.0
    s1 = sum(pos)
    s2 = sum(v * v for v in pos)
    return (s1 * s1) / (len(pos) * s2) if s2 > 0 else 1.0


class _ManualClock:
    def __init__(self, t: float = 0.0) -> None:
        self.t = t

    def __call__(self) -> float:
        return self.t


# ---------------------------------------------------------------------------
# Discrete-Event Engine (Baseline vs. Adaptive)
# ---------------------------------------------------------------------------


def simulate_scenario(scenario: ScenarioSpec, *, mode: str) -> dict[str, Any]:
    """Run one deterministic discrete-event simulation for ``mode in ('baseline', 'adaptive')``."""
    if mode not in ("baseline", "adaptive"):
        raise ValueError(f"invalid mode: {mode!r}")

    hw = scenario.hardware
    clock = _ManualClock(0.0)
    jobs: dict[str, _SimJob] = {spec.req_id: _SimJob(spec=spec) for spec in scenario.requests}
    pending_arrivals = sorted(scenario.requests, key=lambda r: (r.arrival_s, r.req_id))
    arr_idx = 0

    # State sets (disjoint invariants checked every step!)
    queued: list[str] = []
    active: list[str] = []
    suspended: list[str] = []
    completed: set[str] = set()
    cancelled: set[str] = set()
    completed_agent_keys: set[str] = set()

    # Invariant counters
    invalid_transitions = 0
    dependency_violations = 0
    context_switches = 0
    starvation_events = 0
    prefill_tokens_done_total = 0
    prefill_time_total_s = 0.0
    decode_tokens_done_total = 0
    cache_hits = 0
    cache_total = 0

    # Adaptive scheduler (only used in mode == 'adaptive')
    asched: AdaptiveWorkloadScheduler | None = None
    if mode == "adaptive":
        asched = AdaptiveWorkloadScheduler(
            SchedulerConfig(
                max_batch_size=hw.max_batch_size,
                max_concurrent_prefills=1,
                fast_lane_reserved_slots=1 if hw.max_batch_size >= 2 else 0,
                heavy_prefill_tokens=hw.heavy_prefill_tokens,
                starvation_threshold_s=22.0,
                base_min_dwell_s=0.35,
                min_remaining_to_preempt_s=1.5,
            ),
            estimator=WorkloadCostEstimator(
                EstimatorConfig(
                    initial_prefill_tps=hw.prefill_tps_4096,
                    initial_decode_tps_single=hw.decode_tps_single,
                    initial_kv_ram_ms_per_1k=hw.kv_ram_ms_per_1k,
                    initial_gdn_unstash_ms=hw.gdn_unstash_ms,
                ),
                clock=clock,
            ),
            chunk_controller=CooperativeChunkController(
                min_chunk_size=512,
                max_chunk_size=2048,
                uncontended_max_chunk_size=4096,
            ),
            clock=clock,
        )

    # Track LRU VRAM resident agents for cache-hit simulation (used in multi-agent tiers)
    vram_resident_agents: list[str] = []
    max_vram_agents = max(1, hw.vram_kv_budget_tokens // 30000)

    def _current_pressure(t: float) -> float:
        p = 0.1
        for win in scenario.pressure_windows:
            if win.start_s <= t <= win.end_s:
                p = max(p, win.pressure)
        return p

    def _resolve_tier_at_arrival(spec: SimRequestSpec) -> str:
        nonlocal cache_hits, cache_total
        cache_total += 1
        tier = spec.cache_tier
        if spec.agent_id and spec.uncached_tokens < spec.prompt_tokens:
            if spec.agent_id in vram_resident_agents:
                tier = "vram_hot"
            elif tier == "vram_hot":
                tier = "ram_warm"
        if tier in ("vram_hot", "ram_warm", "ssd_warm"):
            cache_hits += 1
        return tier

    def _touch_vram_agent(agent_id: str | None) -> None:
        if not agent_id:
            return
        if agent_id in vram_resident_agents:
            vram_resident_agents.remove(agent_id)
        vram_resident_agents.append(agent_id)
        while len(vram_resident_agents) > max_vram_agents:
            vram_resident_agents.pop(0)

    def _deps_satisfied_baseline(spec: SimRequestSpec) -> bool:
        if not spec.blocking_dependencies:
            return True
        # Baseline enforces dependency order only if upstream is still live (with cycle safety)
        for dep in spec.blocking_dependencies:
            if dep in jobs and dep not in completed and dep not in cancelled:
                # Avoid deadlock on cyclic baseline deps by ignoring cycle if upstream also waits on us
                up_deps = jobs[dep].spec.blocking_dependencies
                if spec.req_id in up_deps and (spec.arrival_s, spec.req_id) < (jobs[dep].spec.arrival_s, dep):
                    continue
                return False
            # Also check agent_id matches
            for other_id, oj in jobs.items():
                if other_id != spec.req_id and oj.spec.agent_id == dep and other_id not in completed and other_id not in cancelled:
                    if oj.spec.arrival_s <= spec.arrival_s:
                        return False
        return True

    def _transition(job: _SimJob, expected_from: tuple[str, ...], to_state: str) -> None:
        nonlocal invalid_transitions
        if job.state not in expected_from:
            invalid_transitions += 1
        job.state = to_state

    def _cancel_expired(now: float) -> None:
        for rid in list(queued) + list(active) + list(suspended):
            j = jobs[rid]
            if j.spec.cancel_after_s is not None and (now - j.spec.arrival_s) >= j.spec.cancel_after_s:
                if rid in queued:
                    queued.remove(rid)
                if rid in active:
                    active.remove(rid)
                if rid in suspended:
                    suspended.remove(rid)
                _transition(j, ("queued", "active", "suspended"), "cancelled")
                j.completed_at = now
                cancelled.add(rid)
                if asched is not None:
                    asched.cancel_request(rid, now=now)

    def _admit_baseline(now: float) -> None:
        nonlocal dependency_violations
        while len(active) < hw.max_batch_size and queued:
            active_heavy = sum(
                1
                for rid in active
                if (jobs[rid].spec.uncached_tokens - jobs[rid].prefill_done_tokens) >= hw.heavy_prefill_tokens
            )
            can_heavy = active_heavy < 1
            eligible = [rid for rid in queued if _deps_satisfied_baseline(jobs[rid].spec)]
            if not eligible:
                break
            warm = [
                rid for rid in eligible if jobs[rid].spec.uncached_tokens < hw.heavy_prefill_tokens
            ]
            heavy = [
                rid for rid in eligible if jobs[rid].spec.uncached_tokens >= hw.heavy_prefill_tokens
            ]
            chosen: str | None = None
            if can_heavy and heavy:
                starving = [rid for rid in heavy if (now - jobs[rid].spec.arrival_s) >= 30.0]
                if starving and warm:
                    chosen = min(starving, key=lambda r: (jobs[r].spec.arrival_s, r))
            if chosen is None and warm:
                chosen = min(
                    warm,
                    key=lambda r: (
                        0 if jobs[r].spec.cache_tier == "vram_hot" else 1,
                        jobs[r].spec.uncached_tokens - (now - jobs[r].spec.arrival_s) * 500.0,
                        r,
                    ),
                )
            elif chosen is None and can_heavy and heavy:
                chosen = min(
                    heavy,
                    key=lambda r: (
                        jobs[r].spec.uncached_tokens - (now - jobs[r].spec.arrival_s) * 2000.0,
                        r,
                    ),
                )
            if chosen is None:
                break
            queued.remove(chosen)
            j = jobs[chosen]
            _transition(j, ("queued",), "active")
            if j.admitted_at is None:
                j.admitted_at = now
                j.restore_remaining_s = hw.restore_time_s(
                    max(0, j.spec.prompt_tokens - j.spec.uncached_tokens),
                    j.spec.cache_tier,
                )
            j.last_admitted_at = now
            active.append(chosen)
            _touch_vram_agent(j.spec.agent_id)

    def _admit_adaptive(now: float, pressure: float) -> None:
        nonlocal context_switches
        assert asched is not None
        # Attempt admissions and safe cooperative chunk-boundary yields
        for _ in range(hw.max_batch_size + 2):
            if not queued and not suspended:
                break
            dec = asched.select_next(
                now=now,
                memory_pressure=pressure,
                available_batch_slots=max(0, hw.max_batch_size - len(active)),
                allow_preemption=True,
            )
            if dec.action == "admit" and dec.request_id is not None:
                rid = str(dec.request_id)
                j = jobs[rid]
                was_susp = rid in suspended
                if rid in queued:
                    queued.remove(rid)
                if rid in suspended:
                    suspended.remove(rid)
                _transition(j, ("queued", "suspended"), "active")
                if j.admitted_at is None:
                    j.admitted_at = now
                    j.restore_remaining_s = hw.restore_time_s(
                        max(0, j.spec.prompt_tokens - j.spec.uncached_tokens),
                        j.spec.cache_tier,
                    )
                elif was_susp:
                    # Resuming from cooperative chunk yield pays lightweight restore overhead
                    j.restore_remaining_s = max(j.restore_remaining_s, dec.estimated_switching_cost_s)
                j.last_admitted_at = now
                active.append(rid)
                _touch_vram_agent(j.spec.agent_id)
            elif dec.action == "preempt_and_admit" and dec.request_id is not None and dec.preempt_victim_id is not None:
                v_rid = str(dec.preempt_victim_id)
                n_rid = str(dec.request_id)
                vj = jobs[v_rid]
                nj = jobs[n_rid]
                active.remove(v_rid)
                _transition(vj, ("active",), "suspended")
                vj.switches += 1
                suspended.append(v_rid)
                context_switches += 1

                if n_rid in queued:
                    queued.remove(n_rid)
                if n_rid in suspended:
                    suspended.remove(n_rid)
                _transition(nj, ("queued", "suspended"), "active")
                if nj.admitted_at is None:
                    nj.admitted_at = now
                    nj.restore_remaining_s = hw.restore_time_s(
                        max(0, nj.spec.prompt_tokens - nj.spec.uncached_tokens),
                        nj.spec.cache_tier,
                    )
                else:
                    nj.restore_remaining_s = max(nj.restore_remaining_s, dec.estimated_switching_cost_s)
                nj.last_admitted_at = now
                active.append(n_rid)
                _touch_vram_agent(nj.spec.agent_id)
            else:
                break

    # Main discrete-event loop (capped at 500,000 steps to detect deadlocks cleanly)
    max_steps = 500_000
    steps = 0
    deadlock_detected = False
    decode_steps_since_prefill = 0
    baseline_cooldown = 1

    while len(completed) + len(cancelled) < len(jobs):
        steps += 1
        if steps > max_steps:
            deadlock_detected = True
            break

        # 1. Admit newly arrived requests up to clock.t
        while arr_idx < len(pending_arrivals) and pending_arrivals[arr_idx].arrival_s <= clock.t + 1e-9:
            sp = pending_arrivals[arr_idx]
            arr_idx += 1
            tier = _resolve_tier_at_arrival(sp)
            # Update effective tier on job spec copy via attribute
            j = jobs[sp.req_id]
            j.spec = SimRequestSpec(**{**sp.__dict__, "cache_tier": tier})
            _transition(j, ("pending_arrival",), "queued")
            queued.append(sp.req_id)
            if asched is not None:
                rec = asched.register_request(
                    RequestCostInput(
                        request_id=sp.req_id,
                        prompt_tokens=sp.prompt_tokens,
                        uncached_tokens=sp.uncached_tokens,
                        max_tokens=sp.max_tokens,
                        cache_tier=tier,
                        agent_id=sp.agent_id,
                        workload_type=sp.workload_type,
                        expected_output_tokens=sp.expected_output_tokens,
                        active_batch_size=max(1, len(active) + 1),
                        memory_pressure=_current_pressure(clock.t),
                        latency_sensitive=sp.latency_sensitive,
                    ),
                    RequestMetadata(
                        agent_id=sp.agent_id,
                        priority=sp.priority,
                        expected_output_tokens=sp.expected_output_tokens,
                        latency_sensitive=sp.latency_sensitive,
                        preemptible=sp.preemptible,
                        blocking_dependencies=sp.blocking_dependencies,
                        workload_type=sp.workload_type,
                    ),
                    now=clock.t,
                )
                j.predicted_total_s = rec.estimate.total_cost_s

        # 2. Process cancellations
        _cancel_expired(clock.t)

        # 3. Admission / cooperative preemption at current boundary
        pressure = _current_pressure(clock.t)
        if mode == "baseline":
            _admit_baseline(clock.t)
        else:
            _admit_adaptive(clock.t, pressure)

        # 4. If nothing active, jump straight to next arrival (or detect deadlock)
        if not active:
            if arr_idx < len(pending_arrivals):
                clock.t = pending_arrivals[arr_idx].arrival_s
                continue
            # Check if queued jobs have pending cancellations or are deadlocked
            next_cancel = min(
                (
                    jobs[r].spec.arrival_s + jobs[r].spec.cancel_after_s
                    for r in queued + suspended
                    if jobs[r].spec.cancel_after_s is not None
                ),
                default=None,
            )
            if next_cancel is not None and next_cancel > clock.t:
                clock.t = next_cancel
                continue
            deadlock_detected = True
            break

        # 5. Execute ONE GPU iteration step (either restore, one prefill chunk, or decode batch step)
        # First drain any pending async restore overhead on newly admitted jobs
        restoring = [rid for rid in active if jobs[rid].restore_remaining_s > 1e-9]
        if restoring:
            # Batched async restore overlaps across concurrent slots; take max/min step cleanly
            dt = max(jobs[rid].restore_remaining_s for rid in restoring)
            clock.t += dt
            for rid in restoring:
                j = jobs[rid]
                j.restore_time_s += j.restore_remaining_s
                j.restore_remaining_s = 0.0
            continue

        prefilling = [rid for rid in active if jobs[rid].prefill_done_tokens < jobs[rid].spec.uncached_tokens]
        decoding = [rid for rid in active if jobs[rid].prefill_done_tokens >= jobs[rid].spec.uncached_tokens]

        if mode == "adaptive":
            assert asched is not None
            chunk_dec = asched.select_chunk_policy(memory_pressure=pressure, cache_pressure=0.0)
            chunk_sz = chunk_dec.chunk_size
            cooldown_req = chunk_dec.prefill_cooldown
        else:
            chunk_sz = hw.baseline_chunk_size
            cooldown_req = baseline_cooldown

        # Decide whether this GPU step runs a prefill chunk or a decode batch round
        run_prefill = bool(prefilling) and (not decoding or decode_steps_since_prefill >= cooldown_req)

        if run_prefill:
            # In adaptive mode, short active prefills (<=1024 remaining tokens) jump ahead of
            # long active prefills so interactive turns finish immediately; among heavy prefills,
            # oldest-admitted runs first to prevent heavy-on-heavy starvation.
            if mode == "adaptive":
                short_prefills = [
                    r for r in prefilling if (jobs[r].spec.uncached_tokens - jobs[r].prefill_done_tokens) <= 1024
                ]
                if short_prefills:
                    target_rid = min(
                        short_prefills,
                        key=lambda r: (
                            jobs[r].spec.uncached_tokens - jobs[r].prefill_done_tokens,
                            jobs[r].spec.arrival_s,
                        ),
                    )
                else:
                    target_rid = min(prefilling, key=lambda r: (jobs[r].spec.arrival_s, r))
            else:
                target_rid = prefilling[0]

            j = jobs[target_rid]
            rem = j.spec.uncached_tokens - j.prefill_done_tokens
            step_toks = min(rem, chunk_sz)
            rate = hw.prefill_rate_tps(chunk_sz, j.spec.prompt_tokens, pressure)
            dt = float(step_toks) / rate
            clock.t += dt
            j.prefill_done_tokens += step_toks
            j.prefill_time_s += dt
            prefill_tokens_done_total += step_toks
            prefill_time_total_s += dt
            decode_steps_since_prefill = 0

            if asched is not None:
                cached = max(0, j.spec.prompt_tokens - j.spec.uncached_tokens)
                asched.update_progress(
                    target_rid,
                    prompt_tokens_processed=cached + j.prefill_done_tokens,
                    decoded_tokens=int(j.decode_done_tokens),
                    active_batch_size=len(active),
                    memory_pressure=pressure,
                    now=clock.t,
                )
        else:
            # Run decode step across all active decoding streams concurrently
            # Step duration = time for 1 token round (or MTP~2 tokens/step) bounded by next arrival
            n_dec = len(decoding)
            # Small quantum (4 decode tokens or until shortest finishes) to keep arrivals responsive
            per_stream_rates = {
                rid: hw.decode_rate_per_stream_tps(n_dec, jobs[rid].spec.prompt_tokens, pressure)
                for rid in decoding
            }
            step_dts = []
            for rid in decoding:
                j = jobs[rid]
                rem_out = max(0.0, float(j.spec.actual_output_tokens) - j.decode_done_tokens)
                # Emit 1 token immediately if first token not yet emitted, else up to 4 tokens per round
                tok_quantum = 1.0 if j.first_token_at is None else min(4.0, rem_out)
                step_dts.append(max(1e-4, tok_quantum / per_stream_rates[rid]))
            dt = min(step_dts)
            # Snap cleanly to next arrival if it falls inside this quantum (keeps arrival timing exact)
            if arr_idx < len(pending_arrivals):
                until_arr = pending_arrivals[arr_idx].arrival_s - clock.t
                if 1e-4 < until_arr < dt:
                    dt = until_arr

            clock.t += dt
            decode_steps_since_prefill += 1
            for rid in list(decoding):
                j = jobs[rid]
                gained = per_stream_rates[rid] * dt
                prev_int = int(j.decode_done_tokens)
                j.decode_done_tokens = min(float(j.spec.actual_output_tokens), j.decode_done_tokens + gained)
                j.decode_time_s += dt
                new_int = int(math.floor(j.decode_done_tokens + 1e-9))
                if new_int > prev_int:
                    decode_tokens_done_total += (new_int - prev_int)
                if j.first_token_at is None and j.decode_done_tokens >= 0.999:
                    j.first_token_at = clock.t
                if asched is not None:
                    asched.update_progress(
                        rid,
                        prompt_tokens_processed=j.spec.prompt_tokens,
                        decoded_tokens=max(1 if j.first_token_at is not None else 0, new_int),
                        active_batch_size=len(active),
                        memory_pressure=pressure,
                        now=clock.t,
                    )
                if j.decode_done_tokens >= float(j.spec.actual_output_tokens) - 1e-6:
                    # Check dependency ordering invariant before marking completed
                    for dep in j.spec.blocking_dependencies:
                        if dep in jobs and dep not in completed and dep not in cancelled:
                            # Ignore broken mutual cycles
                            if j.spec.req_id not in jobs[dep].spec.blocking_dependencies:
                                dependency_violations += 1
                    active.remove(rid)
                    _transition(j, ("active",), "completed")
                    j.completed_at = clock.t
                    if j.first_token_at is None:
                        j.first_token_at = clock.t
                    completed.add(rid)
                    if j.spec.agent_id:
                        completed_agent_keys.add(j.spec.agent_id)
                    if asched is not None:
                        asched.complete_request(
                            rid,
                            actual_uncached_tokens=j.spec.uncached_tokens,
                            actual_cached_tokens=max(0, j.spec.prompt_tokens - j.spec.uncached_tokens),
                            actual_output_tokens=j.spec.actual_output_tokens,
                            actual_prefill_s=j.prefill_time_s,
                            actual_decode_s=j.decode_time_s,
                            actual_kv_ram_restore_s=j.restore_time_s if j.spec.cache_tier == "ram_warm" else 0.0,
                            actual_gdn_unstash_s=0.006 if j.spec.cache_tier == "ram_warm" else 0.0,
                            actual_total_s=j.restore_time_s + j.prefill_time_s + j.decode_time_s,
                            now=clock.t,
                        )

    # Check zero-leak invariant
    leaked_resources = len(queued) + len(active) + len(suspended)
    if asched is not None:
        atel = asched.telemetry_snapshot()
        leaked_resources += (
            atel["agents"]["active_requests"]
            + atel["agents"]["queued_requests"]
            + atel["agents"]["suspended_requests"]
        )
    else:
        atel = None

    # Compute comprehensive simulated metrics
    comp_jobs = [jobs[rid] for rid in completed]
    short_jobs = [j for j in comp_jobs if j.spec.is_short]
    large_jobs = [j for j in comp_jobs if not j.spec.is_short]

    q_waits_ms = [max(0.0, (j.admitted_at - j.spec.arrival_s) * 1000.0) for j in comp_jobs if j.admitted_at is not None]
    ttfts_ms = [max(0.0, (j.first_token_at - j.spec.arrival_s) * 1000.0) for j in comp_jobs if j.first_token_at is not None]
    short_lat_ms = [max(0.0, (j.completed_at - j.spec.arrival_s) * 1000.0) for j in short_jobs if j.completed_at is not None]
    short_ttft_ms = [max(0.0, (j.first_token_at - j.spec.arrival_s) * 1000.0) for j in short_jobs if j.first_token_at is not None]
    large_lat_ms = [max(0.0, (j.completed_at - j.spec.arrival_s) * 1000.0) for j in large_jobs if j.completed_at is not None]

    # Starvation check: any non-cancelled large job failing to complete is immediate starvation;
    # comparative queue-bypass starvation against baseline is checked at the suite level.
    unfinished_large = sum(
        1 for j in jobs.values() if (not j.spec.is_short) and j.state not in ("completed", "cancelled")
    )
    starvation_events += unfinished_large

    deadline_violations = 0
    for j in comp_jobs:
        if j.spec.deadline_s is not None and j.completed_at is not None:
            if (j.completed_at - j.spec.arrival_s) > j.spec.deadline_s:
                deadline_violations += 1

    # Per-agent throughput fairness (Jain index)
    agent_work: dict[str, float] = {}
    for j in comp_jobs:
        key = j.spec.agent_id or j.spec.req_id
        agent_work[key] = agent_work.get(key, 0.0) + max(1.0, float(j.spec.actual_output_tokens))

    makespan_s = max(0.001, clock.t - (pending_arrivals[0].arrival_s if pending_arrivals else 0.0))
    agg_tok_s = (prefill_tokens_done_total + decode_tokens_done_total) / makespan_s
    eff_prefill_tps = (prefill_tokens_done_total / prefill_time_total_s) if prefill_time_total_s > 0 else 0.0

    # Prediction error (MAPE) for adaptive mode
    pred_mape = 0.0
    if atel is not None:
        pred_mape = float(atel["cost_estimator"]["predicted_vs_actual"]["lifetime_mape"])

    return {
        "mode": mode,
        "simulated": True,
        "hardware_measured": False,
        "completed": len(completed),
        "cancelled": len(cancelled),
        "total_requests": len(jobs),
        "makespan_s": round(makespan_s, 3),
        "queue_latency_ms": {
            "p50": round(_pct(q_waits_ms, 50.0), 2),
            "p95": round(_pct(q_waits_ms, 95.0), 2),
            "p99": round(_pct(q_waits_ms, 99.0), 2),
        },
        "ttft_ms": {
            "p50": round(_pct(ttfts_ms, 50.0), 2),
            "p95": round(_pct(ttfts_ms, 95.0), 2),
            "p99": round(_pct(ttfts_ms, 99.0), 2),
        },
        "short_request_completion_ms": {
            "count": len(short_lat_ms),
            "p50": round(_pct(short_lat_ms, 50.0), 2),
            "p95": round(_pct(short_lat_ms, 95.0), 2),
            "p99": round(_pct(short_lat_ms, 99.0), 2),
            "ttft_p95": round(_pct(short_ttft_ms, 95.0), 2),
        },
        "large_request_completion_ms": {
            "count": len(large_lat_ms),
            "p50": round(_pct(large_lat_ms, 50.0), 2),
            "p95": round(_pct(large_lat_ms, 95.0), 2),
            "p99": round(_pct(large_lat_ms, 99.0), 2),
        },
        "aggregate_throughput_tok_s": round(agg_tok_s, 2),
        "effective_prefill_tps": round(eff_prefill_tps, 2),
        "fairness_jain": round(_jain(list(agent_work.values())), 4),
        "context_switches": context_switches,
        "cache_hit_rate": round(cache_hits / max(1, cache_total), 4),
        "prediction_mape": round(pred_mape, 4),
        "starvation_events": starvation_events,
        "deadline_violations": deadline_violations,
        "invariants": {
            "leaked_resources": leaked_resources,
            "invalid_transitions": invalid_transitions,
            "deadlock_detected": deadlock_detected,
            "dependency_violations": dependency_violations,
        },
    }


# ---------------------------------------------------------------------------
# All 10 Required Reproducible Scenarios (Fixed Seed)
# ---------------------------------------------------------------------------


def build_all_scenarios(seed: int = 42) -> list[ScenarioSpec]:
    """Construct all 10 required deterministic scenarios with fixed RNG seed."""
    rng = random.Random(seed)
    scenarios: list[ScenarioSpec] = []

    # 1. A 120K cold prefill followed by a short 200-token request (plus uncontended check)
    # Use 1 execution slot to expose direct head-of-line blocking under heavy 120K prefill!
    scenarios.append(
        ScenarioSpec(
            name="01_120k_cold_then_short_200",
            description="120K cold prefill followed by short 200-token interactive request (plus uncontended 120K throughput check)",
            hardware=SimHardwareProfile(max_batch_size=1),
            requests=[
                SimRequestSpec(
                    req_id="cold-120k-uncontended",
                    arrival_s=0.0,
                    prompt_tokens=120000,
                    uncached_tokens=120000,
                    max_tokens=256,
                    actual_output_tokens=64,
                    cache_tier="cold",
                    agent_id="ag-big-0",
                    preemptible=True,
                    is_short=False,
                ),
                # Second 120K cold prefill starts at t=40s, followed immediately at t=41s by short 200-tok request
                SimRequestSpec(
                    req_id="cold-120k-contended",
                    arrival_s=40.0,
                    prompt_tokens=120000,
                    uncached_tokens=120000,
                    max_tokens=256,
                    actual_output_tokens=64,
                    cache_tier="cold",
                    agent_id="ag-big-1",
                    preemptible=True,
                    is_short=False,
                ),
                SimRequestSpec(
                    req_id="short-200-interactive",
                    arrival_s=41.0,
                    prompt_tokens=200,
                    uncached_tokens=200,
                    max_tokens=128,
                    actual_output_tokens=48,
                    cache_tier="cold",
                    agent_id="ag-fast",
                    latency_sensitive=True,
                    is_short=True,
                    deadline_s=5.0,
                ),
            ],
        )
    )

    # 2. Six concurrent coding agents with intermittent interactive requests
    s2_reqs: list[SimRequestSpec] = []
    for i in range(6):
        s2_reqs.append(
            SimRequestSpec(
                req_id=f"coder-{i}-init",
                arrival_s=0.0 + i * 0.05,
                prompt_tokens=24000 + i * 4000,
                uncached_tokens=24000 + i * 4000,
                max_tokens=512,
                actual_output_tokens=160,
                cache_tier="cold",
                agent_id=f"coder-{i}",
                is_short=False,
            )
        )
    for k in range(10):
        s2_reqs.append(
            SimRequestSpec(
                req_id=f"interactive-{k}",
                arrival_s=1.5 + k * 2.2,
                prompt_tokens=300,
                uncached_tokens=300,
                max_tokens=128,
                actual_output_tokens=48,
                cache_tier="cold",
                agent_id=f"ui-{k}",
                latency_sensitive=True,
                is_short=True,
                deadline_s=4.0,
            )
        )
    scenarios.append(
        ScenarioSpec(
            name="02_6_coding_agents_interactive",
            description="6 concurrent coding agents with intermittent interactive short requests",
            requests=s2_reqs,
        )
    )

    # 3. Mixed warm and cold requests at 4K-120K context
    s3_reqs: list[SimRequestSpec] = []
    ctxs = [4096, 16384, 32768, 65536, 120000]
    for i in range(24):
        c = ctxs[i % len(ctxs)]
        tier = ("vram_hot", "ram_warm", "cold")[i % 3]
        unc = c if tier == "cold" else rng.randint(120, 480)
        is_sh = tier != "cold" and unc <= 512
        s3_reqs.append(
            SimRequestSpec(
                req_id=f"mix-{i}",
                arrival_s=round(i * 0.65, 2),
                prompt_tokens=c,
                uncached_tokens=unc,
                max_tokens=1024,
                actual_output_tokens=rng.randint(48, 96) if is_sh else rng.randint(128, 320),
                cache_tier=tier,
                agent_id=f"mix-ag-{i % 12}",
                latency_sensitive=is_sh,
                is_short=is_sh,
            )
        )
    scenarios.append(
        ScenarioSpec(
            name="03_mixed_warm_cold_4k_120k",
            description="Mixed vram_hot, ram_warm, and cold requests across 4K-120K context",
            requests=s3_reqs,
        )
    )

    # 4. Sixty-four persistent agents sharing six execution slots
    s4_reqs: list[SimRequestSpec] = []
    t_cur = 0.0
    for turn in range(2):
        order = list(range(64))
        rng.shuffle(order)
        for ag_i in order:
            # Turn 0 warms agent (already cached in RAM from prior population on ~85%, 15% cold),
            # Turn 1 all 64 switch across 6 slots
            is_cold = (turn == 0 and ag_i % 8 == 0)
            tier = "cold" if is_cold else ("vram_hot" if ag_i % 10 == 0 else "ram_warm")
            unc = 30000 if is_cold else 200
            s4_reqs.append(
                SimRequestSpec(
                    req_id=f"swarm64-t{turn}-a{ag_i}",
                    arrival_s=round(t_cur, 3),
                    prompt_tokens=30000,
                    uncached_tokens=unc,
                    max_tokens=256,
                    actual_output_tokens=96,
                    cache_tier=tier,
                    agent_id=f"agent-{ag_i:02d}",
                    is_short=(not is_cold),
                )
            )
            t_cur += 0.18
    scenarios.append(
        ScenarioSpec(
            name="04_64_persistent_agents_6_slots",
            description="64 persistent coding agents (~30K each) sharing 6 execution slots",
            requests=s4_reqs,
        )
    )

    # 5. Continuous short requests competing with long-running jobs
    s5_reqs: list[SimRequestSpec] = []
    # Launch 6 heavy cold/long jobs at t=0..1s to saturate all 6 slots under baseline
    for i in range(6):
        s5_reqs.append(
            SimRequestSpec(
                req_id=f"long-job-{i}",
                arrival_s=round(i * 0.15, 2),
                prompt_tokens=65536 if i < 2 else 16384,
                uncached_tokens=65536 if i < 2 else 16384,
                max_tokens=2048,
                actual_output_tokens=900,
                cache_tier="cold",
                agent_id=f"batch-{i}",
                is_short=False,
            )
        )
    # Continuous arrival of 25 short interactive requests during contention
    for k in range(25):
        s5_reqs.append(
            SimRequestSpec(
                req_id=f"short-stream-{k}",
                arrival_s=round(1.0 + k * 0.85, 2),
                prompt_tokens=256,
                uncached_tokens=256,
                max_tokens=128,
                actual_output_tokens=40,
                cache_tier="cold",
                agent_id=f"quick-{k % 8}",
                latency_sensitive=True,
                is_short=True,
                deadline_s=3.5,
            )
        )
    scenarios.append(
        ScenarioSpec(
            name="05_continuous_short_vs_long",
            description="Continuous short interactive requests competing with heavy cold/long-generation jobs",
            requests=s5_reqs,
        )
    )

    # 6. Dependency-blocked agents (DAG with upstream blockers + downstream fanout)
    s6_reqs: list[SimRequestSpec] = [
        # Filler low-value work arriving slightly earlier
        SimRequestSpec("bg-filler-1", 0.0, 48000, 48000, 512, 300, "cold", "bg-1", priority=-4, is_short=False),
        SimRequestSpec("bg-filler-2", 0.05, 48000, 48000, 512, 300, "cold", "bg-2", priority=-4, is_short=False),
        # Upstream planner blocker (normal priority, but unblocks 4 downstream workers!)
        SimRequestSpec("planner-root", 0.1, 8192, 8192, 256, 128, "cold", "planner", priority=0, is_short=False),
    ]
    for w in range(4):
        s6_reqs.append(
            SimRequestSpec(
                req_id=f"worker-stage1-{w}",
                arrival_s=0.15 + w * 0.02,
                prompt_tokens=4096,
                uncached_tokens=512,
                max_tokens=256,
                actual_output_tokens=96,
                cache_tier="ram_warm",
                agent_id=f"worker-{w}",
                blocking_dependencies=("planner-root",),
                is_short=True,
            )
        )
    s6_reqs.append(
        SimRequestSpec(
            req_id="aggregator-final",
            arrival_s=0.25,
            prompt_tokens=4096,
            uncached_tokens=512,
            max_tokens=256,
            actual_output_tokens=96,
            cache_tier="ram_warm",
            agent_id="aggregator",
            blocking_dependencies=("worker-stage1-0", "worker-stage1-1", "worker-stage1-2", "worker-stage1-3"),
            is_short=True,
        )
    )
    scenarios.append(
        ScenarioSpec(
            name="06_dependency_blocked_agents",
            description="Multi-stage agent DAG with upstream blocker boost and strict dependency ordering",
            hardware=SimHardwareProfile(max_batch_size=2),
            requests=s6_reqs,
        )
    )

    # 7. Incorrect request-cost predictions (adversarial hints 10x off)
    s7_reqs: list[SimRequestSpec] = []
    for i in range(24):
        # Half claim tiny expected_output=20 but generate 400; half claim 1500 but generate 32
        under = (i % 2 == 0)
        s7_reqs.append(
            SimRequestSpec(
                req_id=f"mispred-{i}",
                arrival_s=round(i * 0.35, 2),
                prompt_tokens=4096,
                uncached_tokens=256 if i >= 4 else 4096,
                max_tokens=2048,
                actual_output_tokens=400 if under else 32,
                expected_output_tokens=20 if under else 1500,
                cache_tier="ram_warm" if i >= 4 else "cold",
                agent_id=f"mis-ag-{i % 4}",
                is_short=(not under),
            )
        )
    scenarios.append(
        ScenarioSpec(
            name="07_mispredicted_request_costs",
            description="Adversarial 10x under/over expected_output_tokens hints testing self-tuning resilience",
            requests=s7_reqs,
        )
    )

    # 8. Cancellation, disconnects, and memory-pressure events
    s8_reqs: list[SimRequestSpec] = []
    for i in range(24):
        cancel_after = 1.2 if (i % 4 == 1) else None
        is_hot = (i % 3 == 0)
        s8_reqs.append(
            SimRequestSpec(
                req_id=f"chaos-{i}",
                arrival_s=round(i * 0.45, 2),
                prompt_tokens=32768 if not is_hot else 8192,
                uncached_tokens=32768 if not is_hot else 128,
                max_tokens=512,
                actual_output_tokens=128 if not is_hot else 48,
                cache_tier="vram_hot" if is_hot else "cold",
                agent_id=f"chaos-ag-{i % 8}",
                latency_sensitive=is_hot,
                is_short=is_hot,
                cancel_after_s=cancel_after,
            )
        )
    scenarios.append(
        ScenarioSpec(
            name="08_cancel_disconnect_mem_pressure",
            description="Client cancellations, mid-flight disconnects, and transient 0.92 memory-pressure spikes",
            requests=s8_reqs,
            pressure_windows=[PressureWindow(2.0, 6.0, 0.92), PressureWindow(10.0, 13.0, 0.88)],
        )
    )

    # 9. Bursts of arrivals beyond available execution capacity (30 requests in 0.5s!)
    s9_reqs: list[SimRequestSpec] = []
    for i in range(30):
        is_sh = (i % 3 != 0)
        s9_reqs.append(
            SimRequestSpec(
                req_id=f"burst-{i}",
                arrival_s=round(rng.uniform(0.0, 0.5), 3),
                prompt_tokens=512 if is_sh else 32768,
                uncached_tokens=256 if is_sh else 32768,
                max_tokens=256 if is_sh else 1024,
                actual_output_tokens=48 if is_sh else 256,
                cache_tier="vram_hot" if (is_sh and i % 2 == 0) else "cold",
                agent_id=f"burst-ag-{i % 15}",
                priority=4 if is_sh else -2,
                latency_sensitive=is_sh,
                is_short=is_sh,
                deadline_s=5.0 if is_sh else None,
            )
        )
    scenarios.append(
        ScenarioSpec(
            name="09_arrival_burst_overload",
            description="30-request burst (5x batch capacity) in 500 ms with mixed priorities and deadlines",
            requests=s9_reqs,
        )
    )

    # 10. Randomized scheduling and concurrency stress test (120 requests, cycles, cancels, pressure)
    s10_reqs: list[SimRequestSpec] = []
    t_acc = 0.0
    for i in range(120):
        t_acc += rng.uniform(0.02, 0.35)
        tier = rng.choice(["vram_hot", "ram_warm", "cold"])
        prompt = rng.choice([256, 1024, 4096, 16384, 32768, 65536])
        unc = prompt if tier == "cold" else min(prompt, rng.choice([64, 128, 256, 512]))
        out = rng.choice([32, 64, 128, 256, 512])
        is_sh = (unc <= 512 and out <= 128)
        deps: tuple[str, ...] = ()
        if i >= 5 and rng.random() < 0.08:
            deps = (f"stress-{i - rng.randint(1, 3)}",)
        # Inject one intentional 2-node dependency cycle to verify cycle-breaking safety
        if i == 50:
            deps = ("stress-51",)
        elif i == 51:
            deps = ("stress-50",)
        s10_reqs.append(
            SimRequestSpec(
                req_id=f"stress-{i}",
                arrival_s=round(t_acc, 3),
                prompt_tokens=prompt,
                uncached_tokens=unc,
                max_tokens=max(out, rng.choice([256, 512, 2048])),
                actual_output_tokens=out,
                cache_tier=tier,
                agent_id=f"stress-ag-{rng.randint(0, 23)}",
                priority=rng.choice([-4, 0, 0, 4, 8]),
                latency_sensitive=is_sh and rng.random() < 0.5,
                preemptible=rng.random() < 0.85,
                blocking_dependencies=deps,
                is_short=is_sh,
                cancel_after_s=rng.uniform(0.5, 3.0) if rng.random() < 0.06 else None,
            )
        )
    scenarios.append(
        ScenarioSpec(
            name="10_randomized_stress_concurrency",
            description="120-request randomized stress test with cycles, cancellations, tiers, and pressure waves",
            requests=s10_reqs,
            pressure_windows=[PressureWindow(5.0, 9.0, 0.90), PressureWindow(18.0, 22.0, 0.86)],
        )
    )

    return scenarios


def run_benchmark_suite(seed: int = 42) -> dict[str, Any]:
    """Run all 10 scenarios comparing baseline vs. adaptive and evaluate acceptance gates."""
    scenarios = build_all_scenarios(seed=seed)
    comparisons: list[dict[str, Any]] = []

    # Separate uncontended 120K cold prefill check for >= 95% throughput gate
    uncontended_scen = ScenarioSpec(
        name="uncontended_120k_prefill_check",
        description="Uncontended standalone 120K cold prefill throughput retention gate",
        hardware=SimHardwareProfile(max_batch_size=6),
        requests=[
            SimRequestSpec("solo-120k", 0.0, 120000, 120000, 64, 16, "cold", "solo-ag", is_short=False)
        ],
    )
    uncont_base = simulate_scenario(uncontended_scen, mode="baseline")
    uncont_adap = simulate_scenario(uncontended_scen, mode="adaptive")
    uncont_ratio = (
        uncont_adap["effective_prefill_tps"] / uncont_base["effective_prefill_tps"]
        if uncont_base["effective_prefill_tps"] > 0
        else 1.0
    )

    total_leaks = 0
    total_invalid = 0
    total_deadlocks = 0
    total_dep_violations = 0
    total_starvations = 0

    for sc in scenarios:
        base = simulate_scenario(sc, mode="baseline")
        adap = simulate_scenario(sc, mode="adaptive")

        b_short = base["short_request_completion_ms"]["p95"]
        a_short = adap["short_request_completion_ms"]["p95"]
        short_speedup = (b_short / a_short) if (b_short > 0 and a_short > 0) else 1.0

        b_large = base["large_request_completion_ms"]["p95"]
        a_large = adap["large_request_completion_ms"]["p95"]
        large_ratio = (a_large / b_large) if (b_large > 0 and a_large > 0) else 1.0
        # Flag comparative large-request starvation if adaptive inflates large P95 > 1.35x baseline
        if large_ratio > 1.35:
            total_starvations += 1

        inv = adap["invariants"]
        total_leaks += inv["leaked_resources"]
        total_invalid += inv["invalid_transitions"]
        total_deadlocks += 1 if inv["deadlock_detected"] else 0
        total_dep_violations += inv["dependency_violations"]
        total_starvations += adap["starvation_events"]

        comparisons.append(
            {
                "scenario": sc.name,
                "description": sc.description,
                "baseline": base,
                "adaptive": adap,
                "short_p95_speedup_x": round(short_speedup, 2),
                "large_p95_ratio_vs_baseline": round(large_ratio, 3),
            }
        )

    # Heavy prefill contention scenarios (Scenario 1 & Scenario 5)
    s01 = next(c for c in comparisons if c["scenario"] == "01_120k_cold_then_short_200")
    s05 = next(c for c in comparisons if c["scenario"] == "05_continuous_short_vs_long")
    heavy_contention_speedup = min(s01["short_p95_speedup_x"], s05["short_p95_speedup_x"])

    gates = {
        "short_p95_5x_under_heavy_prefill_contention": {
            "pass": bool(s01["short_p95_speedup_x"] >= 5.0 and s05["short_p95_speedup_x"] >= 5.0),
            "s01_speedup_x": s01["short_p95_speedup_x"],
            "s05_speedup_x": s05["short_p95_speedup_x"],
            "min_heavy_contention_speedup_x": heavy_contention_speedup,
        },
        "uncontended_prefill_ge_95pct_baseline": {
            "pass": bool(uncont_ratio >= 0.95),
            "ratio": round(uncont_ratio, 4),
            "baseline_prefill_tps": uncont_base["effective_prefill_tps"],
            "adaptive_prefill_tps": uncont_adap["effective_prefill_tps"],
        },
        "zero_large_request_starvation": {
            "pass": bool(total_starvations == 0),
            "starvation_events": total_starvations,
        },
        "zero_leaks_invalid_states_deadlocks_dep_violations": {
            "pass": bool(
                total_leaks == 0
                and total_invalid == 0
                and total_deadlocks == 0
                and total_dep_violations == 0
            ),
            "leaked_resources": total_leaks,
            "invalid_transitions": total_invalid,
            "deadlocks": total_deadlocks,
            "dependency_violations": total_dep_violations,
        },
    }

    return {
        "simulated": True,
        "hardware_measured": False,
        "disclaimer": (
            "All numbers are CPU-only discrete-event simulations parameterized from "
            "prior RX 9070 XT measurements; they are NOT verified live GPU results."
        ),
        "seed": seed,
        "acceptance_gates": gates,
        "all_gates_passed": all(g["pass"] for g in gates.values()),
        "scenarios": comparisons,
    }


def main() -> int:
    ap = argparse.ArgumentParser(description="CPU-only discrete-event simulator for AdaptiveWorkloadScheduler.")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--out", type=Path, default=None, help="Optional JSON output path")
    args = ap.parse_args()

    result = run_benchmark_suite(seed=args.seed)
    if args.out is not None:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")

    print("=== CPU-ONLY DISCRETE-EVENT SIMULATION (NOT HARDWARE MEASURED) ===")
    print(f"Seed: {args.seed} | All simulated gates passed: {result['all_gates_passed']}")
    print(
        f"{'Scenario':<36} {'Base Short P95':>14} {'Adap Short P95':>14} "
        f"{'Speedup':>8} {'Base TTFT P95':>14} {'Adap TTFT P95':>14} {'Sw':>4} {'Jain':>6}"
    )
    print("-" * 116)
    for row in result["scenarios"]:
        b = row["baseline"]
        a = row["adaptive"]
        print(
            f"{row['scenario']:<36} "
            f"{b['short_request_completion_ms']['p95']:>11.1f} ms "
            f"{a['short_request_completion_ms']['p95']:>11.1f} ms "
            f"{row['short_p95_speedup_x']:>7.2f}x "
            f"{b['ttft_ms']['p95']:>11.1f} ms "
            f"{a['ttft_ms']['p95']:>11.1f} ms "
            f"{a['context_switches']:>4d} "
            f"{a['fairness_jain']:>6.4f}"
        )
    print("-" * 116)
    print(json.dumps(result["acceptance_gates"], indent=2))
    return 0 if result["all_gates_passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
