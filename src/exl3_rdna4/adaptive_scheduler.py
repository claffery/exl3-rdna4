"""Adaptive Workload-Aware Scheduler and Cooperative Chunked Prefill Controller.

Pure-Python, CPU-only scheduling core designed for EXL3 continuous batching:
  - Hybrid SRPT + cache-affinity + interactive fast-lane + decode-first + dependency-aware
    + aging + fairness priority scheduling.
  - Safe cooperative prefill chunk sizing across ``(512, 1024, 2048, 4096)`` tokens
    and cooperative chunk-boundary yielding with adaptive dwell time and
    switching-cost guards (zero arbitrary GPU kernel interruption).
  - Strictly opt-in via ``EXL3_ADAPTIVE_SCHEDULER=1`` / ``--adaptive-scheduler``.
  - Versioned machine-readable telemetry (``schema_version: "1.0"``).
"""

from __future__ import annotations

from collections import Counter, deque
from dataclasses import dataclass, field
import os
import threading
import time
from typing import Any

from .workload_estimator import (
    CostEstimate,
    EstimatorConfig,
    RequestCostInput,
    WorkloadCostEstimator,
)


TELEMETRY_SCHEMA_VERSION = "1.0"
ALLOWED_CHUNK_SIZES: tuple[int, ...] = (512, 1024, 2048, 4096)

_NAMED_PRIORITIES: dict[str, int] = {
    "critical": 8,
    "urgent": 8,
    "high": 4,
    "normal": 0,
    "default": 0,
    "low": -4,
    "background": -8,
    "batch": -8,
}


def adaptive_scheduler_enabled() -> bool:
    """Return True only when EXL3_ADAPTIVE_SCHEDULER is explicitly enabled."""
    val = os.environ.get("EXL3_ADAPTIVE_SCHEDULER", "0").strip().lower()
    return val in ("1", "true", "yes", "on")


def normalize_priority(value: Any) -> int:
    """Normalize numeric or named priority into ``[-10, 10]``."""
    if value is None:
        return 0
    if isinstance(value, bool):
        return 4 if value else 0
    if isinstance(value, (int, float)):
        return max(-10, min(10, int(round(value))))
    s = str(value).strip().lower()
    if s in _NAMED_PRIORITIES:
        return _NAMED_PRIORITIES[s]
    try:
        return max(-10, min(10, int(round(float(s)))))
    except ValueError:
        return 0


def priority_bucket(priority: int) -> str:
    if priority >= 7:
        return "critical"
    if priority >= 3:
        return "high"
    if priority >= -2:
        return "normal"
    if priority >= -6:
        return "low"
    return "background"


def _parse_bool_opt(value: Any, default: bool) -> bool:
    if value is None:
        return default
    if isinstance(value, bool):
        return value
    if isinstance(value, (int, float)):
        return bool(value)
    s = str(value).strip().lower()
    if s in ("1", "true", "yes", "on"):
        return True
    if s in ("0", "false", "no", "off"):
        return False
    return default


def _parse_dependencies(value: Any) -> tuple[str, ...]:
    if value is None:
        return ()
    if isinstance(value, str):
        parts = [p.strip() for p in value.split(",") if p.strip()]
        return tuple(dict.fromkeys(parts))
    if isinstance(value, (list, tuple, set)):
        out: list[str] = []
        for item in value:
            if item is None:
                continue
            s = str(item).strip()
            if s:
                out.append(s)
        return tuple(dict.fromkeys(out))
    return ()


@dataclass(frozen=True)
class RequestMetadata:
    """Optional client-supplied scheduling metadata (works cleanly when omitted)."""

    agent_id: str | None = None
    priority: int = 0
    expected_output_tokens: int | None = None
    latency_sensitive: bool = False
    preemptible: bool = True
    blocking_dependencies: tuple[str, ...] = ()
    workload_type: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "agent_id": self.agent_id,
            "priority": self.priority,
            "priority_tier": priority_bucket(self.priority),
            "expected_output_tokens": self.expected_output_tokens,
            "latency_sensitive": self.latency_sensitive,
            "preemptible": self.preemptible,
            "blocking_dependencies": list(self.blocking_dependencies),
            "workload_type": self.workload_type,
        }


def parse_request_metadata(
    body: dict[str, Any] | None = None,
    headers: Any = None,
    *,
    agent_id: str | None = None,
) -> RequestMetadata:
    """Parse optional OpenAI-compatible scheduling metadata from JSON body and/or headers.

    Supports top-level keys, nested ``metadata`` / ``exl3_scheduling`` dict, and
    ``X-Priority``, ``X-Expected-Output-Tokens``, ``X-Latency-Sensitive``,
    ``X-Preemptible``, ``X-Blocking-Dependencies`` HTTP headers.
    """
    b = body if isinstance(body, dict) else {}
    nested = b.get("exl3_scheduling") if isinstance(b.get("exl3_scheduling"), dict) else {}
    meta_dict = b.get("metadata") if isinstance(b.get("metadata"), dict) else {}

    def _hdr(name: str) -> Any:
        if headers is None:
            return None
        getter = getattr(headers, "get", None)
        if callable(getter):
            v = getter(name)
            if v is not None:
                return v
            return getter(name.lower())
        return None

    def _pick(key: str, hdr_name: str) -> Any:
        if key in b and b[key] is not None:
            return b[key]
        if key in nested and nested[key] is not None:
            return nested[key]
        if key in meta_dict and meta_dict[key] is not None:
            return meta_dict[key]
        return _hdr(hdr_name)

    resolved_agent = agent_id
    if not resolved_agent:
        raw_ag = _pick("agent_id", "X-Agent-Id")
        if isinstance(raw_ag, str) and raw_ag.strip():
            resolved_agent = raw_ag.strip()

    raw_prio = _pick("priority", "X-Priority")
    priority = normalize_priority(raw_prio)

    raw_exp = _pick("expected_output_tokens", "X-Expected-Output-Tokens")
    exp_out: int | None = None
    if raw_exp is not None and not isinstance(raw_exp, bool):
        try:
            iv = int(raw_exp)
            if iv > 0:
                exp_out = iv
        except (TypeError, ValueError):
            exp_out = None

    latency_sensitive = _parse_bool_opt(_pick("latency_sensitive", "X-Latency-Sensitive"), False)
    preemptible = _parse_bool_opt(_pick("preemptible", "X-Preemptible"), True)
    deps = _parse_dependencies(_pick("blocking_dependencies", "X-Blocking-Dependencies"))
    raw_wl = _pick("workload_type", "X-Workload-Type")
    workload_type = str(raw_wl).strip() if isinstance(raw_wl, str) and raw_wl.strip() else None

    return RequestMetadata(
        agent_id=resolved_agent,
        priority=priority,
        expected_output_tokens=exp_out,
        latency_sensitive=latency_sensitive,
        preemptible=preemptible,
        blocking_dependencies=deps,
        workload_type=workload_type,
    )


# ---------------------------------------------------------------------------
# Phase 4: Cooperative Chunked Prefill Controller
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class ChunkDecision:
    """Safe cooperative prefill chunk decision applied between Generator.iterate() steps."""

    chunk_size: int
    shared_chunk_size: int
    prefill_cooldown: int
    should_yield_after_chunk: bool
    reason: str

    def to_dict(self) -> dict[str, Any]:
        return {
            "chunk_size": self.chunk_size,
            "shared_chunk_size": self.shared_chunk_size,
            "prefill_cooldown": self.prefill_cooldown,
            "should_yield_after_chunk": self.should_yield_after_chunk,
            "reason": self.reason,
        }


def _nearest_allowed_chunk(value: int, *, min_chunk: int = 512, max_chunk: int = 4096) -> int:
    candidates = [c for c in ALLOWED_CHUNK_SIZES if min_chunk <= c <= max_chunk]
    if not candidates:
        candidates = list(ALLOWED_CHUNK_SIZES)
    return min(candidates, key=lambda c: (abs(c - value), c))


class CooperativeChunkController:
    """Dynamically selects safe prefill chunk sizes in ``{512, 1024, 2048, 4096}``.

    Never interrupts GPU kernels mid-flight; decisions are applied strictly at
    cooperative boundaries between ``Generator.iterate()`` iterations.
    """

    def __init__(
        self,
        *,
        min_chunk_size: int = 512,
        max_chunk_size: int = 2048,
        uncontended_max_chunk_size: int = 4096,
        base_cooldown: int = 1,
    ) -> None:
        self.min_chunk_size = _nearest_allowed_chunk(min_chunk_size)
        self.max_chunk_size = _nearest_allowed_chunk(max_chunk_size)
        self.uncontended_max_chunk_size = max(
            self.max_chunk_size,
            _nearest_allowed_chunk(uncontended_max_chunk_size),
        )
        self.base_cooldown = max(0, int(base_cooldown))

        self._lock = threading.RLock()
        self._chunk_histogram: Counter[int] = Counter()
        self._yields_total: int = 0
        self._resumptions_total: int = 0
        self._decisions_total: int = 0
        self._last_decision: ChunkDecision = ChunkDecision(
            chunk_size=self.max_chunk_size,
            shared_chunk_size=min(self.max_chunk_size, 1024),
            prefill_cooldown=self.base_cooldown,
            should_yield_after_chunk=False,
            reason="init",
        )

    def select_chunk_policy(
        self,
        *,
        pending_interactive_count: int = 0,
        pending_short_count: int = 0,
        pending_total: int = 0,
        active_decode_count: int = 0,
        active_prefill_remaining_tokens: int = 0,
        recent_prefill_tps: float = 3600.0,
        memory_pressure: float = 0.0,
        cache_pressure: float = 0.0,
        allow_4096_uncontended: bool = True,
    ) -> ChunkDecision:
        """Choose the next safe chunk size, cooldown, and cooperative yield hint."""
        high_pressure = max(memory_pressure, cache_pressure) >= 0.75
        critical_pressure = max(memory_pressure, cache_pressure) >= 0.90
        mod_pressure = max(memory_pressure, cache_pressure) >= 0.50
        is_contended = (
            pending_interactive_count > 0
            or pending_short_count > 0
            or pending_total > 0
            or active_decode_count > 0
        )

        if pending_interactive_count > 0 or pending_short_count > 0:
            # Minimize HoL blocking for waiting interactive/short requests
            chunk = self.min_chunk_size  # 512
            shared = self.min_chunk_size
            cooldown = max(self.base_cooldown, 4)
            should_yield = True
            reason = "pending_interactive_or_short"
        elif critical_pressure or (high_pressure and is_contended):
            chunk = self.min_chunk_size  # 512
            shared = self.min_chunk_size
            cooldown = max(self.base_cooldown, 3)
            should_yield = active_decode_count > 0 or pending_total > 0
            reason = "high_memory_or_cache_pressure"
        elif active_decode_count >= 3:
            # Protect multi-stream decode ITL
            chunk = self.min_chunk_size  # 512
            shared = self.min_chunk_size
            cooldown = max(self.base_cooldown, 3)
            should_yield = True
            reason = "multi_decode_itl_protection"
        elif is_contended or (high_pressure and not is_contended):
            # Balanced interleave between prefill throughput and active decodes
            if high_pressure:
                chunk = self.min_chunk_size
                shared = self.min_chunk_size
                cooldown = max(self.base_cooldown, 3)
                should_yield = False
                reason = "high_memory_or_cache_pressure"
            else:
                if recent_prefill_tps < 2000.0 and active_decode_count >= 2:
                    chunk = self.min_chunk_size  # 512
                else:
                    chunk = _nearest_allowed_chunk(1024, min_chunk=self.min_chunk_size, max_chunk=self.max_chunk_size)
                shared = min(chunk, 1024)
                cooldown = max(self.base_cooldown, 2 if active_decode_count > 0 else 1)
                should_yield = active_decode_count > 0 or pending_total > 0
                reason = "contended_balanced_interleave"
        else:
            # Completely uncontended (even under normal steady-state "elevated" VRAM):
            # preserve maximum prefill throughput (>=95% baseline).
            if allow_4096_uncontended and active_prefill_remaining_tokens >= 8192 and self.uncontended_max_chunk_size >= 4096:
                chunk = 4096
            else:
                chunk = self.max_chunk_size
            shared = chunk
            cooldown = 0
            should_yield = False
            reason = "uncontended_max_throughput"

        decision = ChunkDecision(
            chunk_size=chunk,
            shared_chunk_size=shared,
            prefill_cooldown=cooldown,
            should_yield_after_chunk=should_yield,
            reason=reason,
        )
        with self._lock:
            self._decisions_total += 1
            self._chunk_histogram[chunk] += 1
            self._last_decision = decision
        return decision

    def record_yield(self) -> None:
        with self._lock:
            self._yields_total += 1

    def record_resumption(self) -> None:
        with self._lock:
            self._resumptions_total += 1

    def reset_stats(self) -> None:
        with self._lock:
            self._chunk_histogram.clear()
            self._yields_total = 0
            self._resumptions_total = 0
            self._decisions_total = 0

    def telemetry_snapshot(self) -> dict[str, Any]:
        with self._lock:
            return {
                "current_chunk_size": self._last_decision.chunk_size,
                "current_shared_chunk_size": self._last_decision.shared_chunk_size,
                "current_prefill_cooldown": self._last_decision.prefill_cooldown,
                "last_reason": self._last_decision.reason,
                "decisions_total": self._decisions_total,
                "yields_total": self._yields_total,
                "resumptions_total": self._resumptions_total,
                "chunk_histogram": {str(k): int(v) for k, v in sorted(self._chunk_histogram.items())},
            }


# ---------------------------------------------------------------------------
# Phase 3: Adaptive Workload-Aware Priority Scheduler
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class SchedulerConfig:
    """Tunable parameters for AdaptiveWorkloadScheduler."""

    max_batch_size: int = 6
    max_concurrent_prefills: int = 1
    fast_lane_reserved_slots: int = 1
    heavy_prefill_tokens: int = 4096

    # Scoring weights
    srpt_weight: float = 6.0
    vram_hot_bonus: float = 3.0
    ram_warm_bonus: float = 1.5
    ssd_warm_bonus: float = 0.4
    latency_sensitive_bonus: float = 4.0
    short_request_bonus: float = 2.5
    explicit_priority_weight: float = 0.6
    dependency_boost_weight: float = 3.5
    resumed_request_bonus: float = 2.25

    # Aging, starvation prevention, and fairness
    aging_rate_per_s: float = 0.25
    starvation_threshold_s: float = 25.0
    fairness_penalty_weight: float = 1.25

    # Cooperative preemption / switching-cost guards
    base_min_dwell_s: float = 0.60
    dwell_cost_multiplier: float = 6.0
    switching_benefit_ratio: float = 4.0
    min_remaining_to_preempt_s: float = 2.0
    max_preemptions_per_request: int = 3
    preemption_cooldown_s: float = 1.5

    # Memory-aware admission control
    memory_pressure_defer_threshold: float = 0.85

    # Telemetry window sizes
    decision_log_size: int = 128
    latency_window_size: int = 512


@dataclass
class ScheduledRequest:
    """Live scheduler record tracking a request across its full lifecycle."""

    request_id: int | str
    estimate: CostEstimate
    metadata: RequestMetadata
    submitted_at: float
    state: str = "queued"  # queued | active | suspended | completed | cancelled
    phase: str = "prefill"  # prefill | decode
    admitted_at: float | None = None
    last_resumed_at: float | None = None
    first_token_at: float | None = None
    completed_at: float | None = None
    preemption_count: int = 0
    last_preempted_at: float | None = None
    prompt_tokens_processed: int = 0
    decoded_tokens: int = 0
    last_score: float = 0.0
    last_reason: str = ""


@dataclass(frozen=True)
class SchedulingDecision:
    """Result of an admission or cooperative preemption decision."""

    action: str  # admit | preempt_and_admit | defer | none
    request_id: int | str | None
    reason: str
    score: float = 0.0
    preempt_victim_id: int | str | None = None
    estimated_switching_cost_s: float = 0.0


def _percentile(values: list[float], pct: float) -> float:
    if not values:
        return 0.0
    s = sorted(values)
    idx = (len(s) - 1) * max(0.0, min(100.0, pct)) / 100.0
    lo = int(idx)
    hi = min(len(s) - 1, lo + 1)
    frac = idx - lo
    return s[lo] * (1.0 - frac) + s[hi] * frac


class AdaptiveWorkloadScheduler:
    """Workload-aware hybrid scheduler coordinating admission, priority, and chunked prefill."""

    def __init__(
        self,
        config: SchedulerConfig | None = None,
        *,
        estimator: WorkloadCostEstimator | None = None,
        chunk_controller: CooperativeChunkController | None = None,
        clock: Any = None,
    ) -> None:
        self.config = config or SchedulerConfig()
        self._clock = clock or time.monotonic
        self.estimator = estimator or WorkloadCostEstimator(EstimatorConfig(), clock=self._clock)
        self.chunk_controller = chunk_controller or CooperativeChunkController()
        self._lock = threading.RLock()

        # Request registries (strictly disjoint by state)
        self._requests: dict[int | str, ScheduledRequest] = {}
        self._queued_ids: list[int | str] = []
        self._active_ids: list[int | str] = []
        self._suspended_ids: list[int | str] = []
        self._completed_keys: deque[str] = deque(maxlen=4096)
        self._completed_key_set: set[str] = set()

        # Per-agent fairness & persistent agent tracking
        self._agent_service_s: dict[str, float] = {}
        self._persistent_agents: set[str] = set()

        # Telemetry accumulators
        self._decisions_total: int = 0
        self._decisions_by_reason: Counter[str] = Counter()
        self._recent_decisions: deque[dict[str, Any]] = deque(
            maxlen=max(16, int(self.config.decision_log_size))
        )
        self._priority_dist: Counter[str] = Counter()
        self._queue_delays_ms: deque[float] = deque(maxlen=self.config.latency_window_size)
        self._ttft_ms_all: deque[float] = deque(maxlen=self.config.latency_window_size)
        self._ttft_ms_short: deque[float] = deque(maxlen=self.config.latency_window_size)
        self._ttft_ms_large: deque[float] = deque(maxlen=self.config.latency_window_size)

        self._vram_hot_admissions: int = 0
        self._ram_warm_admissions: int = 0
        self._cold_admissions: int = 0
        self._cache_affinity_wins: int = 0
        self._aging_boosts_total: int = 0
        self._starvation_promotions_total: int = 0
        self._dependency_boosts_total: int = 0
        self._dependency_cycles_broken: int = 0
        self._preemptions_total: int = 0
        self._yield_rejected_cost: int = 0
        self._yield_rejected_dwell: int = 0
        self._switching_cost_ms_total: float = 0.0
        self._memory_deferrals_total: int = 0
        self._max_observed_wait_s: float = 0.0
        self._last_memory_pressure: float = 0.0

    def reset_telemetry_and_calibration(self) -> None:
        """Clear startup warmup statistics while preserving active request state."""
        self.estimator.reset_calibration()
        self.chunk_controller.reset_stats()
        with self._lock:
            self._agent_service_s.clear()
            self._decisions_total = 0
            self._decisions_by_reason.clear()
            self._recent_decisions.clear()
            self._priority_dist.clear()
            self._queue_delays_ms.clear()
            self._ttft_ms_all.clear()
            self._ttft_ms_short.clear()
            self._ttft_ms_large.clear()
            self._vram_hot_admissions = 0
            self._ram_warm_admissions = 0
            self._cold_admissions = 0
            self._cache_affinity_wins = 0
            self._aging_boosts_total = 0
            self._starvation_promotions_total = 0
            self._dependency_boosts_total = 0
            self._dependency_cycles_broken = 0
            self._preemptions_total = 0
            self._yield_rejected_cost = 0
            self._yield_rejected_dwell = 0
            self._switching_cost_ms_total = 0.0
            self._memory_deferrals_total = 0
            self._max_observed_wait_s = 0.0

    # ------------------------------------------------------------------
    # Request submission & lifecycle transitions
    # ------------------------------------------------------------------

    def register_request(
        self,
        cost_input: RequestCostInput,
        metadata: RequestMetadata | None = None,
        *,
        now: float | None = None,
    ) -> ScheduledRequest:
        """Estimate cost and enqueue a newly arrived request."""
        ts = float(self._clock() if now is None else now)
        meta = metadata or RequestMetadata(agent_id=cost_input.agent_id)
        if meta.expected_output_tokens is not None and cost_input.expected_output_tokens is None:
            cost_input.expected_output_tokens = meta.expected_output_tokens
        if meta.latency_sensitive:
            cost_input.latency_sensitive = True
        if meta.workload_type and not cost_input.workload_type:
            cost_input.workload_type = meta.workload_type
        if meta.agent_id and not cost_input.agent_id:
            cost_input.agent_id = meta.agent_id

        estimate = self.estimator.estimate(cost_input)
        rec = ScheduledRequest(
            request_id=cost_input.request_id,
            estimate=estimate,
            metadata=meta,
            submitted_at=ts,
            state="queued",
            phase="prefill" if estimate.uncached_tokens > 0 else "decode",
        )
        with self._lock:
            if cost_input.request_id in self._requests:
                raise ValueError(f"duplicate request_id: {cost_input.request_id!r}")
            self._requests[cost_input.request_id] = rec
            self._queued_ids.append(cost_input.request_id)
            self._priority_dist[priority_bucket(meta.priority)] += 1
            if meta.agent_id:
                self._persistent_agents.add(meta.agent_id)
        return rec

    def update_prefix_cache_hint(
        self,
        request_id: int | str,
        *,
        cached_tokens: int,
        cache_tier: str,
        active_batch_size: int = 1,
    ) -> None:
        """Refresh a queued request's cost estimate when shared-prefix caching improves it."""
        with self._lock:
            rec = self._requests.get(request_id)
            if rec is None or rec.state not in ("queued", "suspended"):
                return
            if cached_tokens <= rec.estimate.cached_tokens:
                return
            new_uncached = max(0, rec.estimate.prompt_tokens - cached_tokens)
            updated = self.estimator.estimate(
                RequestCostInput(
                    request_id=request_id,
                    prompt_tokens=rec.estimate.prompt_tokens,
                    uncached_tokens=new_uncached,
                    max_tokens=rec.estimate.max_tokens,
                    cache_tier=cache_tier,
                    agent_id=rec.metadata.agent_id,
                    workload_type=rec.metadata.workload_type,
                    expected_output_tokens=rec.metadata.expected_output_tokens,
                    active_batch_size=active_batch_size,
                    latency_sensitive=rec.metadata.latency_sensitive,
                )
            )
            rec.estimate = updated

    def update_progress(
        self,
        request_id: int | str,
        *,
        prompt_tokens_processed: int,
        decoded_tokens: int,
        active_batch_size: int | None = None,
        spec_accept_rate: float | None = None,
        moe_hit_rate: float | None = None,
        memory_pressure: float = 0.0,
        now: float | None = None,
    ) -> None:
        """Update remaining work and TTFT for an active request."""
        ts = float(self._clock() if now is None else now)
        with self._lock:
            rec = self._requests.get(request_id)
            if rec is None or rec.state != "active":
                return
            bsz = active_batch_size if active_batch_size is not None else max(1, len(self._active_ids))
            rec.prompt_tokens_processed = max(rec.prompt_tokens_processed, int(prompt_tokens_processed))
            rec.decoded_tokens = max(rec.decoded_tokens, int(decoded_tokens))
            if rec.decoded_tokens > 0:
                rec.phase = "decode"
                if rec.first_token_at is None:
                    rec.first_token_at = ts
                    ttft_ms = max(0.0, (ts - rec.submitted_at) * 1000.0)
                    self._ttft_ms_all.append(ttft_ms)
                    if rec.estimate.is_short_request or rec.metadata.latency_sensitive:
                        self._ttft_ms_short.append(ttft_ms)
                    else:
                        self._ttft_ms_large.append(ttft_ms)
            self.estimator.update_progress(
                rec.estimate,
                prompt_tokens_processed=rec.prompt_tokens_processed,
                decoded_tokens=rec.decoded_tokens,
                restore_completed=True,
                active_batch_size=bsz,
                spec_accept_rate=spec_accept_rate,
                moe_hit_rate=moe_hit_rate,
                memory_pressure=memory_pressure,
            )

    def complete_request(
        self,
        request_id: int | str,
        *,
        actual_uncached_tokens: int | None = None,
        actual_cached_tokens: int | None = None,
        actual_output_tokens: int | None = None,
        actual_prefill_s: float = 0.0,
        actual_decode_s: float = 0.0,
        actual_kv_ram_restore_s: float = 0.0,
        actual_gdn_unstash_s: float = 0.0,
        actual_total_s: float | None = None,
        spec_accept_rate: float | None = None,
        now: float | None = None,
    ) -> None:
        """Mark request completed, release its slot, and self-tune the cost estimator."""
        ts = float(self._clock() if now is None else now)
        with self._lock:
            rec = self._requests.pop(request_id, None)
            if rec is None:
                return
            self._remove_from_lists_locked(request_id)
            rec.state = "completed"
            rec.completed_at = ts
            self._mark_dependency_key_completed_locked(str(request_id))
            if rec.metadata.agent_id:
                # Track cumulative service time for fairness
                svc = actual_total_s if actual_total_s is not None else max(0.01, actual_prefill_s + actual_decode_s)
                self._agent_service_s[rec.metadata.agent_id] = (
                    self._agent_service_s.get(rec.metadata.agent_id, 0.0) + float(svc)
                )
                # Mark agent-scoped dependency completed if no other request for that agent is pending/active
                if not any(
                    r.metadata.agent_id == rec.metadata.agent_id for r in self._requests.values()
                ):
                    self._mark_dependency_key_completed_locked(rec.metadata.agent_id)
            bsz = max(1, len(self._active_ids) + 1)

        self.estimator.record_completion(
            rec.estimate,
            actual_uncached_tokens=(
                rec.estimate.uncached_tokens if actual_uncached_tokens is None else actual_uncached_tokens
            ),
            actual_cached_tokens=(
                rec.estimate.cached_tokens if actual_cached_tokens is None else actual_cached_tokens
            ),
            actual_output_tokens=(
                max(1, rec.decoded_tokens) if actual_output_tokens is None else actual_output_tokens
            ),
            actual_prefill_s=actual_prefill_s,
            actual_decode_s=actual_decode_s,
            actual_kv_ram_restore_s=actual_kv_ram_restore_s,
            actual_gdn_unstash_s=actual_gdn_unstash_s,
            actual_total_s=actual_total_s,
            agent_id=rec.metadata.agent_id,
            workload_bucket=rec.estimate.workload_bucket,
            active_batch_size=bsz,
            spec_accept_rate=spec_accept_rate,
        )

    def cancel_request(self, request_id: int | str, *, now: float | None = None) -> bool:
        """Cancel a queued, active, or suspended request cleanly without leaking resources."""
        ts = float(self._clock() if now is None else now)
        with self._lock:
            rec = self._requests.pop(request_id, None)
            if rec is None:
                return False
            self._remove_from_lists_locked(request_id)
            rec.state = "cancelled"
            rec.completed_at = ts
            # Unblock dependents waiting on a cancelled request so they never deadlock
            self._mark_dependency_key_completed_locked(str(request_id))
            return True

    def _remove_from_lists_locked(self, request_id: int | str) -> None:
        if request_id in self._queued_ids:
            self._queued_ids.remove(request_id)
        if request_id in self._active_ids:
            self._active_ids.remove(request_id)
        if request_id in self._suspended_ids:
            self._suspended_ids.remove(request_id)

    def _mark_dependency_key_completed_locked(self, key: str) -> None:
        if key in self._completed_key_set:
            return
        if len(self._completed_keys) == self._completed_keys.maxlen:
            old = self._completed_keys.popleft()
            self._completed_key_set.discard(old)
        self._completed_keys.append(key)
        self._completed_key_set.add(key)

    # ------------------------------------------------------------------
    # Dependency graph resolution (ordering + cycle break + blocker boost)
    # ------------------------------------------------------------------

    def _live_dependency_targets_locked(self) -> dict[str, list[int | str]]:
        """Map both ``str(request_id)`` and ``agent_id`` -> live request IDs."""
        mapping: dict[str, list[int | str]] = {}
        for rid, rec in self._requests.items():
            mapping.setdefault(str(rid), []).append(rid)
            if rec.metadata.agent_id:
                mapping.setdefault(rec.metadata.agent_id, []).append(rid)
        return mapping

    def _compute_dependency_state_locked(self) -> tuple[set[int | str], Counter[int | str]]:
        """Return ``(blocked_request_ids, downstream_dependent_counts)`` with cycle safety."""
        targets = self._live_dependency_targets_locked()
        edges: dict[int | str, set[int | str]] = {}
        for rid, rec in self._requests.items():
            if not rec.metadata.blocking_dependencies:
                continue
            deps: set[int | str] = set()
            for dep_key in rec.metadata.blocking_dependencies:
                for target_rid in targets.get(dep_key, ()):
                    if target_rid != rid:
                        deps.add(target_rid)
            if deps:
                edges[rid] = deps

        # Detect and break dependency cycles deterministically so deadlocks cannot occur
        blocked: set[int | str] = set()
        downstream_counts: Counter[int | str] = Counter()

        def _has_path(start: int | str, goal: int | str) -> bool:
            seen: set[int | str] = set()
            stack = list(edges.get(start, ()))
            while stack:
                cur = stack.pop()
                if cur == goal:
                    return True
                if cur in seen:
                    continue
                seen.add(cur)
                stack.extend(edges.get(cur, ()))
            return False

        for rid, deps in list(edges.items()):
            valid_deps: set[int | str] = set()
            for dep_rid in deps:
                if _has_path(dep_rid, rid):
                    # Cycle detected: break edge deterministically by earlier submission
                    r_rec = self._requests[rid]
                    d_rec = self._requests[dep_rid]
                    if (r_rec.submitted_at, str(rid)) < (d_rec.submitted_at, str(dep_rid)):
                        self._dependency_cycles_broken += 1
                        continue
                valid_deps.add(dep_rid)
            if valid_deps:
                blocked.add(rid)
                for dep_rid in valid_deps:
                    downstream_counts[dep_rid] += 1

        return blocked, downstream_counts

    # ------------------------------------------------------------------
    # Scoring & admission selection
    # ------------------------------------------------------------------

    def _is_heavy_prefill(self, rec: ScheduledRequest) -> bool:
        return (
            rec.phase == "prefill"
            and rec.estimate.remaining_prefill_tokens >= self.config.heavy_prefill_tokens
        )

    def _is_fast_lane(self, rec: ScheduledRequest) -> bool:
        return (
            rec.metadata.latency_sensitive
            or rec.estimate.is_short_request
            or not self._is_heavy_prefill(rec)
        )

    def _score_candidate_locked(
        self,
        rec: ScheduledRequest,
        *,
        now: float,
        downstream_dependents: int,
        mean_agent_service: float,
    ) -> tuple[float, str]:
        cfg = self.config
        wait_s = max(0.0, now - rec.submitted_at)
        if wait_s > self._max_observed_wait_s:
            self._max_observed_wait_s = wait_s

        # 1. Hard starvation prevention guarantee
        if wait_s >= cfg.starvation_threshold_s:
            score = 1000.0 + wait_s
            return score, "starvation_prevention"

        # 2. SRPT core
        rem_s = max(0.02, float(rec.estimate.remaining_work_s))
        srpt_term = cfg.srpt_weight / (0.25 + rem_s)

        # 3. Cache affinity
        tier = rec.estimate.cache_tier
        if tier == "vram_hot":
            cache_term = cfg.vram_hot_bonus
        elif tier == "ram_warm":
            cache_term = cfg.ram_warm_bonus
        elif tier == "ssd_warm":
            cache_term = cfg.ssd_warm_bonus
        else:
            cache_term = 0.0

        # 4. Interactive / short-request fast lane
        interactive_term = 0.0
        if rec.metadata.latency_sensitive:
            interactive_term += cfg.latency_sensitive_bonus
        if rec.estimate.is_short_request:
            interactive_term += cfg.short_request_bonus

        # 5. Explicit client priority
        prio_term = float(rec.metadata.priority) * cfg.explicit_priority_weight

        # 6. Dependency unblocking urgency boost
        dep_term = float(downstream_dependents) * cfg.dependency_boost_weight

        # 7. Resumed-from-yield bonus (prevent repeated deferrals after cooperative yield)
        resume_term = cfg.resumed_request_bonus if rec.state == "suspended" else 0.0

        # 8. Continuous aging
        aging_term = wait_s * cfg.aging_rate_per_s
        if cfg.starvation_threshold_s > 0:
            ratio = wait_s / cfg.starvation_threshold_s
            aging_term += (ratio * ratio) * 4.0

        # 9. Fairness penalty for monopolizing agents
        fairness_pen = 0.0
        if rec.metadata.agent_id and mean_agent_service > 0.0:
            ag_svc = self._agent_service_s.get(rec.metadata.agent_id, 0.0)
            if ag_svc > mean_agent_service * 1.5:
                excess = min(3.0, (ag_svc / mean_agent_service) - 1.5)
                fairness_pen = excess * cfg.fairness_penalty_weight

        total_score = (
            srpt_term
            + cache_term
            + interactive_term
            + prio_term
            + dep_term
            + resume_term
            + aging_term
            - fairness_pen
        )

        # Pick dominant human-readable reason for telemetry
        components = [
            (dep_term, "dependency_unblock"),
            (interactive_term, "interactive_fast_lane"),
            (resume_term, "cooperative_resume"),
            (cache_term, f"cache_affinity_{tier}"),
            (aging_term, "queue_aging"),
            (prio_term, "explicit_priority"),
            (srpt_term, "srpt_shortest_remaining"),
        ]
        dominant = max(components, key=lambda pair: pair[0])[1]
        return total_score, dominant

    def _estimate_switching_cost_s(self, victim: ScheduledRequest) -> float:
        """Estimate context switch / yield overhead for a preemptible prefill job."""
        # Cooperative chunk-boundary yield preserves completed KV pages in VRAM/RAM;
        # switching cost is the eventual RAM/GDN restore + chunk boundary overhead.
        base_restore = victim.estimate.restore_total_s
        if base_restore <= 0.0:
            # Estimate RAM KV DMA + GDN stash/unstash for already-processed tokens
            proc = max(0, victim.prompt_tokens_processed)
            base_restore = (proc / 1000.0) * 0.00085 + 0.006
        return max(0.015, base_restore + 0.010)

    def _record_decision_locked(self, dec: SchedulingDecision, now: float, rem_s: float = 0.0) -> None:
        self._decisions_total += 1
        self._decisions_by_reason[dec.reason] += 1
        self._recent_decisions.append(
            {
                "ts": round(now, 4),
                "action": dec.action,
                "request_id": dec.request_id,
                "reason": dec.reason,
                "score": round(dec.score, 3),
                "remaining_work_s": round(rem_s, 4),
                "preempt_victim_id": dec.preempt_victim_id,
            }
        )

    def select_next(
        self,
        *,
        now: float | None = None,
        memory_pressure: float = 0.0,
        available_batch_slots: int | None = None,
        allow_preemption: bool = True,
    ) -> SchedulingDecision:
        """Select the next queued/suspended request to admit (or cooperatively yield a victim).

        Does NOT mutate GPU state. When ``action == "admit"`` or ``"preempt_and_admit"``,
        updates scheduler state registries cleanly.
        """
        ts = float(self._clock() if now is None else now)
        cfg = self.config

        with self._lock:
            self._last_memory_pressure = max(0.0, min(1.0, float(memory_pressure)))
            candidates_ids = list(self._suspended_ids) + list(self._queued_ids)
            if not candidates_ids:
                return SchedulingDecision(action="none", request_id=None, reason="queue_empty")

            blocked, downstream_counts = self._compute_dependency_state_locked()
            eligible_ids = [rid for rid in candidates_ids if rid not in blocked]
            if not eligible_ids:
                dec = SchedulingDecision(action="defer", request_id=None, reason="all_waiting_on_dependencies")
                self._record_decision_locked(dec, ts)
                return dec

            # Mean service time across agents currently waiting (for fairness)
            waiting_agents = [
                self._requests[rid].metadata.agent_id
                for rid in eligible_ids
                if self._requests[rid].metadata.agent_id
            ]
            if waiting_agents:
                mean_svc = sum(self._agent_service_s.get(a, 0.0) for a in waiting_agents) / len(waiting_agents)
            else:
                mean_svc = 0.0

            active_count = len(self._active_ids)
            free_slots = (
                max(0, int(available_batch_slots))
                if available_batch_slots is not None
                else max(0, cfg.max_batch_size - active_count)
            )
            active_heavy = sum(
                1 for rid in self._active_ids if self._is_heavy_prefill(self._requests[rid])
            )

            # Score all eligible candidates
            scored: list[tuple[float, str, ScheduledRequest]] = []
            for rid in eligible_ids:
                rec = self._requests[rid]
                sc, reason = self._score_candidate_locked(
                    rec,
                    now=ts,
                    downstream_dependents=downstream_counts.get(rid, 0),
                    mean_agent_service=mean_svc,
                )
                rec.last_score = sc
                rec.last_reason = reason
                scored.append((sc, reason, rec))
            scored.sort(key=lambda item: (-item[0], item[2].submitted_at, str(item[2].request_id)))

            # Case A: At least one free batch slot -> admit best admissible candidate
            if free_slots > 0:
                reserve_fast_lane = (
                    cfg.max_batch_size >= 2
                    and cfg.fast_lane_reserved_slots > 0
                    and free_slots <= cfg.fast_lane_reserved_slots
                )
                chosen: tuple[float, str, ScheduledRequest] | None = None
                for sc, reason, rec in scored:
                    is_heavy = self._is_heavy_prefill(rec)
                    is_starving = reason == "starvation_prevention"
                    if is_heavy:
                        # Always respect max_concurrent_prefills so multiple heavy cold prefills
                        # do not pile into active slots and serialize/starve each other.
                        if cfg.max_concurrent_prefills > 0 and active_heavy >= cfg.max_concurrent_prefills:
                            continue
                        if not is_starving:
                            if reserve_fast_lane and active_count > 0:
                                # Keep last slot reserved for short/warm/interactive fast lane
                                # unless no other work is active or a heavy job is starving
                                continue
                            if (
                                self._last_memory_pressure >= cfg.memory_pressure_defer_threshold
                                and active_count > 0
                            ):
                                self._memory_deferrals_total += 1
                                continue
                    chosen = (sc, reason, rec)
                    break

                if chosen is None:
                    dec = SchedulingDecision(
                        action="defer",
                        request_id=None,
                        reason="heavy_prefill_or_memory_cap",
                    )
                    self._record_decision_locked(dec, ts)
                    return dec

                sc, reason, rec = chosen
                was_suspended = rec.state == "suspended"
                self._admit_record_locked(rec, ts, reason, downstream_counts.get(rec.request_id, 0), scored)
                if was_suspended:
                    self.chunk_controller.record_resumption()
                dec = SchedulingDecision(
                    action="admit",
                    request_id=rec.request_id,
                    reason=reason,
                    score=sc,
                )
                self._record_decision_locked(dec, ts, rec.estimate.remaining_work_s)
                return dec

            # Case B: All batch slots full -> evaluate safe cooperative chunk-boundary yield
            if not allow_preemption:
                return SchedulingDecision(action="none", request_id=None, reason="slots_full")

            top_sc, top_reason, top_rec = scored[0]
            is_urgent = (
                top_rec.estimate.is_short_request
                or top_rec.metadata.latency_sensitive
                or top_rec.metadata.priority >= 4
                or downstream_counts.get(top_rec.request_id, 0) > 0
            )
            if not is_urgent:
                return SchedulingDecision(action="none", request_id=None, reason="slots_full_no_urgent")

            victim_choice = self._select_preemption_victim_locked(top_rec, ts)
            if victim_choice is None:
                return SchedulingDecision(action="none", request_id=None, reason="preemption_guarded")

            victim, sw_cost_s = victim_choice
            # Suspend victim cleanly at cooperative chunk boundary
            self._active_ids.remove(victim.request_id)
            victim.state = "suspended"
            victim.preemption_count += 1
            victim.last_preempted_at = ts
            self._suspended_ids.append(victim.request_id)
            self._preemptions_total += 1
            self._switching_cost_ms_total += sw_cost_s * 1000.0
            self.chunk_controller.record_yield()

            was_suspended = top_rec.state == "suspended"
            self._admit_record_locked(
                top_rec,
                ts,
                f"cooperative_yield:{top_reason}",
                downstream_counts.get(top_rec.request_id, 0),
                scored,
            )
            if was_suspended:
                self.chunk_controller.record_resumption()

            dec = SchedulingDecision(
                action="preempt_and_admit",
                request_id=top_rec.request_id,
                reason=f"cooperative_yield:{top_reason}",
                score=top_sc,
                preempt_victim_id=victim.request_id,
                estimated_switching_cost_s=sw_cost_s,
            )
            self._record_decision_locked(dec, ts, top_rec.estimate.remaining_work_s)
            return dec

    def _select_preemption_victim_locked(
        self,
        urgent: ScheduledRequest,
        now: float,
    ) -> tuple[ScheduledRequest, float] | None:
        """Choose a safe preemptible active prefill victim, respecting dwell & switching cost."""
        cfg = self.config
        best_victim: ScheduledRequest | None = None
        best_sw_cost = 0.0
        best_rem = -1.0

        for rid in self._active_ids:
            cand = self._requests[rid]
            if not cand.metadata.preemptible:
                continue
            # Decode-first protection: never preempt an active streaming decode job
            if cand.phase != "prefill":
                continue
            if cand.preemption_count >= cfg.max_preemptions_per_request:
                continue
            if cand.last_preempted_at is not None and (now - cand.last_preempted_at) < cfg.preemption_cooldown_s:
                self._yield_rejected_dwell += 1
                continue

            sw_cost_s = self._estimate_switching_cost_s(cand)
            min_dwell_s = max(cfg.base_min_dwell_s, sw_cost_s * cfg.dwell_cost_multiplier)
            ref_ts = (
                cand.last_resumed_at
                if cand.last_resumed_at is not None
                else (cand.admitted_at if cand.admitted_at is not None else now)
            )
            ran_s = now - ref_ts
            if ran_s < min_dwell_s:
                self._yield_rejected_dwell += 1
                continue

            rem_s = cand.estimate.remaining_work_s
            if rem_s < max(cfg.min_remaining_to_preempt_s, sw_cost_s * 3.0):
                self._yield_rejected_cost += 1
                continue

            # Ensure urgent job actually completes significantly faster than victim's remaining work
            benefit_s = rem_s - urgent.estimate.remaining_work_s
            if benefit_s <= sw_cost_s * cfg.switching_benefit_ratio:
                self._yield_rejected_cost += 1
                continue

            # Do not preempt higher-priority or critical requests for lower-priority ones
            if cand.metadata.priority > urgent.metadata.priority + 2:
                continue

            if rem_s > best_rem:
                best_rem = rem_s
                best_victim = cand
                best_sw_cost = sw_cost_s

        if best_victim is None:
            return None
        return best_victim, best_sw_cost

    def _admit_record_locked(
        self,
        rec: ScheduledRequest,
        now: float,
        reason: str,
        downstream_count: int,
        all_scored: list[tuple[float, str, ScheduledRequest]],
    ) -> None:
        if rec.request_id in self._queued_ids:
            self._queued_ids.remove(rec.request_id)
        if rec.request_id in self._suspended_ids:
            self._suspended_ids.remove(rec.request_id)
        rec.state = "active"
        if rec.admitted_at is None:
            rec.admitted_at = now
            wait_ms = max(0.0, (now - rec.submitted_at) * 1000.0)
            self._queue_delays_ms.append(wait_ms)
        rec.last_resumed_at = now
        self._active_ids.append(rec.request_id)

        tier = rec.estimate.cache_tier
        if tier == "vram_hot":
            self._vram_hot_admissions += 1
        elif tier == "ram_warm":
            self._ram_warm_admissions += 1
        else:
            self._cold_admissions += 1

        if reason.startswith("cache_affinity_"):
            self._cache_affinity_wins += 1
        elif reason == "starvation_prevention":
            self._starvation_promotions_total += 1
        elif reason == "queue_aging":
            self._aging_boosts_total += 1
        if downstream_count > 0:
            self._dependency_boosts_total += 1
        elif len(all_scored) > 1 and (now - rec.submitted_at) >= self.config.starvation_threshold_s * 0.5:
            self._aging_boosts_total += 1

    # ------------------------------------------------------------------
    # Dynamic cooperative chunk selection
    # ------------------------------------------------------------------

    def select_chunk_policy(
        self,
        *,
        memory_pressure: float = 0.0,
        cache_pressure: float = 0.0,
    ) -> ChunkDecision:
        """Select safe prefill chunk size from current scheduler queue & active batch."""
        with self._lock:
            pending_recs = [self._requests[rid] for rid in self._queued_ids] + [
                self._requests[rid] for rid in self._suspended_ids
            ]
            pending_interactive = sum(1 for r in pending_recs if r.metadata.latency_sensitive)
            pending_short = sum(1 for r in pending_recs if r.estimate.is_short_request)
            active_decode = sum(
                1 for rid in self._active_ids if self._requests[rid].phase == "decode"
            )
            max_rem_prefill = max(
                (self._requests[rid].estimate.remaining_prefill_tokens for rid in self._active_ids),
                default=0,
            )
        est_tel = self.estimator.telemetry_snapshot()
        return self.chunk_controller.select_chunk_policy(
            pending_interactive_count=pending_interactive,
            pending_short_count=pending_short,
            pending_total=len(pending_recs),
            active_decode_count=active_decode,
            active_prefill_remaining_tokens=max_rem_prefill,
            recent_prefill_tps=float(est_tel.get("prefill_tps_ewma", 3600.0)),
            memory_pressure=memory_pressure,
            cache_pressure=cache_pressure,
        )

    # ------------------------------------------------------------------
    # Versioned machine-readable telemetry (Phase 5)
    # ------------------------------------------------------------------

    def telemetry_snapshot(self, *, persistent_agents_override: int | None = None) -> dict[str, Any]:
        """Return versioned telemetry covering all adaptive scheduler signals."""
        with self._lock:
            q_delays = list(self._queue_delays_ms)
            ttfts = list(self._ttft_ms_all)
            ttfts_short = list(self._ttft_ms_short)
            ttfts_large = list(self._ttft_ms_large)

            active_agents = {
                self._requests[rid].metadata.agent_id
                for rid in self._active_ids
                if self._requests[rid].metadata.agent_id
            }
            queued_agents = {
                self._requests[rid].metadata.agent_id
                for rid in self._queued_ids
                if self._requests[rid].metadata.agent_id
            }
            suspended_agents = {
                self._requests[rid].metadata.agent_id
                for rid in self._suspended_ids
                if self._requests[rid].metadata.agent_id
            }
            persistent_count = (
                int(persistent_agents_override)
                if persistent_agents_override is not None
                else len(self._persistent_agents)
            )

            active_detail = [
                {
                    "request_id": rec.request_id,
                    "agent_id": rec.metadata.agent_id,
                    "phase": rec.phase,
                    "priority": rec.metadata.priority,
                    "cache_tier": rec.estimate.cache_tier,
                    "estimated_cost_s": round(rec.estimate.total_cost_s, 4),
                    "remaining_work_s": round(rec.estimate.remaining_work_s, 4),
                    "confidence": round(rec.estimate.confidence, 4),
                    "preemption_count": rec.preemption_count,
                }
                for rid in self._active_ids
                for rec in (self._requests[rid],)
            ]

            free_slots = max(0, self.config.max_batch_size - len(self._active_ids))
            # Jain fairness index over per-agent service
            svc_vals = [v for v in self._agent_service_s.values() if v > 0]
            if len(svc_vals) >= 2:
                s1 = sum(svc_vals)
                s2 = sum(v * v for v in svc_vals)
                jain = (s1 * s1) / (len(svc_vals) * s2) if s2 > 0 else 1.0
            else:
                jain = 1.0

            payload = {
                "schema_version": TELEMETRY_SCHEMA_VERSION,
                "enabled": True,
                "agents": {
                    "active": len(active_agents) or len(self._active_ids),
                    "queued": len(queued_agents) or len(self._queued_ids),
                    "suspended": len(suspended_agents) or len(self._suspended_ids),
                    "persistent": persistent_count,
                    "active_requests": len(self._active_ids),
                    "queued_requests": len(self._queued_ids),
                    "suspended_requests": len(self._suspended_ids),
                },
                "active_requests": active_detail,
                "cost_estimator": self.estimator.telemetry_snapshot(),
                "queue_delays_ms": {
                    "count": len(q_delays),
                    "mean": round(sum(q_delays) / len(q_delays), 3) if q_delays else 0.0,
                    "p50": round(_percentile(q_delays, 50.0), 3),
                    "p95": round(_percentile(q_delays, 95.0), 3),
                    "p99": round(_percentile(q_delays, 99.0), 3),
                    "max": round(max(q_delays), 3) if q_delays else 0.0,
                },
                "ttft_ms": {
                    "count": len(ttfts),
                    "mean": round(sum(ttfts) / len(ttfts), 3) if ttfts else 0.0,
                    "p50": round(_percentile(ttfts, 50.0), 3),
                    "p95": round(_percentile(ttfts, 95.0), 3),
                    "p99": round(_percentile(ttfts, 99.0), 3),
                    "max": round(max(ttfts), 3) if ttfts else 0.0,
                    "short_p95": round(_percentile(ttfts_short, 95.0), 3),
                    "large_p95": round(_percentile(ttfts_large, 95.0), 3),
                },
                "decisions": {
                    "total": self._decisions_total,
                    "by_reason": dict(self._decisions_by_reason),
                    "recent": list(self._recent_decisions)[-16:],
                },
                "chunked_prefill": self.chunk_controller.telemetry_snapshot(),
                "cache_affinity": {
                    "vram_hot_admissions": self._vram_hot_admissions,
                    "ram_warm_admissions": self._ram_warm_admissions,
                    "cold_admissions": self._cold_admissions,
                    "affinity_wins_total": self._cache_affinity_wins,
                },
                "switching_costs": {
                    "preemptions_total": self._preemptions_total,
                    "rejected_by_cost_total": self._yield_rejected_cost,
                    "rejected_by_dwell_total": self._yield_rejected_dwell,
                    "total_switching_cost_ms": round(self._switching_cost_ms_total, 3),
                },
                "starvation_prevention": {
                    "aging_boosts_total": self._aging_boosts_total,
                    "starvation_promotions_total": self._starvation_promotions_total,
                    "dependency_boosts_total": self._dependency_boosts_total,
                    "dependency_cycles_broken": self._dependency_cycles_broken,
                    "memory_deferrals_total": self._memory_deferrals_total,
                    "max_wait_s": round(self._max_observed_wait_s, 3),
                    "jain_fairness": round(jain, 4),
                },
                "priority_distribution": {
                    tier: int(self._priority_dist.get(tier, 0))
                    for tier in ("critical", "high", "normal", "low", "background")
                },
                "capacity": {
                    "max_batch_size": self.config.max_batch_size,
                    "active_slots": len(self._active_ids),
                    "fast_lane_reserved_slots": self.config.fast_lane_reserved_slots,
                    "estimated_available_slots": free_slots,
                    "memory_pressure": round(self._last_memory_pressure, 4),
                },
            }
            return payload
