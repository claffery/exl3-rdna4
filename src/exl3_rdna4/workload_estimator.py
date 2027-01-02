"""Lightweight, self-tuning request workload cost estimator for EXL3 inference.

Pure-Python, zero-GPU, zero-LLM cost model that estimates prefill, cache-restore,
and decode execution time from:
  - actual tokenizer-measured prompt length and uncached token count
  - cache tier (``vram_hot``, ``ram_warm``, ``ssd_warm``, ``cold``)
  - estimated KV and GDN restoration latency
  - rolling EWMA prefill and decode throughput
  - learned expected output length per agent and per workload bucket (bounded by ``max_tokens``)
  - context length, active batch size, speculative acceptance rate, MoE hit rate, and memory pressure

Maintains rolling averages, prediction confidence, live remaining-work updates,
and predicted-vs-actual error telemetry (MAE, MAPE, bias).
"""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass, field
import math
import threading
import time
from typing import Any


CACHE_TIERS = ("vram_hot", "ram_warm", "ssd_warm", "cold")


@dataclass(frozen=True)
class EstimatorConfig:
    """Calibrated baseline parameters (defaults anchored to RX 9070 XT measurements)."""

    # Throughput baselines (tokens/sec)
    initial_prefill_tps: float = 3600.0
    initial_decode_tps_single: float = 180.0
    min_prefill_tps: float = 400.0
    max_prefill_tps: float = 20000.0
    min_decode_tps: float = 15.0
    max_decode_tps: float = 2000.0

    # Restoration latency baselines (milliseconds)
    initial_kv_ram_ms_per_1k: float = 0.85   # ~32 ms for 38.9K Q2 RAM KV DMA
    initial_kv_ssd_ms_per_1k: float = 6.0
    initial_gdn_unstash_ms: float = 6.0      # ~5.1-5.9 ms GPU GDN unstash
    prefix_lookup_ms_per_10k: float = 0.7

    # Online EWMA learning rates
    throughput_alpha: float = 0.20
    restore_alpha: float = 0.20
    output_len_alpha: float = 0.25

    # Expected output heuristics when no history exists (clamped to max_tokens)
    default_expected_output_ratio: float = 0.25
    default_output_priors: dict[str, float] = field(
        default_factory=lambda: {
            "short_interactive": 96.0,
            "tool_call": 110.0,
            "coding_turn": 220.0,
            "long_context_qa": 180.0,
            "long_generation": 640.0,
            "default": 192.0,
        }
    )

    # Short-request classification thresholds
    short_request_cost_s: float = 1.5
    short_request_uncached_tokens: int = 1024

    # Rolling error telemetry window
    error_window: int = 256
    max_tracked_agents: int = 512


@dataclass
class RequestCostInput:
    """Feature vector describing an incoming or active inference request."""

    request_id: int | str
    prompt_tokens: int
    uncached_tokens: int
    max_tokens: int
    cache_tier: str = "cold"
    agent_id: str | None = None
    workload_type: str | None = None
    expected_output_tokens: int | None = None
    active_batch_size: int = 1
    spec_accept_rate: float | None = None
    moe_hit_rate: float | None = None
    memory_pressure: float = 0.0
    has_tools: bool = False
    latency_sensitive: bool = False


@dataclass
class CostEstimate:
    """Structured cost and remaining-work estimate for a single request."""

    request_id: int | str
    workload_bucket: str
    cache_tier: str
    prompt_tokens: int
    uncached_tokens: int
    cached_tokens: int
    max_tokens: int
    expected_output_tokens: float
    prefill_cost_s: float
    restore_kv_cost_s: float
    restore_gdn_cost_s: float
    restore_total_s: float
    decode_cost_s: float
    total_cost_s: float
    remaining_prefill_tokens: int
    remaining_output_tokens: float
    remaining_work_s: float
    confidence: float
    is_short_request: bool
    created_at: float = field(default_factory=time.monotonic)
    updated_at: float = field(default_factory=time.monotonic)

    def to_dict(self) -> dict[str, Any]:
        return {
            "request_id": self.request_id,
            "workload_bucket": self.workload_bucket,
            "cache_tier": self.cache_tier,
            "prompt_tokens": self.prompt_tokens,
            "uncached_tokens": self.uncached_tokens,
            "cached_tokens": self.cached_tokens,
            "max_tokens": self.max_tokens,
            "expected_output_tokens": round(self.expected_output_tokens, 2),
            "prefill_cost_s": round(self.prefill_cost_s, 4),
            "restore_kv_cost_s": round(self.restore_kv_cost_s, 4),
            "restore_gdn_cost_s": round(self.restore_gdn_cost_s, 4),
            "restore_total_s": round(self.restore_total_s, 4),
            "decode_cost_s": round(self.decode_cost_s, 4),
            "total_cost_s": round(self.total_cost_s, 4),
            "remaining_prefill_tokens": self.remaining_prefill_tokens,
            "remaining_output_tokens": round(self.remaining_output_tokens, 2),
            "remaining_work_s": round(self.remaining_work_s, 4),
            "confidence": round(self.confidence, 4),
            "is_short_request": self.is_short_request,
        }


@dataclass
class _RollingStat:
    """Welford + EWMA tracker for online length and latency statistics."""

    count: int = 0
    ewma: float = 0.0
    mean: float = 0.0
    m2: float = 0.0
    last_seen: float = 0.0

    def update(self, value: float, alpha: float, now: float) -> None:
        v = float(value)
        if self.count == 0:
            self.ewma = v
            self.mean = v
            self.m2 = 0.0
            self.count = 1
        else:
            self.count += 1
            delta = v - self.mean
            self.mean += delta / self.count
            delta2 = v - self.mean
            self.m2 += delta * delta2
            self.ewma = (1.0 - alpha) * self.ewma + alpha * v
        self.last_seen = now

    @property
    def stddev(self) -> float:
        if self.count < 2:
            return 0.0
        return math.sqrt(max(0.0, self.m2 / (self.count - 1)))

    @property
    def cv(self) -> float:
        """Coefficient of variation (0 when stable, higher when noisy)."""
        denom = max(1.0, abs(self.ewma))
        return self.stddev / denom


def infer_workload_bucket(req: RequestCostInput) -> str:
    """Deterministically classify a request into a workload bucket without any LLM."""
    if req.workload_type:
        return str(req.workload_type)
    if req.has_tools:
        return "tool_call"
    if req.latency_sensitive or (req.prompt_tokens <= 2048 and req.max_tokens <= 512):
        return "short_interactive"
    if req.max_tokens >= 2048 and req.uncached_tokens <= 4096 and req.expected_output_tokens and req.expected_output_tokens >= 512:
        return "long_generation"
    if req.prompt_tokens >= 16384:
        return "long_context_qa"
    if req.agent_id:
        return "coding_turn"
    return "default"


def _normalize_tier(tier: str | None) -> str:
    t = str(tier or "cold").strip().lower()
    if t in CACHE_TIERS:
        return t
    if "vram" in t or "hot" in t:
        return "vram_hot"
    if "ram" in t or "warm" in t:
        return "ram_warm"
    if "ssd" in t or "disk" in t:
        return "ssd_warm"
    return "cold"


class WorkloadCostEstimator:
    """Self-tuning execution cost and remaining-work estimator.

    Thread-safe for concurrent HTTP submission and background generator-loop updates.
    """

    def __init__(
        self,
        config: EstimatorConfig | None = None,
        *,
        clock: Any = None,
    ) -> None:
        self.config = config or EstimatorConfig()
        self._clock = clock or time.monotonic
        self._lock = threading.RLock()

        # Online EWMA hardware throughput & restore models
        self._prefill_tps: float = float(self.config.initial_prefill_tps)
        self._decode_tps_single: float = float(self.config.initial_decode_tps_single)
        self._kv_ram_ms_per_1k: float = float(self.config.initial_kv_ram_ms_per_1k)
        self._kv_ssd_ms_per_1k: float = float(self.config.initial_kv_ssd_ms_per_1k)
        self._gdn_unstash_ms: float = float(self.config.initial_gdn_unstash_ms)

        self._prefill_samples: int = 0
        self._decode_samples: int = 0
        self._restore_samples: int = 0

        # Per-agent and per-workload-bucket expected output length trackers
        self._agent_output_stats: dict[str, _RollingStat] = {}
        self._bucket_output_stats: dict[str, _RollingStat] = {}
        # Online client-hint reliability tracker (maps agent_id -> EWMA relative hint error)
        self._agent_hint_err_ewma: dict[str, float] = {}
        self._agent_hint_samples: dict[str, int] = {}
        self._last_hints: dict[int | str, float] = {}

        # Predicted vs. actual completion tracking
        self._error_records: deque[tuple[float, float]] = deque(maxlen=max(16, int(self.config.error_window)))
        self._completions_total: int = 0
        self._abs_error_sum_s: float = 0.0
        self._rel_error_sum: float = 0.0
        self._bias_sum_s: float = 0.0

    # ------------------------------------------------------------------
    # Scaling helpers (pure arithmetic, deterministic)
    # ------------------------------------------------------------------

    @staticmethod
    def _batch_decode_factor(batch_size: int) -> float:
        """Per-stream decode speed multiplier relative to single-stream baseline.

        Calibrated to RX 9070 XT measured multi-stream scaling (1s=1.0, 2s~0.74,
        4s~0.44, 6s~0.28, 8s~0.22).
        """
        b = max(1, int(batch_size))
        if b == 1:
            return 1.0
        return 1.0 / (1.0 + 0.42 * (b - 1))

    @staticmethod
    def _context_prefill_factor(prompt_tokens: int) -> float:
        """Mild attention-overhead slowdown as total context length grows."""
        k = max(0.0, float(prompt_tokens) / 1000.0)
        return 1.0 + 0.0008 * k

    @staticmethod
    def _context_decode_factor(prompt_tokens: int) -> float:
        """Per-token KV attention bandwidth slowdown at longer contexts."""
        k = max(0.0, float(prompt_tokens) / 1000.0)
        return 1.0 + 0.0025 * k

    @staticmethod
    def _spec_decode_factor(spec_accept_rate: float | None) -> float:
        """Throughput factor from speculative acceptance rate (neutral at 0.5)."""
        if spec_accept_rate is None:
            return 1.0
        r = max(0.0, min(1.0, float(spec_accept_rate)))
        return 0.65 + 0.70 * r

    @staticmethod
    def _moe_and_pressure_slowdown(
        moe_hit_rate: float | None,
        memory_pressure: float,
    ) -> float:
        """Slowdown multiplier (>= 1.0) from MoE offload misses and memory pressure."""
        slowdown = 1.0
        if moe_hit_rate is not None:
            hr = max(0.0, min(1.0, float(moe_hit_rate)))
            # 100% resident -> 1.0x; 95% -> 1.04x; 80% -> 1.18x; 50% -> 1.55x
            slowdown *= 1.0 + 1.1 * (1.0 - hr)
        p = max(0.0, min(1.0, float(memory_pressure)))
        if p > 0.5:
            slowdown *= 1.0 + 0.6 * (p - 0.5)
        return slowdown

    def _effective_rates_locked(
        self,
        *,
        prompt_tokens: int,
        active_batch_size: int,
        spec_accept_rate: float | None,
        moe_hit_rate: float | None,
        memory_pressure: float,
    ) -> tuple[float, float]:
        slowdown = self._moe_and_pressure_slowdown(moe_hit_rate, memory_pressure)
        eff_prefill_tps = self._prefill_tps / (
            self._context_prefill_factor(prompt_tokens) * slowdown
        )
        eff_decode_tps = (
            self._decode_tps_single
            * self._batch_decode_factor(active_batch_size)
            * self._spec_decode_factor(spec_accept_rate)
            / (self._context_decode_factor(prompt_tokens) * slowdown)
        )
        eff_prefill_tps = max(self.config.min_prefill_tps * 0.25, eff_prefill_tps)
        eff_decode_tps = max(self.config.min_decode_tps * 0.25, eff_decode_tps)
        return eff_prefill_tps, eff_decode_tps

    def _predict_output_tokens_locked(
        self,
        req: RequestCostInput,
        bucket: str,
    ) -> tuple[float, float]:
        """Predict expected output tokens (<= max_tokens) and confidence in [0.15, 0.98]."""
        max_toks = max(1, int(req.max_tokens))

        prior = float(
            self.config.default_output_priors.get(
                bucket,
                self.config.default_output_priors.get("default", 192.0),
            )
        )
        # Never assume full max_tokens by default; use min(prior, max_tokens) and cap cleanly
        ratio_prior = max(16.0, max_toks * self.config.default_expected_output_ratio)
        base_prior = min(float(max_toks), min(prior, max(ratio_prior, min(prior, 256.0))))
        if max_toks <= prior:
            base_prior = max(1.0, min(float(max_toks), max_toks * 0.75))

        bucket_stat = self._bucket_output_stats.get(bucket)
        agent_stat = self._agent_output_stats.get(req.agent_id) if req.agent_id else None

        weighted_sum = base_prior * 1.0
        total_weight = 1.0
        evidence_samples = 0
        cv_penalty = 0.25

        if bucket_stat is not None and bucket_stat.count > 0:
            w = min(4.0, float(bucket_stat.count))
            weighted_sum += min(float(max_toks), bucket_stat.ewma) * w
            total_weight += w
            evidence_samples += bucket_stat.count
            cv_penalty = min(cv_penalty, min(0.45, bucket_stat.cv * 0.35))

        if agent_stat is not None and agent_stat.count > 0:
            # Per-agent history carries strongest signal once warm
            w = min(8.0, float(agent_stat.count) * 1.5)
            weighted_sum += min(float(max_toks), agent_stat.ewma) * w
            total_weight += w
            evidence_samples += agent_stat.count * 2
            cv_penalty = min(cv_penalty, min(0.40, agent_stat.cv * 0.30))

        if req.expected_output_tokens is not None and req.expected_output_tokens > 0:
            hint = float(min(max_toks, max(1, int(req.expected_output_tokens))))
            self._last_hints[req.request_id] = hint
            # Automatically discount client hints that historically mispredict actual length
            hint_err = self._agent_hint_err_ewma.get(req.agent_id, 0.0) if req.agent_id else 0.0
            hint_n = self._agent_hint_samples.get(req.agent_id, 0) if req.agent_id else 0
            if hint_n >= 1 and hint_err > 0.5:
                # Bad/adversarial hint -> decay weight aggressively so observed history dominates
                hint_w = max(0.15, 1.5 / (1.0 + 4.0 * hint_err * hint_err))
            else:
                hint_w = 5.0 if (agent_stat is None or agent_stat.count < 2) else 2.0
            weighted_sum += hint * hint_w
            total_weight += hint_w
            evidence_samples += 4 if hint_w >= 1.5 else 1

        predicted = max(1.0, min(float(max_toks), weighted_sum / total_weight))

        # Confidence rises smoothly with evidence samples and throughput calibration
        hw_bonus = 0.12 if (self._prefill_samples >= 3 and self._decode_samples >= 3) else 0.0
        sample_conf = 1.0 - math.exp(-float(evidence_samples) / 6.0)
        confidence = max(0.15, min(0.98, 0.25 + 0.65 * sample_conf + hw_bonus - cv_penalty))
        return predicted, confidence

    def _estimate_restore_cost_locked(
        self,
        *,
        cached_tokens: int,
        cache_tier: str,
    ) -> tuple[float, float]:
        """Return ``(restore_kv_cost_s, restore_gdn_cost_s)``."""
        if cached_tokens <= 0 or cache_tier == "cold":
            return 0.0, 0.0

        lookup_ms = (cached_tokens / 10000.0) * self.config.prefix_lookup_ms_per_10k
        if cache_tier == "vram_hot":
            # Resident in VRAM: only tiny lookup + optional GDN state pointer bind
            return lookup_ms / 1000.0, min(0.002, (self._gdn_unstash_ms * 0.25) / 1000.0)
        if cache_tier == "ram_warm":
            kv_ms = lookup_ms + (cached_tokens / 1000.0) * self._kv_ram_ms_per_1k
            gdn_ms = self._gdn_unstash_ms
            return kv_ms / 1000.0, gdn_ms / 1000.0
        # ssd_warm
        kv_ms = lookup_ms + (cached_tokens / 1000.0) * self._kv_ssd_ms_per_1k
        gdn_ms = self._gdn_unstash_ms * 1.5
        return kv_ms / 1000.0, gdn_ms / 1000.0

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def estimate(self, req: RequestCostInput) -> CostEstimate:
        """Compute an initial ``CostEstimate`` for a request."""
        prompt_tokens = max(1, int(req.prompt_tokens))
        uncached_tokens = max(0, min(prompt_tokens, int(req.uncached_tokens)))
        cached_tokens = max(0, prompt_tokens - uncached_tokens)
        max_tokens = max(1, int(req.max_tokens))
        tier = _normalize_tier(req.cache_tier)
        if cached_tokens == 0:
            tier = "cold"
        bucket = infer_workload_bucket(req)
        now = float(self._clock())

        with self._lock:
            eff_prefill_tps, eff_decode_tps = self._effective_rates_locked(
                prompt_tokens=prompt_tokens,
                active_batch_size=req.active_batch_size,
                spec_accept_rate=req.spec_accept_rate,
                moe_hit_rate=req.moe_hit_rate,
                memory_pressure=req.memory_pressure,
            )
            restore_kv_s, restore_gdn_s = self._estimate_restore_cost_locked(
                cached_tokens=cached_tokens,
                cache_tier=tier,
            )
            expected_out, confidence = self._predict_output_tokens_locked(req, bucket)

        restore_total_s = restore_kv_s + restore_gdn_s
        prefill_cost_s = float(uncached_tokens) / eff_prefill_tps if uncached_tokens > 0 else 0.0
        decode_cost_s = expected_out / eff_decode_tps
        total_cost_s = restore_total_s + prefill_cost_s + decode_cost_s
        is_short = (
            total_cost_s <= self.config.short_request_cost_s
            or (
                uncached_tokens <= self.config.short_request_uncached_tokens
                and expected_out <= 256.0
                and total_cost_s <= self.config.short_request_cost_s * 1.5
            )
        )
        return CostEstimate(
            request_id=req.request_id,
            workload_bucket=bucket,
            cache_tier=tier,
            prompt_tokens=prompt_tokens,
            uncached_tokens=uncached_tokens,
            cached_tokens=cached_tokens,
            max_tokens=max_tokens,
            expected_output_tokens=expected_out,
            prefill_cost_s=prefill_cost_s,
            restore_kv_cost_s=restore_kv_s,
            restore_gdn_cost_s=restore_gdn_s,
            restore_total_s=restore_total_s,
            decode_cost_s=decode_cost_s,
            total_cost_s=total_cost_s,
            remaining_prefill_tokens=uncached_tokens,
            remaining_output_tokens=expected_out,
            remaining_work_s=total_cost_s,
            confidence=confidence,
            is_short_request=is_short,
            created_at=now,
            updated_at=now,
        )

    def update_progress(
        self,
        estimate: CostEstimate,
        *,
        prompt_tokens_processed: int,
        decoded_tokens: int,
        restore_completed: bool = True,
        active_batch_size: int = 1,
        spec_accept_rate: float | None = None,
        moe_hit_rate: float | None = None,
        memory_pressure: float = 0.0,
    ) -> CostEstimate:
        """Update remaining prefill, remaining output, and remaining time in place."""
        now = float(self._clock())
        processed = max(0, int(prompt_tokens_processed))
        decoded = max(0, int(decoded_tokens))

        # Uncached prompt tokens still remaining after accounting for cached prefix
        uncached_done = max(0, processed - estimate.cached_tokens)
        rem_prefill = max(0, estimate.uncached_tokens - uncached_done)
        if decoded > 0:
            rem_prefill = 0

        # If generation exceeds initial expected_output_tokens, expand smoothly up to max_tokens
        exp_out = estimate.expected_output_tokens
        if decoded >= exp_out and decoded < estimate.max_tokens:
            headroom = estimate.max_tokens - decoded
            exp_out = min(float(estimate.max_tokens), float(decoded) + min(float(headroom), max(32.0, headroom * 0.35)))
        rem_output = max(0.0, min(float(estimate.max_tokens - decoded), exp_out - float(decoded)))
        if decoded >= estimate.max_tokens:
            rem_output = 0.0

        with self._lock:
            eff_prefill_tps, eff_decode_tps = self._effective_rates_locked(
                prompt_tokens=estimate.prompt_tokens,
                active_batch_size=active_batch_size,
                spec_accept_rate=spec_accept_rate,
                moe_hit_rate=moe_hit_rate,
                memory_pressure=memory_pressure,
            )

        rem_restore_s = 0.0 if (restore_completed or processed > 0 or decoded > 0) else estimate.restore_total_s
        rem_prefill_s = float(rem_prefill) / eff_prefill_tps if rem_prefill > 0 else 0.0
        rem_decode_s = rem_output / eff_decode_tps if rem_output > 0 else 0.0

        estimate.expected_output_tokens = exp_out
        estimate.remaining_prefill_tokens = rem_prefill
        estimate.remaining_output_tokens = rem_output
        estimate.remaining_work_s = rem_restore_s + rem_prefill_s + rem_decode_s
        estimate.updated_at = now
        return estimate

    def record_completion(
        self,
        estimate: CostEstimate | None,
        *,
        actual_uncached_tokens: int,
        actual_cached_tokens: int,
        actual_output_tokens: int,
        actual_prefill_s: float,
        actual_decode_s: float,
        actual_kv_ram_restore_s: float = 0.0,
        actual_gdn_unstash_s: float = 0.0,
        actual_total_s: float | None = None,
        agent_id: str | None = None,
        workload_bucket: str | None = None,
        active_batch_size: int = 1,
        spec_accept_rate: float | None = None,
    ) -> None:
        """Self-tune throughput, restore cost, output length, and prediction-error stats."""
        now = float(self._clock())
        alpha_tp = self.config.throughput_alpha
        alpha_rs = self.config.restore_alpha
        alpha_out = self.config.output_len_alpha
        bucket = workload_bucket or (estimate.workload_bucket if estimate is not None else "default")

        with self._lock:
            # 1. Update prefill tok/s EWMA (require meaningful uncached work to avoid timer noise)
            if actual_uncached_tokens >= 256 and actual_prefill_s > 0.01:
                prompt_tot = actual_uncached_tokens + max(0, actual_cached_tokens)
                raw_tps = float(actual_uncached_tokens) / float(actual_prefill_s)
                norm_tps = raw_tps * self._context_prefill_factor(prompt_tot)
                norm_tps = max(self.config.min_prefill_tps, min(self.config.max_prefill_tps, norm_tps))
                self._prefill_tps = (
                    norm_tps
                    if self._prefill_samples == 0
                    else (1.0 - alpha_tp) * self._prefill_tps + alpha_tp * norm_tps
                )
                self._prefill_samples += 1

            # 2. Update single-stream normalized decode tok/s EWMA
            if actual_output_tokens >= 4 and actual_decode_s > 0.01:
                prompt_tot = actual_uncached_tokens + max(0, actual_cached_tokens)
                raw_dtps = float(actual_output_tokens) / float(actual_decode_s)
                denom = max(
                    0.1,
                    self._batch_decode_factor(active_batch_size)
                    * self._spec_decode_factor(spec_accept_rate),
                )
                norm_dtps = raw_dtps * self._context_decode_factor(prompt_tot) / denom
                norm_dtps = max(self.config.min_decode_tps, min(self.config.max_decode_tps, norm_dtps))
                self._decode_tps_single = (
                    norm_dtps
                    if self._decode_samples == 0
                    else (1.0 - alpha_tp) * self._decode_tps_single + alpha_tp * norm_dtps
                )
                self._decode_samples += 1

            # 3. Update RAM KV restore and GDN unstash latency EWMAs
            if actual_cached_tokens >= 1024 and actual_kv_ram_restore_s > 0.0005:
                ms_per_1k = (actual_kv_ram_restore_s * 1000.0) / (actual_cached_tokens / 1000.0)
                ms_per_1k = max(0.1, min(50.0, ms_per_1k))
                self._kv_ram_ms_per_1k = (1.0 - alpha_rs) * self._kv_ram_ms_per_1k + alpha_rs * ms_per_1k
                self._restore_samples += 1

            if actual_gdn_unstash_s > 0.0005:
                gdn_ms = max(0.5, min(200.0, actual_gdn_unstash_s * 1000.0))
                self._gdn_unstash_ms = (1.0 - alpha_rs) * self._gdn_unstash_ms + alpha_rs * gdn_ms

            # 4. Update expected output length stats (bucket + per-agent)
            out_toks = max(1, int(actual_output_tokens))
            bstat = self._bucket_output_stats.get(bucket)
            if bstat is None:
                bstat = _RollingStat()
                self._bucket_output_stats[bucket] = bstat
            bstat.update(float(out_toks), alpha_out, now)

            if agent_id:
                astat = self._agent_output_stats.get(agent_id)
                if astat is None:
                    if len(self._agent_output_stats) >= self.config.max_tracked_agents:
                        oldest = min(
                            self._agent_output_stats.items(),
                            key=lambda kv: kv[1].last_seen,
                        )[0]
                        self._agent_output_stats.pop(oldest, None)
                        self._agent_hint_err_ewma.pop(oldest, None)
                        self._agent_hint_samples.pop(oldest, None)
                    astat = _RollingStat()
                    self._agent_output_stats[agent_id] = astat
                astat.update(float(out_toks), alpha_out, now)
                if estimate is not None and estimate.request_id in self._last_hints:
                    hint_val = self._last_hints.pop(estimate.request_id)
                    rel_h_err = abs(hint_val - float(out_toks)) / max(16.0, float(out_toks))
                    prev_e = self._agent_hint_err_ewma.get(agent_id)
                    self._agent_hint_err_ewma[agent_id] = (
                        rel_h_err if prev_e is None else 0.5 * prev_e + 0.5 * rel_h_err
                    )
                    self._agent_hint_samples[agent_id] = self._agent_hint_samples.get(agent_id, 0) + 1
            elif estimate is not None:
                self._last_hints.pop(estimate.request_id, None)

            # 5. Record predicted vs. actual execution time error
            if estimate is not None:
                obs_total = (
                    float(actual_total_s)
                    if actual_total_s is not None
                    else float(actual_prefill_s + actual_decode_s + actual_kv_ram_restore_s + actual_gdn_unstash_s)
                )
                pred_total = max(0.001, float(estimate.total_cost_s))
                obs_total = max(0.001, obs_total)
                err_s = pred_total - obs_total
                abs_err = abs(err_s)
                rel_err = abs_err / max(0.05, obs_total)
                self._error_records.append((pred_total, obs_total))
                self._completions_total += 1
                self._abs_error_sum_s += abs_err
                self._rel_error_sum += rel_err
                self._bias_sum_s += err_s

    def telemetry_snapshot(self) -> dict[str, Any]:
        """Return machine-readable estimator calibration and prediction-error telemetry."""
        with self._lock:
            n = self._completions_total
            recent_n = len(self._error_records)
            if recent_n > 0:
                recent_abs = [abs(p - a) for p, a in self._error_records]
                recent_rel = [abs(p - a) / max(0.05, a) for p, a in self._error_records]
                recent_bias = [(p - a) for p, a in self._error_records]
                recent_mae = sum(recent_abs) / recent_n
                recent_mape = sum(recent_rel) / recent_n
                recent_bias_mean = sum(recent_bias) / recent_n
            else:
                recent_mae = 0.0
                recent_mape = 0.0
                recent_bias_mean = 0.0

            buckets = {
                k: {
                    "samples": st.count,
                    "ewma_output_tokens": round(st.ewma, 2),
                    "stddev_output_tokens": round(st.stddev, 2),
                }
                for k, st in sorted(self._bucket_output_stats.items())
            }
            return {
                "prefill_tps_ewma": round(self._prefill_tps, 2),
                "decode_tps_single_ewma": round(self._decode_tps_single, 2),
                "kv_ram_ms_per_1k_ewma": round(self._kv_ram_ms_per_1k, 4),
                "gdn_unstash_ms_ewma": round(self._gdn_unstash_ms, 3),
                "calibration_samples": {
                    "prefill": self._prefill_samples,
                    "decode": self._decode_samples,
                    "restore": self._restore_samples,
                },
                "tracked_agents": len(self._agent_output_stats),
                "workload_buckets": buckets,
                "predicted_vs_actual": {
                    "samples": n,
                    "recent_window": recent_n,
                    "mae_s": round(recent_mae, 4),
                    "mape": round(recent_mape, 4),
                    "bias_s": round(recent_bias_mean, 4),
                    "lifetime_mae_s": round(self._abs_error_sum_s / n, 4) if n > 0 else 0.0,
                    "lifetime_mape": round(self._rel_error_sum / n, 4) if n > 0 else 0.0,
                    "lifetime_bias_s": round(self._bias_sum_s / n, 4) if n > 0 else 0.0,
                },
            }

    def reset_calibration(self) -> None:
        """Reset learned throughput, output-length, and error stats (e.g., after startup warmup)."""
        with self._lock:
            self._prefill_tps = float(self.config.initial_prefill_tps)
            self._decode_tps_single = float(self.config.initial_decode_tps_single)
            self._kv_ram_ms_per_1k = float(self.config.initial_kv_ram_ms_per_1k)
            self._kv_ssd_ms_per_1k = float(self.config.initial_kv_ssd_ms_per_1k)
            self._gdn_unstash_ms = float(self.config.initial_gdn_unstash_ms)
            self._prefill_samples = 0
            self._decode_samples = 0
            self._restore_samples = 0
            self._agent_output_stats.clear()
            self._bucket_output_stats.clear()
            self._agent_hint_err_ewma.clear()
            self._agent_hint_samples.clear()
            self._last_hints.clear()
            self._error_records.clear()
            self._completions_total = 0
            self._abs_error_sum_s = 0.0
            self._rel_error_sum = 0.0
            self._bias_sum_s = 0.0
