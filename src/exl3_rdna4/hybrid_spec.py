"""Hybrid speculative decoding: zero-cost prompt lookup + per-stream adaptive depth.

Pure-Python module with zero torch dependency and zero VRAM footprint.
All features are opt-in via environment variables (default ``0``):

- ``EXL3_HYBRID_SPEC=0``: master toggle for hybrid speculative decoding.
- ``EXL3_PROMPT_LOOKUP=0``: enables suffix n-gram ``PromptLookupDrafter``.
- ``EXL3_ADAPTIVE_PER_STREAM_DEPTH=0``: enables ``PerStreamSpecController``.
"""
from __future__ import annotations

from dataclasses import dataclass
import os
import time
from typing import Any, Sequence


_TRUTHY = ("1", "true", "yes", "on")


def _env_flag(name: str, default: str = "0") -> bool:
    return os.environ.get(name, default).strip().lower() in _TRUTHY


def hybrid_spec_enabled() -> bool:
    """Return True when ``EXL3_HYBRID_SPEC`` is enabled."""
    return _env_flag("EXL3_HYBRID_SPEC", "0")


def prompt_lookup_enabled() -> bool:
    """Return True when ``EXL3_PROMPT_LOOKUP`` is enabled."""
    return _env_flag("EXL3_PROMPT_LOOKUP", "0")


def adaptive_per_stream_depth_enabled() -> bool:
    """Return True when ``EXL3_ADAPTIVE_PER_STREAM_DEPTH`` is enabled."""
    return _env_flag("EXL3_ADAPTIVE_PER_STREAM_DEPTH", "0")


@dataclass(frozen=True)
class LookupProposal:
    """A candidate draft token sequence returned by ``PromptLookupDrafter``."""

    tokens: tuple[int, ...]
    match_len: int
    source_offset: int
    confidence: float


@dataclass(frozen=True)
class DraftDecision:
    """Result of ``HybridDraftArbiter.arbitrate`` with per-token source attribution."""

    tokens: tuple[int, ...]
    sources: tuple[str, ...]
    lookup_count: int
    mtp_count: int
    match_len: int
    confidence: float


class PromptLookupDrafter:
    """Fast rolling suffix n-gram index over prompt + generated token history.

    Maintains a bounded window (``max_history`` tokens) with O(1)-amortized
    incremental ingestion and O(1)-amortized longest-first suffix lookup
    (``n_max -> n_min``), preferring the most recent matching occurrence.

    Uses zero VRAM and runs in microseconds on CPU.
    """

    def __init__(
        self,
        *,
        n_min: int = 3,
        n_max: int = 8,
        max_draft: int = 8,
        max_history: int = 32768,
        max_positions_per_key: int = 6,
    ) -> None:
        if n_min < 1:
            raise ValueError(f"n_min must be >= 1, got {n_min}")
        if n_max < n_min:
            raise ValueError(f"n_max ({n_max}) must be >= n_min ({n_min})")
        if max_draft < 0:
            raise ValueError(f"max_draft must be >= 0, got {max_draft}")
        if max_history < n_min:
            raise ValueError(f"max_history ({max_history}) must be >= n_min ({n_min})")
        self.n_min = int(n_min)
        self.n_max = int(n_max)
        self.max_draft = int(max_draft)
        self.max_history = int(max_history)
        self._max_pos = max(2, int(max_positions_per_key))
        self._history: list[int] = []
        self._base_offset: int = 0
        # Maps n-gram tuple -> bounded list of ascending absolute start offsets.
        self._index: dict[tuple[int, ...], list[int]] = {}
        self._evicted_since_prune: int = 0
        self._prune_threshold: int = max(1024, self.max_history // 2)
        # Lightweight telemetry
        self.proposals_attempted: int = 0
        self.proposals_hit: int = 0
        self.total_lookup_us: float = 0.0

    @property
    def total_tokens(self) -> int:
        """Total number of tokens ever ingested (including evicted)."""
        return self._base_offset + len(self._history)

    @property
    def window_size(self) -> int:
        """Current number of tokens retained in the bounded history window."""
        return len(self._history)

    def reset(self) -> None:
        """Clear token history, n-gram index, and counters."""
        self._history.clear()
        self._base_offset = 0
        self._index.clear()
        self._evicted_since_prune = 0
        self.proposals_attempted = 0
        self.proposals_hit = 0
        self.total_lookup_us = 0.0

    def ingest(self, tokens: Sequence[int]) -> None:
        """Incrementally append tokens and index all n-grams ending at them."""
        if not tokens:
            return
        hist = self._history
        index = self._index
        n_min = self.n_min
        n_max = self.n_max
        max_pos = self._max_pos

        prev_len = len(hist)
        hist.extend(int(t) for t in tokens)
        new_len = len(hist)
        base = self._base_offset

        for end in range(prev_len + 1, new_len + 1):
            max_n = n_max if end >= n_max else end
            if max_n < n_min:
                continue
            for n in range(n_min, max_n + 1):
                start = end - n
                key = tuple(hist[start:end])
                abs_pos = base + start
                bucket = index.get(key)
                if bucket is None:
                    index[key] = [abs_pos]
                else:
                    bucket.append(abs_pos)
                    if len(bucket) > max_pos:
                        del bucket[0]

        excess = len(hist) - self.max_history
        if excess > 0:
            # Batch-trim in front to keep compaction O(1)-amortized.
            trim = excess
            del hist[:trim]
            self._base_offset += trim
            self._evicted_since_prune += trim
            if self._evicted_since_prune >= self._prune_threshold:
                self._prune_stale()

    def _prune_stale(self) -> None:
        base = self._base_offset
        index = self._index
        dead_keys = [k for k, pos_list in index.items() if pos_list[-1] < base]
        for k in dead_keys:
            del index[k]
        self._evicted_since_prune = 0

    def propose(
        self,
        recent_tokens: Sequence[int],
        max_draft: int | None = None,
    ) -> LookupProposal | None:
        """Propose draft continuation tokens by longest-first suffix match.

        Searches ``n_max -> n_min`` and prefers the most recent valid occurrence
        strictly prior to the end of history (i.e. with at least 1 follow token).
        """
        t0 = time.perf_counter_ns()
        self.proposals_attempted += 1
        try:
            limit = self.max_draft if max_draft is None else max(0, int(max_draft))
            rlen = len(recent_tokens)
            if limit == 0 or rlen < self.n_min or not self._history:
                return None

            hist = self._history
            hist_len = len(hist)
            base = self._base_offset
            index = self._index
            upper_n = self.n_max if rlen >= self.n_max else rlen
            n_min = self.n_min
            n_span = max(1, self.n_max - n_min + 1)

            for n in range(upper_n, n_min - 1, -1):
                key = tuple(recent_tokens[-n:])
                positions = index.get(key)
                if not positions:
                    continue
                # Iterate from most recent occurrence backwards.
                for abs_pos in reversed(positions):
                    if abs_pos < base:
                        break
                    copy_start = (abs_pos - base) + n
                    if copy_start >= hist_len:
                        # Self-match at tail or no follow-up token available.
                        continue
                    copy_end = copy_start + limit
                    if copy_end > hist_len:
                        copy_end = hist_len
                    draft = tuple(hist[copy_start:copy_end])
                    if not draft:
                        continue
                    confidence = min(1.0, 0.25 + 0.75 * ((n - n_min + 1) / n_span))
                    self.proposals_hit += 1
                    return LookupProposal(
                        tokens=draft,
                        match_len=n,
                        source_offset=abs_pos,
                        confidence=confidence,
                    )
            return None
        finally:
            self.total_lookup_us += (time.perf_counter_ns() - t0) / 1000.0

    def telemetry(self) -> dict[str, Any]:
        mean_us = (
            self.total_lookup_us / self.proposals_attempted
            if self.proposals_attempted > 0
            else 0.0
        )
        return {
            "n_min": self.n_min,
            "n_max": self.n_max,
            "max_draft": self.max_draft,
            "max_history": self.max_history,
            "window_size": len(self._history),
            "total_tokens_ingested": self.total_tokens,
            "index_keys": len(self._index),
            "proposals_attempted": self.proposals_attempted,
            "proposals_hit": self.proposals_hit,
            "hit_rate": (
                self.proposals_hit / self.proposals_attempted
                if self.proposals_attempted > 0
                else None
            ),
            "mean_lookup_us": round(mean_us, 3),
        }


@dataclass
class _StreamState:
    ewma_accept: float
    target_depth: int
    low_accept_streak: int = 0
    steps_at_zero: int = 0
    total_steps: int = 0
    total_proposed: int = 0
    total_accepted: int = 0


class PerStreamSpecController:
    """Per-stream EWMA acceptance-rate speculative depth controller.

    Ramps ``target_depth`` up (e.g. ``4 -> 5 -> 6``) on high-accept streams
    (coding, tool edits, prompt-lookup hits), holds at ``base_depth`` in the
    middle band, and steps down (``4 -> 2 -> 1 -> 0``) on low-accept streams
    with periodic cooldown probes so streams recover when entering structured
    output.

    Also computes RDNA 4 kernel-boundary-aware batch ``draft_max_rows``
    (respecting Patch ``0003``'s ``R <= 8`` and ``R <= 16`` boundaries).
    """

    def __init__(
        self,
        *,
        base_depth: int = 4,
        max_depth: int = 6,
        alpha: float = 0.25,
        initial_ewma: float = 0.55,
        high_accept_threshold: float = 0.78,
        low_accept_threshold: float = 0.30,
        cooldown_interval: int = 8,
    ) -> None:
        if max_depth < 0:
            raise ValueError(f"max_depth must be >= 0, got {max_depth}")
        if not (0.0 < alpha <= 1.0):
            raise ValueError(f"alpha must be in (0, 1], got {alpha}")
        self.base_depth = max(0, min(int(base_depth), int(max_depth)))
        self.max_depth = int(max_depth)
        self.alpha = float(alpha)
        self.initial_ewma = max(0.0, min(1.0, float(initial_ewma)))
        self.high_accept_threshold = float(high_accept_threshold)
        self.low_accept_threshold = float(low_accept_threshold)
        self.cooldown_interval = max(1, int(cooldown_interval))
        self._jobs: dict[Any, _StreamState] = {}

    def _get_or_create(self, job_id: Any) -> _StreamState:
        st = self._jobs.get(job_id)
        if st is None:
            st = _StreamState(
                ewma_accept=self.initial_ewma,
                target_depth=self.base_depth,
            )
            self._jobs[job_id] = st
        return st

    def depth_for_job(self, job_id: Any) -> int:
        """Return the current target speculative depth for ``job_id``."""
        st = self._jobs.get(job_id)
        return self.base_depth if st is None else st.target_depth

    def next_step_depth(self, job_id: Any) -> int:
        """Return effective draft depth for the next verify step (with cooldown probe)."""
        st = self._get_or_create(job_id)
        if st.target_depth > 0:
            return st.target_depth
        # Periodic cooldown probe so a stream at depth 0 can recover.
        if self.max_depth > 0 and st.steps_at_zero >= self.cooldown_interval:
            return 1
        return 0

    def observe(self, job_id: Any, proposed: int, accepted: int) -> int:
        """Record a verification step outcome and return updated ``target_depth``."""
        st = self._get_or_create(job_id)
        prop = max(0, int(proposed))
        acc = max(0, min(int(accepted), prop))
        st.total_steps += 1
        st.total_proposed += prop
        st.total_accepted += acc

        if prop == 0:
            st.steps_at_zero += 1
            return st.target_depth

        rate = acc / prop
        st.ewma_accept = self.alpha * rate + (1.0 - self.alpha) * st.ewma_accept

        if st.ewma_accept >= self.high_accept_threshold:
            st.low_accept_streak = 0
            st.steps_at_zero = 0
            if st.target_depth < self.max_depth:
                st.target_depth += 1
        elif st.ewma_accept < self.low_accept_threshold:
            st.low_accept_streak += 1
            # Step-down ladder: >4 -> 4 -> 2 -> 1 -> 0
            if st.target_depth > 4:
                st.target_depth = 4
            elif st.target_depth == 4:
                st.target_depth = 2
            elif st.target_depth == 3:
                st.target_depth = 2
            elif st.target_depth == 2:
                st.target_depth = 1
            elif st.target_depth == 1:
                st.target_depth = 0
                st.steps_at_zero = 0
            else:
                st.steps_at_zero = 0
        else:
            st.low_accept_streak = 0
            st.steps_at_zero = 0
            # Middle band: gently converge back toward base_depth.
            if st.target_depth < self.base_depth:
                st.target_depth += 1
            elif st.target_depth > self.base_depth:
                st.target_depth -= 1

        return st.target_depth

    def batch_draft_max_rows(
        self,
        active_job_ids: Sequence[Any] | None = None,
        *,
        base_draft_max_rows: int = 16,
        low_concurrency_cap: int = 8,
        high_concurrency_cap: int = 16,
    ) -> int:
        """Compute RDNA 4 kernel-boundary-aware batch ``draft_max_rows``.

        Clamps to Patch ``0003``'s ``R <= 8`` or ``R <= 16`` boundaries based
        on the heterogeneous target depths of active streams. Returns ``1``
        (not ``0``) when all active streams have ``target_depth == 0`` so
        ExLlamaV3 ``Generator.row_limited()`` disables drafting cleanly.
        """
        base = max(0, int(base_draft_max_rows))
        if base <= 1:
            return base
        low_cap = max(1, int(low_concurrency_cap))
        high_cap = max(low_cap, int(high_concurrency_cap))

        job_ids = list(active_job_ids) if active_job_ids is not None else list(self._jobs.keys())
        if not job_ids:
            return min(base, low_cap)

        depths = [self.next_step_depth(jid) for jid in job_ids]
        if all(d == 0 for d in depths):
            return 1

        total_rows = sum(1 + d for d in depths)
        if total_rows <= low_cap:
            return min(base, low_cap)
        return min(base, high_cap)

    def remove_job(self, job_id: Any) -> bool:
        """Remove tracked state for a completed/cancelled job."""
        return self._jobs.pop(job_id, None) is not None

    def telemetry(self) -> dict[str, Any]:
        n = len(self._jobs)
        total_steps = sum(s.total_steps for s in self._jobs.values())
        total_prop = sum(s.total_proposed for s in self._jobs.values())
        total_acc = sum(s.total_accepted for s in self._jobs.values())
        mean_ewma = (sum(s.ewma_accept for s in self._jobs.values()) / n) if n > 0 else None
        mean_depth = (sum(s.target_depth for s in self._jobs.values()) / n) if n > 0 else None
        return {
            "active_jobs": n,
            "base_depth": self.base_depth,
            "max_depth": self.max_depth,
            "alpha": self.alpha,
            "high_accept_threshold": self.high_accept_threshold,
            "low_accept_threshold": self.low_accept_threshold,
            "cooldown_interval": self.cooldown_interval,
            "mean_ewma_accept": round(mean_ewma, 4) if mean_ewma is not None else None,
            "mean_target_depth": round(mean_depth, 3) if mean_depth is not None else None,
            "total_steps": total_steps,
            "total_proposed": total_prop,
            "total_accepted": total_acc,
            "acceptance_rate": (total_acc / total_prop) if total_prop > 0 else None,
            "per_job": {
                str(jid): {
                    "ewma_accept": round(s.ewma_accept, 4),
                    "target_depth": s.target_depth,
                    "low_accept_streak": s.low_accept_streak,
                    "steps_at_zero": s.steps_at_zero,
                    "total_steps": s.total_steps,
                }
                for jid, s in self._jobs.items()
            },
        }


class HybridDraftArbiter:
    """Combines ``PromptLookupDrafter`` proposals with MTP4 draft tokens.

    When a lookup proposal meets ``match_len >= min_match_len``, its tokens
    take priority. Any remaining slots up to ``target_depth`` may optionally
    be filled with position-aligned MTP draft tokens (``mtp_tokens[k:]``).
    Tracks source-attributed acceptance telemetry.
    """

    def __init__(
        self,
        *,
        min_match_len: int = 4,
        extend_with_mtp: bool = True,
        default_drafter: PromptLookupDrafter | None = None,
        use_lookup: bool | None = None,
    ) -> None:
        self.min_match_len = max(1, int(min_match_len))
        self.extend_with_mtp = bool(extend_with_mtp)
        self.default_drafter = default_drafter
        self.use_lookup = prompt_lookup_enabled() if use_lookup is None else bool(use_lookup)
        # Source-attributed counters
        self.lookup_proposed: int = 0
        self.lookup_accepted: int = 0
        self.mtp_proposed: int = 0
        self.mtp_accepted: int = 0
        self.lookup_hit_steps: int = 0
        self.total_steps: int = 0

    def arbitrate(
        self,
        recent_tokens: Sequence[int],
        mtp_tokens: Sequence[int] = (),
        *,
        target_depth: int = 4,
        lookup_drafter: PromptLookupDrafter | None = None,
    ) -> DraftDecision:
        """Select draft tokens from prompt lookup and/or MTP up to ``target_depth``."""
        depth = max(0, int(target_depth))
        if depth == 0:
            return DraftDecision(
                tokens=(),
                sources=(),
                lookup_count=0,
                mtp_count=0,
                match_len=0,
                confidence=0.0,
            )

        drafter = lookup_drafter if lookup_drafter is not None else self.default_drafter
        proposal: LookupProposal | None = None
        if self.use_lookup and drafter is not None:
            proposal = drafter.propose(recent_tokens, max_draft=depth)

        if proposal is not None and proposal.match_len >= self.min_match_len and proposal.tokens:
            chosen_tokens = list(proposal.tokens[:depth])
            chosen_sources = ["lookup"] * len(chosen_tokens)
            lookup_count = len(chosen_tokens)
            mtp_count = 0
            if self.extend_with_mtp and len(chosen_tokens) < depth and len(mtp_tokens) > len(chosen_tokens):
                ext = [int(t) for t in mtp_tokens[len(chosen_tokens):depth]]
                chosen_tokens.extend(ext)
                chosen_sources.extend(["mtp"] * len(ext))
                mtp_count = len(ext)
            self.lookup_hit_steps += 1
            return DraftDecision(
                tokens=tuple(chosen_tokens),
                sources=tuple(chosen_sources),
                lookup_count=lookup_count,
                mtp_count=mtp_count,
                match_len=proposal.match_len,
                confidence=proposal.confidence,
            )

        mtp_slice = tuple(int(t) for t in mtp_tokens[:depth])
        return DraftDecision(
            tokens=mtp_slice,
            sources=("mtp",) * len(mtp_slice),
            lookup_count=0,
            mtp_count=len(mtp_slice),
            match_len=0,
            confidence=0.0,
        )

    def record_outcome(self, decision: DraftDecision, accepted_count: int) -> None:
        """Record source-attributed acceptance counts for a verified draft decision."""
        self.total_steps += 1
        n_prop = len(decision.tokens)
        k = max(0, min(int(accepted_count), n_prop))
        self.lookup_proposed += decision.lookup_count
        self.mtp_proposed += decision.mtp_count
        for i in range(k):
            if decision.sources[i] == "lookup":
                self.lookup_accepted += 1
            else:
                self.mtp_accepted += 1

    def telemetry(self) -> dict[str, Any]:
        total_prop = self.lookup_proposed + self.mtp_proposed
        total_acc = self.lookup_accepted + self.mtp_accepted
        return {
            "min_match_len": self.min_match_len,
            "extend_with_mtp": self.extend_with_mtp,
            "use_lookup": self.use_lookup,
            "lookup_proposed": self.lookup_proposed,
            "lookup_accepted": self.lookup_accepted,
            "lookup_acceptance_rate": (
                self.lookup_accepted / self.lookup_proposed
                if self.lookup_proposed > 0
                else None
            ),
            "mtp_proposed": self.mtp_proposed,
            "mtp_accepted": self.mtp_accepted,
            "mtp_acceptance_rate": (
                self.mtp_accepted / self.mtp_proposed
                if self.mtp_proposed > 0
                else None
            ),
            "total_proposed": total_prop,
            "total_accepted": total_acc,
            "overall_acceptance_rate": (
                total_acc / total_prop if total_prop > 0 else None
            ),
            "lookup_hit_steps": self.lookup_hit_steps,
            "total_steps": self.total_steps,
            "lookup_hit_step_rate": (
                self.lookup_hit_steps / self.total_steps
                if self.total_steps > 0
                else None
            ),
        }
