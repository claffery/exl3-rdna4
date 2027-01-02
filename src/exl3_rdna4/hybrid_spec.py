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
    steps_since_change: int = 0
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

    Supports optional hysteresis (``min_dwell_steps``) to prevent single-step
    depth flapping, and computes RDNA 4 kernel-boundary-aware batch
    ``draft_max_rows`` (respecting Patch ``0003``'s ``R <= 8`` and ``R <= 16``
    boundaries).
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
        min_dwell_steps: int = 0,
    ) -> None:
        if max_depth < 0:
            raise ValueError(f"max_depth must be >= 0, got {max_depth}")
        if not (0.0 < alpha <= 1.0):
            raise ValueError(f"alpha must be in (0, 1], got {alpha}")
        if min_dwell_steps < 0:
            raise ValueError(f"min_dwell_steps must be >= 0, got {min_dwell_steps}")
        self.base_depth = max(0, min(int(base_depth), int(max_depth)))
        self.max_depth = int(max_depth)
        self.alpha = float(alpha)
        self.initial_ewma = max(0.0, min(1.0, float(initial_ewma)))
        self.high_accept_threshold = float(high_accept_threshold)
        self.low_accept_threshold = float(low_accept_threshold)
        self.cooldown_interval = max(1, int(cooldown_interval))
        self.min_dwell_steps = int(min_dwell_steps)
        self._jobs: dict[Any, _StreamState] = {}
        self._completed_steps: int = 0
        self._completed_proposed: int = 0
        self._completed_accepted: int = 0

    def _get_or_create(self, job_id: Any) -> _StreamState:
        st = self._jobs.get(job_id)
        if st is None:
            st = _StreamState(
                ewma_accept=self.initial_ewma,
                target_depth=self.base_depth,
                steps_since_change=self.min_dwell_steps,
            )
            self._jobs[job_id] = st
        return st

    def depth_for_job(self, job_id: Any) -> int:
        """Return the current target speculative depth for ``job_id``."""
        st = self._jobs.get(job_id)
        return self.base_depth if st is None else st.target_depth

    def is_probe_step(self, job_id: Any) -> bool:
        """Return True when ``job_id`` is at depth 0 and due for a cooldown probe."""
        st = self._jobs.get(job_id)
        return (
            st is not None
            and st.target_depth == 0
            and self.max_depth > 0
            and st.steps_at_zero >= self.cooldown_interval
        )

    def next_step_depth(self, job_id: Any) -> int:
        """Return effective draft depth for the next verify step (with cooldown probe)."""
        st = self._get_or_create(job_id)
        if st.target_depth > 0:
            return st.target_depth
        # Periodic cooldown probe so a stream at depth 0 can recover.
        if self.max_depth > 0 and st.steps_at_zero >= self.cooldown_interval:
            return 1
        return 0

    def record_step(self, job_id: Any, proposed: int, accepted: int) -> int:
        """Alias for ``observe(job_id, proposed, accepted)``."""
        return self.observe(job_id, proposed, accepted)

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
            st.steps_since_change += 1
            return st.target_depth

        was_at_zero = st.target_depth == 0
        rate = acc / prop
        st.ewma_accept = self.alpha * rate + (1.0 - self.alpha) * st.ewma_accept

        # Anti-thrash dwell check (always allow recovery from a successful probe at 0).
        can_change = (
            st.steps_since_change >= self.min_dwell_steps
            or (was_at_zero and rate >= self.high_accept_threshold)
        )
        new_depth = st.target_depth

        if st.ewma_accept >= self.high_accept_threshold:
            st.low_accept_streak = 0
            st.steps_at_zero = 0
            if can_change and st.target_depth < self.max_depth:
                new_depth = st.target_depth + 1
        elif st.ewma_accept < self.low_accept_threshold:
            st.low_accept_streak += 1
            if was_at_zero:
                # Allow immediate recovery from a successful cooldown probe (e.g. prose -> code)
                # even if low alpha keeps EWMA temporarily below low_accept_threshold.
                if rate >= self.high_accept_threshold and self.max_depth > 0:
                    new_depth = 1
                    st.ewma_accept = max(st.ewma_accept, self.low_accept_threshold)
                st.steps_at_zero = 0
            elif can_change:
                # Step-down ladder: >4 -> 4 -> 2 -> 1 -> 0
                if st.target_depth > 4:
                    new_depth = 4
                elif st.target_depth in (3, 4):
                    new_depth = 2
                elif st.target_depth == 2:
                    new_depth = 1
                elif st.target_depth == 1:
                    new_depth = 0
                    st.steps_at_zero = 0
        else:
            st.low_accept_streak = 0
            st.steps_at_zero = 0
            if was_at_zero and can_change and rate >= self.high_accept_threshold:
                new_depth = min(self.max_depth, 1)
            elif can_change:
                # Middle band: gently converge back toward base_depth.
                if st.target_depth < self.base_depth:
                    new_depth = st.target_depth + 1
                elif st.target_depth > self.base_depth:
                    new_depth = st.target_depth - 1

        if new_depth != st.target_depth:
            st.target_depth = new_depth
            st.steps_since_change = 0
        else:
            st.steps_since_change += 1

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
        st = self._jobs.pop(job_id, None)
        if st is None:
            return False
        self._completed_steps += st.total_steps
        self._completed_proposed += st.total_proposed
        self._completed_accepted += st.total_accepted
        return True

    def telemetry(self) -> dict[str, Any]:
        n = len(self._jobs)
        total_steps = self._completed_steps + sum(s.total_steps for s in self._jobs.values())
        total_prop = self._completed_proposed + sum(s.total_proposed for s in self._jobs.values())
        total_acc = self._completed_accepted + sum(s.total_accepted for s in self._jobs.values())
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
            "min_dwell_steps": self.min_dwell_steps,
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
                    "steps_since_change": s.steps_since_change,
                    "total_steps": s.total_steps,
                }
                for jid, s in self._jobs.items()
            },
        }


_UNSET = object()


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
        proposal: Any = _UNSET,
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

        if proposal is _UNSET:
            drafter = lookup_drafter if lookup_drafter is not None else self.default_drafter
            resolved_proposal: LookupProposal | None = None
            if self.use_lookup and drafter is not None:
                resolved_proposal = drafter.propose(recent_tokens, max_draft=depth)
        else:
            resolved_proposal = proposal

        if (
            resolved_proposal is not None
            and resolved_proposal.match_len >= self.min_match_len
            and resolved_proposal.tokens
        ):
            chosen_tokens = list(resolved_proposal.tokens[:depth])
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
                match_len=resolved_proposal.match_len,
                confidence=resolved_proposal.confidence,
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


# ---------------------------------------------------------------------------
# Phase 2: Live ExLlamaV3 Generator.iterate() Integration Hook
# ---------------------------------------------------------------------------

def _job_key(job: Any) -> Any:
    """Return a stable tracking key for an ExLlamaV3 ``Job``."""
    serial = getattr(job, "serial_number", None)
    if serial is not None:
        return serial
    return id(job)


def _seq_length(seq: Any) -> int:
    """Return current token count for a ``Sequence`` (real or mock)."""
    sids = getattr(seq, "sequence_ids", None)
    if sids is None:
        return 0
    try:
        return int(len(sids))
    except TypeError:
        if hasattr(sids, "shape"):
            return int(sids.shape[-1])
        return 0


def _seq_slice_to_list(seq: Any, start: int, end: int) -> list[int]:
    """Extract ``[start:end]`` token IDs from a ``Sequence.sequence_ids`` (real or mock)."""
    if end <= start:
        return []
    sids = getattr(seq, "sequence_ids", None)
    if sids is None:
        return []
    if hasattr(sids, "torch_slice"):
        t = sids.torch_slice(start, end)
        return [int(x) for x in t.reshape(-1).tolist()]
    if hasattr(sids, "torch"):
        t = sids.torch()
        return [int(x) for x in t.reshape(-1)[start:end].tolist()]
    if hasattr(sids, "reshape") and hasattr(sids, "tolist"):
        return [int(x) for x in sids.reshape(-1)[start:end].tolist()]
    return [int(x) for x in sids[start:end]]


def _job_kv_position(job: Any) -> int:
    """Return max ``kv_position`` across a job's sequences."""
    seqs = getattr(job, "sequences", None) or ()
    pos = 0
    for seq in seqs:
        kvp = int(getattr(seq, "kv_position", 0) or 0)
        if kvp > pos:
            pos = kvp
    return pos


def _make_long_tensor(rows: list[list[int]]) -> Any:
    """Create a contiguous CPU ``torch.long`` 2D tensor (lazy torch import)."""
    import torch

    return torch.tensor(rows, dtype=torch.long, device="cpu")


def _tensor_row_to_list(draft_tokens: Any, row_idx: int, width: int) -> list[int]:
    """Read row ``row_idx`` of a 2D draft token tensor/sequence as Python ints."""
    row = draft_tokens[row_idx]
    if hasattr(row, "tolist"):
        vals = row[:width].tolist()
        return [int(v) for v in vals]
    return [int(v) for v in row[:width]]


@dataclass
class _RoundJobSnapshot:
    key: Any
    job: Any
    prev_accepted: int
    prev_rejected: int
    effective_depth: int
    kv_pos: int
    recent_tokens: list[int]
    decision: DraftDecision | None = None
    mode: str = "ordinary_decode"


@dataclass
class _RoundContext:
    jobs: list[_RoundJobSnapshot]
    mode: str = "ordinary_decode"
    draft_window: int = 0
    max_rows: int = 0
    moe_throttled: bool = False
    long_ctx_clamped: bool = False
    overhead_ns: int = 0


class LiveHybridSpecHook:
    """Integrates prompt-lookup drafting and adaptive per-stream depth into ``Generator.iterate()``.

    Design guarantees:
    - **Strict greedy parity**: never modifies logits, sampling, or KV/GDN rewind
      logic; ExLlamaV3's ``iterate_gen()`` verifies every draft token identically.
    - **Clean attach/detach**: ``attach()`` wraps ``generator.iterate``,
      ``generator.iterate_draftmodel_mtp_gen``, and ``generator.row_limited``;
      ``detach()`` restores the exact original attributes.
    - **Zero memory leaks**: finished/removed jobs are pruned from the lookup
      drafter map and per-stream controller after every iteration.
    - **Separate ``draft_cache`` safety**: on MTP models that maintain their own
      ``draft_cache`` (e.g. ``Qwen3_5MoeMTPModel``, where ``draft_uses_target_cache``
      is False), backfills slot ``K`` with a single 1-token ``draft_model.prefill()``
      whenever the multi-step draft loop is skipped so ``iterate_gen()``'s
      ``K+1..K+A-1`` prefill never attends to an uninitialized cache slot.
    """

    def __init__(
        self,
        generator: Any,
        *,
        prompt_lookup: bool = True,
        adaptive_per_stream: bool = True,
        moe_residency: Any = None,
        base_draft_max_rows: int | None = None,
        base_depth: int | None = None,
        max_depth: int | None = None,
        n_min: int = 3,
        n_max: int = 8,
        min_match_len: int = 4,
        min_lookup_tokens: int = 2,
        extend_with_mtp: bool = True,
        max_history: int = 32768,
        min_dwell_steps: int = 3,
        cooldown_interval: int = 8,
        alpha: float = 0.25,
        high_accept_threshold: float = 0.78,
        low_accept_threshold: float = 0.30,
        low_concurrency_cap: int = 8,
        high_concurrency_cap: int = 16,
        long_ctx_threshold: int = 65536,
        long_ctx_min_concurrency: int = 3,
        long_ctx_max_depth: int = 2,
        moe_pressure_hit_rate: float = 0.92,
        moe_recovery_hit_rate: float = 0.95,
        moe_pressure_min_concurrency: int = 2,
        moe_min_delta_samples: int = 64,
        backfill_draft_cache: bool = True,
        controller: PerStreamSpecController | None = None,
        arbiter: HybridDraftArbiter | None = None,
    ) -> None:
        self.generator = generator
        self.prompt_lookup = bool(prompt_lookup)
        self.adaptive_per_stream = bool(adaptive_per_stream)
        self.moe_residency = moe_residency

        if base_draft_max_rows is None:
            base_draft_max_rows = int(getattr(generator, "draft_max_rows", 16) or 16)
        self.base_draft_max_rows = max(0, int(base_draft_max_rows))

        gen_num_draft = int(getattr(generator, "num_draft_tokens", 4) or 4)
        if base_depth is None:
            base_depth = gen_num_draft
        if max_depth is None:
            max_depth = max(gen_num_draft, base_depth)
        self.base_depth = max(0, int(base_depth))
        self.max_depth = max(self.base_depth, int(max_depth))

        self.n_min = max(1, int(n_min))
        self.n_max = max(self.n_min, int(n_max))
        self.min_match_len = max(1, int(min_match_len))
        self.min_lookup_tokens = max(1, int(min_lookup_tokens))
        self.extend_with_mtp = bool(extend_with_mtp)
        self.max_history = max(self.n_min, int(max_history))
        self.low_concurrency_cap = max(1, int(low_concurrency_cap))
        self.high_concurrency_cap = max(self.low_concurrency_cap, int(high_concurrency_cap))
        self.long_ctx_threshold = max(0, int(long_ctx_threshold))
        self.long_ctx_min_concurrency = max(1, int(long_ctx_min_concurrency))
        self.long_ctx_max_depth = max(0, int(long_ctx_max_depth))
        self.moe_pressure_hit_rate = float(moe_pressure_hit_rate)
        self.moe_recovery_hit_rate = max(self.moe_pressure_hit_rate, float(moe_recovery_hit_rate))
        self.moe_pressure_min_concurrency = max(1, int(moe_pressure_min_concurrency))
        self.moe_min_delta_samples = max(1, int(moe_min_delta_samples))
        self.backfill_draft_cache = bool(backfill_draft_cache)

        self.controller = (
            controller
            if controller is not None
            else PerStreamSpecController(
                base_depth=self.base_depth,
                max_depth=self.max_depth,
                alpha=alpha,
                high_accept_threshold=high_accept_threshold,
                low_accept_threshold=low_accept_threshold,
                cooldown_interval=cooldown_interval,
                min_dwell_steps=min_dwell_steps,
            )
        )
        self.arbiter = (
            arbiter
            if arbiter is not None
            else HybridDraftArbiter(
                min_match_len=self.min_match_len,
                extend_with_mtp=self.extend_with_mtp,
                use_lookup=self.prompt_lookup,
            )
        )

        # Per-job state (pruned automatically whenever jobs leave active_jobs)
        self._drafters: dict[Any, PromptLookupDrafter] = {}
        self._last_seq_len: dict[Any, int] = {}
        self._last_job_mode: dict[Any, str] = {}
        self._last_job_kv_pos: dict[Any, int] = {}
        self._last_job_eff_depth: dict[Any, int] = {}

        # MoE recent decode hit-rate delta tracking (with hysteresis)
        self._prev_moe_hits: int | None = None
        self._prev_moe_misses: int | None = None
        self._moe_recent_hit_rate: float | None = None
        self._moe_last_delta_samples: int = 0
        self._moe_pressure_active: bool = False

        # Wrapping bookkeeping
        self.attached: bool = False
        self._saved_attrs: dict[str, tuple[bool, Any]] = {}
        self._in_iterate: bool = False
        self._round_ctx: _RoundContext | None = None

        # Telemetry counters
        self.reset_telemetry()

    def reset_telemetry(self) -> None:
        self.rounds_total: int = 0
        self.mode_counts: dict[str, int] = {
            "prompt_lookup_only": 0,
            "hybrid_mtp_lookup": 0,
            "mtp_only": 0,
            "ordinary_decode": 0,
        }
        self.mtp_drafts_skipped: int = 0
        self.lookup_row_overrides: int = 0
        self.moe_pressure_throttles: int = 0
        self.long_ctx_clamps: int = 0
        self.draft_cache_backfills: int = 0
        self.pruned_jobs_total: int = 0
        self.total_hook_overhead_us: float = 0.0

    def _save_and_set(self, name: str, value: Any) -> None:
        inst_dict = getattr(self.generator, "__dict__", None)
        if inst_dict is not None and name in inst_dict:
            self._saved_attrs[name] = (True, inst_dict[name])
        else:
            self._saved_attrs[name] = (False, None)
        setattr(self.generator, name, value)

    def attach(self) -> "LiveHybridSpecHook":
        """Wrap the target generator's iterate / MTP draft / row_limited methods."""
        if self.attached:
            return self

        self._orig_iterate = self.generator.iterate
        self._orig_mtp_gen = getattr(self.generator, "iterate_draftmodel_mtp_gen", None)
        self._orig_row_limited = getattr(self.generator, "row_limited", None)

        self._save_and_set("iterate", self._wrapped_iterate)
        if self._orig_mtp_gen is not None:
            self._save_and_set("iterate_draftmodel_mtp_gen", self._wrapped_iterate_draftmodel_mtp_gen)
        if self._orig_row_limited is not None:
            self._save_and_set("row_limited", self._wrapped_row_limited)

        self.attached = True
        return self

    def detach(self) -> None:
        """Restore the generator's exact original methods and ``draft_max_rows``."""
        if not self.attached:
            return

        inst_dict = getattr(self.generator, "__dict__", None)
        for name, (had_local, orig_val) in self._saved_attrs.items():
            if had_local:
                setattr(self.generator, name, orig_val)
            elif inst_dict is not None and name in inst_dict:
                del inst_dict[name]
            elif hasattr(self.generator, name):
                delattr(self.generator, name)
        self._saved_attrs.clear()

        if hasattr(self.generator, "draft_max_rows") and self.base_draft_max_rows > 0:
            self.generator.draft_max_rows = self.base_draft_max_rows

        self._in_iterate = False
        self._round_ctx = None
        self.attached = False

    def _decoding_jobs(self) -> list[Any]:
        active = getattr(self.generator, "active_jobs", None) or ()
        return [job for job in active if job.is_prefill_done()]

    def _get_or_create_drafter(self, key: Any) -> PromptLookupDrafter:
        d = self._drafters.get(key)
        if d is None:
            d = PromptLookupDrafter(
                n_min=self.n_min,
                n_max=self.n_max,
                max_draft=max(self.max_depth, self.n_max),
                max_history=self.max_history,
            )
            self._drafters[key] = d
        return d

    def _sync_job_tokens(self, key: Any, job: Any) -> list[int]:
        """Incrementally ingest any new tokens from ``job`` and return its recent suffix."""
        seqs = getattr(job, "sequences", None)
        if not seqs:
            return []
        seq = seqs[0]
        cur_len = _seq_length(seq)
        prev_len = self._last_seq_len.get(key)

        if self.prompt_lookup:
            drafter = self._get_or_create_drafter(key)
            if prev_len is None or cur_len < prev_len:
                # First sight of a decoding job or banned-string rewind: ingest capped tail.
                if prev_len is not None and cur_len < prev_len:
                    drafter.reset()
                start = max(0, cur_len - self.max_history)
                tokens = _seq_slice_to_list(seq, start, cur_len)
                drafter.ingest(tokens)
            elif cur_len > prev_len:
                new_tokens = _seq_slice_to_list(seq, prev_len, cur_len)
                drafter.ingest(new_tokens)

        self._last_seq_len[key] = cur_len
        self._last_job_kv_pos[key] = _job_kv_position(job)
        tail_start = max(0, cur_len - self.n_max)
        return _seq_slice_to_list(seq, tail_start, cur_len)

    def _update_moe_pressure(self, active_count: int) -> bool:
        """Update recent MoE decode hit-rate delta with hysteresis."""
        mgr = self.moe_residency
        if mgr is None or not hasattr(mgr, "stats"):
            self._moe_pressure_active = False
            return False
        try:
            st = mgr.stats()
        except Exception:
            return self._moe_pressure_active
        if not isinstance(st, dict):
            return self._moe_pressure_active

        cur_hits = int(st.get("decode_hits", 0) or 0)
        cur_misses = int(st.get("decode_misses", 0) or 0)

        if (
            self._prev_moe_hits is None
            or self._prev_moe_misses is None
            or cur_hits < self._prev_moe_hits
            or cur_misses < self._prev_moe_misses
        ):
            self._prev_moe_hits = cur_hits
            self._prev_moe_misses = cur_misses
            self._moe_last_delta_samples = 0
            return False

        dh = cur_hits - self._prev_moe_hits
        dm = cur_misses - self._prev_moe_misses
        total = dh + dm
        if total >= self.moe_min_delta_samples:
            rate = dh / total
            self._moe_recent_hit_rate = rate
            self._moe_last_delta_samples = total
            self._prev_moe_hits = cur_hits
            self._prev_moe_misses = cur_misses
            if rate < self.moe_pressure_hit_rate:
                self._moe_pressure_active = True
            elif rate >= self.moe_recovery_hit_rate:
                self._moe_pressure_active = False

        return self._moe_pressure_active and active_count >= self.moe_pressure_min_concurrency

    def _compute_max_rows(self, depths: list[int]) -> int:
        base = self.base_draft_max_rows
        if base <= 1:
            return base
        low_cap = min(base, self.low_concurrency_cap)
        high_cap = min(base, self.high_concurrency_cap)
        # ExLlamaV3 runs a uniform draft window across the batch, so actual
        # forward rows are bsz * (1 + max(depths)). Using max(depths) avoids
        # prematurely clipping mixed-depth batches (e.g. [4, 2]) to low_cap.
        max_d = max(depths, default=0)
        total_rows = len(depths) * (1 + max_d)
        if total_rows <= low_cap:
            return low_cap
        return high_cap

    def _prepare_round_plan(self, decoding_jobs: list[Any], raw_window: int) -> _RoundContext:
        t0 = time.perf_counter_ns()
        bsz = len(decoding_jobs)
        moe_pressure = self._update_moe_pressure(bsz)
        moe_throttled = False
        long_ctx_clamped = False
        snapshots: list[_RoundJobSnapshot] = []
        depths: list[int] = []

        for job in decoding_jobs:
            key = _job_key(job)
            recent = self._sync_job_tokens(key, job)
            kv_pos = self._last_job_kv_pos.get(key, 0)

            if self.adaptive_per_stream:
                d_i = self.controller.next_step_depth(key)
            else:
                d_i = self.base_depth
            d_i = max(0, min(d_i, self.max_depth, max(0, raw_window)))

            # Context-length factor: cap conservatively at very long context under concurrency.
            if (
                self.adaptive_per_stream
                and self.long_ctx_threshold > 0
                and bsz >= self.long_ctx_min_concurrency
                and kv_pos >= self.long_ctx_threshold
                and d_i > self.long_ctx_max_depth
            ):
                d_i = self.long_ctx_max_depth
                long_ctx_clamped = True

            # MoE cache pressure throttling: trim 1-2 tokens to avoid amplifying misses.
            if self.adaptive_per_stream and moe_pressure and d_i > 0:
                trim = 2 if d_i >= 4 else 1
                trimmed = max(0, d_i - trim)
                if trimmed < d_i:
                    d_i = trimmed
                    moe_throttled = True

            depths.append(d_i)
            self._last_job_eff_depth[key] = d_i
            snapshots.append(
                _RoundJobSnapshot(
                    key=key,
                    job=job,
                    prev_accepted=int(getattr(job, "accepted_draft_tokens", 0) or 0),
                    prev_rejected=int(getattr(job, "rejected_draft_tokens", 0) or 0),
                    effective_depth=d_i,
                    kv_pos=kv_pos,
                    recent_tokens=recent,
                )
            )

        max_rows = self._compute_max_rows(depths)
        if bsz > 0 and max_rows > 0:
            row_ceiling = max(0, max_rows // bsz - 1)
            draft_window = min(max(depths, default=0), row_ceiling)
            for snap in snapshots:
                if snap.effective_depth > row_ceiling:
                    snap.effective_depth = row_ceiling
                    self._last_job_eff_depth[snap.key] = row_ceiling
        else:
            draft_window = 0

        ctx = _RoundContext(
            jobs=snapshots,
            mode="ordinary_decode" if draft_window == 0 else "mtp_only",
            draft_window=draft_window,
            max_rows=max_rows,
            moe_throttled=moe_throttled,
            long_ctx_clamped=long_ctx_clamped,
            overhead_ns=time.perf_counter_ns() - t0,
        )
        self._round_ctx = ctx
        return ctx

    def _needs_draft_cache_backfill(self) -> bool:
        """True if the MTP model has a separate ``draft_cache`` needing slot K synced."""
        if not self.backfill_draft_cache:
            return False
        draft_model = getattr(self.generator, "draft_model", None)
        draft_cache = getattr(self.generator, "draft_cache", None)
        if draft_model is None or draft_cache is None:
            return False
        caps = getattr(draft_model, "caps", None) or {}
        if caps.get("draft_uses_target_cache", False):
            return False
        return hasattr(draft_model, "prefill")

    def _backfill_draft_cache_slot_k(self, snapshots: list[_RoundJobSnapshot]) -> None:
        """Write position ``K`` into a separate MTP ``draft_cache`` when skipping the draft loop.

        In ExLlamaV3's ``Generator.iterate_gen()``, MTP post-verify prefill writes
        accepted positions ``K+1..K+A-1`` assuming position ``K`` was already
        written by ``iterate_draftmodel_mtp_gen()``. A single 1-token ``prefill``
        keeps ``draft_cache`` 100% coherent while still eliminating all ``W`` draft
        forward + lm_head + argmax steps.
        """
        if not self._needs_draft_cache_backfill():
            return
        draft_model = self.generator.draft_model
        draft_cache = self.generator.draft_cache
        import torch

        for snap in snapshots:
            job = snap.job
            hidden = getattr(job, "mtp_last_hidden", None)
            if hidden is None:
                continue
            seqs = getattr(job, "sequences", None)
            if not seqs:
                continue
            seq = seqs[0]
            block_table = getattr(seq, "block_index_tensor", None)
            if block_table is None:
                continue
            ids = job.get_input_ids_list()[0]
            params: dict[str, Any] = {
                "attn_mode": "flash_attn",
                "block_table": block_table,
                "cache": draft_cache,
                "cache_seqlens": torch.tensor([seq.kv_position], dtype=torch.int32),
                "target_hidden": hidden,
            }
            aux = getattr(job, "mtp_last_aux", None)
            if aux:
                params["target_aux"] = aux
            draft_model.prefill(ids, params)
            self.draft_cache_backfills += 1

    def _wrapped_row_limited(self, window: int) -> int:
        if not self._in_iterate:
            return self._orig_row_limited(window)

        decoding_jobs = self._decoding_jobs()
        if not decoding_jobs or window <= 0:
            return self._orig_row_limited(window)

        num_draft = getattr(self.generator, "num_draft_tokens", window)
        if window != num_draft:
            # e.g. upstream hybrid_draft_tokens row ceiling query
            return self._orig_row_limited(window)

        ctx = self._prepare_round_plan(decoding_jobs, window)
        if hasattr(self.generator, "draft_max_rows") and ctx.max_rows > 0:
            self.generator.draft_max_rows = ctx.max_rows

        if ctx.draft_window <= 0:
            ctx.mode = "ordinary_decode"
            for snap in ctx.jobs:
                snap.mode = "ordinary_decode"
            self.mtp_drafts_skipped += 1
            if getattr(self.generator, "mtp_draft", False):
                self._backfill_draft_cache_slot_k(ctx.jobs)
            return 0

        return ctx.draft_window

    def _wrapped_iterate_draftmodel_mtp_gen(self, results: list, window: int) -> Any:
        t0 = time.perf_counter_ns()
        decoding_jobs = self._decoding_jobs()
        if not decoding_jobs or window <= 0:
            return None

        ctx = self._round_ctx
        if ctx is None or len(ctx.jobs) != len(decoding_jobs):
            ctx = self._prepare_round_plan(decoding_jobs, window)
        bsz = len(ctx.jobs)

        # Case 1: Ordinary decode (all active streams have effective depth 0).
        if all(snap.effective_depth == 0 for snap in ctx.jobs):
            ctx.mode = "ordinary_decode"
            for snap in ctx.jobs:
                snap.mode = "ordinary_decode"
            self.mtp_drafts_skipped += 1
            self._backfill_draft_cache_slot_k(ctx.jobs)
            ctx.overhead_ns += time.perf_counter_ns() - t0
            return None

        # Case 2: Probe per-job PromptLookupDrafter before running MTP GPU forwards.
        proposals: list[LookupProposal | None] = [None] * bsz
        strong_hits: list[bool] = [False] * bsz
        if self.prompt_lookup:
            for i, snap in enumerate(ctx.jobs):
                if snap.effective_depth <= 0:
                    continue
                drafter = self._drafters.get(snap.key)
                if drafter is None:
                    continue
                prop = drafter.propose(snap.recent_tokens, max_draft=min(snap.effective_depth, window))
                proposals[i] = prop
                if (
                    prop is not None
                    and prop.match_len >= self.min_match_len
                    and len(prop.tokens) >= self.min_lookup_tokens
                ):
                    strong_hits[i] = True

        # Subcase 2a: Pure Prompt-Lookup Fast Path — skip MTP completely!
        # When separate draft_cache requires per-job serial backfill, only skip MTP
        # at bsz == 1 (1 backfill < 4 MTP steps); at bsz >= 2, splicing into the
        # batched MTP pass avoids serial per-job draft_model.prefill launches.
        can_skip_mtp = not (self._needs_draft_cache_backfill() and bsz > 1)
        if self.prompt_lookup and can_skip_mtp and all(strong_hits):
            row_limit = min(
                window,
                min(
                    len(proposals[i].tokens[: min(ctx.jobs[i].effective_depth, window)])  # type: ignore[union-attr]
                    for i in range(bsz)
                ),
            )
            if row_limit >= self.min_lookup_tokens:
                rows: list[list[int]] = []
                for i, snap in enumerate(ctx.jobs):
                    prop = proposals[i]
                    assert prop is not None
                    row_toks = [int(t) for t in prop.tokens[:row_limit]]
                    rows.append(row_toks)
                    snap.mode = "prompt_lookup"
                    snap.decision = self.arbiter.arbitrate(
                        snap.recent_tokens,
                        mtp_tokens=(),
                        target_depth=row_limit,
                        proposal=prop,
                    )
                ctx.mode = "prompt_lookup_only"
                self.mtp_drafts_skipped += 1
                self.lookup_row_overrides += bsz
                self._backfill_draft_cache_slot_k(ctx.jobs)
                ctx.overhead_ns += time.perf_counter_ns() - t0
                return _make_long_tensor(rows)

        # Run MTP drafting (either for mixed-batch hybrid or pure MTP).
        ctx.overhead_ns += time.perf_counter_ns() - t0
        mtp_draft = self._orig_mtp_gen(results, window)
        t1 = time.perf_counter_ns()

        if mtp_draft is None:
            ctx.mode = "ordinary_decode"
            for snap in ctx.jobs:
                snap.mode = "ordinary_decode"
                snap.decision = None
            ctx.overhead_ns += time.perf_counter_ns() - t1
            return None

        mtp_w = int(mtp_draft.shape[-1])
        any_strong = self.prompt_lookup and any(strong_hits)

        if any_strong:
            # Subcase 2b: Mixed-batch hybrid — splice strong prompt-lookup rows into MTP output.
            rows = []
            overrides = 0
            for i, snap in enumerate(ctx.jobs):
                mtp_row = _tensor_row_to_list(mtp_draft, i, mtp_w)
                if strong_hits[i] and proposals[i] is not None:
                    dec = self.arbiter.arbitrate(
                        snap.recent_tokens,
                        mtp_tokens=mtp_row,
                        target_depth=mtp_w,
                        proposal=proposals[i],
                    )
                    row_toks = list(dec.tokens)
                    if len(row_toks) < mtp_w:
                        row_toks.extend(mtp_row[len(row_toks):mtp_w])
                    rows.append(row_toks)
                    snap.decision = dec
                    snap.mode = "hybrid"
                    overrides += 1
                else:
                    rows.append(mtp_row)
                    snap.decision = DraftDecision(
                        tokens=tuple(mtp_row),
                        sources=("mtp",) * len(mtp_row),
                        lookup_count=0,
                        mtp_count=len(mtp_row),
                        match_len=0,
                        confidence=0.0,
                    )
                    snap.mode = "mtp"
            ctx.mode = "hybrid_mtp_lookup"
            self.lookup_row_overrides += overrides
            # Clear stale confidence record so calibrator does not label spliced lookup tokens.
            if hasattr(self.generator, "_draft_conf_round"):
                self.generator._draft_conf_round = None
            ctx.overhead_ns += time.perf_counter_ns() - t1
            return _make_long_tensor(rows)

        # Subcase 2c: Pure MTP round.
        ctx.mode = "mtp_only"
        for i, snap in enumerate(ctx.jobs):
            mtp_row = _tensor_row_to_list(mtp_draft, i, mtp_w)
            snap.decision = DraftDecision(
                tokens=tuple(mtp_row),
                sources=("mtp",) * len(mtp_row),
                lookup_count=0,
                mtp_count=len(mtp_row),
                match_len=0,
                confidence=0.0,
            )
            snap.mode = "mtp"
        ctx.overhead_ns += time.perf_counter_ns() - t1
        return mtp_draft

    def _finalize_round(self, results: list) -> None:
        t0 = time.perf_counter_ns()
        ctx = self._round_ctx
        self._round_ctx = None

        if ctx is not None and ctx.jobs:
            self.rounds_total += 1
            self.mode_counts[ctx.mode] = self.mode_counts.get(ctx.mode, 0) + 1
            if ctx.moe_throttled:
                self.moe_pressure_throttles += 1
            if ctx.long_ctx_clamped:
                self.long_ctx_clamps += 1

            # Build fallback result token_ids index in case a mock omits sequence_ids updates.
            result_tokens_by_key: dict[Any, list[int]] = {}
            for r in results or ():
                r_job = r.get("job")
                t_ids = r.get("token_ids")
                if r_job is None or t_ids is None:
                    continue
                rk = _job_key(r_job)
                vals = (
                    [int(x) for x in t_ids.reshape(-1).tolist()]
                    if hasattr(t_ids, "reshape") and hasattr(t_ids, "tolist")
                    else [int(x) for x in t_ids]
                )
                if vals:
                    result_tokens_by_key.setdefault(rk, []).extend(vals)

            for snap in ctx.jobs:
                key = snap.key
                job = snap.job
                prev_len = self._last_seq_len.get(key)
                self._sync_job_tokens(key, job)
                new_len = self._last_seq_len.get(key, 0)
                if (
                    self.prompt_lookup
                    and prev_len is not None
                    and new_len == prev_len
                    and key in result_tokens_by_key
                ):
                    self._get_or_create_drafter(key).ingest(result_tokens_by_key[key])

                d_acc = max(0, int(getattr(job, "accepted_draft_tokens", 0) or 0) - snap.prev_accepted)
                d_rej = max(0, int(getattr(job, "rejected_draft_tokens", 0) or 0) - snap.prev_rejected)
                d_prop = d_acc + d_rej

                if self.adaptive_per_stream:
                    self.controller.record_step(key, proposed=d_prop, accepted=d_acc)
                if snap.decision is not None:
                    self.arbiter.record_outcome(snap.decision, d_acc)
                self._last_job_mode[key] = snap.mode

            overhead_ns = ctx.overhead_ns + (time.perf_counter_ns() - t0)
            self.total_hook_overhead_us += overhead_ns / 1000.0
        else:
            # No draft round occurred (e.g. prefill-only step or no draft_model).
            # Still ingest tokens for any decoding jobs so their prompt history is warm.
            for job in self._decoding_jobs():
                self._sync_job_tokens(_job_key(job), job)

        # Prune finished/cancelled/removed jobs to guarantee zero memory leaks.
        active_keys = {_job_key(job) for job in (getattr(self.generator, "active_jobs", None) or ())}
        stale_keys = (
            set(self._drafters.keys())
            | set(self._last_seq_len.keys())
            | set(self._last_job_mode.keys())
            | set(self._last_job_kv_pos.keys())
            | set(self._last_job_eff_depth.keys())
            | set(self.controller._jobs.keys())
        ) - active_keys
        for sk in stale_keys:
            self._drafters.pop(sk, None)
            self._last_seq_len.pop(sk, None)
            self._last_job_mode.pop(sk, None)
            self._last_job_kv_pos.pop(sk, None)
            self._last_job_eff_depth.pop(sk, None)
            self.controller.remove_job(sk)
            self.pruned_jobs_total += 1

    def _wrapped_iterate(self, *args: Any, **kwargs: Any) -> Any:
        self._in_iterate = True
        self._round_ctx = None
        try:
            results = self._orig_iterate(*args, **kwargs)
        except BaseException:
            self._round_ctx = None
            raise
        finally:
            self._in_iterate = False
        self._finalize_round(results)
        return results

    def telemetry(self) -> dict[str, Any]:
        ctrl_tel = self.controller.telemetry()
        key_by_str = {str(k): k for k in self._last_job_mode}
        per_job: dict[str, dict[str, Any]] = {}
        for jid_str, info in ctrl_tel["per_job"].items():
            k = key_by_str.get(jid_str)
            mode = self._last_job_mode.get(k, "unknown") if k is not None else "unknown"
            kv_pos = self._last_job_kv_pos.get(k, 0) if k is not None else 0
            eff_depth = self._last_job_eff_depth.get(k, info["target_depth"]) if k is not None else info["target_depth"]
            per_job[jid_str] = {
                **info,
                "effective_depth": eff_depth,
                "kv_pos": kv_pos,
                "mode": mode,
            }
        avg_overhead = (
            self.total_hook_overhead_us / self.rounds_total
            if self.rounds_total > 0
            else 0.0
        )
        return {
            "enabled": bool(self.prompt_lookup or self.adaptive_per_stream),
            "attached": self.attached,
            "prompt_lookup_enabled": self.prompt_lookup,
            "adaptive_per_stream_enabled": self.adaptive_per_stream,
            "rounds_total": self.rounds_total,
            "mode_counts": dict(self.mode_counts),
            "mtp_drafts_skipped": self.mtp_drafts_skipped,
            "lookup_row_overrides": self.lookup_row_overrides,
            "moe_pressure_throttles": self.moe_pressure_throttles,
            "long_ctx_clamps": self.long_ctx_clamps,
            "draft_cache_backfills": self.draft_cache_backfills,
            "pruned_jobs_total": self.pruned_jobs_total,
            "tracked_jobs": len(self._last_seq_len),
            "tracked_drafters": len(self._drafters),
            "moe_pressure": {
                "attached": self.moe_residency is not None,
                "active": self._moe_pressure_active,
                "recent_hit_rate": (
                    round(self._moe_recent_hit_rate, 4)
                    if self._moe_recent_hit_rate is not None
                    else None
                ),
                "last_delta_samples": self._moe_last_delta_samples,
                "pressure_threshold": self.moe_pressure_hit_rate,
                "recovery_threshold": self.moe_recovery_hit_rate,
            },
            "per_stream": {
                **ctrl_tel,
                "per_job": per_job,
            },
            "arbiter": self.arbiter.telemetry(),
            "avg_hook_overhead_us": round(avg_overhead, 3),
        }


def attach_hybrid_spec_to_generator(
    generator: Any,
    *,
    prompt_lookup: bool = True,
    adaptive_per_stream: bool = True,
    moe_residency: Any = None,
    base_draft_max_rows: int | None = None,
    **kwargs: Any,
) -> LiveHybridSpecHook:
    """Create and attach a ``LiveHybridSpecHook`` to an ExLlamaV3 ``Generator``."""
    hook = LiveHybridSpecHook(
        generator,
        prompt_lookup=prompt_lookup,
        adaptive_per_stream=adaptive_per_stream,
        moe_residency=moe_residency,
        base_draft_max_rows=base_draft_max_rows,
        **kwargs,
    )
    return hook.attach()
