"""Unit and integration tests for hybrid speculative decoding (CPU-only, no torch)."""
from __future__ import annotations

import os
import sys
import time
import types
import unittest
from unittest.mock import patch

import exl3_rdna4
from exl3_rdna4.adaptive_spec import AdaptiveSpeculativeController
from exl3_rdna4.hybrid_spec import (
    DraftDecision,
    HybridDraftArbiter,
    LiveHybridSpecHook,
    LookupProposal,
    PerStreamSpecController,
    PromptLookupDrafter,
    adaptive_per_stream_depth_enabled,
    attach_hybrid_spec_to_generator,
    hybrid_spec_enabled,
    prompt_lookup_enabled,
)
from exl3_rdna4 import server as server_mod

try:
    import torch as _REAL_TORCH
except ModuleNotFoundError:
    _REAL_TORCH = None


class _DummyGenerator:
    def __init__(self, draft_max_rows: int = 16) -> None:
        self.draft_max_rows = draft_max_rows


class HybridSpecEnvTests(unittest.TestCase):
    def test_env_flags_default_off(self) -> None:
        with patch.dict(os.environ, {}, clear=False):
            os.environ.pop("EXL3_HYBRID_SPEC", None)
            os.environ.pop("EXL3_PROMPT_LOOKUP", None)
            os.environ.pop("EXL3_ADAPTIVE_PER_STREAM_DEPTH", None)
            self.assertFalse(hybrid_spec_enabled())
            self.assertFalse(prompt_lookup_enabled())
            self.assertFalse(adaptive_per_stream_depth_enabled())

    def test_env_flags_opt_in(self) -> None:
        with patch.dict(
            os.environ,
            {
                "EXL3_HYBRID_SPEC": "1",
                "EXL3_PROMPT_LOOKUP": "true",
                "EXL3_ADAPTIVE_PER_STREAM_DEPTH": "on",
            },
        ):
            self.assertTrue(hybrid_spec_enabled())
            self.assertTrue(prompt_lookup_enabled())
            self.assertTrue(adaptive_per_stream_depth_enabled())

    def test_package_exports(self) -> None:
        self.assertIs(exl3_rdna4.PromptLookupDrafter, PromptLookupDrafter)
        self.assertIs(exl3_rdna4.PerStreamSpecController, PerStreamSpecController)
        self.assertIs(exl3_rdna4.HybridDraftArbiter, HybridDraftArbiter)


class PromptLookupDrafterTests(unittest.TestCase):
    def test_longest_match_preferred(self) -> None:
        d = PromptLookupDrafter(n_min=3, n_max=6, max_draft=4)
        # First occurrence has a 3-token match ending in (1, 2, 3) -> followed by (99, 98, 97, 96)
        # Second occurrence has a 5-token match (10, 11, 1, 2, 3) -> followed by (20, 21, 22, 23)
        d.ingest([1, 2, 3, 99, 98, 97, 96, 50, 10, 11, 1, 2, 3, 20, 21, 22, 23])
        prop = d.propose([10, 11, 1, 2, 3])
        self.assertIsNotNone(prop)
        assert prop is not None
        self.assertEqual(prop.match_len, 5)
        self.assertEqual(prop.tokens, (20, 21, 22, 23))
        self.assertGreater(prop.confidence, 0.5)

    def test_recency_preferred_for_equal_match_len(self) -> None:
        d = PromptLookupDrafter(n_min=3, n_max=6, max_draft=3)
        # Older occurrence: (1, 2, 3) -> (10, 11, 12)
        # Newer occurrence: (1, 2, 3) -> (20, 21, 22)
        d.ingest([1, 2, 3, 10, 11, 12, 99, 1, 2, 3, 20, 21, 22])
        prop = d.propose([1, 2, 3])
        self.assertIsNotNone(prop)
        assert prop is not None
        self.assertEqual(prop.match_len, 3)
        self.assertEqual(prop.tokens, (20, 21, 22))
        self.assertEqual(prop.source_offset, 7)

    def test_self_match_at_tail_is_skipped(self) -> None:
        d = PromptLookupDrafter(n_min=3, n_max=6, max_draft=3)
        # Earlier occurrence followed by (7, 8, 9); tail ends with (1, 2, 3) with no follow token.
        d.ingest([1, 2, 3, 7, 8, 9, 42, 1, 2, 3])
        prop = d.propose([1, 2, 3])
        self.assertIsNotNone(prop)
        assert prop is not None
        self.assertEqual(prop.tokens, (7, 8, 9))
        self.assertEqual(prop.source_offset, 0)

    def test_incremental_updates(self) -> None:
        d = PromptLookupDrafter(n_min=3, n_max=6, max_draft=4)
        d.ingest([1, 2, 3, 4])
        self.assertIsNone(d.propose([1, 2, 3, 4]))
        d.ingest([5, 6, 7])
        prop = d.propose([1, 2, 3, 4])
        self.assertIsNotNone(prop)
        assert prop is not None
        self.assertEqual(prop.tokens, (5, 6, 7))

    def test_bounded_window_eviction_and_pruning(self) -> None:
        d = PromptLookupDrafter(n_min=3, n_max=6, max_draft=4, max_history=64)
        # Put target pattern at the beginning
        d.ingest([101, 102, 103, 201, 202, 203])
        self.assertIsNotNone(d.propose([101, 102, 103]))
        # Push far more than max_history tokens to evict it
        d.ingest([1000 + i for i in range(1500)])
        self.assertLessEqual(d.window_size, 64)
        self.assertIsNone(d.propose([101, 102, 103]))
        self.assertGreater(d.total_tokens, 1500)

    def test_empty_short_and_zero_max_draft(self) -> None:
        d = PromptLookupDrafter(n_min=3, n_max=8, max_draft=6)
        self.assertIsNone(d.propose([]))
        self.assertIsNone(d.propose([1, 2]))
        d.ingest([1, 2, 3, 4, 5, 6])
        self.assertIsNone(d.propose([1, 2]))
        self.assertIsNone(d.propose([1, 2, 3], max_draft=0))
        d.reset()
        self.assertEqual(d.window_size, 0)
        self.assertIsNone(d.propose([1, 2, 3]))

    def test_sub_millisecond_lookup_speed(self) -> None:
        d = PromptLookupDrafter(n_min=3, n_max=8, max_draft=8, max_history=32768)
        d.ingest([i % 512 for i in range(4096)])
        query = [i % 512 for i in range(100, 112)]
        t0 = time.perf_counter()
        iters = 500
        for _ in range(iters):
            prop = d.propose(query)
            self.assertIsNotNone(prop)
        avg_ms = (time.perf_counter() - t0) * 1000.0 / iters
        self.assertLess(avg_ms, 0.5, f"Lookup too slow: {avg_ms:.3f} ms/call")

    def test_invalid_config_raises(self) -> None:
        with self.assertRaises(ValueError):
            PromptLookupDrafter(n_min=0)
        with self.assertRaises(ValueError):
            PromptLookupDrafter(n_min=5, n_max=3)
        with self.assertRaises(ValueError):
            PromptLookupDrafter(max_draft=-1)
        with self.assertRaises(ValueError):
            PromptLookupDrafter(n_min=4, max_history=2)


class PerStreamSpecControllerTests(unittest.TestCase):
    def test_ramp_up_on_high_accept(self) -> None:
        ctrl = PerStreamSpecController(base_depth=4, max_depth=6, alpha=0.5, initial_ewma=0.5)
        self.assertEqual(ctrl.depth_for_job("code"), 4)
        # First high-accept step: ewma = 0.5*1.0 + 0.5*0.5 = 0.75 (below 0.78)
        d1 = ctrl.observe("code", proposed=4, accepted=4)
        self.assertEqual(d1, 4)
        # Second: ewma = 0.875 >= 0.78 -> ramp to 5
        d2 = ctrl.observe("code", proposed=4, accepted=4)
        self.assertEqual(d2, 5)
        # Third: stays high -> ramp to 6 (capped at max_depth)
        d3 = ctrl.observe("code", proposed=5, accepted=5)
        self.assertEqual(d3, 6)
        d4 = ctrl.observe("code", proposed=6, accepted=6)
        self.assertEqual(d4, 6)

    def test_ramp_down_ladder_and_cooldown_probe_recovery(self) -> None:
        ctrl = PerStreamSpecController(
            base_depth=4,
            max_depth=6,
            alpha=0.5,
            initial_ewma=0.4,
            cooldown_interval=3,
        )
        # Force EWMA below 0.30 immediately: 0.5*0.0 + 0.5*0.4 = 0.20
        self.assertEqual(ctrl.observe("creative", proposed=4, accepted=0), 2)
        self.assertEqual(ctrl.observe("creative", proposed=2, accepted=0), 1)
        self.assertEqual(ctrl.observe("creative", proposed=1, accepted=0), 0)
        # At depth 0, next_step_depth returns 0 until cooldown_interval steps pass
        for _ in range(3):
            self.assertEqual(ctrl.next_step_depth("creative"), 0)
            ctrl.observe("creative", proposed=0, accepted=0)
        # Probe fires!
        self.assertEqual(ctrl.next_step_depth("creative"), 1)
        # Suppose structured output begins and probe + subsequent steps accept 100%
        d = ctrl.observe("creative", proposed=1, accepted=1)
        self.assertGreaterEqual(d, 1)
        d = ctrl.observe("creative", proposed=max(1, d), accepted=max(1, d))
        self.assertGreaterEqual(d, 2)

    def test_middle_band_converges_to_base_depth(self) -> None:
        ctrl = PerStreamSpecController(base_depth=4, max_depth=6, alpha=0.5, initial_ewma=0.9)
        ctrl.observe("j", proposed=4, accepted=4)
        self.assertEqual(ctrl.depth_for_job("j"), 5)
        # Drop into middle band (0.30 <= ewma < 0.78)
        ctrl.observe("j", proposed=5, accepted=1)
        self.assertEqual(ctrl.depth_for_job("j"), 4)

    def test_heterogeneous_batch_draft_max_rows_clamping(self) -> None:
        ctrl = PerStreamSpecController(base_depth=4, max_depth=6, alpha=0.5, initial_ewma=0.2)
        # Single job with depth=4 -> 1+4=5 rows <= 8 -> clamped to 8
        self.assertEqual(ctrl.batch_draft_max_rows(["j1"], base_draft_max_rows=16), 8)
        # Two jobs with depth=4 -> 5+5=10 rows > 8 -> lifted to 16
        self.assertEqual(ctrl.batch_draft_max_rows(["j1", "j2"], base_draft_max_rows=16), 16)
        # Push j1 and j2 down to depth 0 -> returns 1 (disable drafting cleanly)
        for _ in range(4):
            ctrl.observe("j1", proposed=4, accepted=0)
            ctrl.observe("j2", proposed=4, accepted=0)
        self.assertEqual(ctrl.batch_draft_max_rows(["j1", "j2"], base_draft_max_rows=16), 1)
        # Empty active jobs -> low cap
        self.assertEqual(ctrl.batch_draft_max_rows([], base_draft_max_rows=16), 8)

    def test_remove_job_and_telemetry(self) -> None:
        ctrl = PerStreamSpecController()
        ctrl.observe("a", proposed=4, accepted=3)
        ctrl.observe("b", proposed=4, accepted=1)
        tel = ctrl.telemetry()
        self.assertEqual(tel["active_jobs"], 2)
        self.assertIn("a", tel["per_job"])
        self.assertTrue(ctrl.remove_job("a"))
        self.assertFalse(ctrl.remove_job("missing"))
        self.assertEqual(ctrl.telemetry()["active_jobs"], 1)


class HybridDraftArbiterTests(unittest.TestCase):
    def test_lookup_priority_and_mtp_extension(self) -> None:
        drafter = PromptLookupDrafter(n_min=3, n_max=8, max_draft=6)
        # Match of length 4 -> only 2 follow tokens available: (50, 51)
        drafter.ingest([10, 11, 12, 13, 50, 51])
        arbiter = HybridDraftArbiter(
            min_match_len=4,
            extend_with_mtp=True,
            default_drafter=drafter,
            use_lookup=True,
        )
        # MTP proposes 4 aligned tokens; positions 2 & 3 extend the 2 lookup tokens
        dec = arbiter.arbitrate([10, 11, 12, 13], mtp_tokens=(90, 91, 92, 93), target_depth=4)
        self.assertEqual(dec.tokens, (50, 51, 92, 93))
        self.assertEqual(dec.sources, ("lookup", "lookup", "mtp", "mtp"))
        self.assertEqual(dec.lookup_count, 2)
        self.assertEqual(dec.mtp_count, 2)
        self.assertEqual(dec.match_len, 4)

        # Verify 3 tokens accepted: 2 lookup + 1 mtp
        arbiter.record_outcome(dec, accepted_count=3)
        tel = arbiter.telemetry()
        self.assertEqual(tel["lookup_proposed"], 2)
        self.assertEqual(tel["lookup_accepted"], 2)
        self.assertEqual(tel["mtp_proposed"], 2)
        self.assertEqual(tel["mtp_accepted"], 1)
        self.assertEqual(tel["lookup_hit_steps"], 1)
        self.assertEqual(tel["total_steps"], 1)

    def test_below_min_match_len_falls_back_to_mtp(self) -> None:
        drafter = PromptLookupDrafter(n_min=3, n_max=8, max_draft=6)
        drafter.ingest([10, 11, 12, 50, 51, 52, 53])
        arbiter = HybridDraftArbiter(
            min_match_len=4,
            default_drafter=drafter,
            use_lookup=True,
        )
        dec = arbiter.arbitrate([10, 11, 12], mtp_tokens=(80, 81, 82, 83), target_depth=4)
        self.assertEqual(dec.tokens, (80, 81, 82, 83))
        self.assertEqual(dec.sources, ("mtp", "mtp", "mtp", "mtp"))
        self.assertEqual(dec.lookup_count, 0)
        self.assertEqual(dec.mtp_count, 4)

    def test_target_depth_zero_and_disabled_lookup(self) -> None:
        drafter = PromptLookupDrafter(n_min=3, n_max=8, max_draft=6)
        drafter.ingest([1, 2, 3, 4, 5, 6, 7, 8])
        arbiter = HybridDraftArbiter(default_drafter=drafter, use_lookup=False)
        dec0 = arbiter.arbitrate([1, 2, 3, 4], mtp_tokens=(9, 10), target_depth=0)
        self.assertEqual(dec0.tokens, ())
        dec = arbiter.arbitrate([1, 2, 3, 4], mtp_tokens=(9, 10, 11), target_depth=3)
        self.assertEqual(dec.tokens, (9, 10, 11))
        self.assertEqual(dec.sources, ("mtp", "mtp", "mtp"))


class IntegrationTests(unittest.TestCase):
    def test_adaptive_spec_controller_delegates_to_per_stream(self) -> None:
        gen = _DummyGenerator(draft_max_rows=16)
        ps = PerStreamSpecController(base_depth=4, max_depth=6, alpha=0.5, initial_ewma=0.2)
        ctrl = AdaptiveSpeculativeController(
            gen,
            base_draft_max_rows=16,
            adaptive=True,
            per_stream_controller=ps,
        )
        self.assertEqual(ctrl.update(1, active_job_ids=["j1"]), 8)
        self.assertEqual(ctrl.update(2, active_job_ids=["j1", "j2"]), 16)
        # Drop both streams to depth 0
        for _ in range(4):
            ps.observe("j1", 4, 0)
            ps.observe("j2", 4, 0)
        self.assertEqual(ctrl.update(2, active_job_ids=["j1", "j2"]), 1)
        tel = ctrl.telemetry()
        self.assertTrue(tel["per_stream_enabled"])
        self.assertIsNotNone(tel["per_stream"])

    def test_adaptive_spec_controller_default_unchanged(self) -> None:
        gen = _DummyGenerator(draft_max_rows=16)
        with patch.dict(os.environ, {"EXL3_ADAPTIVE_PER_STREAM_DEPTH": "0"}):
            ctrl = AdaptiveSpeculativeController(gen, base_draft_max_rows=16, adaptive=True)
        self.assertIsNone(ctrl.per_stream_controller)
        self.assertEqual(ctrl.update(1), 8)
        self.assertEqual(ctrl.update(3), 16)

    def test_server_exl3_telemetry_includes_hybrid_spec(self) -> None:
        gen = _DummyGenerator(draft_max_rows=16)
        eng_default = server_mod.ContinuousBatchEngine(
            generator=gen,
            tokenizer=object(),
            ctx=4096,
            max_batch_size=2,
            stop_ids=[],
            mtp=4,
            job_cls=object,
            sampler_cls=object,
            argmax_sampler_cls=object,
            filter_cls=object,
            adaptive_capacity=False,
        )
        tel_default = eng_default.exl3_telemetry()
        self.assertIn("hybrid_spec", tel_default)
        self.assertFalse(tel_default["hybrid_spec"]["enabled"])
        self.assertFalse(tel_default["hybrid_spec"]["prompt_lookup_enabled"])
        self.assertFalse(tel_default["hybrid_spec"]["adaptive_per_stream_spec_enabled"])

        eng_opt_in = server_mod.ContinuousBatchEngine(
            generator=gen,
            tokenizer=object(),
            ctx=4096,
            max_batch_size=2,
            stop_ids=[],
            mtp=4,
            job_cls=object,
            sampler_cls=object,
            argmax_sampler_cls=object,
            filter_cls=object,
            adaptive_capacity=False,
            prompt_lookup=True,
            adaptive_per_stream_spec=True,
        )
        tel_on = eng_opt_in.exl3_telemetry()
        self.assertTrue(tel_on["hybrid_spec"]["enabled"])
        self.assertTrue(tel_on["hybrid_spec"]["prompt_lookup_enabled"])
        self.assertTrue(tel_on["hybrid_spec"]["adaptive_per_stream_spec_enabled"])
        self.assertIsNotNone(tel_on["hybrid_spec"]["per_stream"])
        self.assertIsNotNone(tel_on["hybrid_spec"]["arbiter"])

    def test_server_cli_flags_present(self) -> None:
        src = server_mod.__file__
        with open(src, "r", encoding="utf-8") as f:
            text = f.read()
        self.assertIn("--prompt-lookup", text)
        self.assertIn("--adaptive-per-stream-spec", text)


# ---------------------------------------------------------------------------
# Phase 2: LiveHybridSpecHook Tests (runs with real torch OR lightweight shim)
# ---------------------------------------------------------------------------

class _FakeTensor:
    """Minimal 2D int tensor shim used only when system Python lacks torch."""

    def __init__(self, data, dtype="long", device="cpu") -> None:
        if isinstance(data, list) and data and isinstance(data[0], list):
            self._rows = [[int(x) for x in r] for r in data]
        elif isinstance(data, list):
            self._rows = [[int(x) for x in data]]
        else:
            self._rows = [[int(data)]]
        self.dtype = dtype
        self.device = device

    @property
    def shape(self) -> tuple[int, int]:
        return (len(self._rows), len(self._rows[0]) if self._rows else 0)

    def __getitem__(self, key):
        if isinstance(key, tuple):
            r, c = key
            row = self._rows[r]
            return _FakeTensor([row[c]]) if isinstance(c, slice) else row[c]
        if isinstance(key, slice):
            if len(self._rows) == 1:
                return _FakeTensor([self._rows[0][key]])
            return _FakeTensor(self._rows[key])
        return _FakeTensor([self._rows[key]])

    def reshape(self, *_args):
        flat = [x for r in self._rows for x in r]
        return _FakeTensor([flat])

    def tolist(self):
        return list(self._rows[0]) if len(self._rows) == 1 else [list(r) for r in self._rows]


def _torch_patch_ctx():
    if _REAL_TORCH is not None:
        return patch.dict(sys.modules, {}, clear=False)
    fake_mod = types.ModuleType("torch")
    fake_mod.long = "long"
    fake_mod.int32 = "int32"
    fake_mod.tensor = lambda data, dtype="long", device="cpu": _FakeTensor(data, dtype=dtype, device=device)
    return patch.dict(sys.modules, {"torch": fake_mod})


def _make_2d_long(rows: list[list[int]]):
    if _REAL_TORCH is not None:
        return _REAL_TORCH.tensor(rows, dtype=_REAL_TORCH.long, device="cpu")
    return _FakeTensor(rows)


class _MockSeqTensor:
    def __init__(self, tokens: list[int]) -> None:
        self._tokens = list(tokens)

    def __len__(self) -> int:
        return len(self._tokens)

    def torch_slice(self, start: int | None, end: int | None):
        sl = self._tokens[start:end]
        return _make_2d_long([sl])

    def torch(self):
        return _make_2d_long([self._tokens])

    def extend(self, tokens: list[int]) -> None:
        self._tokens.extend(int(t) for t in tokens)

    def truncate(self, n: int) -> None:
        del self._tokens[n:]


class _MockSequence:
    def __init__(self, tokens: list[int], kv_position: int | None = None) -> None:
        self.sequence_ids = _MockSeqTensor(tokens)
        self.kv_position = (len(tokens) - 1) if kv_position is None else int(kv_position)
        self.block_index_tensor = _make_2d_long([[0]])


class _MockJob:
    def __init__(
        self,
        serial_number: int,
        tokens: list[int],
        *,
        prefill_done: bool = True,
        kv_position: int | None = None,
        mtp_last_hidden: object = "hidden",
    ) -> None:
        self.serial_number = serial_number
        self.sequences = [_MockSequence(tokens, kv_position=kv_position)]
        self._prefill_done = prefill_done
        self.accepted_draft_tokens = 0
        self.rejected_draft_tokens = 0
        self.mtp_last_hidden = mtp_last_hidden
        self.mtp_last_aux: list = []

    def is_prefill_done(self) -> bool:
        return self._prefill_done

    def get_input_ids_list(self):
        seq = self.sequences[0]
        return [seq.sequence_ids.torch_slice(seq.kv_position, None)]


class _MockDraftModel:
    def __init__(self, *, uses_target_cache: bool = True) -> None:
        self.caps = {"draft_uses_target_cache": uses_target_cache}
        self.prefill_calls: list[tuple] = []

    def prefill(self, ids, params) -> None:
        self.prefill_calls.append((ids, params))


class _MockGenerator:
    """Mimics ExLlamaV3 v1.7.1 Generator.iterate() call sequence."""

    def __init__(
        self,
        *,
        num_draft_tokens: int = 4,
        draft_max_rows: int = 16,
        mtp_draft: bool = True,
        uses_target_cache: bool = True,
    ) -> None:
        self.num_draft_tokens = num_draft_tokens
        self.draft_max_rows = draft_max_rows
        self.mtp_draft = mtp_draft
        self.draft_model = _MockDraftModel(uses_target_cache=uses_target_cache)
        self.draft_cache = None if uses_target_cache else object()
        self.active_jobs: list[_MockJob] = []
        self.mtp_calls = 0
        self.last_draft_tokens = None
        self.last_draft_window = 0
        self._draft_conf_round = None
        # Scripted per-step behaviors
        self.mtp_fill_value = 900
        self.verify_accept_fn = None  # callable(job, row_idx, draft_tokens) -> (accepted, rejected, new_tokens)
        self.auto_complete_after = None  # callable(job) -> bool

    def row_limited(self, window: int) -> int:
        if not self.draft_max_rows or not window:
            return window
        rows = sum(len(j.sequences) for j in self.active_jobs if j.is_prefill_done())
        if rows < 1:
            return window
        return min(window, max(0, self.draft_max_rows // rows - 1))

    def iterate_draftmodel_mtp_gen(self, results: list, window: int):
        self.mtp_calls += 1
        decoding = [j for j in self.active_jobs if j.is_prefill_done()]
        if not decoding or window <= 0:
            return None
        if any(j.mtp_last_hidden is None for j in decoding):
            return None
        rows = [
            [self.mtp_fill_value + r * 100 + c for c in range(window)]
            for r in range(len(decoding))
        ]
        self._draft_conf_round = {"window": window}
        return _make_2d_long(rows)

    def iterate_gen(self, results: list, draft_tokens) -> None:
        self.last_draft_tokens = draft_tokens
        decoding = [j for j in self.active_jobs if j.is_prefill_done()]
        w = int(draft_tokens.shape[-1]) if draft_tokens is not None else 0
        completed: list[_MockJob] = []
        for idx, job in enumerate(decoding):
            if self.verify_accept_fn is not None:
                acc, rej, new_toks = self.verify_accept_fn(job, idx, draft_tokens)
            else:
                acc, rej, new_toks = (w, 0, [777]) if w > 0 else (0, 0, [777])
            if w > 0:
                job.accepted_draft_tokens += acc
                job.rejected_draft_tokens += rej
            seq = job.sequences[0]
            seq.sequence_ids.extend(new_toks)
            seq.kv_position += len(new_toks)
            job.mtp_last_hidden = "updated_hidden"
            results.append({
                "job": job,
                "serial": job.serial_number,
                "stage": "streaming",
                "eos": False,
                "token_ids": _make_2d_long([new_toks]),
            })
            if self.auto_complete_after is not None and self.auto_complete_after(job):
                completed.append(job)
        for job in completed:
            self.active_jobs.remove(job)

    def iterate(self) -> list:
        results: list = []
        draft_window = self.row_limited(self.num_draft_tokens) if self.draft_model else 0
        self.last_draft_window = draft_window
        if self.draft_model and draft_window > 0 and self.mtp_draft:
            draft_tokens = self.iterate_draftmodel_mtp_gen(results, draft_window)
        else:
            draft_tokens = None
        self.iterate_gen(results, draft_tokens)
        return results


class _MockMoEResidency:
    def __init__(self) -> None:
        self.decode_hits = 0
        self.decode_misses = 0

    def add(self, hits: int, misses: int) -> None:
        self.decode_hits += hits
        self.decode_misses += misses

    def stats(self) -> dict:
        return {
            "decode_hits": self.decode_hits,
            "decode_misses": self.decode_misses,
        }


class LiveHybridSpecHookTests(unittest.TestCase):
    def test_pure_prompt_lookup_skips_mtp_and_tracks_telemetry(self) -> None:
        with _torch_patch_ctx():
            gen = _MockGenerator(num_draft_tokens=4, draft_max_rows=16, uses_target_cache=True)
            # Prompt ends with suffix [10, 11, 12, 13] which previously appeared followed by [20, 21, 22, 23]
            prompt = [10, 11, 12, 13, 20, 21, 22, 23, 99, 10, 11, 12, 13]
            job = _MockJob(1, prompt)
            gen.active_jobs.append(job)

            def accept_exact(_j, _idx, dt):
                w = int(dt.shape[-1])
                row = dt[0][:w].tolist()
                self.assertEqual(row, [20, 21, 22, 23])
                return (4, 0, [20, 21, 22, 23])

            gen.verify_accept_fn = accept_exact

            hook = attach_hybrid_spec_to_generator(
                gen,
                prompt_lookup=True,
                adaptive_per_stream=True,
                min_match_len=4,
                min_lookup_tokens=2,
            )
            gen.iterate()

            self.assertEqual(gen.mtp_calls, 0, "MTP draft pass must be skipped on pure lookup round")
            tel = hook.telemetry()
            self.assertTrue(tel["enabled"])
            self.assertTrue(tel["attached"])
            self.assertEqual(tel["rounds_total"], 1)
            self.assertEqual(tel["mtp_drafts_skipped"], 1)
            self.assertEqual(tel["mode_counts"]["prompt_lookup_only"], 1)
            self.assertEqual(tel["lookup_row_overrides"], 1)
            self.assertEqual(tel["arbiter"]["lookup_proposed"], 4)
            self.assertEqual(tel["arbiter"]["lookup_accepted"], 4)
            self.assertEqual(tel["arbiter"]["mtp_proposed"], 0)
            self.assertEqual(tel["per_stream"]["active_jobs"], 1)
            self.assertEqual(tel["per_stream"]["per_job"]["1"]["mode"], "prompt_lookup")
            self.assertGreaterEqual(tel["avg_hook_overhead_us"], 0.0)
            # Target-cache MTP model needs zero draft_cache backfill.
            self.assertEqual(len(gen.draft_model.prefill_calls), 0)
            hook.detach()

    def test_separate_draft_cache_backfills_slot_k_on_skip(self) -> None:
        with _torch_patch_ctx():
            gen = _MockGenerator(num_draft_tokens=4, draft_max_rows=16, uses_target_cache=False)
            prompt = [1, 2, 3, 4, 5, 6, 7, 8, 99, 1, 2, 3, 4]
            job = _MockJob(1, prompt)
            gen.active_jobs.append(job)

            hook = attach_hybrid_spec_to_generator(
                gen,
                prompt_lookup=True,
                adaptive_per_stream=True,
                min_match_len=4,
                backfill_draft_cache=True,
            )
            gen.iterate()
            self.assertEqual(gen.mtp_calls, 0)
            self.assertEqual(len(gen.draft_model.prefill_calls), 1)
            self.assertEqual(hook.telemetry()["draft_cache_backfills"], 1)
            # Ensure mtp_last_hidden remains intact for subsequent rounds.
            self.assertEqual(job.mtp_last_hidden, "updated_hidden")
            hook.detach()

    def test_mixed_batch_hybrid_splices_only_matching_rows(self) -> None:
        with _torch_patch_ctx():
            gen = _MockGenerator(num_draft_tokens=4, draft_max_rows=16, uses_target_cache=True)
            # Job 1 matches [10,11,12,13] -> [20,21,22,23]
            j1 = _MockJob(10, [10, 11, 12, 13, 20, 21, 22, 23, 99, 10, 11, 12, 13])
            # Job 2 has no suffix match -> pure MTP row [1000, 1001, 1002, 1003]
            j2 = _MockJob(20, [501, 502, 503, 504, 505, 506])
            gen.active_jobs = [j1, j2]

            seen_rows = []

            def check_verify(_j, idx, dt):
                w = int(dt.shape[-1])
                row = dt[idx][:w].tolist()
                seen_rows.append(row)
                return (3, 1, [row[0]]) if idx == 0 else (2, 2, [row[0]])

            gen.verify_accept_fn = check_verify

            hook = attach_hybrid_spec_to_generator(
                gen,
                prompt_lookup=True,
                adaptive_per_stream=True,
                min_match_len=4,
                min_lookup_tokens=2,
                extend_with_mtp=True,
            )
            gen.iterate()

            self.assertEqual(gen.mtp_calls, 1)
            self.assertEqual(seen_rows[0], [20, 21, 22, 23])
            self.assertEqual(seen_rows[1], [1000, 1001, 1002, 1003])
            self.assertIsNone(gen._draft_conf_round, "Calibrator record must clear after splice")
            tel = hook.telemetry()
            self.assertEqual(tel["mode_counts"]["hybrid_mtp_lookup"], 1)
            self.assertEqual(tel["lookup_row_overrides"], 1)
            # Job 1: 4 lookup (3 accepted). Job 2: 4 mtp (2 accepted).
            self.assertEqual(tel["arbiter"]["lookup_proposed"], 4)
            self.assertEqual(tel["arbiter"]["lookup_accepted"], 3)
            self.assertEqual(tel["arbiter"]["mtp_proposed"], 4)
            self.assertEqual(tel["arbiter"]["mtp_accepted"], 2)

            # Also verify short lookup (2 tokens) extends with position-aligned MTP [902, 903].
            seen_rows.clear()
            short_prop = LookupProposal(tokens=(70, 71), match_len=5, source_offset=0, confidence=0.9)
            with patch.object(hook._drafters[10], "propose", return_value=short_prop):
                gen.iterate()
            self.assertEqual(seen_rows[0], [70, 71, 902, 903])
            self.assertEqual(seen_rows[1], [1000, 1001, 1002, 1003])
            tel2 = hook.telemetry()
            self.assertEqual(tel2["arbiter"]["lookup_proposed"], 6)
            self.assertEqual(tel2["arbiter"]["lookup_accepted"], 5)
            self.assertEqual(tel2["arbiter"]["mtp_proposed"], 10)
            self.assertEqual(tel2["arbiter"]["mtp_accepted"], 5)
            hook.detach()

    def test_low_accept_hysteresis_ordinary_decode_and_cooldown_recovery(self) -> None:
        with _torch_patch_ctx():
            gen = _MockGenerator(num_draft_tokens=4, draft_max_rows=16, uses_target_cache=True)
            job = _MockJob(7, [300, 301, 302, 303, 304])
            gen.active_jobs = [job]

            mode_phase = {"accept_all": False}

            def verify_fn(_j, _idx, dt):
                if dt is None:
                    return (0, 0, [400])
                w = int(dt.shape[-1])
                if mode_phase["accept_all"]:
                    return (w, 0, [401] * w)
                return (0, w, [402])

            gen.verify_accept_fn = verify_fn

            hook = attach_hybrid_spec_to_generator(
                gen,
                prompt_lookup=False,
                adaptive_per_stream=True,
                base_depth=4,
                max_depth=4,
                alpha=0.5,
                min_dwell_steps=2,
                cooldown_interval=3,
            )

            # First step: EWMA drops to 0.275 (<0.30), depth steps 4 -> 2 (initial dwell satisfied).
            gen.iterate()
            self.assertEqual(hook.controller.depth_for_job(7), 2)
            # Next 2 steps: min_dwell_steps=2 holds depth at 2 despite 0 accept (anti-thrash).
            gen.iterate()
            self.assertEqual(hook.controller.depth_for_job(7), 2)
            gen.iterate()
            self.assertEqual(hook.controller.depth_for_job(7), 2)
            # Step after dwell: drops 2 -> 1.
            gen.iterate()
            self.assertEqual(hook.controller.depth_for_job(7), 1)
            # Dwell holds at 1 for 2 steps, then drops 1 -> 0.
            gen.iterate()
            self.assertEqual(hook.controller.depth_for_job(7), 1)
            gen.iterate()
            self.assertEqual(hook.controller.depth_for_job(7), 1)
            gen.iterate()
            self.assertEqual(hook.controller.depth_for_job(7), 0)

            # Now ordinary decode runs (MTP completely skipped) for cooldown_interval steps.
            mtp_before = gen.mtp_calls
            for _ in range(3):
                gen.iterate()
                self.assertIsNone(gen.last_draft_tokens)
            self.assertEqual(gen.mtp_calls, mtp_before)
            self.assertEqual(hook.telemetry()["mode_counts"]["ordinary_decode"], 3)

            # Cooldown probe fires on next step; accept 1/1 -> stream recovers out of depth 0!
            mode_phase["accept_all"] = True
            gen.iterate()
            self.assertIsNotNone(gen.last_draft_tokens)
            self.assertEqual(int(gen.last_draft_tokens.shape[-1]), 1)
            self.assertGreaterEqual(hook.controller.depth_for_job(7), 1)
            hook.detach()

    def test_moe_cache_pressure_throttles_and_recovers(self) -> None:
        with _torch_patch_ctx():
            gen = _MockGenerator(num_draft_tokens=4, draft_max_rows=16, uses_target_cache=True)
            gen.active_jobs = [
                _MockJob(1, [10, 20, 30, 40]),
                _MockJob(2, [50, 60, 70, 80]),
            ]
            moe = _MockMoEResidency()

            hook = attach_hybrid_spec_to_generator(
                gen,
                prompt_lookup=False,
                adaptive_per_stream=True,
                moe_residency=moe,
                base_depth=4,
                max_depth=4,
                moe_pressure_hit_rate=0.92,
                moe_recovery_hit_rate=0.95,
                moe_pressure_min_concurrency=2,
                moe_min_delta_samples=50,
            )

            # Establish baseline (first snapshot records prev counters).
            moe.add(98, 2)
            gen.iterate()
            self.assertEqual(gen.last_draft_window, 4)

            # Spike recent misses: 80/100 = 0.80 (< 0.92) -> trim depth 4 -> 2!
            moe.add(80, 20)
            gen.iterate()
            self.assertEqual(gen.last_draft_window, 2)
            self.assertTrue(hook.telemetry()["moe_pressure"]["active"])
            self.assertEqual(hook.telemetry()["moe_pressure_throttles"], 1)

            # Mid-band (0.93 between 0.92 and 0.95): hysteresis keeps throttling active!
            moe.add(93, 7)
            gen.iterate()
            self.assertEqual(gen.last_draft_window, 2)

            # Recover above recovery threshold (97/100 = 0.97 >= 0.95) -> lifts back to 4!
            moe.add(97, 3)
            gen.iterate()
            self.assertEqual(gen.last_draft_window, 4)
            self.assertFalse(hook.telemetry()["moe_pressure"]["active"])
            hook.detach()

    def test_long_context_and_rdna4_row_boundaries(self) -> None:
        with _torch_patch_ctx():
            gen = _MockGenerator(num_draft_tokens=6, draft_max_rows=16, uses_target_cache=True)
            # 3 concurrent jobs at >= 64K kv_position
            gen.active_jobs = [
                _MockJob(1, [1, 2, 3, 4], kv_position=65536),
                _MockJob(2, [5, 6, 7, 8], kv_position=70000),
                _MockJob(3, [9, 10, 11, 12], kv_position=80000),
            ]
            hook = attach_hybrid_spec_to_generator(
                gen,
                prompt_lookup=False,
                adaptive_per_stream=True,
                base_depth=6,
                max_depth=6,
                long_ctx_threshold=65536,
                long_ctx_min_concurrency=3,
                long_ctx_max_depth=2,
            )
            gen.iterate()
            self.assertEqual(gen.last_draft_window, 2)
            self.assertLessEqual(3 * (1 + gen.last_draft_window), 16)
            self.assertEqual(hook.telemetry()["long_ctx_clamps"], 1)

            # 4 concurrent short-context jobs: bsz=4 -> R <= 16 => window <= 3.
            gen.active_jobs = [_MockJob(10 + i, [i, i + 1, i + 2, i + 3], kv_position=100) for i in range(4)]
            gen.iterate()
            self.assertEqual(gen.last_draft_window, 3)
            self.assertLessEqual(4 * (1 + gen.last_draft_window), 16)

            # 2 concurrent short-context jobs with depth=3 -> total_rows=8 <= 8 => R <= 8 cap.
            hook.controller.base_depth = 3
            for jid in (20, 21):
                hook.controller._get_or_create(jid).target_depth = 3
            gen.active_jobs = [_MockJob(20, [1, 2, 3], kv_position=100), _MockJob(21, [4, 5, 6], kv_position=100)]
            gen.iterate()
            self.assertEqual(gen.draft_max_rows, 8)
            self.assertEqual(gen.last_draft_window, 3)
            self.assertLessEqual(2 * (1 + gen.last_draft_window), 8)

            # 2 concurrent jobs with mixed depths [4, 2]: uniform batch needs 2*(1+4)=10 > 8,
            # so _compute_max_rows must pick high_cap=16 and keep draft_window=4 (no clipping to 3).
            hook.controller._get_or_create(20).target_depth = 4
            hook.controller._get_or_create(21).target_depth = 2
            gen.iterate()
            self.assertEqual(gen.draft_max_rows, 16)
            self.assertEqual(gen.last_draft_window, 4)
            hook.detach()

    def test_zero_leak_cleanup_after_100_completed_jobs(self) -> None:
        with _torch_patch_ctx():
            gen = _MockGenerator(num_draft_tokens=4, draft_max_rows=16, uses_target_cache=True)
            steps_per_job: dict[int, int] = {}

            def auto_done(job: _MockJob) -> bool:
                cnt = steps_per_job.get(job.serial_number, 0) + 1
                steps_per_job[job.serial_number] = cnt
                return cnt >= 2

            gen.auto_complete_after = auto_done
            hook = attach_hybrid_spec_to_generator(
                gen,
                prompt_lookup=True,
                adaptive_per_stream=True,
            )
            for s in range(1, 101):
                gen.active_jobs.append(_MockJob(s, [s, s + 1, s + 2, s + 3, s + 4]))
                gen.iterate()
                if gen.active_jobs:
                    gen.iterate()

            self.assertEqual(len(gen.active_jobs), 0)
            tel = hook.telemetry()
            self.assertEqual(tel["tracked_jobs"], 0)
            self.assertEqual(tel["tracked_drafters"], 0)
            self.assertEqual(tel["per_stream"]["active_jobs"], 0)
            self.assertEqual(tel["pruned_jobs_total"], 100)
            hook.detach()

    def test_detach_cleanly_restores_original_methods(self) -> None:
        with _torch_patch_ctx():
            gen = _MockGenerator(num_draft_tokens=4, draft_max_rows=16)
            orig_iterate = gen.iterate
            orig_mtp = gen.iterate_draftmodel_mtp_gen
            orig_row_lim = gen.row_limited

            hook = LiveHybridSpecHook(gen, prompt_lookup=True, adaptive_per_stream=True)
            hook.attach()
            self.assertTrue(hook.attached)
            self.assertNotEqual(gen.iterate, orig_iterate)
            self.assertNotEqual(gen.iterate_draftmodel_mtp_gen, orig_mtp)
            self.assertNotEqual(gen.row_limited, orig_row_lim)

            gen.draft_max_rows = 8
            hook.detach()
            self.assertFalse(hook.attached)
            self.assertEqual(gen.iterate, orig_iterate)
            self.assertEqual(gen.iterate_draftmodel_mtp_gen, orig_mtp)
            self.assertEqual(gen.row_limited, orig_row_lim)
            self.assertEqual(gen.draft_max_rows, 16)
            # Idempotent second detach
            hook.detach()
            self.assertNotIn("iterate", gen.__dict__)
            self.assertNotIn("iterate_draftmodel_mtp_gen", gen.__dict__)
            self.assertNotIn("row_limited", gen.__dict__)

    def test_prompt_lookup_rewind_resets_drafter_cleanly(self) -> None:
        with _torch_patch_ctx():
            gen = _MockGenerator(num_draft_tokens=4, draft_max_rows=16, uses_target_cache=True)
            job = _MockJob(42, [10, 11, 12, 13, 20, 21, 22, 23, 99])
            gen.active_jobs = [job]
            hook = attach_hybrid_spec_to_generator(gen, prompt_lookup=True, adaptive_per_stream=False)
            gen.iterate()
            self.assertEqual(hook._drafters[42].window_size, 10)
            # Simulate banned-string rewind truncating sequence_ids
            job.sequences[0].sequence_ids.truncate(5)
            job.sequences[0].kv_position = 4
            gen.iterate()
            self.assertEqual(hook._drafters[42].window_size, 6)
            hook.detach()


if __name__ == "__main__":
    unittest.main()
