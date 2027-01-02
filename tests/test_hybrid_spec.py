"""Unit and integration tests for hybrid speculative decoding (CPU-only, no torch)."""
from __future__ import annotations

import os
import time
import unittest
from unittest.mock import patch

import exl3_rdna4
from exl3_rdna4.adaptive_spec import AdaptiveSpeculativeController
from exl3_rdna4.hybrid_spec import (
    DraftDecision,
    HybridDraftArbiter,
    LookupProposal,
    PerStreamSpecController,
    PromptLookupDrafter,
    adaptive_per_stream_depth_enabled,
    hybrid_spec_enabled,
    prompt_lookup_enabled,
)
from exl3_rdna4 import server as server_mod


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


if __name__ == "__main__":
    unittest.main()
