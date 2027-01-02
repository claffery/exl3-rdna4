"""CPU-only unit tests for AdaptiveWorkloadScheduler and CooperativeChunkController."""

from __future__ import annotations

import os
import unittest

from exl3_rdna4.adaptive_scheduler import (
    ALLOWED_CHUNK_SIZES,
    AdaptiveWorkloadScheduler,
    CooperativeChunkController,
    RequestMetadata,
    SchedulerConfig,
    TELEMETRY_SCHEMA_VERSION,
    adaptive_scheduler_enabled,
    parse_request_metadata,
)
from exl3_rdna4.workload_estimator import RequestCostInput


class _FakeClock:
    def __init__(self, t: float = 0.0) -> None:
        self.t = t

    def __call__(self) -> float:
        return self.t

    def advance(self, dt: float) -> float:
        self.t += dt
        return self.t


class MetadataAndChunkControllerTests(unittest.TestCase):
    def test_feature_flag_defaults_off(self) -> None:
        old = os.environ.pop("EXL3_ADAPTIVE_SCHEDULER", None)
        try:
            self.assertFalse(adaptive_scheduler_enabled())
            os.environ["EXL3_ADAPTIVE_SCHEDULER"] = "1"
            self.assertTrue(adaptive_scheduler_enabled())
        finally:
            if old is None:
                os.environ.pop("EXL3_ADAPTIVE_SCHEDULER", None)
            else:
                os.environ["EXL3_ADAPTIVE_SCHEDULER"] = old

    def test_parse_request_metadata_body_headers_and_defaults(self) -> None:
        # Works cleanly with zero metadata
        empty = parse_request_metadata({}, {})
        self.assertIsNone(empty.agent_id)
        self.assertEqual(empty.priority, 0)
        self.assertFalse(empty.latency_sensitive)
        self.assertTrue(empty.preemptible)
        self.assertEqual(empty.blocking_dependencies, ())

        # Parses JSON body fields
        body_meta = parse_request_metadata(
            {
                "agent_id": "ag-7",
                "priority": "high",
                "expected_output_tokens": 128,
                "latency_sensitive": True,
                "preemptible": False,
                "blocking_dependencies": ["req-1", "ag-2"],
            }
        )
        self.assertEqual(body_meta.agent_id, "ag-7")
        self.assertEqual(body_meta.priority, 4)
        self.assertEqual(body_meta.expected_output_tokens, 128)
        self.assertTrue(body_meta.latency_sensitive)
        self.assertFalse(body_meta.preemptible)
        self.assertEqual(body_meta.blocking_dependencies, ("req-1", "ag-2"))

        # Parses HTTP headers fallback
        hdr_meta = parse_request_metadata(
            {},
            {
                "X-Agent-Id": "ag-hdr",
                "X-Priority": "-4",
                "X-Expected-Output-Tokens": "64",
                "X-Latency-Sensitive": "true",
                "X-Preemptible": "0",
                "X-Blocking-Dependencies": "req-a, req-b",
            },
        )
        self.assertEqual(hdr_meta.agent_id, "ag-hdr")
        self.assertEqual(hdr_meta.priority, -4)
        self.assertEqual(hdr_meta.expected_output_tokens, 64)
        self.assertTrue(hdr_meta.latency_sensitive)
        self.assertFalse(hdr_meta.preemptible)
        self.assertEqual(hdr_meta.blocking_dependencies, ("req-a", "req-b"))

    def test_chunk_controller_adapts_512_to_4096(self) -> None:
        ctrl = CooperativeChunkController(min_chunk_size=512, max_chunk_size=2048, uncontended_max_chunk_size=4096)

        # Uncontended large prefill -> 4096 max throughput
        d_uncont = ctrl.select_chunk_policy(
            pending_total=0,
            active_decode_count=0,
            active_prefill_remaining_tokens=32768,
        )
        self.assertEqual(d_uncont.chunk_size, 4096)
        self.assertEqual(d_uncont.prefill_cooldown, 0)
        self.assertFalse(d_uncont.should_yield_after_chunk)

        # Pending interactive request -> 512 + yield
        d_inter = ctrl.select_chunk_policy(
            pending_interactive_count=1,
            pending_total=1,
            active_decode_count=0,
            active_prefill_remaining_tokens=32768,
        )
        self.assertEqual(d_inter.chunk_size, 512)
        self.assertTrue(d_inter.should_yield_after_chunk)

        # Moderate contention (1 decode stream) -> 1024
        d_mod = ctrl.select_chunk_policy(
            pending_total=0,
            active_decode_count=1,
            active_prefill_remaining_tokens=16384,
        )
        self.assertEqual(d_mod.chunk_size, 1024)
        self.assertIn(d_mod.chunk_size, ALLOWED_CHUNK_SIZES)

        # High memory pressure -> 512
        d_mem = ctrl.select_chunk_policy(
            pending_total=0,
            active_decode_count=0,
            memory_pressure=0.85,
        )
        self.assertEqual(d_mem.chunk_size, 512)


class AdaptiveWorkloadSchedulerTests(unittest.TestCase):
    def test_srpt_and_cache_affinity_prioritize_short_and_warm(self) -> None:
        clk = _FakeClock()
        sched = AdaptiveWorkloadScheduler(SchedulerConfig(max_batch_size=2), clock=clk)
        sched.register_request(
            RequestCostInput("cold-120k", prompt_tokens=120000, uncached_tokens=120000, max_tokens=512, cache_tier="cold")
        )
        sched.register_request(
            RequestCostInput("ram-30k", prompt_tokens=30000, uncached_tokens=200, max_tokens=128, cache_tier="ram_warm")
        )
        sched.register_request(
            RequestCostInput("vram-hot", prompt_tokens=30000, uncached_tokens=100, max_tokens=128, cache_tier="vram_hot")
        )

        d1 = sched.select_next()
        self.assertEqual(d1.action, "admit")
        self.assertEqual(d1.request_id, "vram-hot")

        d2 = sched.select_next()
        self.assertEqual(d2.action, "admit")
        self.assertEqual(d2.request_id, "ram-30k")

    def test_starvation_prevention_promotes_large_cold_request(self) -> None:
        clk = _FakeClock()
        sched = AdaptiveWorkloadScheduler(
            SchedulerConfig(max_batch_size=2, starvation_threshold_s=10.0),
            clock=clk,
        )
        sched.register_request(
            RequestCostInput("big-cold", prompt_tokens=100000, uncached_tokens=100000, max_tokens=512, cache_tier="cold")
        )
        clk.advance(11.0)
        sched.register_request(
            RequestCostInput("fresh-short", prompt_tokens=200, uncached_tokens=200, max_tokens=64, cache_tier="vram_hot"),
            RequestMetadata(latency_sensitive=True),
        )
        d = sched.select_next()
        self.assertEqual(d.request_id, "big-cold")
        self.assertEqual(d.reason, "starvation_prevention")
        tel = sched.telemetry_snapshot()
        self.assertEqual(tel["starvation_prevention"]["starvation_promotions_total"], 1)

    def test_dependency_ordering_boost_and_cycle_breaking(self) -> None:
        clk = _FakeClock()
        sched = AdaptiveWorkloadScheduler(SchedulerConfig(max_batch_size=2), clock=clk)
        # Upstream blocker has lower explicit priority than unrelated job,
        # but unblocks 2 downstream requests -> must be boosted and run before dependents!
        sched.register_request(
            RequestCostInput("blocker", prompt_tokens=8000, uncached_tokens=8000, max_tokens=128, cache_tier="cold"),
            RequestMetadata(agent_id="ag-up", priority=-2),
        )
        sched.register_request(
            RequestCostInput("dep-1", prompt_tokens=200, uncached_tokens=200, max_tokens=64, cache_tier="vram_hot"),
            RequestMetadata(agent_id="ag-d1", priority=8, blocking_dependencies=("blocker",)),
        )
        sched.register_request(
            RequestCostInput("dep-2", prompt_tokens=200, uncached_tokens=200, max_tokens=64, cache_tier="vram_hot"),
            RequestMetadata(agent_id="ag-d2", priority=8, blocking_dependencies=("ag-up",)),
        )

        # Dependents cannot be admitted while blocker is unfinished
        d1 = sched.select_next()
        self.assertEqual(d1.action, "admit")
        self.assertEqual(d1.request_id, "blocker")

        # While blocker is active, dependents remain deferred
        d2 = sched.select_next()
        self.assertEqual(d2.action, "defer")
        self.assertEqual(d2.reason, "all_waiting_on_dependencies")

        # Complete blocker -> dependents immediately unblock!
        sched.complete_request("blocker", actual_output_tokens=64, actual_prefill_s=2.0, actual_decode_s=0.4)
        d3 = sched.select_next()
        self.assertEqual(d3.action, "admit")
        self.assertIn(d3.request_id, ("dep-1", "dep-2"))

        # Cycle breaking: A depends on B and B depends on A -> zero deadlock
        clk.advance(1.0)
        sched.register_request(
            RequestCostInput("cyc-a", 400, 400, 64),
            RequestMetadata(blocking_dependencies=("cyc-b",)),
        )
        clk.advance(0.1)
        sched.register_request(
            RequestCostInput("cyc-b", 400, 400, 64),
            RequestMetadata(blocking_dependencies=("cyc-a",)),
        )
        sched.complete_request(d3.request_id, actual_output_tokens=32, actual_prefill_s=0.1, actual_decode_s=0.2)
        sched.complete_request("dep-2" if d3.request_id == "dep-1" else "dep-1", actual_output_tokens=32, actual_prefill_s=0.1, actual_decode_s=0.2)
        # Wait: make sure the second dep is admitted or cancelled cleanly
        for _ in range(3):
            dec = sched.select_next()
            if dec.request_id == "cyc-a":
                break
            if dec.action == "admit" and dec.request_id is not None:
                sched.complete_request(dec.request_id, actual_output_tokens=16, actual_prefill_s=0.05, actual_decode_s=0.1)
        self.assertGreaterEqual(sched.telemetry_snapshot()["starvation_prevention"]["dependency_cycles_broken"], 1)

    def test_cooperative_preemption_respects_dwell_and_switching_cost(self) -> None:
        clk = _FakeClock()
        sched = AdaptiveWorkloadScheduler(
            SchedulerConfig(
                max_batch_size=1,
                base_min_dwell_s=0.8,
                min_remaining_to_preempt_s=2.0,
            ),
            clock=clk,
        )
        sched.register_request(
            RequestCostInput("huge-cold", prompt_tokens=120000, uncached_tokens=120000, max_tokens=256, cache_tier="cold"),
            RequestMetadata(agent_id="ag-big", preemptible=True),
        )
        d0 = sched.select_next()
        self.assertEqual(d0.request_id, "huge-cold")

        # Urgent short request arrives immediately (before min_dwell_s)
        clk.advance(0.2)
        sched.register_request(
            RequestCostInput("urgent-short", prompt_tokens=200, uncached_tokens=200, max_tokens=64, cache_tier="cold"),
            RequestMetadata(agent_id="ag-fast", latency_sensitive=True),
        )
        d_early = sched.select_next()
        self.assertEqual(d_early.action, "none")
        self.assertEqual(d_early.reason, "preemption_guarded")

        # After dwell passes, cooperative yield triggers cleanly at chunk boundary
        clk.advance(1.5)
        sched.update_progress("huge-cold", prompt_tokens_processed=4096, decoded_tokens=0)
        d_yield = sched.select_next()
        self.assertEqual(d_yield.action, "preempt_and_admit")
        self.assertEqual(d_yield.request_id, "urgent-short")
        self.assertEqual(d_yield.preempt_victim_id, "huge-cold")

        # Complete urgent-short -> huge-cold resumes with suspended->active transition
        clk.advance(0.4)
        sched.update_progress("urgent-short", prompt_tokens_processed=200, decoded_tokens=1)
        sched.complete_request("urgent-short", actual_output_tokens=32, actual_prefill_s=0.06, actual_decode_s=0.2)

        d_resume = sched.select_next()
        self.assertEqual(d_resume.action, "admit")
        self.assertEqual(d_resume.request_id, "huge-cold")
        tel = sched.telemetry_snapshot()
        self.assertEqual(tel["schema_version"], TELEMETRY_SCHEMA_VERSION)
        self.assertEqual(tel["switching_costs"]["preemptions_total"], 1)
        self.assertEqual(tel["chunked_prefill"]["yields_total"], 1)
        self.assertEqual(tel["chunked_prefill"]["resumptions_total"], 1)
        self.assertEqual(tel["ttft_ms"]["count"], 1)

    def test_memory_pressure_defers_cold_heavy_but_allows_vram_hot(self) -> None:
        clk = _FakeClock()
        sched = AdaptiveWorkloadScheduler(
            SchedulerConfig(max_batch_size=3, fast_lane_reserved_slots=1, memory_pressure_defer_threshold=0.80),
            clock=clk,
        )
        sched.register_request(RequestCostInput("active-1", 4000, 200, 128, cache_tier="vram_hot"))
        sched.select_next(memory_pressure=0.2)

        sched.register_request(RequestCostInput("cold-heavy", 60000, 60000, 256, cache_tier="cold"))
        d_defer = sched.select_next(memory_pressure=0.92)
        self.assertEqual(d_defer.action, "defer")

        sched.register_request(RequestCostInput("hot-turn", 8000, 100, 128, cache_tier="vram_hot"))
        d_hot = sched.select_next(memory_pressure=0.92)
        self.assertEqual(d_hot.action, "admit")
        self.assertEqual(d_hot.request_id, "hot-turn")

    def test_cancellation_releases_all_state_cleanly(self) -> None:
        clk = _FakeClock()
        sched = AdaptiveWorkloadScheduler(SchedulerConfig(max_batch_size=2), clock=clk)
        sched.register_request(RequestCostInput("q1", 1000, 1000, 64))
        sched.register_request(RequestCostInput("q2", 1000, 1000, 64))
        sched.select_next()
        self.assertTrue(sched.cancel_request("q1"))
        self.assertTrue(sched.cancel_request("q2"))
        self.assertFalse(sched.cancel_request("q2"))
        tel = sched.telemetry_snapshot()
        self.assertEqual(tel["agents"]["active_requests"], 0)
        self.assertEqual(tel["agents"]["queued_requests"], 0)
        self.assertEqual(tel["agents"]["suspended_requests"], 0)


if __name__ == "__main__":
    unittest.main()
