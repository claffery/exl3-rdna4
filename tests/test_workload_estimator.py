"""CPU-only unit tests for WorkloadCostEstimator."""

from __future__ import annotations

import unittest

from exl3_rdna4.workload_estimator import (
    EstimatorConfig,
    RequestCostInput,
    WorkloadCostEstimator,
    infer_workload_bucket,
)


class _FakeClock:
    def __init__(self, t: float = 100.0) -> None:
        self.t = t

    def __call__(self) -> float:
        return self.t

    def advance(self, dt: float) -> float:
        self.t += dt
        return self.t


class WorkloadCostEstimatorTests(unittest.TestCase):
    def test_cache_tier_ordering_and_restore_costs(self) -> None:
        clk = _FakeClock()
        est = WorkloadCostEstimator(clock=clk)
        vram = est.estimate(
            RequestCostInput(
                request_id=1,
                prompt_tokens=30000,
                uncached_tokens=200,
                max_tokens=512,
                cache_tier="vram_hot",
            )
        )
        ram = est.estimate(
            RequestCostInput(
                request_id=2,
                prompt_tokens=30000,
                uncached_tokens=200,
                max_tokens=512,
                cache_tier="ram_warm",
            )
        )
        cold = est.estimate(
            RequestCostInput(
                request_id=3,
                prompt_tokens=30000,
                uncached_tokens=30000,
                max_tokens=512,
                cache_tier="cold",
            )
        )
        self.assertLess(vram.restore_total_s, ram.restore_total_s)
        self.assertLess(ram.total_cost_s, cold.total_cost_s)
        # RAM restore for ~30K tokens should be ~30-35ms (0.025-0.06s)
        self.assertGreater(ram.restore_total_s, 0.02)
        self.assertLess(ram.restore_total_s, 0.08)
        # Cold 30K prefill at ~3600 tok/s should be > 8s
        self.assertGreater(cold.prefill_cost_s, 8.0)

    def test_max_tokens_is_upper_bound_not_default_assumption(self) -> None:
        est = WorkloadCostEstimator(clock=_FakeClock())
        e = est.estimate(
            RequestCostInput(
                request_id="r1",
                prompt_tokens=512,
                uncached_tokens=512,
                max_tokens=8192,
                cache_tier="cold",
                has_tools=True,
            )
        )
        # Tool call prior should be far below max_tokens=8192
        self.assertLess(e.expected_output_tokens, 500.0)
        self.assertLessEqual(e.expected_output_tokens, 8192.0)

        # Tiny max_tokens clamps prediction tightly
        e_small = est.estimate(
            RequestCostInput(
                request_id="r2",
                prompt_tokens=512,
                uncached_tokens=512,
                max_tokens=32,
                cache_tier="cold",
                expected_output_tokens=500,
            )
        )
        self.assertLessEqual(e_small.expected_output_tokens, 32.0)

    def test_learns_per_agent_output_length_and_increases_confidence(self) -> None:
        clk = _FakeClock()
        est = WorkloadCostEstimator(clock=clk)
        base_req = RequestCostInput(
            request_id=0,
            prompt_tokens=4000,
            uncached_tokens=200,
            max_tokens=4096,
            cache_tier="vram_hot",
            agent_id="agent-brief",
        )
        e0 = est.estimate(base_req)
        for i in range(10):
            clk.advance(1.0)
            est.record_completion(
                e0,
                actual_uncached_tokens=200,
                actual_cached_tokens=3800,
                actual_output_tokens=48,
                actual_prefill_s=0.06,
                actual_decode_s=0.28,
                agent_id="agent-brief",
            )
        e1 = est.estimate(base_req)
        self.assertLess(e1.expected_output_tokens, e0.expected_output_tokens)
        self.assertLess(abs(e1.expected_output_tokens - 48.0), 40.0)
        self.assertGreater(e1.confidence, e0.confidence)

    def test_batch_spec_moe_and_pressure_affect_cost(self) -> None:
        est = WorkloadCostEstimator(clock=_FakeClock())
        fast = est.estimate(
            RequestCostInput(
                request_id="fast",
                prompt_tokens=4096,
                uncached_tokens=512,
                max_tokens=512,
                cache_tier="vram_hot",
                active_batch_size=1,
                spec_accept_rate=0.85,
                moe_hit_rate=1.0,
                memory_pressure=0.1,
            )
        )
        slow = est.estimate(
            RequestCostInput(
                request_id="slow",
                prompt_tokens=4096,
                uncached_tokens=512,
                max_tokens=512,
                cache_tier="vram_hot",
                active_batch_size=6,
                spec_accept_rate=0.10,
                moe_hit_rate=0.75,
                memory_pressure=0.9,
            )
        )
        self.assertGreater(slow.decode_cost_s, fast.decode_cost_s * 3.0)
        self.assertGreater(slow.prefill_cost_s, fast.prefill_cost_s)

    def test_update_progress_decreases_and_extends_gracefully(self) -> None:
        clk = _FakeClock()
        est = WorkloadCostEstimator(clock=clk)
        e = est.estimate(
            RequestCostInput(
                request_id="p1",
                prompt_tokens=10000,
                uncached_tokens=10000,
                max_tokens=512,
                cache_tier="cold",
                expected_output_tokens=100,
            )
        )
        initial_rem = e.remaining_work_s
        clk.advance(1.5)
        est.update_progress(e, prompt_tokens_processed=6000, decoded_tokens=0)
        self.assertEqual(e.remaining_prefill_tokens, 4000)
        self.assertLess(e.remaining_work_s, initial_rem)

        # Finish prefill and exceed initial expected_output_tokens
        clk.advance(2.0)
        est.update_progress(e, prompt_tokens_processed=10000, decoded_tokens=150)
        self.assertEqual(e.remaining_prefill_tokens, 0)
        self.assertGreater(e.expected_output_tokens, 150.0)
        self.assertLessEqual(e.expected_output_tokens, 512.0)
        self.assertGreater(e.remaining_output_tokens, 0.0)

        # Reach max_tokens -> 0 remaining work
        est.update_progress(e, prompt_tokens_processed=10000, decoded_tokens=512)
        self.assertEqual(e.remaining_output_tokens, 0.0)
        self.assertEqual(e.remaining_work_s, 0.0)

    def test_self_tuning_throughput_and_error_telemetry(self) -> None:
        clk = _FakeClock()
        est = WorkloadCostEstimator(
            EstimatorConfig(initial_prefill_tps=2000.0, initial_decode_tps_single=100.0),
            clock=clk,
        )
        for i in range(6):
            req = RequestCostInput(
                request_id=i,
                prompt_tokens=8192,
                uncached_tokens=8192,
                max_tokens=512,
                cache_tier="cold",
            )
            ce = est.estimate(req)
            est.record_completion(
                ce,
                actual_uncached_tokens=8192,
                actual_cached_tokens=0,
                actual_output_tokens=128,
                actual_prefill_s=2.0,   # ~4096 tok/s
                actual_decode_s=0.64,   # ~200 tok/s
                actual_kv_ram_restore_s=0.0,
                actual_gdn_unstash_s=0.005,
                agent_id=f"ag-{i}",
            )
        tel = est.telemetry_snapshot()
        self.assertGreater(tel["prefill_tps_ewma"], 3000.0)
        self.assertGreater(tel["decode_tps_single_ewma"], 150.0)
        self.assertEqual(tel["predicted_vs_actual"]["samples"], 6)
        self.assertGreaterEqual(tel["predicted_vs_actual"]["mae_s"], 0.0)
        self.assertIn("default", tel["workload_buckets"])

    def test_infer_workload_bucket_deterministic(self) -> None:
        self.assertEqual(
            infer_workload_bucket(
                RequestCostInput("a", 1000, 200, 256, has_tools=True)
            ),
            "tool_call",
        )
        self.assertEqual(
            infer_workload_bucket(
                RequestCostInput("b", 500, 500, 128, latency_sensitive=True)
            ),
            "short_interactive",
        )
        self.assertEqual(
            infer_workload_bucket(
                RequestCostInput("c", 32000, 32000, 512)
            ),
            "long_context_qa",
        )


if __name__ == "__main__":
    unittest.main()
