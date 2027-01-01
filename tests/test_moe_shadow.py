#!/usr/bin/env python3
"""CPU-only unit tests for exl3_rdna4.moe_shadow passive MoE predictor."""
import json
from pathlib import Path
import tempfile
import time
import unittest

import numpy as np
from exl3_rdna4.moe_shadow import MoEShadowPredictor, _classify_workload


class MoEShadowPredictorTests(unittest.TestCase):
    def test_zero_lookahead_leakage_and_prediction_scoring(self):
        pred = MoEShadowPredictor(
            state_path=None,
            budgets_gib=(4.0,),
            num_layers=2,
            num_experts=16,
            predict_k=4,
            start_worker=False,
        )
        # Cold start: no prior observations -> empty prediction.
        self.assertEqual(pred.predict_layer("L0"), [])

        # Step 0: observe [1, 2, 3, 4]. Must score 0 hits (zero lookahead).
        pred.process_batch_sync([{"layer": "L0", "phase": "decode", "experts": [[1, 2, 3, 4]]}])
        s0 = pred.summary()["workloads"]["decode"]
        self.assertEqual(s0["dispatches"], 1)
        self.assertEqual(s0["prediction_hits"], 0)
        self.assertEqual(s0["unexpected_activations"], 4)
        self.assertEqual(s0["cold_activations"], 4)

        # Before step 1: predictor now knows [1, 2, 3, 4].
        self.assertEqual(set(pred.predict_layer("L0")), {1, 2, 3, 4})

        # Step 1: observe [1, 2, 5, 6] -> 2 hits, 2 misses, 2 cold.
        pred.process_batch_sync([{"layer": "L0", "phase": "decode", "experts": [[1, 2, 5, 6]]}])
        s1 = pred.summary()["workloads"]["decode"]
        self.assertEqual(s1["dispatches"], 2)
        self.assertEqual(s1["prediction_hits"], 2)
        self.assertEqual(s1["prediction_misses"], 6)
        self.assertEqual(s1["cold_activations"], 6)
        self.assertIsNotNone(s1["precision"])
        self.assertIsNotNone(s1["recall"])

    def test_reuse_histogram_coactivation_and_bounded_ram(self):
        pred = MoEShadowPredictor(
            state_path=None,
            budgets_gib=(4.0,),
            num_layers=40,
            num_experts=256,
            max_coact_per_expert=8,
            max_trans_per_expert=8,
            start_worker=False,
        )
        # Step 0: L0 and L1
        pred.process_batch_sync(
            [
                {"layer": "L0", "phase": "decode", "experts": [[0, 1, 2, 3, 4, 5, 6, 7]]},
                {"layer": "L1", "phase": "decode", "experts": [[10, 11, 12, 13, 14, 15, 16, 17]]},
            ]
        )
        # Step 1: L0 repeats [0, 1] (delta=1 -> bucket 0), L1 repeats [10, 11]
        pred.process_batch_sync(
            [
                {"layer": "L0", "phase": "decode", "experts": [[0, 1, 20, 21, 22, 23, 24, 25]]},
                {"layer": "L1", "phase": "decode", "experts": [[10, 11, 30, 31, 32, 33, 34, 35]]},
            ]
        )
        # Push many distinct experts to verify co-activation and transition tables stay bounded.
        for step in range(40):
            base = (step * 5) % 240
            pred.process_batch_sync(
                [
                    {"layer": "L0", "phase": "decode", "experts": [list(range(base, base + 8))]},
                    {"layer": "L1", "phase": "decode", "experts": [list(range(base + 1, base + 9))]},
                ]
            )
        summary = pred.summary()
        self.assertGreater(sum(summary["reuse_histogram"]["counts_overall"]), 0)
        self.assertLess(summary["overhead"]["estimated_ram_mib"], 16.0)
        # Co-activation & transition caps respected (<= 2 * cap due to slack).
        for tbl in pred.coact[0]:
            self.assertLessEqual(len(tbl), 16)
        for tbl in pred.trans[0]:
            self.assertLessEqual(len(tbl), 16)

    def test_workload_separation(self):
        pred = MoEShadowPredictor(
            state_path=None,
            budgets_gib=(4.0,),
            num_layers=2,
            num_experts=16,
            start_worker=False,
        )
        pred.process_batch_sync(
            [{"layer": "L0", "phase": "prefill", "experts": [[1, 2], [3, 4]]}],
            active_requests=1,
            is_speculative=False,
        )
        pred.process_batch_sync(
            [{"layer": "L0", "phase": "decode", "experts": [[1, 2]]}],
            active_requests=1,
            is_speculative=False,
        )
        pred.process_batch_sync(
            [{"layer": "L0", "phase": "decode", "experts": [[1, 2], [3, 4]]}],
            active_requests=1,
            is_speculative=True,
        )
        pred.process_batch_sync(
            [{"layer": "L0", "phase": "decode", "experts": [[5, 6], [7, 8]]}],
            active_requests=2,
            is_speculative=False,
        )
        w = pred.summary()["workloads"]
        self.assertEqual(w["prefill"]["dispatches"], 1)
        self.assertEqual(w["decode"]["dispatches"], 1)
        self.assertEqual(w["speculative"]["dispatches"], 1)
        self.assertEqual(w["concurrent"]["dispatches"], 1)
        self.assertEqual(w["overall"]["dispatches"], 4)

    def test_workload_classifier_chunked_prefill_and_rows(self):
        # Chunked prefill in ExLlamaV3 runs with phase="decode" and rows=256..2048.
        self.assertEqual(_classify_workload("decode", 256, 1, False), "prefill")
        self.assertEqual(_classify_workload("decode", 2048, 4, True), "prefill")
        self.assertEqual(_classify_workload("prefill", 1, 4, False), "prefill")
        self.assertEqual(_classify_workload("decode", 4, 1, False), "speculative")
        self.assertEqual(_classify_workload("decode", 1, 1, True), "speculative")
        self.assertEqual(_classify_workload("decode", 1, 1, False), "decode")
        self.assertEqual(_classify_workload("decode", 8, 4, False), "concurrent")
        self.assertEqual(_classify_workload("decode", 256, 1, False, "decode"), "decode")

    def test_subprocess_and_thread_modes_with_numpy_batches(self):
        for use_sub in (True, False):
            with tempfile.TemporaryDirectory() as tmp:
                state_path = Path(tmp) / "state.json.gz"
                pred = MoEShadowPredictor(
                    state_path=state_path,
                    budgets_gib=(4.0,),
                    num_layers=4,
                    num_experts=256,
                    use_subprocess=use_sub,
                    flush_every_steps=100,
                )
                try:
                    # 1. Chunked prefill batch (phase="decode", rows=256)
                    prefill_arr = np.arange(256 * 8, dtype=np.int64).reshape(256, 8) % 256
                    self.assertTrue(
                        pred.submit_batch(
                            [{"layer": f"L{i}", "phase": "decode", "experts": prefill_arr} for i in range(4)],
                            active_requests=1,
                            is_speculative=False,
                        )
                    )
                    # 2. Decode batch (rows=1)
                    dec_arr = np.array([[1, 2, 3, 4, 5, 6, 7, 8]], dtype=np.int64)
                    self.assertTrue(
                        pred.submit_batch(
                            [{"layer": f"L{i}", "phase": "decode", "experts": dec_arr} for i in range(4)],
                            active_requests=1,
                            is_speculative=False,
                        )
                    )
                    # 3. Speculative batch (rows=4)
                    spec_arr = np.array([[1, 2, 3, 4, 5, 6, 7, 8]] * 4, dtype=np.int64)
                    self.assertTrue(
                        pred.submit_batch(
                            [{"layer": f"L{i}", "phase": "decode", "experts": spec_arr} for i in range(4)],
                            active_requests=1,
                            is_speculative=True,
                        )
                    )
                    self.assertTrue(pred.wait_idle(timeout=5.0))
                    self.assertEqual(pred.total_dispatches, 12)
                    s = pred.summary()
                    self.assertEqual(s["overhead"]["subprocess_mode"], use_sub)
                    self.assertEqual(s["workloads"]["prefill"]["dispatches"], 4)
                    self.assertEqual(s["workloads"]["decode"]["dispatches"], 4)
                    self.assertEqual(s["workloads"]["speculative"]["dispatches"], 4)
                    self.assertEqual(set(pred.predict_layer("L0", top_k=8)), {1, 2, 3, 4, 5, 6, 7, 8})
                    self.assertTrue(pred.flush(force=True))
                    self.assertTrue(state_path.exists())
                finally:
                    pred.stop()
                # Final summary remains available after stop()
                s_final = pred.summary()
                self.assertEqual(s_final["total_dispatches"], 12)

                # Reload compressed .json.gz in a new predictor
                pred2 = MoEShadowPredictor(
                    state_path=state_path,
                    budgets_gib=(4.0,),
                    num_layers=4,
                    num_experts=256,
                    use_subprocess=use_sub,
                )
                try:
                    s2 = pred2.summary()
                    self.assertEqual(s2["sessions_count"], 2)
                    self.assertEqual(s2["total_dispatches"], 12)
                    self.assertEqual(pred2.total_dispatches, 12)
                finally:
                    pred2.stop()

    def test_compact_persistence_size_under_budget(self):
        with tempfile.TemporaryDirectory() as tmp:
            gz_path = Path(tmp) / "compact-state.json.gz"
            json_path = Path(tmp) / "compact-state.json"

            pred = MoEShadowPredictor(
                state_path=gz_path,
                budgets_gib=(4.0,),
                num_layers=40,
                num_experts=256,
                start_worker=False,
            )
            # Populate 40 layers with 256 experts and dense coact/trans up to cap.
            for step in range(40):
                base = (step * 7) % 248
                exps = list(range(base, base + 8))
                batch = [{"layer": f"L{l}", "phase": "decode", "experts": [exps]} for l in range(40)]
                pred.process_batch_sync(batch)

            self.assertTrue(pred.flush(force=True))
            gz_size = gz_path.stat().st_size
            self.assertLess(gz_size, 300 * 1024)

            pred.state_path = json_path
            self.assertTrue(pred.flush(force=True))
            json_size = json_path.stat().st_size
            self.assertLess(json_size, 2500 * 1024)
            self.assertLess(gz_size * 3, json_size)
            raw_text = json_path.read_text(encoding="utf-8")
            self.assertNotIn("prompt", raw_text)
            self.assertNotIn("messages", raw_text)
            self.assertNotIn("tokens", raw_text)

    def test_budget_simulators_and_pcie_latency(self):
        # Small expert size so tiny budgets still hold a few experts for testing.
        pred = MoEShadowPredictor(
            state_path=None,
            budgets_gib=(0.00001, 0.00004),  # ~10 KiB and ~40 KiB
            pcie_gbps=20.0,
            expert_size_bytes=1024,
            num_layers=2,
            num_experts=32,
            predict_k=4,
            prefetch_m=2,
            pin_refresh_steps=5,
            start_worker=False,
        )
        for step in range(30):
            experts = [0, 1, 2, 3] if step % 2 == 0 else [0, 1, 4, 5]
            pred.process_batch_sync(
                [
                    {"layer": "L0", "phase": "decode", "experts": [experts]},
                    {"layer": "L1", "phase": "decode", "experts": [experts]},
                ]
            )
        sims = pred.summary()["simulators"]
        self.assertEqual(sims["pcie_gbps"], 20.0)
        self.assertEqual(len(sims["budgets"]), 2)
        for b in sims["budgets"]:
            for pol_name in ("static_freq", "lru", "adaptive_predictive"):
                pol = b["policies"][pol_name]
                self.assertGreater(pol["hits"] + pol["misses"], 0)
                self.assertGreaterEqual(pol["stall_transfer_ms"], 0.0)
                self.assertGreaterEqual(pol["total_transfer_mib"], pol["miss_mib"])

    def test_bounded_queue_nonblocking_drop(self):
        # Worker not started -> queue fills immediately at maxsize=2.
        pred = MoEShadowPredictor(
            state_path=None,
            budgets_gib=(4.0,),
            queue_maxsize=2,
            start_worker=False,
        )
        rec = [{"layer": "L0", "phase": "decode", "experts": [[1, 2, 3]]}]
        self.assertTrue(pred.submit_batch(rec))
        self.assertTrue(pred.submit_batch(rec))
        t0 = time.perf_counter()
        self.assertFalse(pred.submit_batch(rec))
        dt_ms = (time.perf_counter() - t0) * 1e3
        self.assertLess(dt_ms, 50.0)
        self.assertEqual(pred.summary()["queue"]["dropped_batches"], 1)

    def test_incremental_persistence_atomic_and_privacy(self):
        with tempfile.TemporaryDirectory() as tmp:
            state_path = Path(tmp) / "shadow-state.json"

            # Session 1: batched flush only after threshold or stop().
            p1 = MoEShadowPredictor(
                state_path=state_path,
                budgets_gib=(4.0,),
                num_layers=2,
                num_experts=16,
                flush_every_steps=100,
                flush_interval_sec=3600.0,
            )
            p1.submit_batch([{"layer": "L0", "phase": "decode", "experts": [[2, 5, 9]]}])
            self.assertTrue(p1.wait_idle(timeout=2.0))
            # Should not have written to disk yet (batched).
            self.assertEqual(p1.disk_writes_count, 0)
            p1.stop()
            self.assertEqual(p1.disk_writes_count, 1)
            self.assertGreater(p1.disk_bytes_written, 0)
            self.assertTrue(state_path.exists())
            # No leftover temp files.
            self.assertEqual([p.name for p in Path(tmp).iterdir()], ["shadow-state.json"])

            raw_text = state_path.read_text(encoding="utf-8")
            self.assertNotIn("prompt", raw_text)
            self.assertNotIn("messages", raw_text)
            self.assertNotIn("tokens", raw_text)

            # Session 2: reloads and increments sessions_count.
            p2 = MoEShadowPredictor(
                state_path=state_path,
                budgets_gib=(4.0,),
                num_layers=2,
                num_experts=16,
            )
            try:
                s2 = p2.summary()
                self.assertEqual(s2["sessions_count"], 2)
                self.assertEqual(s2["total_dispatches"], 1)
                self.assertEqual(set(p2.predict_layer("L0", top_k=3)), {2, 5, 9})
            finally:
                p2.stop()


if __name__ == "__main__":
    unittest.main()
