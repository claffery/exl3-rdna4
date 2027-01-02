#!/usr/bin/env python3
"""Unit tests for decode speculative MoE prefetch, online re-pinning, and Patch 0014."""
from __future__ import annotations

import gzip
import json
from pathlib import Path
import re
import shutil
import subprocess
import tempfile
import unittest

import numpy as np

from exl3_rdna4.decode_prefetch import (
    OnlineRepinPlanner,
    TransitionTableBuilder,
)
from exl3_rdna4.moe_sim import simulate_adaptive

REPO_ROOT = Path(__file__).resolve().parents[1]
PATCH_DIR = REPO_ROOT / "patches"


class TransitionTableBuilderTests(unittest.TestCase):
    def test_from_shadow_state_json_and_gz(self) -> None:
        state = {
            "version": 1,
            "layers": [
                {
                    "name": "L0",
                    "trans": {
                        "0": {"3": 0.6, "1": 0.3, "7": 0.09, "9": 0.01},
                        "2": {"5": 1.0},
                    },
                },
                {
                    "name": "L1",
                    "trans": {
                        "3": {"4": 0.8, "6": 0.2},
                    },
                },
            ],
        }
        builder = TransitionTableBuilder(num_layers=2, num_experts=16, trans_k=4, min_prob=0.05)

        with tempfile.TemporaryDirectory() as tmp:
            p_json = Path(tmp) / "state.json"
            p_json.write_text(json.dumps(state), encoding="utf-8")
            p_gz = Path(tmp) / "state.json.gz"
            p_gz.write_bytes(gzip.compress(json.dumps(state).encode("utf-8")))

            tbl_json = builder.from_shadow_state(p_json, layer_names=["L0", "L1"])
            tbl_gz = builder.from_shadow_state(p_gz, layer_names=["L0", "L1"])

        self.assertEqual(tbl_json.shape, (2, 16, 4))
        self.assertEqual(tbl_json.dtype, np.int16)
        np.testing.assert_array_equal(tbl_json, tbl_gz)

        # Expert 0 in L0: top transitions are 3 (0.6), 1 (0.3), 7 (0.09); 9 (0.01) filtered out.
        self.assertEqual(tbl_json[0, 0].tolist(), [3, 1, 7, -1])
        self.assertEqual(tbl_json[0, 2].tolist(), [5, -1, -1, -1])
        self.assertEqual(tbl_json[1, 3].tolist(), [4, 6, -1, -1])

        st = TransitionTableBuilder.stats(tbl_json)
        self.assertEqual(st["filled_entries"], 6)
        self.assertEqual(st["total_entries"], 128)
        self.assertGreater(st["unique_targets"], 0)

    def test_from_trace_builds_cross_layer_transitions(self) -> None:
        events = [
            {"layer": "L0", "phase": "decode", "request": 1, "position": 0, "experts": [[0, 1]]},
            {"layer": "L1", "phase": "decode", "request": 1, "position": 0, "experts": [[4, 5]]},
            {"layer": "L0", "phase": "decode", "request": 1, "position": 1, "experts": [[0, 1]]},
            {"layer": "L1", "phase": "decode", "request": 1, "position": 1, "experts": [[4, 6]]},
        ]
        builder = TransitionTableBuilder(num_layers=2, num_experts=8, trans_k=2, min_prob=0.1)
        tbl = builder.from_trace(events, layer_names=["L0", "L1"])
        # Expert 4 seen twice after 0; experts 5 and 6 tied once each -> tie broken by lower ID (5).
        self.assertEqual(tbl[0, 0].tolist(), [4, 5])
        self.assertEqual(tbl[0, 1].tolist(), [4, 5])
        self.assertEqual(tbl[1, 4].tolist(), [-1, -1])

    def test_from_matrix_and_validation(self) -> None:
        counts = np.zeros((2, 4, 4), dtype=np.float32)
        counts[0, 1, 2] = 10.0
        counts[0, 1, 3] = 5.0
        counts[0, 1, 0] = 0.2
        builder = TransitionTableBuilder(num_layers=2, num_experts=4, trans_k=3, min_prob=0.1)
        tbl = builder.from_matrix(counts)
        self.assertEqual(tbl[0, 1].tolist(), [2, 3, -1])
        with self.assertRaises(ValueError):
            TransitionTableBuilder(num_layers=0, num_experts=4)
        with self.assertRaises(ValueError):
            TransitionTableBuilder(num_layers=2, num_experts=4, trans_k=32)


class OnlineRepinPlannerTests(unittest.TestCase):
    def test_zero_swap_stability_when_below_hysteresis(self) -> None:
        planner = OnlineRepinPlanner(
            num_layers=2,
            num_experts=8,
            min_promotion_ratio=1.5,
            min_hot_hits=2.0,
            cooldown_steps=3,
            max_swaps_per_epoch=4,
        )
        pinned = np.zeros((2, 8), dtype=bool)
        pinned[:, :4] = True
        hits = np.zeros((2, 8), dtype=np.float64)
        hits[:, :4] = 10.0
        hits[:, 4:] = 14.0  # 1.4x < 1.5x hysteresis threshold -> zero swaps!

        swaps = planner.plan(hits, pinned)
        self.assertEqual(swaps, [])

    def test_domain_shift_adaptation_and_cooldown(self) -> None:
        planner = OnlineRepinPlanner(
            num_layers=2,
            num_experts=8,
            min_promotion_ratio=1.5,
            min_hot_hits=2.0,
            cooldown_steps=3,
            max_swaps_per_epoch=2,
            max_swaps_per_layer=2,
        )
        pinned = np.zeros((2, 8), dtype=bool)
        pinned[:, :4] = True
        hits = np.zeros((2, 8), dtype=np.float64)
        # Domain shift: pinned experts 0,1 go cold; offloaded experts 6,7 surge hot.
        hits[0, :4] = [1.0, 2.0, 10.0, 10.0]
        hits[0, 6] = 25.0
        hits[0, 7] = 20.0
        hits[1, :4] = [3.0, 3.0, 10.0, 10.0]
        hits[1, 5] = 18.0

        swaps = planner.plan(hits, pinned)
        # Global swap cap of 2 picks largest deltas in layer 0: (0,0,6) and (0,1,7).
        self.assertEqual(len(swaps), 2)
        self.assertEqual(swaps, [(0, 0, 6), (0, 1, 7)])

        updated_mask = OnlineRepinPlanner.apply_swaps_to_mask(swaps, pinned)
        self.assertFalse(updated_mask[0, 0])
        self.assertFalse(updated_mask[0, 1])
        self.assertTrue(updated_mask[0, 6])
        self.assertTrue(updated_mask[0, 7])

        # Immediate reverse spike must be blocked by cooldown for experts 0,1,6,7.
        rev_hits = np.zeros((2, 8), dtype=np.float64)
        rev_hits[0, 0] = 30.0
        rev_hits[0, 1] = 30.0
        rev_hits[0, 6] = 1.0
        rev_hits[0, 7] = 1.0
        swaps_epoch2 = planner.plan(rev_hits, updated_mask)
        self.assertEqual(swaps_epoch2, [])

        # Epoch 3 still in cooldown (3 - 1 = 2 < 3).
        self.assertEqual(planner.plan(rev_hits, updated_mask), [])
        # Epoch 4 exits cooldown (4 - 1 = 3 >= 3) -> reverse swaps allowed again.
        swaps_epoch4 = planner.plan(rev_hits, updated_mask)
        self.assertEqual(len(swaps_epoch4), 2)


class OnlineRepinSimulationTests(unittest.TestCase):
    def test_online_repin_prefetch_beats_static_pin_under_domain_shift(self) -> None:
        num_layers = 4
        num_experts = 32
        expert_size = 1000
        layer_names = [f"L{i}" for i in range(num_layers)]
        expert_bytes = {l: [expert_size] * num_experts for l in layer_names}
        events = []

        # Coding phase (train): experts [0..7]
        for step in range(80):
            for l_idx, lname in enumerate(layer_names):
                base = (step % 2) * 2
                routed = [(base + j) % 8 for j in range(4)]
                events.append(
                    {
                        "layer": lname,
                        "phase": "decode",
                        "request": 1,
                        "position": step,
                        "timestamp_ns": step * 1000,
                        "experts": [routed],
                    }
                )

        # Prose/math phase (eval): abrupt shift to experts [16..27]
        for step in range(80, 160):
            for l_idx, lname in enumerate(layer_names):
                base = 16 + ((step % 2) * 4 + l_idx * 2) % 8
                routed = [base + j for j in range(4)]
                events.append(
                    {
                        "layer": lname,
                        "phase": "decode",
                        "request": 1,
                        "position": step,
                        "timestamp_ns": step * 1000,
                        "experts": [routed],
                    }
                )

        # Budget = 25% of total experts (32 slots across 4 layers).
        total_bytes = num_layers * num_experts * expert_size
        budget = total_bytes // 4
        report = simulate_adaptive(
            events,
            expert_bytes,
            [budget],
            bandwidth_gbps=14.35,
            train_fraction=0.5,
            pin_fraction=0.75,
            prefetch_k=4,
            layer_compute_us=10.0,
        )
        by_pol = {r["policy"]: r for r in report["results"]}
        static_pin = by_pol["frequency-pinned"]
        online = by_pol["online-repin-prefetch"]

        self.assertGreater(online["dispatch_expert_hit_rate"], static_pin["dispatch_expert_hit_rate"])
        self.assertLess(online["stall_miss_bytes"], static_pin["stall_miss_bytes"])
        self.assertGreater(online["repin_swaps"], 0)
        self.assertLessEqual(online["peak_resident_bytes"], budget)


class Patch0014ApplyCheckTests(unittest.TestCase):
    def test_patch_0014_applies_cleanly_on_post_0013_files(self) -> None:
        target_files = {
            "exllamav3/exllamav3_ext/libtorch/moe_residency.h",
            "exllamav3/exllamav3_ext/libtorch/moe_residency.cu",
            "exllamav3/exllamav3_ext/libtorch/moe_residency_bc.h",
        }

        def extract_diffs(patch_path: Path) -> str:
            text = patch_path.read_text(encoding="utf-8")
            chunks = re.split(r"(?=^diff --git )", text, flags=re.M)
            kept = []
            for ch in chunks:
                if not ch.startswith("diff --git "):
                    continue
                m = re.match(r"diff --git a/(\S+) b/(\S+)", ch)
                if m and m.group(2) in target_files:
                    kept.append(ch)
            return "".join(kept)

        with tempfile.TemporaryDirectory() as tmp:
            base = Path(tmp)
            (base / "exllamav3/exllamav3_ext/libtorch").mkdir(parents=True)
            subprocess.run(["git", "init", "-q"], cwd=base, check=True)
            for pname in (
                "0011-rocm-zero-sync-gpu-moe-residency.patch",
                "0012-rocm-moe-split-hit-miss-overlap.patch",
                "0013-rocm-moe-prefill-layer-ahead-prefetch.patch",
            ):
                filtered = extract_diffs(PATCH_DIR / pname)
                self.assertTrue(filtered, f"No diffs extracted from {pname}")
                res = subprocess.run(
                    ["git", "apply", "-"],
                    input=filtered,
                    text=True,
                    cwd=base,
                    capture_output=True,
                )
                self.assertEqual(res.returncode, 0, f"Failed applying {pname}: {res.stderr}")

            p0014 = PATCH_DIR / "0014-rocm-decode-spec-prefetch-and-repin.patch"
            self.assertTrue(p0014.is_file())
            chk = subprocess.run(
                ["git", "apply", "--check", str(p0014)],
                cwd=base,
                text=True,
                capture_output=True,
            )
            self.assertEqual(chk.returncode, 0, f"Patch 0014 apply --check failed: {chk.stderr}")

            # Ensure applying 0014 actually succeeds and adds expected symbols.
            app = subprocess.run(
                ["git", "apply", str(p0014)],
                cwd=base,
                text=True,
                capture_output=True,
            )
            self.assertEqual(app.returncode, 0, f"Patch 0014 apply failed: {app.stderr}")
            cu_text = (base / "exllamav3/exllamav3_ext/libtorch/moe_residency.cu").read_text(encoding="utf-8")
            self.assertIn("moe_gpu_decode_spec_prefetch_kernel", cu_text)
            self.assertIn("snapshot_and_decay_expert_hits", cu_text)
            self.assertIn("set_decode_transition_table", cu_text)
            self.assertIn("EXL3_MOE_DECODE_SPEC_PREFETCH", cu_text)
            self.assertIn("EXL3_MOE_ONLINE_FREQ", cu_text)


if __name__ == "__main__":
    unittest.main()
