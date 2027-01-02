"""CPU-only verification tests for the 10-scenario discrete-event scheduler simulator."""

from __future__ import annotations

import importlib.util
from pathlib import Path
import unittest


_SIM_PATH = Path(__file__).resolve().parents[1] / "benchmarks" / "sim_adaptive_scheduler.py"
_SPEC = importlib.util.spec_from_file_location("sim_adaptive_scheduler", _SIM_PATH)
assert _SPEC is not None and _SPEC.loader is not None
_SIM = importlib.util.module_from_spec(_SPEC)
import sys as _sys
_sys.modules["sim_adaptive_scheduler"] = _SIM
_SPEC.loader.exec_module(_SIM)


class SchedulerSimulatorTests(unittest.TestCase):
    def test_deterministic_reproducibility(self) -> None:
        r1 = _SIM.run_benchmark_suite(seed=42)
        r2 = _SIM.run_benchmark_suite(seed=42)
        self.assertEqual(r1, r2)
        self.assertTrue(r1["simulated"])
        self.assertFalse(r1["hardware_measured"])

    def test_all_10_scenarios_and_acceptance_gates(self) -> None:
        res = _SIM.run_benchmark_suite(seed=42)
        self.assertEqual(len(res["scenarios"]), 10)
        gates = res["acceptance_gates"]
        self.assertTrue(
            gates["short_p95_5x_under_heavy_prefill_contention"]["pass"],
            f"Heavy prefill contention speedup gate failed: {gates['short_p95_5x_under_heavy_prefill_contention']}",
        )
        self.assertTrue(
            gates["uncontended_prefill_ge_95pct_baseline"]["pass"],
            f"Uncontended prefill gate failed: {gates['uncontended_prefill_ge_95pct_baseline']}",
        )
        self.assertTrue(
            gates["zero_large_request_starvation"]["pass"],
            f"Starvation gate failed: {gates['zero_large_request_starvation']}",
        )
        self.assertTrue(
            gates["zero_leaks_invalid_states_deadlocks_dep_violations"]["pass"],
            f"Invariant gate failed: {gates['zero_leaks_invalid_states_deadlocks_dep_violations']}",
        )
        self.assertTrue(res["all_gates_passed"])

        # Every individual scenario must report clean invariants
        for row in res["scenarios"]:
            inv = row["adaptive"]["invariants"]
            self.assertEqual(inv["leaked_resources"], 0, row["scenario"])
            self.assertEqual(inv["invalid_transitions"], 0, row["scenario"])
            self.assertFalse(inv["deadlock_detected"], row["scenario"])
            self.assertEqual(inv["dependency_violations"], 0, row["scenario"])


if __name__ == "__main__":
    unittest.main()
