import json
from pathlib import Path
import py_compile
import tempfile
import unittest

from exl3_rdna4.moe_sim import (
    generate_synthetic_trace,
    main as cli_main,
    simulate_adaptive,
)


def event(layer, phase, at, rows, req=1):
    return dict(layer=layer, phase=phase, request=req, position=at, timestamp_ns=at * 1000, experts=rows)


class AdaptiveSimTests(unittest.TestCase):
    def test_four_policies_and_budget_invariant(self):
        events, expert_bytes = generate_synthetic_trace(num_layers=3, num_experts=16, expert_size=100, steps=40)
        budgets = [0, 400, 1200, 4800]
        report = simulate_adaptive(
            events,
            expert_bytes,
            budgets,
            bandwidth_gbps=10.0,
            train_fraction=0.5,
            pin_fraction=0.75,
            prefetch_k=4,
            layer_compute_us=50.0,
        )
        self.assertEqual(len(report['results']), 5 * len(budgets))
        policies = {r['policy'] for r in report['results']}
        self.assertEqual(
            policies,
            {
                'lru',
                'frequency-pinned',
                'hybrid-pin-lru',
                'predictive-prefetch',
                'online-repin-prefetch',
            },
        )

        for row in report['results']:
            self.assertLessEqual(row['peak_resident_bytes'], row['budget_bytes'])
            self.assertEqual(
                row['hits'] + row['misses'],
                row['phases']['prefill']['hits']
                + row['phases']['prefill']['misses']
                + row['phases']['decode']['hits']
                + row['phases']['decode']['misses'],
            )
            self.assertEqual(
                row['miss_bytes'],
                row['phases']['prefill']['miss_bytes'] + row['phases']['decode']['miss_bytes'],
            )
            self.assertEqual(
                row['stall_miss_bytes'],
                row['phases']['prefill']['stall_miss_bytes'] + row['phases']['decode']['stall_miss_bytes'],
            )
            self.assertGreaterEqual(row['prefetch_issued'], row['prefetch_hits'])
            if row['prefetch_issued'] > 0:
                self.assertGreaterEqual(row['prefetch_useful_rate'], 0.0)
                self.assertLessEqual(row['prefetch_useful_rate'], 1.0)
            else:
                self.assertIsNone(row['prefetch_useful_rate'])

    def test_zero_mid_dispatch_hit_credit(self):
        # Duplicate expert 0 across two rows in same dispatch: must be 1 miss, 0 hits.
        events = [
            event('L0', 'prefill', 0, [[0], [0]]),
            event('L0', 'decode', 1, [[0], [0], [1]]),
        ]
        report = simulate_adaptive(events, {'L0': [60, 50]}, [0, 60], bandwidth_gbps=1.0)
        by_pol = {(r['budget_bytes'], r['policy']): r for r in report['results']}
        zero_lru = by_pol[(0, 'lru')]
        self.assertEqual(zero_lru['misses'], 2)
        self.assertEqual(zero_lru['hits'], 0)
        self.assertEqual(zero_lru['miss_bytes'], 110)
        self.assertEqual(zero_lru['oversize_misses'], 2)

    def test_split_never_slices_forward_pass(self):
        a0 = event('L0', 'prefill', 0, [[0]])
        a1 = event('L1', 'prefill', 0, [[0]])
        b0 = event('L0', 'decode', 1, [[0]])
        report = simulate_adaptive([a0, a1, b0], {'L0': [10], 'L1': [10]}, [20])
        self.assertEqual(report['train_dispatches'], 0)
        self.assertEqual(report['eval_dispatches'], 3)

    def test_hybrid_caches_burst_experts_better_than_static_pin(self):
        # Train sees expert 0 only; eval shifts to burst expert 1.
        events = [event('L0', 'prefill', i, [[0]]) for i in range(10)]
        events += [event('L0', 'decode', 10 + i, [[1]]) for i in range(10)]
        # Budget=200, pin_fraction=0.5 -> 100 pinned (expert 0), 100 dynamic LRU (caches expert 1).
        report = simulate_adaptive(events, {'L0': [100, 100]}, [200], pin_fraction=0.5)
        by_pol = {r['policy']: r for r in report['results']}
        self.assertEqual(by_pol['frequency-pinned']['hits'], 0)
        self.assertEqual(by_pol['hybrid-pin-lru']['hits'], 9)
        self.assertEqual(by_pol['hybrid-pin-lru']['miss_bytes'], 100)

    def test_predictive_prefetch_reduces_stall_misses_and_respects_budget(self):
        # Strong L0(0) -> L1(1) Markov correlation.
        # Train: L0(0) -> L1(1) repeated; plus L0(2) -> L1(2) so L1(1) is cold at eval start if evicted.
        events = []
        for step in range(10):
            events.append(event('L0', 'decode', step, [[0]]))
            events.append(event('L1', 'decode', step, [[1]]))
        # Eval: L0(0) -> L1(1), then L0(0) -> L1(2), etc.
        # Budget=200, pin_fraction=0.0 -> pure dynamic LRU of 200 bytes (2 experts max).
        # First evict L1(1) by visiting L0(2), L1(2), then visit L0(0) -> L1(1).
        events.append(event('L0', 'decode', 10, [[2]]))
        events.append(event('L1', 'decode', 10, [[2]]))
        events.append(event('L0', 'decode', 11, [[0]]))
        events.append(event('L1', 'decode', 11, [[1]]))

        # layer_compute_us=20.0, bandwidth_gbps=10.0 -> prefetch_budget_bytes = 200,000 B (allows 100B expert).
        report = simulate_adaptive(
            events,
            {'L0': [100, 100, 100], 'L1': [100, 100, 100]},
            [200],
            bandwidth_gbps=10.0,
            train_fraction=0.75,
            pin_fraction=0.0,
            prefetch_k=1,
            layer_compute_us=0.02,  # 0.02 us * 10 GB/s = 200 B cap
        )
        self.assertEqual(report['prefetch_budget_bytes'], 200)
        by_pol = {r['policy']: r for r in report['results']}
        hybrid = by_pol['hybrid-pin-lru']
        pf = by_pol['predictive-prefetch']
        self.assertGreater(pf['prefetch_issued'], 0)
        self.assertGreater(pf['prefetch_hits'], 0)
        self.assertLess(pf['stall_miss_bytes'], hybrid['stall_miss_bytes'])
        self.assertLessEqual(pf['peak_resident_bytes'], 200)

        # Now set layer_compute_us so prefetch_budget_bytes < 100 -> 0 prefetches allowed.
        report_capped = simulate_adaptive(
            events,
            {'L0': [100, 100, 100], 'L1': [100, 100, 100]},
            [200],
            bandwidth_gbps=10.0,
            train_fraction=0.75,
            pin_fraction=0.0,
            prefetch_k=1,
            layer_compute_us=0.005,  # 50 B cap < 100 B expert
        )
        pf_capped = {r['policy']: r for r in report_capped['results']}['predictive-prefetch']
        self.assertEqual(pf_capped['prefetch_issued'], 0)
        self.assertEqual(pf_capped['prefetch_bytes'], 0)

    def test_cli_synthetic_and_util_report(self):
        self.assertEqual(cli_main(['--synthetic', '--budgets', '0,10000000', '--json']), 0)

        util = {
            'window_tokens': 1024,
            'layers': {
                'L0': {
                    'expert_bytes': [100, 100, 100, 100],
                    'phases': {
                        'prefill': {'experts': [{'expert': i, 'activations': 10 - i} for i in range(4)]},
                        'decode': {'experts': [{'expert': i, 'activations': 20 - i} for i in range(4)]},
                    },
                },
                'L1': {
                    'expert_bytes': [100, 100, 100, 100],
                    'phases': {
                        'prefill': {'experts': [{'expert': i, 'activations': 10 - i} for i in range(4)]},
                        'decode': {'experts': [{'expert': i, 'activations': 20 - i} for i in range(4)]},
                    },
                },
            },
        }
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp) / 'util_report.json'
            p.write_text(json.dumps(util))
            self.assertEqual(cli_main(['--util-report', str(p), '--budgets', '0,400', '--json']), 0)

    def test_py_compile_scripts(self):
        repo = Path(__file__).resolve().parents[1]
        py_compile.compile(str(repo / 'src' / 'exl3_rdna4' / 'moe_sim.py'), doraise=True)
        py_compile.compile(str(repo / 'benchmarks' / 'bench_pcie_expert_transfer.py'), doraise=True)
