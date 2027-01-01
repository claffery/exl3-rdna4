import unittest

import numpy as np

from exl3_rdna4.moe_report import heatmap, summarize


class ReportTests(unittest.TestCase):
    def test_per_expert_coverage_gaps_and_context(self):
        def data(pos, stamp, ids, request=1):
            return dict(layer='<unsafe>', phase='prefill', request=request, position=pos,
                        timestamp_ns=stamp, experts=np.array(ids), weights=np.full((len(ids), 2), .5),
                        scores=np.tile([1., 2., 3., 4.], (len(ids), 1)))
        result = summarize([data(1, 0, [[0, 1], [0, 2]]), data(3, 10, [[0, 1]])],
                           {'<unsafe>': [10, 20, 30, 40]}, 2, (.5, 1))
        p = result['layers']['<unsafe>']['phases']['prefill']
        self.assertEqual([v['activations'] for v in p['experts']], [3, 2, 1, 0])
        self.assertEqual(p['experts'][0]['mean_position_gap'], 1)
        self.assertEqual(p['experts'][0]['mean_inter_dispatch_ns'], 10)
        self.assertEqual(p['experts'][1]['last_activation']['position'], 3)
        self.assertEqual(p['experts'][1]['weight']['mean'], .5)
        self.assertEqual(p['experts'][3]['score']['mean'], 4)
        self.assertIsNone(p['experts'][3]['weight'])
        self.assertEqual(p['never_observed'], [3])
        self.assertEqual(p['recovery'][0]['theoretical_recoverable_bytes'], 90)
        self.assertEqual(p['recovery'][1]['theoretical_recoverable_bytes'], 40)
        self.assertEqual([v['rows'] for v in p['context_bins']], [1, 2])
        self.assertEqual(p['trailing_windows'][0]['activations'], [2, 1, 1, 0])
        self.assertEqual(p['coactivation'][0], {'a': 0, 'b': 1, 'rows': 2})
        html = heatmap(result)
        self.assertIn('&lt;unsafe&gt;', html)
        self.assertNotIn('<unsafe>', html)

    def test_not_routed_layer_has_no_phase_estimate(self):
        report = summarize([], {'not_run': [20]}, 2)
        self.assertEqual(report['layers']['not_run']['phases'], {})
        self.assertIn('not observed', heatmap(report))

    def test_rejects_duplicate_ids(self):
        event = dict(layer='a', phase='decode', position=0, timestamp_ns=0, request=1,
                     experts=[[0, 0]], weights=[[.5, .5]], scores=[[.1, .2]])
        with self.assertRaises(ValueError):
            summarize([event], {'a': [4, 5]})
