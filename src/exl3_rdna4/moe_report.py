"""Offline summaries of actual MoE dispatch arrays; no inference or disk I/O."""
from collections import defaultdict
from html import escape
import math

import numpy as np


def summarize(events, expert_bytes, windows=1024, thresholds=(0.90, 0.95, 0.99)):
    """Summarize native scores and selected weights; window positions are zero-based."""
    if type(windows) is not int or windows <= 0 or any(not 0 < x <= 1 for x in thresholds):
        raise ValueError('invalid context window or cumulative coverage threshold')
    groups = defaultdict(list)
    for event in events:
        layer, phase = event['layer'], event['phase']
        if layer not in expert_bytes or phase not in ('prefill', 'decode'):
            raise ValueError('unexpected layer or phase')
        groups[layer, phase].append(event)
    report = {layer: {'expert_bytes': list(sizes), 'phases': {}} for layer, sizes in expert_bytes.items()}
    for (layer, phase), dispatches in groups.items():
        sizes = expert_bytes[layer]
        n = len(sizes)
        count = np.zeros(n, dtype=np.int64)
        total_rows = 0
        score_min, score_max = np.full(n, np.inf), np.full(n, -np.inf)
        score_sum = np.zeros(n)
        weight_min, weight_max = np.full(n, np.inf), np.full(n, -np.inf)
        weight_sum = np.zeros(n)
        last = [None] * n
        gaps_pos = np.zeros(n, dtype=np.int64)
        gap_n = np.zeros(n, dtype=np.int64)
        gaps_ns = np.zeros(n, dtype=np.int64)
        gap_ns_n = np.zeros(n, dtype=np.int64)
        pair = np.zeros(n*n, dtype=np.int64)
        bins = defaultdict(lambda: [0, np.zeros(n, dtype=np.int64)])
        # Keep the actual trailing window per request and context-position bins across requests.
        trailing = defaultdict(list)
        for event in dispatches:
            ids, weights, scores = (np.asarray(event[key]) for key in ('experts', 'weights', 'scores'))
            if (ids.ndim != 2 or not ids.size or ids.dtype.kind not in 'iu' or weights.shape != ids.shape
                    or scores.shape != (len(ids), n) or ids.min() < 0 or ids.max() >= n
                    or not np.isfinite(scores).all() or not np.isfinite(weights).all()):
                raise ValueError('invalid routing tensor shape or values')
            order = np.sort(ids, axis=1).astype(np.int64)
            if np.any(np.diff(order, axis=1) == 0):
                raise ValueError('a row selected the same expert twice')
            req, pos, stamp = (int(event[k]) for k in ('request', 'position', 'timestamp_ns'))
            total_rows += len(ids)
            flat = ids.ravel()
            count += np.bincount(flat, minlength=n)
            score_sum += scores.sum(axis=0, dtype=np.float64)
            score_min = np.minimum(score_min, scores.min(axis=0))
            score_max = np.maximum(score_max, scores.max(axis=0))
            np.add.at(weight_sum, flat, weights.ravel())
            np.minimum.at(weight_min, flat, weights.ravel())
            np.maximum.at(weight_max, flat, weights.ravel())
            a, b = np.triu_indices(ids.shape[1], k=1)
            np.add.at(pair, (order[:, a]*n + order[:, b]).ravel(), 1)
            for offset, row in enumerate(ids):
                at = pos + offset
                for idx in row:
                    e = int(idx)
                    prev = last[e]
                    if prev is not None and prev['request'] == req:
                        if at > prev['position']:
                            gaps_pos[e] += at - prev['position']
                            gap_n[e] += 1
                        if stamp > prev['timestamp_ns']:
                            gaps_ns[e] += stamp - prev['timestamp_ns']
                            gap_ns_n[e] += 1
                    last[e] = {'request': req, 'position': at, 'timestamp_ns': stamp}
            for lo in range(pos, pos + len(ids)):
                if lo != pos and lo % windows:
                    continue
                hi = min(pos + len(ids), (lo // windows + 1) * windows)
                stats = bins[lo // windows]
                stats[0] += hi - lo
                stats[1] += np.bincount(ids[lo-pos:hi-pos].ravel(), minlength=n)
            trailing[req].append((pos, ids))  # arrays are borrowed, not copied
        row_stats = []
        for i in range(n):
            c = int(count[i])
            row_stats.append(dict(expert=i, compressed_bytes=int(sizes[i]), activations=c,
                                  frequency=c/total_rows, last_activation=last[i],
                                  mean_position_gap=float(gaps_pos[i]/gap_n[i]) if gap_n[i] else None,
                                  mean_inter_dispatch_ns=float(gaps_ns[i]/gap_ns_n[i]) if gap_ns_n[i] else None,
                                  score=dict(min=float(score_min[i]), mean=float(score_sum[i]/total_rows),
                                             max=float(score_max[i])),
                                  weight=dict(min=float(weight_min[i]), mean=float(weight_sum[i]/c),
                                              max=float(weight_max[i])) if c else None))
        observed = sorted((i for i in range(n) if count[i]), key=lambda i: (-count[i], i))
        hot_n = math.ceil(len(observed) / 4)
        observed_positions = []
        for req, parts in trailing.items():
            end = max(p + len(a) for p, a in parts)
            lo = max(0, end - windows)
            sliced = [a[max(0, lo-p):] for p, a in parts if p + len(a) > lo]
            counts = sum((np.bincount(a.ravel(), minlength=n) for a in sliced), np.zeros(n, dtype=np.int64))
            observed_positions.append(dict(request=req, start=lo, end=end, rows=sum(len(a) for a in sliced),
                                           activations=counts.tolist()))
        coverage = []
        total = int(count.sum())
        for t in thresholds:
            hits, retained = 0, []
            for i in observed:
                retained.append(i)
                hits += int(count[i])
                if hits >= math.ceil(t * total):
                    break
            kept = sum(sizes[i] for i in retained)
            coverage.append(dict(threshold=t, observed_selection_coverage=hits/total, kept_experts=len(retained),
                                 kept_payload_bytes=kept, theoretical_recoverable_bytes=sum(sizes)-kept))
        best_pairs = sorted(np.flatnonzero(pair).tolist(), key=lambda i: (-pair[i], i))[:16]
        report[layer]['phases'][phase] = dict(rows=total_rows, experts=row_stats,
            hot=observed[:hot_n], infrequently_used=observed[hot_n:],
            never_observed=[int(i) for i in np.flatnonzero(count == 0)],
            coactivation=[dict(a=i//n, b=i%n, rows=int(pair[i])) for i in best_pairs], recovery=coverage,
            context_bins=[dict(start=i*windows, end=(i+1)*windows, rows=r, activations=c.tolist())
                          for i, (r, c) in sorted(bins.items())], trailing_windows=observed_positions)
    return dict(window_tokens=windows, layers=report,
                labels={'hot': 'top quartile among observed experts by count (ties by ID)',
                        'recoverable': 'trace-only counterfactual, not safe to reclaim',
                        'time': 'host dispatch spacing; no sub-dispatch GPU timing'})


def heatmap(summary):
    """Rows=layers, columns=expert slots, cells=percentage of routed rows."""
    parts = ['<!doctype html><html lang="en"><meta charset="utf-8"><title>MoE utilization</title>',
             '<style>body{font:14px system-ui}table{border-collapse:collapse}th{text-align:left}'
             'td{min-width:9px;height:15px}td,th{border:1px solid white}</style>',
             '<h1>Expert selection frequency</h1><p>Each cell: fraction of rows routed to an expert, '
             'from light (0%) to saturated (100%). Hover for exact values.</p>']
    for phase in ('prefill', 'decode'):
        parts.append(f'<h2>{phase.title()}</h2><table>')
        for layer, stats in summary['layers'].items():
            data = stats['phases'].get(phase)
            parts.append(f'<tr><th>{escape(layer)}</th>')
            if not data:
                parts.append('<td>not observed</td>')
            else:
                for expert in data['experts']:
                    frac = expert['frequency']
                    label = f"Expert {expert['expert']}: {frac:.2%} ({expert['activations']}/{data['rows']})"
                    parts.append(f'<td style="background:hsl(209 80% {98-61*frac:.1f}%)" title="{label}"></td>')
            parts.append('</tr>')
        parts.append('</table>')
    return '\n'.join(parts) + '</html>'
