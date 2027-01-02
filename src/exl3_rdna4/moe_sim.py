"""Adaptive MoE residency simulator comparing LRU, static pin, hybrid pin+LRU, and predictive prefetch."""
import argparse
from collections import Counter, OrderedDict, defaultdict
import json
from pathlib import Path

import numpy as np

from exl3_rdna4.decode_prefetch import OnlineRepinPlanner


def _train_stats(routed, pass_keys, cut, trailing_window=256):
    """Learn global frequency, cross-layer Markov transitions, and trailing hotness on train prefix."""
    train = Counter()
    markov = defaultdict(Counter)
    next_layer_votes = defaultdict(Counter)
    trailing = Counter()
    trail_start = max(0, cut - trailing_window)

    for idx in range(cut):
        layer, _, counts = routed[idx]
        train.update(counts.keys())
        if idx >= trail_start:
            trailing.update(counts.keys())
        if idx + 1 < cut:
            next_layer, _, next_counts = routed[idx + 1]
            same_pass = pass_keys[idx] == pass_keys[idx + 1] or pass_keys[idx][0] is None
            if same_pass and next_layer != layer:
                next_layer_votes[layer][next_layer] += 1
                for prev_key in counts:
                    for next_key in next_counts:
                        markov[prev_key][next_key] += 1

    next_layer_map = {
        layer: votes.most_common(1)[0][0]
        for layer, votes in next_layer_votes.items()
    }
    return train, markov, trailing, next_layer_map


def _score_policy(
    events,
    sizes,
    budget,
    pinned,
    *,
    use_lru,
    use_prefetch=False,
    online_repin=False,
    markov=None,
    trailing=None,
    next_layer_map=None,
    prefetch_k=4,
    prefetch_budget_bytes=0,
    layer_names=None,
    num_experts_by_layer=None,
    repin_interval_steps=8,
    repin_decay=0.75,
    repin_min_ratio=1.5,
    repin_cooldown_steps=2,
    repin_max_swaps_per_epoch=8,
):
    """Score a single residency policy on held-out evaluation events."""
    pinned_set = set(pinned)
    preload = sum(sizes[key] for key in pinned_set)
    lru_cap = max(0, budget - preload)
    lru_cache = OrderedDict()
    lru_used = 0
    peak = preload
    prefetched_pending = set()

    total = Counter()
    phases = {'prefill': Counter(), 'decode': Counter()}

    # Optional online dynamic re-pinning + live Markov state
    live_markov = defaultdict(Counter)
    if markov:
        for pk, tbl in markov.items():
            live_markov[pk].update(tbl)
    planner = None
    l_to_idx = {}
    hit_counters = None
    pinned_mask = None
    max_e = 0
    prev_dispatch = None
    repin_epoch_dispatches = 0
    repin_interval_dispatches = max(1, repin_interval_steps * max(1, len(layer_names or ())))

    if online_repin and layer_names and num_experts_by_layer:
        l_to_idx = {l: i for i, l in enumerate(layer_names)}
        max_e = max(num_experts_by_layer.values())
        if max_e > 0:
            hit_counters = np.zeros((len(layer_names), max_e), dtype=np.float64)
            pinned_mask = np.zeros((len(layer_names), max_e), dtype=bool)
            for l_name, e_id in pinned_set:
                if l_name in l_to_idx and 0 <= e_id < max_e:
                    pinned_mask[l_to_idx[l_name], e_id] = True
            planner = OnlineRepinPlanner(
                len(layer_names),
                max_e,
                min_promotion_ratio=repin_min_ratio,
                min_hot_hits=2.0,
                cooldown_steps=repin_cooldown_steps,
                max_swaps_per_epoch=repin_max_swaps_per_epoch,
                max_swaps_per_layer=max(1, repin_max_swaps_per_epoch // max(1, len(layer_names)) + 1),
            )

    for layer, phase, counts in events:
        # Update live cross-layer Markov table when online_repin is enabled.
        if online_repin and prev_dispatch is not None:
            prev_layer, prev_counts = prev_dispatch
            if prev_layer != layer:
                for pk in prev_counts:
                    for nk in counts:
                        if nk[0] == layer:
                            live_markov[pk][nk] += 1
        prev_dispatch = (layer, counts)

        # All lookups see the cache at entry. Duplicates in a dispatch need one
        # fetch, but are never treated as hits because a prior row missed.
        hit = {k for k in counts if k in pinned_set or k in lru_cache}
        miss = counts.keys() - hit
        misses_bytes = sum(sizes[key] for key in miss)

        pf_hits = 0
        for key in hit:
            if key in prefetched_pending:
                pf_hits += 1
                prefetched_pending.remove(key)

        stats = Counter(
            dispatches=1,
            hits=len(hit),
            misses=len(miss),
            miss_bytes=misses_bytes,
            stall_miss_bytes=misses_bytes,
            prefetch_hits=pf_hits,
            selection_hits=sum(counts[key] for key in hit),
            selections=sum(counts.values()),
            oversize_misses=sum(sizes[key] > budget for key in miss),
        )
        total.update(stats)
        phases[phase].update(stats)
        phases[phase]['peak_dispatch_miss_bytes'] = max(
            phases[phase]['peak_dispatch_miss_bytes'], misses_bytes
        )

        # Update decaying online hit counters (zero-extra-launch GPU atomicAdd analogue).
        if online_repin and hit_counters is not None and layer in l_to_idx:
            li = l_to_idx[layer]
            for (_l, e_id), cnt in counts.items():
                if 0 <= e_id < max_e:
                    hit_counters[li, e_id] += float(cnt)
            repin_epoch_dispatches += 1

        # Admission happens after lookups, in first-selection order.
        if use_lru:
            for key in counts:
                if key in pinned_set:
                    continue
                if key in lru_cache:
                    lru_cache.move_to_end(key)
                elif sizes[key] <= lru_cap:
                    while lru_used + sizes[key] > lru_cap and lru_cache:
                        old, _ = lru_cache.popitem(last=False)
                        lru_used -= sizes[old]
                        prefetched_pending.discard(old)
                    lru_cache[key] = None
                    lru_used += sizes[key]
            peak = max(peak, preload + lru_used)

        # Periodic online dynamic re-pinning with hysteresis & strict budget preservation.
        if online_repin and planner is not None and repin_epoch_dispatches >= repin_interval_dispatches:
            repin_epoch_dispatches = 0
            swaps = planner.plan(hit_counters, pinned_mask)
            for li, evict_e, promote_e in swaps:
                l_name = layer_names[li]
                ev_key = (l_name, evict_e)
                pr_key = (l_name, promote_e)
                if ev_key not in pinned_set or pr_key in pinned_set:
                    continue
                if ev_key not in sizes or pr_key not in sizes:
                    continue
                new_preload = preload - sizes[ev_key] + sizes[pr_key]
                if new_preload > budget:
                    continue
                pinned_set.remove(ev_key)
                pinned_set.add(pr_key)
                pinned_mask[li, evict_e] = False
                pinned_mask[li, promote_e] = True
                if pr_key in lru_cache:
                    lru_cache.pop(pr_key)
                    lru_used -= sizes[pr_key]
                    prefetched_pending.discard(pr_key)
                preload = new_preload
                lru_cap = max(0, budget - preload)
                while lru_used > lru_cap and lru_cache:
                    old, _ = lru_cache.popitem(last=False)
                    lru_used -= sizes[old]
                    prefetched_pending.discard(old)
                if ev_key not in lru_cache and sizes[ev_key] <= lru_cap:
                    while lru_used + sizes[ev_key] > lru_cap and lru_cache:
                        old, _ = lru_cache.popitem(last=False)
                        lru_used -= sizes[old]
                        prefetched_pending.discard(old)
                    lru_cache[ev_key] = None
                    lru_used += sizes[ev_key]
                total['repin_swaps'] += 1
                phases[phase]['repin_swaps'] += 1
                peak = max(peak, preload + lru_used)
            hit_counters *= repin_decay

        # Predictive prefetch for L+1 into the dynamic LRU region before L+1 dispatches.
        if use_prefetch and prefetch_k > 0 and prefetch_budget_bytes > 0 and lru_cap > 0:
            target_layer = next_layer_map.get(layer) if next_layer_map else None
            if target_layer is not None:
                active_markov = live_markov if online_repin else markov
                cand_scores = Counter()
                for prev_key in counts:
                    if active_markov and prev_key in active_markov:
                        row_total = sum(active_markov[prev_key].values())
                        if row_total > 0:
                            for nxt_key, cnt in active_markov[prev_key].items():
                                if nxt_key[0] == target_layer:
                                    cand_scores[nxt_key] += cnt / row_total
                if trailing and not online_repin:
                    for nxt_key, t_cnt in trailing.items():
                        if nxt_key[0] == target_layer:
                            cand_scores[nxt_key] += 1e-3 * t_cnt

                ranked_cands = sorted(
                    cand_scores.keys(),
                    key=lambda k: (-cand_scores[k], k),
                )

                pf_issued = 0
                pf_bytes = 0
                for cand in ranked_cands:
                    if pf_issued >= prefetch_k:
                        break
                    if cand in pinned_set or cand in lru_cache:
                        continue
                    sz = sizes[cand]
                    if sz > lru_cap or pf_bytes + sz > prefetch_budget_bytes:
                        continue
                    while lru_used + sz > lru_cap and lru_cache:
                        old, _ = lru_cache.popitem(last=False)
                        lru_used -= sizes[old]
                        prefetched_pending.discard(old)
                    lru_cache[cand] = None
                    lru_used += sz
                    prefetched_pending.add(cand)
                    pf_issued += 1
                    pf_bytes += sz
                    peak = max(peak, preload + lru_used)

                if pf_issued:
                    total['prefetch_issued'] += pf_issued
                    total['prefetch_bytes'] += pf_bytes
                    phases[phase]['prefetch_issued'] += pf_issued
                    phases[phase]['prefetch_bytes'] += pf_bytes

    return total, phases, peak


def _summary(counter, bandwidth_gbps, preload_bytes=0):
    """Compute derived hit rates, bandwidth floors, and link traffic totals."""
    misses = counter['misses']
    hits = counter['hits']
    selections = counter['selections']
    pf_issued = counter['prefetch_issued']
    pf_hits = counter['prefetch_hits']
    stall_miss_bytes = counter['stall_miss_bytes']
    total_link_bytes = preload_bytes + counter['miss_bytes'] + counter['prefetch_bytes']
    return {
        **{
            k: counter[k]
            for k in (
                'dispatches',
                'hits',
                'misses',
                'miss_bytes',
                'stall_miss_bytes',
                'prefetch_issued',
                'prefetch_hits',
                'prefetch_bytes',
                'repin_swaps',
                'selections',
                'selection_hits',
                'oversize_misses',
                'peak_dispatch_miss_bytes',
            )
        },
        'prefetch_useful_rate': pf_hits / pf_issued if pf_issued else None,
        'dispatch_expert_hit_rate': hits / (hits + misses) if (hits + misses) else None,
        'selection_hit_rate': counter['selection_hits'] / selections if selections else None,
        'stall_transfer_floor_s': stall_miss_bytes / (bandwidth_gbps * 1e9),
        'transfer_floor_s': counter['miss_bytes'] / (bandwidth_gbps * 1e9),
        'total_link_bytes': total_link_bytes,
    }


def simulate_adaptive(
    events,
    expert_bytes,
    budgets,
    *,
    bandwidth_gbps=26.0,
    train_fraction=0.5,
    pin_fraction=0.75,
    prefetch_k=4,
    layer_compute_us=300.0,
    prefetch_budget_bytes=None,
    trailing_window=256,
):
    """Compare 5 MoE residency policies on the exact same held-out suffix.

    Policies:
      1. lru: byte-budget global LRU.
      2. frequency-pinned: static top frequency-per-byte pinned on train prefix.
      3. hybrid-pin-lru: pins top pin_fraction of budget by train frequency-per-byte,
         uses remaining budget as dynamic LRU cache.
      4. predictive-prefetch: hybrid-pin-lru + cross-layer Markov + trailing-window
         prefetch of up to prefetch_k cold L+1 experts capped by prefetch_budget_bytes.
      5. online-repin-prefetch: hybrid-pin-lru + hysteresis-guarded online re-pinning
         from decaying hit counters + live cross-layer speculative decode prefetch.
    """
    if not 0 < bandwidth_gbps < float('inf') or not 0 < train_fraction < 1:
        raise ValueError('invalid simulation bandwidth or split')
    if not 0 <= pin_fraction <= 1 or prefetch_k < 0 or layer_compute_us < 0:
        raise ValueError('invalid pin_fraction, prefetch_k, or layer_compute_us')

    sizes = {(layer, i): size for layer, es in expert_bytes.items() for i, size in enumerate(es)}
    if not sizes or any(type(v) is not int or v <= 0 for v in sizes.values()):
        raise ValueError('invalid expert byte inventory')

    routed = []
    pass_keys = []
    for event in events:
        layer = event['layer']
        phase = event['phase']
        if phase not in ('prefill', 'decode'):
            raise ValueError('unsupported trace phase')
        counts = Counter((layer, int(expert)) for row in event['experts'] for expert in row)
        if not counts or counts.keys() - sizes.keys():
            raise ValueError('empty dispatch or expert missing from byte inventory')
        routed.append((layer, phase, counts))
        pass_keys.append((event.get('request'), phase, event.get('position'), event.get('timestamp_ns')))

    if not routed:
        raise ValueError('no trace events available for simulation')

    cut = min(len(routed) - 1, int(len(routed) * train_fraction))
    while cut > 0 and pass_keys[cut] == pass_keys[cut - 1] and pass_keys[cut][0] is not None:
        cut -= 1

    train, markov, trailing, next_layer_map = _train_stats(
        routed, pass_keys, cut, trailing_window=trailing_window
    )
    ranked = sorted(train, key=lambda key: (-train[key] / sizes[key], key))
    eval_events = routed[cut:]

    compute_cap_bytes = int(layer_compute_us * bandwidth_gbps * 1000.0)
    if prefetch_budget_bytes is None:
        effective_pf_budget = compute_cap_bytes
    else:
        if type(prefetch_budget_bytes) is not int or prefetch_budget_bytes < 0:
            raise ValueError('prefetch_budget_bytes must be nonnegative int')
        effective_pf_budget = min(prefetch_budget_bytes, compute_cap_bytes)

    def _pack_pins(cap):
        left = cap
        pins = []
        for key in ranked:
            if sizes[key] <= left:
                pins.append(key)
                left -= sizes[key]
        return pins

    layer_names = list(expert_bytes.keys())
    num_experts_by_layer = {l: len(es) for l, es in expert_bytes.items()}

    results = []
    for budget in budgets:
        if type(budget) is not int or budget < 0:
            raise ValueError('budget must be nonnegative bytes')

        full_pins = _pack_pins(budget)
        hybrid_pins = _pack_pins(int(budget * pin_fraction))

        policy_specs = (
            ('lru', (), True, False, False),
            ('frequency-pinned', full_pins, False, False, False),
            ('hybrid-pin-lru', hybrid_pins, True, False, False),
            ('predictive-prefetch', hybrid_pins, True, True, False),
            ('online-repin-prefetch', hybrid_pins, True, True, True),
        )
        for policy, pins, use_lru, use_pf, use_repin in policy_specs:
            counts, phases, peak = _score_policy(
                eval_events,
                sizes,
                budget,
                pins,
                use_lru=use_lru,
                use_prefetch=use_pf,
                online_repin=use_repin,
                markov=markov,
                trailing=trailing,
                next_layer_map=next_layer_map,
                prefetch_k=prefetch_k,
                prefetch_budget_bytes=effective_pf_budget,
                layer_names=layer_names,
                num_experts_by_layer=num_experts_by_layer,
            )
            counts['peak_dispatch_miss_bytes'] = max(
                p['peak_dispatch_miss_bytes'] for p in phases.values()
            )
            preload = sum(sizes[key] for key in pins)
            results.append(
                dict(
                    policy=policy,
                    budget_bytes=budget,
                    preload_bytes=preload,
                    total_link_bytes_including_preload=preload + counts['miss_bytes'] + counts['prefetch_bytes'],
                    peak_resident_bytes=peak,
                    **_summary(counts, bandwidth_gbps, preload_bytes=preload),
                    phases={
                        ph: _summary(st, bandwidth_gbps, preload_bytes=0)
                        for ph, st in phases.items()
                    },
                )
            )

    return dict(
        bandwidth_assumption_gb_s=bandwidth_gbps,
        measured_pcie=False,
        pin_fraction=pin_fraction,
        prefetch_k=prefetch_k,
        layer_compute_us=layer_compute_us,
        prefetch_budget_bytes=effective_pf_budget,
        train_dispatches=cut,
        eval_dispatches=len(eval_events),
        results=results,
    )


def events_from_util_report(util_report, steps=64, top_k=8):
    """Reconstruct deterministic replay events from a saved util_report.json."""
    layers = util_report.get('layers', {})
    expert_bytes = {layer: list(info['expert_bytes']) for layer, info in layers.items()}
    events = []
    pos = 0
    layer_names = list(layers.keys())
    for step in range(steps):
        phase = 'prefill' if step < max(1, steps // 4) else 'decode'
        for layer in layer_names:
            ph_data = layers[layer].get('phases', {}).get(phase)
            if not ph_data:
                continue
            ranked = sorted(
                ph_data['experts'],
                key=lambda e: (-e['activations'], e['expert']),
            )
            n_exp = len(ranked)
            if n_exp == 0:
                continue
            k = min(top_k, n_exp)
            # Deterministic rotation across top active experts + occasional burst expert.
            offset = step % max(1, min(4, n_exp - k + 1))
            chosen = [ranked[(i + offset) % n_exp]['expert'] for i in range(k)]
            events.append(
                dict(
                    layer=layer,
                    phase=phase,
                    request=1,
                    position=pos,
                    timestamp_ns=pos * 1000,
                    experts=[chosen],
                )
            )
        pos += 1
    return events, expert_bytes


def generate_synthetic_trace(
    num_layers=4,
    num_experts=32,
    expert_size=998400,
    steps=120,
    top_k=4,
):
    """Generate a synthetic multi-layer MoE trace with Zipfian skew, bursts, and Markov correlation."""
    layers = [f'L{i}' for i in range(num_layers)]
    expert_bytes = {layer: [expert_size] * num_experts for layer in layers}
    events = []
    for step in range(steps):
        phase = 'prefill' if step < steps // 4 else 'decode'
        # Shift domain/burst experts in the second half to test hybrid & prefetch adaptation.
        burst_base = 12 if step >= steps // 2 else 8
        hot_l0 = step % 3
        for l_idx, layer in enumerate(layers):
            e0 = (hot_l0 + l_idx * 2) % num_experts
            e1 = (e0 + 1) % num_experts
            e2 = (burst_base + l_idx + (step % 2)) % num_experts
            e3 = (e2 + 3) % num_experts
            row = sorted({e0, e1, e2, e3})[:top_k]
            while len(row) < top_k:
                row.append((row[-1] + 1) % num_experts)
            events.append(
                dict(
                    layer=layer,
                    phase=phase,
                    request=1,
                    position=step,
                    timestamp_ns=step * 1000,
                    experts=[row],
                )
            )
    return events, expert_bytes


def main(argv=None):
    parser = argparse.ArgumentParser(description='Adaptive MoE residency simulator')
    src = parser.add_mutually_exclusive_group(required=True)
    src.add_argument('--util-report', type=Path, help='Path to saved util_report.json')
    src.add_argument('--trace-json', type=Path, help='Path to JSON with events and expert_bytes')
    src.add_argument('--synthetic', action='store_true', help='Run deterministic synthetic trace')
    parser.add_argument('--budgets', type=str, default='', help='Comma-separated byte budgets')
    parser.add_argument('--bandwidth-gbps', type=float, default=26.0)
    parser.add_argument('--train-fraction', type=float, default=0.5)
    parser.add_argument('--pin-fraction', type=float, default=0.75)
    parser.add_argument('--prefetch-k', type=int, default=4)
    parser.add_argument('--layer-compute-us', type=float, default=300.0)
    parser.add_argument('--json', action='store_true', help='Output JSON report')
    args = parser.parse_args(argv)

    if args.util_report:
        util = json.loads(args.util_report.read_text())
        events, expert_bytes = events_from_util_report(util)
    elif args.trace_json:
        payload = json.loads(args.trace_json.read_text())
        events = payload['events']
        expert_bytes = payload['expert_bytes']
    else:
        events, expert_bytes = generate_synthetic_trace()

    total_bytes = sum(sum(v) for v in expert_bytes.values())
    if args.budgets:
        budgets = [int(x.strip()) for x in args.budgets.split(',') if x.strip()]
    else:
        budgets = [0, total_bytes // 4, total_bytes // 2, (3 * total_bytes) // 4, total_bytes]

    report = simulate_adaptive(
        events,
        expert_bytes,
        budgets,
        bandwidth_gbps=args.bandwidth_gbps,
        train_fraction=args.train_fraction,
        pin_fraction=args.pin_fraction,
        prefetch_k=args.prefetch_k,
        layer_compute_us=args.layer_compute_us,
    )
    if args.json:
        print(json.dumps(report, indent=2))
    else:
        for row in report['results']:
            hit_r = row['dispatch_expert_hit_rate']
            pf_r = row['prefetch_useful_rate']
            print(
                f"budget={row['budget_bytes']:>12d} policy={row['policy']:<20s} "
                f"hit={hit_r:.3f}" if hit_r is not None else f"budget={row['budget_bytes']:>12d} policy={row['policy']:<20s} hit=N/A",
                f"stall_miss_B={row['stall_miss_bytes']} pf_bytes={row['prefetch_bytes']} "
                f"pf_useful={f'{pf_r:.3f}' if pf_r is not None else 'N/A'} "
                f"peak_B={row['peak_resident_bytes']}",
            )
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
