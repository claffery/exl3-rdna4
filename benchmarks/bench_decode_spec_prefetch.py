#!/usr/bin/env python3
"""Domain-shift benchmark: static-pin vs hybrid-pin-lru vs online-repin-prefetch.

Simulates a realistic 50% coding -> 50% math/prose MoE decode workload with
correlated Layer L -> L+1 transitions, measuring hit rates, PCIe stall bytes,
speculative prefetch usefulness, and online re-pinning swap counts.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = REPO_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from exl3_rdna4.moe_sim import simulate_adaptive


def build_domain_shift_trace(
    *,
    num_layers: int = 8,
    num_experts: int = 64,
    expert_size_bytes: int = 998_400,
    steps_per_domain: int = 120,
    top_k: int = 8,
) -> tuple[list[dict[str, Any]], dict[str, list[int]]]:
    """Generate a deterministic 50% coding -> 50% math/prose workload with sharp domain shift.

    - First half (coding, train prefix): activates experts in [0..15] with strong
      deterministic Layer L -> L+1 chain structure plus shared utility experts [0..1].
    - Second half (math/prose, eval suffix): shifts abruptly to experts in [24..47]
      with its own correlated Layer L -> L+1 chains plus the 2 shared utility experts.
    """
    layer_names = [f"model.layers.{i}.mlp" for i in range(num_layers)]
    expert_bytes = {name: [expert_size_bytes] * num_experts for name in layer_names}
    events: list[dict[str, Any]] = []

    total_steps = 2 * steps_per_domain
    for step in range(total_steps):
        is_prose = step >= steps_per_domain
        phase = "decode"
        # Two clusters per domain rotate deterministically so L -> L+1 transitions are predictable.
        cluster = step % 4
        if not is_prose:
            base_start = 2
            span = 16
        else:
            base_start = 24
            span = 24

        for l_idx, lname in enumerate(layer_names):
            shared = [0, 1]
            c_base = base_start + ((cluster * 4 + l_idx * 2) % (span - 4))
            routed = shared + [c_base + j for j in range(top_k - len(shared))]
            routed = [e % num_experts for e in routed]
            events.append(
                {
                    "layer": lname,
                    "phase": phase,
                    "request": 1,
                    "position": step,
                    "timestamp_ns": step * 1000,
                    "experts": [routed],
                }
            )

    return events, expert_bytes


def run_benchmark(
    *,
    budget_fraction: float = 0.25,
    bandwidth_gbps: float = 14.35,
    pin_fraction: float = 0.75,
    prefetch_k: int = 4,
    layer_compute_us: float = 400.0,
) -> dict[str, Any]:
    events, expert_bytes = build_domain_shift_trace()
    total_bytes = sum(sum(v) for v in expert_bytes.values())
    budget = int(total_bytes * budget_fraction)

    report = simulate_adaptive(
        events,
        expert_bytes,
        [budget],
        bandwidth_gbps=bandwidth_gbps,
        train_fraction=0.5,
        pin_fraction=pin_fraction,
        prefetch_k=prefetch_k,
        layer_compute_us=layer_compute_us,
    )

    wanted = ("frequency-pinned", "hybrid-pin-lru", "online-repin-prefetch")
    labels = {
        "frequency-pinned": "static-pin",
        "hybrid-pin-lru": "hybrid-pin-lru",
        "online-repin-prefetch": "online-repin-prefetch",
    }
    by_pol = {row["policy"]: row for row in report["results"]}
    summary_rows = []
    for pol in wanted:
        r = by_pol[pol]
        summary_rows.append(
            {
                "policy": labels[pol],
                "hit_rate": r["dispatch_expert_hit_rate"],
                "hits": r["hits"],
                "misses": r["misses"],
                "stall_miss_bytes": r["stall_miss_bytes"],
                "stall_miss_mib": round(r["stall_miss_bytes"] / (1024 ** 2), 2),
                "stall_floor_ms": round(r["stall_transfer_floor_s"] * 1e3, 2),
                "prefetch_issued": r["prefetch_issued"],
                "prefetch_hits": r["prefetch_hits"],
                "prefetch_useful_rate": r["prefetch_useful_rate"],
                "repin_swaps": r["repin_swaps"],
                "peak_resident_bytes": r["peak_resident_bytes"],
            }
        )

    return {
        "budget_bytes": budget,
        "budget_fraction": budget_fraction,
        "bandwidth_gbps": bandwidth_gbps,
        "train_dispatches": report["train_dispatches"],
        "eval_dispatches": report["eval_dispatches"],
        "rows": summary_rows,
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Domain-shift decode speculative prefetch benchmark")
    parser.add_argument("--budget-fraction", type=float, default=0.25)
    parser.add_argument("--bandwidth-gbps", type=float, default=14.35)
    parser.add_argument("--json", action="store_true")
    args = parser.parse_args(argv)

    result = run_benchmark(
        budget_fraction=args.budget_fraction,
        bandwidth_gbps=args.bandwidth_gbps,
    )
    if args.json:
        print(json.dumps(result, indent=2))
        return 0

    print(
        f"Domain-shift benchmark (50% coding -> 50% math/prose) | "
        f"budget={result['budget_bytes'] / (1024 ** 2):.1f} MiB ({result['budget_fraction']*100:.0f}%) | "
        f"bw={result['bandwidth_gbps']:.2f} GB/s"
    )
    print(
        f"{'Policy':<24} {'HitRate':>8} {'StallMiB':>10} {'StallMs':>9} "
        f"{'PF_Iss':>7} {'PF_Hit':>7} {'PF_Use':>8} {'Swaps':>6}"
    )
    print("-" * 86)
    for row in result["rows"]:
        pf_use = f"{row['prefetch_useful_rate']:.3f}" if row["prefetch_useful_rate"] is not None else "N/A"
        print(
            f"{row['policy']:<24} {row['hit_rate']:>8.3f} {row['stall_miss_mib']:>10.2f} "
            f"{row['stall_floor_ms']:>9.2f} {row['prefetch_issued']:>7d} {row['prefetch_hits']:>7d} "
            f"{pf_use:>8} {row['repin_swaps']:>6d}"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
