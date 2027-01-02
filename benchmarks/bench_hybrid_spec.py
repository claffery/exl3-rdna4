#!/usr/bin/env python3
"""CPU simulator benchmark: MTP-only vs Hybrid Prompt-Lookup + Per-Stream Adaptive Depth.

Evaluates three realistic workloads without requiring a GPU or PyTorch:
1. Coding refactor (repeated spans copied from prompt context)
2. JSON tool-call (structured schema keys and argument echoes)
3. Mixed 6-stream swarm (3 coding/tool + 3 creative low-accept streams)

Usage:
    PYTHONPATH=src python3 benchmarks/bench_hybrid_spec.py
"""
from __future__ import annotations

from dataclasses import dataclass
import random
import time

from exl3_rdna4.hybrid_spec import (
    HybridDraftArbiter,
    PerStreamSpecController,
    PromptLookupDrafter,
)


@dataclass
class TraceScenario:
    name: str
    prompt: list[int]
    target: list[int]
    mtp_base_accept_prob: float


def _build_coding_refactor(rng: random.Random) -> TraceScenario:
    """Prompt contains a module; target edits/reproduces ~70% of existing spans."""
    prompt: list[int] = [1000 + (i % 90) for i in range(600)]
    # Create distinct reusable code lines
    lines = [
        [100 + k * 10 + j for j in range(12)]
        for k in range(30)
    ]
    for line in lines:
        prompt.extend(line)

    target: list[int] = []
    for k in range(28):
        if rng.random() < 0.72:
            # Copy an existing line with a tiny 1-token edit occasionally
            copied = list(lines[k])
            if rng.random() < 0.25:
                copied[6] = rng.randint(5000, 5200)
            target.extend(copied)
        else:
            target.extend([rng.randint(3000, 3400) for _ in range(10)])
    return TraceScenario(
        name="coding_refactor",
        prompt=prompt,
        target=target,
        mtp_base_accept_prob=0.68,
    )


def _build_json_tool_call(rng: random.Random) -> TraceScenario:
    """Prompt contains tool schemas & prior calls; target emits structured JSON calls."""
    schema = [200, 201, 202, 203, 204, 205, 206, 207, 208, 209]
    arg_block = [300, 301, 302, 303, 304, 305, 306, 307]
    path_block = [400, 401, 402, 403, 404, 405, 406, 407, 408]
    prompt = (schema + arg_block + path_block) * 8 + [250 + i for i in range(40)]

    target: list[int] = []
    for _ in range(18):
        target.extend(schema)
        target.extend([rng.randint(700, 710)])
        target.extend(arg_block)
        if rng.random() < 0.85:
            target.extend(path_block)
        else:
            target.extend([rng.randint(6000, 6500) for _ in range(5)])
    return TraceScenario(
        name="json_tool_call",
        prompt=prompt,
        target=target,
        mtp_base_accept_prob=0.74,
    )


def _build_creative_stream(rng: random.Random, seed_offset: int) -> TraceScenario:
    """Low-repetition creative writing stream where MTP acceptance is low."""
    prompt = [8000 + seed_offset * 100 + i for i in range(256)]
    target = [9000 + seed_offset * 1000 + i for i in range(240)]
    return TraceScenario(
        name=f"creative_{seed_offset}",
        prompt=prompt,
        target=target,
        mtp_base_accept_prob=0.22,
    )


def _simulate_mtp_tokens(
    target: list[int],
    pos: int,
    depth: int,
    accept_prob: float,
    rng: random.Random,
) -> list[int]:
    """Synthetic MTP draft tokens: each consecutive token matches with accept_prob."""
    out: list[int] = []
    still_matching = True
    for i in range(depth):
        idx = pos + i
        if idx >= len(target):
            break
        if still_matching and rng.random() < accept_prob:
            out.append(target[idx])
        else:
            still_matching = False
            out.append(target[idx] + 99999)
    return out


def _count_prefix_match(draft: tuple[int, ...], target: list[int], pos: int) -> int:
    accepted = 0
    for i, tok in enumerate(draft):
        idx = pos + i
        if idx >= len(target) or tok != target[idx]:
            break
        accepted += 1
    return accepted


def run_single(
    scenario: TraceScenario,
    *,
    mode: str,
    seed: int = 42,
) -> dict[str, float]:
    rng = random.Random(seed)
    drafter = PromptLookupDrafter(n_min=3, n_max=8, max_draft=6, max_history=32768)
    drafter.ingest(scenario.prompt)
    ctrl = PerStreamSpecController(base_depth=4, max_depth=6, alpha=0.25)
    arbiter = HybridDraftArbiter(
        min_match_len=4,
        extend_with_mtp=True,
        default_drafter=drafter,
        use_lookup=(mode == "hybrid"),
    )

    pos = 0
    steps = 0
    total_proposed = 0
    total_accepted = 0
    lookup_time_us = 0.0
    lookup_calls = 0

    target = scenario.target
    recent = list(scenario.prompt[-16:])
    job_id = scenario.name

    while pos < len(target):
        if mode == "mtp_only":
            depth = 4
            mtp_toks = _simulate_mtp_tokens(target, pos, depth, scenario.mtp_base_accept_prob, rng)
            accepted = _count_prefix_match(tuple(mtp_toks), target, pos)
            proposed = len(mtp_toks)
        else:
            depth = ctrl.next_step_depth(job_id)
            # MTP draft only computed up to base depth (4)
            mtp_toks = _simulate_mtp_tokens(
                target, pos, min(depth, 4), scenario.mtp_base_accept_prob, rng
            )
            t0 = time.perf_counter_ns()
            decision = arbiter.arbitrate(recent, mtp_toks, target_depth=depth)
            lookup_time_us += (time.perf_counter_ns() - t0) / 1000.0
            lookup_calls += 1
            accepted = _count_prefix_match(decision.tokens, target, pos)
            proposed = len(decision.tokens)
            arbiter.record_outcome(decision, accepted)
            ctrl.observe(job_id, proposed, accepted)

        steps += 1
        total_proposed += proposed
        total_accepted += accepted
        advance = min(len(target) - pos, accepted + 1)
        new_toks = target[pos : pos + advance]
        if mode == "hybrid":
            drafter.ingest(new_toks)
            recent.extend(new_toks)
            if len(recent) > 32:
                recent = recent[-32:]
        pos += advance

    tokens_per_step = len(target) / steps if steps else 0.0
    acc_rate = (total_accepted / total_proposed) if total_proposed else 0.0
    mean_us = (lookup_time_us / lookup_calls) if lookup_calls else 0.0
    arb_tel = arbiter.telemetry()
    return {
        "tokens": float(len(target)),
        "steps": float(steps),
        "tokens_per_step": tokens_per_step,
        "accept_rate": acc_rate,
        "mean_lookup_us": mean_us,
        "lookup_hit_step_rate": float(arb_tel["lookup_hit_step_rate"] or 0.0),
        "lookup_acc_rate": float(arb_tel["lookup_acceptance_rate"] or 0.0),
        "wasted_draft_tokens": float(total_proposed - total_accepted),
    }


def _print_comparison(name: str, mtp: dict[str, float], hyb: dict[str, float]) -> None:
    step_saved_pct = (
        (mtp["steps"] - hyb["steps"]) / mtp["steps"] * 100.0 if mtp["steps"] > 0 else 0.0
    )
    tok_gain_pct = (
        (hyb["tokens_per_step"] - mtp["tokens_per_step"]) / mtp["tokens_per_step"] * 100.0
        if mtp["tokens_per_step"] > 0
        else 0.0
    )
    wasted_delta = hyb["wasted_draft_tokens"] - mtp["wasted_draft_tokens"]
    print(f"=== {name} ===")
    print(
        f"  MTP-only: steps={mtp['steps']:5.0f} | tok/step={mtp['tokens_per_step']:.3f} | "
        f"accept={mtp['accept_rate']*100:5.1f}% | wasted={mtp['wasted_draft_tokens']:4.0f}"
    )
    print(
        f"  Hybrid:   steps={hyb['steps']:5.0f} | tok/step={hyb['tokens_per_step']:.3f} ({tok_gain_pct:+.1f}%) | "
        f"accept={hyb['accept_rate']*100:5.1f}% | wasted={hyb['wasted_draft_tokens']:4.0f} ({wasted_delta:+.0f}) | "
        f"lookup={hyb['mean_lookup_us']:.2f} us/step | hit={hyb['lookup_hit_step_rate']*100:4.1f}% | "
        f"steps_saved={step_saved_pct:+.1f}%"
    )


def main() -> None:
    rng = random.Random(1234)
    coding = _build_coding_refactor(rng)
    tool = _build_json_tool_call(rng)
    swarm = [
        _build_coding_refactor(random.Random(101)),
        _build_json_tool_call(random.Random(102)),
        _build_coding_refactor(random.Random(103)),
        _build_creative_stream(random.Random(201), 1),
        _build_creative_stream(random.Random(202), 2),
        _build_creative_stream(random.Random(203), 3),
    ]

    for sc in (coding, tool):
        mtp = run_single(sc, mode="mtp_only", seed=42)
        hyb = run_single(sc, mode="hybrid", seed=42)
        _print_comparison(sc.name, mtp, hyb)

    # Aggregate 6-stream mixed swarm
    def _agg(mode: str) -> dict[str, float]:
        rows = [run_single(sc, mode=mode, seed=42 + i) for i, sc in enumerate(swarm)]
        total_tokens = sum(r["tokens"] for r in rows)
        total_steps = sum(r["steps"] for r in rows)
        total_wasted = sum(r["wasted_draft_tokens"] for r in rows)
        mean_acc = sum(r["accept_rate"] for r in rows) / len(rows)
        mean_us = sum(r["mean_lookup_us"] for r in rows) / len(rows)
        mean_hit = sum(r["lookup_hit_step_rate"] for r in rows) / len(rows)
        return {
            "tokens": total_tokens,
            "steps": total_steps,
            "tokens_per_step": total_tokens / total_steps if total_steps else 0.0,
            "accept_rate": mean_acc,
            "mean_lookup_us": mean_us,
            "lookup_hit_step_rate": mean_hit,
            "wasted_draft_tokens": total_wasted,
        }

    _print_comparison("mixed_6_stream_swarm", _agg("mtp_only"), _agg("hybrid"))


if __name__ == "__main__":
    main()
