#!/usr/bin/env python3
"""GPU RAM-tier (CPUPageCache) overflow verification benchmark for `swarm6`.

Populates N independent ~64K-token sessions (default N=8 -> ~524K tokens > 458,752 VRAM)
with NO disk cache, forcing the oldest sessions out of VRAM into the 2,048 MiB host RAM
CPUPageCache, then re-queries evicted RAM-tier sessions alongside a resident VRAM session
to verify RAM-tier restoration timings, exact needle recall, and zero cross-session leaks.
"""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import sys
import time
from typing import Any

REPO = Path(__file__).resolve().parents[1]
if str(REPO / "src") not in sys.path:
    sys.path.insert(0, str(REPO / "src"))
if str(REPO / "benchmarks") not in sys.path:
    sys.path.insert(0, str(REPO / "benchmarks"))

from bench_swarm_concurrency import (
    DEFAULT_MODEL_DIR,
    DEFAULT_SHADOW_STATE,
    load_swarm_engine,
    mem_snapshot,
)


def build_session_prompts(
    tokenizer: Any,
    target_len: int,
    session_id: int,
    secret_code: str,
    depth_frac: float = 0.50,
) -> tuple[list[int], list[int]]:
    """Return (prefix_ids, question_ids) where prefix_ids has length `target_len`."""
    prefix = (
        f"Session for Agent-{session_id} (isolated workspace {session_id * 97 + 13}). "
        "Memorize the unique agent verification token recorded in this workspace log.\n\n"
    )
    needle = (
        f"\n[WORKSPACE-{session_id} VERIFICATION TOKEN] Agent-{session_id} secret passcode is: {secret_code}.\n"
    )
    question = (
        f"\n\nQuestion for Agent-{session_id}: Output ONLY the exact secret passcode for Agent-{session_id} "
        "from this log.\nAnswer:"
    )
    p_ids = tokenizer.encode(prefix, encode_special_tokens=False)[0].tolist()
    n_ids = tokenizer.encode(needle, encode_special_tokens=False)[0].tolist()
    q_ids = tokenizer.encode(question, encode_special_tokens=False)[0].tolist()

    budget = target_len - len(p_ids) - len(n_ids)
    assert budget >= 64, f"target_len={target_len} too small"
    before = int(budget * depth_frac)
    after = budget - before

    chunk = "\n".join(
        f"ramtier_s{session_id}_log_{k:05d}: node=w{session_id} shard={(k * (session_id + 5)) % 991} "
        f"latency_us={110 + (k % 89)} ok=1"
        for k in range(300)
    ) + "\n"
    c_ids = tokenizer.encode(chunk, encode_special_tokens=False)[0].tolist()
    reps = (budget // len(c_ids)) + 2
    filler = (c_ids * reps)[:budget]
    base_prefix = p_ids + filler[:before] + n_ids + filler[before : before + after]
    return base_prefix, q_ids


def run_single_job(
    eng: dict[str, Any],
    input_ids: list[int],
    max_new_tokens: int,
) -> dict[str, Any]:
    torch = eng["torch"]
    generator = eng["generator"]
    Job = eng["Job"]
    ArgmaxSampler = eng["ArgmaxSampler"]

    job = Job(
        input_ids=torch.tensor([input_ids], dtype=torch.long),
        min_new_tokens=max_new_tokens,
        max_new_tokens=max_new_tokens,
        sampler=ArgmaxSampler(),
        stop_conditions=[],
    )
    out_ids: list[int] = []
    first_tok_t: float | None = None
    eos_ev: dict[str, Any] = {}
    t0 = time.perf_counter()
    generator.enqueue(job)
    while generator.num_remaining_jobs():
        events = generator.iterate()
        now = time.perf_counter()
        for ev in events:
            if ev.get("job") is not job:
                continue
            if ev.get("stage") == "error":
                raise RuntimeError(f"job failed: {ev.get('error')}")
            toks = ev.get("token_ids")
            if toks is not None:
                if first_tok_t is None:
                    first_tok_t = now - t0
                out_ids.extend(toks.reshape(-1).tolist())
            if ev.get("eos"):
                eos_ev = ev
    torch.cuda.synchronize()
    wall_s = time.perf_counter() - t0
    return {
        "out_ids": out_ids,
        "ttft_s": round(first_tok_t if first_tok_t is not None else wall_s, 4),
        "wall_s": round(wall_s, 4),
        "time_prefix_lookup": round(float(eos_ev.get("time_prefix_lookup", 0.0) or 0.0), 4),
        "time_kv_ram_restore": round(float(eos_ev.get("time_kv_ram_restore", 0.0) or 0.0), 4),
        "time_gdn_unstash": round(float(eos_ev.get("time_gdn_unstash", 0.0) or 0.0), 4),
        "time_cache_restore": round(float(eos_ev.get("time_cache_restore", 0.0) or 0.0), 4),
        "ram_pages_restored": int(eos_ev.get("ram_pages_restored", 0) or 0),
        "cached_pages": int(eos_ev.get("cached_pages", 0) or 0),
        "cached_tokens": int(eos_ev.get("cached_tokens", 0) or 0),
    }


def parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser(description="Swarm6 RAM-tier (CPUPageCache) overflow benchmark")
    ap.add_argument("--sessions", type=int, default=8, help="Number of ~64K sessions (8 -> 512K > 458.7K VRAM)")
    ap.add_argument("--prompt-len", type=int, default=65536)
    ap.add_argument("--budget", type=float, default=6.75)
    ap.add_argument("--pool-slots", type=int, default=1536)
    ap.add_argument("--per-layer-reserved", type=int, default=34)
    ap.add_argument("--cpu-cache-mib", type=int, default=2048)
    ap.add_argument("--state-mib", type=int, default=2048)
    ap.add_argument("--checkpoint-interval", type=int, default=32768)
    ap.add_argument("--output", default="results/bench-swarm6-ram-tier.jsonl")

    ap.add_argument("--model-dir", default=DEFAULT_MODEL_DIR,
                    help="Path to EXL3 model directory (or set EXL3_MODEL_DIR)")
    ap.add_argument("--shadow-state", default=DEFAULT_SHADOW_STATE,
                    help="Optional passive MoE shadow-state .json.gz path for frequency seeding")
    ap.add_argument("--ctx", type=int, default=458752)
    ap.add_argument("--kv", type=int, default=2)
    ap.add_argument("--slots", type=int, default=6)
    ap.add_argument("--mtp", type=int, default=4)
    ap.add_argument("--draft-max-rows", type=int, default=16)
    ap.add_argument("--sparse-head", type=int, default=8192)
    ap.add_argument("--chunk", type=int, default=1024)
    ap.add_argument("--shared-chunk", type=int, default=1024)
    ap.add_argument("--prefill-cooldown", type=int, default=6)
    ap.add_argument("--moe-fused-rows", type=int, default=512)
    ap.add_argument("--policy", default="hybrid_pin_lru")
    ap.add_argument("--enable-shadow", action="store_true", default=False)
    return ap.parse_args()


def main() -> int:
    os.environ.setdefault("EXL3_GDN_ASYNC_FENCE", "1")
    args = parse_args()
    if not args.model_dir:
        raise SystemExit("ERROR: --model-dir (or EXL3_MODEL_DIR env var) is required.")
    out_path = Path(args.output)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    eng = load_swarm_engine(args)
    generator = eng["generator"]
    tokenizer = eng["tokenizer"]
    torch = eng["torch"]
    base_gtt = eng["mem_ready"].get("gtt_used_mib", 0.0)
    mem_before = mem_snapshot()

    secrets = [f"RAMTIER-S{i:02d}-{1009 + i * 73}" for i in range(args.sessions)]
    sessions = [
        build_session_prompts(tokenizer, args.prompt_len, i, secrets[i], depth_frac=0.50)
        for i in range(args.sessions)
    ]

    print(
        f"[ram-tier] Phase 1: populating {args.sessions} x {args.prompt_len} tok "
        f"(total={args.sessions * args.prompt_len:,} > ctx={args.ctx:,}, cpu_cache={args.cpu_cache_mib} MiB)",
        flush=True,
    )
    p1_rows = []
    for i, (base_prefix, _) in enumerate(sessions):
        res = run_single_job(eng, base_prefix, max_new_tokens=16)
        st = generator.get_cache_stats()
        p1_rows.append({"session": i, "ttft_s": res["ttft_s"], "tier_cached_tokens": st["tier_cached_tokens"]})
        print(
            f"  [P1 s={i}] ttft={res['ttft_s']:.2f}s | vram_cached={st['cached_tokens']:,} "
            f"ram_tier_cached={st['tier_cached_tokens']:,}",
            flush=True,
        )

    stats_after_p1 = generator.get_cache_stats()
    assert stats_after_p1["tier_cached_tokens"] > 0, (
        f"Expected tier_cached_tokens > 0 after overflow, got {stats_after_p1['tier_cached_tokens']}"
    )
    assert stats_after_p1["disk_used_bytes"] == 0, (
        f"Expected disk_used_bytes == 0, got {stats_after_p1['disk_used_bytes']}"
    )

    target_sessions = sorted({0, min(1, args.sessions - 1), args.sessions - 1})
    print(f"\n[ram-tier] Phase 2: re-querying sessions {target_sessions} (max_tokens=48, greedy)", flush=True)
    p2_rows = []
    leaks = 0
    for idx in target_sessions:
        base_prefix, q_ids = sessions[idx]
        res = run_single_job(eng, base_prefix + q_ids, max_new_tokens=48)
        txt = tokenizer.decode(torch.tensor([res["out_ids"]], dtype=torch.long))[0]
        passed = secrets[idx] in txt
        foreign = [c for j_idx, c in enumerate(secrets) if j_idx != idx and c in txt]
        leaks += len(foreign)
        row = {
            "session": idx,
            "passed": passed,
            "foreign_leaks": foreign,
            "ttft_s": res["ttft_s"],
            "time_prefix_lookup": res["time_prefix_lookup"],
            "time_kv_ram_restore": res["time_kv_ram_restore"],
            "time_gdn_unstash": res["time_gdn_unstash"],
            "time_cache_restore": res["time_cache_restore"],
            "ram_pages_restored": res["ram_pages_restored"],
            "cached_tokens": res["cached_tokens"],
            "preview": txt[:96],
        }
        p2_rows.append(row)
        print(
            f"  [P2 s={idx}] pass={passed} leaks={len(foreign)} | ttft={row['ttft_s']:.3f}s "
            f"restore={row['time_cache_restore']:.4f}s (lookup={row['time_prefix_lookup']:.4f}s "
            f"kv_ram={row['time_kv_ram_restore']:.4f}s gdn={row['time_gdn_unstash']:.4f}s) | "
            f"ram_pages={row['ram_pages_restored']} cached_tok={row['cached_tokens']:,}",
            flush=True,
        )

    stats_after_p2 = generator.get_cache_stats()
    mem_after = mem_snapshot()
    summary = {
        "tag": f"swarm6_ram_tier_s{args.sessions}",
        "sessions": args.sessions,
        "prompt_len": args.prompt_len,
        "ctx": args.ctx,
        "cpu_cache_mib": args.cpu_cache_mib,
        "state_mib": args.state_mib,
        "gdn_async_fence": os.environ.get("EXL3_GDN_ASYNC_FENCE", "1"),
        "p1_tier_cached_tokens": stats_after_p1["tier_cached_tokens"],
        "alloc_tier_pages": stats_after_p2["alloc_tier_pages"],
        "ram_hit_rate": stats_after_p2["tier_hit_rate"],
        "tier_cached_tokens": stats_after_p2["tier_cached_tokens"],
        "disk_used_bytes": stats_after_p2["disk_used_bytes"],
        "needles_passed": sum(1 for r in p2_rows if r["passed"]),
        "needles_total": len(p2_rows),
        "cross_session_leaks": leaks,
        "vram_free_mib": mem_after.get("vram_free_mib"),
        "gtt_delta_mib": round(mem_after.get("gtt_used_mib", 0.0) - base_gtt, 1),
        "swap_out_delta": mem_after.get("pswpout", 0) - mem_before.get("pswpout", 0),
        "phase1": p1_rows,
        "phase2": p2_rows,
    }
    with out_path.open("a", encoding="utf-8") as fh:
        fh.write(json.dumps(summary) + "\n")

    print(
        f"\n[ram-tier] SUMMARY: needles={summary['needles_passed']}/{summary['needles_total']} "
        f"leaks={leaks} alloc_tier_pages={summary['alloc_tier_pages']} "
        f"ram_hit_rate={summary['ram_hit_rate']} tier_cached_tokens={summary['tier_cached_tokens']:,} "
        f"vram_free={summary['vram_free_mib']}M gtt_delta={summary['gtt_delta_mib']:+.1f}M "
        f"swap_out_delta={summary['swap_out_delta']} disk_used_bytes={summary['disk_used_bytes']}",
        flush=True,
    )

    ok = (
        summary["needles_passed"] == summary["needles_total"]
        and leaks == 0
        and summary["disk_used_bytes"] == 0
        and summary["alloc_tier_pages"] > 0
    )
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
