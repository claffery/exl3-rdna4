#!/usr/bin/env python3
"""Steady-state prewarmed 6-agent (VRAM-resident) vs 12-agent (RAM-switching) benchmark.

Separates cold prefill from real-world steady-state multi-agent tool-turn performance:
  1. Phase 0 (Prewarm): Populates all 12 unique ~42K-token agent contexts (with unique
     verification tickets embedded at 45% depth) so the working set (~504K tokens)
     exceeds the 458,752-token VRAM KV pool and spills into host RAM.
  2. Phase 1 (VRAM-Resident Baseline — 6 parallel agents, 6 x 42K = 252K < 458K VRAM):
     Runs 6 prewarmed agents in parallel across M realistic tool-call turns (2.5-6.5s
     tool waits, ~512-token tool outputs, 96-token replies).
  3. Phase 2 (RAM-Switching Swarm — 12 parallel agents, 12 x 42K = 504K > 458K VRAM):
     Runs all 12 prewarmed agents in parallel across M identical tool-call turns + final
     needle recall verification, forcing live VRAM <-> RAM context switching.
  4. Reports side-by-side perf comparison and exact percentage delta (TTFT, decode tok/s,
     ITL, aggregate throughput, RAM restore latency, VRAM/GTT, and 12/12 accuracy).
"""
from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
import json
import random
import statistics
import sys
import threading
import time
from pathlib import Path
from typing import Any

REPO_BENCH = Path(__file__).resolve().parent
if str(REPO_BENCH) not in sys.path:
    sys.path.insert(0, str(REPO_BENCH))

from bench_12_agent_swarm import (
    SYSTEM_PROMPT,
    _build_initial_context,
    _build_tool_output,
    _calibrate_lines_per_1k_tokens,
    _http_json,
    _percentile,
    _stream_chat_completion,
)


def _read_sys_mem_mib() -> dict[str, float]:
    """Read Linux host MemTotal, MemAvailable, and SwapUsed from /proc/meminfo."""
    out: dict[str, float] = {}
    try:
        vals: dict[str, int] = {}
        for line in Path("/proc/meminfo").read_text(encoding="ascii").splitlines():
            parts = line.split()
            if len(parts) >= 2 and parts[0].endswith(":"):
                vals[parts[0][:-1]] = int(parts[1])  # KiB
        if "MemTotal" in vals:
            out["sys_mem_total_mib"] = round(vals["MemTotal"] / 1024.0, 1)
        if "MemAvailable" in vals:
            out["sys_mem_available_mib"] = round(vals["MemAvailable"] / 1024.0, 1)
        if "SwapTotal" in vals and "SwapFree" in vals:
            out["sys_swap_used_mib"] = round((vals["SwapTotal"] - vals["SwapFree"]) / 1024.0, 1)
    except OSError:
        pass
    return out


def _run_steady_phase(
    *,
    label: str,
    host: str,
    port: int,
    model: str,
    agent_indices: list[int],
    histories: dict[int, list[dict[str, str]]],
    secrets: dict[int, str],
    all_secrets: set[str],
    turns: int,
    max_tokens: int,
    tool_wait_min: float,
    tool_wait_max: float,
    seed: int,
    verify_needles: bool,
    release_on_end: bool,
    turn_offset: int = 1,
) -> dict[str, Any]:
    _, tel_before, _ = _http_json(host, port, "GET", "/v1/exl3/telemetry")
    sys_mem_before = _read_sys_mem_mib()
    poll_samples: list[dict[str, Any]] = []
    stop_poll = threading.Event()

    def poller():
        tick = 0
        while not stop_poll.is_set():
            try:
                _, h, _ = _http_json(host, port, "GET", "/health", timeout=5.0)
                mem_snap = None
                if tick % 2 == 0:
                    _, tel_s, _ = _http_json(host, port, "GET", "/v1/exl3/telemetry", timeout=5.0)
                    if isinstance(tel_s, dict):
                        mem_snap = tel_s.get("memory")
                sys_m = _read_sys_mem_mib()
                if isinstance(h, dict):
                    poll_samples.append({
                        "slots_processing": int(h.get("slots_processing", 0) or 0),
                        "queued_requests": int(h.get("queued_requests", 0) or 0),
                        "agent_occupied": h.get("agent_slots_occupied"),
                        "agent_processing": h.get("agent_slots_processing"),
                        "agent_warm": h.get("agent_slots_warm"),
                        "free_vram_mib": h.get("free_vram_mib"),
                        "rss_mib": (mem_snap or {}).get("process_rss_mib"),
                        "proc_swap_mib": (mem_snap or {}).get("process_swap_mib"),
                        "vram_used_mib": (mem_snap or {}).get("vram_used_mib"),
                        "gtt_used_mib": (mem_snap or {}).get("gtt_used_mib"),
                        "sys_mem_available_mib": sys_m.get("sys_mem_available_mib"),
                    })
                tick += 1
            except Exception:
                pass
            stop_poll.wait(0.5)

    t0 = time.perf_counter()
    pt = threading.Thread(target=poller, daemon=True)
    pt.start()

    def run_one(agent_idx: int) -> dict[str, Any]:
        rng = random.Random(seed * 10000 + turn_offset * 100 + agent_idx)
        # Stagger initial arrival realistically across one tool-wait window
        time.sleep(rng.uniform(0.0, min(tool_wait_max, 3.0)))
        agent_id = f"steady-agent-{agent_idx:02d}"
        msgs = histories[agent_idx]
        recs: list[dict[str, Any]] = []
        needle_ok = True
        leaks = 0

        for step in range(turns):
            is_last = step == turns - 1
            if verify_needles and is_last:
                msgs.append({
                    "role": "user",
                    "content": (
                        f"Final verification for Subagent-{agent_idx:02d}: "
                        f"Output ONLY the exact verification code from [WORKSPACE-{agent_idx:02d} VERIFICATION TICKET] "
                        f"in your initial audit log, nothing else."
                    ),
                })
            else:
                msgs.append({"role": "user", "content": _build_tool_output(agent_idx, turn_offset + step)})

            hdrs = {"X-Agent-Id": agent_id}
            if release_on_end and is_last:
                hdrs["X-Agent-Release"] = "true"

            res = _stream_chat_completion(
                host,
                port,
                {
                    "model": model,
                    "messages": msgs,
                    "max_tokens": 32 if (verify_needles and is_last) else max_tokens,
                    "temperature": 0.0,
                    "stream": True,
                    "stream_options": {"include_usage": True},
                    "chat_template_kwargs": {"enable_thinking": False},
                },
                headers=hdrs,
                timeout=300.0,
            )
            reply = (res["content"] or res["reasoning"] or "acknowledged").strip()
            msgs.append({"role": "assistant", "content": reply})

            recs.append({
                "agent": agent_idx,
                "step": step,
                "prompt_tokens": res["prompt_tokens"],
                "cached_tokens": res["cached_tokens"],
                "completion_tokens": res["completion_tokens"],
                "ttft_s": res["ttft_s"],
                "gen_s": res["gen_s"],
                "wall_s": res["wall_s"],
                "decode_tps": res["decode_tps"],
                "itl_p50_ms": _percentile(res["itls_ms"], 0.50),
                "itl_p95_ms": _percentile(res["itls_ms"], 0.95),
            })

            print(
                f"  [{label} {time.perf_counter() - t0:5.1f}s] {agent_id} step {step + 1}/{turns} | "
                f"prompt={res['prompt_tokens']:,} cached={res['cached_tokens']:,} comp={res['completion_tokens']} | "
                f"TTFT={res['ttft_s']:.3f}s dec={res['decode_tps']:.1f} tok/s",
                flush=True,
            )

            if verify_needles and is_last:
                needle_ok = secrets[agent_idx] in reply
                leaks = sum(1 for s in all_secrets if s != secrets[agent_idx] and s in reply)
            elif not is_last:
                time.sleep(rng.uniform(tool_wait_min, tool_wait_max))

        return {"agent": agent_idx, "needle_ok": needle_ok, "leaks": leaks, "turns": recs}

    results: list[dict[str, Any]] = []
    errors: list[str] = []
    with ThreadPoolExecutor(max_workers=len(agent_indices)) as pool:
        futs = {pool.submit(run_one, idx): idx for idx in agent_indices}
        for fut in as_completed(futs):
            try:
                results.append(fut.result())
            except Exception as exc:
                errors.append(f"agent-{futs[fut]:02d}: {exc}")

    stop_poll.set()
    pt.join(timeout=2.0)
    wall_s = time.perf_counter() - t0
    _, tel_after, _ = _http_json(host, port, "GET", "/v1/exl3/telemetry")

    all_t = [t for r in results for t in r["turns"]]
    # Exclude short final needle-check turns from decode speed stats if verify_needles
    work_t = [t for t in all_t if not (verify_needles and t["step"] == turns - 1)] or all_t
    total_comp = sum(t["completion_tokens"] for t in all_t)
    total_prompt_tok = sum(t["prompt_tokens"] for t in all_t)
    total_uncached_tok = sum(max(0, t["prompt_tokens"] - t["cached_tokens"]) for t in all_t)
    cr_b = (tel_before or {}).get("context_restore") or {}
    cr_a = (tel_after or {}).get("context_restore") or {}
    c_b = (tel_before or {}).get("cache") or {}
    c_a = (tel_after or {}).get("cache") or {}
    m_b = (tel_before or {}).get("memory") or {}
    m_a = (tel_after or {}).get("memory") or {}
    sys_mem_after = _read_sys_mem_mib()
    sc_b = (tel_before or {}).get("scheduler") or {}
    sc_a = (tel_after or {}).get("scheduler") or {}

    unexpected_cold = [
        {
            "agent": t["agent"],
            "step": t["step"],
            "prompt_tokens": t["prompt_tokens"],
            "cached_tokens": t["cached_tokens"],
            "ttft_s": round(t["ttft_s"], 3),
        }
        for t in all_t
        if t["cached_tokens"] == 0
    ]

    restores_delta = int(cr_a.get("restore_count", 0) or 0) - int(cr_b.get("restore_count", 0) or 0)
    ram_restores_delta = int(cr_a.get("ram_restore_count", 0) or 0) - int(cr_b.get("ram_restore_count", 0) or 0)
    ssd_restores_delta = int(cr_a.get("ssd_restore_count", 0) or 0) - int(cr_b.get("ssd_restore_count", 0) or 0)
    tier_pages_delta = int(c_a.get("alloc_tier_pages", 0) or 0) - int(c_b.get("alloc_tier_pages", 0) or 0)

    # Compute phase-local mean restore latency from cumulative counts & means
    cnt_b = int(cr_b.get("restore_count", 0) or 0)
    cnt_a = int(cr_a.get("restore_count", 0) or 0)
    phase_restore_ms = None
    phase_kv_ram_ms = None
    phase_gdn_ms = None
    if cnt_a > cnt_b:
        dc = cnt_a - cnt_b
        phase_restore_ms = round(
            (float(cr_a.get("restore_latency_ms_mean", 0.0) or 0.0) * cnt_a
             - float(cr_b.get("restore_latency_ms_mean", 0.0) or 0.0) * cnt_b) / dc,
            2,
        )
        phase_kv_ram_ms = round(
            (float(cr_a.get("kv_ram_restore_ms_mean", 0.0) or 0.0) * cnt_a
             - float(cr_b.get("kv_ram_restore_ms_mean", 0.0) or 0.0) * cnt_b) / dc,
            2,
        )
        phase_gdn_ms = round(
            (float(cr_a.get("gdn_unstash_ms_mean", 0.0) or 0.0) * cnt_a
             - float(cr_b.get("gdn_unstash_ms_mean", 0.0) or 0.0) * cnt_b) / dc,
            2,
        )

    gpu_proc = [s["slots_processing"] for s in poll_samples]
    ag_occ = [s["agent_occupied"] for s in poll_samples if s["agent_occupied"] is not None]
    ag_warm = [s["agent_warm"] for s in poll_samples if s["agent_warm"] is not None]
    min_vram = min((s["free_vram_mib"] for s in poll_samples if s["free_vram_mib"] is not None), default=None)
    rss_vals = [float(s["rss_mib"]) for s in poll_samples if s["rss_mib"] is not None]
    if m_a.get("process_rss_mib") is not None:
        rss_vals.append(float(m_a["process_rss_mib"]))
    swap_vals = [float(s["proc_swap_mib"]) for s in poll_samples if s["proc_swap_mib"] is not None]
    if m_a.get("process_swap_mib") is not None:
        swap_vals.append(float(m_a["process_swap_mib"]))
    gtt_vals = [float(s["gtt_used_mib"]) for s in poll_samples if s["gtt_used_mib"] is not None]
    if m_a.get("gtt_used_mib") is not None:
        gtt_vals.append(float(m_a["gtt_used_mib"]))
    vram_used_vals = [float(s["vram_used_mib"]) for s in poll_samples if s["vram_used_mib"] is not None]
    if m_a.get("vram_used_mib") is not None:
        vram_used_vals.append(float(m_a["vram_used_mib"]))
    sys_avail_vals = [float(s["sys_mem_available_mib"]) for s in poll_samples if s["sys_mem_available_mib"] is not None]
    if sys_mem_after.get("sys_mem_available_mib") is not None:
        sys_avail_vals.append(float(sys_mem_after["sys_mem_available_mib"]))

    pswpin_delta = int(m_a.get("vmstat_pswpin", 0) or 0) - int(m_b.get("vmstat_pswpin", 0) or 0)
    pswpout_delta = int(m_a.get("vmstat_pswpout", 0) or 0) - int(m_b.get("vmstat_pswpout", 0) or 0)

    return {
        "label": label,
        "agents": len(agent_indices),
        "turns_per_agent": turns,
        "completed_turns": len(all_t),
        "errors": errors,
        "wall_s": round(wall_s, 2),
        "total_prompt_tokens": total_prompt_tok,
        "total_uncached_input_tokens": total_uncached_tok,
        "steady_input_tps": round(total_uncached_tok / max(0.01, wall_s), 1),
        "total_completion_tokens": total_comp,
        "aggregate_wall_tps": round(total_comp / max(0.01, wall_s), 1),
        "ttft_med_s": round(statistics.median(t["ttft_s"] for t in work_t), 3),
        "ttft_p95_s": round(_percentile([t["ttft_s"] for t in work_t], 0.95), 3),
        "ttft_max_s": round(max(t["ttft_s"] for t in work_t), 3),
        "decode_tps_med": round(statistics.median(t["decode_tps"] for t in work_t if t["decode_tps"] > 0), 1),
        "decode_tps_p10": round(_percentile([t["decode_tps"] for t in work_t if t["decode_tps"] > 0], 0.10), 1),
        "itl_p95_med_ms": round(statistics.median(t["itl_p95_ms"] for t in work_t), 2),
        "cache_hit_med_pct": round(
            statistics.median(100.0 * t["cached_tokens"] / max(1, t["prompt_tokens"]) for t in work_t), 2
        ),
        "unexpected_cold_prefills": len(unexpected_cold),
        "evicted_turns": unexpected_cold,
        "ram_switching": {
            "restores": restores_delta,
            "ram_restores": ram_restores_delta,
            "ssd_restores": ssd_restores_delta,
            "alloc_tier_pages_delta": tier_pages_delta,
            "restore_ms_mean": phase_restore_ms,
            "kv_ram_ms_mean": phase_kv_ram_ms,
            "gdn_unstash_ms_mean": phase_gdn_ms,
            "tier_cached_tokens_after": c_a.get("tier_cached_tokens"),
        },
        "slots": {
            "gpu_processing_mean": round(statistics.mean(gpu_proc), 2) if gpu_proc else 0.0,
            "gpu_processing_max": max(gpu_proc) if gpu_proc else 0,
            "agent_occupied_max": max(ag_occ) if ag_occ else None,
            "agent_warm_max": max(ag_warm) if ag_warm else None,
            "warm_bypasses_delta": int(sc_a.get("warm_bypasses_total", 0) or 0) - int(sc_b.get("warm_bypasses_total", 0) or 0),
        },
        "scheduler": {
            "queue_wait_ms_mean": sc_a.get("queue_wait_ms_mean"),
            "queue_wait_ms_max": sc_a.get("queue_wait_ms_max"),
            "warm_bypasses_total": sc_a.get("warm_bypasses_total"),
            "warm_admissions_total": sc_a.get("warm_admissions_total"),
            "heavy_admissions_total": sc_a.get("heavy_admissions_total"),
        },
        "capacity_after": (tel_after or {}).get("capacity"),
        "correctness": {
            "needles_passed": f"{sum(1 for r in results if r['needle_ok'])}/{len(results)}" if verify_needles else "n/a",
            "foreign_leaks": sum(r["leaks"] for r in results) if verify_needles else 0,
        },
        "memory": {
            "min_free_vram_mib": min_vram,
            "peak_vram_used_mib": round(max(vram_used_vals), 1) if vram_used_vals else m_a.get("vram_used_mib"),
            "gtt_before_mib": m_b.get("gtt_used_mib"),
            "gtt_peak_mib": round(max(gtt_vals), 1) if gtt_vals else m_a.get("gtt_used_mib"),
            "gtt_used_mib": m_a.get("gtt_used_mib"),
            "rss_before_mib": m_b.get("process_rss_mib"),
            "rss_peak_mib": round(max(rss_vals), 1) if rss_vals else m_a.get("process_rss_mib"),
            "rss_mib": m_a.get("process_rss_mib"),
            "process_swap_peak_mib": round(max(swap_vals), 1) if swap_vals else m_a.get("process_swap_mib"),
            "vmstat_pswpin_delta": pswpin_delta,
            "vmstat_pswpout_delta": pswpout_delta,
            "sys_mem_total_mib": sys_mem_before.get("sys_mem_total_mib"),
            "sys_mem_available_before_mib": sys_mem_before.get("sys_mem_available_mib"),
            "sys_mem_available_min_mib": round(min(sys_avail_vals), 1) if sys_avail_vals else sys_mem_after.get("sys_mem_available_mib"),
            "sys_mem_available_after_mib": sys_mem_after.get("sys_mem_available_mib"),
            "sys_swap_used_before_mib": sys_mem_before.get("sys_swap_used_mib"),
            "sys_swap_used_after_mib": sys_mem_after.get("sys_swap_used_mib"),
        },
    }


def _pct_delta(new: float, base: float) -> str:
    if base == 0:
        return "n/a"
    pct = ((new - base) / base) * 100.0
    return f"{pct:+.1f}%"


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=8081)
    ap.add_argument("--baseline-agents", type=int, default=6, help="VRAM-resident baseline agent count")
    ap.add_argument("--swarm-agents", type=int, default=12, help="RAM-switching swarm agent count")
    ap.add_argument("--turns", type=int, default=4, help="Measured steady-state turns per agent in each phase")
    ap.add_argument("--context-tokens", type=int, default=42000, help="Prewarmed context tokens per agent")
    ap.add_argument("--max-tokens", type=int, default=96, help="Tokens generated per turn")
    ap.add_argument("--tool-wait-min", type=float, default=2.5)
    ap.add_argument("--tool-wait-max", type=float, default=6.5)
    ap.add_argument("--seed", type=int, default=42, help="Prompt seed (reuse 42 to leverage already-warm prefixes!)")
    ap.add_argument("--skip-baseline", action="store_true", help="Skip Phase 1 baseline and only run Phase 2 swarm")
    ap.add_argument("--out-json", type=Path, default=None, help="Optional path to save full JSON summary")
    args = ap.parse_args()

    st, health, _ = _http_json(args.host, args.port, "GET", "/health")
    if st != 200 or not isinstance(health, dict):
        print(f"ERROR: server /health returned {st}", file=sys.stderr)
        return 1
    model = str(health.get("model") or "qwen4-35b-a3b-exl3")
    ctx_pool = int(health.get("context") or 0)
    print(
        f"=== Steady-State Prewarmed Benchmark: {args.baseline_agents} (VRAM) vs {args.swarm_agents} (RAM-Switched) Agents ===\n"
        f"Server: http://{args.host}:{args.port} | model={model} | vram_ctx_pool={ctx_pool:,} | "
        f"max_batch={health.get('max_batch')} | max_agent_slots={health.get('agent_slots_total')} | "
        f"max_concurrent_prefills={health.get('max_concurrent_prefills')}",
        flush=True,
    )

    lines_per_1k = _calibrate_lines_per_1k_tokens(args.host, args.port, model)
    secrets = {i: f"SWARM-{i:02d}-{(104729 * (i + 1) + args.seed * 31) % 999983:06d}" for i in range(args.swarm_agents)}
    all_secrets = set(secrets.values())

    # Phase 0: Prewarm all N agent contexts sequentially (1 at a time, realistic staggered startup)
    print(f"\n--- Phase 0: Prewarming {args.swarm_agents} x ~{args.context_tokens:,} tok contexts ---", flush=True)
    t_pre = time.perf_counter()
    prewarm_prompt_tokens = 0
    prewarm_uncached_tokens = 0
    prewarm_ttfts: list[float] = []
    histories: dict[int, list[dict[str, str]]] = {}
    for i in range(args.swarm_agents):
        init_prompt = _build_initial_context(i, secrets[i], args.context_tokens, lines_per_1k)
        msgs = [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": init_prompt},
        ]
        res = _stream_chat_completion(
            args.host,
            args.port,
            {
                "model": model,
                "messages": msgs,
                "max_tokens": 24,
                "temperature": 0.0,
                "stream": True,
                "stream_options": {"include_usage": True},
                "chat_template_kwargs": {"enable_thinking": False},
            },
            headers={"X-Agent-Id": f"steady-agent-{i:02d}"},
            timeout=300.0,
        )
        reply = (res["content"] or res["reasoning"] or "ready").strip()
        msgs.append({"role": "assistant", "content": reply})
        histories[i] = msgs
        uncached_p = max(0, res["prompt_tokens"] - res["cached_tokens"])
        prewarm_prompt_tokens += res["prompt_tokens"]
        prewarm_uncached_tokens += uncached_p
        prewarm_ttfts.append(res["ttft_s"])
        prefill_tps = (uncached_p / res["ttft_s"]) if res["ttft_s"] > 0.01 else 0.0
        print(
            f"  [prewarm {time.perf_counter() - t_pre:5.1f}s] steady-agent-{i:02d} | "
            f"prompt={res['prompt_tokens']:,} cached={res['cached_tokens']:,} "
            f"TTFT={res['ttft_s']:.2f}s prefill={prefill_tps:.0f} tok/s",
            flush=True,
        )
    prewarm_s = round(time.perf_counter() - t_pre, 2)
    prewarm_input_tps = round(prewarm_uncached_tokens / max(0.01, sum(prewarm_ttfts)), 1)
    print(f"Prewarm complete in {prewarm_s}s (mean prefill {prewarm_input_tps:.1f} tok/s).", flush=True)

    # Phase 1: Baseline — last `baseline_agents` (currently hot in VRAM!) running parallel tool turns
    baseline = None
    if not args.skip_baseline:
        base_indices = list(range(args.swarm_agents - args.baseline_agents, args.swarm_agents))
        print(
            f"\n--- Phase 1: VRAM-Resident Baseline ({args.baseline_agents} parallel agents x {args.turns} turns) ---",
            flush=True,
        )
        baseline = _run_steady_phase(
            label=f"vram-{args.baseline_agents}",
            host=args.host,
            port=args.port,
            model=model,
            agent_indices=base_indices,
            histories=histories,
            secrets=secrets,
            all_secrets=all_secrets,
            turns=args.turns,
            max_tokens=args.max_tokens,
            tool_wait_min=args.tool_wait_min,
            tool_wait_max=args.tool_wait_max,
            seed=args.seed,
            verify_needles=False,
            release_on_end=False,
            turn_offset=1,
        )

    # Phase 2: Full N-agent parallel RAM-switching swarm (all N agents active simultaneously!)
    swarm_indices = list(range(args.swarm_agents))
    print(
        f"\n--- Phase 2: RAM-Switching Swarm ({args.swarm_agents} parallel agents x {args.turns} turns + needle check) ---",
        flush=True,
    )
    swarm = _run_steady_phase(
        label=f"ram-{args.swarm_agents}",
        host=args.host,
        port=args.port,
        model=model,
        agent_indices=swarm_indices,
        histories=histories,
        secrets=secrets,
        all_secrets=all_secrets,
        turns=args.turns,
        max_tokens=args.max_tokens,
        tool_wait_min=args.tool_wait_min,
        tool_wait_max=args.tool_wait_max,
        seed=args.seed,
        verify_needles=True,
        release_on_end=True,
        turn_offset=10,
    )

    total_end_to_end_s = round(
        prewarm_s + (baseline["wall_s"] if baseline is not None else 0.0) + swarm["wall_s"], 2
    )
    comparison: dict[str, Any] = {
        "server_capacity_mode": (health.get("capacity") or {}).get("mode"),
        "prewarm_wall_s": prewarm_s,
        "prewarm_prompt_tokens": prewarm_prompt_tokens,
        "prewarm_uncached_tokens": prewarm_uncached_tokens,
        "prewarm_input_tps": prewarm_input_tps,
        "total_end_to_end_s": total_end_to_end_s,
        "baseline_vram": baseline,
        "swarm_ram_switched": swarm,
    }
    if baseline is not None:
        comparison[f"perf_delta_{args.swarm_agents}_vs_{args.baseline_agents}"] = {
            "ttft_med_delta": _pct_delta(swarm["ttft_med_s"], baseline["ttft_med_s"]),
            "ttft_p95_delta": _pct_delta(swarm["ttft_p95_s"], baseline["ttft_p95_s"]),
            "per_agent_decode_tps_delta": _pct_delta(swarm["decode_tps_med"], baseline["decode_tps_med"]),
            "aggregate_wall_tps_delta": _pct_delta(swarm["aggregate_wall_tps"], baseline["aggregate_wall_tps"]),
            "itl_p95_delta": _pct_delta(swarm["itl_p95_med_ms"], baseline["itl_p95_med_ms"]),
        }
    if args.out_json is not None:
        args.out_json.parent.mkdir(parents=True, exist_ok=True)
        args.out_json.write_text(json.dumps(comparison, indent=2) + "\n", encoding="utf-8")
    print("\n=== STEADY-STATE COMPARISON ===")
    print(json.dumps(comparison, indent=2))
    return 0 if not swarm["errors"] and swarm["correctness"]["foreign_leaks"] == 0 else 1


if __name__ == "__main__":
    raise SystemExit(main())
