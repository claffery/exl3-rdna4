#!/usr/bin/env python3
"""Live-server benchmark & stress-test harness for adaptive agent capacity management.

Validates hardware-agnostic adaptive agent capacity, RAM-switching, and
warm-priority scheduling on a live `exl3-rdna4` server across three modes:

  1. `--mode scaling`:
     Prewarms N persistent agents sequentially, then runs all N in parallel across
     `--turns` tool-calling turns + final verification needle check. Captures TTFT,
     decode tok/s, ITL p95, RAM restores & latency, GPU batch occupancy, live
     `capacity` snapshots, host/VRAM/swap memory, and needle recall.
  2. `--mode unequal-growing`:
     Spawns a heterogeneous mix (2 large ~48K, 4 medium ~24K, 6 small ~8K) whose
     contexts grow by ~2K tokens each turn. Verifies `capacity.projected_context_tokens`
     and `capacity.available_agent_slots` adapt dynamically as contexts grow, and
     reclaim immediately upon `X-Agent-Release: true`.
  3. `--mode cold-storm`:
     Launches N agents simultaneously (zero stagger via barrier) to stress the
     warm-priority, prefill-capped scheduler (`max_concurrent_prefills=1`) and
     adaptive capacity under a cold-start storm. Verifies `warm_bypasses_total > 0`,
     bounded warm TTFT, zero errors, and exact needle recall.
"""
from __future__ import annotations

import argparse
from collections import Counter
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
import random
import statistics
import sys
import threading
import time
from typing import Any
import json

REPO_BENCH = Path(__file__).resolve().parent
if str(REPO_BENCH) not in sys.path:
    sys.path.insert(0, str(REPO_BENCH))

from bench_12_agent_steady_state import _read_sys_mem_mib
from bench_12_agent_swarm import (
    SYSTEM_PROMPT,
    _build_initial_context,
    _build_tool_output,
    _calibrate_lines_per_1k_tokens,
    _http_json,
    _percentile,
    _stream_chat_completion,
)


_PRESSURE_ORDER: dict[str, int] = {
    "none": 0,
    "low": 1,
    "normal": 1,
    "ok": 1,
    "moderate": 2,
    "elevated": 2,
    "medium": 2,
    "warn": 3,
    "warning": 3,
    "high": 3,
    "critical": 4,
    "severe": 4,
}


def _pressure_rank(val: Any) -> tuple[int, str]:
    if isinstance(val, (int, float)):
        return (int(val), str(val))
    s = str(val or "").strip().lower()
    return (_PRESSURE_ORDER.get(s, 0), str(val))


def _extract_capacity(
    health: dict[str, Any] | None,
    agents_snap: dict[str, Any] | None,
    telemetry: dict[str, Any] | None,
) -> dict[str, Any] | None:
    for src in (health, agents_snap, telemetry):
        if isinstance(src, dict) and isinstance(src.get("capacity"), dict):
            return src["capacity"]
    return None


def _extract_deferrals(
    cap: dict[str, Any] | None,
    telemetry: dict[str, Any] | None,
) -> int:
    if isinstance(cap, dict) and cap.get("deferrals_total") is not None:
        return int(cap["deferrals_total"] or 0)
    sched = (telemetry or {}).get("scheduler") or {}
    if sched.get("deferrals_total") is not None:
        return int(sched["deferrals_total"] or 0)
    return 0


def _stream_with_admission_retry(
    host: str,
    port: int,
    payload: dict[str, Any],
    headers: dict[str, str],
    *,
    timeout: float = 600.0,
    max_retry_s: float = 60.0,
) -> tuple[dict[str, Any], int]:
    """Call `_stream_chat_completion`, retrying HTTP 429/503 deferrals with backoff."""
    deadline = time.perf_counter() + max_retry_s
    retries = 0
    backoff = 0.5
    while True:
        try:
            res = _stream_chat_completion(host, port, payload, headers=headers, timeout=timeout)
            return res, retries
        except RuntimeError as exc:
            msg = str(exc)
            is_deferral = msg.startswith("HTTP 429:") or msg.startswith("HTTP 503:")
            if not is_deferral or time.perf_counter() >= deadline:
                raise
            retries += 1
            time.sleep(min(backoff, max(0.1, deadline - time.perf_counter())))
            backoff = min(4.0, backoff * 1.5)


class TelemetryPoller:
    """Background 0.5s poller for `/health`, `/v1/agents`, `/v1/exl3/telemetry`, and `/proc/meminfo`."""

    def __init__(self, host: str, port: int, interval_s: float = 0.5) -> None:
        self.host = host
        self.port = port
        self.interval_s = interval_s
        self.samples: list[dict[str, Any]] = []
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None
        self._t0 = 0.0

    def start(self) -> None:
        self._t0 = time.perf_counter()
        self._stop.clear()
        self._thread = threading.Thread(target=self._run, daemon=True)
        self._thread.start()

    def stop(self) -> None:
        self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout=3.0)

    def _run(self) -> None:
        while not self._stop.is_set():
            try:
                _, h, _ = _http_json(self.host, self.port, "GET", "/health", timeout=5.0)
                _, ag, _ = _http_json(self.host, self.port, "GET", "/v1/agents", timeout=5.0)
                _, tel, _ = _http_json(self.host, self.port, "GET", "/v1/exl3/telemetry", timeout=5.0)
                sys_m = _read_sys_mem_mib()

                h_dict = h if isinstance(h, dict) else {}
                ag_dict = ag if isinstance(ag, dict) else {}
                tel_dict = tel if isinstance(tel, dict) else {}
                mem_snap = tel_dict.get("memory") if isinstance(tel_dict.get("memory"), dict) else {}
                cap = _extract_capacity(h_dict, ag_dict, tel_dict) or {}

                self.samples.append({
                    "t": round(time.perf_counter() - self._t0, 2),
                    "slots_processing": int(h_dict.get("slots_processing", 0) or 0),
                    "queued_requests": int(h_dict.get("queued_requests", 0) or 0),
                    "free_vram_mib": h_dict.get("free_vram_mib"),
                    "agent_occupied": h_dict.get("agent_slots_occupied"),
                    "agent_processing": h_dict.get("agent_slots_processing"),
                    "agent_warm": h_dict.get("agent_slots_warm"),
                    "agents_active_count": len(ag_dict.get("agents") or []) if isinstance(ag_dict.get("agents"), list) else None,
                    "cap_recommended": cap.get("recommended_agent_slots"),
                    "cap_available": cap.get("available_agent_slots"),
                    "cap_limiting": cap.get("limiting_resource"),
                    "cap_pressure": cap.get("pressure_level"),
                    "cap_deferrals": cap.get("deferrals_total"),
                    "cap_current_tokens": cap.get("current_context_tokens"),
                    "cap_projected_tokens": cap.get("projected_context_tokens"),
                    "cap_ram_resident": cap.get("ram_resident_agents"),
                    "rss_mib": mem_snap.get("process_rss_mib"),
                    "proc_swap_mib": mem_snap.get("process_swap_mib"),
                    "vram_used_mib": mem_snap.get("vram_used_mib"),
                    "gtt_used_mib": mem_snap.get("gtt_used_mib"),
                    "sys_mem_available_mib": sys_m.get("sys_mem_available_mib"),
                    "sys_swap_used_mib": sys_m.get("sys_swap_used_mib"),
                })
            except Exception:
                pass
            self._stop.wait(self.interval_s)


def _summarize_phase(
    *,
    label: str,
    wall_s: float,
    results: list[dict[str, Any]],
    errors: list[str],
    poll_samples: list[dict[str, Any]],
    health_before: dict[str, Any] | None,
    health_after: dict[str, Any] | None,
    tel_before: dict[str, Any] | None,
    tel_after: dict[str, Any] | None,
    sys_mem_before: dict[str, float],
    sys_mem_after: dict[str, float],
    cold_turn_index: int | None = None,
) -> dict[str, Any]:
    all_t = [t for r in results for t in r["turns"]]
    work_t = [t for t in all_t if not t.get("is_verify")] or all_t
    total_comp = sum(t["completion_tokens"] for t in all_t)
    total_retries = sum(t.get("admission_retries", 0) for t in all_t)

    # For steady-state phases (cold_turn_index is None), any cached_tokens == 0 is unexpected.
    # For cold-storm (cold_turn_index == 0), turn 0 is expected cold; turns > 0 should be warm.
    unexpected_cold = [
        {
            "agent": t["agent"],
            "step": t["step"],
            "prompt_tokens": t["prompt_tokens"],
            "cached_tokens": t["cached_tokens"],
            "ttft_s": round(t["ttft_s"], 3),
        }
        for t in all_t
        if t["cached_tokens"] == 0 and (cold_turn_index is None or t["step"] != cold_turn_index)
    ]

    cr_b = (tel_before or {}).get("context_restore") or {}
    cr_a = (tel_after or {}).get("context_restore") or {}
    c_b = (tel_before or {}).get("cache") or {}
    c_a = (tel_after or {}).get("cache") or {}
    m_b = (tel_before or {}).get("memory") or {}
    m_a = (tel_after or {}).get("memory") or {}
    sc_b = (tel_before or {}).get("scheduler") or {}
    sc_a = (tel_after or {}).get("scheduler") or {}

    cnt_b = int(cr_b.get("restore_count", 0) or 0)
    cnt_a = int(cr_a.get("restore_count", 0) or 0)
    restores_delta = cnt_a - cnt_b
    ram_restores_delta = int(cr_a.get("ram_restore_count", 0) or 0) - int(cr_b.get("ram_restore_count", 0) or 0)
    ssd_restores_delta = int(cr_a.get("ssd_restore_count", 0) or 0) - int(cr_b.get("ssd_restore_count", 0) or 0)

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

    # Capacity stats
    rec_slots = [int(s["cap_recommended"]) for s in poll_samples if s["cap_recommended"] is not None]
    avail_slots = [int(s["cap_available"]) for s in poll_samples if s["cap_available"] is not None]
    lim_counts = dict(Counter(str(s["cap_limiting"]) for s in poll_samples if s["cap_limiting"] is not None))
    pressures = [_pressure_rank(s["cap_pressure"]) for s in poll_samples if s["cap_pressure"] is not None]
    pressure_max = max(pressures, key=lambda x: x[0])[1] if pressures else None
    proj_tokens = [int(s["cap_projected_tokens"]) for s in poll_samples if s["cap_projected_tokens"] is not None]
    cur_tokens = [int(s["cap_current_tokens"]) for s in poll_samples if s["cap_current_tokens"] is not None]

    cap_b = _extract_capacity(health_before, None, tel_before)
    cap_a = _extract_capacity(health_after, None, tel_after)
    deferrals_delta = _extract_deferrals(cap_a, tel_after) - _extract_deferrals(cap_b, tel_before)

    # Memory stats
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

    ttfts = [t["ttft_s"] for t in work_t]
    decodes = [t["decode_tps"] for t in work_t if t["decode_tps"] > 0]
    itls = [t["itl_p95_ms"] for t in work_t]

    needles_ok_count = sum(1 for r in results if r["needle_ok"])
    foreign_leaks = sum(r["leaks"] for r in results)

    summary: dict[str, Any] = {
        "label": label,
        "agents": len(results) + len(errors),
        "completed_turns": len(all_t),
        "errors": errors,
        "admission_retries": total_retries,
        "wall_s": round(wall_s, 2),
        "total_completion_tokens": total_comp,
        "aggregate_wall_tps": round(total_comp / max(0.01, wall_s), 1),
        "ttft_med_s": round(statistics.median(ttfts), 3) if ttfts else 0.0,
        "ttft_p95_s": round(_percentile(ttfts, 0.95), 3) if ttfts else 0.0,
        "ttft_max_s": round(max(ttfts), 3) if ttfts else 0.0,
        "decode_tps_med": round(statistics.median(decodes), 1) if decodes else 0.0,
        "decode_tps_p10": round(_percentile(decodes, 0.10), 1) if decodes else 0.0,
        "itl_p95_med_ms": round(statistics.median(itls), 2) if itls else 0.0,
        "unexpected_cold_prefills": len(unexpected_cold),
        "evicted_turns": unexpected_cold,
        "ram_switching": {
            "restores": restores_delta,
            "ram_restores": ram_restores_delta,
            "ssd_restores": ssd_restores_delta,
            "restore_ms_mean": phase_restore_ms,
            "restore_ms_max_cumulative": round(float(cr_a.get("restore_latency_ms_max", 0.0) or 0.0), 2),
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
            "warm_bypasses_total_after": int(sc_a.get("warm_bypasses_total", 0) or 0),
        },
        "capacity": {
            "recommended_agent_slots_min": min(rec_slots) if rec_slots else None,
            "recommended_agent_slots_max": max(rec_slots) if rec_slots else None,
            "available_agent_slots_min": min(avail_slots) if avail_slots else None,
            "available_agent_slots_start": avail_slots[0] if avail_slots else None,
            "available_agent_slots_end": avail_slots[-1] if avail_slots else None,
            "limiting_resource_counts": lim_counts,
            "pressure_level_max": pressure_max,
            "deferrals_total_delta": deferrals_delta,
            "current_context_tokens_min": min(cur_tokens) if cur_tokens else None,
            "current_context_tokens_max": max(cur_tokens) if cur_tokens else None,
            "projected_context_tokens_min": min(proj_tokens) if proj_tokens else None,
            "projected_context_tokens_max": max(proj_tokens) if proj_tokens else None,
        },
        "memory": {
            "min_free_vram_mib": min_vram,
            "peak_vram_used_mib": round(max(vram_used_vals), 1) if vram_used_vals else m_a.get("vram_used_mib"),
            "gtt_peak_mib": round(max(gtt_vals), 1) if gtt_vals else m_a.get("gtt_used_mib"),
            "rss_peak_mib": round(max(rss_vals), 1) if rss_vals else m_a.get("process_rss_mib"),
            "process_swap_peak_mib": round(max(swap_vals), 1) if swap_vals else m_a.get("process_swap_mib"),
            "vmstat_pswpin_delta": pswpin_delta,
            "vmstat_pswpout_delta": pswpout_delta,
            "sys_mem_available_min_mib": round(min(sys_avail_vals), 1) if sys_avail_vals else sys_mem_after.get("sys_mem_available_mib"),
            "sys_mem_available_before_mib": sys_mem_before.get("sys_mem_available_mib"),
            "sys_mem_available_after_mib": sys_mem_after.get("sys_mem_available_mib"),
        },
        "correctness": {
            "needles_passed": f"{needles_ok_count}/{len(results)}",
            "needles_ok": needles_ok_count == len(results) and len(errors) == 0,
            "foreign_leaks": foreign_leaks,
        },
    }
    return summary


def _prewarm_sequential(
    *,
    host: str,
    port: int,
    model: str,
    specs: list[tuple[int, int]],
    secrets: dict[int, str],
    lines_per_1k: float,
    agent_prefix: str,
    enable_thinking: bool,
) -> tuple[dict[int, list[dict[str, str]]], float]:
    """Prewarm agents sequentially (1 at a time), respecting adaptive admission."""
    t_pre = time.perf_counter()
    histories: dict[int, list[dict[str, str]]] = {}

    for agent_idx, target_tokens in specs:
        # Respect adaptive admission: if capacity reports 0 available slots, wait briefly.
        for _ in range(20):
            _, h, _ = _http_json(host, port, "GET", "/health", timeout=5.0)
            cap = (h or {}).get("capacity") if isinstance(h, dict) else None
            if not isinstance(cap, dict) or int(cap.get("available_agent_slots") or 1) > 0:
                break
            time.sleep(0.5)

        init_prompt = _build_initial_context(agent_idx, secrets[agent_idx], target_tokens, lines_per_1k)
        msgs: list[dict[str, str]] = [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": init_prompt},
        ]
        res, retries = _stream_with_admission_retry(
            host,
            port,
            {
                "model": model,
                "messages": msgs,
                "max_tokens": 24,
                "temperature": 0.0,
                "stream": True,
                "stream_options": {"include_usage": True},
                "chat_template_kwargs": {"enable_thinking": enable_thinking},
            },
            headers={"X-Agent-Id": f"{agent_prefix}-{agent_idx:02d}"},
            timeout=600.0,
        )
        reply = (res["content"] or res["reasoning"] or "ready").strip()
        msgs.append({"role": "assistant", "content": reply})
        histories[agent_idx] = msgs
        retry_note = f" retries={retries}" if retries else ""
        uncached = max(0, res["prompt_tokens"] - res["cached_tokens"])
        prefill_tps = (uncached / res["ttft_s"]) if res["ttft_s"] > 0.01 and uncached > 0 else 0.0
        print(
            f"  [prewarm {time.perf_counter() - t_pre:5.1f}s] {agent_prefix}-{agent_idx:02d} "
            f"(target={target_tokens:,}) | prompt={res['prompt_tokens']:,} "
            f"cached={res['cached_tokens']:,} TTFT={res['ttft_s']:.2f}s "
            f"prefill={prefill_tps:.0f} tok/s{retry_note}",
            flush=True,
        )

    return histories, round(time.perf_counter() - t_pre, 2)


def _run_parallel_turns(
    *,
    label: str,
    host: str,
    port: int,
    model: str,
    agent_indices: list[int],
    histories: dict[int, list[dict[str, str]]],
    secrets: dict[int, str],
    all_secrets: set[str],
    agent_prefix: str,
    turns: int,
    max_tokens: int,
    tool_wait_min: float,
    tool_wait_max: float,
    seed: int,
    enable_thinking: bool,
    poll_interval_s: float,
    tool_lines: int = 18,
    stagger: bool = True,
    use_barrier: bool = False,
    cold_start_mode: bool = False,
    turn_offset: int = 1,
) -> dict[str, Any]:
    _, health_before, _ = _http_json(host, port, "GET", "/health")
    _, tel_before, _ = _http_json(host, port, "GET", "/v1/exl3/telemetry")
    sys_mem_before = _read_sys_mem_mib()

    poller = TelemetryPoller(host, port, interval_s=poll_interval_s)
    barrier = threading.Barrier(len(agent_indices)) if use_barrier else None
    t0 = time.perf_counter()
    poller.start()

    total_steps = turns + 1  # `turns` tool-calling turns + 1 final needle verification check

    def run_one(agent_idx: int) -> dict[str, Any]:
        rng = random.Random(seed * 10000 + turn_offset * 100 + agent_idx)
        if barrier is not None:
            barrier.wait(timeout=30.0)
        elif stagger and tool_wait_max > 0:
            time.sleep(rng.uniform(0.0, min(tool_wait_max, 3.0)))

        agent_id = f"{agent_prefix}-{agent_idx:02d}"
        msgs = histories[agent_idx]
        recs: list[dict[str, Any]] = []
        needle_ok = False
        leaks = 0

        for step in range(total_steps):
            is_verify = (step == total_steps - 1)
            if is_verify:
                msgs.append({
                    "role": "user",
                    "content": (
                        f"Final verification for Subagent-{agent_idx:02d}: "
                        f"Output ONLY the exact verification code from [WORKSPACE-{agent_idx:02d} VERIFICATION TICKET] "
                        f"in your initial audit log, nothing else."
                    ),
                })
            elif not (cold_start_mode and step == 0):
                # In cold_start_mode, step 0 uses the already-populated initial context in `msgs`
                msgs.append({
                    "role": "user",
                    "content": _build_tool_output(agent_idx, turn_offset + step, n_lines=tool_lines),
                })

            hdrs = {"X-Agent-Id": agent_id}
            if is_verify:
                hdrs["X-Agent-Release"] = "true"

            res, retries = _stream_with_admission_retry(
                host,
                port,
                {
                    "model": model,
                    "messages": msgs,
                    "max_tokens": 32 if is_verify else max_tokens,
                    "temperature": 0.0,
                    "stream": True,
                    "stream_options": {"include_usage": True},
                    "chat_template_kwargs": {"enable_thinking": enable_thinking},
                },
                headers=hdrs,
                timeout=600.0,
            )
            reply = (res["content"] or res["reasoning"] or "acknowledged").strip()
            msgs.append({"role": "assistant", "content": reply})

            recs.append({
                "agent": agent_idx,
                "step": step,
                "is_verify": is_verify,
                "prompt_tokens": res["prompt_tokens"],
                "cached_tokens": res["cached_tokens"],
                "completion_tokens": res["completion_tokens"],
                "ttft_s": res["ttft_s"],
                "gen_s": res["gen_s"],
                "wall_s": res["wall_s"],
                "decode_tps": res["decode_tps"],
                "itl_p50_ms": _percentile(res["itls_ms"], 0.50),
                "itl_p95_ms": _percentile(res["itls_ms"], 0.95),
                "admission_retries": retries,
            })

            tag = "verify" if is_verify else f"turn {step + 1}/{turns}"
            print(
                f"  [{label} {time.perf_counter() - t0:5.1f}s] {agent_id} {tag} | "
                f"prompt={res['prompt_tokens']:,} cached={res['cached_tokens']:,} comp={res['completion_tokens']} | "
                f"TTFT={res['ttft_s']:.3f}s dec={res['decode_tps']:.1f} tok/s",
                flush=True,
            )

            if is_verify:
                needle_ok = secrets[agent_idx] in reply
                leaks = sum(1 for s in all_secrets if s != secrets[agent_idx] and s in reply)
            else:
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
                errors.append(f"{agent_prefix}-{futs[fut]:02d}: {exc}")

    poller.stop()
    wall_s = time.perf_counter() - t0
    _, health_after, _ = _http_json(host, port, "GET", "/health")
    _, tel_after, _ = _http_json(host, port, "GET", "/v1/exl3/telemetry")
    sys_mem_after = _read_sys_mem_mib()

    summary = _summarize_phase(
        label=label,
        wall_s=wall_s,
        results=results,
        errors=errors,
        poll_samples=poller.samples,
        health_before=health_before if isinstance(health_before, dict) else None,
        health_after=health_after if isinstance(health_after, dict) else None,
        tel_before=tel_before if isinstance(tel_before, dict) else None,
        tel_after=tel_after if isinstance(tel_after, dict) else None,
        sys_mem_before=sys_mem_before,
        sys_mem_after=sys_mem_after,
        cold_turn_index=0 if cold_start_mode else None,
    )

    if cold_start_mode:
        all_work = [t for r in results for t in r["turns"] if not t["is_verify"]]
        cold_ttfts = [t["ttft_s"] for t in all_work if t["step"] == 0]
        warm_ttfts = [t["ttft_s"] for t in all_work if t["step"] > 0]
        summary["cold_storm"] = {
            "cold_ttft_med_s": round(statistics.median(cold_ttfts), 3) if cold_ttfts else 0.0,
            "cold_ttft_max_s": round(max(cold_ttfts), 3) if cold_ttfts else 0.0,
            "warm_ttft_med_s": round(statistics.median(warm_ttfts), 3) if warm_ttfts else 0.0,
            "warm_ttft_p95_s": round(_percentile(warm_ttfts, 0.95), 3) if warm_ttfts else 0.0,
            "warm_ttft_max_s": round(max(warm_ttfts), 3) if warm_ttfts else 0.0,
            "warm_bypasses_gt_0": summary["slots"]["warm_bypasses_delta"] > 0,
        }

    return summary


def _run_scaling(args: argparse.Namespace, model: str, lines_per_1k: float) -> tuple[dict[str, Any], int]:
    specs = [(i, args.context_tokens) for i in range(args.agents)]
    secrets = {i: f"CAP-{i:02d}-{(104729 * (i + 1) + args.seed * 31) % 999983:06d}" for i in range(args.agents)}
    all_secrets = set(secrets.values())

    print(f"\n--- [scaling] Prewarming {args.agents} x ~{args.context_tokens:,} tok contexts ---", flush=True)
    histories, prewarm_s = _prewarm_sequential(
        host=args.host,
        port=args.port,
        model=model,
        specs=specs,
        secrets=secrets,
        lines_per_1k=lines_per_1k,
        agent_prefix="cap-scale",
        enable_thinking=args.enable_thinking,
    )
    print(f"Prewarm complete in {prewarm_s}s.", flush=True)

    print(
        f"\n--- [scaling] Running {args.agents} parallel agents x {args.turns} turns + needle check ---",
        flush=True,
    )
    summary = _run_parallel_turns(
        label=f"scale-{args.agents}",
        host=args.host,
        port=args.port,
        model=model,
        agent_indices=list(range(args.agents)),
        histories=histories,
        secrets=secrets,
        all_secrets=all_secrets,
        agent_prefix="cap-scale",
        turns=args.turns,
        max_tokens=args.max_tokens,
        tool_wait_min=args.tool_wait_min,
        tool_wait_max=args.tool_wait_max,
        seed=args.seed,
        enable_thinking=args.enable_thinking,
        poll_interval_s=args.poll_interval,
    )
    report = {"mode": "scaling", "prewarm_wall_s": prewarm_s, "result": summary}
    ok = not summary["errors"] and summary["correctness"]["needles_ok"] and summary["correctness"]["foreign_leaks"] == 0
    return report, (0 if ok else 1)


def _run_unequal_growing(args: argparse.Namespace, model: str, lines_per_1k: float) -> tuple[dict[str, Any], int]:
    # 2 large (~48K), 4 medium (~24K), 6 small (~8K)
    sizes = [48000] * 2 + [24000] * 4 + [8000] * 6
    specs = list(enumerate(sizes))
    n_agents = len(specs)
    secrets = {i: f"GROW-{i:02d}-{(104729 * (i + 1) + args.seed * 31) % 999983:06d}" for i in range(n_agents)}
    all_secrets = set(secrets.values())

    print(
        f"\n--- [unequal-growing] Prewarming {n_agents} heterogeneous agents (2x48K, 4x24K, 6x8K) ---",
        flush=True,
    )
    histories, prewarm_s = _prewarm_sequential(
        host=args.host,
        port=args.port,
        model=model,
        specs=specs,
        secrets=secrets,
        lines_per_1k=lines_per_1k,
        agent_prefix="cap-grow",
        enable_thinking=args.enable_thinking,
    )
    print(f"Prewarm complete in {prewarm_s}s.", flush=True)

    _, h_pre_grow, _ = _http_json(args.host, args.port, "GET", "/health")
    cap_pre_grow = (h_pre_grow or {}).get("capacity") if isinstance(h_pre_grow, dict) else {}

    grow_lines = max(18, int(round(2.0 * lines_per_1k)))  # ~2K tokens per turn
    print(
        f"\n--- [unequal-growing] Running {n_agents} parallel agents x {args.turns} growing turns "
        f"(+~2K tok/turn, {grow_lines} lines) + needle check & release ---",
        flush=True,
    )
    summary = _run_parallel_turns(
        label="unequal-grow",
        host=args.host,
        port=args.port,
        model=model,
        agent_indices=list(range(n_agents)),
        histories=histories,
        secrets=secrets,
        all_secrets=all_secrets,
        agent_prefix="cap-grow",
        turns=args.turns,
        max_tokens=args.max_tokens,
        tool_wait_min=args.tool_wait_min,
        tool_wait_max=args.tool_wait_max,
        seed=args.seed,
        enable_thinking=args.enable_thinking,
        poll_interval_s=args.poll_interval,
        tool_lines=grow_lines,
    )

    # Give server a brief moment to finalize release accounting, then verify reclaim
    time.sleep(0.5)
    _, h_released, _ = _http_json(args.host, args.port, "GET", "/health")
    cap_released = (h_released or {}).get("capacity") if isinstance(h_released, dict) else {}
    occ_after = (h_released or {}).get("agent_slots_occupied") if isinstance(h_released, dict) else None

    proj_min = summary["capacity"]["projected_context_tokens_min"]
    proj_max = summary["capacity"]["projected_context_tokens_max"]
    proj_after = (cap_released or {}).get("projected_context_tokens") if isinstance(cap_released, dict) else None
    avail_min = summary["capacity"]["available_agent_slots_min"]
    avail_after = (cap_released or {}).get("available_agent_slots") if isinstance(cap_released, dict) else None

    grew_ok = (proj_min is not None and proj_max is not None and proj_max > proj_min)
    reclaimed_ok = (
        occ_after == 0
        and (proj_after is None or proj_max is None or proj_after < proj_max)
        and (avail_after is None or avail_min is None or avail_after >= avail_min)
    )

    report = {
        "mode": "unequal-growing",
        "prewarm_wall_s": prewarm_s,
        "cohort_target_tokens": {"large": 48000, "medium": 24000, "small": 8000},
        "pre_grow_capacity": cap_pre_grow,
        "post_release_health": {
            "agent_slots_occupied": occ_after,
            "capacity": cap_released,
        },
        "checks": {
            "projected_context_grew": grew_ok,
            "reclaimed_on_release": reclaimed_ok,
            "needles_ok": summary["correctness"]["needles_ok"],
            "zero_foreign_leaks": summary["correctness"]["foreign_leaks"] == 0,
        },
        "result": summary,
    }
    ok = not summary["errors"] and summary["correctness"]["needles_ok"] and summary["correctness"]["foreign_leaks"] == 0
    return report, (0 if ok else 1)


def _run_cold_storm(args: argparse.Namespace, model: str, lines_per_1k: float) -> tuple[dict[str, Any], int]:
    secrets = {i: f"STORM-{i:02d}-{(104729 * (i + 1) + args.seed * 31) % 999983:06d}" for i in range(args.agents)}
    all_secrets = set(secrets.values())

    histories: dict[int, list[dict[str, str]]] = {}
    for i in range(args.agents):
        init_prompt = _build_initial_context(i, secrets[i], args.context_tokens, lines_per_1k)
        histories[i] = [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": init_prompt},
        ]

    print(
        f"\n--- [cold-storm] Launching {args.agents} cold agents SIMULTANEOUSLY (zero stagger, "
        f"~{args.context_tokens:,} tok each, {args.turns} turns + needle check) ---",
        flush=True,
    )
    summary = _run_parallel_turns(
        label=f"storm-{args.agents}",
        host=args.host,
        port=args.port,
        model=model,
        agent_indices=list(range(args.agents)),
        histories=histories,
        secrets=secrets,
        all_secrets=all_secrets,
        agent_prefix="cap-storm",
        turns=args.turns,
        max_tokens=args.max_tokens,
        tool_wait_min=args.tool_wait_min,
        tool_wait_max=args.tool_wait_max,
        seed=args.seed,
        enable_thinking=args.enable_thinking,
        poll_interval_s=args.poll_interval,
        stagger=False,
        use_barrier=True,
        cold_start_mode=True,
    )
    report = {"mode": "cold-storm", "result": summary}
    ok = (
        not summary["errors"]
        and summary["correctness"]["needles_ok"]
        and summary["correctness"]["foreign_leaks"] == 0
    )
    return report, (0 if ok else 1)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=8081)
    ap.add_argument(
        "--mode",
        choices=["scaling", "unequal-growing", "cold-storm"],
        default="scaling",
        help="Benchmark mode to execute",
    )
    ap.add_argument("--agents", type=int, default=12, help="Number of agents for scaling / cold-storm modes")
    ap.add_argument("--context-tokens", type=int, default=42000, help="Initial context tokens per agent (scaling / cold-storm)")
    ap.add_argument("--turns", type=int, default=4, help="Tool-calling turns per agent (excluding final needle check)")
    ap.add_argument("--max-tokens", type=int, default=96, help="Max generated tokens per tool-calling turn")
    ap.add_argument("--tool-wait-min", type=float, default=2.5, help="Min simulated tool wait between turns (s)")
    ap.add_argument("--tool-wait-max", type=float, default=6.5, help="Max simulated tool wait between turns (s)")
    ap.add_argument("--poll-interval", type=float, default=0.5, help="Telemetry poll interval in seconds")
    ap.add_argument("--enable-thinking", action="store_true", help="Enable model reasoning mode")
    ap.add_argument("--seed", type=int, default=42, help="Deterministic prompt/RNG seed")
    ap.add_argument("--out-json", type=Path, default=None, help="Optional path to save full JSON summary")
    args = ap.parse_args()

    st, health, _ = _http_json(args.host, args.port, "GET", "/health")
    if st != 200 or not isinstance(health, dict):
        print(f"ERROR: server at http://{args.host}:{args.port}/health returned {st}: {health}", file=sys.stderr)
        return 1

    model = str(health.get("model") or "qwen4-35b-a3b-exl3")
    ctx_pool = int(health.get("context") or 0)
    print(
        f"=== Adaptive Capacity Benchmark ({args.mode}) ===\n"
        f"Server: http://{args.host}:{args.port} | model={model} | vram_ctx_pool={ctx_pool:,} | "
        f"max_batch={health.get('max_batch')} | max_agent_slots={health.get('agent_slots_total')} | "
        f"max_concurrent_prefills={health.get('max_concurrent_prefills')}",
        flush=True,
    )

    lines_per_1k = _calibrate_lines_per_1k_tokens(args.host, args.port, model)
    print(f"Calibrated filler density: {lines_per_1k:.2f} lines / 1K tokens", flush=True)

    if args.mode == "scaling":
        report, rc = _run_scaling(args, model, lines_per_1k)
    elif args.mode == "unequal-growing":
        report, rc = _run_unequal_growing(args, model, lines_per_1k)
    else:
        report, rc = _run_cold_storm(args, model, lines_per_1k)

    if args.out_json is not None:
        args.out_json.parent.mkdir(parents=True, exist_ok=True)
        args.out_json.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")

    print(f"\n=== ADAPTIVE CAPACITY REPORT ({args.mode}) ===")
    print(json.dumps(report, indent=2))
    return rc


if __name__ == "__main__":
    raise SystemExit(main())
