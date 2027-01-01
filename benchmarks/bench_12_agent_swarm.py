#!/usr/bin/env python3
"""Real-world 12-agent parallel workload benchmark with simulated tool-call waits & RAM switching.

Exercises an OpenAI-compatible `exl3-rdna4` HTTP server (`http://127.0.0.1:8081` by default)
with N concurrent coding agents (default: 12) running multi-turn tool-calling loops:
  - Shared coding-agent system prompt + unique per-agent codebase context sized so
    N * context_tokens > VRAM KV pool (triggering real VRAM <-> RAM switching).
  - Embedded unique per-agent verification token tested on the final turn to verify
    exact long-context recall and zero cross-agent cache leaks across RAM switches.
  - Realistic jittered async tool-execution pauses between turns so GPU active batch
    slots (`slots_processing`) fluctuate while all N agents remain logically live.
  - Background polling of `/health` and `/v1/exl3/telemetry` (plus `/v1/agents` when
    supported) to measure GPU slot utilization, logical agent occupancy, RAM/GDN
    context restore latency, VRAM/GTT stability, TTFT, ITL, and throughput.
"""
from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
import http.client
import json
import random
import statistics
import sys
import threading
import time
from typing import Any
import urllib.parse


SYSTEM_PROMPT = (
    "You are an autonomous software engineering subagent working inside an isolated "
    "repository workspace. Follow instructions carefully, inspect tool outputs, track "
    "the workspace verification ticket recorded in your context, and keep replies concise."
)


def _http_json(
    host: str,
    port: int,
    method: str,
    path: str,
    payload: dict[str, Any] | None = None,
    headers: dict[str, str] | None = None,
    timeout: float = 30.0,
) -> tuple[int, Any, dict[str, str]]:
    conn = http.client.HTTPConnection(host, port, timeout=timeout)
    hdrs = dict(headers or {})
    body: bytes | None = None
    if payload is not None:
        body = json.dumps(payload).encode("utf-8")
        hdrs["Content-Type"] = "application/json"
        hdrs["Content-Length"] = str(len(body))
    try:
        conn.request(method, path, body, hdrs)
        res = conn.getresponse()
        raw = res.read().decode("utf-8", errors="replace")
        try:
            parsed = json.loads(raw) if raw else None
        except json.JSONDecodeError:
            parsed = raw
        return res.status, parsed, dict(res.getheaders())
    finally:
        conn.close()


def _stream_chat_completion(
    host: str,
    port: int,
    payload: dict[str, Any],
    headers: dict[str, str],
    timeout: float = 600.0,
) -> dict[str, Any]:
    """Send a streaming /v1/chat/completions SSE request and measure TTFT, ITL, and tokens."""
    body = json.dumps(payload).encode("utf-8")
    hdrs = {
        "Content-Type": "application/json",
        "Content-Length": str(len(body)),
        **headers,
    }
    conn = http.client.HTTPConnection(host, port, timeout=timeout)
    t_start = time.perf_counter()
    first_tok_t: float | None = None
    last_tok_t: float | None = None
    itls_ms: list[float] = []
    content_parts: list[str] = []
    reasoning_parts: list[str] = []
    usage: dict[str, Any] = {}
    chunk_count = 0
    resp_headers: dict[str, str] = {}
    try:
        conn.request("POST", "/v1/chat/completions", body, hdrs)
        res = conn.getresponse()
        resp_headers = dict(res.getheaders())
        if res.status != 200:
            err_body = res.read().decode("utf-8", errors="replace")
            raise RuntimeError(f"HTTP {res.status}: {err_body[:300]}")

        while True:
            raw_line = res.readline()
            if not raw_line:
                break
            line = raw_line.decode("utf-8", errors="replace").strip()
            if not line or not line.startswith("data:"):
                continue
            data_str = line[5:].strip()
            if data_str == "[DONE]":
                break
            ev = json.loads(data_str)
            if ev.get("usage"):
                usage = ev["usage"]
            choices = ev.get("choices") or []
            if not choices:
                continue
            delta = choices[0].get("delta") or {}
            text_piece = delta.get("content") or ""
            reason_piece = delta.get("reasoning_content") or ""
            if text_piece:
                content_parts.append(text_piece)
            if reason_piece:
                reasoning_parts.append(reason_piece)
            if text_piece or reason_piece:
                now = time.perf_counter()
                if first_tok_t is None:
                    first_tok_t = now
                elif last_tok_t is not None:
                    itls_ms.append((now - last_tok_t) * 1000.0)
                last_tok_t = now
                chunk_count += 1
    finally:
        conn.close()

    t_end = time.perf_counter()
    ttft_s = (first_tok_t - t_start) if first_tok_t is not None else (t_end - t_start)
    gen_s = (t_end - first_tok_t) if first_tok_t is not None else 0.0
    comp_tokens = int(usage.get("completion_tokens") or chunk_count)
    prompt_tokens = int(usage.get("prompt_tokens") or 0)
    cached_tokens = int(
        (usage.get("prompt_tokens_details") or {}).get("cached_tokens")
        or usage.get("cached_tokens")
        or 0
    )
    decode_tps = (max(0, comp_tokens - 1) / gen_s) if gen_s > 0.01 and comp_tokens > 1 else 0.0
    return {
        "wall_s": t_end - t_start,
        "ttft_s": ttft_s,
        "gen_s": gen_s,
        "prompt_tokens": prompt_tokens,
        "cached_tokens": cached_tokens,
        "completion_tokens": comp_tokens,
        "decode_tps": decode_tps,
        "itls_ms": itls_ms,
        "content": "".join(content_parts),
        "reasoning": "".join(reasoning_parts),
        "response_agent_id": resp_headers.get("X-Agent-Id"),
    }


def _percentile(vals: list[float], q: float) -> float:
    if not vals:
        return 0.0
    s = sorted(vals)
    idx = min(len(s) - 1, max(0, int(round((len(s) - 1) * q))))
    return s[idx]


def _make_filler_line(agent_idx: int, line_idx: int) -> str:
    """Unique deterministic codebase/diagnostic log line per agent (zero cross-agent prefix sharing)."""
    mod = f"svc_{agent_idx:02d}_mod_{(line_idx * 7 + agent_idx) % 41:02d}"
    fn = f"handle_batch_{(line_idx * 13 + agent_idx * 5) % 97:03d}"
    lat = 110 + ((line_idx * 19 + agent_idx * 29) % 430)
    err = (line_idx + agent_idx) % 17 == 0
    return (
        f"[ws-{agent_idx:02d} line={line_idx:05d}] module={mod} fn={fn} "
        f"shard={(line_idx * (agent_idx + 3)) % 991} latency_us={lat} "
        f"retry={int(err)} checksum={(line_idx * 2654435761 + agent_idx * 97) & 0xFFFF:04x}\n"
    )


def _calibrate_lines_per_1k_tokens(host: str, port: int, model: str) -> float:
    """Probe exact tokenizer ratio on 64 filler lines so we hit the target context accurately."""
    sample = "".join(_make_filler_line(99, k) for k in range(64))
    res = _stream_chat_completion(
        host,
        port,
        {
            "model": model,
            "messages": [
                {"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user", "content": sample + "\nReply with OK."},
            ],
            "max_tokens": 4,
            "temperature": 0.0,
            "stream": True,
            "stream_options": {"include_usage": True},
        },
        headers={"X-Agent-Id": "bench-calibrator", "X-Agent-Release": "true"},
        timeout=120.0,
    )
    toks = max(100, res["prompt_tokens"] - 40)
    return 64.0 / (toks / 1000.0)


def _build_initial_context(agent_idx: int, secret_code: str, target_tokens: int, lines_per_1k: float) -> str:
    n_lines = max(10, int(round((target_tokens / 1000.0) * lines_per_1k)))
    needle_pos = int(n_lines * 0.45)
    header = (
        f"Workspace Brief for Subagent-{agent_idx:02d} (isolated repository shard-{agent_idx:02d}).\n"
        f"Important: Memorize the workspace verification ticket embedded in the audit log below.\n\n"
    )
    before = "".join(_make_filler_line(agent_idx, k) for k in range(needle_pos))
    needle = (
        f"\n[WORKSPACE-{agent_idx:02d} VERIFICATION TICKET] "
        f"Subagent-{agent_idx:02d} exact verification code is: {secret_code}\n\n"
    )
    after = "".join(_make_filler_line(agent_idx, k) for k in range(needle_pos, n_lines))
    prompt = (
        f"Task for Subagent-{agent_idx:02d} (Turn 1): Summarize in 2 short bullet points what module "
        f"pattern appears in shard-{agent_idx:02d} and state what file you would inspect next."
    )
    return header + before + needle + after + "\n" + prompt


def _build_tool_output(agent_idx: int, turn_idx: int, n_lines: int = 18) -> str:
    body = "".join(
        f"tool_result[ws-{agent_idx:02d} t={turn_idx} row={k:02d}]: "
        f"test_case_{(k * 7 + agent_idx) % 53:02d} status={'FAIL' if k == 3 else 'PASS'} "
        f"dur_ms={18 + ((k * 11 + turn_idx * 5) % 95)}\n"
        for k in range(n_lines)
    )
    return (
        f"[Tool Output #{turn_idx} from run_tests on shard-{agent_idx:02d}]\n"
        f"{body}\n"
        f"Analyze the failure briefly in 2 sentences and propose the next check."
    )


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=8081)
    ap.add_argument("--agents", type=int, default=12, help="Number of parallel subagents")
    ap.add_argument("--turns", type=int, default=4, help="Turns per agent (turn 0 cold + turns 1..T-1 warm)")
    ap.add_argument("--context-tokens", type=int, default=42000, help="Target initial context tokens per agent")
    ap.add_argument("--max-tokens", type=int, default=96, help="Max generated tokens per turn")
    ap.add_argument("--tool-wait-min", type=float, default=2.5, help="Min simulated tool wait between turns (s)")
    ap.add_argument("--tool-wait-max", type=float, default=6.5, help="Max simulated tool wait between turns (s)")
    ap.add_argument("--stagger-s", type=float, default=0.35, help="Initial arrival stagger per agent (s)")
    ap.add_argument("--enable-thinking", action="store_true", help="Enable model reasoning mode (default: off for concise turns)")
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    # 1. Inspect live server baseline
    st, health_before, _ = _http_json(args.host, args.port, "GET", "/health")
    if st != 200 or not isinstance(health_before, dict):
        print(f"ERROR: server at http://{args.host}:{args.port}/health returned {st}: {health_before}", file=sys.stderr)
        return 1
    _, tel_before, _ = _http_json(args.host, args.port, "GET", "/v1/exl3/telemetry")
    model = str(health_before.get("model") or "qwen4-35b-a3b-exl3")
    ctx_pool = int(health_before.get("context") or 0)
    max_batch = int(health_before.get("max_batch") or 0)
    has_agent_slots_api = "agent_slots" in health_before

    print(
        f"=== 12-Agent Real-World Swarm Benchmark ===\n"
        f"Server: http://{args.host}:{args.port} | model={model} | vram_ctx_pool={ctx_pool:,} | "
        f"max_batch={max_batch} | agent_slots_api={'yes' if has_agent_slots_api else 'no (older running server)'}\n"
        f"Workload: {args.agents} agents x {args.turns} turns | ~{args.context_tokens:,} init tok/agent "
        f"(total working set ~{args.agents * args.context_tokens:,} tok vs {ctx_pool:,} VRAM) | "
        f"tool wait {args.tool_wait_min:.1f}-{args.tool_wait_max:.1f}s | max_tokens={args.max_tokens}",
        flush=True,
    )

    lines_per_1k = _calibrate_lines_per_1k_tokens(args.host, args.port, model)
    print(f"Calibrated filler density: {lines_per_1k:.2f} lines / 1K tokens", flush=True)

    # Re-read baseline telemetry AFTER calibration probe so deltas reflect only the 12-agent swarm
    _, tel_before, _ = _http_json(args.host, args.port, "GET", "/v1/exl3/telemetry")

    secrets = {i: f"SWARM-{i:02d}-{(104729 * (i + 1) + args.seed * 31) % 999983:06d}" for i in range(args.agents)}
    all_secrets = set(secrets.values())

    # Track live client-side agent states so we can compare GPU active vs logically live agents
    state_lock = threading.Lock()
    client_states: dict[int, str] = {}  # "processing" | "tool_wait" | "done"
    poll_samples: list[dict[str, Any]] = []
    stop_poll = threading.Event()

    def poller():
        while not stop_poll.is_set():
            try:
                _, h, _ = _http_json(args.host, args.port, "GET", "/health", timeout=5.0)
                with state_lock:
                    c_proc = sum(1 for v in client_states.values() if v == "processing")
                    c_wait = sum(1 for v in client_states.values() if v == "tool_wait")
                    c_live = c_proc + c_wait
                if isinstance(h, dict):
                    poll_samples.append({
                        "t": time.perf_counter(),
                        "slots_processing": int(h.get("slots_processing", 0) or 0),
                        "slots_idle": int(h.get("slots_idle", 0) or 0),
                        "free_vram_mib": h.get("free_vram_mib"),
                        "server_agent_occupied": h.get("agent_slots_occupied"),
                        "server_agent_warm": h.get("agent_slots_warm"),
                        "client_live_agents": c_live,
                        "client_processing": c_proc,
                        "client_tool_wait": c_wait,
                    })
            except Exception:
                pass
            stop_poll.wait(0.5)

    poll_thread = threading.Thread(target=poller, daemon=True)
    t_wall_start = time.perf_counter()
    poll_thread.start()

    def run_agent(agent_idx: int) -> dict[str, Any]:
        rng = random.Random(args.seed * 1000 + agent_idx)
        agent_id = f"swarm-agent-{agent_idx:02d}"
        if args.stagger_s > 0:
            time.sleep(agent_idx * args.stagger_s)

        init_prompt = _build_initial_context(agent_idx, secrets[agent_idx], args.context_tokens, lines_per_1k)
        messages: list[dict[str, str]] = [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": init_prompt},
        ]
        turn_records: list[dict[str, Any]] = []
        needle_passed = False
        foreign_leaks = 0

        for turn in range(args.turns):
            is_final = (turn == args.turns - 1)
            if turn > 0:
                if is_final:
                    messages.append({
                        "role": "user",
                        "content": (
                            f"Final verification for Subagent-{agent_idx:02d}: "
                            f"Output ONLY the exact verification code from [WORKSPACE-{agent_idx:02d} VERIFICATION TICKET] "
                            f"in your initial audit log, nothing else."
                        ),
                    })
                else:
                    messages.append({"role": "user", "content": _build_tool_output(agent_idx, turn)})

            with state_lock:
                client_states[agent_idx] = "processing"

            hdrs = {"X-Agent-Id": agent_id}
            if is_final:
                hdrs["X-Agent-Release"] = "true"

            res = _stream_chat_completion(
                args.host,
                args.port,
                {
                    "model": model,
                    "messages": messages,
                    "max_tokens": 32 if is_final else args.max_tokens,
                    "temperature": 0.0,
                    "stream": True,
                    "stream_options": {"include_usage": True},
                    "chat_template_kwargs": {"enable_thinking": bool(args.enable_thinking)},
                },
                headers=hdrs,
                timeout=600.0,
            )

            reply_text = (res["content"] or res["reasoning"] or "acknowledged").strip()
            messages.append({"role": "assistant", "content": reply_text})

            turn_records.append({
                "agent": agent_idx,
                "turn": turn,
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
                f"  [{time.perf_counter() - t_wall_start:6.1f}s] {agent_id} turn {turn + 1}/{args.turns} | "
                f"prompt={res['prompt_tokens']:,} cached={res['cached_tokens']:,} comp={res['completion_tokens']} | "
                f"TTFT={res['ttft_s']:.3f}s dec={res['decode_tps']:.1f} tok/s",
                flush=True,
            )

            if is_final:
                needle_passed = secrets[agent_idx] in reply_text
                foreign_leaks = sum(1 for s in all_secrets if s != secrets[agent_idx] and s in reply_text)
                with state_lock:
                    client_states[agent_idx] = "done"
            else:
                with state_lock:
                    client_states[agent_idx] = "tool_wait"
                wait_s = rng.uniform(args.tool_wait_min, args.tool_wait_max)
                time.sleep(wait_s)

        return {
            "agent": agent_idx,
            "agent_id": agent_id,
            "needle_passed": needle_passed,
            "foreign_leaks": foreign_leaks,
            "turns": turn_records,
        }

    agent_results: list[dict[str, Any]] = []
    errors: list[str] = []
    with ThreadPoolExecutor(max_workers=args.agents) as pool:
        futs = {pool.submit(run_agent, i): i for i in range(args.agents)}
        for fut in as_completed(futs):
            idx = futs[fut]
            try:
                agent_results.append(fut.result())
            except Exception as exc:
                errors.append(f"agent-{idx:02d}: {exc}")

    stop_poll.set()
    poll_thread.join(timeout=2.0)
    total_wall_s = time.perf_counter() - t_wall_start

    _, tel_after, _ = _http_json(args.host, args.port, "GET", "/v1/exl3/telemetry")
    _, health_after, _ = _http_json(args.host, args.port, "GET", "/health")

    all_turns = [t for r in agent_results for t in r["turns"]]
    cold_turns = [t for t in all_turns if t["turn"] == 0]
    warm_turns = [t for t in all_turns if t["turn"] > 0]
    total_comp_tokens = sum(t["completion_tokens"] for t in all_turns)
    total_prompt_tokens = sum(t["prompt_tokens"] for t in all_turns)

    cr_b = (tel_before or {}).get("context_restore") or {}
    cr_a = (tel_after or {}).get("context_restore") or {}
    cache_b = (tel_before or {}).get("cache") or {}
    cache_a = (tel_after or {}).get("cache") or {}
    mem_b = (tel_before or {}).get("memory") or {}
    mem_a = (tel_after or {}).get("memory") or {}

    ram_restores_delta = int(cr_a.get("ram_restore_count", 0) or 0) - int(cr_b.get("ram_restore_count", 0) or 0)
    ssd_restores_delta = int(cr_a.get("ssd_restore_count", 0) or 0) - int(cr_b.get("ssd_restore_count", 0) or 0)
    restores_delta = int(cr_a.get("restore_count", 0) or 0) - int(cr_b.get("restore_count", 0) or 0)
    tier_pages_delta = int(cache_a.get("alloc_tier_pages", 0) or 0) - int(cache_b.get("alloc_tier_pages", 0) or 0)

    # Samples during steady state when all N agents were live (processing + tool_wait == N)
    full_live_samples = [s for s in poll_samples if s["client_live_agents"] == args.agents]
    gpu_proc_vals = [s["slots_processing"] for s in full_live_samples] or [s["slots_processing"] for s in poll_samples]
    min_free_vram = min((s["free_vram_mib"] for s in poll_samples if s["free_vram_mib"] is not None), default=None)

    needles_ok = sum(1 for r in agent_results if r["needle_passed"])
    leaks_total = sum(r["foreign_leaks"] for r in agent_results)

    summary = {
        "agents": args.agents,
        "turns_per_agent": args.turns,
        "completed_turns": len(all_turns),
        "errors": errors,
        "total_wall_s": round(total_wall_s, 2),
        "total_prompt_tokens": total_prompt_tokens,
        "total_completion_tokens": total_comp_tokens,
        "aggregate_decode_wall_tps": round(total_comp_tokens / max(0.01, total_wall_s), 1),
        "cold_turn0": {
            "prompt_tokens_med": int(statistics.median(t["prompt_tokens"] for t in cold_turns)) if cold_turns else 0,
            "ttft_med_s": round(statistics.median(t["ttft_s"] for t in cold_turns), 3) if cold_turns else 0.0,
            "ttft_p95_s": round(_percentile([t["ttft_s"] for t in cold_turns], 0.95), 3) if cold_turns else 0.0,
            "decode_tps_med": round(statistics.median(t["decode_tps"] for t in cold_turns if t["decode_tps"] > 0), 1) if cold_turns else 0.0,
        },
        "warm_turns": {
            "count": len(warm_turns),
            "prompt_tokens_med": int(statistics.median(t["prompt_tokens"] for t in warm_turns)) if warm_turns else 0,
            "ttft_med_s": round(statistics.median(t["ttft_s"] for t in warm_turns), 3) if warm_turns else 0.0,
            "ttft_p95_s": round(_percentile([t["ttft_s"] for t in warm_turns], 0.95), 3) if warm_turns else 0.0,
            "ttft_max_s": round(max((t["ttft_s"] for t in warm_turns), default=0.0), 3),
            "decode_tps_med": round(statistics.median(t["decode_tps"] for t in warm_turns if t["decode_tps"] > 0), 1) if warm_turns else 0.0,
            "itl_p50_med_ms": round(statistics.median(t["itl_p50_ms"] for t in warm_turns if t["itl_p50_ms"] > 0), 2) if warm_turns else 0.0,
            "itl_p95_max_ms": round(max((t["itl_p95_ms"] for t in warm_turns), default=0.0), 2),
        },
        "ram_switching": {
            "restores_delta": restores_delta,
            "ram_restores_delta": ram_restores_delta,
            "ssd_restores_delta": ssd_restores_delta,
            "alloc_tier_pages_delta": tier_pages_delta,
            "tier_cached_tokens_after": cache_a.get("tier_cached_tokens"),
            "cached_tokens_after": cache_a.get("cached_tokens"),
            "restore_latency_ms_mean": round(float(cr_a.get("restore_latency_ms_mean", 0.0) or 0.0), 2),
            "restore_latency_ms_max": round(float(cr_a.get("restore_latency_ms_max", 0.0) or 0.0), 2),
            "kv_ram_restore_ms_mean": round(float(cr_a.get("kv_ram_restore_ms_mean", 0.0) or 0.0), 2),
            "gdn_unstash_ms_mean": round(float(cr_a.get("gdn_unstash_ms_mean", 0.0) or 0.0), 2),
            "queue_wait_ms_mean": round(float(cr_a.get("queue_wait_ms_mean", 0.0) or 0.0), 2),
            "overall_cached_token_rate": cache_a.get("overall_cached_token_rate"),
        },
        "slot_visibility_gap": {
            "steady_state_samples_with_all_agents_live": len(full_live_samples),
            "gpu_slots_processing_min": min(gpu_proc_vals) if gpu_proc_vals else 0,
            "gpu_slots_processing_mean": round(statistics.mean(gpu_proc_vals), 2) if gpu_proc_vals else 0.0,
            "gpu_slots_processing_max": max(gpu_proc_vals) if gpu_proc_vals else 0,
            "samples_where_gpu_slots_were_zero_while_12_agents_live": sum(
                1 for s in full_live_samples if s["slots_processing"] == 0
            ),
            "server_agent_occupied_max": max(
                (s["server_agent_occupied"] for s in poll_samples if s["server_agent_occupied"] is not None),
                default=None,
            ),
            "server_agent_warm_max": max(
                (s["server_agent_warm"] for s in poll_samples if s["server_agent_warm"] is not None),
                default=None,
            ),
            "server_agent_occupied_after": (health_after or {}).get("agent_slots_occupied"),
            "server_agent_slots_after": (health_after or {}).get("agent_slots"),
        },
        "correctness": {
            "needles_passed": f"{needles_ok}/{args.agents}",
            "foreign_leaks": leaks_total,
        },
        "scheduler": (tel_after or {}).get("scheduler"),
        "memory": {
            "min_free_vram_mib": min_free_vram,
            "vram_used_after_mib": mem_a.get("vram_used_mib"),
            "gtt_used_before_mib": mem_b.get("gtt_used_mib"),
            "gtt_used_after_mib": mem_a.get("gtt_used_mib"),
            "rss_before_mib": mem_b.get("process_rss_mib"),
            "rss_after_mib": mem_a.get("process_rss_mib"),
        },
    }

    print("\n=== SUMMARY ===")
    print(json.dumps(summary, indent=2))
    return 0 if not errors and needles_ok == args.agents and leaks_total == 0 else 1


if __name__ == "__main__":
    raise SystemExit(main())
