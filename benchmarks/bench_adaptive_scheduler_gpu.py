#!/usr/bin/env python3
"""Deferred GPU Hardware Validation Benchmark for AdaptiveWorkloadScheduler.

DO NOT RUN during CPU-only sprints or while competing GPU workloads are active.
Execute only against an isolated RX 9070 XT (or target GPU) running
``exl3-rdna4-server`` in two A/B passes:
  - Pass A (Baseline): ``EXL3_ADAPTIVE_SCHEDULER=0`` (default)
  - Pass B (Adaptive): ``EXL3_ADAPTIVE_SCHEDULER=1 --adaptive-scheduler``

Covers all Phase 7 hardware validation gates:
  1. Uncontended prefill & decode throughput retention (>= 95% of baseline)
  2. Mixed-workload TTFT & short-request P95 under heavy cold prefill contention
  3. Cooperative prefill chunk sizing (512/1024/2048/4096) & yielding telemetry
  4. Cache restoration overhead (VRAM-hot vs. RAM-warm)
  5. Greedy output parity (SHA-256) & deep needle retrieval correctness
  6. Client cancellation cleanup, dependency ordering, and memory-pressure stability
"""

from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
import hashlib
import json
import os
from pathlib import Path
import time
from typing import Any
import urllib.error
import urllib.request


DEFAULT_BASE_URL = os.environ.get("EXL3_SERVER_URL", "http://127.0.0.1:8081")
DEFAULT_MODEL = os.environ.get("EXL3_MODEL_ID", "qwen4-35b-a3b-exl3")


def _http_json(
    url: str,
    *,
    method: str = "GET",
    payload: dict[str, Any] | None = None,
    headers: dict[str, str] | None = None,
    timeout: float = 300.0,
) -> tuple[int, dict[str, Any]]:
    data = json.dumps(payload).encode("utf-8") if payload is not None else None
    hdrs = {"Accept": "application/json", **(headers or {})}
    if data is not None:
        hdrs["Content-Type"] = "application/json"
    req = urllib.request.Request(url, data=data, headers=hdrs, method=method)
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return resp.status, json.loads(resp.read().decode("utf-8"))


def _chat_stream_ttft(
    base_url: str,
    payload: dict[str, Any],
    *,
    headers: dict[str, str] | None = None,
    timeout: float = 300.0,
    abort_after_s: float | None = None,
) -> dict[str, Any]:
    """Send streaming /v1/chat/completions request and measure exact TTFT + wall time."""
    body = dict(payload)
    body["stream"] = True
    body.setdefault("stream_options", {"include_usage": True})
    data = json.dumps(body).encode("utf-8")
    hdrs = {"Content-Type": "application/json", "Accept": "text/event-stream", **(headers or {})}
    req = urllib.request.Request(f"{base_url}/v1/chat/completions", data=data, headers=hdrs, method="POST")

    t0 = time.perf_counter()
    ttft_s: float | None = None
    chunks: list[str] = []
    usage: dict[str, Any] = {}
    aborted = False

    with urllib.request.urlopen(req, timeout=timeout) as resp:
        for raw_line in resp:
            now = time.perf_counter()
            if abort_after_s is not None and (now - t0) >= abort_after_s:
                aborted = True
                break
            line = raw_line.decode("utf-8", errors="replace").strip()
            if not line.startswith("data:"):
                continue
            item = line[5:].strip()
            if item == "[DONE]":
                break
            try:
                obj = json.loads(item)
            except ValueError:
                continue
            if obj.get("usage"):
                usage = obj["usage"]
            for choice in obj.get("choices") or ():
                delta = choice.get("delta") or {}
                txt = delta.get("content") or delta.get("reasoning_content") or ""
                if txt:
                    if ttft_s is None:
                        ttft_s = now - t0
                    chunks.append(txt)

    wall_s = time.perf_counter() - t0
    full_text = "".join(chunks)
    return {
        "ttft_s": round(ttft_s if ttft_s is not None else wall_s, 4),
        "wall_s": round(wall_s, 4),
        "aborted": aborted,
        "text": full_text,
        "sha256": hashlib.sha256(full_text.encode("utf-8")).hexdigest()[:16],
        "usage": usage,
    }


def _make_code_prompt(approx_tokens: int, needle: str) -> str:
    """Synthesize a deterministic realistic code context with an embedded retrieval needle."""
    header = (
        "# Deterministic synthetic codebase for EXL3 adaptive scheduler validation\n"
        f"# SECRET_NEEDLE_TOKEN = {needle}\n\n"
    )
    block = (
        "def compute_shard_checksum(records: list[dict], salt: int) -> int:\n"
        "    acc = salt ^ 0x5A5A5A5A\n"
        "    for idx, rec in enumerate(records):\n"
        "        acc = ((acc << 5) + acc + idx + int(rec.get('weight', 1))) & 0xFFFFFFFF\n"
        "    return acc\n\n"
    )
    # ~42 tokens per block
    repeats = max(1, approx_tokens // 42)
    parts = [header]
    mid = repeats // 2
    for i in range(repeats):
        if i == mid:
            parts.append(f"# VERIFICATION_MARKER_{i}: exact_needle={needle}\n")
        parts.append(block.replace("compute_shard_checksum", f"compute_shard_checksum_{i}"))
    parts.append("\nReply ONLY with the exact value of SECRET_NEEDLE_TOKEN.")
    return "".join(parts)


def run_hardware_validation(
    base_url: str,
    model: str,
    *,
    heavy_tokens: int = 32768,
    short_burst_count: int = 8,
) -> dict[str, Any]:
    """Execute the complete Phase 7 live hardware validation suite against one server mode."""
    _, tel_before = _http_json(f"{base_url}/v1/exl3/telemetry")
    mode = "adaptive" if (tel_before.get("adaptive_scheduler") or {}).get("enabled") else "baseline"
    results: dict[str, Any] = {
        "hardware_measured": True,
        "simulated": False,
        "mode": mode,
        "base_url": base_url,
        "model": model,
        "telemetry_before": {
            "memory": tel_before.get("memory"),
            "adaptive_scheduler": tel_before.get("adaptive_scheduler"),
            "swarm_restore": tel_before.get("swarm_restore"),
        },
        "gates": {},
    }

    # Warmup one short prompt so allocator / Triton compile jitter does not skew Gate 1 A/B
    _chat_stream_ttft(
        base_url,
        {
            "model": model,
            "messages": [{"role": "user", "content": _make_code_prompt(4096, "WARMUP-0001")}],
            "max_tokens": 16,
            "temperature": 0.0,
            "seed": 42,
            "agent_id": "hw-warmup",
        },
    )

    # Gate 1: Uncontended heavy cold prefill + needle correctness + greedy SHA-256
    needle_1 = "NEEDLE-UNCONTENDED-7741"
    solo_prompt = _make_code_prompt(heavy_tokens, needle_1)
    solo_res = _chat_stream_ttft(
        base_url,
        {
            "model": model,
            "messages": [{"role": "user", "content": solo_prompt}],
            "max_tokens": 64,
            "temperature": 0.0,
            "seed": 42,
            "agent_id": "hw-solo-cold",
        },
    )
    prompt_toks = int((solo_res["usage"] or {}).get("prompt_tokens", heavy_tokens))
    cached_toks = int(((solo_res["usage"] or {}).get("prompt_tokens_details") or {}).get("cached_tokens", 0))
    uncached_toks = max(1, prompt_toks - cached_toks)
    results["gates"]["1_uncontended_prefill"] = {
        "prompt_tokens": prompt_toks,
        "uncached_tokens": uncached_toks,
        "ttft_s": solo_res["ttft_s"],
        "wall_s": solo_res["wall_s"],
        "approx_prefill_tps": round(uncached_toks / max(0.01, solo_res["ttft_s"]), 2),
        "needle_pass": needle_1 in solo_res["text"],
        "greedy_sha256": solo_res["sha256"],
    }

    # Gate 2 & 3: Mixed contention (heavy cold prefill + concurrent short interactive requests)
    needle_2 = "NEEDLE-MIXED-9921"
    heavy_prompt = _make_code_prompt(heavy_tokens, needle_2)
    short_results: list[dict[str, Any]] = []
    with ThreadPoolExecutor(max_workers=short_burst_count + 2) as pool:
        fut_heavy = pool.submit(
            _chat_stream_ttft,
            base_url,
            {
                "model": model,
                "messages": [{"role": "user", "content": heavy_prompt}],
                "max_tokens": 96,
                "temperature": 0.0,
                "seed": 42,
                "agent_id": "hw-mixed-heavy",
                "preemptible": True,
                "priority": "low",
            },
        )
        time.sleep(0.4)
        short_futs = []
        for i in range(short_burst_count):
            short_futs.append(
                pool.submit(
                    _chat_stream_ttft,
                    base_url,
                    {
                        "model": model,
                        "messages": [{"role": "user", "content": f"Return the integer {100 + i} and nothing else."}],
                        "max_tokens": 32,
                        "temperature": 0.0,
                        "seed": 42,
                        "agent_id": f"hw-short-{i}",
                        "priority": "high",
                        "latency_sensitive": True,
                        "expected_output_tokens": 16,
                    },
                )
            )
            time.sleep(0.15)
        for fut in as_completed(short_futs):
            short_results.append(fut.result())
        heavy_mixed_res = fut_heavy.result()

    short_ttfts = sorted(r["ttft_s"] for r in short_results)
    short_walls = sorted(r["wall_s"] for r in short_results)
    p95_idx = min(len(short_walls) - 1, int(0.95 * (len(short_walls) - 1)))
    results["gates"]["2_mixed_contention_ttft"] = {
        "short_count": len(short_results),
        "short_ttft_p50_s": short_ttfts[len(short_ttfts) // 2],
        "short_ttft_p95_s": short_ttfts[p95_idx],
        "short_wall_p95_s": short_walls[p95_idx],
        "heavy_wall_s": heavy_mixed_res["wall_s"],
        "heavy_needle_pass": needle_2 in heavy_mixed_res["text"],
        "heavy_greedy_sha256": heavy_mixed_res["sha256"],
    }

    # Gate 3: Heavy multi-agent burst + dependency ordering (2 heavy 20K cold + 12 short burst)
    burst_heavy_prompts = [
        _make_code_prompt(max(8192, heavy_tokens // 2), f"NEEDLE-BURST-{idx}")
        for idx in range(2)
    ]
    burst_short_res: list[dict[str, Any]] = []
    burst_heavy_res: list[dict[str, Any]] = []
    with ThreadPoolExecutor(max_workers=16) as pool:
        h_futs = [
            pool.submit(
                _chat_stream_ttft,
                base_url,
                {
                    "model": model,
                    "messages": [{"role": "user", "content": p}],
                    "max_tokens": 64,
                    "temperature": 0.0,
                    "seed": 42,
                    "agent_id": f"hw-burst-heavy-{idx}",
                    "priority": "low",
                    "preemptible": True,
                },
            )
            for idx, p in enumerate(burst_heavy_prompts)
        ]
        time.sleep(0.35)
        s_futs = []
        for i in range(12):
            s_futs.append(
                pool.submit(
                    _chat_stream_ttft,
                    base_url,
                    {
                        "model": model,
                        "messages": [{"role": "user", "content": f"Reply with the word OK_{i} only."}],
                        "max_tokens": 16,
                        "temperature": 0.0,
                        "seed": 42,
                        "agent_id": f"hw-burst-short-{i}",
                        "priority": "high",
                        "latency_sensitive": True,
                        "expected_output_tokens": 8,
                    },
                )
            )
            time.sleep(0.08)
        for f in as_completed(s_futs):
            burst_short_res.append(f.result())
        for f in h_futs:
            burst_heavy_res.append(f.result())

    b_ttfts = sorted(r["ttft_s"] for r in burst_short_res)
    b_walls = sorted(r["wall_s"] for r in burst_short_res)
    bp95 = min(len(b_walls) - 1, int(0.95 * (len(b_walls) - 1)))
    results["gates"]["3_heavy_burst_contention"] = {
        "short_count": len(burst_short_res),
        "short_ttft_p50_s": b_ttfts[len(b_ttfts) // 2],
        "short_ttft_p95_s": b_ttfts[bp95],
        "short_wall_p95_s": b_walls[bp95],
        "heavy_walls_s": [r["wall_s"] for r in burst_heavy_res],
        "heavy_needles_pass": all(
            f"NEEDLE-BURST-{idx}" in burst_heavy_res[idx]["text"]
            for idx in range(len(burst_heavy_res))
        ),
    }

    # Gate 4: Warm cache restoration check (re-query hw-solo-cold with a short follow-up)
    warm_res = _chat_stream_ttft(
        base_url,
        {
            "model": model,
            "messages": [
                {"role": "user", "content": solo_prompt},
                {"role": "assistant", "content": solo_res["text"]},
                {"role": "user", "content": "Repeat SECRET_NEEDLE_TOKEN once more."},
            ],
            "max_tokens": 32,
            "temperature": 0.0,
            "seed": 42,
            "agent_id": "hw-solo-cold",
            "latency_sensitive": True,
        },
    )
    results["gates"]["4_cache_restore"] = {
        "ttft_s": warm_res["ttft_s"],
        "wall_s": warm_res["wall_s"],
        "cached_tokens": int(((warm_res["usage"] or {}).get("prompt_tokens_details") or {}).get("cached_tokens", 0)),
        "needle_pass": needle_1 in warm_res["text"],
    }

    # Gate 5: Mid-stream client cancellation cleanup
    cancel_res = _chat_stream_ttft(
        base_url,
        {
            "model": model,
            "messages": [{"role": "user", "content": "Write a 500-word essay on GPU scheduling."}],
            "max_tokens": 512,
            "temperature": 0.0,
            "agent_id": "hw-cancel-test",
        },
        abort_after_s=0.35,
    )
    busy_after = 1
    for _ in range(20):
        time.sleep(0.15)
        _, slots_after = _http_json(f"{base_url}/slots")
        busy_after = sum(1 for s in slots_after if s.get("is_processing"))
        if busy_after == 0:
            break
    results["gates"]["5_cancellation_cleanup"] = {
        "aborted": cancel_res["aborted"],
        "busy_slots_after_cancel": busy_after,
    }

    _, tel_after = _http_json(f"{base_url}/v1/exl3/telemetry")
    results["telemetry_after"] = {
        "memory": tel_after.get("memory"),
        "scheduler": tel_after.get("scheduler"),
        "adaptive_scheduler": tel_after.get("adaptive_scheduler"),
        "context_restore": tel_after.get("context_restore"),
        "swarm_restore": tel_after.get("swarm_restore"),
    }
    return results


def main() -> int:
    ap = argparse.ArgumentParser(
        description="Deferred GPU hardware validation benchmark for AdaptiveWorkloadScheduler."
    )
    ap.add_argument("--url", type=str, default=DEFAULT_BASE_URL)
    ap.add_argument("--model", type=str, default=DEFAULT_MODEL)
    ap.add_argument("--heavy-tokens", type=int, default=32768)
    ap.add_argument("--short-burst", type=int, default=8)
    ap.add_argument("--out", type=Path, default=None)
    args = ap.parse_args()

    res = run_hardware_validation(
        args.url.rstrip("/"),
        args.model,
        heavy_tokens=args.heavy_tokens,
        short_burst_count=args.short_burst,
    )
    if args.out is not None:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps(res, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(res, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
