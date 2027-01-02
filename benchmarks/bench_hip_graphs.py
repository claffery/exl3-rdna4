#!/usr/bin/env python3
"""Benchmark for bucketed HIP Graph decode capture & replay.

Supports two modes:
  1. ``--synthetic``: CPU-only mock dispatch & bucket padding simulation across
     batch sizes R=1..16 with SHA-256 output parity check and P50/P95 latency.
  2. Live GPU A/B mode (``--url-eager`` / ``--url-graph`` or ``--model-dir``):
     Compares ``EXL3_HIP_GRAPH_DECODE=0`` vs ``1`` with SHA-256 greedy token
     parity and P50/P95 step latency.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
from pathlib import Path
import sys
import time
from typing import Any
import urllib.request

from exl3_rdna4.hip_graphs import (
    DEFAULT_BUCKETS,
    HIPGraphDecodeManager,
    StaticDecodeArena,
    round_up_bucket,
)


def _percentile(samples: list[float], p: float) -> float:
    if not samples:
        return 0.0
    ordered = sorted(samples)
    idx = (len(ordered) - 1) * (p / 100.0)
    lo = int(math.floor(idx))
    hi = min(lo + 1, len(ordered) - 1)
    frac = idx - lo
    return ordered[lo] * (1.0 - frac) + ordered[hi] * frac


def _sha256_rows(rows: list[list[float]]) -> str:
    h = hashlib.sha256()
    for row in rows:
        rounded = ",".join(f"{float(x):.6f}" for x in row)
        h.update(rounded.encode("utf-8"))
        h.update(b"\n")
    return h.hexdigest()


class _SyntheticGraph:
    def __init__(self) -> None:
        self.fn = None
        self.replays = 0

    def replay(self) -> None:
        self.replays += 1
        if self.fn is not None:
            self.fn()


class _SyntheticBackend:
    """Mock graph backend simulating dispatch overhead without torch/GPU."""

    def __init__(self, *, graph_launch_us: float = 4.0) -> None:
        self.graph_launch_us = graph_launch_us
        self.pool_allocs = 0

    def create_pool_handle(self) -> object:
        self.pool_allocs += 1
        return {"pool_id": self.pool_allocs}

    def create_graph(self) -> _SyntheticGraph:
        return _SyntheticGraph()

    def create_stream(self) -> object:
        return {"stream": "synthetic_capture"}

    def allocate_arena(
        self,
        bucket_rows: int,
        *,
        max_blocks: int,
        vocab_size: int,
        input_seq_len: int = 1,
        extra_shapes=None,
    ) -> StaticDecodeArena:
        return StaticDecodeArena(
            bucket_rows,
            max_blocks=max_blocks,
            vocab_size=vocab_size,
            input_seq_len=input_seq_len,
            extra_shapes=extra_shapes,
        )

    def capture(self, graph: _SyntheticGraph, fn, *, pool=None, stream=None) -> None:
        graph.fn = fn

    def replay(self, graph: _SyntheticGraph, *, stream=None) -> None:
        # Simulate single graph launch submission overhead.
        target = time.perf_counter_ns() + int(self.graph_launch_us * 1000.0)
        graph.replay()
        while time.perf_counter_ns() < target:
            pass


def _compute_row(token_id: int, pos_id: int, seqlen: int, block0: int, vocab_size: int) -> list[float]:
    base = (token_id * 0.125) + (pos_id * 0.03125) + (seqlen * 0.0078125) + (block0 * 0.015625)
    return [round(base + j * 0.5, 6) for j in range(vocab_size)]


def _eager_step(
    input_ids: list[int],
    position_ids: list[int],
    cache_seqlens: list[int],
    block_table: list[list[int]],
    *,
    vocab_size: int,
    eager_layers: int,
    launch_us_per_layer: float,
) -> list[list[float]]:
    # Simulate per-layer Python/HIP dispatch overhead on the eager path.
    total_ns = int(eager_layers * launch_us_per_layer * 1000.0)
    target = time.perf_counter_ns() + total_ns
    out = [
        _compute_row(input_ids[i], position_ids[i], cache_seqlens[i], block_table[i][0], vocab_size)
        for i in range(len(input_ids))
    ]
    while time.perf_counter_ns() < target:
        pass
    return out


def _graph_kernel(arena: StaticDecodeArena, *, vocab_size: int) -> None:
    for i in range(arena.bucket_rows):
        b0 = arena.block_table[i][0]
        arena.logits[i] = _compute_row(
            arena.input_ids[i],
            arena.position_ids[i],
            arena.cache_seqlens[i],
            b0,
            vocab_size,
        )


def run_synthetic_benchmark(
    *,
    steps: int = 30,
    warmup: int = 3,
    vocab_size: int = 8,
    max_blocks: int = 32,
    eager_layers: int = 40,
    launch_us_per_layer: float = 1.5,
    graph_launch_us: float = 4.0,
) -> dict[str, Any]:
    backend = _SyntheticBackend(graph_launch_us=graph_launch_us)
    mgr = HIPGraphDecodeManager(
        enabled=True,
        buckets=DEFAULT_BUCKETS,
        warmup_steps=warmup,
        max_blocks=max_blocks,
        vocab_size=vocab_size,
        backend=backend,
        moe_offload=False,
    )

    rows_summary: list[dict[str, Any]] = []
    all_parity_ok = True

    for batch_size in range(1, 17):
        bucket = round_up_bucket(batch_size, DEFAULT_BUCKETS)
        assert bucket is not None
        padding_pct = ((bucket - batch_size) / bucket) * 100.0

        input_ids = [100 + batch_size * 10 + i for i in range(batch_size)]
        position_ids = [500 + i * 3 for i in range(batch_size)]
        cache_seqlens = [1024 + i * 16 for i in range(batch_size)]
        block_table = [[(batch_size + i) % 128, (batch_size + i + 1) % 128] for i in range(batch_size)]

        eager_fn = lambda: _eager_step(
            input_ids,
            position_ids,
            cache_seqlens,
            block_table,
            vocab_size=vocab_size,
            eager_layers=eager_layers,
            launch_us_per_layer=launch_us_per_layer,
        )
        graph_fn = lambda arena: _graph_kernel(arena, vocab_size=vocab_size)

        # Warmup and trigger capture for this bucket before timing steady state.
        for _ in range(warmup + 1):
            mgr.execute_decode(
                input_ids=input_ids,
                position_ids=position_ids,
                cache_seqlens=cache_seqlens,
                block_table=block_table,
                graph_fn=graph_fn,
                eager_fn=eager_fn,
                kv_mode="q4",
                mtp_rows=1,
            )

        eager_times: list[float] = []
        graph_times: list[float] = []
        eager_out: list[list[float]] = []
        graph_out: list[list[float]] = []

        for _ in range(steps):
            t0 = time.perf_counter()
            eager_out = eager_fn()
            eager_times.append((time.perf_counter() - t0) * 1000.0)

            t1 = time.perf_counter()
            graph_out = mgr.execute_decode(
                input_ids=input_ids,
                position_ids=position_ids,
                cache_seqlens=cache_seqlens,
                block_table=block_table,
                graph_fn=graph_fn,
                eager_fn=eager_fn,
                kv_mode="q4",
                mtp_rows=1,
            )
            graph_times.append((time.perf_counter() - t1) * 1000.0)

        eager_sha = _sha256_rows(eager_out)
        graph_sha = _sha256_rows(graph_out)
        parity_ok = eager_sha == graph_sha
        all_parity_ok = all_parity_ok and parity_ok

        eager_p50 = _percentile(eager_times, 50.0)
        eager_p95 = _percentile(eager_times, 95.0)
        graph_p50 = _percentile(graph_times, 50.0)
        graph_p95 = _percentile(graph_times, 95.0)
        speedup = (eager_p50 / graph_p50) if graph_p50 > 0 else 0.0

        rows_summary.append(
            {
                "batch_size": batch_size,
                "bucket": bucket,
                "padding_overhead_pct": round(padding_pct, 2),
                "eager_p50_ms": round(eager_p50, 4),
                "eager_p95_ms": round(eager_p95, 4),
                "graph_p50_ms": round(graph_p50, 4),
                "graph_p95_ms": round(graph_p95, 4),
                "speedup": round(speedup, 2),
                "parity_ok": parity_ok,
                "sha256_prefix": graph_sha[:12],
            }
        )

    return {
        "mode": "synthetic",
        "config": {
            "steps": steps,
            "warmup": warmup,
            "buckets": list(DEFAULT_BUCKETS),
            "eager_layers": eager_layers,
            "launch_us_per_layer": launch_us_per_layer,
            "graph_launch_us": graph_launch_us,
        },
        "all_parity_ok": all_parity_ok,
        "pool_allocations": backend.pool_allocs,
        "rows": rows_summary,
        "telemetry": mgr.telemetry(),
    }


def _http_greedy_decode(url: str, prompt: str, max_tokens: int, model: str = "default") -> tuple[str, list[float]]:
    payload = json.dumps(
        {
            "model": model,
            "messages": [{"role": "user", "content": prompt}],
            "temperature": 0.0,
            "top_p": 1.0,
            "max_tokens": max_tokens,
            "stream": True,
        }
    ).encode("utf-8")
    req = urllib.request.Request(
        f"{url.rstrip('/')}/v1/chat/completions",
        data=payload,
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    chunks: list[str] = []
    step_ms: list[float] = []
    last_t = time.perf_counter()
    with urllib.request.urlopen(req, timeout=180) as resp:
        for raw_line in resp:
            line = raw_line.decode("utf-8", errors="replace").strip()
            if not line.startswith("data:"):
                continue
            body = line[5:].strip()
            if body == "[DONE]":
                break
            now = time.perf_counter()
            obj = json.loads(body)
            delta = (obj.get("choices") or [{}])[0].get("delta") or {}
            text = delta.get("content") or ""
            if text:
                if chunks:
                    step_ms.append((now - last_t) * 1000.0)
                chunks.append(text)
                last_t = now
    return "".join(chunks), step_ms


def run_live_ab_benchmark(
    *,
    url_eager: str,
    url_graph: str,
    prompt: str,
    max_tokens: int,
    model: str,
    repeats: int,
) -> dict[str, Any]:
    eager_latencies: list[float] = []
    graph_latencies: list[float] = []
    eager_text = ""
    graph_text = ""
    for _ in range(repeats):
        eager_text, e_ms = _http_greedy_decode(url_eager, prompt, max_tokens, model=model)
        graph_text, g_ms = _http_greedy_decode(url_graph, prompt, max_tokens, model=model)
        eager_latencies.extend(e_ms)
        graph_latencies.extend(g_ms)

    eager_sha = hashlib.sha256(eager_text.encode("utf-8")).hexdigest()
    graph_sha = hashlib.sha256(graph_text.encode("utf-8")).hexdigest()
    return {
        "mode": "live_ab",
        "prompt_len_chars": len(prompt),
        "max_tokens": max_tokens,
        "repeats": repeats,
        "parity_ok": eager_sha == graph_sha,
        "eager_sha256": eager_sha,
        "graph_sha256": graph_sha,
        "eager_p50_ms": round(_percentile(eager_latencies, 50.0), 4),
        "eager_p95_ms": round(_percentile(eager_latencies, 95.0), 4),
        "graph_p50_ms": round(_percentile(graph_latencies, 50.0), 4),
        "graph_p95_ms": round(_percentile(graph_latencies, 95.0), 4),
    }


def _print_synthetic_report(report: dict[str, Any]) -> None:
    print("HIP Graph Decode Synthetic Benchmark (CPU Mock Dispatch & Bucket Padding)")
    print(
        f"  buckets={report['config']['buckets']}  steps={report['config']['steps']}  "
        f"pool_allocs={report['pool_allocations']}  all_parity_ok={report['all_parity_ok']}"
    )
    print()
    print(
        f"{'R':>3} {'Bucket':>6} {'Pad%':>7} {'Eager P50':>10} {'Eager P95':>10} "
        f"{'Graph P50':>10} {'Graph P95':>10} {'Speedup':>8} {'Parity':>7}"
    )
    print("-" * 79)
    for row in report["rows"]:
        print(
            f"{row['batch_size']:>3} {row['bucket']:>6} {row['padding_overhead_pct']:>6.1f}% "
            f"{row['eager_p50_ms']:>9.4f}m {row['eager_p95_ms']:>9.4f}m "
            f"{row['graph_p50_ms']:>9.4f}m {row['graph_p95_ms']:>9.4f}m "
            f"{row['speedup']:>7.2f}x {'OK' if row['parity_ok'] else 'FAIL':>7}"
        )
    tel = report["telemetry"]
    print()
    print(
        f"Telemetry: captures={tel['captures']} replays={tel['replays']} "
        f"warmup_steps={tel['warmup_steps']} fallbacks={tel['fallbacks']} "
        f"hit_rate={tel['hit_rate']:.4f} shared_pool={tel['shared_pool_active']}"
    )


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--synthetic", action="store_true", help="Run CPU synthetic dispatch & padding simulation")
    ap.add_argument("--steps", type=int, default=30, help="Measured steps per batch size (default: 30)")
    ap.add_argument("--warmup", type=int, default=3, help="Warmup steps per bucket (default: 3)")
    ap.add_argument("--eager-layers", type=int, default=40, help="Simulated layer count for eager launch overhead")
    ap.add_argument("--launch-us-per-layer", type=float, default=1.5, help="Simulated eager launch us per layer")
    ap.add_argument("--graph-launch-us", type=float, default=4.0, help="Simulated single graph replay launch us")
    ap.add_argument("--url-eager", type=str, default=None, help="Live server URL running EXL3_HIP_GRAPH_DECODE=0")
    ap.add_argument("--url-graph", type=str, default=None, help="Live server URL running EXL3_HIP_GRAPH_DECODE=1")
    ap.add_argument("--model", type=str, default="default", help="Model ID for live A/B requests")
    ap.add_argument("--prompt", type=str, default="Explain HIP graph capture in three concise sentences.")
    ap.add_argument("--max-tokens", type=int, default=64)
    ap.add_argument("--repeats", type=int, default=3)
    ap.add_argument("--json", action="store_true", help="Emit JSON report")
    args = ap.parse_args()

    if args.synthetic:
        report = run_synthetic_benchmark(
            steps=args.steps,
            warmup=args.warmup,
            eager_layers=args.eager_layers,
            launch_us_per_layer=args.launch_us_per_layer,
            graph_launch_us=args.graph_launch_us,
        )
        if args.json:
            print(json.dumps(report, indent=2))
        else:
            _print_synthetic_report(report)
        return 0 if report["all_parity_ok"] else 1

    if args.url_eager and args.url_graph:
        report = run_live_ab_benchmark(
            url_eager=args.url_eager,
            url_graph=args.url_graph,
            prompt=args.prompt,
            max_tokens=args.max_tokens,
            model=args.model,
            repeats=args.repeats,
        )
        if args.json:
            print(json.dumps(report, indent=2))
        else:
            print(json.dumps(report, indent=2))
        return 0 if report["parity_ok"] else 1

    # Check if live GPU runtime is available for direct hint.
    has_gpu = False
    try:
        import torch  # noqa: F401
        has_gpu = bool(torch.cuda.is_available())
    except Exception:
        has_gpu = False

    print(
        "Specify --synthetic for CPU mock benchmark, or both --url-eager and --url-graph "
        f"for live A/B GPU parity/latency benchmarking (gpu_available={has_gpu}, "
        f"EXL3_HIP_GRAPH_DECODE={os.environ.get('EXL3_HIP_GRAPH_DECODE', '0')}).",
        file=sys.stderr,
    )
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
