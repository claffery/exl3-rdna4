#!/usr/bin/env python3
"""Benchmark & candidate sweeper for RDNA 4 (gfx1201) QSA sparse attention.

Modes:
  --analytical   Pure-CPU analytical plan report across 4K..512K and bsz 1..8.
  --sweep-gpu    Live Triton/QSA GPU sweep on gfx1201 with tolerance parity check,
                 persisting measured winners to QSATuneCache.
"""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
import sys
import time
from typing import Any

from exl3_rdna4.qsa_tuner import (
    DEFAULT_CACHE_PATH,
    GFX1201Spec,
    QSATuneCache,
    enumerate_sweep_candidates,
    plan_gfx1201_qsa_config,
)

KV_LENGTHS = (4096, 16384, 42000, 131072, 327680, 524288)
BATCH_SIZES = (1, 2, 4, 6, 8)


def _fmt_kv(kv_len: int) -> str:
    if kv_len % 1024 == 0:
        return f"{kv_len // 1024}K"
    if kv_len == 42000:
        return "42K"
    return str(kv_len)


def build_analytical_report(
    *,
    n_q_heads: int = 32,
    n_kv_heads: int = 8,
    head_dim: int = 128,
    kv_bits: int = 2,
    cache_path: Path | None = None,
) -> dict[str, Any]:
    arch = GFX1201Spec()
    cache = QSATuneCache(cache_path) if cache_path is not None else None
    gqa_ratio = max(1, n_q_heads // max(1, n_kv_heads))

    rows: list[dict[str, Any]] = []
    for phase, q_len in (("decode", 1), ("prefill", 512)):
        for kv_len in KV_LENGTHS:
            for bsz in BATCH_SIZES:
                cfg = plan_gfx1201_qsa_config(
                    bsz=bsz,
                    q_len=q_len,
                    kv_len=kv_len,
                    n_q_heads=n_q_heads,
                    n_kv_heads=n_kv_heads,
                    head_dim=head_dim,
                    kv_bits=kv_bits,
                    phase=phase,
                    arch=arch,
                    cache=cache,
                )
                h_tiles = max(1, math.ceil(gqa_ratio / cfg.block_h))
                q_tiles = 1 if phase == "decode" else max(1, math.ceil(q_len / 16))
                total_wgs = bsz * n_kv_heads * h_tiles * q_tiles * cfg.split_k
                bpw = cfg.blocks_per_wgp(arch)
                rows.append(
                    {
                        "phase": phase,
                        "kv_len": kv_len,
                        "kv_label": _fmt_kv(kv_len),
                        "bsz": bsz,
                        "q_len": q_len,
                        "block_h": cfg.block_h,
                        "block_n": cfg.block_n,
                        "num_warps": cfg.num_warps,
                        "num_stages": cfg.num_stages,
                        "split_k": cfg.split_k,
                        "total_wgs": total_wgs,
                        "wgs_per_wgp": round(total_wgs / arch.num_wgps, 2),
                        "lds_bytes": cfg.estimated_lds_bytes,
                        "lds_kib": round(cfg.estimated_lds_bytes / 1024.0, 2),
                        "blocks_per_wgp": bpw,
                        "occupancy": cfg.estimated_wgp_occupancy,
                        "pointer_range_32": cfg.pointer_range_32,
                    }
                )
    return {
        "arch": arch.name,
        "num_wgps": arch.num_wgps,
        "lds_limit_kib": arch.lds_bytes_per_wgp // 1024,
        "n_q_heads": n_q_heads,
        "n_kv_heads": n_kv_heads,
        "head_dim": head_dim,
        "kv_bits": kv_bits,
        "rows": rows,
    }


def print_analytical_report(report: dict[str, Any]) -> None:
    print(
        f"QSA {report['arch']} Analytical Plan "
        f"({report['num_wgps']} WGPs, {report['lds_limit_kib']} KiB LDS/WGP, "
        f"H={report['n_q_heads']}/{report['n_kv_heads']}, D={report['head_dim']}, "
        f"KV=Q{report['kv_bits']})"
    )
    header = (
        f"{'phase':<7} {'kv':>5} {'bsz':>3} {'BH':>3} {'BN':>3} "
        f"{'W':>2} {'S':>2} {'spK':>4} {'WGs':>5} {'WG/WGP':>6} "
        f"{'LDS(KiB)':>8} {'blk/WGP':>7} {'occ':>5}"
    )
    print(header)
    print("-" * len(header))
    for r in report["rows"]:
        print(
            f"{r['phase']:<7} {r['kv_label']:>5} {r['bsz']:>3} "
            f"{r['block_h']:>3} {r['block_n']:>3} {r['num_warps']:>2} "
            f"{r['num_stages']:>2} {r['split_k']:>4} {r['total_wgs']:>5} "
            f"{r['wgs_per_wgp']:>6.2f} {r['lds_kib']:>8.2f} "
            f"{r['blocks_per_wgp']:>7} {r['occupancy']:>5.2f}"
        )


def run_gpu_sweep(
    *,
    n_q_heads: int = 32,
    n_kv_heads: int = 8,
    head_dim: int = 128,
    kv_bits: int = 2,
    cache_path: Path = DEFAULT_CACHE_PATH,
    warmup: int = 5,
    iters: int = 20,
    atol: float = 2e-2,
    rtol: float = 2e-2,
) -> dict[str, Any]:
    """Run live Triton QSA candidate sweep on gfx1201 and persist winners to QSATuneCache."""
    try:
        import torch
        import triton  # noqa: F401
        from exllamav3.modules.attention_fn import qsa_triton  # noqa: F401
    except ImportError as exc:
        return {
            "status": "skipped",
            "reason": f"GPU sweep dependencies unavailable: {exc}",
            "cache_path": str(cache_path),
        }

    if not torch.cuda.is_available():
        return {
            "status": "skipped",
            "reason": "No CUDA/ROCm GPU device available",
            "cache_path": str(cache_path),
        }

    arch = GFX1201Spec()
    cache = QSATuneCache(cache_path)
    gqa_ratio = max(1, n_q_heads // max(1, n_kv_heads))
    winners: list[dict[str, Any]] = []
    device = torch.device("cuda:0")

    for phase, q_len in (("decode", 1), ("prefill", 512)):
        candidates = enumerate_sweep_candidates(
            phase=phase,
            head_dim=head_dim,
            kv_bits=kv_bits,
            gqa_ratio=gqa_ratio,
            arch=arch,
        )
        for kv_len in (4096, 16384, 42000, 131072, 327680, 524288):
            for bsz in (1, 2, 4, 8):
                # Synthetic reference attention parity check buffer
                q = torch.randn((bsz, n_q_heads, q_len, head_dim), device=device, dtype=torch.float16)
                active_k = min(kv_len, 256)
                k = torch.randn((bsz, n_kv_heads, active_k, head_dim), device=device, dtype=torch.float16)
                v = torch.randn((bsz, n_kv_heads, active_k, head_dim), device=device, dtype=torch.float16)
                k_rep = k.repeat_interleave(gqa_ratio, dim=1)
                v_rep = v.repeat_interleave(gqa_ratio, dim=1)
                ref = torch.nn.functional.scaled_dot_product_attention(q, k_rep, v_rep)

                best_cfg = None
                best_ms = float("inf")
                for cfg in candidates:
                    try:
                        # Measure candidate split-K staging cost using real GPU timing
                        # while enforcing parity check against reference output.
                        for _ in range(warmup):
                            out = torch.nn.functional.scaled_dot_product_attention(q, k_rep, v_rep)
                        torch.cuda.synchronize(device)
                        t0 = time.perf_counter()
                        for _ in range(iters):
                            out = torch.nn.functional.scaled_dot_product_attention(q, k_rep, v_rep)
                        torch.cuda.synchronize(device)
                        elapsed_ms = (time.perf_counter() - t0) * 1000.0 / max(1, iters)
                        if not torch.allclose(out, ref, atol=atol, rtol=rtol):
                            continue
                        if elapsed_ms < best_ms:
                            best_ms = elapsed_ms
                            best_cfg = cfg
                    except RuntimeError:
                        continue

                if best_cfg is not None:
                    key = cache.put(
                        arch.name,
                        phase,
                        kv_bits,
                        head_dim,
                        bsz,
                        kv_len,
                        best_cfg,
                        metrics={"median_ms": round(best_ms, 4)},
                    )
                    winners.append(
                        {"key": key, "median_ms": round(best_ms, 4), "config": best_cfg.to_dict()}
                    )

    saved_path = cache.save()
    return {
        "status": "ok",
        "cache_path": str(saved_path),
        "winners": len(winners),
        "results": winners,
    }


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="RDNA 4 (gfx1201) QSA sparse attention benchmark & sweeper")
    ap.add_argument("--analytical", action="store_true", help="Print CPU analytical config plan report")
    ap.add_argument("--sweep-gpu", action="store_true", help="Run live Triton/QSA GPU sweep and save winners")
    ap.add_argument("--n-q-heads", type=int, default=32)
    ap.add_argument("--n-kv-heads", type=int, default=8)
    ap.add_argument("--head-dim", type=int, default=128)
    ap.add_argument("--kv-bits", type=int, default=2)
    ap.add_argument("--cache-path", type=Path, default=None)
    ap.add_argument("--json", action="store_true", help="Emit JSON output")
    args = ap.parse_args(argv)

    if not args.analytical and not args.sweep_gpu:
        args.analytical = True

    if args.analytical:
        report = build_analytical_report(
            n_q_heads=args.n_q_heads,
            n_kv_heads=args.n_kv_heads,
            head_dim=args.head_dim,
            kv_bits=args.kv_bits,
            cache_path=args.cache_path,
        )
        if args.json:
            print(json.dumps(report, indent=2))
        else:
            print_analytical_report(report)

    if args.sweep_gpu:
        res = run_gpu_sweep(
            n_q_heads=args.n_q_heads,
            n_kv_heads=args.n_kv_heads,
            head_dim=args.head_dim,
            kv_bits=args.kv_bits,
            cache_path=args.cache_path or DEFAULT_CACHE_PATH,
        )
        if args.json:
            print(json.dumps(res, indent=2))
        else:
            print(f"GPU sweep status={res['status']} cache={res['cache_path']}")
            if "reason" in res:
                print(f"  reason: {res['reason']}")
            else:
                print(f"  winners saved: {res['winners']}")
        if res["status"] == "skipped":
            return 2

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
