#!/usr/bin/env python3
"""Benchmark GDN recurrent checkpoint compression on CPU (synthetic) or live GPU.

Usage:
    PYTHONPATH=src python3 benchmarks/bench_gdn_ckpt_compress.py --synthetic
    PYTHONPATH=src python3 benchmarks/bench_gdn_ckpt_compress.py --synthetic --dtype float32 --layers 30 --heads 32 --k-dim 128 --v-dim 128
    PYTHONPATH=src python3 benchmarks/bench_gdn_ckpt_compress.py --model-dir /path/to/model
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from typing import Any

import numpy as np

from exl3_rdna4.gdn_compress import (
    VALID_COMPRESS_MODES,
    compress_stashed_checkpoint,
    compressed_gdn_bytes_multiplier,
    decompress_stashed_checkpoint,
    measure_reconstruction_quality,
    reset_compression_stats,
)


def _make_synthetic_checkpoint(
    layers: int,
    heads: int,
    k_dim: int,
    v_dim: int,
    conv_k: int,
    dtype_name: str,
    seed: int = 42,
) -> dict[str, Any]:
    rng = np.random.default_rng(seed)
    np_dtype = np.float16 if dtype_name in ("float16", "bf16", "bfloat16") else np.float32
    ckpt: dict[str, Any] = {"position": 16384}
    for i in range(layers):
        # Mix per-head scales to mimic realistic GDN recurrent state variance.
        head_scales = rng.lognormal(mean=-1.2, sigma=0.7, size=(1, heads, 1, 1)).astype(np.float32)
        state = (rng.standard_normal((1, heads, k_dim, v_dim), dtype=np.float32) * head_scales).astype(np_dtype)
        conv = rng.standard_normal((heads * k_dim, conv_k), dtype=np.float32).astype(np_dtype)
        ckpt[f"layer.{i}.gdn"] = (state, conv)
    return ckpt


def _checkpoint_bytes(ckpt: dict[str, Any]) -> tuple[int, int]:
    rec_bytes = 0
    conv_bytes = 0
    for key, val in ckpt.items():
        if isinstance(val, tuple) and len(val) == 2:
            rec, conv = val
            rec_bytes += int(getattr(rec, "nbytes", 0))
            conv_bytes += int(getattr(conv, "nbytes", 0))
    return rec_bytes, conv_bytes


def run_synthetic_benchmark(args: argparse.Namespace) -> dict[str, Any]:
    ckpt = _make_synthetic_checkpoint(
        layers=args.layers,
        heads=args.heads,
        k_dim=args.k_dim,
        v_dim=args.v_dim,
        conv_k=args.conv_k,
        dtype_name=args.dtype,
        seed=args.seed,
    )
    orig_rec_bytes, orig_conv_bytes = _checkpoint_bytes(ckpt)
    orig_total_bytes = orig_rec_bytes + orig_conv_bytes
    base_bytes = 2 if args.dtype in ("float16", "bf16", "bfloat16") else 4

    results: list[dict[str, Any]] = []
    for mode in VALID_COMPRESS_MODES:
        reset_compression_stats()
        t0 = time.perf_counter()
        for _ in range(args.iters):
            packed = compress_stashed_checkpoint(ckpt, mode=mode)
        compress_ms = (time.perf_counter() - t0) * 1000.0 / args.iters

        t1 = time.perf_counter()
        for _ in range(args.iters):
            recon = decompress_stashed_checkpoint(packed)
        decompress_ms = (time.perf_counter() - t1) * 1000.0 / args.iters

        comp_rec_bytes, comp_conv_bytes = _checkpoint_bytes(packed)
        comp_total_bytes = comp_rec_bytes + comp_conv_bytes
        ratio = float(orig_total_bytes) / float(max(1, comp_total_bytes))

        # Aggregate quality across sampled layers.
        max_abs = 0.0
        rmses: list[float] = []
        cos_sims: list[float] = []
        snrs: list[float] = []
        for key, val in ckpt.items():
            if not (isinstance(val, tuple) and len(val) == 2):
                continue
            q = measure_reconstruction_quality(val[0], recon[key][0])
            max_abs = max(max_abs, q["max_abs_err"])
            rmses.append(q["rmse"])
            cos_sims.append(q["cosine_sim"])
            if np.isfinite(q["snr_db"]):
                snrs.append(q["snr_db"])

        results.append({
            "mode": mode,
            "orig_mib": round(orig_total_bytes / (1024**2), 3),
            "compressed_mib": round(comp_total_bytes / (1024**2), 3),
            "recurrent_orig_mib": round(orig_rec_bytes / (1024**2), 3),
            "recurrent_comp_mib": round(comp_rec_bytes / (1024**2), 3),
            "conv_mib": round(comp_conv_bytes / (1024**2), 3),
            "compression_ratio": round(ratio, 3),
            "theoretical_mult": round(compressed_gdn_bytes_multiplier(mode, base_bytes_per_elem=base_bytes), 4),
            "compress_ms": round(compress_ms, 2),
            "decompress_ms": round(decompress_ms, 2),
            "max_abs_err": round(max_abs, 6),
            "mean_rmse": round(float(np.mean(rmses)) if rmses else 0.0, 6),
            "mean_cosine_sim": round(float(np.mean(cos_sims)) if cos_sims else 1.0, 6),
            "mean_snr_db": round(float(np.mean(snrs)) if snrs else float("inf"), 2),
        })

    return {
        "benchmark": "gdn_ckpt_compress_synthetic",
        "shape": [1, args.heads, args.k_dim, args.v_dim],
        "layers": args.layers,
        "dtype": args.dtype,
        "iters": args.iters,
        "results": results,
    }


def run_gpu_benchmark(args: argparse.Namespace) -> dict[str, Any]:
    try:
        import torch  # type: ignore[import-not-found]
    except ImportError as exc:
        raise RuntimeError("Live GPU benchmark requires PyTorch installed.") from exc

    if not torch.cuda.is_available():
        raise RuntimeError("No CUDA/ROCm device available; use --synthetic for CPU benchmarking.")

    device = torch.device("cuda")
    torch_dtype = torch.bfloat16 if args.dtype in ("bf16", "bfloat16") else torch.float16 if args.dtype == "float16" else torch.float32
    ckpt: dict[str, Any] = {"position": 16384}
    for i in range(args.layers):
        state = torch.randn((1, args.heads, args.k_dim, args.v_dim), dtype=torch_dtype, device=device)
        conv = torch.randn((args.heads * args.k_dim, args.conv_k), dtype=torch_dtype, device=device)
        ckpt[f"layer.{i}.gdn"] = (state, conv)
    torch.cuda.synchronize()

    results: list[dict[str, Any]] = []
    for mode in VALID_COMPRESS_MODES:
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        for _ in range(args.iters):
            packed = compress_stashed_checkpoint(ckpt, mode=mode)
        torch.cuda.synchronize()
        compress_ms = (time.perf_counter() - t0) * 1000.0 / args.iters

        t1 = time.perf_counter()
        for _ in range(args.iters):
            recon = decompress_stashed_checkpoint(packed)
        torch.cuda.synchronize()
        decompress_ms = (time.perf_counter() - t1) * 1000.0 / args.iters

        q_sample = measure_reconstruction_quality(ckpt["layer.0.gdn"][0], recon["layer.0.gdn"][0])
        results.append({
            "mode": mode,
            "compress_ms": round(compress_ms, 2),
            "decompress_ms": round(decompress_ms, 2),
            "sample_cosine_sim": round(q_sample["cosine_sim"], 6),
            "sample_snr_db": round(q_sample["snr_db"], 2),
        })

    return {
        "benchmark": "gdn_ckpt_compress_gpu",
        "model_dir": str(args.model_dir),
        "shape": [1, args.heads, args.k_dim, args.v_dim],
        "layers": args.layers,
        "dtype": args.dtype,
        "results": results,
    }


def _print_table(report: dict[str, Any]) -> None:
    print(f"GDN Checkpoint Compression Benchmark ({report['benchmark']})")
    print(f"  layers={report['layers']} shape={report['shape']} dtype={report['dtype']}")
    print()
    if report["benchmark"].endswith("synthetic"):
        header = (
            f"{'mode':<18} {'orig MiB':>9} {'comp MiB':>9} {'ratio':>7} "
            f"{'comp ms':>8} {'decomp ms':>10} {'cos_sim':>9} {'SNR dB':>8}"
        )
        print(header)
        print("-" * len(header))
        for r in report["results"]:
            snr_str = "inf" if not np.isfinite(r["mean_snr_db"]) else f"{r['mean_snr_db']:.2f}"
            print(
                f"{r['mode']:<18} {r['orig_mib']:>9.2f} {r['compressed_mib']:>9.2f} {r['compression_ratio']:>6.2f}x "
                f"{r['compress_ms']:>8.2f} {r['decompress_ms']:>10.2f} {r['mean_cosine_sim']:>9.6f} {snr_str:>8}"
            )
    else:
        print(json.dumps(report, indent=2))


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Benchmark GDN recurrent checkpoint compression.")
    ap.add_argument("--synthetic", action="store_true", help="Run CPU/NumPy synthetic benchmark (no GPU/torch needed).")
    ap.add_argument("--model-dir", type=str, default=None, help="Optional model directory for live GPU benchmark.")
    ap.add_argument("--layers", type=int, default=30, help="Number of GDN recurrent layers (default: 30 for Qwen4-35B-A3B).")
    ap.add_argument("--heads", type=int, default=32, help="Number of value heads (default: 32).")
    ap.add_argument("--k-dim", type=int, default=128, help="Key head dim (default: 128).")
    ap.add_argument("--v-dim", type=int, default=128, help="Value head dim (default: 128).")
    ap.add_argument("--conv-k", type=int, default=4, help="Conv kernel width (default: 4).")
    ap.add_argument("--dtype", type=str, default="float16", choices=("float16", "bf16", "bfloat16", "float32"))
    ap.add_argument("--iters", type=int, default=3, help="Timing iterations per mode (default: 3).")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--json", action="store_true", help="Emit JSON output instead of table.")
    args = ap.parse_args(argv)

    if args.model_dir and not args.synthetic:
        report = run_gpu_benchmark(args)
    else:
        report = run_synthetic_benchmark(args)

    if args.json:
        print(json.dumps(report, indent=2))
    else:
        _print_table(report)
    return 0


if __name__ == "__main__":
    sys.exit(main())
