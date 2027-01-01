#!/usr/bin/env python3
"""Portable cross-platform C++/CUDA/HIP extension builder for patched ExLlamaV3 v1.7.1.

Usage:
    python3 scripts/build_engine.py --src ./third_party/exllamav3 --backend rocm
    python3 scripts/build_engine.py --backend cuda --wheel-dir ./wheels
"""
from __future__ import annotations

import argparse
import os
from pathlib import Path
import shutil
import subprocess
import sys

REPO_ROOT = Path(__file__).resolve().parent.parent


def detect_backend(python: str) -> str:
    """Detect backend by running a Python command to check torch.version.hip."""
    try:
        result = subprocess.run(
            [python, "-c", "import torch; print('rocm' if torch.version.hip else 'cuda')"],
            capture_output=True,
            text=True,
            timeout=10,
        )
        if result.returncode == 0:
            return result.stdout.strip()
    except Exception:
        pass
    return "auto"


def main() -> int:
    ap = argparse.ArgumentParser(
        description="Build patched ExLlamaV3 extension (CUDA/HIP) for Windows and Linux"
    )
    ap.add_argument(
        "--src",
        type=Path,
        default=REPO_ROOT / "third_party" / "exllamav3",
        help="Path to patched ExLlamaV3 source directory",
    )
    ap.add_argument(
        "--python",
        default=sys.executable,
        help="Target Python interpreter",
    )
    ap.add_argument(
        "--backend",
        choices=("auto", "rocm", "cuda"),
        default="auto",
        help="Backend type (auto-detects if 'auto')",
    )
    ap.add_argument(
        "--arch",
        default=None,
        help="Target architecture (default: gfx1201 for rocm, 8.9 for cuda)",
    )
    ap.add_argument(
        "--jobs",
        type=int,
        default=None,
        help="Parallel build jobs (default: min(4, cpu_count) on Windows, min(16, cpu_count) on Linux)",
    )
    ap.add_argument("--clean", action="store_true", help="Remove build/ and *.egg-info before building")
    ap.add_argument("--install", action="store_true", help="Install via pip --no-build-isolation --no-deps")
    ap.add_argument("--wheel-dir", type=Path, help="Build wheel into this directory")
    ap.add_argument("--keep-rocm-env", action="store_true", help="Keep ambient ROCM_HOME/ROCM_PATH")
    ap.add_argument(
        "--clang-cl",
        type=Path,
        help="Path to clang-cl.exe for CUDA backend on Windows (optional)",
    )
    args = ap.parse_args()

    src = args.src.resolve()
    if not (src / "setup.py").is_file():
        print(f"[build_engine] ERROR: setup.py not found in {src}", file=sys.stderr)
        return 1

    # Detect backend if auto
    backend = args.backend
    if backend == "auto":
        backend = detect_backend(args.python)
        print(f"[build_engine] Auto-detected backend: {backend}")

    # Set default arch based on backend
    if args.arch is None:
        args.arch = "gfx1201" if backend == "rocm" else "8.9"

    # Set default jobs based on platform
    if args.jobs is None:
        cpu_count = os.cpu_count() or 8
        args.jobs = min(4, cpu_count) if os.name == "nt" else min(16, cpu_count)

    # Clean if requested
    if args.clean:
        build_dir = src / "build"
        if build_dir.exists():
            shutil.rmtree(build_dir)
            print(f"[build_engine] Removed {build_dir}")
        for egg_info in src.glob("*.egg-info"):
            shutil.rmtree(egg_info)
            print(f"[build_engine] Removed {egg_info}")

    # Set up environment
    env = os.environ.copy()
    env["MAX_JOBS"] = str(args.jobs)

    if os.name == "nt":
        env.setdefault("DISTUTILS_USE_SDK", "1")

    if backend == "rocm":
        env["PYTORCH_ROCM_ARCH"] = args.arch
        env.setdefault("EXLLAMA_EXT_COMPRESS", "0")
        if not args.keep_rocm_env:
            # Clear ROCM_HOME and ROCM_PATH unless --keep-rocm-env
            env.pop("ROCM_HOME", None)
            env.pop("ROCM_PATH", None)
        # Never set -flto on Windows
        if os.name != "nt":
            env.setdefault("LDFLAGS", f"-flto={args.jobs}")
    elif backend == "cuda":
        env["TORCH_CUDA_ARCH_LIST"] = args.arch
        env.setdefault("EXLLAMA_EXT_COMPRESS", "auto")
        if args.clang_cl:
            env["EXL3_MOE_CLANG_CL"] = str(args.clang_cl.resolve())

    # Determine action
    if args.wheel_dir:
        wheel_dir = args.wheel_dir.resolve()
        wheel_dir.mkdir(parents=True, exist_ok=True)
        cmd = [
            args.python,
            "-m",
            "pip",
            "wheel",
            "--no-build-isolation",
            "--no-deps",
            "-w",
            str(wheel_dir),
            str(src),
        ]
        print(f"[build_engine] Building wheel to {wheel_dir}")
    elif args.install:
        cmd = [args.python, "-m", "pip", "install", "--no-build-isolation", "--no-deps", str(src)]
        print(f"[build_engine] Installing from {src}")
    else:
        # Default: build_ext --inplace
        cmd = [args.python, "setup.py", "build_ext", "--inplace"]
        print(f"[build_engine] Building extension in-place")

    print(f"[build_engine] cwd={src} backend={backend} arch={args.arch} jobs={args.jobs}")
    print(f"[build_engine] running: {' '.join(cmd)}", flush=True)

    proc = subprocess.run(cmd, cwd=str(src), env=env)
    return proc.returncode


if __name__ == "__main__":
    raise SystemExit(main())