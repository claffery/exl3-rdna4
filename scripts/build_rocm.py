#!/usr/bin/env python3
"""Portable ROCm/HIP C++ extension builder for patched ExLlamaV3 on RDNA 4 (gfx1201).

Usage:
    python3 scripts/build_rocm.py --src ./third_party/exllamav3 --arch gfx1201
    python3 scripts/build_rocm.py --src ./third_party/exllamav3 --install
"""
from __future__ import annotations

import argparse
import os
from pathlib import Path
import shutil
import subprocess
import sys

REPO_ROOT = Path(__file__).resolve().parents[1]


def main() -> int:
    ap = argparse.ArgumentParser(description="Build patched ExLlamaV3 ROCm extension for RDNA 4.")
    ap.add_argument("--src", type=Path, default=REPO_ROOT / "third_party" / "exllamav3",
                    help="Path to patched ExLlamaV3 source directory")
    ap.add_argument("--python", default=sys.executable,
                    help="Target Python interpreter inside your ROCm PyTorch environment")
    ap.add_argument("--arch", default=os.environ.get("PYTORCH_ROCM_ARCH", "gfx1201"),
                    help="ROCm GPU target architecture (default: gfx1201 for RX 9070 / 9070 XT)")
    ap.add_argument("--jobs", type=int, default=max(1, min(16, (os.cpu_count() or 8))),
                    help="Parallel ninja/compiler jobs (default: min(16, cpu_count))")
    ap.add_argument("--clean", action="store_true", help="Remove existing build/ directory first")
    ap.add_argument("--install", action="store_true",
                    help="Install via pip --no-build-isolation --no-deps instead of build_ext --inplace")
    ap.add_argument("--keep-rocm-env", action="store_true",
                    help="Keep ambient ROCM_HOME/ROCM_PATH instead of letting rocm-sdk-devel wheels resolve them")
    args = ap.parse_args()

    src = args.src.resolve()
    if not (src / "setup.py").is_file():
        print(f"[build_rocm] ERROR: setup.py not found in {src}. Run scripts/apply_patches.py first.", file=sys.stderr)
        return 1

    if args.clean and (src / "build").exists():
        shutil.rmtree(src / "build")

    env = os.environ.copy()
    if not args.keep_rocm_env:
        # Avoid stale system ROCM_HOME/ROCM_PATH shadowing pip-installed rocm-sdk-devel headers.
        env.pop("ROCM_HOME", None)
        env.pop("ROCM_PATH", None)
    env["PYTORCH_ROCM_ARCH"] = args.arch
    env["MAX_JOBS"] = str(args.jobs)
    env.setdefault("EXLLAMA_EXT_COMPRESS", "0")
    if os.name != "nt":
        env.setdefault("LDFLAGS", f"-flto={args.jobs}")
    else:
        env.setdefault("DISTUTILS_USE_SDK", "1")

    if args.install:
        cmd = [args.python, "-m", "pip", "install", "--no-build-isolation", "--no-deps", "-v", str(src)]
    else:
        cmd = [args.python, "setup.py", "build_ext", "--inplace"]

    print(f"[build_rocm] cwd={src} arch={args.arch} jobs={args.jobs}", flush=True)
    print(f"[build_rocm] running: {' '.join(cmd)}", flush=True)
    proc = subprocess.run(cmd, cwd=str(src), env=env)
    return proc.returncode


if __name__ == "__main__":
    raise SystemExit(main())
