#!/usr/bin/env python3
"""Reproducible, resumable EXL3 quantization driver for KRAFTON/Raon-1-nano.

Supports the priority quantization presets (4.0bpw primary, 6.0bpw, 3.0bpw,
8.0bpw), custom per-component bit overrides, and PLE-only bitrate ablations
(either fresh or cloning/reusing a completed 4.0bpw work directory's backbone
qtensors).

Safety:
  Before launching any GPU conversion (unless --dry-run is set), performs a
  preflight VRAM check and refuses to start if less than --min-free-vram-gib
  (default 8.0 GiB) is free, protecting any resident production server.

Example usage:
  # Preview the primary 4.0bpw command without touching the GPU
  python scripts/raon1_nano/quantize_raon.py --preset 4.0bpw --dry-run

  # Run primary 4.0bpw conversion with tighter host RAM calibration rows
  python scripts/raon1_nano/quantize_raon.py --preset 4.0bpw --cal-rows 128

  # Resume an interrupted conversion
  python scripts/raon1_nano/quantize_raon.py --preset 4.0bpw --resume

  # Run PLE bitrate ablation reusing a completed 4.0bpw work dir
  python scripts/raon1_nano/quantize_raon.py --ple-ablation \\
      --ple-bits-list 2,3,4,6,16 \\
      --reuse-work-dir /home/cole/Models/EXL3-staging/raon1-nano-work-4.0bpw
"""
from __future__ import annotations

import argparse
import dataclasses
import datetime as dt
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time
from typing import Any


REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_IN_DIR = Path("/home/cole/Models/KRAFTON/Raon-1-nano")
DEFAULT_OUT_ROOT = Path("/home/cole/Models/KRAFTON")
DEFAULT_WORK_ROOT = Path("/home/cole/Models/EXL3-staging")
DEFAULT_PYTHON = Path(
    "/home/cole/Projects/qwen4-exl3-performance-lab/.local/runtime-dev/venv/bin/python"
)

# Priority order: 4.0bpw primary -> 6.0bpw -> 3.0bpw -> 8.0bpw.
PRESETS: dict[str, dict[str, Any]] = {
    "4.0bpw": {
        "bits": 4.0,
        "head_bits": 6.0,
        "embed_bits": 4,
        "ple_embed_bits": 4,
        "mtp_bits": 4.0,
        "description": "Primary balanced target (4.0 bpw backbone, 6b head, 4b embed/PLE/MTP)",
    },
    "6.0bpw": {
        "bits": 6.0,
        "head_bits": 6.0,
        "embed_bits": 6,
        "ple_embed_bits": 6,
        "mtp_bits": 6.0,
        "description": "High-quality preset (6.0 bpw across all components)",
    },
    "3.0bpw": {
        "bits": 3.0,
        "head_bits": 4.0,
        "embed_bits": 3,
        "ple_embed_bits": 3,
        "mtp_bits": 4.0,
        "description": "Compact footprint preset (3.0 bpw backbone/embed/PLE, 4b head/MTP)",
    },
    "8.0bpw": {
        "bits": 8.0,
        "head_bits": 8.0,
        "embed_bits": 8,
        "ple_embed_bits": 8,
        "mtp_bits": 8.0,
        "description": "Near-lossless reference preset (8.0 bpw across all components)",
    },
}


@dataclasses.dataclass
class QuantJobSpec:
    tag: str
    in_dir: Path
    work_dir: Path
    out_dir: Path
    bits: float
    head_bits: float
    embed_bits: int
    ple_embed_bits: int
    mtp_bits: float
    cal_rows: int
    cal_cols: int
    checkpoint_interval: int
    codebook: str
    devices: str
    resume: bool
    python_bin: Path
    extra_args: list[str]
    reused_from_work_dir: Path | None = None

    def build_env(self) -> dict[str, str]:
        env = os.environ.copy()
        py_paths = [
            str(REPO_ROOT / "third_party" / "exllamav3"),
            str(REPO_ROOT / "src"),
        ]
        existing = env.get("PYTHONPATH", "")
        if existing:
            py_paths.append(existing)
        env["PYTHONPATH"] = ":".join(py_paths)
        return env

    def build_cmd(self) -> list[str]:
        cmd = [
            str(self.python_bin),
            "-m",
            "exllamav3.conversion.convert_model",
            "-i",
            str(self.in_dir),
            "-w",
            str(self.work_dir),
            "-o",
            str(self.out_dir),
            "-b",
            f"{self.bits:g}",
            "-hb",
            f"{self.head_bits:g}",
            "-eb",
            str(self.embed_bits),
            "-peb",
            str(self.ple_embed_bits),
            "-mb",
            f"{self.mtp_bits:g}",
            "-cr",
            str(self.cal_rows),
            "-cc",
            str(self.cal_cols),
            "-cpi",
            str(self.checkpoint_interval),
            "-cb",
            self.codebook,
            "-d",
            self.devices,
        ]
        if self.resume:
            cmd.append("-r")
        if self.extra_args:
            cmd.extend(self.extra_args)
        return cmd

    def to_manifest(self, *, status: str, dry_run: bool) -> dict[str, Any]:
        return {
            "schema": "raon1_nano.quantize_manifest.v1",
            "status": status,
            "dry_run": dry_run,
            "timestamp_utc": dt.datetime.now(dt.timezone.utc).isoformat(),
            "tag": self.tag,
            "repo_root": str(REPO_ROOT),
            "python": str(self.python_bin),
            "in_dir": str(self.in_dir),
            "work_dir": str(self.work_dir),
            "out_dir": str(self.out_dir),
            "reused_from_work_dir": (
                str(self.reused_from_work_dir) if self.reused_from_work_dir else None
            ),
            "settings": {
                "bits": self.bits,
                "head_bits": self.head_bits,
                "embed_bits": self.embed_bits,
                "ple_embed_bits": self.ple_embed_bits,
                "mtp_bits": self.mtp_bits,
                "cal_rows": self.cal_rows,
                "cal_cols": self.cal_cols,
                "checkpoint_interval": self.checkpoint_interval,
                "codebook": self.codebook,
                "devices": self.devices,
                "resume": self.resume,
                "extra_args": self.extra_args,
            },
            "command": self.build_cmd(),
            "pythonpath": self.build_env()["PYTHONPATH"],
        }


def query_free_vram_gib(device_index: int = 0) -> tuple[float, float] | None:
    """Return (free_gib, total_gib) for the target GPU without allocating tensors."""
    try:
        import torch

        if torch.cuda.is_available():
            free_b, total_b = torch.cuda.mem_get_info(device_index)
            return free_b / (1024**3), total_b / (1024**3)
    except Exception:
        pass

    # Fallback: rocm-smi JSON output
    try:
        res = subprocess.run(
            ["rocm-smi", "--showmeminfo", "vram", "--json"],
            capture_output=True,
            text=True,
            timeout=10,
            check=False,
        )
        if res.returncode == 0 and res.stdout.strip():
            data = json.loads(res.stdout)
            keys = sorted(data.keys())
            if device_index < len(keys):
                entry = data[keys[device_index]]
                total_b = float(entry["VRAM Total Memory (B)"])
                used_b = float(entry["VRAM Total Used Memory (B)"])
                return (total_b - used_b) / (1024**3), total_b / (1024**3)
    except Exception:
        pass

    return None


def preflight_vram_check(min_free_gib: float, devices: str) -> None:
    """Abort if any requested device has less than min_free_gib free VRAM."""
    if min_free_gib <= 0:
        return
    dev_indices = [int(x.strip()) for x in devices.split(",") if x.strip()]
    for idx in dev_indices:
        info = query_free_vram_gib(idx)
        if info is None:
            print(
                f"[preflight] ERROR: Could not inspect free VRAM for device {idx}. "
                "Refusing to start quantization without confirming >= "
                f"{min_free_gib:.1f} GiB free VRAM (use --dry-run to inspect command).",
                file=sys.stderr,
            )
            sys.exit(2)
        free_gib, total_gib = info
        print(
            f"[preflight] GPU {idx}: {free_gib:.2f} GiB free / {total_gib:.2f} GiB total "
            f"(required >= {min_free_gib:.2f} GiB)"
        )
        if free_gib < min_free_gib:
            print(
                f"[preflight] REFUSING TO START: GPU {idx} has only {free_gib:.2f} GiB "
                f"free VRAM (< {min_free_gib:.2f} GiB threshold). A production server "
                "may be occupying the GPU. Stop/pause the GPU workload or wait until "
                "enough VRAM is free, then re-run.",
                file=sys.stderr,
            )
            sys.exit(2)


def _is_ple_qtensor(filename: str) -> bool:
    return "per_layer_inputs.table" in filename


def prepare_ple_ablation_workdir(
    source_work_dir: Path,
    target_work_dir: Path,
    ple_bits: int,
    dry_run: bool,
) -> dict[str, Any]:
    """Create a non-destructive work_dir cloning backbone qtensors from source_work_dir.

    Symlinks all non-PLE files/qtensors from source_work_dir into target_work_dir so
    the source work_dir is never mutated. Copies any job_new.json/job.json state if
    present so operators can inspect the exact inherited settings.
    """
    plan = {
        "source_work_dir": str(source_work_dir),
        "target_work_dir": str(target_work_dir),
        "ple_bits": ple_bits,
        "symlinked_entries": 0,
        "skipped_ple_entries": 0,
    }
    if not source_work_dir.exists():
        plan["warning"] = "source_work_dir does not exist yet"
        return plan

    if not dry_run:
        target_work_dir.mkdir(parents=True, exist_ok=True)

    for entry in sorted(source_work_dir.iterdir()):
        name = entry.name
        if name in {"conversion.log", "quantize_manifest.json"}:
            continue
        if _is_ple_qtensor(name):
            plan["skipped_ple_entries"] += 1
            continue
        dest = target_work_dir / name
        plan["symlinked_entries"] += 1
        if dry_run:
            continue
        if dest.exists() or dest.is_symlink():
            continue
        if entry.is_file() and name.endswith(".json"):
            shutil.copy2(entry, dest)
        else:
            os.symlink(entry, dest)
    return plan


def write_manifest(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")


def run_job(spec: QuantJobSpec, *, dry_run: bool) -> int:
    cmd = spec.build_cmd()
    env = spec.build_env()
    log_path = spec.work_dir / "conversion.log"
    manifest_path = spec.work_dir / "quantize_manifest.json"

    print(f"\n=== Raon-1-nano EXL3 Quantization: {spec.tag} ===")
    print(f"  in_dir:   {spec.in_dir}")
    print(f"  work_dir: {spec.work_dir}")
    print(f"  out_dir:  {spec.out_dir}")
    print(
        f"  rates:    bits={spec.bits:g} head={spec.head_bits:g} "
        f"embed={spec.embed_bits} ple={spec.ple_embed_bits} mtp={spec.mtp_bits:g}"
    )
    print(
        f"  cal:      rows={spec.cal_rows} cols={spec.cal_cols} "
        f"cpi={spec.checkpoint_interval}s codebook={spec.codebook} devices={spec.devices}"
    )
    print(f"  cmd:      {' '.join(cmd)}")

    if dry_run:
        print(f"  [dry-run] Would write manifest to {manifest_path}")
        print(f"  [dry-run] Would tee logs to {log_path}")
        return 0

    spec.work_dir.mkdir(parents=True, exist_ok=True)
    spec.out_dir.mkdir(parents=True, exist_ok=True)

    manifest = spec.to_manifest(status="running", dry_run=False)
    manifest["log_path"] = str(log_path)
    write_manifest(manifest_path, manifest)

    t0 = time.monotonic()
    with log_path.open("a", encoding="utf-8") as log_f:
        log_f.write(
            f"\n--- START {dt.datetime.now(dt.timezone.utc).isoformat()} | tag={spec.tag} ---\n"
        )
        log_f.write(f"CMD: {' '.join(cmd)}\n")
        log_f.flush()
        proc = subprocess.Popen(
            cmd,
            env=env,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            bufsize=1,
        )
        assert proc.stdout is not None
        for line in proc.stdout:
            sys.stdout.write(line)
            sys.stdout.flush()
            log_f.write(line)
        rc = proc.wait()
        elapsed = time.monotonic() - t0
        log_f.write(
            f"--- END {dt.datetime.now(dt.timezone.utc).isoformat()} | rc={rc} | elapsed={elapsed:.1f}s ---\n"
        )

    manifest["status"] = "completed" if rc == 0 else "failed"
    manifest["exit_code"] = rc
    manifest["elapsed_seconds"] = round(elapsed, 2)
    manifest["finished_utc"] = dt.datetime.now(dt.timezone.utc).isoformat()
    write_manifest(manifest_path, manifest)
    return rc


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument(
        "--preset",
        choices=sorted(PRESETS.keys()),
        default="4.0bpw",
        help="Quantization preset (default: 4.0bpw primary)",
    )
    parser.add_argument(
        "--tag",
        type=str,
        default=None,
        help="Tag suffix for output/work directories (default: preset name)",
    )
    parser.add_argument("--in-dir", type=Path, default=DEFAULT_IN_DIR)
    parser.add_argument("--work-dir", type=Path, default=None)
    parser.add_argument("--out-dir", type=Path, default=None)
    parser.add_argument("--python", type=Path, default=DEFAULT_PYTHON)

    # Bitrate overrides
    parser.add_argument("--bits", type=float, default=None)
    parser.add_argument("--head-bits", type=float, default=None)
    parser.add_argument("--embed-bits", type=int, default=None)
    parser.add_argument("--ple-embed-bits", type=int, default=None)
    parser.add_argument("--mtp-bits", type=float, default=None)

    # Calibration & runtime knobs
    parser.add_argument("--cal-rows", type=int, default=250, help="Default 250; use 128 for tight host RAM")
    parser.add_argument("--cal-cols", type=int, default=2048)
    parser.add_argument("--checkpoint-interval", type=int, default=120)
    parser.add_argument("--codebook", type=str, default="mul1")
    parser.add_argument("--devices", type=str, default="0")
    parser.add_argument("--resume", action="store_true")

    # PLE ablation sweep
    parser.add_argument(
        "--ple-ablation",
        action="store_true",
        help="Sweep PLE embedding bitrates on top of the selected preset (default 4.0bpw)",
    )
    parser.add_argument(
        "--ple-bits-list",
        type=str,
        default="2,3,4,6,16",
        help="Comma-separated PLE bitrates for --ple-ablation (default: 2,3,4,6,16)",
    )
    parser.add_argument(
        "--reuse-work-dir",
        type=Path,
        default=None,
        help="Optional completed 4.0bpw work_dir whose backbone qtensors are symlinked into each ablation work_dir",
    )

    # Safety & preview
    parser.add_argument("--min-free-vram-gib", type=float, default=8.0)
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument(
        "--extra-args",
        nargs=argparse.REMAINDER,
        default=[],
        help="Additional arguments forwarded verbatim to convert_model.py",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    preset = PRESETS[args.preset]

    bits = args.bits if args.bits is not None else float(preset["bits"])
    head_bits = args.head_bits if args.head_bits is not None else float(preset["head_bits"])
    embed_bits = args.embed_bits if args.embed_bits is not None else int(preset["embed_bits"])
    ple_embed_bits = (
        args.ple_embed_bits if args.ple_embed_bits is not None else int(preset["ple_embed_bits"])
    )
    mtp_bits = args.mtp_bits if args.mtp_bits is not None else float(preset["mtp_bits"])

    extra_args = list(args.extra_args)
    if extra_args and extra_args[0] == "--":
        extra_args = extra_args[1:]

    if not args.dry_run:
        if not args.in_dir.exists():
            print(f"[error] Input model directory not found: {args.in_dir}", file=sys.stderr)
            return 1
        preflight_vram_check(args.min_free_vram_gib, args.devices)

    jobs: list[QuantJobSpec] = []
    if args.ple_ablation:
        ple_rates = [int(x.strip()) for x in args.ple_bits_list.split(",") if x.strip()]
        base_tag = args.tag or args.preset
        for peb in ple_rates:
            tag = f"{base_tag}-ple{peb}"
            work_dir = DEFAULT_WORK_ROOT / f"raon1-nano-work-{tag}"
            out_dir = DEFAULT_OUT_ROOT / f"Raon-1-nano-EXL3-{tag}"
            resume = args.resume
            reused = None
            if args.reuse_work_dir is not None:
                prep = prepare_ple_ablation_workdir(
                    args.reuse_work_dir, work_dir, peb, dry_run=args.dry_run
                )
                print(f"[ple-ablation] ple={peb} reuse plan: {json.dumps(prep)}")
                resume = True
                reused = args.reuse_work_dir
            jobs.append(
                QuantJobSpec(
                    tag=tag,
                    in_dir=args.in_dir,
                    work_dir=work_dir,
                    out_dir=out_dir,
                    bits=bits,
                    head_bits=head_bits,
                    embed_bits=embed_bits,
                    ple_embed_bits=peb,
                    mtp_bits=mtp_bits,
                    cal_rows=args.cal_rows,
                    cal_cols=args.cal_cols,
                    checkpoint_interval=args.checkpoint_interval,
                    codebook=args.codebook,
                    devices=args.devices,
                    resume=resume,
                    python_bin=args.python,
                    extra_args=extra_args,
                    reused_from_work_dir=reused,
                )
            )
    else:
        tag = args.tag or args.preset
        work_dir = args.work_dir or (DEFAULT_WORK_ROOT / f"raon1-nano-work-{tag}")
        out_dir = args.out_dir or (DEFAULT_OUT_ROOT / f"Raon-1-nano-EXL3-{tag}")
        jobs.append(
            QuantJobSpec(
                tag=tag,
                in_dir=args.in_dir,
                work_dir=work_dir,
                out_dir=out_dir,
                bits=bits,
                head_bits=head_bits,
                embed_bits=embed_bits,
                ple_embed_bits=ple_embed_bits,
                mtp_bits=mtp_bits,
                cal_rows=args.cal_rows,
                cal_cols=args.cal_cols,
                checkpoint_interval=args.checkpoint_interval,
                codebook=args.codebook,
                devices=args.devices,
                resume=args.resume,
                python_bin=args.python,
                extra_args=extra_args,
            )
        )

    for job in jobs:
        rc = run_job(job, dry_run=args.dry_run)
        if rc != 0:
            print(f"[error] Job {job.tag} exited with code {rc}", file=sys.stderr)
            return rc
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
