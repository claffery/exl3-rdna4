#!/usr/bin/env python3
"""Clone or verify pinned upstream ExLlamaV3 v1.7.1 and apply patches 0001..0014.

Usage:
    python3 scripts/apply_patches.py --dest ./third_party/exllamav3
    python3 scripts/apply_patches.py --dest ./third_party/exllamav3 --check-only
"""
from __future__ import annotations

import argparse
from pathlib import Path
import subprocess
import sys

REPO_ROOT = Path(__file__).resolve().parents[1]
PATCH_DIR = REPO_ROOT / "patches"
UPSTREAM_URL_DEFAULT = "https://github.com/turboderp-org/exllamav3.git"
UPSTREAM_PIN = (PATCH_DIR / "UPSTREAM_PIN").read_text(encoding="ascii").strip()


def list_patches(patch_dir: Path = PATCH_DIR) -> list[Path]:
    return sorted(patch_dir.glob("[0-9][0-9][0-9][0-9]-*.patch"))


def run_git(cwd: Path | None, *args: str, check: bool = True) -> subprocess.CompletedProcess[str]:
    cmd = ["git", *args]
    return subprocess.run(cmd, cwd=str(cwd) if cwd else None, text=True, capture_output=True, check=check)


def apply_patch(repo_dir: Path, patch: Path) -> None:
    lf_bytes = patch.read_bytes().replace(b"\r\n", b"\n")
    subprocess.run(
        ["git", "-C", str(repo_dir), "apply", "--check", "-"],
        input=lf_bytes,
        check=True,
    )
    subprocess.run(
        ["git", "-C", str(repo_dir), "apply", "-"],
        input=lf_bytes,
        check=True,
    )


def ensure_checkout(dest: Path, upstream_repo: str, pin: str) -> None:
    fresh = False
    if not dest.exists():
        dest.parent.mkdir(parents=True, exist_ok=True)
        print(f"[apply_patches] Cloning {upstream_repo} -> {dest}", flush=True)
        subprocess.run(["git", "-c", "core.autocrlf=false", "clone", "--no-checkout", upstream_repo, str(dest)], check=True)
        fresh = True
    head = run_git(dest, "rev-parse", "HEAD", check=False)
    if fresh or head.returncode != 0 or head.stdout.strip() != pin:
        print(f"[apply_patches] Checking out pinned upstream commit {pin}", flush=True)
        if not fresh:
            subprocess.run(["git", "-C", str(dest), "fetch", "--tags", "origin"], check=False)
        subprocess.run(["git", "-C", str(dest), "-c", "core.autocrlf=false", "checkout", "--force", pin], check=True)


def main() -> int:
    ap = argparse.ArgumentParser(description="Apply verified RDNA 4 patches to pinned ExLlamaV3 v1.7.1.")
    ap.add_argument("--dest", type=Path, default=REPO_ROOT / "third_party" / "exllamav3",
                    help="Destination path for upstream ExLlamaV3 checkout")
    ap.add_argument("--upstream-repo", default=UPSTREAM_URL_DEFAULT,
                    help="Upstream git URL or local mirror path")
    ap.add_argument("--pin", default=UPSTREAM_PIN, help="Pinned upstream ExLlamaV3 commit SHA")
    ap.add_argument("--check-only", action="store_true",
                    help="Verify patches apply cleanly without modifying the target tree")
    ap.add_argument("--reset", action="store_true",
                    help="Reset an existing checkout back to the pinned commit before applying")
    args = ap.parse_args()

    patches = list_patches()
    if not patches:
        print(f"[apply_patches] ERROR: no patches found in {PATCH_DIR}", file=sys.stderr)
        return 1

    dest = args.dest.resolve()
    ensure_checkout(dest, args.upstream_repo, args.pin)

    if args.reset:
        subprocess.run(["git", "-C", str(dest), "reset", "--hard", args.pin], check=True)
        subprocess.run(["git", "-C", str(dest), "clean", "-fd"], check=True)

    status = run_git(dest, "status", "--porcelain")
    if status.stdout.strip():
        print(
            f"[apply_patches] ERROR: {dest} has uncommitted modifications; pass --reset to restore {args.pin}",
            file=sys.stderr,
        )
        return 1

    if args.check_only:
        # Validate sequential patch application in an isolated temporary clone/worktree
        import tempfile
        with tempfile.TemporaryDirectory(prefix="exl3-patch-check-") as td:
            tmp = Path(td) / "src"
            subprocess.run(["git", "-c", "core.autocrlf=false", "clone", "--no-checkout", str(dest), str(tmp)], check=True,
                           stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
            subprocess.run(["git", "-C", str(tmp), "-c", "core.autocrlf=false", "checkout", "--quiet", args.pin], check=True)
            for patch in patches:
                apply_patch(tmp, patch)
                print(f"[apply_patches] CHECK OK: {patch.name}", flush=True)
        print(f"[apply_patches] All {len(patches)} patches apply cleanly on {args.pin[:12]}.")
        return 0

    for patch in patches:
        apply_patch(dest, patch)
        print(f"[apply_patches] APPLIED: {patch.name}", flush=True)

    print(f"[apply_patches] Successfully applied {len(patches)} patches to {dest} (base {args.pin[:12]}).")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
