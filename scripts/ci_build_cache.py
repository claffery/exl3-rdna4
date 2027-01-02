#!/usr/bin/env python3
"""Deterministic content-hashed incremental Ninja object cache for ExLlamaV3 CI builds.

Works identically across Windows CUDA (nvcc + cl/clang-cl) and Windows ROCm
(hipcc + cl) without compiler-wrapper incompatibilities.

How it works:
1. After a successful build, `save` records SHA-256 hashes of all C/C++/CUDA/HIP
   sources, headers, and build scripts into `<src>/build/.exl3_src_manifest.json`,
   along with an `anchor_mtime_ns` strictly older than the oldest compiled `.obj`,
   and prunes `build/lib*` so the cached artifact stays compact.
2. On a subsequent run, after `actions/cache` restores `<src>/build`, `prepare`:
   - Invalidates the entire build directory if the toolchain, workspace path,
     or any global build file (`setup.py`, `cuda_flags.py`, `compat.h`) changed.
   - Restores `anchor_mtime_ns` on every unchanged source/header so Ninja keeps
     its cached `.obj`.
   - Builds a transitive `#include "..."` dependency graph across headers so
     changing a header invalidates every `.cu`/`.cpp` that transitively includes
     it (crucial on ROCm/hipcc where PyTorch does not emit `-MD` depfiles).
   - Deletes stale `.obj`/`.o` files for dirty translation units and deletes
     `build/lib*` + `*.pyd`/`*.exp`/`*.lib` so the final link always runs fresh.
"""
from __future__ import annotations

import argparse
from collections import defaultdict, deque
import hashlib
import json
import os
from pathlib import Path
import re
import shutil
import sys
import time
from typing import Any

MANIFEST_NAME = ".exl3_src_manifest.json"
MANIFEST_VERSION = 1

SOURCE_EXTS = {".cu", ".c", ".cc", ".cpp", ".cxx"}
HEADER_EXTS = {".h", ".hh", ".hpp", ".hxx", ".cuh", ".inl"}
TRACKED_EXTS = SOURCE_EXTS | HEADER_EXTS

GLOBAL_BUILD_FILES = (
    "setup.py",
    "pyproject.toml",
    "exllamav3/util/cuda_flags.py",
    "exllamav3/exllamav3_ext/rocm/compat.h",
)

INCLUDE_RE = re.compile(r'^\s*#\s*include\s*"([^"]+)"', re.MULTILINE)


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _norm_workspace(path: Path) -> str:
    return os.path.normcase(str(path.resolve()))


def _scan_tracked_files(src: Path) -> tuple[dict[str, str], dict[str, str]]:
    """Return (global_hashes, code_hashes) keyed by POSIX relative path."""
    global_hashes: dict[str, str] = {}
    for rel in GLOBAL_BUILD_FILES:
        p = src / rel
        if p.is_file():
            global_hashes[rel] = _sha256_file(p)

    code_hashes: dict[str, str] = {}
    ext_root = src / "exllamav3" / "exllamav3_ext"
    scan_root = ext_root if ext_root.is_dir() else src
    for root, dirs, files in os.walk(scan_root):
        dirs[:] = [d for d in dirs if d not in (".git", "build", "dist", "__pycache__")]
        root_p = Path(root)
        for fname in files:
            p = root_p / fname
            if p.suffix.lower() in TRACKED_EXTS:
                rel = p.relative_to(src).as_posix()
                code_hashes[rel] = _sha256_file(p)

    return global_hashes, code_hashes


def _build_reverse_include_graph(src: Path, code_files: set[str]) -> dict[str, set[str]]:
    """Map each included file -> set of files that directly `#include "..."` it."""
    by_basename: dict[str, list[str]] = defaultdict(list)
    for rel in code_files:
        by_basename[Path(rel).name].append(rel)

    ext_prefix = "exllamav3/exllamav3_ext/"
    rev: dict[str, set[str]] = defaultdict(set)

    for rel in code_files:
        p = src / rel
        try:
            text = p.read_text(encoding="utf-8", errors="ignore")
        except OSError:
            continue
        parent = Path(rel).parent
        for inc in INCLUDE_RE.findall(text):
            inc_norm = inc.replace("\\", "/")
            candidates: list[str] = []
            rel_cand = (parent / inc_norm).as_posix()
            # Resolve `..` components purely lexically
            rel_resolved = os.path.normpath(rel_cand).replace("\\", "/")
            if rel_resolved in code_files:
                candidates.append(rel_resolved)
            else:
                ext_cand = os.path.normpath(ext_prefix + inc_norm).replace("\\", "/")
                if ext_cand in code_files:
                    candidates.append(ext_cand)
                else:
                    # Conservative basename match so unconventional include paths never miss
                    base = Path(inc_norm).name
                    candidates.extend(by_basename.get(base, []))
            for target in candidates:
                rev[target].add(rel)

    return rev


def _expand_dirty_sources(
    dirty_files: set[str],
    code_files: set[str],
    rev_graph: dict[str, set[str]],
) -> set[str]:
    """Transitively expand dirty headers/sources to all affected translation units."""
    visited: set[str] = set(dirty_files)
    queue: deque[str] = deque(dirty_files)
    while queue:
        cur = queue.popleft()
        for dep in rev_graph.get(cur, ()):
            if dep not in visited:
                visited.add(dep)
                queue.append(dep)
    return {
        f for f in visited
        if f in code_files and Path(f).suffix.lower() in SOURCE_EXTS
    }


def _prune_lib_and_link_outputs(build_dir: Path) -> None:
    """Remove staged lib dirs and linked binaries so linking & packaging always refresh."""
    if not build_dir.is_dir():
        return
    for child in list(build_dir.iterdir()):
        if child.is_dir() and child.name.startswith("lib"):
            shutil.rmtree(child, ignore_errors=True)
    for root, _, files in os.walk(build_dir):
        root_p = Path(root)
        for fname in files:
            low = fname.lower()
            if low.endswith((".pyd", ".so", ".exp", ".lib", ".pdb")):
                try:
                    (root_p / fname).unlink()
                except OSError:
                    pass


def _is_obj_for_source(obj_rel_posix: str, src_rel_posix: str) -> bool:
    """Return True if an object file under build/temp* corresponds to `src_rel_posix`."""
    obj_low = obj_rel_posix.lower()
    for ext in (".obj.d", ".o.d", ".obj", ".o"):
        if obj_low.endswith(ext):
            obj_no_ext = obj_low[: -len(ext)]
            break
    else:
        return False

    src_no_ext = str(Path(src_rel_posix).with_suffix("")).replace("\\", "/").lower()
    if obj_no_ext.endswith("/" + src_no_ext) or obj_no_ext == src_no_ext:
        return True
    # Fallback: match exact filename stem if setuptools flattened build tree
    return Path(obj_no_ext).name == Path(src_no_ext).name


def _wipe_build(build_dir: Path, reason: str) -> None:
    print(f"[ci_build_cache] Clean rebuild required ({reason}); wiping {build_dir}", flush=True)
    if build_dir.exists():
        shutil.rmtree(build_dir, ignore_errors=True)


def prepare_cache(src: Path, *, toolchain: str) -> dict[str, Any]:
    """Prepare a restored `build/` directory for an incremental Ninja build."""
    src = src.resolve()
    build_dir = src / "build"
    manifest_path = build_dir / MANIFEST_NAME

    if not build_dir.is_dir() or not manifest_path.is_file():
        if build_dir.exists():
            _wipe_build(build_dir, "missing manifest")
        else:
            print("[ci_build_cache] Cold build (no cached build/ directory).", flush=True)
        return {"status": "cold", "invalidated_sources": 0, "kept_objects": 0}

    try:
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    except Exception as exc:
        _wipe_build(build_dir, f"corrupt manifest: {exc}")
        return {"status": "wiped", "reason": "corrupt_manifest"}

    if manifest.get("version") != MANIFEST_VERSION:
        _wipe_build(build_dir, "manifest version mismatch")
        return {"status": "wiped", "reason": "version_mismatch"}

    if manifest.get("toolchain") != toolchain:
        _wipe_build(build_dir, f"toolchain changed ({manifest.get('toolchain')} -> {toolchain})")
        return {"status": "wiped", "reason": "toolchain_mismatch"}

    if manifest.get("workspace_root") != _norm_workspace(src):
        _wipe_build(build_dir, "workspace root path changed")
        return {"status": "wiped", "reason": "workspace_mismatch"}

    anchor_ns = manifest.get("anchor_mtime_ns")
    if not isinstance(anchor_ns, int) or anchor_ns <= 0:
        _wipe_build(build_dir, "invalid anchor_mtime_ns")
        return {"status": "wiped", "reason": "invalid_anchor"}

    global_hashes, code_hashes = _scan_tracked_files(src)
    if manifest.get("global_files") != global_hashes:
        _wipe_build(build_dir, "global build file changed (setup.py / cuda_flags.py / compat.h)")
        return {"status": "wiped", "reason": "global_build_file_changed"}

    prev_files: dict[str, str] = manifest.get("files") or {}
    prev_set = set(prev_files.keys())
    cur_set = set(code_hashes.keys())

    # If a previously tracked header was deleted, wipe to avoid stale include state.
    deleted = prev_set - cur_set
    if any(Path(f).suffix.lower() in HEADER_EXTS for f in deleted):
        _wipe_build(build_dir, f"tracked header deleted ({len(deleted)} files)")
        return {"status": "wiped", "reason": "header_deleted"}

    changed_or_added: set[str] = set()
    unchanged: set[str] = set()
    for rel, digest in code_hashes.items():
        if prev_files.get(rel) == digest:
            unchanged.add(rel)
        else:
            changed_or_added.add(rel)

    rev_graph = _build_reverse_include_graph(src, cur_set)
    dirty_sources = _expand_dirty_sources(changed_or_added, cur_set, rev_graph)

    # Restore cached anchor mtime for unchanged files so Ninja reuses cached .obj files.
    for rel in unchanged:
        p = src / rel
        try:
            os.utime(p, ns=(anchor_ns, anchor_ns))
        except OSError:
            pass

    # Ensure dirty sources and modified headers have fresh mtime >= now.
    now_ns = time.time_ns()
    for rel in changed_or_added | dirty_sources:
        p = src / rel
        if p.exists():
            try:
                os.utime(p, ns=(now_ns, now_ns))
            except OSError:
                pass

    # Always remove staged lib* and linked binaries so linking runs fresh.
    _prune_lib_and_link_outputs(build_dir)

    # Delete .obj/.o files for dirty or deleted sources.
    stale_targets = dirty_sources | deleted
    removed_objs = 0
    kept_objs = 0
    for root, _, files in os.walk(build_dir):
        root_p = Path(root)
        for fname in files:
            low = fname.lower()
            if not low.endswith((".obj", ".o", ".obj.d", ".o.d")):
                continue
            full_p = root_p / fname
            rel_obj = full_p.relative_to(build_dir).as_posix()
            if any(_is_obj_for_source(rel_obj, s) for s in stale_targets):
                try:
                    full_p.unlink()
                    if low.endswith((".obj", ".o")):
                        removed_objs += 1
                except OSError:
                    pass
            elif low.endswith((".obj", ".o")):
                kept_objs += 1

    print(
        f"[ci_build_cache] Incremental build ready: {len(unchanged)} unchanged files, "
        f"{len(changed_or_added)} modified files, {len(dirty_sources)} dirty translation units "
        f"(removed {removed_objs} stale .obj, kept {kept_objs} cached .obj).",
        flush=True,
    )
    return {
        "status": "incremental",
        "unchanged_files": len(unchanged),
        "changed_files": len(changed_or_added),
        "dirty_sources": sorted(dirty_sources),
        "removed_objects": removed_objs,
        "kept_objects": kept_objs,
    }


def save_cache(src: Path, *, toolchain: str) -> dict[str, Any]:
    """Prune redundant staged libs and save source-hash manifest for next CI run."""
    src = src.resolve()
    build_dir = src / "build"
    if not build_dir.is_dir():
        print("[ci_build_cache] No build/ directory found; skipping manifest save.", flush=True)
        return {"status": "empty"}

    # Prune build/lib* so cache only stores temp* (.obj + ninja state).
    _prune_lib_and_link_outputs(build_dir)

    obj_mtimes: list[int] = []
    for root, _, files in os.walk(build_dir):
        root_p = Path(root)
        for fname in files:
            if fname.lower().endswith((".obj", ".o")):
                try:
                    obj_mtimes.append((root_p / fname).stat().st_mtime_ns)
                except OSError:
                    pass

    if not obj_mtimes:
        print("[ci_build_cache] No compiled .obj/.o files found; skipping manifest save.", flush=True)
        return {"status": "no_objects"}

    # Anchor strictly older than the oldest compiled .obj (2s margin avoids FS rounding).
    anchor_ns = max(1_000_000_000, min(obj_mtimes) - 2_000_000_000)
    global_hashes, code_hashes = _scan_tracked_files(src)

    manifest = {
        "version": MANIFEST_VERSION,
        "toolchain": toolchain,
        "workspace_root": _norm_workspace(src),
        "anchor_mtime_ns": anchor_ns,
        "global_files": global_hashes,
        "files": code_hashes,
    }
    manifest_path = build_dir / MANIFEST_NAME
    manifest_path.write_text(json.dumps(manifest, indent=2, sort_keys=True), encoding="utf-8")

    print(
        f"[ci_build_cache] Saved manifest ({len(code_hashes)} tracked files, "
        f"{len(obj_mtimes)} cached .obj files) -> {manifest_path}",
        flush=True,
    )
    return {
        "status": "saved",
        "tracked_files": len(code_hashes),
        "cached_objects": len(obj_mtimes),
        "anchor_mtime_ns": anchor_ns,
    }


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Incremental Ninja object cache helper for ExLlamaV3 CI.")
    sub = ap.add_subparsers(dest="command", required=True)
    for cmd_name in ("prepare", "save"):
        p = sub.add_parser(cmd_name)
        p.add_argument("--src", type=Path, required=True, help="Path to patched ExLlamaV3 checkout")
        p.add_argument("--toolchain", required=True, help="Toolchain fingerprint (e.g. cu128-torch2.11.0-sm89)")

    args = ap.parse_args(argv)
    if args.command == "prepare":
        prepare_cache(args.src, toolchain=args.toolchain)
        return 0
    if args.command == "save":
        save_cache(args.src, toolchain=args.toolchain)
        return 0
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
