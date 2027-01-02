"""Unit tests for scripts/ci_build_cache.py incremental CI object caching."""
from __future__ import annotations

import importlib.util
import os
from pathlib import Path
import tempfile
import time
import unittest

REPO_ROOT = Path(__file__).resolve().parents[1]
SCRIPT_PATH = REPO_ROOT / "scripts" / "ci_build_cache.py"

_SPEC = importlib.util.spec_from_file_location("ci_build_cache", SCRIPT_PATH)
assert _SPEC is not None and _SPEC.loader is not None
ci_build_cache = importlib.util.module_from_spec(_SPEC)
_SPEC.loader.exec_module(ci_build_cache)


def _create_fake_tree(root: Path) -> dict[str, Path]:
    """Create a minimal ExLlamaV3-like C++/CUDA source tree + build directory."""
    ext = root / "exllamav3" / "exllamav3_ext"
    (ext / "libtorch").mkdir(parents=True, exist_ok=True)
    (ext / "quant").mkdir(parents=True, exist_ok=True)
    (ext / "rocm").mkdir(parents=True, exist_ok=True)
    (root / "exllamav3" / "util").mkdir(parents=True, exist_ok=True)

    files = {
        "setup.py": root / "setup.py",
        "cuda_flags.py": root / "exllamav3" / "util" / "cuda_flags.py",
        "compat.h": ext / "rocm" / "compat.h",
        "common.h": ext / "libtorch" / "common.h",
        "moe_residency.h": ext / "libtorch" / "moe_residency.h",
        "moe_residency.cu": ext / "libtorch" / "moe_residency.cu",
        "blocksparse_mlp.cu": ext / "libtorch" / "blocksparse_mlp.cu",
        "exl3_moe.cu": ext / "quant" / "exl3_moe.cu",
    }
    files["setup.py"].write_text("from setuptools import setup\n", encoding="utf-8")
    files["cuda_flags.py"].write_text("FLAGS = []\n", encoding="utf-8")
    files["compat.h"].write_text("#pragma once\n", encoding="utf-8")
    files["common.h"].write_text("#pragma once\n#define COMMON_V 1\n", encoding="utf-8")
    files["moe_residency.h"].write_text('#pragma once\n#include "common.h"\n', encoding="utf-8")
    files["moe_residency.cu"].write_text('#include "moe_residency.h"\nint f() { return 1; }\n', encoding="utf-8")
    files["blocksparse_mlp.cu"].write_text('#include "moe_residency.h"\nint g() { return 2; }\n', encoding="utf-8")
    files["exl3_moe.cu"].write_text("int h() { return 3; }\n", encoding="utf-8")

    # Simulate compiled build/temp* objects and build/lib* output
    obj_dir = root / "build" / "temp.win-amd64-cpython-312" / "Release" / "exllamav3" / "exllamav3_ext"
    (obj_dir / "libtorch").mkdir(parents=True, exist_ok=True)
    (obj_dir / "quant").mkdir(parents=True, exist_ok=True)
    for rel in ("libtorch/moe_residency.obj", "libtorch/blocksparse_mlp.obj", "quant/exl3_moe.obj"):
        (obj_dir / rel).write_bytes(b"OBJ")
    lib_dir = root / "build" / "lib.win-amd64-cpython-312" / "exllamav3"
    lib_dir.mkdir(parents=True, exist_ok=True)
    (lib_dir / "exllamav3_ext.pyd").write_bytes(b"PYD")
    return files


class CIBuildCacheTests(unittest.TestCase):
    def test_cold_prepare_and_save_prunes_lib(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            _create_fake_tree(root)
            # Remove build/ to simulate first cold build
            import shutil
            shutil.rmtree(root / "build")
            res = ci_build_cache.prepare_cache(root, toolchain="cu128-sm89")
            self.assertEqual(res["status"], "cold")

            # After build completes, save writes manifest and prunes build/lib*
            _create_fake_tree(root)
            saved = ci_build_cache.save_cache(root, toolchain="cu128-sm89")
            self.assertEqual(saved["status"], "saved")
            self.assertEqual(saved["cached_objects"], 3)
            self.assertTrue((root / "build" / ci_build_cache.MANIFEST_NAME).is_file())
            self.assertFalse((root / "build" / "lib.win-amd64-cpython-312").exists())

    def test_single_cu_change_invalidates_only_that_obj(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            files = _create_fake_tree(root)
            saved = ci_build_cache.save_cache(root, toolchain="rocm10-gfx1201")
            anchor_ns = saved["anchor_mtime_ns"]

            # Simulate fresh checkout resetting all source mtimes to now + 10s,
            # with only moe_residency.cu edited.
            future_ns = time.time_ns() + 10_000_000_000
            for p in files.values():
                os.utime(p, ns=(future_ns, future_ns))
            files["moe_residency.cu"].write_text('#include "moe_residency.h"\nint f() { return 42; }\n', encoding="utf-8")

            res = ci_build_cache.prepare_cache(root, toolchain="rocm10-gfx1201")
            self.assertEqual(res["status"], "incremental")
            self.assertEqual(res["dirty_sources"], ["exllamav3/exllamav3_ext/libtorch/moe_residency.cu"])
            self.assertEqual(res["removed_objects"], 1)
            self.assertEqual(res["kept_objects"], 2)

            obj_dir = root / "build" / "temp.win-amd64-cpython-312" / "Release" / "exllamav3" / "exllamav3_ext"
            self.assertFalse((obj_dir / "libtorch" / "moe_residency.obj").exists())
            self.assertTrue((obj_dir / "libtorch" / "blocksparse_mlp.obj").exists())
            self.assertTrue((obj_dir / "quant" / "exl3_moe.obj").exists())

            # Unchanged file mtime restored to anchor_ns (strictly older than cached .obj)
            self.assertEqual(files["exl3_moe.cu"].stat().st_mtime_ns, anchor_ns)
            self.assertGreater(
                (obj_dir / "quant" / "exl3_moe.obj").stat().st_mtime_ns,
                files["exl3_moe.cu"].stat().st_mtime_ns,
            )

    def test_transitive_header_change_invalidates_dependents_only(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            files = _create_fake_tree(root)
            ci_build_cache.save_cache(root, toolchain="rocm10-gfx1201")

            # Modify common.h -> included by moe_residency.h -> included by moe_residency.cu & blocksparse_mlp.cu
            # exl3_moe.cu does NOT include it and must keep its cached .obj.
            files["common.h"].write_text("#pragma once\n#define COMMON_V 2\n", encoding="utf-8")

            res = ci_build_cache.prepare_cache(root, toolchain="rocm10-gfx1201")
            self.assertEqual(res["status"], "incremental")
            self.assertEqual(
                res["dirty_sources"],
                [
                    "exllamav3/exllamav3_ext/libtorch/blocksparse_mlp.cu",
                    "exllamav3/exllamav3_ext/libtorch/moe_residency.cu",
                ],
            )
            self.assertEqual(res["removed_objects"], 2)
            self.assertEqual(res["kept_objects"], 1)

    def test_global_file_or_toolchain_change_wipes_build(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            files = _create_fake_tree(root)
            ci_build_cache.save_cache(root, toolchain="cu128-sm89")

            # Toolchain change forces clean rebuild
            res_tc = ci_build_cache.prepare_cache(root, toolchain="cu129-sm89")
            self.assertEqual(res_tc["status"], "wiped")
            self.assertEqual(res_tc["reason"], "toolchain_mismatch")
            self.assertFalse((root / "build").exists())

            # Global build file change (setup.py) forces clean rebuild
            files = _create_fake_tree(root)
            ci_build_cache.save_cache(root, toolchain="cu128-sm89")
            files["setup.py"].write_text("from setuptools import setup\n# changed\n", encoding="utf-8")
            res_global = ci_build_cache.prepare_cache(root, toolchain="cu128-sm89")
            self.assertEqual(res_global["status"], "wiped")
            self.assertEqual(res_global["reason"], "global_build_file_changed")
            self.assertFalse((root / "build").exists())


if __name__ == "__main__":
    unittest.main()
