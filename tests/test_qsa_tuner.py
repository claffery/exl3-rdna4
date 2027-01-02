"""Unit tests for RDNA 4 (gfx1201) QSA sparse attention auto-tuner and planner."""
from __future__ import annotations

import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest import mock

import exl3_rdna4
from exl3_rdna4.qsa_tuner import (
    GFX1201Spec,
    QSALaunchConfig,
    QSATuneCache,
    RDNAArchSpec,
    disable_gfx1201_qsa_tuning,
    enable_gfx1201_qsa_tuning,
    enumerate_sweep_candidates,
    estimate_blocks_per_wgp,
    estimate_qsa_lds_bytes,
    estimate_wgp_occupancy,
    get_qsa_tuner_telemetry,
    make_tune_key,
    plan_gfx1201_qsa_config,
    reset_qsa_tuner_telemetry,
)


class TestHardwareAndLDSModel(unittest.TestCase):
    def test_gfx1201_spec_constants(self):
        spec = GFX1201Spec()
        self.assertEqual(spec.name, "gfx1201")
        self.assertEqual(spec.num_wgps, 32)
        self.assertEqual(spec.num_cus, 64)
        self.assertEqual(spec.wave_size, 32)
        self.assertEqual(spec.lds_bytes_per_wgp, 65536)
        self.assertEqual(spec.vgprs_per_lane, 256)
        self.assertEqual(spec.max_waves_per_wgp, 32)
        self.assertEqual(spec.max_threads_per_wgp, 1024)
        self.assertEqual(spec.lds_bytes_per_cu, 32768)

    def test_custom_rdna_arch_spec_plugs_in(self):
        rdna3 = RDNAArchSpec(
            name="gfx1100",
            num_wgps=48,
            num_cus=96,
            wave_size=32,
            lds_bytes_per_wgp=65536,
        )
        cfg = plan_gfx1201_qsa_config(
            bsz=1,
            q_len=1,
            kv_len=131072,
            n_q_heads=32,
            n_kv_heads=8,
            head_dim=128,
            kv_bits=2,
            arch=rdna3,
        )
        self.assertLessEqual(cfg.estimated_lds_bytes, rdna3.lds_bytes_per_wgp)
        self.assertGreaterEqual(cfg.split_k, 1)

    def test_lds_monotonic_and_rejects_oversized_tiles(self):
        spec = GFX1201Spec()
        lds_s1 = estimate_qsa_lds_bytes(16, 32, 128, num_stages=1, kv_bits=2)
        lds_s2 = estimate_qsa_lds_bytes(16, 32, 128, num_stages=2, kv_bits=2)
        lds_big = estimate_qsa_lds_bytes(16, 64, 128, num_stages=2, kv_bits=2)
        self.assertLess(lds_s1, lds_s2)
        self.assertLess(lds_s2, lds_big)
        self.assertLessEqual(lds_s1, spec.lds_bytes_per_wgp)
        self.assertGreater(lds_big, spec.lds_bytes_per_wgp)
        self.assertEqual(estimate_blocks_per_wgp(lds_big, 4, spec), 0)
        self.assertEqual(estimate_wgp_occupancy(lds_big, 4, spec), 0.0)

    def test_all_sweep_candidates_respect_64k_lds(self):
        spec = GFX1201Spec()
        for phase in ("decode", "prefill"):
            cands = enumerate_sweep_candidates(phase, head_dim=128, kv_bits=2, arch=spec)
            self.assertGreater(len(cands), 0)
            for c in cands:
                self.assertLessEqual(c.estimated_lds_bytes, spec.lds_bytes_per_wgp)
                self.assertGreaterEqual(c.blocks_per_wgp(spec), 1)
                self.assertTrue(c.pointer_range_32)


class TestSplitKPlannerAndRegimes(unittest.TestCase):
    def test_decode_split_k_scales_with_kv_len(self):
        kv_lens = (4096, 16384, 42000, 131072, 327680, 524288)
        splits = [
            plan_gfx1201_qsa_config(
                bsz=1,
                q_len=1,
                kv_len=kv,
                n_q_heads=32,
                n_kv_heads=8,
                head_dim=128,
                kv_bits=2,
                phase="decode",
            ).split_k
            for kv in kv_lens
        ]
        # Monotonically non-decreasing across 4K -> 512K and strictly higher at 512K than 4K
        for a, b in zip(splits, splits[1:]):
            self.assertLessEqual(a, b)
        self.assertGreater(splits[-1], splits[0])

    def test_decode_split_k_decreases_at_large_batch(self):
        cfg_b1 = plan_gfx1201_qsa_config(bsz=1, q_len=1, kv_len=131072, phase="decode")
        cfg_b8 = plan_gfx1201_qsa_config(bsz=8, q_len=1, kv_len=131072, phase="decode")
        self.assertGreater(cfg_b1.split_k, cfg_b8.split_k)
        # Both should saturate all 32 WGPs (total_wgs >= 32)
        self.assertGreaterEqual(1 * 8 * cfg_b1.split_k, 32)
        self.assertGreaterEqual(8 * 8 * cfg_b8.split_k, 32)

    def test_prefill_targets_num_stages_2_and_two_blocks_per_wgp(self):
        spec = GFX1201Spec()
        cfg = plan_gfx1201_qsa_config(
            bsz=1,
            q_len=512,
            kv_len=42000,
            n_q_heads=32,
            n_kv_heads=8,
            head_dim=128,
            kv_bits=2,
            phase="prefill",
            arch=spec,
        )
        self.assertEqual(cfg.num_stages, 2)
        self.assertGreaterEqual(cfg.blocks_per_wgp(spec), 2)
        self.assertLessEqual(cfg.estimated_lds_bytes, spec.lds_bytes_per_wgp)
        # Prefill should use less split-K than decode at the same context length
        decode_cfg = plan_gfx1201_qsa_config(
            bsz=1, q_len=1, kv_len=42000, n_q_heads=32, n_kv_heads=8, head_dim=128, kv_bits=2
        )
        self.assertLess(cfg.split_k, decode_cfg.split_k)

    def test_invalid_phase_raises(self):
        with self.assertRaises(ValueError):
            plan_gfx1201_qsa_config(1, 1, 4096, phase="invalid")

    def test_to_triton_kwargs_keys(self):
        cfg = plan_gfx1201_qsa_config(1, 1, 16384)
        kw = cfg.to_triton_kwargs()
        for key in ("BLOCK_H", "BLOCK_N", "num_warps", "num_stages", "waves_per_eu", "pointer_range_32"):
            self.assertIn(key, kw)


class TestTuneCache(unittest.TestCase):
    def test_cache_persistence_and_override_precedence(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "qsa_tune.json"
            cache = QSATuneCache(path)
            winner = QSALaunchConfig(
                block_h=16,
                block_n=16,
                num_warps=4,
                num_stages=2,
                split_k=7,
                waves_per_eu=2,
                pointer_range_32=True,
                estimated_lds_bytes=23552,
                estimated_wgp_occupancy=0.25,
            )
            key = cache.put("gfx1201", "decode", 2, 128, 1, 524288, winner, metrics={"tok_s": 71.2})
            self.assertEqual(key, make_tune_key("gfx1201", "decode", 2, 128, 1, 524288))
            cache.save()
            self.assertTrue(path.exists())

            # Reload from disk and verify round-trip
            reloaded = QSATuneCache(path)
            self.assertEqual(len(reloaded), 1)
            got = reloaded.get("gfx1201", "decode", 2, 128, 1, 524288)
            self.assertEqual(got, winner)

            # Verify cache overrides analytical planner
            planned = plan_gfx1201_qsa_config(
                bsz=1, q_len=1, kv_len=524288, kv_bits=2, head_dim=128, cache=reloaded
            )
            self.assertEqual(planned.split_k, 7)
            self.assertEqual(planned, winner)

    def test_corrupt_cache_file_handled_gracefully(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "bad.json"
            path.write_text("{not valid json", encoding="utf-8")
            cache = QSATuneCache(path)
            self.assertEqual(len(cache), 0)


class TestRuntimeHookLifecycle(unittest.TestCase):
    def tearDown(self):
        disable_gfx1201_qsa_tuning()
        reset_qsa_tuner_telemetry()

    def test_disabled_by_default_env_gate(self):
        class MockBCAttn:
            num_q_heads = 32
            num_kv_heads = 8
            head_dim = 128
            k_bits = 2

            def _resolve_qsa_launch_config(self, bsz, q_len, kv_len):
                return ("orig", bsz, q_len, kv_len)

        with mock.patch.dict(os.environ, {"EXL3_QSA_GFX1201_TUNE": "0"}, clear=False):
            ok = enable_gfx1201_qsa_tuning(bc_attn_cls=MockBCAttn)
            self.assertFalse(ok)
            self.assertEqual(MockBCAttn()._resolve_qsa_launch_config(1, 1, 4096), ("orig", 1, 1, 4096))

    def test_enable_idempotent_cache_hit_and_disable_restores(self):
        class MockBCAttn:
            num_q_heads = 32
            num_kv_heads = 8
            head_dim = 128
            k_bits = 2

            def _resolve_qsa_launch_config(self, bsz, q_len, kv_len):
                return ("orig", bsz, q_len, kv_len)

        with tempfile.TemporaryDirectory() as tmp:
            cache_path = Path(tmp) / "tune.json"
            cache = QSATuneCache(cache_path)
            custom = QSALaunchConfig(
                block_h=16,
                block_n=16,
                num_warps=4,
                num_stages=2,
                split_k=12,
                waves_per_eu=2,
                pointer_range_32=True,
                estimated_lds_bytes=23552,
                estimated_wgp_occupancy=0.25,
            )
            cache.put("gfx1201", "decode", 2, 128, 1, 131072, custom)
            cache.save()

            orig_fn = MockBCAttn._resolve_qsa_launch_config
            with mock.patch.dict(os.environ, {"EXL3_QSA_GFX1201_TUNE": "1"}, clear=False):
                self.assertTrue(enable_gfx1201_qsa_tuning(cache_path=cache_path, bc_attn_cls=MockBCAttn))
                wrapped_once = MockBCAttn._resolve_qsa_launch_config
                self.assertIsNot(wrapped_once, orig_fn)
                # Idempotent: second enable does not double-wrap
                self.assertTrue(enable_gfx1201_qsa_tuning(cache_path=cache_path, bc_attn_cls=MockBCAttn))
                self.assertIs(MockBCAttn._resolve_qsa_launch_config, wrapped_once)

                inst = MockBCAttn()
                cfg_hit = inst._resolve_qsa_launch_config(1, 1, 131072)
                self.assertEqual(cfg_hit, custom)
                cfg_miss = inst._resolve_qsa_launch_config(1, 1, 16384)
                self.assertIsInstance(cfg_miss, QSALaunchConfig)

                telem = get_qsa_tuner_telemetry()
                self.assertTrue(telem["enabled"])
                self.assertTrue(telem["hooked"])
                self.assertEqual(telem["tuned_launches"], 2)
                self.assertEqual(telem["cache_hits"], 1)
                self.assertEqual(len(telem["active_configs"]), 2)

                # Disable restores original method cleanly
                self.assertTrue(disable_gfx1201_qsa_tuning())
                self.assertIs(MockBCAttn._resolve_qsa_launch_config, orig_fn)
                self.assertFalse(disable_gfx1201_qsa_tuning())


class TestExportsAndCLIWiring(unittest.TestCase):
    def test_package_exports(self):
        for name in (
            "GFX1201Spec",
            "QSALaunchConfig",
            "QSATuneCache",
            "plan_gfx1201_qsa_config",
            "enable_gfx1201_qsa_tuning",
        ):
            self.assertTrue(hasattr(exl3_rdna4, name), f"Missing export {name}")

    def test_server_cli_flag_present(self):
        server_src = Path(__file__).resolve().parents[1] / "src" / "exl3_rdna4" / "server.py"
        text = server_src.read_text(encoding="utf-8")
        self.assertIn("--qsa-gfx1201-tune", text)
        self.assertIn("EXL3_QSA_GFX1201_TUNE", text)
        self.assertIn('"qsa_tuner": get_qsa_tuner_telemetry()', text)

    def test_benchmark_analytical_json(self):
        root = Path(__file__).resolve().parents[1]
        env = dict(os.environ)
        env["PYTHONPATH"] = str(root / "src")
        proc = subprocess.run(
            [sys.executable, str(root / "benchmarks" / "bench_qsa_gfx1201.py"), "--analytical", "--json"],
            env=env,
            capture_output=True,
            text=True,
            check=True,
        )
        data = json.loads(proc.stdout)
        self.assertEqual(data["arch"], "gfx1201")
        self.assertEqual(len(data["rows"]), 2 * 6 * 5)


if __name__ == "__main__":
    unittest.main()
