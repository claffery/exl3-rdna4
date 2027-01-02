"""CPU unit tests for GDN recurrent checkpoint compression (no torch required)."""
from __future__ import annotations

import ast
import math
import os
from pathlib import Path
from types import SimpleNamespace
import unittest

import numpy as np

from exl3_rdna4.adaptive_capacity import (
    AdaptiveCapacityManager,
    HardwareSnapshot,
    discover_cache_geometry,
)
from exl3_rdna4.gdn_compress import (
    VALID_COMPRESS_MODES,
    CompressedGDNTensor,
    compress_recurrent_state,
    compress_stashed_checkpoint,
    compressed_gdn_bytes_multiplier,
    decompress_recurrent_state,
    decompress_stashed_checkpoint,
    get_compression_stats,
    get_gdn_compress_mode,
    measure_reconstruction_quality,
    normalize_compress_mode,
    reset_compression_stats,
)
from exl3_rdna4.gdn_restore import upload


class ModeResolutionTests(unittest.TestCase):
    def setUp(self):
        self._prev = os.environ.get("EXL3_GDN_CKPT_COMPRESS")

    def tearDown(self):
        if self._prev is None:
            os.environ.pop("EXL3_GDN_CKPT_COMPRESS", None)
        else:
            os.environ["EXL3_GDN_CKPT_COMPRESS"] = self._prev

    def test_defaults_and_normalization(self):
        os.environ.pop("EXL3_GDN_CKPT_COMPRESS", None)
        self.assertEqual(get_gdn_compress_mode(), "off")
        self.assertEqual(normalize_compress_mode(None), "off")
        self.assertEqual(normalize_compress_mode("  OFF "), "off")
        self.assertEqual(normalize_compress_mode("0"), "off")
        self.assertEqual(normalize_compress_mode("false"), "off")
        for mode in VALID_COMPRESS_MODES:
            self.assertEqual(normalize_compress_mode(mode.upper()), mode)

    def test_env_var_resolution_and_invalid_mode(self):
        os.environ["EXL3_GDN_CKPT_COMPRESS"] = "fp8_e4m3"
        self.assertEqual(get_gdn_compress_mode(), "fp8_e4m3")
        self.assertEqual(get_gdn_compress_mode("int8_per_head"), "int8_per_head")
        with self.assertRaises(ValueError):
            normalize_compress_mode("invalid_mode")

    def test_bytes_multipliers(self):
        self.assertEqual(compressed_gdn_bytes_multiplier("off", base_bytes_per_elem=2), 1.0)
        self.assertEqual(compressed_gdn_bytes_multiplier("off", base_bytes_per_elem=4), 1.0)
        for mode in ("int8_per_head", "int8_per_channel", "fp8_e4m3"):
            m_bf16 = compressed_gdn_bytes_multiplier(mode, base_bytes_per_elem=2)
            m_fp32 = compressed_gdn_bytes_multiplier(mode, base_bytes_per_elem=4)
            self.assertTrue(0.49 < m_bf16 < 0.55, f"{mode}: m_bf16={m_bf16}")
            self.assertTrue(0.24 < m_fp32 < 0.28, f"{mode}: m_fp32={m_fp32}")


class CompressionRoundTripTests(unittest.TestCase):
    def setUp(self):
        reset_compression_stats()

    def test_off_mode_is_passthrough(self):
        x = np.ones((1, 4, 16, 16), dtype=np.float32)
        out = compress_recurrent_state(x, mode="off")
        self.assertIs(out, x)
        self.assertIs(decompress_recurrent_state(x), x)

    def test_quality_and_ratio_all_modes_fp32(self):
        rng = np.random.default_rng(123)
        head_scales = rng.lognormal(mean=-0.8, sigma=0.6, size=(1, 8, 1, 1)).astype(np.float32)
        x = (rng.standard_normal((1, 8, 64, 64), dtype=np.float32) * head_scales).astype(np.float32)

        for mode in ("int8_per_head", "int8_per_channel", "fp8_e4m3"):
            packed = compress_recurrent_state(x, mode=mode)
            self.assertIsInstance(packed, CompressedGDNTensor)
            self.assertEqual(packed.shape, x.shape)
            self.assertEqual(packed.dtype, x.dtype)
            self.assertEqual(packed.mode, mode)
            self.assertGreater(packed.compression_ratio, 3.8, f"{mode} ratio vs fp32")

            recon = decompress_recurrent_state(packed)
            self.assertEqual(recon.shape, x.shape)
            self.assertEqual(recon.dtype, x.dtype)

            q = measure_reconstruction_quality(x, recon)
            self.assertGreater(q["cosine_sim"], 0.999, f"{mode} cosine_sim={q['cosine_sim']}")
            min_snr = 40.0 if mode.startswith("int8") else 25.0
            self.assertGreater(q["snr_db"], min_snr, f"{mode} snr_db={q['snr_db']}")

        stats = get_compression_stats(mode="int8_per_head")
        self.assertEqual(stats["compress_calls"], 3)
        self.assertEqual(stats["decompress_calls"], 3)
        self.assertGreater(stats["orig_bytes"], stats["compressed_bytes"])

    def test_quality_and_ratio_all_modes_fp16(self):
        rng = np.random.default_rng(456)
        x = rng.standard_normal((1, 16, 64, 64)).astype(np.float16)
        for mode in ("int8_per_head", "int8_per_channel", "fp8_e4m3"):
            packed = compress_recurrent_state(x, mode=mode)
            self.assertGreater(packed.compression_ratio, 1.9, f"{mode} ratio vs fp16")
            recon = decompress_recurrent_state(packed)
            self.assertEqual(recon.dtype, np.float16)
            q = measure_reconstruction_quality(x, recon)
            self.assertGreater(q["cosine_sim"], 0.999, f"{mode} cosine_sim={q['cosine_sim']}")

    def test_edge_cases_zero_tiny_large_outlier_nan_inf(self):
        # All zeros
        zeros = np.zeros((1, 4, 8, 8), dtype=np.float32)
        for mode in ("int8_per_head", "int8_per_channel", "fp8_e4m3"):
            packed = compress_recurrent_state(zeros, mode=mode)
            recon = decompress_recurrent_state(packed)
            self.assertTrue(np.all(recon == 0.0))
            self.assertTrue(np.all(np.isfinite(recon)))
            q = measure_reconstruction_quality(zeros, recon)
            self.assertEqual(q["cosine_sim"], 1.0)
            self.assertTrue(math.isinf(q["snr_db"]))

        # Mixed zero head, tiny head, large head, outlier spike, NaN/Inf
        x = np.zeros((1, 4, 16, 16), dtype=np.float32)
        x[0, 1] = 1e-6
        x[0, 2] = 1e3
        x[0, 3] = np.linspace(-2.0, 2.0, 256, dtype=np.float32).reshape(16, 16)
        x[0, 3, 0, 0] = 500.0  # outlier
        x[0, 3, 0, 1] = np.nan
        x[0, 3, 0, 2] = np.inf
        x[0, 3, 0, 3] = -np.inf

        for mode in ("int8_per_head", "int8_per_channel", "fp8_e4m3"):
            packed = compress_recurrent_state(x, mode=mode)
            recon = decompress_recurrent_state(packed)
            self.assertTrue(np.all(np.isfinite(recon)), f"{mode} produced non-finite values")
            self.assertTrue(np.all(recon[0, 0] == 0.0), f"{mode} zero head corrupted")
            self.assertGreater(float(np.mean(recon[0, 2])), 900.0, f"{mode} large head lost")

    def test_checkpoint_dict_preserves_conv_and_metadata(self):
        rng = np.random.default_rng(7)
        rec0 = rng.standard_normal((1, 4, 32, 32)).astype(np.float16)
        conv0 = rng.standard_normal((128, 4)).astype(np.float16)
        stashed = {
            "position": 4096,
            "tag": "agent-alpha",
            "layer.0": (rec0, conv0),
        }

        packed = compress_stashed_checkpoint(stashed, mode="int8_per_channel")
        self.assertEqual(packed["position"], 4096)
        self.assertEqual(packed["tag"], "agent-alpha")
        self.assertIsInstance(packed["layer.0"][0], CompressedGDNTensor)
        self.assertIs(packed["layer.0"][1], conv0)

        restored = decompress_stashed_checkpoint(packed)
        self.assertEqual(restored["position"], 4096)
        self.assertEqual(restored["tag"], "agent-alpha")
        self.assertIs(restored["layer.0"][1], conv0)
        q = measure_reconstruction_quality(rec0, restored["layer.0"][0])
        self.assertGreater(q["cosine_sim"], 0.9999)

        # off mode returns exact dict unchanged
        self.assertIs(compress_stashed_checkpoint(stashed, mode="off"), stashed)


class IntegrationTests(unittest.TestCase):
    def setUp(self):
        self._prev = os.environ.get("EXL3_GDN_CKPT_COMPRESS")
        self._prev_fence = os.environ.get("EXL3_GDN_ASYNC_FENCE")

    def tearDown(self):
        if self._prev is None:
            os.environ.pop("EXL3_GDN_CKPT_COMPRESS", None)
        else:
            os.environ["EXL3_GDN_CKPT_COMPRESS"] = self._prev
        if self._prev_fence is None:
            os.environ.pop("EXL3_GDN_ASYNC_FENCE", None)
        else:
            os.environ["EXL3_GDN_ASYNC_FENCE"] = self._prev_fence

    def test_adaptive_capacity_recognizes_compression_boost(self):
        cfg = SimpleNamespace(
            num_hidden_layers=40,
            num_attention_heads=16,
            num_key_value_heads=4,
            head_dim=128,
            layer_types=["linear_attention"] * 30 + ["full_attention"] * 10,
            linear_num_value_heads=32,
            linear_num_key_heads=16,
            linear_key_head_dim=128,
            linear_value_head_dim=128,
            linear_conv_kernel_dim=4,
        )
        model = SimpleNamespace(config=cfg)

        geom_off = discover_cache_geometry(model=model, ctx=32768, kv_bits=4, gdn_compress_mode="off")
        geom_int8 = discover_cache_geometry(model=model, ctx=32768, kv_bits=4, gdn_compress_mode="int8_per_head")
        geom_fp8 = discover_cache_geometry(model=model, ctx=32768, kv_bits=4, gdn_compress_mode="fp8_e4m3")

        self.assertGreater(geom_off.gdn_state_bytes_per_agent, 0.0)
        self.assertAlmostEqual(
            geom_int8.gdn_state_bytes_per_agent / geom_off.gdn_state_bytes_per_agent,
            0.5001,
            places=3,
        )
        self.assertAlmostEqual(
            geom_fp8.gdn_state_bytes_per_agent / geom_off.gdn_state_bytes_per_agent,
            0.5001,
            places=3,
        )

        # Verify AdaptiveCapacityManager reflects higher state capacity with compression.
        hw = HardwareSnapshot(
            backend="rocm",
            vram_total_mib=16384.0,
            vram_used_mib=12000.0,
            vram_free_mib=4384.0,
            ram_total_mib=65536.0,
            ram_available_mib=32768.0,
        )
        geom_off.host_state_cache_mib = 512.0
        geom_int8.host_state_cache_mib = 512.0

        mgr_off = AdaptiveCapacityManager(
            geometry=geom_off,
            max_gpu_batch=16,
            max_adaptive_agents=64,
            hardware_probe=lambda: hw,
        )
        mgr_int8 = AdaptiveCapacityManager(
            geometry=geom_int8,
            max_gpu_batch=16,
            max_adaptive_agents=64,
            hardware_probe=lambda: hw,
        )
        snap_off = mgr_off.evaluate([])
        snap_int8 = mgr_int8.evaluate([])
        self.assertGreater(
            snap_int8["ceilings"]["state"],
            snap_off["ceilings"]["state"],
        )

    def test_gdn_restore_upload_decompresses_compressed_state_without_torch(self):
        os.environ["EXL3_GDN_ASYNC_FENCE"] = "0"
        rng = np.random.default_rng(99)
        rec = rng.standard_normal((1, 4, 8, 8)).astype(np.float32)
        conv = rng.standard_normal((32, 4)).astype(np.float32)
        packed = compress_stashed_checkpoint({"position": 0, "l0": (rec, conv)}, mode="int8_per_head")

        copied = []

        class Target:
            def __init__(self, kind):
                self.kind = kind

            def __getitem__(self, selection):
                return self

            def copy_(self, source, *, non_blocking):
                copied.append((self.kind, source, non_blocking))

        layer = SimpleNamespace(
            module=SimpleNamespace(conv_kernel_size=4),
            recurrent_state=Target("rec"),
            conv_state=Target("conv"),
        )
        fences = []
        upload([("l0", layer)], packed, 1, 0, SimpleNamespace(synchronize=lambda: fences.append("sync")))

        self.assertEqual(fences, ["sync"])
        self.assertEqual(len(copied), 2)
        self.assertEqual(copied[0][0], "rec")
        self.assertIsInstance(copied[0][1], np.ndarray)
        self.assertEqual(copied[0][1].shape, rec.shape)
        self.assertGreater(measure_reconstruction_quality(rec, copied[0][1])["cosine_sim"], 0.9999)
        self.assertIs(copied[1][1], conv)

    def test_server_exposes_gdn_ckpt_compress_cli_flag(self):
        server_path = Path(__file__).resolve().parents[1] / "src" / "exl3_rdna4" / "server.py"
        src = server_path.read_text(encoding="utf-8")
        tree = ast.parse(src, filename=str(server_path))
        found_flag = False
        for node in ast.walk(tree):
            if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute) and node.func.attr == "add_argument":
                for arg in node.args:
                    if isinstance(arg, ast.Constant) and arg.value == "--gdn-ckpt-compress":
                        found_flag = True
                        break
        self.assertTrue(found_flag, "server.py must register --gdn-ckpt-compress CLI argument")
        self.assertIn('"gdn_compress": get_compression_stats()', src)

    def test_upload_decompresses_compressed_tensor_on_cuda_target(self):
        from unittest.mock import patch
        from exl3_rdna4.gdn_restore import _try_decompress_on_target_device

        moves = []

        class _FakeTensor:
            def __init__(self, arr, dev_type="cpu"):
                self.arr = arr
                self.device = SimpleNamespace(type=dev_type)
                self.shape = arr.shape
                self.dtype = arr.dtype

            def to(self, dev, non_blocking=False):
                moves.append((dev.type, non_blocking))
                return _FakeTensor(self.arr.copy(), dev_type=dev.type)

            def detach(self):
                return self

            def numel(self):
                return int(self.arr.size)

            def element_size(self):
                return int(self.arr.itemsize)

        dst = SimpleNamespace(device=SimpleNamespace(type="cuda"))
        raw = np.ones((1, 4, 8, 8), dtype=np.float32)
        packed_np = compress_recurrent_state(raw, mode="int8_per_channel")
        gpu_candidate = CompressedGDNTensor(
            data=_FakeTensor(packed_np.data, "cpu"),
            scales=_FakeTensor(packed_np.scales, "cpu"),
            shape=packed_np.shape,
            dtype=packed_np.dtype,
            orig_itemsize=packed_np.orig_itemsize,
            mode=packed_np.mode,
            backend="numpy",
            axis=packed_np.axis,
        )
        # Verify _try_decompress_on_target_device moves payload & scales to cuda with non_blocking=True
        with patch("exl3_rdna4.gdn_restore.decompress_recurrent_state", return_value="GPU_RECON") as mock_dec:
            res = _try_decompress_on_target_device(gpu_candidate, dst)
        self.assertEqual(res, "GPU_RECON")
        self.assertEqual(moves, [("cuda", True), ("cuda", True)])
        moved_arg = mock_dec.call_args[0][0]
        self.assertEqual(moved_arg.data.device.type, "cuda")
        self.assertEqual(moved_arg.scales.device.type, "cuda")


if __name__ == "__main__":
    unittest.main()
