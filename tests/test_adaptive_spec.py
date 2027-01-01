"""Unit tests for standalone batch-adaptive speculative controller and engine profiles."""
from __future__ import annotations

import os
from pathlib import Path
import tempfile
import unittest
from unittest import mock
from unittest.mock import patch

from exl3_rdna4.adaptive_spec import (
    AdaptiveSpeculativeController,
    EngineProfile,
    PROFILES,
    read_amd_gpu_memory_mib,
)


class _DummyGenerator:
    def __init__(self, draft_max_rows: int = 16) -> None:
        self.draft_max_rows = draft_max_rows


class AdaptiveSpecTests(unittest.TestCase):
    def test_adaptive_draft_rows_scales_with_concurrency(self) -> None:
        gen = _DummyGenerator(draft_max_rows=16)
        ctrl = AdaptiveSpeculativeController(gen, base_draft_max_rows=16, adaptive=True)

        self.assertEqual(ctrl.update(1), 8)
        self.assertEqual(gen.draft_max_rows, 8)
        self.assertEqual(ctrl.update(2), 8)
        self.assertEqual(gen.draft_max_rows, 8)
        self.assertEqual(ctrl.update(3), 16)
        self.assertEqual(gen.draft_max_rows, 16)
        self.assertEqual(ctrl.update(6), 16)
        self.assertEqual(gen.draft_max_rows, 16)

    def test_spec_disable_at_batch_uses_one_not_zero(self) -> None:
        gen = _DummyGenerator(draft_max_rows=16)
        ctrl = AdaptiveSpeculativeController(
            gen, base_draft_max_rows=16, adaptive=True, spec_disable_at_batch=5
        )
        self.assertEqual(ctrl.update(4), 16)
        self.assertEqual(ctrl.update(5), 1)
        self.assertEqual(gen.draft_max_rows, 1)
        self.assertEqual(ctrl.update(2), 8)

    def test_env_disables_adaptive_mode(self) -> None:
        gen = _DummyGenerator(draft_max_rows=16)
        with patch.dict(os.environ, {"EXL3_ADAPTIVE_DRAFT_ROWS": "0"}):
            ctrl = AdaptiveSpeculativeController(gen)
        self.assertFalse(ctrl.adaptive)
        self.assertEqual(ctrl.update(1), 16)

    def test_profiles_define_expected_env_killswitches(self) -> None:
        self.assertEqual(PROFILES["balanced"].env_overrides()["EXL3_MOE_OFFLOAD"], "0")
        self.assertEqual(PROFILES["balanced"].checkpoint_interval, 16384)
        self.assertEqual(PROFILES["swarm6"].env_overrides()["EXL3_MOE_OFFLOAD"], "1")
        self.assertEqual(PROFILES["swarm6"].env_overrides()["EXL3_MOE_CPP_RESIDENCY"], "1")
        self.assertEqual(PROFILES["swarm6"].env_overrides()["EXL3_MOE_SPLIT_OVERLAP"], "1")
        self.assertEqual(PROFILES["swarm6"].env_overrides()["EXL3_MOE_PREFILL_PREFETCH"], "1")
        self.assertEqual(PROFILES["swarm6"].env_overrides()["EXL3_MOE_PREFILL_SDMA"], "1")
        self.assertEqual(PROFILES["swarm6"].env_overrides()["EXL3_GDN_ASYNC_FENCE"], "1")
        self.assertEqual(PROFILES["swarm6"].ctx, 458752)
        self.assertEqual(PROFILES["swarm6"].max_batch, 6)
        self.assertEqual(PROFILES["swarm6"].shared_chunk_size, 1024)
        self.assertEqual(PROFILES["swarm6"].prefill_cooldown, 6)
        self.assertEqual(PROFILES["swarm6"].cpu_cache_mib, 3072)
        self.assertEqual(PROFILES["swarm6"].state_cache_mib, 2048)
        self.assertEqual(PROFILES["swarm6"].checkpoint_interval, 32768)
        self.assertEqual(PROFILES["swarm6"].moe_offload_per_layer_reserved, 34)
        self.assertEqual(PROFILES["swarm6"].moe_offload_pool_slots, 1536)

    def test_max_agent_slots_values(self) -> None:
        # Every profile must have max_agent_slots >= max_batch.
        for name, profile in PROFILES.items():
            self.assertGreaterEqual(
                profile.max_agent_slots,
                profile.max_batch,
                f"profile {name!r}: max_agent_slots ({profile.max_agent_slots}) < max_batch ({profile.max_batch})",
            )
        # Explicit expected values.
        self.assertEqual(PROFILES["balanced"].max_agent_slots, 12)
        self.assertEqual(PROFILES["swarm6"].max_agent_slots, 12)
        self.assertEqual(PROFILES["long"].max_agent_slots, 4)
        self.assertEqual(PROFILES["max-context"].max_agent_slots, 2)
        self.assertEqual(PROFILES["rtx4070ti-12g"].max_agent_slots, 6)

    def test_engine_profile_default_max_agent_slots(self) -> None:
        p = EngineProfile(
            name="test",
            description="test",
            ctx=4096,
            kv_bits=4,
            mtp_depth=4,
            max_batch=2,
            draft_max_rows=8,
            sparse_head=8192,
            chunk_size=1024,
            shared_chunk_size=256,
            prefill_cooldown=1,
            cpu_cache_mib=1024,
            state_cache_mib=512,
            checkpoint_interval=16384,
            moe_fused_rows=512,
        )
        self.assertEqual(p.max_agent_slots, 12)

    def test_read_amd_gpu_memory_mib_from_mock_sysfs(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            mib = 1 << 20
            (root / "mem_info_vram_total").write_text(str(16304 * mib), encoding="ascii")
            (root / "mem_info_vram_used").write_text(str(15000 * mib), encoding="ascii")
            (root / "mem_info_gtt_total").write_text(str(16000 * mib), encoding="ascii")
            (root / "mem_info_gtt_used").write_text(str(512 * mib), encoding="ascii")
            mem = read_amd_gpu_memory_mib(root)
            self.assertEqual(mem["vram_total_mib"], 16304.0)
            self.assertEqual(mem["vram_used_mib"], 15000.0)
            self.assertEqual(mem["vram_free_mib"], 1304.0)
            self.assertEqual(mem["gtt_used_mib"], 512.0)

    def test_rtx4070ti_12g_profile_fields(self) -> None:
        profile = PROFILES["rtx4070ti-12g"]
        self.assertEqual(profile.name, "rtx4070ti-12g")
        self.assertEqual(
            profile.description,
            "NVIDIA RTX 4070 Ti 12 GiB (sm_89) profile with zero-sync MoE expert offloading (32K Q4 KV)",
        )
        self.assertEqual(profile.ctx, 32768)
        self.assertEqual(profile.kv_bits, 4)
        self.assertEqual(profile.mtp_depth, 4)
        self.assertEqual(profile.max_batch, 2)
        self.assertEqual(profile.draft_max_rows, 8)
        self.assertEqual(profile.sparse_head, 8192)
        self.assertEqual(profile.chunk_size, 1024)
        self.assertEqual(profile.shared_chunk_size, 256)
        self.assertEqual(profile.prefill_cooldown, 1)
        self.assertEqual(profile.cpu_cache_mib, 4096)
        self.assertEqual(profile.state_cache_mib, 1024)
        self.assertEqual(profile.checkpoint_interval, 16384)
        self.assertEqual(profile.moe_fused_rows, 512)
        self.assertTrue(profile.qsa_compact_raw_k)
        self.assertTrue(profile.qsa_shared_single_seq)
        self.assertTrue(profile.gdn_single_fence)
        self.assertEqual(profile.moe_offload_policy, "hybrid_pin_lru")
        self.assertEqual(profile.moe_offload_budget_gib, 5.5)
        self.assertEqual(profile.moe_offload_pool_slots, 1024)
        self.assertEqual(profile.moe_offload_per_layer_reserved, 20)
        self.assertEqual(profile.spec_disable_at_batch, 0)

    def test_env_overrides_cuda_backend_omits_rocm_only_keys(self) -> None:
        profile = PROFILES["rtx4070ti-12g"]
        env = profile.env_overrides(backend="cuda")
        rocm_only_keys = {
            "EXL3_ROCM_FUSED_SHGATE",
            "EXL3_ROCM_GR_FOLD",
            "EXL3_ROCM_FUSED_SHMLP",
            "EXL3_ROCM_DECODE_MAX_BSZ",
            "EXL3_ROCM_MOE_CONC_PROBE",
        }
        for key in rocm_only_keys:
            self.assertNotIn(key, env)

    def test_env_overrides_cuda_backend_includes_cross_backend_keys(self) -> None:
        profile = PROFILES["rtx4070ti-12g"]
        env = profile.env_overrides(backend="cuda")
        cross_backend_keys = {
            "EXL3_ROCM_GDN_FUSE_OP3",
            "EXL3_QSA_COMPACT_RAW_K",
            "EXL3_QSA_SHARED_SINGLE_SEQ",
            "EXL3_MOE_FUSED_ROWS",
            "EXL3_MOE_OFFLOAD",
            "EXL3_MOE_CPP_RESIDENCY",
            "EXL3_MOE_PREFILL_ISOLATE",
            "EXL3_MOE_SPLIT_OVERLAP",
            "EXL3_MOE_PREFILL_PREFETCH",
            "EXL3_MOE_PREFILL_SDMA",
            "EXL3_GDN_ASYNC_FENCE",
        }
        for key in cross_backend_keys:
            self.assertIn(key, env)
        self.assertEqual(env["EXL3_ROCM_GDN_FUSE_OP3"], "1")

    def test_env_overrides_default_backend_includes_rocm_only_keys(self) -> None:
        profile = PROFILES["rtx4070ti-12g"]
        default_env = profile.env_overrides()
        auto_env = profile.env_overrides(backend="auto")
        rocm_only_keys = {
            "EXL3_ROCM_FUSED_SHGATE",
            "EXL3_ROCM_GR_FOLD",
            "EXL3_ROCM_FUSED_SHMLP",
            "EXL3_ROCM_DECODE_MAX_BSZ",
            "EXL3_ROCM_MOE_CONC_PROBE",
        }
        for key in rocm_only_keys:
            self.assertIn(key, default_env)
            self.assertIn(key, auto_env)

    def test_read_gpu_memory_mib_falls_back_to_amd_sysfs(self) -> None:
        from exl3_rdna4.adaptive_spec import read_gpu_memory_mib

        fake_stats = {"vram_total_mib": 16304.0, "vram_used_mib": 15000.0, "vram_free_mib": 1304.0}
        with patch(
            "exl3_rdna4.adaptive_spec.read_amd_gpu_memory_mib", return_value=fake_stats
        ), patch("os.name", "posix"):
            result = read_gpu_memory_mib()
        self.assertEqual(result, fake_stats)

    def test_read_gpu_memory_mib_falls_back_to_torch(self) -> None:
        from exl3_rdna4.adaptive_spec import read_gpu_memory_mib

        fake_torch = unittest.mock.MagicMock()
        fake_torch.cuda.is_available.return_value = True
        fake_torch.cuda.mem_get_info.return_value = (12 * 1024**3, 16 * 1024**3)

        with patch("exl3_rdna4.adaptive_spec.read_amd_gpu_memory_mib", return_value={}), \
             patch("os.name", "posix"), \
             patch.dict("sys.modules", {"torch": fake_torch}):
            result = read_gpu_memory_mib()

        self.assertIn("vram_total_mib", result)
        self.assertIn("vram_used_mib", result)
        self.assertIn("vram_free_mib", result)
        self.assertEqual(result["vram_total_mib"], 16384.0)
        self.assertEqual(result["vram_used_mib"], 4096.0)
        self.assertEqual(result["vram_free_mib"], 12288.0)

    def test_read_gpu_memory_mib_falls_back_to_torch_on_windows(self) -> None:
        from exl3_rdna4.adaptive_spec import read_gpu_memory_mib

        fake_torch = unittest.mock.MagicMock()
        fake_torch.cuda.is_available.return_value = True
        fake_torch.cuda.mem_get_info.return_value = (12 * 1024**3, 16 * 1024**3)

        with patch("os.name", "nt"), \
             patch.dict("sys.modules", {"torch": fake_torch}):
            result = read_gpu_memory_mib()

        self.assertIn("vram_total_mib", result)
        self.assertEqual(result["vram_total_mib"], 16384.0)

    def test_read_gpu_memory_mib_returns_empty_when_nothing_available(self) -> None:
        from exl3_rdna4.adaptive_spec import read_gpu_memory_mib

        fake_torch = unittest.mock.MagicMock()
        fake_torch.cuda.is_available.return_value = False

        with patch("exl3_rdna4.adaptive_spec.read_amd_gpu_memory_mib", return_value={}), \
             patch("os.name", "posix"), \
             patch.dict("sys.modules", {"torch": fake_torch}):
            result = read_gpu_memory_mib()

        self.assertEqual(result, {})

    def test_read_gpu_memory_mib_uses_nvidia_smi_when_torch_unloaded(self) -> None:
        import sys
        from exl3_rdna4.adaptive_spec import read_gpu_memory_mib

        fake_stats = {"vram_total_mib": 16376.0, "vram_used_mib": 1807.0, "vram_free_mib": 14569.0}
        saved_torch = sys.modules.pop("torch", None)
        try:
            with patch(
                "exl3_rdna4.adaptive_spec.read_amd_gpu_memory_mib", return_value={}
            ), patch(
                "exl3_rdna4.adaptive_spec.read_nvidia_smi_memory_mib", return_value=fake_stats
            ) as mock_smi:
                result = read_gpu_memory_mib()
                self.assertEqual(result, fake_stats)
                self.assertNotIn("torch", sys.modules)
                mock_smi.assert_called_once_with(0)
        finally:
            if saved_torch is not None:
                sys.modules["torch"] = saved_torch


if __name__ == "__main__":
    unittest.main()
