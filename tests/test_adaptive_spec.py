"""Unit tests for standalone batch-adaptive speculative controller and engine profiles."""
from __future__ import annotations

import os
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from exl3_rdna4.adaptive_spec import (
    AdaptiveSpeculativeController,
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
        self.assertEqual(PROFILES["swarm6"].env_overrides()["EXL3_GDN_ASYNC_FENCE"], "1")
        self.assertEqual(PROFILES["swarm6"].ctx, 458752)
        self.assertEqual(PROFILES["swarm6"].max_batch, 6)
        self.assertEqual(PROFILES["swarm6"].shared_chunk_size, 1024)
        self.assertEqual(PROFILES["swarm6"].prefill_cooldown, 6)
        self.assertEqual(PROFILES["swarm6"].state_cache_mib, 2048)
        self.assertEqual(PROFILES["swarm6"].checkpoint_interval, 32768)
        self.assertEqual(PROFILES["swarm6"].moe_offload_per_layer_reserved, 34)
        self.assertEqual(PROFILES["swarm6"].moe_offload_pool_slots, 1536)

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


if __name__ == "__main__":
    unittest.main()
