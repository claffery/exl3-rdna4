"""CPU-only unit tests for oversized MoE planning, mixed-precision tiering, and vision VRAM budgeting."""
from __future__ import annotations

import unittest

import exl3_rdna4
from exl3_rdna4.adaptive_capacity import (
    AdaptiveCapacityManager,
    CacheGeometry,
    HardwareSnapshot,
    discover_cache_geometry,
)
from exl3_rdna4.adaptive_spec import PROFILES
from exl3_rdna4.oversized_moe import (
    MixedPrecisionExpertTier,
    MoEModelSpec,
    OversizedPlan,
    estimate_vision_vram_mib,
    plan_oversized_moe,
)

_MIB = 1 << 20


class OversizedMoEPlannerTests(unittest.TestCase):
    def test_top_level_exports(self) -> None:
        for name in (
            "MoEModelSpec",
            "OversizedPlan",
            "plan_oversized_moe",
            "MixedPrecisionExpertTier",
            "estimate_vision_vram_mib",
        ):
            self.assertTrue(hasattr(exl3_rdna4, name), f"Missing export {name}")
            self.assertIn(name, exl3_rdna4.__all__)

    def test_fully_resident_model_is_safe_without_offload(self) -> None:
        spec = MoEModelSpec(
            name="small-moe",
            total_layers=8,
            num_experts=16,
            top_k=2,
            expert_bytes_hot=1 * _MIB,
            expert_bytes_cold=1 * _MIB,
            non_expert_weight_mib=512.0,
            kv_bytes_per_token=4096.0,
        )
        plan = plan_oversized_moe(
            spec,
            vram_total_mib=16304.0,
            ram_available_mib=32000.0,
            target_ctx=32768,
            max_batch=2,
        )
        self.assertIsInstance(plan, OversizedPlan)
        self.assertEqual(plan.status, "safe")
        self.assertEqual(plan.offloaded_experts, 0)
        self.assertEqual(plan.max_pinned_experts, spec.total_experts)
        self.assertEqual(plan.pinned_fraction, 1.0)
        self.assertTrue(plan.sdma_double_buffered)
        self.assertEqual(plan.sdma_stripes, 1)
        self.assertEqual(plan.gtt_spillover_risk, "none")
        self.assertTrue(plan.host_ram_ok)
        self.assertEqual(plan.host_slab_mib, 0.0)
        self.assertEqual(plan.pcie_bytes_per_decode_token, 0.0)

    def test_offloaded_model_uses_double_buffered_sdma_when_pool_fits(self) -> None:
        spec = MoEModelSpec(
            name="qwen4-35b-2.5bpw",
            total_layers=40,
            num_experts=256,
            top_k=8,
            expert_bytes_hot=int(1.08 * _MIB),
            expert_bytes_cold=int(1.08 * _MIB),
            non_expert_weight_mib=2150.0,
            kv_bytes_per_token=6144.0,
            gdn_bytes_per_batch_slot=192.0 * _MIB,
        )
        plan = plan_oversized_moe(
            spec,
            vram_total_mib=16304.0,
            ram_available_mib=32000.0,
            target_ctx=458752,
            max_batch=6,
        )
        self.assertGreater(plan.offloaded_experts, 0)
        self.assertTrue(plan.sdma_double_buffered)
        self.assertEqual(plan.sdma_stripes, 1)
        self.assertGreaterEqual(plan.pool_slots, 2 * plan.max_off_per_layer)
        self.assertTrue(plan.host_ram_ok)
        self.assertEqual(plan.status, "safe")
        self.assertEqual(plan.gtt_spillover_risk, "low")
        self.assertGreater(plan.estimated_decode_tps, 0.0)
        self.assertGreater(plan.estimated_prefill_tps, 0.0)

    def test_striped_sdma_triggers_when_pool_smaller_than_double_buffer(self) -> None:
        spec = MoEModelSpec(
            name="120b-moe-2.5bpw",
            total_layers=60,
            num_experts=256,
            top_k=8,
            expert_bytes_hot=int(2.45 * _MIB),
            expert_bytes_cold=int(2.45 * _MIB),
            non_expert_weight_mib=4100.0,
            kv_bytes_per_token=14336.0,
            gdn_bytes_per_batch_slot=256.0 * _MIB,
        )
        # Explicit small pool forces 2 * max_off_per_layer > pool_slots
        plan = plan_oversized_moe(
            spec,
            vram_total_mib=16304.0,
            ram_available_mib=64000.0,
            target_ctx=32768,
            max_batch=1,
            pool_slots_override=64,
        )
        self.assertFalse(plan.sdma_double_buffered)
        self.assertGreater(plan.sdma_stripes, 1)
        self.assertLess(plan.pool_slots, 2 * plan.max_off_per_layer)
        self.assertEqual(plan.status, "tight")
        self.assertEqual(plan.gtt_spillover_risk, "moderate")
        self.assertTrue(any("striped" in h.lower() for h in plan.remediation_hints))

    def test_host_ram_overcommit_marks_infeasible_with_remediation(self) -> None:
        spec = MoEModelSpec(
            name="235b-moe",
            total_layers=80,
            num_experts=256,
            top_k=8,
            expert_bytes_hot=int(3.0 * _MIB),
            expert_bytes_cold=int(3.0 * _MIB),
            non_expert_weight_mib=5000.0,
            kv_bytes_per_token=16384.0,
        )
        plan = plan_oversized_moe(
            spec,
            vram_total_mib=16304.0,
            ram_available_mib=16000.0,  # 70% = 11.2 GiB << ~50 GiB slab
            target_ctx=32768,
            max_batch=1,
        )
        self.assertFalse(plan.host_ram_ok)
        self.assertEqual(plan.status, "infeasible")
        self.assertEqual(plan.gtt_spillover_risk, "high")
        self.assertGreater(plan.host_slab_mib, plan.host_slab_limit_mib)
        self.assertTrue(any("host slab" in h.lower() for h in plan.remediation_hints))
        self.assertTrue(any("mixed-precision" in h.lower() for h in plan.remediation_hints))

    def test_fixed_vram_exceeding_total_vram_is_infeasible(self) -> None:
        spec = MoEModelSpec(
            name="huge-fixed",
            total_layers=40,
            num_experts=128,
            top_k=4,
            expert_bytes_hot=2 * _MIB,
            expert_bytes_cold=2 * _MIB,
            non_expert_weight_mib=15500.0,
            kv_bytes_per_token=8192.0,
            vision_encoder_mib=900.0,
        )
        plan = plan_oversized_moe(
            spec,
            vram_total_mib=16304.0,
            ram_available_mib=32000.0,
            target_ctx=458752,
            max_batch=6,
        )
        self.assertEqual(plan.status, "infeasible")
        self.assertLess(plan.expert_vram_budget_mib, 0.0)
        self.assertEqual(plan.max_pinned_experts, 0)
        self.assertTrue(any("vision" in h.lower() for h in plan.remediation_hints))
        self.assertTrue(any("target_ctx" in h.lower() for h in plan.remediation_hints))


class MixedPrecisionExpertTierTests(unittest.TestCase):
    def test_pcie_speedup_and_savings(self) -> None:
        tier = MixedPrecisionExpertTier(
            hot_bytes=4 * _MIB,
            cold_bytes=2 * _MIB,
            hot_bpw=4.0,
            cold_bpw=2.0,
        )
        self.assertAlmostEqual(tier.pcie_speedup, 2.0, places=3)
        self.assertAlmostEqual(tier.byte_savings_ratio, 0.5, places=3)

        savings = tier.compute_savings(total_experts=100, pinned_experts=40)
        self.assertEqual(savings["offloaded_experts"], 60)
        self.assertEqual(savings["hot_bytes_used"], 40 * 4 * _MIB)
        self.assertEqual(savings["cold_bytes_used"], 60 * 2 * _MIB)
        self.assertAlmostEqual(savings["mib_saved"], 120.0, places=2)
        self.assertAlmostEqual(savings["pcie_speedup"], 2.0, places=3)

    def test_build_mixed_precision_manifest_ranks_globally(self) -> None:
        freq_table = {
            0: [1.0, 10.0, 2.0, 8.0],
            1: [9.0, 0.5, 7.0, 3.0],
        }
        hot_bytes = 2 * _MIB
        cold_bytes = 1 * _MIB
        # Budget fits exactly 3 hot experts: (0,1)=10, (1,0)=9, (0,3)=8
        manifest = MixedPrecisionExpertTier.build_mixed_precision_manifest(
            freq_table=freq_table,
            hot_budget_bytes=3 * hot_bytes,
            hot_bytes=hot_bytes,
            cold_bytes=cold_bytes,
        )
        self.assertEqual(manifest["pinned_count"], 3)
        self.assertEqual(manifest["offloaded_count"], 5)
        self.assertEqual(manifest["pinned_by_layer"][0], [1, 3])
        self.assertEqual(manifest["pinned_by_layer"][1], [0])
        self.assertEqual(manifest["offloaded_by_layer"][0], [0, 2])
        self.assertEqual(manifest["offloaded_by_layer"][1], [1, 2, 3])
        self.assertEqual(manifest["hot_bytes_used"], 3 * hot_bytes)
        self.assertEqual(manifest["cold_bytes_used"], 5 * cold_bytes)
        self.assertAlmostEqual(manifest["mib_saved"], 5.0, places=2)
        self.assertAlmostEqual(manifest["pcie_speedup"], 2.0, places=3)
        self.assertAlmostEqual(manifest["budget_utilization"], 1.0, places=4)
        self.assertAlmostEqual(manifest["hot_freq_coverage"], 27.0 / 40.5, places=4)

    def test_invalid_bytes_raise_value_error(self) -> None:
        with self.assertRaises(ValueError):
            MixedPrecisionExpertTier(hot_bytes=0, cold_bytes=1024)
        with self.assertRaises(ValueError):
            MixedPrecisionExpertTier.build_mixed_precision_manifest({}, 1024, 1024, -1)


class VisionVRAMAndIntegrationTests(unittest.TestCase):
    def test_estimate_vision_vram_mib(self) -> None:
        self.assertEqual(estimate_vision_vram_mib(pinned=False), 0.0)
        default_pinned = estimate_vision_vram_mib(pinned=True, image_tokens=1024)
        self.assertGreater(default_pinned, 500.0)

        explicit = estimate_vision_vram_mib(
            {"weights_mib": 750.0, "hidden_size": 1024, "dtype_bytes": 2},
            pinned=True,
            image_tokens=0,
        )
        self.assertEqual(explicit, 750.0)

        larger_tokens = estimate_vision_vram_mib(
            {"weights_mib": 750.0, "hidden_size": 1024, "dtype_bytes": 2},
            pinned=True,
            image_tokens=4096,
        )
        self.assertGreater(larger_tokens, explicit)

    def test_plan_reserves_vision_vram_when_pinned(self) -> None:
        spec = MoEModelSpec(
            name="qwen4-vl",
            total_layers=40,
            num_experts=128,
            top_k=4,
            expert_bytes_hot=2 * _MIB,
            expert_bytes_cold=2 * _MIB,
            non_expert_weight_mib=2000.0,
            kv_bytes_per_token=6144.0,
        )
        plan_no_vis = plan_oversized_moe(
            spec,
            vram_total_mib=16304.0,
            ram_available_mib=32000.0,
            target_ctx=32768,
            max_batch=1,
            vision_pinned=False,
        )
        plan_vis = plan_oversized_moe(
            spec,
            vram_total_mib=16304.0,
            ram_available_mib=32000.0,
            target_ctx=32768,
            max_batch=1,
            vision_pinned=True,
            vision_config={"weights_mib": 800.0, "hidden_size": 1152},
            vision_image_tokens=1024,
        )
        self.assertEqual(plan_no_vis.vision_vram_mib, 0.0)
        self.assertGreaterEqual(plan_vis.vision_vram_mib, 800.0)
        self.assertLess(plan_vis.expert_vram_budget_mib, plan_no_vis.expert_vram_budget_mib)

    def test_cache_geometry_vision_vram_default_and_reporting(self) -> None:
        geom_default = CacheGeometry(
            vram_kv_pool_tokens=32768,
            vram_kv_bytes_per_token=6144.0,
            host_kv_bytes_per_token=6144.0,
            gdn_state_bytes_per_agent=0.0,
            model_weight_vram_mib=8000.0,
            inference_workspace_mib=512.0,
            host_kv_cache_mib=4096.0,
            host_state_cache_mib=0.0,
            has_recurrent_state=False,
        )
        self.assertEqual(geom_default.vision_vram_mib, 0.0)

        geom = discover_cache_geometry(ctx=32768, kv_bits=2, vision_vram_mib=864.5)
        self.assertEqual(geom.vision_vram_mib, 864.5)

        mgr = AdaptiveCapacityManager(
            geometry=geom,
            hardware_probe=lambda: HardwareSnapshot(
                backend="rocm",
                vram_total_mib=16304.0,
                vram_used_mib=14500.0,
                vram_free_mib=1804.0,
                ram_total_mib=32000.0,
                ram_available_mib=24000.0,
            ),
        )
        snap = mgr.evaluate([])
        self.assertEqual(snap["hardware"]["vision_vram_mib"], 864.5)

    def test_experimental_profiles_registered(self) -> None:
        self.assertIn("oversized-80b-16g", PROFILES)
        self.assertIn("qwen4-highbpw-16g", PROFILES)

        p80 = PROFILES["oversized-80b-16g"]
        self.assertEqual(p80.kv_bits, 2)
        self.assertEqual(p80.ctx, 32768)
        self.assertEqual(p80.env_overrides()["EXL3_MOE_OFFLOAD"], "1")
        self.assertGreaterEqual(p80.max_agent_slots, p80.max_batch)

        pq4 = PROFILES["qwen4-highbpw-16g"]
        self.assertEqual(pq4.kv_bits, 2)
        self.assertEqual(pq4.ctx, 131072)
        self.assertEqual(pq4.env_overrides()["EXL3_MOE_OFFLOAD"], "1")
        self.assertGreaterEqual(pq4.max_agent_slots, pq4.max_batch)

    def test_inspect_safetensors_separates_ple_and_vision_weights(self) -> None:
        import json
        import struct
        import tempfile
        from pathlib import Path
        from exl3_rdna4.oversized_moe import inspect_safetensors_model_spec

        mib = 1 << 20
        hdr = {
            "model.layers.0.mlp.experts.0.up.trellis": {"dtype": "I16", "shape": [1], "data_offsets": [0, 2 * mib]},
            "model.layers.0.mlp.experts.1.up.trellis": {"dtype": "I16", "shape": [1], "data_offsets": [2 * mib, 4 * mib]},
            "model.layers.1.mlp.experts.0.up.trellis": {"dtype": "I16", "shape": [1], "data_offsets": [4 * mib, 6 * mib]},
            "model.layers.1.mlp.experts.1.up.trellis": {"dtype": "I16", "shape": [1], "data_offsets": [6 * mib, 8 * mib]},
            "model.layers.0.ple.ple_embedding.ngram_embedding.shard_0.weight": {"dtype": "U8", "shape": [1], "data_offsets": [8 * mib, 108 * mib]},
            "model.visual.blocks.0.attn.weight": {"dtype": "F16", "shape": [1], "data_offsets": [108 * mib, 128 * mib]},
            "model.layers.0.self_attn.q_proj.trellis": {"dtype": "I16", "shape": [1], "data_offsets": [128 * mib, 138 * mib]},
        }
        hdr_bytes = json.dumps(hdr).encode("utf-8")
        with tempfile.TemporaryDirectory() as td:
            sf = Path(td) / "model-00001.safetensors"
            sf.write_bytes(struct.pack("<Q", len(hdr_bytes)) + hdr_bytes)
            spec = inspect_safetensors_model_spec(td)
        self.assertEqual(spec.total_layers, 2)
        self.assertEqual(spec.num_experts, 2)
        self.assertEqual(spec.expert_bytes_hot, 2 * mib)
        self.assertAlmostEqual(spec.ple_ram_mib, 100.0, places=2)
        self.assertAlmostEqual(spec.vision_encoder_mib, 20.0, places=2)
        self.assertAlmostEqual(spec.non_expert_weight_mib, 10.0, places=2)


if __name__ == "__main__":
    unittest.main()
