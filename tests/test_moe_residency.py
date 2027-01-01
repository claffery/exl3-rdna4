#!/usr/bin/env python3
"""CPU unit tests for exl3_rdna4.moe_residency (Adaptive MoE Expert Residency Manager)."""
from __future__ import annotations

import ctypes
import gzip
import json
import os
from pathlib import Path
from typing import Any
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
try:
    import torch
except ModuleNotFoundError as exc:
    raise unittest.SkipTest("torch is required for test_moe_residency") from exc

from exl3_rdna4.moe_residency import (
    ALIGN_BYTES,
    MoEExpertResidencyManager,
    ResidencyConfig,
    compute_expert_pack_layout,
    load_shadow_priors,
    moe_offload_enabled,
    moe_prefill_isolate_enabled,
    moe_prefill_prefetch_enabled,
    moe_prefill_sdma_enabled,
)


class MockInner:
    def __init__(self, seed: int) -> None:
        g = torch.Generator().manual_seed(seed)
        self.trellis = torch.randint(-32768, 32767, (8, 16, 16), dtype=torch.int16, generator=g)
        self.suh = torch.randn((128,), dtype=torch.float16, generator=g)
        self.svh = torch.randn((64,), dtype=torch.float16, generator=g)
        self.bc = object()


class MockLinear:
    def __init__(self, seed: int) -> None:
        self.inner = MockInner(seed)


class MockMultiLinear:
    def __init__(self, linears: list[MockLinear]) -> None:
        self.linears = linears
        self.ptrs_trellis = torch.tensor([l.inner.trellis.data_ptr() for l in linears], dtype=torch.int64)
        self.ptrs_suh = torch.tensor([l.inner.suh.data_ptr() for l in linears], dtype=torch.int64)
        self.ptrs_svh = torch.tensor([l.inner.svh.data_ptr() for l in linears], dtype=torch.int64)


class MockBC:
    def __init__(self, mg: MockMultiLinear, mu: MockMultiLinear, md: MockMultiLinear) -> None:
        self.released_experts: set[int] = set()
        self.patch_calls: list[tuple[list[int], list[list[int]]]] = []
        self.gate_ptrs_trellis = mg.ptrs_trellis
        self.gate_ptrs_suh = mg.ptrs_suh
        self.gate_ptrs_svh = mg.ptrs_svh
        self.up_ptrs_trellis = mu.ptrs_trellis
        self.up_ptrs_suh = mu.ptrs_suh
        self.up_ptrs_svh = mu.ptrs_svh
        self.down_ptrs_trellis = md.ptrs_trellis
        self.down_ptrs_suh = md.ptrs_suh
        self.down_ptrs_svh = md.ptrs_svh
        self.rdna_gu_trellis = torch.cat([mg.ptrs_trellis, mu.ptrs_trellis])
        self.rdna_gu_suh = torch.cat([mg.ptrs_suh, mu.ptrs_suh])
        self.rdna_gu_svh = torch.cat([mg.ptrs_svh, mu.ptrs_svh])

    def release_expert_refs(self, expert_ids: list[int]) -> None:
        self.released_experts.update(int(e) for e in expert_ids)

    def patch_expert_ptrs(self, expert_ids: torch.Tensor, ptrs9: torch.Tensor) -> None:
        ids = [int(x) for x in expert_ids.tolist()]
        rows = [[int(v) for v in row] for row in ptrs9.tolist()]
        self.patch_calls.append((ids, rows))
        E = int(self.up_ptrs_trellis.shape[0])
        for e, p in zip(ids, rows):
            self.gate_ptrs_trellis[e] = p[0]
            self.gate_ptrs_suh[e] = p[1]
            self.gate_ptrs_svh[e] = p[2]
            self.up_ptrs_trellis[e] = p[3]
            self.up_ptrs_suh[e] = p[4]
            self.up_ptrs_svh[e] = p[5]
            self.down_ptrs_trellis[e] = p[6]
            self.down_ptrs_suh[e] = p[7]
            self.down_ptrs_svh[e] = p[8]
            self.rdna_gu_trellis[e] = p[0]
            self.rdna_gu_suh[e] = p[1]
            self.rdna_gu_svh[e] = p[2]
            self.rdna_gu_trellis[E + e] = p[3]
            self.rdna_gu_suh[E + e] = p[4]
            self.rdna_gu_svh[E + e] = p[5]


class MockBatchRecon:
    def __init__(self, E: int) -> None:
        self.ptr_tables_h = (
            np.zeros(E, dtype=np.int64),
            np.zeros(E, dtype=np.int64),
            np.zeros(E, dtype=np.int64),
        )
        self.scale_ptrs_h = {
            "g": (np.zeros(E, dtype=np.int64), np.zeros(E, dtype=np.int64)),
            "u": (np.zeros(E, dtype=np.int64), np.zeros(E, dtype=np.int64)),
            "d": (np.zeros(E, dtype=np.int64), np.zeros(E, dtype=np.int64)),
        }


class MockBlockSparseMLP:
    def __init__(self, key: str, num_experts: int, seed_base: int = 100) -> None:
        self.key = key
        self.num_experts = num_experts
        self.gated = True
        self.gates = [MockLinear(seed_base + i * 3 + 0) for i in range(num_experts)]
        self.ups = [MockLinear(seed_base + i * 3 + 1) for i in range(num_experts)]
        self.downs = [MockLinear(seed_base + i * 3 + 2) for i in range(num_experts)]
        self.multi_gate = MockMultiLinear(self.gates)
        self.multi_up = MockMultiLinear(self.ups)
        self.multi_down = MockMultiLinear(self.downs)
        self.bc = MockBC(self.multi_gate, self.multi_up, self.multi_down)
        self.batch_recon = None
        self._residency_mgr = None


class MockModel:
    def __init__(self, num_layers: int, num_experts: int) -> None:
        self.modules = [
            MockBlockSparseMLP(f"model.layers.{i}.mlp", num_experts, seed_base=1000 * (i + 1))
            for i in range(num_layers)
        ]


class MockStreamInner:
    def __init__(self) -> None:
        self.trellis: torch.Tensor | None = None
        self.suh: torch.Tensor | None = None
        self.svh: torch.Tensor | None = None
        self.bc: object | None = None


class MockStreamLinear:
    def __init__(self, seed: int) -> None:
        self.seed = seed
        self.inner = MockStreamInner()

    def alloc_empty(self) -> None:
        self.inner.trellis = torch.empty((8, 16, 16), dtype=torch.int16)
        self.inner.suh = torch.empty((128,), dtype=torch.float16)
        self.inner.svh = torch.empty((64,), dtype=torch.float16)
        self.inner.bc = object()

    def fill_seeded(self) -> None:
        g = torch.Generator().manual_seed(self.seed)
        assert self.inner.trellis is not None
        assert self.inner.suh is not None
        assert self.inner.svh is not None
        self.inner.trellis.copy_(torch.randint(-32768, 32767, (8, 16, 16), dtype=torch.int16, generator=g))
        self.inner.suh.copy_(torch.randn((128,), dtype=torch.float16, generator=g))
        self.inner.svh.copy_(torch.randn((64,), dtype=torch.float16, generator=g))


class MockDeferredSTC:
    def __init__(self) -> None:
        self.deferred_mode = False
        self._pending_fills: list[Any] = []

    def begin_deferred_load(self, arena: bool = True) -> None:
        self.deferred_mode = True
        self._pending_fills.clear()

    def end_deferred_load(self) -> None:
        for fn in self._pending_fills:
            fn()
        self._pending_fills.clear()
        self.deferred_mode = False


class MockStreamConfig:
    def __init__(self, with_stc: bool = True) -> None:
        self.stc = MockDeferredSTC() if with_stc else None


class MockStreamBlockSparseMLP:
    def __init__(
        self,
        key: str,
        num_experts: int,
        seed_base: int,
        config: MockStreamConfig | None = None,
    ) -> None:
        self.key = key
        self.num_experts = num_experts
        self.gated = True
        self.config = config
        self.gates = [MockStreamLinear(seed_base + i * 3 + 0) for i in range(num_experts)]
        self.ups = [MockStreamLinear(seed_base + i * 3 + 1) for i in range(num_experts)]
        self.downs = [MockStreamLinear(seed_base + i * 3 + 2) for i in range(num_experts)]
        self.multi_gate: MockMultiLinear | None = None
        self.multi_up: MockMultiLinear | None = None
        self.multi_down: MockMultiLinear | None = None
        self.bc: MockBC | None = None
        self.batch_recon = None
        self._residency_mgr = None

    def load(self, device: torch.device | str = "cpu") -> None:
        stc = self.config.stc if self.config is not None else None
        all_lins = self.gates + self.ups + self.downs
        for lin in all_lins:
            lin.alloc_empty()
            if stc is not None and stc.deferred_mode:
                stc._pending_fills.append(lin.fill_seeded)
            else:
                lin.fill_seeded()
        self.multi_gate = MockMultiLinear(self.gates)
        self.multi_up = MockMultiLinear(self.ups)
        self.multi_down = MockMultiLinear(self.downs)
        self.bc = MockBC(self.multi_gate, self.multi_up, self.multi_down)


class MockStreamModel:
    def __init__(self, num_layers: int, num_experts: int, with_stc: bool = True) -> None:
        self.config = MockStreamConfig(with_stc=with_stc)
        self.modules = [
            MockStreamBlockSparseMLP(
                f"model.layers.{i}.mlp",
                num_experts,
                seed_base=1000 * (i + 1),
                config=self.config,
            )
            for i in range(num_layers)
        ]

    def live_raw_layer_count(self) -> int:
        count = 0
        for layer in self.modules:
            if any(
                lin.inner.trellis is not None
                for lin in (layer.gates + layer.ups + layer.downs)
            ):
                count += 1
        return count

    def load(
        self,
        device: torch.device | str = "cpu",
        deferred: bool = True,
        fail_at_layer: int | None = None,
    ) -> list[int]:
        live_samples: list[int] = []
        for l_idx, layer in enumerate(self.modules):
            live_samples.append(self.live_raw_layer_count())
            use_defer = deferred and self.config.stc is not None
            if use_defer:
                self.config.stc.begin_deferred_load(arena=True)
            if fail_at_layer is not None and l_idx == fail_at_layer:
                raise RuntimeError(f"Simulated load failure at layer {l_idx}")
            layer.load(device)
            live_samples.append(self.live_raw_layer_count())
            if use_defer:
                self.config.stc.end_deferred_load()
            live_samples.append(self.live_raw_layer_count())
        return live_samples


def _read_raw_bytes(ptr: int, nbytes: int) -> bytes:
    return bytes((ctypes.c_ubyte * nbytes).from_address(ptr))


class TestMoEExpertResidency(unittest.TestCase):
    def test_env_killswitch_default_off(self) -> None:
        with patch.dict(os.environ, {}, clear=True):
            self.assertFalse(moe_offload_enabled())
        with patch.dict(os.environ, {"EXL3_MOE_OFFLOAD": "0"}, clear=True):
            self.assertFalse(moe_offload_enabled())
        with patch.dict(os.environ, {"EXL3_MOE_OFFLOAD": "1"}, clear=True):
            self.assertTrue(moe_offload_enabled())

    def test_pack_layout_256b_alignment(self) -> None:
        sizes = [327680, 4096, 1024, 327680, 4096, 1024, 327680, 1024, 4096]
        offsets, total = compute_expert_pack_layout(sizes, ALIGN_BYTES)
        self.assertEqual(len(offsets), 9)
        self.assertEqual(total % ALIGN_BYTES, 0)
        for i, (off, sz) in enumerate(zip(offsets, sizes)):
            self.assertEqual(off % ALIGN_BYTES, 0)
            if i + 1 < len(offsets):
                self.assertGreaterEqual(offsets[i + 1], off + sz)
            else:
                self.assertGreaterEqual(total, off + sz)

    def test_attach_packs_exact_bytes_and_releases_refs(self) -> None:
        model = MockModel(num_layers=1, num_experts=8)
        layer = model.modules[0]

        # Snapshot original raw bytes for every expert before offload
        orig_bytes: dict[int, list[bytes]] = {}
        for e in range(8):
            ts = [
                layer.gates[e].inner.trellis, layer.gates[e].inner.suh, layer.gates[e].inner.svh,
                layer.ups[e].inner.trellis, layer.ups[e].inner.suh, layer.ups[e].inner.svh,
                layer.downs[e].inner.trellis, layer.downs[e].inner.suh, layer.downs[e].inner.svh,
            ]
            orig_bytes[e] = [t.contiguous().view(torch.uint8).numpy().tobytes() for t in ts]

        cfg = ResidencyConfig(
            policy="hybrid_pin_lru",
            pinned_per_layer=4,
            pool_slots=4,
            min_pool_slots=4,
            pin_memory=False,
        )
        mgr = MoEExpertResidencyManager(cfg)
        info = mgr.attach(model)
        self.assertEqual(info["pinned_experts"], 4)
        self.assertEqual(info["offloaded_experts"], 4)
        self.assertIs(layer._residency_mgr, mgr)

        pinned = [e for e in range(8) if mgr.is_pinned[0][e]]
        offloaded = [e for e in range(8) if not mgr.is_pinned[0][e]]
        # With compact_pinned=True (default), ALL 8 original scattered expert refs are released
        # and pinned experts live bit-identically inside mgr.pinned_slabs[0]!
        self.assertEqual(set(range(8)), layer.bc.released_experts)
        self.assertIsNotNone(mgr.pinned_slabs[0])
        for e in range(8):
            for lin in (layer.gates[e], layer.ups[e], layer.downs[e]):
                self.assertIsNone(lin.inner.trellis)
                self.assertIsNone(lin.inner.suh)
                self.assertIsNone(lin.inner.svh)
                self.assertIsNone(lin.inner.bc)

        # Verify compacted pinned experts have exact bit-identical bytes at their patched addresses!
        for e in pinned:
            patched_ptrs = [
                int(layer.bc.gate_ptrs_trellis[e]), int(layer.bc.gate_ptrs_suh[e]), int(layer.bc.gate_ptrs_svh[e]),
                int(layer.bc.up_ptrs_trellis[e]), int(layer.bc.up_ptrs_suh[e]), int(layer.bc.up_ptrs_svh[e]),
                int(layer.bc.down_ptrs_trellis[e]), int(layer.bc.down_ptrs_suh[e]), int(layer.bc.down_ptrs_svh[e]),
            ]
            for j, (ptr, expected_raw) in enumerate(zip(patched_ptrs, orig_bytes[e])):
                self.assertEqual(_read_raw_bytes(ptr, len(expected_raw)), expected_raw)

        # Trigger prepare_layer on all offloaded experts and verify bit-identical raw bytes at patched addresses!
        sel = torch.tensor([offloaded], dtype=torch.int64)
        mgr.prepare_layer(layer, sel, bsz=1)
        for e in offloaded:
            patched_ptrs = [
                int(layer.bc.gate_ptrs_trellis[e]), int(layer.bc.gate_ptrs_suh[e]), int(layer.bc.gate_ptrs_svh[e]),
                int(layer.bc.up_ptrs_trellis[e]), int(layer.bc.up_ptrs_suh[e]), int(layer.bc.up_ptrs_svh[e]),
                int(layer.bc.down_ptrs_trellis[e]), int(layer.bc.down_ptrs_suh[e]), int(layer.bc.down_ptrs_svh[e]),
            ]
            # RDNA combined table must match gate & up pointers identically
            self.assertEqual(int(layer.bc.rdna_gu_trellis[e]), patched_ptrs[0])
            self.assertEqual(int(layer.bc.rdna_gu_trellis[8 + e]), patched_ptrs[3])
            for j, (ptr, expected_raw) in enumerate(zip(patched_ptrs, orig_bytes[e])):
                actual_raw = _read_raw_bytes(ptr, len(expected_raw))
                self.assertEqual(actual_raw, expected_raw, f"Bit mismatch at expert {e} tensor {j}")

    def test_active_dispatch_never_evicted_on_prefill(self) -> None:
        model = MockModel(num_layers=1, num_experts=16)
        layer = model.modules[0]
        cfg = ResidencyConfig(
            policy="hybrid_pin_lru",
            pinned_per_layer=4,
            pool_slots=12,
            min_pool_slots=12,
            pin_memory=False,
        )
        mgr = MoEExpertResidencyManager(cfg)
        mgr.attach(model)

        all_16 = torch.arange(16, dtype=torch.int64).view(2, 8)
        mgr.prepare_layer(layer, all_16, bsz=32)

        offloaded = [e for e in range(16) if not mgr.is_pinned[0][e]]
        self.assertEqual(len(offloaded), 12)
        resident_slots = {mgr._key_to_slot[(0, e)] for e in offloaded}
        self.assertEqual(len(resident_slots), 12)
        st = mgr.stats()
        self.assertEqual(st["evictions"], 0)
        self.assertEqual(st["prefill_hits"], 4)
        self.assertEqual(st["prefill_misses"], 12)

    def test_all_four_policies_and_lru_eviction(self) -> None:
        for policy in ("static_pin", "lru", "hybrid_pin_lru", "adaptive_predictive"):
            model = MockModel(num_layers=2, num_experts=8)
            cfg = ResidencyConfig(
                policy=policy,
                pinned_per_layer=0 if policy == "lru" else 2,
                pool_slots=8,
                min_pool_slots=8,
                pin_memory=False,
            )
            mgr = MoEExpertResidencyManager(cfg)
            mgr.attach(model)
            mgr.reset_stats()

            l0, l1 = model.modules[0], model.modules[1]
            off0 = [e for e in range(8) if not mgr.is_pinned[0][e]]
            off1 = [e for e in range(8) if not mgr.is_pinned[1][e]]

            # First access to off0[0] -> miss; second access -> pool hit
            mgr.prepare_layer(l0, torch.tensor([[off0[0]]], dtype=torch.int64), bsz=1)
            st1 = mgr.stats()
            self.assertEqual(st1["decode_misses"], 1)
            mgr.prepare_layer(l0, torch.tensor([[off0[0]]], dtype=torch.int64), bsz=1)
            st2 = mgr.stats()
            self.assertEqual(st2["decode_pool_hits"], 1)
            self.assertGreater(st2["demand_miss_bytes"], 0)

            # Overflow pool across 2 layers (pool_slots=8, fill all off0 + off1 > 8 -> triggers LRU eviction)
            mgr.prepare_layer(l0, torch.tensor([off0], dtype=torch.int64), bsz=1)
            mgr.post_layer(l0, torch.tensor([off0], dtype=torch.int64), bsz=1)
            mgr.prepare_layer(l1, torch.tensor([off1], dtype=torch.int64), bsz=1)
            st3 = mgr.stats()
            self.assertGreater(st3["evictions"], 0, f"Policy {policy} should evict on overflow")

            mgr.detach()
            self.assertIsNone(l0._residency_mgr)

    def test_shadow_state_gzip_seeding_and_predictive_prefetch(self) -> None:
        shadow_payload = {
            "version": 1,
            "total_dispatches": 500,
            "layers": [
                {
                    "name": "model.layers.0.mlp",
                    "freq": {"0": 100, "1": 90, "2": 5, "3": 1, "4": 1, "5": 1, "6": 1, "7": 1},
                    "ewma": {"0": 10.0, "1": 9.0},
                    # When layer 0 selects expert 0 or 1, layer 1 strongly activates cold experts 5 & 6
                    "trans": {
                        "0": {"5": 80.0, "6": 20.0},
                        "1": {"5": 70.0, "6": 30.0},
                    },
                },
                {
                    "name": "model.layers.1.mlp",
                    "freq": {"0": 100, "1": 90, "2": 5, "3": 1, "4": 1, "5": 1, "6": 1, "7": 1},
                    "ewma": {"0": 10.0, "1": 9.0},
                    "trans": {},
                },
            ],
        }
        with tempfile.NamedTemporaryFile(suffix=".json.gz", delete=False) as tf:
            tmp_path = Path(tf.name)
            tf.write(gzip.compress(json.dumps(shadow_payload).encode("utf-8")))

        try:
            priors = load_shadow_priors(tmp_path, ["model.layers.0.mlp", "model.layers.1.mlp"], num_experts=8)
            self.assertTrue(priors["loaded"])
            self.assertEqual(priors["freq"][0][0], 100)
            self.assertIn(5, priors["trans"][0][0])

            model = MockModel(num_layers=2, num_experts=8)
            cfg = ResidencyConfig(
                policy="adaptive_predictive",
                pinned_per_layer=2,
                pool_slots=6,
                min_pool_slots=6,
                shadow_state_path=tmp_path,
                prefetch_top_k=2,
                prefetch_min_score=0.05,
                pin_memory=False,
            )
            mgr = MoEExpertResidencyManager(cfg)
            mgr.attach(model)

            # Top-2 hot experts (0 and 1) must be pinned in both layers!
            self.assertTrue(mgr.is_pinned[0][0] and mgr.is_pinned[0][1])
            self.assertTrue(mgr.is_pinned[1][0] and mgr.is_pinned[1][1])
            self.assertFalse(mgr.is_pinned[1][5] or mgr.is_pinned[1][6])

            # Layer 0 runs decode with experts [0, 1] -> post_layer prefetches Layer 1's cold experts [5, 6]
            l0, l1 = model.modules[0], model.modules[1]
            sel0 = torch.tensor([[0, 1]], dtype=torch.int64)
            mgr.prepare_layer(l0, sel0, bsz=1)
            mgr.post_layer(l0, sel0, bsz=1)

            st_mid = mgr.stats()
            self.assertEqual(st_mid["prefetch_issued"], 2)

            # Layer 1 then requests cold experts [5, 6] -> BOTH must convert to prefetch hits with 0 misses!
            sel1 = torch.tensor([[5, 6]], dtype=torch.int64)
            mgr.prepare_layer(l1, sel1, bsz=1)
            st_end = mgr.stats()
            self.assertEqual(st_end["prefetch_hits"], 2)
            self.assertEqual(st_end["decode_misses"], 0)
            self.assertEqual(st_end["prefetch_useful_rate"], 1.0)
        finally:
            tmp_path.unlink(missing_ok=True)

    def test_batch_recon_pointer_mirror_updated(self) -> None:
        model = MockModel(num_layers=1, num_experts=8)
        layer = model.modules[0]
        layer.batch_recon = MockBatchRecon(8)

        cfg = ResidencyConfig(
            policy="hybrid_pin_lru",
            pinned_per_layer=2,
            pool_slots=6,
            min_pool_slots=6,
            pin_memory=False,
        )
        mgr = MoEExpertResidencyManager(cfg)
        mgr.attach(model)

        off = [e for e in range(8) if not mgr.is_pinned[0][e]]
        mgr.prepare_layer(layer, torch.tensor([off[:2]], dtype=torch.int64), bsz=32)
        for e in off[:2]:
            self.assertEqual(int(layer.batch_recon.ptr_tables_h[0][e]), int(layer.bc.gate_ptrs_trellis[e]))
            self.assertEqual(int(layer.batch_recon.ptr_tables_h[1][e]), int(layer.bc.up_ptrs_trellis[e]))
            self.assertEqual(int(layer.batch_recon.ptr_tables_h[2][e]), int(layer.bc.down_ptrs_trellis[e]))
            self.assertEqual(int(layer.batch_recon.scale_ptrs_h["g"][0][e]), int(layer.bc.gate_ptrs_suh[e]))
            self.assertEqual(int(layer.batch_recon.scale_ptrs_h["d"][1][e]), int(layer.bc.down_ptrs_svh[e]))

    def test_per_layer_reservation_prevents_cyclic_thrashing(self) -> None:
        """Verify per_layer_reserved stops later layers' bursts from evicting earlier layers' working sets."""
        # 4 layers, 12 experts each (2 pinned, 10 offloaded). Pool has 16 slots.
        # Each layer has 3 steady decode cold experts (4 * 3 = 12 slots), PLUS layer 3 periodically
        # bursts 6 extra cold experts. Under global LRU (per_layer_reserved=0), layer 3's burst
        # wipes out layer 0's 3 steady experts every step. With per_layer_reserved=3 (12 reserved +
        # 4 shared), layer 0..2 retain their 3 reserved cold experts untouched across layer 3 bursts!
        def run_cyclic(per_layer_reserved: int) -> dict:
            model = MockModel(num_layers=4, num_experts=12)
            cfg = ResidencyConfig(
                policy="hybrid_pin_lru",
                pinned_per_layer=2,
                pool_slots=16,
                min_pool_slots=16,
                per_layer_reserved=per_layer_reserved,
                pin_memory=False,
            )
            mgr = MoEExpertResidencyManager(cfg)
            mgr.attach(model)
            offs = [[e for e in range(12) if not mgr.is_pinned[l][e]] for l in range(4)]

            # Warmup 1 pass of steady working sets
            for l in range(4):
                mgr.prepare_layer(model.modules[l], torch.tensor([offs[l][:3]], dtype=torch.int64), bsz=1)
            mgr.reset_stats()

            # 5 cyclic steps where layers 0..2 use steady 3 cold experts (9 slots) and layer 3
            # runs two sub-bursts totaling 8 distinct cold experts (9 + 8 = 17 > 16 pool slots!).
            # Global LRU evicts layer 0's steady experts; per_layer_reserved=3 evicts layer 3's own excess!
            for step in range(5):
                for l in range(3):
                    mgr.prepare_layer(model.modules[l], torch.tensor([offs[l][:3]], dtype=torch.int64), bsz=1)
                mgr.prepare_layer(model.modules[3], torch.tensor([offs[3][:4]], dtype=torch.int64), bsz=1)
                mgr.prepare_layer(model.modules[3], torch.tensor([offs[3][4:8]], dtype=torch.int64), bsz=1)
            return mgr.stats()

        global_st = run_cyclic(per_layer_reserved=0)
        reserved_st = run_cyclic(per_layer_reserved=3)
        self.assertLess(
            reserved_st["decode_misses"],
            global_st["decode_misses"],
            f"Reserved pool ({reserved_st['decode_misses']} misses) must beat global LRU ({global_st['decode_misses']})",
        )
        self.assertGreater(reserved_st["decode_hit_rate"], global_st["decode_hit_rate"])

    def test_prefill_burst_does_not_evict_decode_reserved_slots(self) -> None:
        """Verify prefill transient-slot isolation protects decode-reserved slots and supports kill-switch."""
        def run_burst(env_isolate: str | None) -> tuple[dict, dict, MoEExpertResidencyManager, list[list[int]]]:
            model = MockModel(num_layers=4, num_experts=32)
            cfg = ResidencyConfig(
                policy="hybrid_pin_lru",
                pinned_per_layer=8,
                pool_slots=32,
                min_pool_slots=32,
                per_layer_reserved=6,
                pin_memory=False,
            )
            with patch.dict(os.environ, {} if env_isolate is None else {"EXL3_MOE_PREFILL_ISOLATE": env_isolate}, clear=False):
                if env_isolate is None:
                    os.environ.pop("EXL3_MOE_PREFILL_ISOLATE", None)
                mgr = MoEExpertResidencyManager(cfg)
            attach_info = mgr.attach(model)
            offs = [[e for e in range(32) if not mgr.is_pinned[l][e]] for l in range(4)]

            mgr.prepare_layer(model.modules[0], torch.tensor([offs[0][:6], offs[0][:6]], dtype=torch.int64), bsz=2)
            mgr.prepare_layer(model.modules[1], torch.tensor([offs[1][:6], offs[1][:6]], dtype=torch.int64), bsz=2)
            mgr.reset_stats()

            mgr.prepare_layer(model.modules[2], torch.tensor([offs[2][:16]] * 32, dtype=torch.int64), bsz=32)
            mgr.prepare_layer(model.modules[3], torch.tensor([offs[3][:16]] * 32, dtype=torch.int64), bsz=32)

            mgr.prepare_layer(model.modules[0], torch.tensor([offs[0][:6], offs[0][:6]], dtype=torch.int64), bsz=2)
            mgr.prepare_layer(model.modules[1], torch.tensor([offs[1][:6], offs[1][:6]], dtype=torch.int64), bsz=2)
            return attach_info, mgr.stats(), mgr, offs

        attach_on, st_on, mgr_on, offs_on = run_burst(None)
        self.assertTrue(moe_prefill_isolate_enabled())
        self.assertTrue(attach_on["prefill_isolate"])
        self.assertTrue(st_on["prefill_isolate"])
        self.assertEqual(st_on["decode_misses"], 0)
        self.assertEqual(st_on["decode_pool_hits"], 12)
        self.assertEqual(st_on["reservation_borrows"], 0)
        self.assertEqual(st_on["prefill_evictions_isolated"], 12)

        promo_e = offs_on[3][0]
        promo_slot = mgr_on._key_to_slot[(3, promo_e)]
        self.assertTrue(mgr_on._slot_is_prefill[promo_slot])
        mgr_on.prepare_layer(mgr_on.layers[3], torch.tensor([[promo_e]], dtype=torch.int64), bsz=1)
        self.assertFalse(mgr_on._slot_is_prefill[promo_slot])

        with patch.dict(os.environ, {"EXL3_MOE_PREFILL_ISOLATE": "0"}, clear=False):
            self.assertFalse(moe_prefill_isolate_enabled())
        attach_off, st_off, _mgr_off, _offs_off = run_burst("0")
        self.assertFalse(attach_off["prefill_isolate"])
        self.assertFalse(st_off["prefill_isolate"])
        self.assertEqual(st_off["prefill_evictions_isolated"], 0)
        self.assertGreater(st_off["decode_misses"], 0)
        self.assertGreater(st_off["reservation_borrows"], 0)


    def test_streaming_load_parity_deferred_and_non_deferred(self) -> None:
        """streaming_load (deferred & non-deferred) must match post-load attach() bit-for-bit."""
        cfg_kwargs = dict(
            policy="hybrid_pin_lru",
            pinned_per_layer=3,
            pool_slots=5,
            min_pool_slots=5,
            pin_memory=False,
        )

        # 1. Baseline post-load attach()
        model_post = MockStreamModel(num_layers=3, num_experts=8, with_stc=False)
        model_post.load(device="cpu", deferred=False)
        mgr_post = MoEExpertResidencyManager(ResidencyConfig(**cfg_kwargs))
        info_post = mgr_post.attach(model_post)

        # 2. Streaming load with deferred fills (begin_deferred_load -> load -> end_deferred_load)
        model_def = MockStreamModel(num_layers=3, num_experts=8, with_stc=True)
        mgr_def = MoEExpertResidencyManager(ResidencyConfig(**cfg_kwargs))
        with mgr_def.streaming_load(model_def, "cpu"):
            model_def.load(device="cpu", deferred=True)
        info_def = mgr_def.attach_or_finalize(model_def)

        # 3. Streaming load without deferred fills (non-deferred direct load)
        model_nondef = MockStreamModel(num_layers=3, num_experts=8, with_stc=False)
        mgr_nondef = MoEExpertResidencyManager(ResidencyConfig(**cfg_kwargs))
        with mgr_nondef.streaming_load(model_nondef, "cpu"):
            model_nondef.load(device="cpu", deferred=False)
        info_nondef = mgr_nondef.attach_or_finalize(model_nondef)

        for label, mgr, info in (
            ("deferred", mgr_def, info_def),
            ("non_deferred", mgr_nondef, info_nondef),
        ):
            self.assertTrue(mgr.attached, label)
            self.assertIsNotNone(mgr.streaming_attach_info, label)
            self.assertEqual(info, mgr.attach_info, label)
            for key in ("packed_bytes", "pinned_experts", "offloaded_experts", "pool_slots", "pinned_ram_mib"):
                self.assertEqual(info[key], info_post[key], f"{label}: {key}")
            self.assertEqual(mgr.is_pinned, mgr_post.is_pinned, label)

            for l_idx in range(3):
                self.assertIsNotNone(mgr.pinned_slabs[l_idx], label)
                pinned_ids = [e for e in range(8) if mgr.is_pinned[l_idx][e]]
                for idx_p in range(len(pinned_ids)):
                    for j, (off, nb) in enumerate(zip(mgr.offsets9, mgr.tensor_nbytes9)):
                        self.assertTrue(
                            torch.equal(
                                mgr.pinned_slabs[l_idx][idx_p, off : off + nb],
                                mgr_post.pinned_slabs[l_idx][idx_p, off : off + nb],
                            ),
                            f"{label}: pinned_slabs[{l_idx}][{idx_p}] tensor {j} mismatch",
                        )
                for e in range(8):
                    if not mgr.is_pinned[l_idx][e]:
                        for j, (off, nb) in enumerate(zip(mgr.offsets9, mgr.tensor_nbytes9)):
                            self.assertTrue(
                                torch.equal(
                                    mgr.host_packed[(l_idx, e)][off : off + nb],
                                    mgr_post.host_packed[(l_idx, e)][off : off + nb],
                                ),
                                f"{label}: host_packed[({l_idx}, {e})] tensor {j} mismatch",
                            )

        # Verify identical prepare_layer hit/miss stats & patched raw bytes across all 3 managers
        for mgr, mdl in ((mgr_post, model_post), (mgr_def, model_def), (mgr_nondef, model_nondef)):
            mgr.reset_stats()
            for l_idx in range(3):
                off = [e for e in range(8) if not mgr.is_pinned[l_idx][e]]
                pin = [e for e in range(8) if mgr.is_pinned[l_idx][e]]
                mgr.prepare_layer(mdl.modules[l_idx], torch.tensor([[pin[0], off[0], off[1]]], dtype=torch.int64), bsz=1)
                mgr.prepare_layer(mdl.modules[l_idx], torch.tensor([[pin[0], off[0], off[1]]], dtype=torch.int64), bsz=1)

        st_post = mgr_post.stats()
        for label, mgr, mdl in (("deferred", mgr_def, model_def), ("non_deferred", mgr_nondef, model_nondef)):
            st = mgr.stats()
            for k in ("decode_hits", "decode_pinned_hits", "decode_pool_hits", "decode_misses", "evictions"):
                self.assertEqual(st[k], st_post[k], f"{label}: stats[{k}]")
            # Check patched pointers resolve to identical raw bytes
            for l_idx in range(3):
                for e in range(8):
                    if mgr.is_pinned[l_idx][e]:
                        p_a = int(mdl.modules[l_idx].bc.gate_ptrs_trellis[e])
                        p_b = int(model_post.modules[l_idx].bc.gate_ptrs_trellis[e])
                        nb = mgr.tensor_nbytes9[0]
                        self.assertEqual(_read_raw_bytes(p_a, nb), _read_raw_bytes(p_b, nb))

    def test_streaming_load_peak_live_raw_experts_never_exceeds_one_layer(self) -> None:
        """Earlier layers' raw expert tensors must be released BEFORE subsequent layers load."""
        model = MockStreamModel(num_layers=4, num_experts=8, with_stc=True)
        cfg = ResidencyConfig(
            policy="hybrid_pin_lru",
            pinned_per_layer=2,
            pool_slots=6,
            min_pool_slots=6,
            pin_memory=False,
        )
        mgr = MoEExpertResidencyManager(cfg)
        with mgr.streaming_load(model, "cpu"):
            live_samples = model.load(device="cpu", deferred=True)

        # Before each layer loads and after each end_deferred_load, 0 layers have raw tensors;
        # between layer.load() and end_deferred_load(), at most 1 layer has raw tensors.
        self.assertEqual(max(live_samples), 1)
        self.assertEqual(model.live_raw_layer_count(), 0)
        for l_idx, layer in enumerate(model.modules):
            self.assertEqual(layer.bc.released_experts, set(range(8)), f"layer {l_idx}")

    def test_streaming_load_restores_wrapped_methods_on_exception(self) -> None:
        """Wrapped layer.load and stc hooks must be restored even if model.load() raises."""
        model = MockStreamModel(num_layers=3, num_experts=8, with_stc=True)
        orig_layer_loads = [layer.load for layer in model.modules]
        orig_begin = model.config.stc.begin_deferred_load
        orig_end = model.config.stc.end_deferred_load

        cfg = ResidencyConfig(
            policy="hybrid_pin_lru",
            pinned_per_layer=2,
            pool_slots=6,
            min_pool_slots=6,
            pin_memory=False,
        )
        mgr = MoEExpertResidencyManager(cfg)
        with self.assertRaisesRegex(RuntimeError, "Simulated load failure at layer 1"):
            with mgr.streaming_load(model, "cpu"):
                model.load(device="cpu", deferred=True, fail_at_layer=1)

        self.assertFalse(mgr.attached)
        self.assertFalse(mgr._stream_active)
        for l_idx, layer in enumerate(model.modules):
            self.assertEqual(layer.load, orig_layer_loads[l_idx])
            self.assertNotIn("load", layer.__dict__)
        self.assertEqual(model.config.stc.begin_deferred_load, orig_begin)
        self.assertEqual(model.config.stc.end_deferred_load, orig_end)
        self.assertNotIn("begin_deferred_load", model.config.stc.__dict__)
        self.assertNotIn("end_deferred_load", model.config.stc.__dict__)

    def test_prefill_prefetch_env_and_telemetry(self) -> None:
        """Verify EXL3_MOE_PREFILL_PREFETCH helper and telemetry surfacing across attach/reset/stats."""
        with patch.dict(os.environ, {}, clear=True):
            self.assertTrue(moe_prefill_prefetch_enabled())
        for val in ("0", "false", "FALSE", "no", "off", " Off "):
            with patch.dict(os.environ, {"EXL3_MOE_PREFILL_PREFETCH": val}, clear=True):
                self.assertFalse(moe_prefill_prefetch_enabled(), val)
        for val in ("1", "true", "yes", "on"):
            with patch.dict(os.environ, {"EXL3_MOE_PREFILL_PREFETCH": val}, clear=True):
                self.assertTrue(moe_prefill_prefetch_enabled(), val)

        with patch.dict(os.environ, {}, clear=True):
            self.assertTrue(moe_prefill_sdma_enabled())
        for val in ("0", "false", "FALSE", "no", "off", " Off "):
            with patch.dict(os.environ, {"EXL3_MOE_PREFILL_SDMA": val}, clear=True):
                self.assertFalse(moe_prefill_sdma_enabled(), val)
        for val in ("1", "true", "yes", "on"):
            with patch.dict(os.environ, {"EXL3_MOE_PREFILL_SDMA": val}, clear=True):
                self.assertTrue(moe_prefill_sdma_enabled(), val)

        model = MockModel(num_layers=2, num_experts=8)
        cfg = ResidencyConfig(
            policy="hybrid_pin_lru",
            pinned_per_layer=2,
            pool_slots=6,
            min_pool_slots=6,
            pin_memory=False,
        )
        with patch.dict(os.environ, {"EXL3_MOE_PREFILL_PREFETCH": "1"}, clear=False):
            mgr = MoEExpertResidencyManager(cfg)
            info = mgr.attach(model)
            for key in (
                "prefill_prefetch_launches",
                "prefill_prefetch_experts",
                "prefill_prefetch_capped",
                "prefill_prefetch_mib",
                "prefill_prefetch_enabled",
            ):
                self.assertIn(key, info)
            self.assertTrue(info["prefill_prefetch_enabled"])
            self.assertTrue(info["prefill_sdma_enabled"])
            self.assertEqual(info["prefill_prefetch_launches"], 0)
            self.assertEqual(info["prefill_prefetch_experts"], 0)
            self.assertEqual(info["prefill_prefetch_capped"], 0)
            self.assertEqual(info["prefill_prefetch_mib"], 0.0)

            st = mgr.stats()
            self.assertTrue(st["prefill_prefetch_enabled"])
            self.assertTrue(st["prefill_sdma_enabled"])
            self.assertEqual(st["prefill_prefetch_launches"], 0)
            self.assertEqual(st["prefill_prefetch_experts"], 0)
            self.assertEqual(st["prefill_prefetch_capped"], 0)
            self.assertEqual(st["prefill_prefetch_mib"], 0.0)

        with patch.dict(os.environ, {"EXL3_MOE_PREFILL_PREFETCH": "0", "EXL3_MOE_PREFILL_SDMA": "0"}, clear=False):
            st_off = mgr.stats()
            self.assertFalse(st_off["prefill_prefetch_enabled"])
            self.assertFalse(st_off["prefill_sdma_enabled"])

        class _FakeCppMgr:
            def __init__(self, enabled: bool, sdma_enabled: bool = True) -> None:
                self._enabled = enabled
                self._sdma_enabled = sdma_enabled
                self.reset_calls = 0

            def is_prefill_prefetch_enabled(self) -> bool:
                return self._enabled

            def is_prefill_sdma_enabled(self) -> bool:
                return self._sdma_enabled

            def stats_dict(self) -> dict[str, int]:
                return {
                    "prefill_prefetch_launches": 4,
                    "prefill_prefetch_experts": 128,
                    "prefill_prefetch_capped": 3,
                    "demand_miss_experts": 130,
                }

            def reset_stats(self) -> None:
                self.reset_calls += 1

            def detach(self) -> None:
                pass

        fake_cpp = _FakeCppMgr(enabled=True, sdma_enabled=True)
        mgr._cpp_mgr = fake_cpp
        st_cpp = mgr.stats()
        self.assertTrue(st_cpp["cpp_zero_sync"])
        self.assertTrue(st_cpp["prefill_prefetch_enabled"])
        self.assertTrue(st_cpp["prefill_sdma_enabled"])
        self.assertEqual(st_cpp["prefill_prefetch_launches"], 4)
        self.assertEqual(st_cpp["prefill_prefetch_experts"], 128)
        self.assertEqual(st_cpp["prefill_prefetch_capped"], 3)
        self.assertEqual(
            st_cpp["prefill_prefetch_mib"],
            round((128 * mgr.packed_bytes) / (1024 ** 2), 4),
        )
        self.assertEqual(
            st_cpp["demand_miss_mib"],
            round((130 * mgr.packed_bytes) / (1024 ** 2), 4),
        )

        mgr.reset_stats()
        self.assertEqual(fake_cpp.reset_calls, 1)
        self.assertEqual(mgr._stats["prefill_prefetch_launches"], 0)
        self.assertEqual(mgr._stats["prefill_prefetch_experts"], 0)
        self.assertEqual(mgr._stats["prefill_prefetch_capped"], 0)

        fake_cpp._enabled = False
        fake_cpp._sdma_enabled = False
        st_cpp_off = mgr.stats()
        self.assertFalse(st_cpp_off["prefill_prefetch_enabled"])
        self.assertFalse(st_cpp_off["prefill_sdma_enabled"])

        # Backwards compatibility when older C++ manager lacks prefetch keys/method
        class _LegacyCppMgr:
            def stats_dict(self) -> dict[str, int]:
                return {"decode_hits": 2}

            def reset_stats(self) -> None:
                pass

            def detach(self) -> None:
                pass

        mgr._cpp_mgr = _LegacyCppMgr()
        with patch.dict(os.environ, {"EXL3_MOE_PREFILL_PREFETCH": "1", "EXL3_MOE_PREFILL_SDMA": "1"}, clear=False):
            st_leg = mgr.stats()
        self.assertTrue(st_leg["prefill_prefetch_enabled"])
        self.assertTrue(st_leg["prefill_sdma_enabled"])
        self.assertEqual(st_leg["prefill_prefetch_launches"], 0)
        self.assertEqual(st_leg["prefill_prefetch_experts"], 0)
        self.assertEqual(st_leg["prefill_prefetch_capped"], 0)
        self.assertEqual(st_leg["prefill_prefetch_mib"], 0.0)


if __name__ == "__main__":
    unittest.main()
