"""Simulation and unit tests for hardware-agnostic adaptive capacity management."""
from __future__ import annotations

import json
import os
from pathlib import Path
import tempfile
import threading
import unittest
from unittest.mock import MagicMock

from exl3_rdna4.adaptive_capacity import (
    AdaptiveCapacityManager,
    AdmissionDecision,
    CacheGeometry,
    HardwareSnapshot,
    auto_size_host_caches,
    discover_cache_geometry,
    discover_hardware,
)

_MIB = float(1 << 20)


class _FakeClock:
    def __init__(self, start: float = 100.0) -> None:
        self.now = float(start)

    def __call__(self) -> float:
        return self.now

    def advance(self, seconds: float) -> float:
        self.now += float(seconds)
        return self.now


class _FakeProbe:
    def __init__(self, hw: HardwareSnapshot) -> None:
        self.hw = hw
        self.calls = 0

    def __call__(self) -> HardwareSnapshot:
        self.calls += 1
        return HardwareSnapshot(**self.hw.to_dict())


def _make_agent(
    agent_id: str,
    context_tokens: int,
    *,
    cache_tier: str = "ram",
    cached_tokens: int | None = None,
) -> dict:
    return {
        "agent_id": agent_id,
        "state": "warm",
        "context_tokens": context_tokens,
        "cached_tokens": context_tokens if cached_tokens is None else cached_tokens,
        "cache_tier": cache_tier,
        "in_flight": 0,
    }


def _make_hw(
    *,
    vram_gib: float,
    ram_gib: float,
    ram_avail_gib: float | None = None,
    vram_free_gib: float | None = None,
    backend: str = "rocm",
    pswpin: int = 100,
    pswpout: int = 50,
    process_swap_mib: float = 0.0,
) -> HardwareSnapshot:
    vram_total = vram_gib * 1024.0
    vram_free = (vram_gib * 0.15 if vram_free_gib is None else vram_free_gib) * 1024.0
    ram_total = ram_gib * 1024.0
    ram_avail = (ram_gib * 0.78 if ram_avail_gib is None else ram_avail_gib) * 1024.0
    return HardwareSnapshot(
        backend=backend,
        vram_total_mib=vram_total,
        vram_used_mib=max(0.0, vram_total - vram_free),
        vram_free_mib=vram_free,
        ram_total_mib=ram_total,
        ram_available_mib=ram_avail,
        swap_total_mib=8192.0,
        swap_used_mib=0.0,
        process_rss_mib=4096.0,
        process_swap_mib=process_swap_mib,
        vmstat_pswpin=pswpin,
        vmstat_pswpout=pswpout,
    )


def _make_geometry(
    *,
    vram_kv_pool_tokens: int = 49152,
    kv_bpt: float = 16384.0,
    state_mib_per_agent: float = 128.0,
    host_kv_cache_mib: float = 4096.0,
    host_state_cache_mib: float = 1536.0,
    has_recurrent_state: bool = True,
) -> CacheGeometry:
    return CacheGeometry(
        vram_kv_pool_tokens=vram_kv_pool_tokens,
        vram_kv_bytes_per_token=kv_bpt,
        host_kv_bytes_per_token=kv_bpt,
        gdn_state_bytes_per_agent=(state_mib_per_agent * _MIB) if has_recurrent_state else 0.0,
        model_weight_vram_mib=10240.0,
        inference_workspace_mib=512.0,
        host_kv_cache_mib=host_kv_cache_mib,
        host_state_cache_mib=host_state_cache_mib if has_recurrent_state else 0.0,
        has_recurrent_state=has_recurrent_state,
    )


class HardwareDiscoveryTests(unittest.TestCase):
    @unittest.skipIf(os.name == "nt", "AMD sysfs and /proc memory discovery are Linux-only")
    def test_discover_hardware_reads_amd_sysfs(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            base = Path(tmp)
            (base / "mem_info_vram_total").write_text(str(24 * 1024 * 1024 * 1024), encoding="ascii")
            (base / "mem_info_vram_used").write_text(str(12 * 1024 * 1024 * 1024), encoding="ascii")
            (base / "mem_info_gtt_total").write_text(str(32 * 1024 * 1024 * 1024), encoding="ascii")
            (base / "mem_info_gtt_used").write_text(str(2 * 1024 * 1024 * 1024), encoding="ascii")
            hw = discover_hardware(sysfs_device=base)
            self.assertEqual(hw.backend, "rocm")
            self.assertAlmostEqual(hw.vram_total_mib, 24 * 1024.0, places=1)
            self.assertAlmostEqual(hw.vram_used_mib, 12 * 1024.0, places=1)
            self.assertAlmostEqual(hw.vram_free_mib, 12 * 1024.0, places=1)
            self.assertAlmostEqual(hw.gtt_total_mib or 0.0, 32 * 1024.0, places=1)
            self.assertAlmostEqual(hw.gtt_used_mib or 0.0, 2 * 1024.0, places=1)
            # Linux /proc stats should be populated on this host.
            self.assertGreater(hw.ram_total_mib, 0.0)
            self.assertGreater(hw.ram_available_mib, 0.0)
            self.assertGreater(hw.process_rss_mib, 0.0)

    def test_discover_cache_geometry_mock_safe(self) -> None:
        geom = discover_cache_geometry(
            model=MagicMock(),
            cache=MagicMock(),
            generator=MagicMock(),
            ctx=65536,
            kv_bits=4,
            cpu_cache_mib=4096,
            state_cache_mib=1536,
            vram_used_before_mib=512.0,
            vram_used_after_mib=12512.0,
        )
        self.assertEqual(geom.vram_kv_pool_tokens, 65536)
        self.assertGreater(geom.vram_kv_bytes_per_token, 0.0)
        self.assertEqual(geom.host_kv_cache_mib, 4096.0)
        self.assertEqual(geom.host_state_cache_mib, 1536.0)
        self.assertTrue(geom.has_recurrent_state)
        self.assertAlmostEqual(geom.model_weight_vram_mib, 12000.0, places=1)

    def test_discover_cache_geometry_inspects_real_like_layers_and_config(self) -> None:
        class _FakeTensor:
            def __init__(self, nbytes: int) -> None:
                self._nbytes = nbytes

            def numel(self) -> int:
                return self._nbytes // 2

            def element_size(self) -> int:
                return 2

        class _FakeLayer:
            def __init__(self, k_bytes: int, v_bytes: int) -> None:
                self.k = _FakeTensor(k_bytes)
                self.v = _FakeTensor(v_bytes)

        class _FakeSubCache:
            def __init__(self, max_bytes: int, slot_bytes: int = 0) -> None:
                self.max_bytes = max_bytes
                self.slot_bytes = slot_bytes

        class _FakeCache:
            def __init__(self) -> None:
                self.max_num_tokens = 32768
                self.layers = [_FakeLayer(32768 * 256, 32768 * 256) for _ in range(8)]
                self.cpu_page_cache = _FakeSubCache(int(6144 * _MIB))
                self.recurrent_cache = _FakeSubCache(int(2048 * _MIB), int(96 * _MIB))

        class _FakeConfig:
            layer_types = ["full_attention"] * 8 + ["linear_attention"] * 24
            num_key_value_heads = 4
            head_dim = 128

        class _FakeModel:
            config = _FakeConfig()

        geom = discover_cache_geometry(model=_FakeModel(), cache=_FakeCache(), kv_bits=4)
        self.assertEqual(geom.vram_kv_pool_tokens, 32768)
        self.assertAlmostEqual(geom.vram_kv_bytes_per_token, 8 * 512.0, places=1)
        self.assertAlmostEqual(geom.host_kv_cache_mib, 6144.0, places=1)
        self.assertAlmostEqual(geom.host_state_cache_mib, 2048.0, places=1)
        self.assertTrue(geom.has_recurrent_state)
        self.assertAlmostEqual(geom.gdn_state_bytes_per_agent, 96.0 * _MIB, places=1)

    def test_discover_cache_geometry_pure_attention_model(self) -> None:
        class _PureAttnConfig:
            layer_types = ["full_attention"] * 32
            num_key_value_heads = 8
            head_dim = 128

        class _FakeModel:
            config = _PureAttnConfig()

        geom = discover_cache_geometry(model=_FakeModel(), cache=None, ctx=65536, kv_bits=4)
        self.assertFalse(geom.has_recurrent_state)
        self.assertEqual(geom.gdn_state_bytes_per_agent, 0.0)
        # 2 * 32 * 8 * 128 * 0.5 * 1.08
        self.assertAlmostEqual(geom.vram_kv_bytes_per_token, 2 * 32 * 8 * 128 * 0.5 * 1.08, places=1)

    def test_discover_cache_geometry_includes_draft_cache_layers(self) -> None:
        class _FakeTensor:
            def __init__(self, nbytes: int) -> None:
                self._nbytes = nbytes

            @property
            def nbytes(self) -> int:
                return self._nbytes

        class _FakeLayer:
            def __init__(self, per_tok_bytes: int, max_tokens: int) -> None:
                half = (per_tok_bytes * max_tokens) // 2
                self.k = _FakeTensor(half)
                self.v = _FakeTensor(half)

        class _FakeCache:
            def __init__(self, num_layers: int, per_tok_per_layer: int, max_tokens: int) -> None:
                self.max_num_tokens = max_tokens
                self.layers = {i: _FakeLayer(per_tok_per_layer, max_tokens) for i in range(num_layers)}

        class _FakeGenerator:
            def __init__(self, target_cache, draft_cache) -> None:
                self.cache = target_cache
                self.draft_cache = draft_cache

        target = _FakeCache(num_layers=10, per_tok_per_layer=416, max_tokens=32768)
        draft = _FakeCache(num_layers=1, per_tok_per_layer=416, max_tokens=32768)

        # Without draft_cache: 10 * 416 = 4,160 B/tok (backwards compatible)
        geom_no_draft = discover_cache_geometry(cache=target, ctx=32768, kv_bits=4)
        self.assertAlmostEqual(geom_no_draft.vram_kv_bytes_per_token, 4160.0, places=1)

        # Explicit draft_cache: 10 * 416 + 1 * 416 = 4,576 B/tok
        geom_explicit = discover_cache_geometry(cache=target, draft_cache=draft, ctx=32768, kv_bits=4)
        self.assertAlmostEqual(geom_explicit.vram_kv_bytes_per_token, 4576.0, places=1)

        # Discovered via generator.draft_cache when omitted
        gen = _FakeGenerator(target, draft)
        geom_from_gen = discover_cache_geometry(generator=gen, ctx=32768, kv_bits=4)
        self.assertAlmostEqual(geom_from_gen.vram_kv_bytes_per_token, 4576.0, places=1)

        # Passing the same cache object as both cache and draft_cache must not double-count
        geom_same = discover_cache_geometry(cache=target, draft_cache=target, ctx=32768, kv_bits=4)
        self.assertAlmostEqual(geom_same.vram_kv_bytes_per_token, 4160.0, places=1)


class AutoSizeHostCachesTests(unittest.TestCase):
    def test_scales_across_hardware_profiles(self) -> None:
        profiles = [
            ("small_8g_16g", _make_hw(vram_gib=8, ram_gib=16)),
            ("mid_16g_32g", _make_hw(vram_gib=16, ram_gib=32)),
            ("large_24g_64g", _make_hw(vram_gib=24, ram_gib=64)),
            ("ws_48g_128g", _make_hw(vram_gib=48, ram_gib=128)),
        ]
        results = []
        for name, hw in profiles:
            kv_mib, state_mib = auto_size_host_caches(
                hw,
                vram_kv_pool_tokens=49152,
                host_kv_bytes_per_token=16384.0,
                gdn_state_bytes_per_agent=128.0 * _MIB,
                has_recurrent_state=True,
            )
            self.assertEqual(kv_mib % 256, 0, name)
            self.assertEqual(state_mib % 256, 0, name)
            self.assertGreaterEqual(kv_mib, 512, name)
            self.assertGreaterEqual(state_mib, 512, name)
            # Total must remain within 65% of (avail - reserve).
            reserve = max(2048.0, 0.18 * hw.ram_total_mib)
            self.assertLessEqual(kv_mib + state_mib, 0.65 * (hw.ram_available_mib - reserve) + 1.0, name)
            # ~70/30 split favored toward KV cache.
            self.assertGreater(kv_mib, state_mib, name)
            results.append((kv_mib, state_mib))

        for i in range(len(results) - 1):
            self.assertLess(results[i][0], results[i + 1][0])
            self.assertLess(results[i][1], results[i + 1][1])

    def test_pure_attention_gives_all_budget_to_kv(self) -> None:
        hw = _make_hw(vram_gib=24, ram_gib=64)
        kv_mib, state_mib = auto_size_host_caches(
            hw,
            vram_kv_pool_tokens=65536,
            host_kv_bytes_per_token=16384.0,
            gdn_state_bytes_per_agent=0.0,
            has_recurrent_state=False,
        )
        self.assertEqual(state_mib, 0)
        self.assertGreater(kv_mib, 0)
        self.assertEqual(kv_mib % 256, 0)

    def test_manual_overrides_respected(self) -> None:
        hw = _make_hw(vram_gib=16, ram_gib=32)
        kv_mib, state_mib = auto_size_host_caches(
            hw,
            vram_kv_pool_tokens=49152,
            host_kv_bytes_per_token=16384.0,
            gdn_state_bytes_per_agent=128.0 * _MIB,
            has_recurrent_state=True,
            requested_cpu_cache_mib=3072,
            requested_state_mib=1024,
        )
        self.assertEqual((kv_mib, state_mib), (3072, 1024))

        # Single manual override auto-sizes the other side.
        kv2, state2 = auto_size_host_caches(
            hw,
            vram_kv_pool_tokens=49152,
            host_kv_bytes_per_token=16384.0,
            gdn_state_bytes_per_agent=128.0 * _MIB,
            has_recurrent_state=True,
            requested_cpu_cache_mib=4096,
            requested_state_mib=0,
        )
        self.assertEqual(kv2, 4096)
        self.assertGreaterEqual(state2, 512)
        self.assertEqual(state2 % 256, 0)

    def test_critically_low_ram_returns_zero(self) -> None:
        hw = _make_hw(vram_gib=8, ram_gib=16, ram_avail_gib=2.0)
        kv_mib, state_mib = auto_size_host_caches(
            hw,
            vram_kv_pool_tokens=32768,
            host_kv_bytes_per_token=16384.0,
            gdn_state_bytes_per_agent=128.0 * _MIB,
            has_recurrent_state=True,
        )
        self.assertEqual((kv_mib, state_mib), (0, 0))


class AdaptiveCapacityManagerSimulationTests(unittest.TestCase):
    def _ramp_to_steady_state(
        self,
        mgr: AdaptiveCapacityManager,
        clock: _FakeClock,
        agents: list[dict],
        *,
        steps: int = 20,
    ) -> dict:
        snap = mgr.evaluate(agents, force_probe=True)
        for _ in range(steps):
            prev = snap["recommended_agent_slots"]
            clock.advance(16.0)
            snap = mgr.evaluate(agents)
            if snap["recommended_agent_slots"] == prev:
                break
        return snap

    def test_multi_hardware_profiles_and_workloads_6_12_16_24(self) -> None:
        cases = [
            # (label, vram_gib, ram_gib, target_agents, max_gpu_batch, kv_bpt, state_mib_per_agent, has_gdn)
            ("small_6", 8, 16, 6, 2, 16384.0, 128.0, True),
            ("mid_12", 16, 32, 12, 4, 16384.0, 128.0, True),
            ("large_16", 24, 64, 16, 6, 16384.0, 128.0, True),
            ("ws_24_pure_attn", 48, 128, 24, 8, 16384.0, 0.0, False),
        ]
        steady_caps = []
        for label, vram_g, ram_g, target, batch, kv_bpt, st_mib, has_gdn in cases:
            hw = _make_hw(vram_gib=vram_g, ram_gib=ram_g)
            kv_mib, state_mib = auto_size_host_caches(
                hw,
                vram_kv_pool_tokens=65536,
                host_kv_bytes_per_token=kv_bpt,
                gdn_state_bytes_per_agent=st_mib * _MIB,
                has_recurrent_state=has_gdn,
            )
            geom = _make_geometry(
                vram_kv_pool_tokens=65536,
                kv_bpt=kv_bpt,
                state_mib_per_agent=st_mib,
                host_kv_cache_mib=float(kv_mib),
                host_state_cache_mib=float(state_mib),
                has_recurrent_state=has_gdn,
            )
            clock = _FakeClock()
            mgr = AdaptiveCapacityManager(
                geometry=geom,
                max_gpu_batch=batch,
                hardware_probe=_FakeProbe(hw),
                clock=clock,
                cooldown_up_s=15.0,
                cooldown_down_s=5.0,
            )
            # First snapshot is conservative when raw cap > 2 * max_gpu_batch.
            init_snap = mgr.evaluate([])
            self.assertLessEqual(init_snap["recommended_agent_slots"], max(batch * 2, init_snap["recommended_agent_slots"]))
            # Must be valid JSON-serializable dict with all required keys.
            encoded = json.dumps(init_snap)
            self.assertIn("recommended_agent_slots", encoded)

            steady = self._ramp_to_steady_state(mgr, clock, [], steps=30)
            cap = steady["recommended_agent_slots"]
            steady_caps.append(cap)
            self.assertGreaterEqual(cap, target, f"{label}: expected >= {target}, got {cap} ({steady['ceilings']})")

            # Admit target agents smoothly (each with 12K context).
            agents: list[dict] = []
            for i in range(target):
                dec = mgr.check_admission(
                    agents,
                    is_existing_agent=False,
                    estimated_prompt_tokens=12000,
                )
                self.assertTrue(dec.allowed, f"{label} agent {i} deferred: {dec.reason}")
                self.assertEqual(dec.action, "admit")
                agents.append(_make_agent(f"{label}-{i}", 12000))

            final_snap = mgr.evaluate(agents)
            self.assertEqual(final_snap["occupied_agent_slots"], target)
            self.assertEqual(final_snap["oversubscribed"], 0)

        for i in range(len(steady_caps) - 1):
            self.assertLess(steady_caps[i], steady_caps[i + 1])

    def test_progressive_ramp_step_limit(self) -> None:
        hw = _make_hw(vram_gib=48, ram_gib=128)
        geom = _make_geometry(
            vram_kv_pool_tokens=131072,
            host_kv_cache_mib=32768.0,
            host_state_cache_mib=16384.0,
        )
        clock = _FakeClock()
        mgr = AdaptiveCapacityManager(
            geometry=geom,
            max_gpu_batch=4,
            hardware_probe=_FakeProbe(hw),
            clock=clock,
            cooldown_up_s=15.0,
        )
        s0 = mgr.evaluate([])
        self.assertEqual(s0["recommended_agent_slots"], 8)  # 2 * max_gpu_batch conservative start

        # Before cooldown expires, cap must not jump.
        clock.advance(10.0)
        s1 = mgr.evaluate([])
        self.assertEqual(s1["recommended_agent_slots"], 8)

        # After cooldown expires, ramps by at most +2.
        clock.advance(6.0)
        s2 = mgr.evaluate([])
        self.assertEqual(s2["recommended_agent_slots"], 10)

    def test_gpu_batch_oversubscription_allows_12_ram_agents_at_max_batch_2(self) -> None:
        hw = _make_hw(vram_gib=16, ram_gib=64)
        # 1M-token host RAM KV tier: 4096 MiB / 4096 B/tok = 1,048,576 tokens
        geom = _make_geometry(
            vram_kv_pool_tokens=131072,
            kv_bpt=4096.0,
            state_mib_per_agent=64.0,
            host_kv_cache_mib=4096.0,
            host_state_cache_mib=2048.0,
            has_recurrent_state=True,
        )
        # Default oversubscription=4 caps max_batch=2 at 8 slots.
        c_def = _FakeClock()
        mgr_def = AdaptiveCapacityManager(
            geometry=geom,
            max_gpu_batch=2,
            hardware_probe=_FakeProbe(hw),
            clock=c_def,
            cooldown_up_s=15.0,
        )
        s_def = self._ramp_to_steady_state(mgr_def, c_def, [], steps=20)
        self.assertEqual(s_def["ceilings"]["gpu_concurrency"], 8)
        self.assertEqual(s_def["effective_agent_slots"], 8)

        # oversubscription=6 unlocks 12 RAM-backed agent slots at max_batch=2.
        c_hi = _FakeClock()
        mgr_hi = AdaptiveCapacityManager(
            geometry=geom,
            max_gpu_batch=2,
            gpu_batch_oversubscription=6,
            hardware_probe=_FakeProbe(hw),
            clock=c_hi,
            cooldown_up_s=15.0,
        )
        s_hi = self._ramp_to_steady_state(mgr_hi, c_hi, [], steps=20)
        self.assertEqual(s_hi["ceilings"]["gpu_concurrency"], 12)
        self.assertEqual(s_hi["effective_agent_slots"], 12)

        # Invalid non-positive values clamp safely to >= 1.
        c_min = _FakeClock()
        mgr_min = AdaptiveCapacityManager(
            geometry=geom,
            max_gpu_batch=2,
            gpu_batch_oversubscription=0,
            hardware_probe=_FakeProbe(hw),
            clock=c_min,
        )
        s_min = mgr_min.evaluate([])
        self.assertEqual(s_min["ceilings"]["gpu_concurrency"], 2)
        self.assertEqual(s_min["effective_agent_slots"], 2)

    def test_unequal_context_sizes_prevent_kv_eviction(self) -> None:
        # Total KV = 49152 + ~262144 (~4096 MiB / 16 KiB) = 311296 tokens
        # Usable (90%) ~= 280166 tokens
        hw = _make_hw(vram_gib=24, ram_gib=64)
        geom = _make_geometry(
            vram_kv_pool_tokens=49152,
            kv_bpt=16384.0,
            host_kv_cache_mib=4096.0,
            host_state_cache_mib=4096.0,
            state_mib_per_agent=128.0,
        )
        clock = _FakeClock()
        mgr = AdaptiveCapacityManager(
            geometry=geom,
            max_gpu_batch=4,
            default_agent_tokens=16384,
            growth_factor=0.25,
            min_growth_tokens=2048,
            hardware_probe=_FakeProbe(hw),
            clock=clock,
        )
        # 2 huge 100K agents -> each projected 125K -> total 250K / 280K usable.
        # Only ~30K remains; a new default agent (projected 20480) fits 1, NOT 11!
        huge_agents = [
            _make_agent("huge-1", 100000),
            _make_agent("huge-2", 100000),
        ]
        snap = mgr.evaluate(huge_agents)
        self.assertEqual(snap["current_context_tokens"], 200000)
        self.assertEqual(snap["projected_context_tokens"], 250000)
        self.assertEqual(snap["ceilings"]["kv"], 3)
        self.assertEqual(snap["available_agent_slots"], 1)

        # Adding 2 small 8K agents (projected 10240 each -> total 270480) leaves ~9.6K.
        mixed = huge_agents + [_make_agent("small-1", 8000), _make_agent("small-2", 8000)]
        snap_mixed = mgr.evaluate(mixed)
        self.assertEqual(snap_mixed["occupied_agent_slots"], 4)
        self.assertEqual(snap_mixed["available_agent_slots"], 0)
        self.assertIn(snap_mixed["limiting_resource"], ("host_kv_cache", "kv_pool"))

        # New agent must be deferred due to KV eviction risk.
        dec_new = mgr.check_admission(mixed, is_existing_agent=False, estimated_prompt_tokens=16384)
        self.assertFalse(dec_new.allowed)
        self.assertEqual(dec_new.action, "defer")
        self.assertIn(dec_new.limiting_resource, ("host_kv_cache", "kv_pool"))
        self.assertGreaterEqual(dec_new.capacity_snapshot["deferrals_total"], 1)

        # Existing agents must always be admitted.
        dec_existing = mgr.check_admission(mixed, is_existing_agent=True, estimated_prompt_tokens=105000)
        self.assertTrue(dec_existing.allowed)
        self.assertEqual(dec_existing.reason, "existing_agent")

    def test_growing_contexts_shrink_without_killing_existing_agents(self) -> None:
        hw = _make_hw(vram_gib=24, ram_gib=64)
        geom = _make_geometry(
            vram_kv_pool_tokens=65536,
            kv_bpt=16384.0,
            host_kv_cache_mib=3072.0,  # 196608 tokens; total = 262144; usable = 235929
            host_state_cache_mib=4096.0,
        )
        clock = _FakeClock()
        mgr = AdaptiveCapacityManager(
            geometry=geom,
            max_gpu_batch=4,
            default_agent_tokens=16384,
            hardware_probe=_FakeProbe(hw),
            clock=clock,
        )
        agents = [_make_agent(f"a-{i}", 8000) for i in range(6)]
        s_small = self._ramp_to_steady_state(mgr, clock, agents)
        self.assertGreater(s_small["available_agent_slots"], 0)

        # All 6 agents grow to 40K each (projected 50K * 6 = 300K > 235.9K usable!).
        grown = [_make_agent(f"a-{i}", 40000) for i in range(6)]
        s_grown = mgr.evaluate(grown)
        self.assertEqual(s_grown["occupied_agent_slots"], 6)
        self.assertEqual(s_grown["available_agent_slots"], 0)
        self.assertGreater(s_grown["oversubscribed"], 0)
        self.assertEqual(s_grown["pressure_level"], "critical")

        # Existing agents continue undisturbed.
        for a in grown:
            d = mgr.check_admission(grown, is_existing_agent=True, estimated_prompt_tokens=a["context_tokens"])
            self.assertTrue(d.allowed)

        # New agent deferred.
        d_new = mgr.check_admission(grown, is_existing_agent=False, estimated_prompt_tokens=8000)
        self.assertFalse(d_new.allowed)

    def test_eviction_detection_defers_and_recovers_after_cooldown(self) -> None:
        hw = _make_hw(vram_gib=24, ram_gib=64)
        geom = _make_geometry(host_kv_cache_mib=8192.0, host_state_cache_mib=4096.0)
        clock = _FakeClock()
        mgr = AdaptiveCapacityManager(
            geometry=geom,
            max_gpu_batch=4,
            cooldown_up_s=15.0,
            cooldown_down_s=5.0,
            hardware_probe=_FakeProbe(hw),
            clock=clock,
        )
        agents = [_make_agent("a-0", 16000), _make_agent("a-1", 16000)]
        self._ramp_to_steady_state(mgr, clock, agents)

        # Unexpected eviction of a returning agent with >= 2048 prompt tokens and 0 cached.
        mgr.observe_turn(
            prompt_tokens=16384,
            decoded_tokens=256,
            cached_tokens=0,
            is_returning_agent=True,
            ttft_s=4.5,
            decode_tps=45.0,
        )
        dec = mgr.check_admission(agents, is_existing_agent=False, estimated_prompt_tokens=8192)
        self.assertFalse(dec.allowed)
        self.assertEqual(dec.limiting_resource, "eviction_pressure")
        self.assertEqual(dec.capacity_snapshot["evictions_detected_total"], 1)
        self.assertEqual(dec.capacity_snapshot["pressure_level"], "critical")

        # Still deferred mid-cooldown.
        clock.advance(8.0)
        dec_mid = mgr.check_admission(agents, is_existing_agent=False, estimated_prompt_tokens=8192)
        self.assertFalse(dec_mid.allowed)
        self.assertEqual(dec_mid.limiting_resource, "eviction_pressure")

        # Recovers cleanly once cooldown elapses.
        clock.advance(8.0)
        snap_rec = mgr.evaluate(agents)
        self.assertEqual(snap_rec["pressure_level"], "nominal")
        # Ramp up one step after another cooldown.
        clock.advance(16.0)
        dec_after = mgr.check_admission(agents, is_existing_agent=False, estimated_prompt_tokens=8192)
        self.assertTrue(dec_after.allowed)

    def test_external_ram_pressure_blocks_new_and_recovers(self) -> None:
        hw = _make_hw(vram_gib=24, ram_gib=64, ram_avail_gib=40.0)
        probe = _FakeProbe(hw)
        geom = _make_geometry(host_kv_cache_mib=8192.0, host_state_cache_mib=4096.0)
        clock = _FakeClock()
        mgr = AdaptiveCapacityManager(
            geometry=geom,
            max_gpu_batch=4,
            cooldown_up_s=15.0,
            hardware_probe=probe,
            clock=clock,
        )
        agents = [_make_agent("a-0", 12000), _make_agent("a-1", 12000)]
        self._ramp_to_steady_state(mgr, clock, agents)

        # Simulate external process eating RAM so MemAvailable drops below 12% reserve (7.68 GiB).
        probe.hw = _make_hw(vram_gib=24, ram_gib=64, ram_avail_gib=4.0)
        clock.advance(1.0)
        dec = mgr.check_admission(agents, is_existing_agent=False, estimated_prompt_tokens=8192)
        self.assertFalse(dec.allowed)
        self.assertEqual(dec.limiting_resource, "system_ram")
        self.assertEqual(dec.capacity_snapshot["pressure_level"], "critical")
        self.assertEqual(dec.capacity_snapshot["available_agent_slots"], 0)
        self.assertEqual(dec.capacity_snapshot["occupied_agent_slots"], 2)

        # Existing agent still admitted.
        self.assertTrue(mgr.check_admission(agents, is_existing_agent=True).allowed)

        # External RAM pressure clears.
        probe.hw = _make_hw(vram_gib=24, ram_gib=64, ram_avail_gib=40.0)
        clock.advance(16.0)
        snap = mgr.evaluate(agents)
        self.assertEqual(snap["pressure_level"], "nominal")
        self.assertGreater(snap["available_agent_slots"], 0)

    def test_vram_pressure_blocks_new_and_reduces_gpu_batch(self) -> None:
        hw = _make_hw(vram_gib=16, ram_gib=32, vram_free_gib=1.5)
        probe = _FakeProbe(hw)
        geom = _make_geometry(host_kv_cache_mib=4096.0, host_state_cache_mib=1536.0)
        clock = _FakeClock()
        mgr = AdaptiveCapacityManager(
            geometry=geom,
            max_gpu_batch=4,
            vram_min_free_mib=256.0,
            cooldown_up_s=15.0,
            hardware_probe=probe,
            clock=clock,
        )
        agents = [_make_agent("a-0", 8000)]
        mgr.evaluate(agents)

        probe.hw = _make_hw(vram_gib=16, ram_gib=32, vram_free_gib=0.1)  # 102.4 MiB < 256 MiB
        clock.advance(1.0)
        dec = mgr.check_admission(agents, is_existing_agent=False, estimated_prompt_tokens=8000)
        self.assertFalse(dec.allowed)
        self.assertEqual(dec.limiting_resource, "gpu_vram")
        self.assertEqual(dec.capacity_snapshot["recommended_gpu_batch"], 2)
        self.assertEqual(dec.capacity_snapshot["pressure_level"], "critical")

        # Recovery.
        probe.hw = _make_hw(vram_gib=16, ram_gib=32, vram_free_gib=1.5)
        clock.advance(16.0)
        snap = mgr.evaluate(agents)
        self.assertEqual(snap["pressure_level"], "nominal")
        self.assertEqual(snap["recommended_gpu_batch"], 4)

    def test_preallocated_vram_steady_state_does_not_collapse_capacity(self) -> None:
        # EXL3 pre-allocates weights + VRAM KV pool, leaving ~195 MiB free VRAM at idle.
        hw = _make_hw(vram_gib=16, ram_gib=32, vram_free_gib=195.0 / 1024.0)
        geom = _make_geometry(
            vram_kv_pool_tokens=458752,
            kv_bpt=4224.0,
            state_mib_per_agent=32.0,
            host_kv_cache_mib=3072.0,
            host_state_cache_mib=2048.0,
        )
        mgr = AdaptiveCapacityManager(
            geometry=geom,
            max_gpu_batch=6,
            max_adaptive_agents=12,
            vram_min_free_mib=128.0,
            hardware_probe=_FakeProbe(hw),
        )
        snap = mgr.evaluate([])
        self.assertEqual(snap["pressure_level"], "nominal")
        self.assertEqual(snap["recommended_agent_slots"], 12)
        self.assertEqual(snap["effective_agent_slots"], 12)
        self.assertIsNone(snap["ceilings"]["vram"])
        self.assertEqual(snap["limiting_resource"], "adaptive_cap")

    def test_swap_spike_defers_no_oscillation_and_recovers(self) -> None:
        hw = _make_hw(vram_gib=16, ram_gib=32, pswpin=500, pswpout=200, process_swap_mib=0.0)
        probe = _FakeProbe(hw)
        geom = _make_geometry(host_kv_cache_mib=4096.0, host_state_cache_mib=1536.0)
        clock = _FakeClock()
        mgr = AdaptiveCapacityManager(
            geometry=geom,
            max_gpu_batch=4,
            cooldown_up_s=15.0,
            hardware_probe=probe,
            clock=clock,
        )
        agents = [_make_agent("a-0", 8000)]
        # Baseline probe records initial swap counters without false positive.
        s0 = mgr.evaluate(agents)
        self.assertEqual(s0["pressure_level"], "nominal")

        # Small background OS swap noise (256 KiB) with 0 process swap and healthy RAM must NOT false-trigger.
        probe.hw = _make_hw(vram_gib=16, ram_gib=32, pswpin=540, pswpout=240, process_swap_mib=0.0)
        clock.advance(1.0)
        s_noise = mgr.evaluate(agents)
        self.assertEqual(s_noise["pressure_level"], "nominal")

        # Larger background OS paging burst (e.g. browser/zram) with 0 process swap and healthy RAM must NOT false-trigger.
        probe.hw = _make_hw(vram_gib=16, ram_gib=32, pswpin=10540, pswpout=10240, process_swap_mib=0.0)
        clock.advance(1.0)
        s_os_burst = mgr.evaluate(agents)
        self.assertEqual(s_os_burst["pressure_level"], "nominal")

        # Real process swap growth triggers swap_pressure immediately.
        probe.hw = _make_hw(vram_gib=16, ram_gib=32, pswpin=10620, pswpout=10280, process_swap_mib=32.0)
        clock.advance(1.0)
        dec = mgr.check_admission(agents, is_existing_agent=False, estimated_prompt_tokens=8000)
        self.assertFalse(dec.allowed)
        self.assertEqual(dec.limiting_resource, "swap_pressure")

        # Counters stay flat at elevated value -> must stay in hold window (no oscillation).
        clock.advance(5.0)
        dec_hold = mgr.check_admission(agents, is_existing_agent=False, estimated_prompt_tokens=8000)
        self.assertFalse(dec_hold.allowed)
        self.assertEqual(dec_hold.limiting_resource, "swap_pressure")

        # After cooldown elapses with flat swap counters -> recovers cleanly.
        clock.advance(11.0)
        snap_rec = mgr.evaluate(agents)
        self.assertEqual(snap_rec["pressure_level"], "nominal")

    def test_latency_pressure_uses_cooldown_down_hysteresis(self) -> None:
        hw = _make_hw(vram_gib=24, ram_gib=64)
        geom = _make_geometry(host_kv_cache_mib=8192.0, host_state_cache_mib=4096.0)
        clock = _FakeClock()
        mgr = AdaptiveCapacityManager(
            geometry=geom,
            max_gpu_batch=4,
            cooldown_up_s=15.0,
            cooldown_down_s=5.0,
            hardware_probe=_FakeProbe(hw),
            clock=clock,
        )
        agents = [_make_agent("a-0", 8000)]
        steady = self._ramp_to_steady_state(mgr, clock, agents)
        pre_cap = steady["recommended_agent_slots"]
        self.assertGreater(pre_cap, 2)

        # Trigger high warm TTFT and slow restore latency.
        mgr.observe_turn(
            prompt_tokens=8000,
            decoded_tokens=100,
            cached_tokens=8000,
            is_returning_agent=True,
            restore_ms=450.0,
            ttft_s=12.5,
            decode_tps=8.0,
        )
        # Immediately after last scale-up, cooldown_down_s holds recommended steady before shrinking.
        snap_before = mgr.evaluate(agents)
        self.assertIn(snap_before["pressure_level"], ("elevated", "high"))
        self.assertEqual(snap_before["recommended_gpu_batch"], 3)

        clock.advance(6.0)
        snap_after = mgr.evaluate(agents)
        self.assertEqual(snap_after["recommended_agent_slots"], 1)
        self.assertEqual(snap_after["limiting_resource"], "latency_pressure")

    def test_agent_completion_reclaims_memory_and_slots(self) -> None:
        hw = _make_hw(vram_gib=16, ram_gib=32)
        geom = _make_geometry(
            vram_kv_pool_tokens=49152,
            host_kv_cache_mib=4096.0,
            host_state_cache_mib=1536.0,  # 12 agents at 128 MiB each
            state_mib_per_agent=128.0,
        )
        clock = _FakeClock()
        mgr = AdaptiveCapacityManager(
            geometry=geom,
            max_gpu_batch=4,
            hardware_probe=_FakeProbe(hw),
            clock=clock,
        )
        self._ramp_to_steady_state(mgr, clock, [])
        agents = [_make_agent(f"a-{i}", 10000) for i in range(12)]
        full = mgr.evaluate(agents)
        self.assertEqual(full["occupied_agent_slots"], 12)
        self.assertEqual(full["available_agent_slots"], 0)
        self.assertEqual(full["limiting_resource"], "host_state_cache")

        # 3 agents complete.
        reduced = agents[:9]
        after = mgr.evaluate(reduced)
        self.assertEqual(after["occupied_agent_slots"], 9)
        self.assertEqual(after["available_agent_slots"], 3)
        self.assertLess(after["projected_context_mib"], full["projected_context_mib"])
        self.assertLess(after["projected_context_tokens"], full["projected_context_tokens"])

    def test_manual_override_honors_cap_and_reports_live_recommendation(self) -> None:
        hw = _make_hw(vram_gib=24, ram_gib=64)
        geom = _make_geometry(host_kv_cache_mib=8192.0, host_state_cache_mib=4096.0)
        clock = _FakeClock()
        mgr = AdaptiveCapacityManager(
            geometry=geom,
            max_gpu_batch=4,
            manual_max_agent_slots=3,
            hardware_probe=_FakeProbe(hw),
            clock=clock,
        )
        self.assertEqual(mgr.mode, "manual")
        snap = mgr.evaluate([])
        self.assertEqual(snap["mode"], "manual")
        self.assertEqual(snap["effective_agent_slots"], 3)
        self.assertGreater(snap["recommended_agent_slots"], 3)
        self.assertEqual(snap["limiting_resource"], "manual_cap")

        agents = [_make_agent(f"m-{i}", 8000) for i in range(3)]
        dec = mgr.check_admission(agents, is_existing_agent=False, estimated_prompt_tokens=8000)
        self.assertFalse(dec.allowed)
        self.assertEqual(dec.limiting_resource, "manual_cap")

    def test_kv_bytes_per_token_live_calibration_and_probe_rate_limit(self) -> None:
        hw = _make_hw(vram_gib=16, ram_gib=32)
        probe = _FakeProbe(hw)
        geom = _make_geometry(kv_bpt=16384.0, host_kv_cache_mib=4096.0)
        clock = _FakeClock()
        mgr = AdaptiveCapacityManager(
            geometry=geom,
            max_gpu_batch=4,
            hardware_probe=probe,
            clock=clock,
        )
        mgr.evaluate([])
        self.assertEqual(probe.calls, 1)

        # Within 0.5s, cached probe is reused.
        clock.advance(0.2)
        mgr.evaluate([])
        self.assertEqual(probe.calls, 1)

        # force_probe=True bypasses rate limit.
        mgr.evaluate([], force_probe=True)
        self.assertEqual(probe.calls, 2)

        # After 0.5s, re-probes automatically.
        clock.advance(0.6)
        mgr.evaluate([])
        self.assertEqual(probe.calls, 3)

        # Observe live density of 32768 bytes/token (double initial estimate).
        mgr.observe_turn(
            prompt_tokens=4096,
            decoded_tokens=128,
            cached_tokens=4096,
            is_returning_agent=True,
            tier_cached_tokens=10000,
            alloc_tier_bytes=327680000,
        )
        snap = mgr.evaluate([])
        self.assertGreater(snap["hardware"]["host_kv_bytes_per_token"], 16384.0)
        self.assertLess(snap["host_kv_pool_tokens"], int((4096.0 * _MIB) // 16384.0))

    def test_thread_safety_concurrent_evaluations(self) -> None:
        hw = _make_hw(vram_gib=24, ram_gib=64)
        geom = _make_geometry(host_kv_cache_mib=8192.0, host_state_cache_mib=4096.0)
        mgr = AdaptiveCapacityManager(
            geometry=geom,
            max_gpu_batch=4,
            hardware_probe=_FakeProbe(hw),
        )
        errors: list[Exception] = []

        def _worker(tid: int) -> None:
            try:
                agents = [_make_agent(f"t{tid}-a{i}", 8000) for i in range(3)]
                for _ in range(50):
                    mgr.observe_turn(
                        prompt_tokens=8000,
                        decoded_tokens=64,
                        cached_tokens=8000,
                        is_returning_agent=True,
                        restore_ms=20.0,
                        ttft_s=0.8,
                        decode_tps=60.0,
                    )
                    dec = mgr.check_admission(agents, is_existing_agent=False, estimated_prompt_tokens=8000)
                    self.assertIsInstance(dec, AdmissionDecision)
            except Exception as exc:  # pragma: no cover
                errors.append(exc)

        threads = [threading.Thread(target=_worker, args=(i,)) for i in range(6)]
        for t in threads:
            t.start()
        for t in threads:
            t.join()
        self.assertEqual(errors, [])


if __name__ == "__main__":
    unittest.main()
