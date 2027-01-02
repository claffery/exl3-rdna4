"""CPU-only unit tests for bucketed HIP Graph decode capture & replay engine."""
from __future__ import annotations

import os
import unittest
from unittest import mock

import exl3_rdna4
from exl3_rdna4.hip_graphs import (
    DEFAULT_BUCKETS,
    DEFAULT_MAX_GRAPHS,
    DEFAULT_WARMUP_STEPS,
    ENV_BUCKETS,
    ENV_ENABLE,
    ENV_MAX_GRAPHS,
    ENV_MOE_CPP_RESIDENCY,
    ENV_MOE_OFFLOAD,
    ENV_WARMUP,
    BucketKey,
    GraphEligibility,
    HIPGraphDecodeManager,
    ModelForwardHIPGraphHook,
    ModelGraphKey,
    StaticDecodeArena,
    attach_hip_graphs_to_model,
    check_decode_eligibility,
    hip_graph_decode_enabled,
    parse_bucket_sizes,
    parse_max_graphs,
    parse_warmup_steps,
    round_up_bucket,
)


class _FakeClock:
    def __init__(self, step_s: float = 0.001) -> None:
        self.t = 100.0
        self.step_s = step_s

    def __call__(self) -> float:
        cur = self.t
        self.t += self.step_s
        return cur


class _MockGraph:
    def __init__(self, fail_on_replay: bool = False) -> None:
        self.fn = None
        self.pool = None
        self.stream = None
        self.replay_calls = 0
        self.fail_on_replay = fail_on_replay

    def replay(self) -> None:
        if self.fail_on_replay:
            raise RuntimeError("simulated HIP graph replay failure")
        self.replay_calls += 1
        assert self.fn is not None
        self.fn()


class _MockBackend:
    def __init__(
        self,
        *,
        fail_capture_for_buckets: set[int] | None = None,
        fail_replay_for_buckets: set[int] | None = None,
        fail_capture_exc: Exception | None = None,
    ) -> None:
        self.pool_handles: list[object] = []
        self.streams: list[object] = []
        self.graphs: list[_MockGraph] = []
        self.capture_pools: list[object] = []
        self.fail_capture_for_buckets = set(fail_capture_for_buckets or ())
        self.fail_replay_for_buckets = set(fail_replay_for_buckets or ())
        self.fail_capture_exc = fail_capture_exc
        self._last_arena_rows = 0

    def create_pool_handle(self) -> object:
        handle = object()
        self.pool_handles.append(handle)
        return handle

    def create_stream(self) -> object:
        stream = object()
        self.streams.append(stream)
        return stream

    def create_graph(self) -> _MockGraph:
        g = _MockGraph(fail_on_replay=(self._last_arena_rows in self.fail_replay_for_buckets))
        self.graphs.append(g)
        return g

    def allocate_arena(
        self,
        bucket_rows: int,
        *,
        max_blocks: int,
        vocab_size: int,
        input_seq_len: int = 1,
        extra_shapes=None,
    ) -> StaticDecodeArena:
        self._last_arena_rows = bucket_rows
        return StaticDecodeArena(
            bucket_rows,
            max_blocks=max_blocks,
            vocab_size=vocab_size,
            input_seq_len=input_seq_len,
            extra_shapes=extra_shapes,
        )

    def capture(self, graph: _MockGraph, fn, *, pool=None, stream=None) -> None:
        if self._last_arena_rows in self.fail_capture_for_buckets:
            raise (self.fail_capture_exc or RuntimeError("simulated OOM during capture"))
        graph.fn = fn
        graph.pool = pool
        graph.stream = stream
        self.capture_pools.append(pool)

    def replay(self, graph: _MockGraph, *, stream=None) -> None:
        graph.replay()


def _make_inputs(r: int, *, base_tok: int = 10, bt_width: int = 2) -> dict:
    return {
        "input_ids": [base_tok + i for i in range(r)],
        "position_ids": [100 + i for i in range(r)],
        "cache_seqlens": [256 + i * 4 for i in range(r)],
        "block_table": [[i * 3 + j for j in range(bt_width)] for i in range(r)],
    }


def _dummy_graph_fn(arena: StaticDecodeArena) -> None:
    for i in range(arena.bucket_rows):
        val = float(arena.input_ids[i] + arena.position_ids[i] + arena.cache_seqlens[i] + arena.block_table[i][0])
        arena.logits[i] = [val, val + 1.0, val + 2.0, val + 3.0]


def _dummy_eager_fn(inputs: dict, *, marker: float = 0.0) -> list[list[float]]:
    out = []
    for i in range(len(inputs["input_ids"])):
        val = float(
            inputs["input_ids"][i]
            + inputs["position_ids"][i]
            + inputs["cache_seqlens"][i]
            + inputs["block_table"][i][0]
            + marker
        )
        out.append([val, val + 1.0, val + 2.0, val + 3.0])
    return out


class TestEnvAndBucketing(unittest.TestCase):
    def test_defaults_and_parsing(self):
        self.assertFalse(hip_graph_decode_enabled(env={}))
        self.assertTrue(hip_graph_decode_enabled(env={ENV_ENABLE: "1"}))
        self.assertTrue(hip_graph_decode_enabled(env={ENV_ENABLE: "true"}))
        self.assertEqual(parse_bucket_sizes(env={}), (1, 2, 4, 8, 12, 16))
        self.assertEqual(parse_bucket_sizes(env={ENV_BUCKETS: "8, 2, 4, 2, 16"}), (2, 4, 8, 16))
        self.assertEqual(parse_warmup_steps(env={}), DEFAULT_WARMUP_STEPS)
        self.assertEqual(parse_warmup_steps(env={ENV_WARMUP: "5"}), 5)
        with self.assertRaises(ValueError):
            parse_bucket_sizes("0,-1")
        with self.assertRaises(ValueError):
            parse_warmup_steps(-1)

    def test_bucket_rounding(self):
        cases = {
            0: None,
            -3: None,
            1: 1,
            2: 2,
            3: 4,
            4: 4,
            5: 8,
            6: 8,
            8: 8,
            9: 12,
            10: 12,
            12: 12,
            13: 16,
            16: 16,
            17: None,
            64: None,
        }
        for r, expected in cases.items():
            with self.subTest(num_rows=r):
                self.assertEqual(round_up_bucket(r, DEFAULT_BUCKETS), expected)

    def test_public_exports(self):
        self.assertIs(exl3_rdna4.HIPGraphDecodeManager, HIPGraphDecodeManager)
        self.assertIs(exl3_rdna4.GraphEligibility, GraphEligibility)
        self.assertIs(exl3_rdna4.check_decode_eligibility, check_decode_eligibility)


class TestEligibilityChecks(unittest.TestCase):
    def test_resident_default_eligible(self):
        res = check_decode_eligibility(num_rows=4, env={ENV_MOE_OFFLOAD: "0"})
        self.assertIsInstance(res, GraphEligibility)
        ok, reason = res
        self.assertTrue(ok)
        self.assertEqual(reason, "ok")

    def test_tp_rejected(self):
        ok, reason = check_decode_eligibility(num_rows=2, tp=True, env={ENV_MOE_OFFLOAD: "0"})
        self.assertFalse(ok)
        self.assertEqual(reason, "tp_not_supported")

    def test_prefill_rejected(self):
        ok, reason = check_decode_eligibility(num_rows=4, is_prefill=True, env={ENV_MOE_OFFLOAD: "0"})
        self.assertFalse(ok)
        self.assertEqual(reason, "prefill_step_excluded")

    def test_num_rows_bounds(self):
        ok, reason = check_decode_eligibility(num_rows=17, max_bucket=16, env={ENV_MOE_OFFLOAD: "0"})
        self.assertFalse(ok)
        self.assertIn("num_rows_exceeds_max_bucket", reason)

        ok, reason = check_decode_eligibility(num_rows=0, max_bucket=16, env={ENV_MOE_OFFLOAD: "0"})
        self.assertFalse(ok)
        self.assertEqual(reason, "invalid_num_rows")

    def test_python_moe_offload_rejected(self):
        ok, reason = check_decode_eligibility(
            num_rows=4,
            pool_slots=1024,
            env={ENV_MOE_OFFLOAD: "1", ENV_MOE_CPP_RESIDENCY: "0"},
        )
        self.assertFalse(ok)
        self.assertEqual(reason, "moe_python_offload_unsafe")

    def test_cpp_zero_sync_moe_accepted_within_pool_limit(self):
        ok, reason = check_decode_eligibility(
            num_rows=8,
            pool_slots=4096,
            env={ENV_MOE_OFFLOAD: "1", ENV_MOE_CPP_RESIDENCY: "1"},
        )
        self.assertTrue(ok)
        self.assertEqual(reason, "ok")

    def test_cpp_moe_pool_slots_over_4096_rejected(self):
        for bad_slots in (4097, 8192):
            with self.subTest(pool_slots=bad_slots):
                ok, reason = check_decode_eligibility(
                    num_rows=4,
                    pool_slots=bad_slots,
                    env={ENV_MOE_OFFLOAD: "1", ENV_MOE_CPP_RESIDENCY: "1"},
                )
                self.assertFalse(ok)
                self.assertIn("moe_pool_slots_out_of_bounds", reason)

        ok, reason = check_decode_eligibility(
            num_rows=4,
            pool_slots=0,
            env={ENV_MOE_OFFLOAD: "1", ENV_MOE_CPP_RESIDENCY: "1"},
        )
        self.assertFalse(ok)
        self.assertEqual(reason, "moe_pool_slots_invalid")

    def test_block_table_static_bound(self):
        ok, reason = check_decode_eligibility(
            num_rows=4,
            block_table_len=65,
            max_block_table_len=64,
            env={ENV_MOE_OFFLOAD: "0"},
        )
        self.assertFalse(ok)
        self.assertIn("block_table_exceeds_static_bound", reason)

        ok, reason = check_decode_eligibility(
            num_rows=4,
            block_table_len=64,
            max_block_table_len=64,
            env={ENV_MOE_OFFLOAD: "0"},
        )
        self.assertTrue(ok)
        self.assertEqual(reason, "ok")


class TestStaticDecodeArena(unittest.TestCase):
    def test_staging_neutral_padding_and_stale_overwrite(self):
        arena = StaticDecodeArena(bucket_rows=8, max_blocks=4, vocab_size=4)

        # Stage larger batch (R=7) first to populate tail rows.
        inp7 = _make_inputs(7, base_tok=50, bt_width=4)
        self.assertEqual(arena.stage_inputs(**inp7), 7)
        self.assertEqual(arena.input_ids[6], 56)

        # Now stage smaller batch (R=3) and verify rows [3..7] are cleanly reset.
        inp3 = _make_inputs(3, base_tok=10, bt_width=2)
        self.assertEqual(
            arena.stage_inputs(
                **inp3,
                pad_token_id=999,
                pad_pos_id=0,
                pad_seqlen=1,
                pad_block_id=0,
            ),
            3,
        )
        self.assertEqual(arena.input_ids.tolist(), [10, 11, 12, 999, 999, 999, 999, 999])
        self.assertEqual(arena.position_ids.tolist(), [100, 101, 102, 0, 0, 0, 0, 0])
        self.assertEqual(arena.cache_seqlens.tolist(), [256, 260, 264, 1, 1, 1, 1, 1])
        self.assertEqual(arena.block_table[2], [6, 7, 0, 0])
        self.assertEqual(arena.block_table[7], [0, 0, 0, 0])

        _dummy_graph_fn(arena)
        sliced = arena.slice_outputs(3)
        self.assertEqual(len(sliced), 3)
        self.assertEqual(sliced, _dummy_eager_fn(inp3))

    def test_extra_state_and_bounds_errors(self):
        arena = StaticDecodeArena(
            bucket_rows=4,
            max_blocks=2,
            vocab_size=4,
            extra_shapes={"slot_ids": ((4,), "int32")},
        )
        inp = _make_inputs(2, bt_width=2)
        arena.stage_inputs(**inp, extra={"slot_ids": [7, 9]})
        self.assertEqual(arena.extra_state["slot_ids"].tolist(), [7, 9, 0, 0])

        with self.assertRaises(ValueError):
            arena.stage_inputs(**_make_inputs(5, bt_width=2))
        with self.assertRaises(ValueError):
            arena.stage_inputs(**_make_inputs(2, bt_width=3))
        with self.assertRaises(KeyError):
            arena.stage_inputs(**inp, extra={"unknown": [1, 2]})


class TestHIPGraphDecodeManager(unittest.TestCase):
    def test_disabled_manager_is_noop(self):
        backend = _MockBackend()
        mgr = HIPGraphDecodeManager(enabled=False, backend=backend, clock=_FakeClock())
        inp = _make_inputs(2)
        out = mgr.execute_decode(
            **inp,
            graph_fn=_dummy_graph_fn,
            eager_fn=lambda: _dummy_eager_fn(inp, marker=0.5),
        )
        self.assertEqual(out, _dummy_eager_fn(inp, marker=0.5))
        tel = mgr.telemetry()
        self.assertFalse(tel["enabled"])
        self.assertEqual(tel["captures"], 0)
        self.assertEqual(tel["replays"], 0)
        self.assertEqual(tel["fallbacks"], 0)
        self.assertEqual(len(backend.pool_handles), 0)

    def test_warmup_capture_replay_lifecycle_and_parity(self):
        backend = _MockBackend()
        mgr = HIPGraphDecodeManager(
            enabled=True,
            buckets=DEFAULT_BUCKETS,
            warmup_steps=3,
            max_blocks=16,
            vocab_size=4,
            backend=backend,
            clock=_FakeClock(0.002),
            moe_offload=False,
        )

        # Steps 1, 2, 3 -> eager warmup (R=3 rounds up to bucket 4).
        for step in range(3):
            inp = _make_inputs(3, base_tok=10 + step)
            out = mgr.execute_decode(
                **inp,
                graph_fn=_dummy_graph_fn,
                eager_fn=lambda inp=inp: _dummy_eager_fn(inp),
            )
            self.assertEqual(out, _dummy_eager_fn(inp))
            tel = mgr.telemetry()
            self.assertEqual(tel["warmup_steps"], step + 1)
            self.assertEqual(tel["captures"], 0)
            self.assertEqual(tel["replays"], 0)

        # Step 4 -> captures bucket 4 and replays once to materialize output.
        inp4 = _make_inputs(3, base_tok=50)
        out4 = mgr.execute_decode(
            **inp4,
            graph_fn=_dummy_graph_fn,
            eager_fn=lambda: _dummy_eager_fn(inp4, marker=999.0),
        )
        self.assertEqual(out4, _dummy_eager_fn(inp4))
        tel4 = mgr.telemetry()
        self.assertEqual(tel4["captures"], 1)
        self.assertEqual(tel4["replays"], 1)
        self.assertEqual(tel4["captured_bucket_count"], 1)
        self.assertTrue(tel4["shared_pool_active"])

        # Step 5 -> different actual rows (R=4) hits the SAME bucket 4 graph!
        inp5 = _make_inputs(4, base_tok=80)
        out5 = mgr.execute_decode(
            **inp5,
            graph_fn=_dummy_graph_fn,
            eager_fn=lambda: _dummy_eager_fn(inp5, marker=999.0),
        )
        self.assertEqual(out5, _dummy_eager_fn(inp5))
        tel5 = mgr.telemetry()
        self.assertEqual(tel5["captures"], 1)
        self.assertEqual(tel5["replays"], 2)
        self.assertEqual(tel5["fallbacks"], 0)
        self.assertAlmostEqual(tel5["hit_rate"], 2 / 5, places=4)
        self.assertGreater(tel5["avg_replay_ms"], 0.0)
        self.assertGreater(tel5["avg_eager_ms"], 0.0)

    def test_shared_pool_handle_reused_across_buckets(self):
        backend = _MockBackend()
        mgr = HIPGraphDecodeManager(
            enabled=True,
            buckets=(1, 2, 4, 8, 12, 16),
            warmup_steps=0,
            max_blocks=16,
            vocab_size=4,
            backend=backend,
            moe_offload=False,
        )
        for r in (1, 3, 5, 10, 16):
            inp = _make_inputs(r, base_tok=r * 10)
            out = mgr.execute_decode(
                **inp,
                graph_fn=_dummy_graph_fn,
                eager_fn=lambda inp=inp: _dummy_eager_fn(inp),
            )
            self.assertEqual(out, _dummy_eager_fn(inp))

        self.assertEqual(len(backend.pool_handles), 1)
        shared = backend.pool_handles[0]
        self.assertEqual(len(backend.capture_pools), 5)
        for pool in backend.capture_pools:
            self.assertIs(pool, shared)
        self.assertIs(mgr.shared_pool_handle, shared)
        self.assertEqual(mgr.telemetry()["captured_bucket_count"], 5)

    def test_separate_keys_for_kv_mode_and_mtp_rows(self):
        backend = _MockBackend()
        mgr = HIPGraphDecodeManager(
            enabled=True,
            buckets=(1, 4),
            warmup_steps=0,
            max_blocks=16,
            vocab_size=4,
            backend=backend,
            moe_offload=False,
        )
        inp = _make_inputs(2)
        mgr.execute_decode(
            **inp,
            kv_mode="q4",
            mtp_rows=1,
            graph_fn=_dummy_graph_fn,
            eager_fn=lambda: _dummy_eager_fn(inp),
        )
        mgr.execute_decode(
            **inp,
            kv_mode="q8",
            mtp_rows=1,
            graph_fn=_dummy_graph_fn,
            eager_fn=lambda: _dummy_eager_fn(inp),
        )
        mgr.execute_decode(
            **inp,
            kv_mode="q4",
            mtp_rows=4,
            graph_fn=_dummy_graph_fn,
            eager_fn=lambda: _dummy_eager_fn(inp),
        )
        tel = mgr.telemetry()
        self.assertEqual(tel["captures"], 3)
        keys = {b["key"] for b in tel["captured_buckets"]}
        self.assertEqual(keys, {"R4_q4_mtp1", "R4_q8_mtp1", "R4_q4_mtp4"})

    def test_capture_failure_blacklists_and_falls_back_seamlessly(self):
        backend = _MockBackend(
            fail_capture_for_buckets={8},
            fail_capture_exc=MemoryError("simulated VRAM OOM"),
        )
        mgr = HIPGraphDecodeManager(
            enabled=True,
            buckets=(1, 4, 8),
            warmup_steps=1,
            max_blocks=16,
            vocab_size=4,
            backend=backend,
            moe_offload=False,
        )
        inp8 = _make_inputs(5, base_tok=20)
        # Warmup step 1
        mgr.execute_decode(
            **inp8,
            graph_fn=_dummy_graph_fn,
            eager_fn=lambda: _dummy_eager_fn(inp8, marker=1.0),
        )
        # Capture attempt fails -> OOM caught, blacklisted, eager fallback returned
        out_fail = mgr.execute_decode(
            **inp8,
            graph_fn=_dummy_graph_fn,
            eager_fn=lambda: _dummy_eager_fn(inp8, marker=2.0),
        )
        self.assertEqual(out_fail, _dummy_eager_fn(inp8, marker=2.0))

        # Subsequent call sees blacklist and skips capture cleanly
        out_sub = mgr.execute_decode(
            **inp8,
            graph_fn=_dummy_graph_fn,
            eager_fn=lambda: _dummy_eager_fn(inp8, marker=3.0),
        )
        self.assertEqual(out_sub, _dummy_eager_fn(inp8, marker=3.0))

        tel = mgr.telemetry()
        self.assertEqual(tel["captures"], 0)
        self.assertEqual(tel["fallbacks"], 2)
        self.assertEqual(tel["fallback_reasons"]["capture_error:MemoryError"], 1)
        self.assertEqual(tel["fallback_reasons"]["bucket_blacklisted"], 1)
        self.assertIn("R8_q4_mtp1", tel["blacklisted_buckets"])

        # Other buckets (e.g., bucket 4) remain completely unaffected!
        inp4 = _make_inputs(4, base_tok=30)
        mgr.execute_decode(
            **inp4,
            graph_fn=_dummy_graph_fn,
            eager_fn=lambda: _dummy_eager_fn(inp4),
        )
        out4 = mgr.execute_decode(
            **inp4,
            graph_fn=_dummy_graph_fn,
            eager_fn=lambda: _dummy_eager_fn(inp4, marker=999.0),
        )
        self.assertEqual(out4, _dummy_eager_fn(inp4))
        self.assertEqual(mgr.telemetry()["captures"], 1)

    def test_replay_failure_blacklists_and_falls_back(self):
        backend = _MockBackend(fail_replay_for_buckets={4})
        mgr = HIPGraphDecodeManager(
            enabled=True,
            buckets=(1, 4),
            warmup_steps=0,
            max_blocks=16,
            vocab_size=4,
            backend=backend,
            moe_offload=False,
        )
        inp = _make_inputs(3)
        out = mgr.execute_decode(
            **inp,
            graph_fn=_dummy_graph_fn,
            eager_fn=lambda: _dummy_eager_fn(inp, marker=5.0),
        )
        self.assertEqual(out, _dummy_eager_fn(inp, marker=5.0))
        tel = mgr.telemetry()
        self.assertEqual(tel["captured_bucket_count"], 0)
        self.assertEqual(tel["fallbacks"], 1)
        self.assertIn("R4_q4_mtp1", tel["blacklisted_buckets"])

    def test_num_rows_over_max_bucket_falls_back(self):
        backend = _MockBackend()
        mgr = HIPGraphDecodeManager(
            enabled=True,
            buckets=(1, 2, 4, 8, 12, 16),
            warmup_steps=0,
            max_blocks=16,
            vocab_size=4,
            backend=backend,
            moe_offload=False,
        )
        inp17 = _make_inputs(17)
        out = mgr.execute_decode(
            **inp17,
            graph_fn=_dummy_graph_fn,
            eager_fn=lambda: _dummy_eager_fn(inp17, marker=7.0),
        )
        self.assertEqual(out, _dummy_eager_fn(inp17, marker=7.0))
        tel = mgr.telemetry()
        self.assertEqual(tel["fallbacks"], 1)
        self.assertIn("num_rows_exceeds_max_bucket:17>16", tel["fallback_reasons"])
        self.assertEqual(tel["captures"], 0)

    def test_invalidate_all_resets_state_and_pool(self):
        backend = _MockBackend()
        mgr = HIPGraphDecodeManager(
            enabled=True,
            buckets=(1, 4),
            warmup_steps=0,
            max_blocks=16,
            vocab_size=4,
            backend=backend,
            moe_offload=False,
        )
        inp = _make_inputs(2)
        mgr.execute_decode(
            **inp,
            graph_fn=_dummy_graph_fn,
            eager_fn=lambda: _dummy_eager_fn(inp),
        )
        self.assertEqual(mgr.telemetry()["captured_bucket_count"], 1)
        self.assertIsNotNone(mgr.shared_pool_handle)

        removed = mgr.invalidate_all(reason="cache_reset")
        self.assertEqual(removed, 1)
        tel = mgr.telemetry()
        self.assertEqual(tel["captured_bucket_count"], 0)
        self.assertFalse(tel["shared_pool_active"])
        self.assertEqual(tel["invalidations"], 1)
        self.assertEqual(tel["last_invalidation_reason"], "cache_reset")

        # Re-capture works cleanly after invalidation
        out = mgr.execute_decode(
            **inp,
            graph_fn=_dummy_graph_fn,
            eager_fn=lambda: _dummy_eager_fn(inp, marker=999.0),
        )
        self.assertEqual(out, _dummy_eager_fn(inp))
        self.assertEqual(mgr.telemetry()["captures"], 2)
        self.assertEqual(len(backend.pool_handles), 2)


class _FakeGDNState:
    def __init__(self, slot: int, parity: int = 0, position: int = 0) -> None:
        self.slot = slot
        self.parity = parity
        self.position = position
        self.last_history = 0
        self.post_advance_calls = 0

    def post_advance(self) -> None:
        self.post_advance_calls += 1


class _FakeCache:
    def __init__(self, owner_serial: int = 1) -> None:
        self.owner_serial = owner_serial


class _FakeQSAIndexer:
    def __init__(self, threshold: int) -> None:
        self._threshold = threshold

    def sparse_threshold(self) -> int:
        return self._threshold


class _FakeAttnModule:
    def __init__(self, qsa_threshold: int | None = None) -> None:
        self.qsa_indexer = _FakeQSAIndexer(qsa_threshold) if qsa_threshold is not None else None
        self.caps: dict = {}
        self.device = "cuda:0"


class _FakeEmbedModule:
    def __init__(self, device: str = "cpu", prefer_cpu: bool = True) -> None:
        self.device = device
        self.caps = {"prefer_cpu": prefer_cpu}


class _FakeModel:
    """Minimal ExLlamaV3-compatible model double for testing ModelForwardHIPGraphHook."""

    def __init__(
        self,
        *,
        qsa_threshold: int | None = None,
        loaded_tp: bool = False,
        cpu_embed: bool = False,
        config: object | None = None,
        fail_in_forward_ls: bool = False,
    ) -> None:
        self.loaded_tp = loaded_tp
        self.pipeline = None
        self.config = config
        self.output_device = None
        self.caps: dict = {"recurrent_states": True}
        self._get_prefetch_layers: list = []
        self.modules = [_FakeAttnModule(qsa_threshold=qsa_threshold)]
        self.fwd_modules = []
        self.first_block_idx = 0
        self.cpu_embed = cpu_embed
        self.fail_in_forward_ls = fail_in_forward_ls
        if cpu_embed:
            self.fwd_modules = [
                (_FakeEmbedModule("cpu", prefer_cpu=True), 0, 0),
                (_FakeAttnModule(qsa_threshold=qsa_threshold), 0, 1),
            ]
            self.first_block_idx = 1

        self.prepare_calls = 0
        self.forward_ls_calls = 0
        self.embed_section_calls = 0
        self.gpu_section_calls = 0
        self.seen_slots: list[dict] = []
        self.seen_host_seqlens: list[object] = []

    def __iter__(self):
        return iter(self.modules)

    def prepare_inputs(self, input_ids, params):
        self.prepare_calls += 1
        rs = params.get("recurrent_states")
        if rs is not None:
            history = bool(params.get("recurrent_history", False))
            params["recurrent_slots"] = [r.slot for r in rs]
            base = [2 * r.slot + r.parity for r in rs]
            if history:
                params["recurrent_slots_scan"] = [2 * r.slot + 1 - r.parity for r in rs]
                params["recurrent_slots_scan_in"] = base
            else:
                params["recurrent_slots_scan"] = base
                params.pop("recurrent_slots_scan_in", None)
        return input_ids

    def _compute_logits(self, x, params):
        if self.fail_in_forward_ls:
            raise RuntimeError("simulated forward_ls capture error")
        bt = params["block_table"]
        cs = params["cache_seqlens"]
        rslots = params.get("recurrent_slots")
        rscan = params.get("recurrent_slots_scan")
        rscan_in = params.get("recurrent_slots_scan_in")
        pos = params.get("positions")
        self.seen_slots.append(
            {
                "recurrent_slots": list(rslots) if rslots is not None else None,
                "recurrent_slots_scan": list(rscan) if rscan is not None else None,
                "recurrent_slots_scan_in": list(rscan_in) if rscan_in is not None else None,
                "dev_cache_has_cpu_cs": (
                    (id(cs), "cpu") in (params.get("dev_cache") or {})
                ),
            }
        )
        self.seen_host_seqlens.append(params.get("host_seqlens"))
        out = []
        for i in range(len(x)):
            row = []
            for q in range(len(x[i])):
                v = float(x[i][q] + bt[i][0] + cs[i])
                if pos is not None:
                    v += float(pos[i]) * 0.1
                if rslots is not None:
                    v += float(rslots[i]) * 100.0 + float(rscan[i]) * 10.0
                if rscan_in is not None:
                    v += float(rscan_in[i]) * 1000.0
                row.append([v, v + 0.5])
            out.append(row)
        if params.get("export_state_norm_keys") or params.get("export_state_layers"):
            states = params.get("export_states")
            if states is None:
                states = params["export_states"] = []
            # Export a hidden-state snapshot derived from live staged inputs.
            states.append([[row[0] + 7.0 for row in batch_row] for batch_row in out])
        return out

    def forward_ls(self, x, params):
        self.forward_ls_calls += 1
        return self._compute_logits(x, params)

    def run_section(self, x, params, a, b, prefill):
        if a == 0 and b == self.first_block_idx:
            self.embed_section_calls += 1
            # Simulate CPU embedding lookup adding +1000 so we prove prefix ran fresh!
            return [[tok + 1000 for tok in row] for row in x]
        self.gpu_section_calls += 1
        return self._compute_logits(x, params)

    def forward(self, input_ids, params=None):
        if params is None:
            params = {}
        x = self.prepare_inputs(input_ids, params)
        if self.cpu_embed:
            x = self.run_section(x, params, 0, self.first_block_idx, False)
            y = self.run_section(x, params, self.first_block_idx, len(self.fwd_modules), False)
        else:
            y = self.forward_ls(x, params)
        _fake_advance(input_ids, params, self)
        return y


def _fake_advance(input_ids, params, model):
    rs = params.get("recurrent_states")
    if not rs:
        return
    history = bool(params.get("recurrent_history", False))
    seqlen = len(input_ids[0])
    for r in rs:
        r.position += seqlen
        r.last_history = (seqlen - 1) if history else 0
        r.post_advance()


def _make_model_params(
    *,
    bsz: int,
    bt_width: int = 16,
    seqlen: int = 128,
    host_seqlens: list[int] | None = None,
    cache: _FakeCache | None = None,
    recurrent_states: list[_FakeGDNState] | None = None,
    recurrent_history: bool = False,
    positions: list[int] | None = None,
    indexed_embeddings: list | None = None,
    export_state_norm_keys: set[str] | None = None,
    prefill: bool = False,
) -> dict:
    params: dict = {
        "attn_mode": "flash_attn",
        "block_table": [[i * 2 + j for j in range(bt_width)] for i in range(bsz)],
        "cache_seqlens": [seqlen + i for i in range(bsz)],
        "host_seqlens": list(host_seqlens) if host_seqlens is not None else [seqlen + i for i in range(bsz)],
        "cache": cache,
        "recurrent_states": recurrent_states,
        "recurrent_history": recurrent_history,
        "positions": positions,
        "indexed_embeddings": indexed_embeddings if indexed_embeddings is not None else [],
        "prefill": prefill,
    }
    if export_state_norm_keys is not None:
        params["export_state_norm_keys"] = set(export_state_norm_keys)
    return params


class TestModelForwardHIPGraphHook(unittest.TestCase):
    def test_max_graphs_parsing_and_export(self):
        self.assertEqual(parse_max_graphs(env={}), DEFAULT_MAX_GRAPHS)
        self.assertEqual(parse_max_graphs(env={ENV_MAX_GRAPHS: "4"}), 4)
        with self.assertRaises(ValueError):
            parse_max_graphs(0)
        from exl3_rdna4 import hip_graphs as hg_mod

        self.assertIs(hg_mod.ModelForwardHIPGraphHook, ModelForwardHIPGraphHook)
        self.assertIs(hg_mod.attach_hip_graphs_to_model, attach_hip_graphs_to_model)
        self.assertIs(hg_mod.ModelGraphKey, ModelGraphKey)

    def test_eligibility_declines_unsafe_paths(self):
        backend = _MockBackend()
        mgr = HIPGraphDecodeManager(
            enabled=True,
            warmup_steps=0,
            buckets=(1, 2, 4, 8, 12, 16),
            backend=backend,
            moe_offload=False,
        )
        model = _FakeModel(qsa_threshold=8192)
        hook = attach_hip_graphs_to_model(model, mgr, advance_fn=_fake_advance)

        # Prefill declined
        model.forward([[1]], _make_model_params(bsz=1, prefill=True))
        # Single-row sparse QSA (regime=1, bsz=1) declined
        model.forward([[1]], _make_model_params(bsz=1, seqlen=8192, host_seqlens=[8192]))
        # indexed_embeddings (vision) declined
        model.forward([[1]], _make_model_params(bsz=1, indexed_embeddings=[object()]))
        # TP declined
        model.loaded_tp = True
        model.forward([[1]], _make_model_params(bsz=1, seqlen=100))
        model.loaded_tp = False
        # Python MoE offload declined
        class _FakeMoEResidency:
            enabled = True
            detached = False
            cpp_residency = False
            pool_slots = 512

        hook_moe = ModelForwardHIPGraphHook(
            model,
            mgr,
            moe_residency=_FakeMoEResidency(),
            advance_fn=_fake_advance,
        )
        hook.detach()
        hook_moe.attach()
        model.forward([[1]], _make_model_params(bsz=1, seqlen=100))
        hook_moe.detach()

        tel = mgr.telemetry()
        self.assertEqual(tel["captures"], 0)
        self.assertEqual(tel["fallback_reasons"]["prefill_step_excluded"], 1)
        self.assertEqual(tel["fallback_reasons"]["qsa_single_row_sparse_scalar_pos"], 1)
        self.assertEqual(tel["fallback_reasons"]["indexed_embeddings_present"], 1)
        self.assertEqual(tel["fallback_reasons"]["tp_not_supported"], 1)
        self.assertEqual(tel["fallback_reasons"]["moe_python_offload_unsafe"], 1)

    def test_accepts_bsz1_dense_and_batched_sparse_qsa_exact_keys(self):
        backend = _MockBackend()
        mgr = HIPGraphDecodeManager(
            enabled=True,
            warmup_steps=0,
            buckets=(1, 2, 4, 8, 12, 16),
            backend=backend,
            moe_offload=False,
        )
        model = _FakeModel(qsa_threshold=8192)
        hook = attach_hip_graphs_to_model(model, mgr, advance_fn=_fake_advance)

        # bsz=1 dense (8191 + 1 == 8192 <= 8192 -> regime 0)
        out1 = model.forward([[5]], _make_model_params(bsz=1, bt_width=16, seqlen=8191, host_seqlens=[8191]))
        self.assertEqual(out1, [[[5.0 + 0.0 + 8191.0, 5.0 + 0.0 + 8191.0 + 0.5]]])

        # bsz=2 sparse (8192 + 1 > 8192 -> regime 1, bsz > 1 -> ACCEPTED!)
        out2 = model.forward(
            [[3], [4]],
            _make_model_params(bsz=2, bt_width=32, seqlen=8192, host_seqlens=[8192, 9000]),
        )
        self.assertEqual(len(out2), 2)
        self.assertAlmostEqual(out2[0][0][0], 3.0 + 0.0 + 8192.0)
        self.assertAlmostEqual(out2[1][0][0], 4.0 + 2.0 + 8193.0)

        # bsz=3 sparse (NO padding to bsz=4!)
        out3 = model.forward(
            [[1], [2], [3]],
            _make_model_params(bsz=3, bt_width=32, seqlen=10000, host_seqlens=[10000, 10000, 10000]),
        )
        self.assertEqual(len(out3), 3)

        tel = mgr.telemetry()
        self.assertEqual(tel["captures"], 3)
        self.assertEqual(tel["replays"], 3)
        self.assertEqual(tel["fallbacks"], 0)
        keys = {b["key"] for b in tel["captured_buckets"]}
        self.assertIn("B1_Q1_BT16_reg0_h0_p0_noexp", keys)
        self.assertIn("B2_Q1_BT32_reg1_h0_p0_noexp", keys)
        self.assertIn("B3_Q1_BT32_reg1_h0_p0_noexp", keys)
        # Every captured graph had static host_seqlens matching its regime
        self.assertEqual(model.seen_host_seqlens[0], [0])
        self.assertEqual(model.seen_host_seqlens[1], [8193, 8193])
        self.assertEqual(model.seen_host_seqlens[2], [8193, 8193, 8193])
        # dev_cache had CPU entry for cache_seqlens to prevent GPU->CPU sync
        self.assertTrue(all(s["dev_cache_has_cpu_cs"] for s in model.seen_slots))
        hook.detach()

    def test_gdn_slot_switch_and_parity_flips_and_advance_once(self):
        backend = _MockBackend()
        mgr = HIPGraphDecodeManager(
            enabled=True,
            warmup_steps=1,
            buckets=(1, 2, 4, 8),
            backend=backend,
            moe_offload=False,
        )
        model = _FakeModel(qsa_threshold=None)
        hook = attach_hip_graphs_to_model(model, mgr, advance_fn=_fake_advance)

        # Step 1: warmup eager (slot 0, parity 0, history=True)
        s0 = _FakeGDNState(slot=0, parity=0, position=10)
        p1 = _make_model_params(bsz=1, recurrent_states=[s0], recurrent_history=True)
        out1 = model.forward([[7, 8]], p1)
        self.assertEqual(s0.position, 12)
        self.assertEqual(s0.post_advance_calls, 1)
        # Expected formula: tok + bt[0][0] + cs[0] + slot*100 + scan*10 + scan_in*1000
        # slot=0, parity=0 -> scan=1, scan_in=0
        self.assertAlmostEqual(out1[0][0][0], 7.0 + 0.0 + 128.0 + 0.0 + 10.0 + 0.0)

        # Step 2: capture + immediate replay (slot 0, parity 1 -> scan=0, scan_in=1)
        s0.parity = 1
        p2 = _make_model_params(bsz=1, recurrent_states=[s0], recurrent_history=True)
        out2 = model.forward([[7, 8]], p2)
        self.assertEqual(s0.position, 14)
        self.assertEqual(s0.post_advance_calls, 2)
        self.assertAlmostEqual(out2[0][0][0], 7.0 + 0.0 + 128.0 + 0.0 + 0.0 + 1000.0)

        # Step 3: replay with parity flipped back (0 -> scan=1, scan_in=0) AND agent slot switch (0 -> 3)!
        s3 = _FakeGDNState(slot=3, parity=0, position=20)
        p3 = _make_model_params(bsz=1, recurrent_states=[s3], recurrent_history=True)
        out3 = model.forward([[9, 10]], p3)
        self.assertEqual(s3.position, 22)
        self.assertEqual(s3.post_advance_calls, 1)
        # slot=3, parity=0 -> scan=2*3+1=7, scan_in=2*3+0=6
        self.assertAlmostEqual(out3[0][0][0], 9.0 + 0.0 + 128.0 + 300.0 + 70.0 + 6000.0)

        # Step 4: replay again with slot 3, parity 1 -> scan=6, scan_in=7
        s3.parity = 1
        p4 = _make_model_params(bsz=1, recurrent_states=[s3], recurrent_history=True)
        out4 = model.forward([[11, 12]], p4)
        self.assertEqual(s3.position, 24)
        self.assertEqual(s3.post_advance_calls, 2)
        self.assertAlmostEqual(out4[0][0][0], 11.0 + 0.0 + 128.0 + 300.0 + 60.0 + 7000.0)

        tel = mgr.telemetry()
        self.assertEqual(tel["warmup_steps"], 1)
        self.assertEqual(tel["captures"], 1)
        self.assertEqual(tel["replays"], 3)
        self.assertEqual(s0.post_advance_calls, 2)
        self.assertEqual(s3.post_advance_calls, 2)
        hook.detach()

    def test_cpu_embedding_prefix_and_mtp_export_states(self):
        backend = _MockBackend()
        mgr = HIPGraphDecodeManager(
            enabled=True,
            warmup_steps=0,
            buckets=(1, 2, 4),
            backend=backend,
            moe_offload=False,
        )
        model = _FakeModel(qsa_threshold=None, cpu_embed=True)
        hook = attach_hip_graphs_to_model(model, mgr, advance_fn=_fake_advance)

        # Capture step with export_state_norm_keys
        p1 = _make_model_params(bsz=1, seqlen=10, export_state_norm_keys={"model.norm"})
        out1 = model.forward([[5]], p1)
        self.assertAlmostEqual(out1[0][0][0], 1005.0 + 0.0 + 10.0)
        self.assertIn("export_states", p1)
        self.assertEqual(len(p1["export_states"]), 1)
        self.assertAlmostEqual(p1["export_states"][0][0][0], 1015.0 + 7.0)

        # Replay step with DIFFERENT token ID proves CPU embedding prefix ran fresh
        # AND export_states reflects new token (no stale alias!)
        p2 = _make_model_params(bsz=1, seqlen=11, export_state_norm_keys={"model.norm"})
        out2 = model.forward([[42]], p2)
        self.assertAlmostEqual(out2[0][0][0], 1042.0 + 0.0 + 11.0)
        self.assertAlmostEqual(p2["export_states"][0][0][0], 1053.0 + 7.0)
        # Previous output & export_states were cloned, NOT mutated!
        self.assertAlmostEqual(out1[0][0][0], 1015.0)
        self.assertAlmostEqual(p1["export_states"][0][0][0], 1022.0)
        self.assertEqual(model.embed_section_calls, 2)
        self.assertEqual(model.gpu_section_calls, 2)  # 1 capture + 1 replay
        hook.detach()

    def test_cache_owner_serial_invalidation_and_lru_eviction(self):
        backend = _MockBackend()
        mgr = HIPGraphDecodeManager(
            enabled=True,
            warmup_steps=0,
            buckets=(1, 2, 4, 8),
            backend=backend,
            moe_offload=False,
        )
        cache = _FakeCache(owner_serial=1)
        model = _FakeModel(qsa_threshold=None)
        hook = attach_hip_graphs_to_model(model, mgr, cache=cache, max_graphs=2, advance_fn=_fake_advance)

        # Fill LRU with BT=16, BT=32
        model.forward([[1]], _make_model_params(bsz=1, bt_width=16, cache=cache))
        model.forward([[1]], _make_model_params(bsz=1, bt_width=32, cache=cache))
        self.assertEqual(mgr.telemetry()["captured_bucket_count"], 2)

        # Touch BT=16 so BT=32 becomes LRU
        model.forward([[1]], _make_model_params(bsz=1, bt_width=16, cache=cache))

        # Insert BT=48 -> evicts BT=32
        model.forward([[1]], _make_model_params(bsz=1, bt_width=48, cache=cache))
        tel = mgr.telemetry()
        self.assertEqual(tel["captured_bucket_count"], 2)
        self.assertEqual(tel["hook_evictions"], 1)
        keys = {b["key"] for b in tel["captured_buckets"]}
        self.assertIn("B1_Q1_BT16_reg0_h0_p0_noexp", keys)
        self.assertIn("B1_Q1_BT48_reg0_h0_p0_noexp", keys)
        self.assertNotIn("B1_Q1_BT32_reg0_h0_p0_noexp", keys)

        # Bump cache.owner_serial -> invalidates all captured graphs automatically!
        cache.owner_serial = 2
        model.forward([[1]], _make_model_params(bsz=1, bt_width=16, cache=cache))
        tel2 = mgr.telemetry()
        self.assertEqual(tel2["invalidations"], 1)
        self.assertEqual(tel2["last_invalidation_reason"], "cache_owner_serial_changed")
        self.assertEqual(tel2["captured_bucket_count"], 1)
        hook.detach()

    def test_capture_error_blacklists_and_falls_back_eagerly(self):
        backend = _MockBackend(
            fail_capture_for_buckets={0},
            fail_capture_exc=RuntimeError("simulated HIP stream capture error"),
        )
        mgr = HIPGraphDecodeManager(
            enabled=True,
            warmup_steps=0,
            buckets=(1, 2, 4),
            backend=backend,
            moe_offload=False,
        )
        model = _FakeModel(qsa_threshold=None)
        hook = attach_hip_graphs_to_model(model, mgr, advance_fn=_fake_advance)

        s0 = _FakeGDNState(slot=1, parity=0, position=5)
        out1 = model.forward([[10]], _make_model_params(bsz=1, recurrent_states=[s0]))
        self.assertAlmostEqual(out1[0][0][0], 10.0 + 0.0 + 128.0 + 100.0 + 20.0)
        self.assertEqual(s0.post_advance_calls, 1)

        # Second call hits blacklist and runs eager cleanly (advance called once more)
        out2 = model.forward([[11]], _make_model_params(bsz=1, recurrent_states=[s0]))
        self.assertAlmostEqual(out2[0][0][0], 11.0 + 0.0 + 128.0 + 100.0 + 20.0)
        self.assertEqual(s0.post_advance_calls, 2)

        tel = mgr.telemetry()
        self.assertEqual(tel["captures"], 0)
        self.assertEqual(tel["fallbacks"], 2)
        self.assertEqual(tel["fallback_reasons"]["capture_error:RuntimeError"], 1)
        self.assertEqual(tel["fallback_reasons"]["bucket_blacklisted"], 1)
        self.assertIn("B1_Q1_BT16_reg0_h0_p0_noexp", tel["blacklisted_buckets"])
        hook.detach()

    def test_detach_restores_original_forward(self):
        backend = _MockBackend()
        mgr = HIPGraphDecodeManager(enabled=True, warmup_steps=0, backend=backend, moe_offload=False)
        model = _FakeModel(qsa_threshold=None)
        orig_fwd = model.forward
        hook = attach_hip_graphs_to_model(model, mgr, advance_fn=_fake_advance)
        self.assertNotEqual(model.forward, orig_fwd)
        self.assertTrue(mgr.telemetry()["hook_attached"])

        model.forward([[1]], _make_model_params(bsz=1))
        self.assertEqual(mgr.telemetry()["captured_bucket_count"], 1)

        hook.detach()
        # Idempotent double-detach
        hook.detach()
        self.assertEqual(model.forward, orig_fwd)
        self.assertFalse(mgr.telemetry()["hook_attached"])
        self.assertEqual(mgr.telemetry()["captured_bucket_count"], 0)

        # Calling model.forward after detach executes original without touching manager
        model.forward([[2]], _make_model_params(bsz=1))
        self.assertEqual(mgr.telemetry()["captures"], 1)
        self.assertEqual(mgr.telemetry()["replays"], 1)


class TestServerIntegration(unittest.TestCase):
    def test_engine_exposes_hip_graphs_telemetry_and_cli_flag(self):
        from exl3_rdna4.server import ContinuousBatchEngine

        class _DummyGen:
            draft_max_rows = 0
            cache = None
            draft_cache = None

        class _DummyTok:
            def encode(self, text):
                return [1, 2, 3]

        mgr = HIPGraphDecodeManager(enabled=False)
        eng = ContinuousBatchEngine(
            generator=_DummyGen(),
            tokenizer=_DummyTok(),
            ctx=4096,
            max_batch_size=4,
            hip_graphs=mgr,
        )
        tel = eng.exl3_telemetry()
        self.assertIn("hip_graphs", tel)
        self.assertFalse(tel["hip_graphs"]["enabled"])
        self.assertEqual(tel["hip_graphs"]["buckets"], list(DEFAULT_BUCKETS))
        eng.close()

    def test_cli_flag_sets_env(self):
        from exl3_rdna4 import server as srv

        with mock.patch.dict(os.environ, {}, clear=False):
            os.environ.pop(ENV_ENABLE, None)
            with mock.patch.object(
                srv,
                "make_server",
                side_effect=RuntimeError("stop_before_load"),
            ):
                with mock.patch(
                    "sys.argv",
                    ["exl3-rdna4-server", "--model-dir", "/tmp/nonexistent", "--hip-graphs"],
                ):
                    with self.assertRaises(RuntimeError):
                        srv.main()
            self.assertEqual(os.environ.get(ENV_ENABLE), "1")

    def test_offload_split_overlap_bsz_cap_and_cpp_mgr_detection(self):
        class _FakeMoEResidency:
            enabled = True
            detached = False
            _cpp_mgr = object()

            def stats(self):
                return {"cpp_zero_sync": True, "pool_slots": 1536}

        # Default under EXL3_MOE_OFFLOAD=1 cleanly declines capture to protect VRAM/KFD.
        backend_def = _MockBackend()
        mgr_def = HIPGraphDecodeManager(
            enabled=True,
            warmup_steps=0,
            buckets=(1, 2, 4, 8, 12, 16),
            backend=backend_def,
            env={"EXL3_MOE_OFFLOAD": "1", "EXL3_MOE_CPP_RESIDENCY": "1", "EXL3_MOE_SPLIT_OVERLAP": "1"},
        )
        model_def = _FakeModel(qsa_threshold=None, cpu_embed=False)
        hook_def = attach_hip_graphs_to_model(model_def, mgr_def, moe_residency=_FakeMoEResidency(), advance_fn=_fake_advance)
        model_def.forward([[5]], _make_model_params(bsz=1, seqlen=10))
        self.assertEqual(mgr_def.telemetry()["captures"], 0)
        self.assertIn("moe_offload_hip_graph_disabled_by_default", mgr_def.telemetry()["fallback_reasons"])
        hook_def.detach()

        # Explicit EXL3_HIP_GRAPH_ALLOW_OFFLOAD=1 enables bsz=1 capture and caps bsz>1 under split overlap.
        backend = _MockBackend()
        mgr = HIPGraphDecodeManager(
            enabled=True,
            warmup_steps=0,
            buckets=(1, 2, 4, 8, 12, 16),
            backend=backend,
            env={
                "EXL3_MOE_OFFLOAD": "1",
                "EXL3_MOE_CPP_RESIDENCY": "1",
                "EXL3_MOE_SPLIT_OVERLAP": "1",
                "EXL3_HIP_GRAPH_ALLOW_OFFLOAD": "1",
            },
        )
        model = _FakeModel(qsa_threshold=None, cpu_embed=False)
        hook = attach_hip_graphs_to_model(model, mgr, moe_residency=_FakeMoEResidency(), advance_fn=_fake_advance)

        # bsz=1 should capture and replay cleanly via _cpp_mgr detection
        p1 = _make_model_params(bsz=1, seqlen=10)
        model.forward([[5]], p1)
        model.forward([[6]], p1)
        self.assertEqual(mgr.telemetry()["captures"], 1)
        self.assertEqual(mgr.telemetry()["replays"], 2)

        # bsz=4 with EXL3_MOE_SPLIT_OVERLAP=1 cleanly falls back to eager Patch 0012
        p4 = _make_model_params(bsz=4, seqlen=10)
        model.forward([[1], [2], [3], [4]], p4)
        self.assertIn("moe_split_overlap_bsz_gt_1", mgr.telemetry()["fallback_reasons"])
        hook.detach()


if __name__ == "__main__":
    unittest.main()
