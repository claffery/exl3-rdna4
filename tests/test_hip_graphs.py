"""CPU-only unit tests for bucketed HIP Graph decode capture & replay engine."""
from __future__ import annotations

import os
import unittest
from unittest import mock

import exl3_rdna4
from exl3_rdna4.hip_graphs import (
    DEFAULT_BUCKETS,
    DEFAULT_WARMUP_STEPS,
    ENV_BUCKETS,
    ENV_ENABLE,
    ENV_MOE_CPP_RESIDENCY,
    ENV_MOE_OFFLOAD,
    ENV_WARMUP,
    BucketKey,
    GraphEligibility,
    HIPGraphDecodeManager,
    StaticDecodeArena,
    check_decode_eligibility,
    hip_graph_decode_enabled,
    parse_bucket_sizes,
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


if __name__ == "__main__":
    unittest.main()
