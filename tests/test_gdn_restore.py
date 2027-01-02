"""CPU unit tests for single-fence and async event-fenced GDN checkpoint upload."""
from __future__ import annotations

import os
from types import SimpleNamespace
import unittest

try:
    import torch
except ModuleNotFoundError as exc:
    raise unittest.SkipTest("torch is required for test_gdn_restore") from exc

from exl3_rdna4 import gdn_restore
from exl3_rdna4.gdn_restore import upload


class UploadTests(unittest.TestCase):
    def test_one_final_fence_and_shape(self):
        calls = []

        class Target:
            def __getitem__(self, selection):
                calls.append(selection)
                return self

            def copy_(self, source, *, non_blocking):
                calls.append((source, non_blocking))

        layer = SimpleNamespace(
            module=SimpleNamespace(conv_kernel_size=4),
            recurrent_state=Target(),
            conv_state=Target(),
        )
        upload(
            [("a", layer), ("b", layer)],
            {"a": ("ra", "ca"), "b": ("rb", "cb")},
            3,
            1,
            SimpleNamespace(synchronize=lambda: calls.append("fence")),
        )
        self.assertEqual(
            calls,
            [
                slice(7, 8),
                ("ra", True),
                (3, slice(None), slice(None, 4)),
                ("ca", True),
                slice(7, 8),
                ("rb", True),
                (3, slice(None), slice(None, 4)),
                ("cb", True),
                "fence",
            ],
        )

    def test_fences_before_propagating_copy_failure(self):
        calls = []

        class Broken:
            def __getitem__(self, selection):
                raise RuntimeError("copy fixture")

        layer = SimpleNamespace(module=SimpleNamespace(conv_kernel_size=4), recurrent_state=Broken())
        with self.assertRaisesRegex(RuntimeError, "copy fixture"):
            upload(
                [("a", layer)],
                {"a": ("ra", "ca")},
                0,
                0,
                SimpleNamespace(synchronize=lambda: calls.append("fence")),
            )
        self.assertEqual(calls, ["fence"])


class _MockModule:
    def __init__(self, conv_kernel_size: int = 4):
        self.conv_kernel_size = conv_kernel_size


class _MockLayer:
    def __init__(self, slots: int = 6, conv_kernel_size: int = 4):
        self.module = _MockModule(conv_kernel_size=conv_kernel_size)
        self.recurrent_state = torch.zeros((2 * slots, 4, 8), dtype=torch.float32)
        self.conv_state = torch.zeros((slots, 4, conv_kernel_size + 2), dtype=torch.float32)


class _MockEvent:
    def __init__(self):
        self.record_streams = []
        self.sync_count = 0

    def record(self, stream):
        self.record_streams.append(stream)

    def synchronize(self):
        self.sync_count += 1


class _MockStream:
    def __init__(self):
        self.sync_count = 0
        self.events: list[_MockEvent] = []

    def synchronize(self):
        self.sync_count += 1

    def create_event(self):
        ev = _MockEvent()
        self.events.append(ev)
        return ev


class AsyncFenceGDNTests(unittest.TestCase):
    def setUp(self):
        self._prev_env = os.environ.get("EXL3_GDN_ASYNC_FENCE")
        with gdn_restore._RINGS_LOCK:
            gdn_restore._RINGS.clear()

    def tearDown(self):
        if self._prev_env is None:
            os.environ.pop("EXL3_GDN_ASYNC_FENCE", None)
        else:
            os.environ["EXL3_GDN_ASYNC_FENCE"] = self._prev_env
        with gdn_restore._RINGS_LOCK:
            gdn_restore._RINGS.clear()

    def _make_layers_and_stashed(self, seed_base: float):
        layers = [(f"layer_{i}", _MockLayer(slots=6, conv_kernel_size=4)) for i in range(3)]
        stashed = {}
        for i, (key, _) in enumerate(layers):
            val = seed_base + i + 1.0
            stashed[key] = (
                torch.full((1, 4, 8), val, dtype=torch.float32),
                torch.full((4, 4), val * 10.0, dtype=torch.float32),
            )
        return layers, stashed

    def test_async_fence_zero_stream_sync_and_ring_wrap(self):
        os.environ["EXL3_GDN_ASYNC_FENCE"] = "1"
        layers, _ = self._make_layers_and_stashed(0.0)
        stream = _MockStream()

        for step in range(6):
            stashed = {}
            for i, (key, _) in enumerate(layers):
                val = float((step + 1) * 10 + i)
                stashed[key] = (
                    torch.full((1, 4, 8), val, dtype=torch.float32),
                    torch.full((4, 4), val + 0.5, dtype=torch.float32),
                )
            slot = step % 6
            parity = step % 2
            upload(layers, stashed, slot=slot, parity=parity, stream=stream)

            row = 2 * slot + parity
            for _, (key, layer) in enumerate(layers):
                exp_state, exp_conv = stashed[key]
                self.assertTrue(torch.equal(layer.recurrent_state[row:row + 1], exp_state))
                self.assertTrue(torch.equal(layer.conv_state[slot, :, :4], exp_conv))

        self.assertEqual(stream.sync_count, 0)
        self.assertEqual(len(stream.events), 2)
        self.assertEqual(sum(len(ev.record_streams) for ev in stream.events), 6)
        self.assertEqual(sum(ev.sync_count for ev in stream.events), 4)

    def test_hostpool_recycle_safety_after_upload_returns(self):
        os.environ["EXL3_GDN_ASYNC_FENCE"] = "1"
        layers, stashed = self._make_layers_and_stashed(5.0)
        expected = {k: (s.clone(), c.clone()) for k, (s, c) in stashed.items()}
        stream = _MockStream()

        upload(layers, stashed, slot=2, parity=1, stream=stream)

        for s, c in stashed.values():
            s.zero_()
            c.fill_(-999.0)

        self.assertEqual(stream.sync_count, 0)
        row = 2 * 2 + 1
        for _, (key, layer) in enumerate(layers):
            exp_state, exp_conv = expected[key]
            self.assertTrue(torch.equal(layer.recurrent_state[row:row + 1], exp_state))
            self.assertTrue(torch.equal(layer.conv_state[2, :, :4], exp_conv))

        with gdn_restore._RINGS_LOCK:
            ring = next(iter(gdn_restore._RINGS.values()))
        staged_slot = ring.slots[0]
        for i, (key, _) in enumerate(layers):
            exp_state, exp_conv = expected[key]
            self.assertTrue(torch.equal(staged_slot.state[i], exp_state))
            self.assertTrue(torch.equal(staged_slot.conv[i], exp_conv))

    def test_async_fence_disabled_calls_blocking_stream_sync(self):
        os.environ["EXL3_GDN_ASYNC_FENCE"] = "0"
        layers, stashed = self._make_layers_and_stashed(1.0)
        stream = _MockStream()

        for step in range(3):
            upload(layers, stashed, slot=step, parity=step % 2, stream=stream)

        self.assertEqual(stream.sync_count, 3)
        self.assertEqual(len(stream.events), 0)

    def test_shape_mismatch_falls_back_to_blocking(self):
        os.environ["EXL3_GDN_ASYNC_FENCE"] = "1"
        layers, stashed = self._make_layers_and_stashed(2.0)
        first_key = layers[0][0]
        stashed[first_key] = (
            torch.full((1, 1, 8), 3.0, dtype=torch.float32),
            stashed[first_key][1],
        )
        stream = _MockStream()

        upload(layers, stashed, slot=0, parity=0, stream=stream)
        self.assertEqual(stream.sync_count, 1)
        self.assertEqual(len(stream.events), 0)

    def test_active_restore_stream_context_save_and_clear(self):
        self.assertEqual(gdn_restore.get_active_restore_stream(), (None, None))
        s1, evs1 = _MockStream(), []
        s2, evs2 = _MockStream(), []
        prev1 = gdn_restore.set_active_restore_stream(s1, evs1)
        self.assertEqual(prev1, (None, None))
        self.assertEqual(gdn_restore.get_active_restore_stream(), (s1, evs1))
        prev2 = gdn_restore.set_active_restore_stream(s2, evs2)
        self.assertEqual(prev2, (s1, evs1))
        self.assertEqual(gdn_restore.get_active_restore_stream(), (s2, evs2))
        gdn_restore.set_active_restore_stream(*prev1)
        self.assertEqual(gdn_restore.get_active_restore_stream(), (None, None))

    def test_uncompressed_defer_sync_records_fresh_events_and_stages(self):
        os.environ["EXL3_GDN_ASYNC_FENCE"] = "1"
        layers, _ = self._make_layers_and_stashed(0.0)
        stream = _MockStream()
        event_sink = []

        for step in range(4):
            stashed = {}
            expected = {}
            for i, (key, _) in enumerate(layers):
                val = float((step + 1) * 100 + i)
                s = torch.full((1, 4, 8), val, dtype=torch.float32)
                c = torch.full((4, 4), val + 0.25, dtype=torch.float32)
                stashed[key] = (s, c)
                expected[key] = (s.clone(), c.clone())
            upload(layers, stashed, slot=step, parity=0, stream=stream, defer_sync=True, event_sink=event_sink)
            # Mutate host buffers immediately to confirm staging ring protection.
            for s, c in stashed.values():
                s.zero_()
                c.zero_()
            row = 2 * step
            for key, layer in layers:
                exp_s, exp_c = expected[key]
                self.assertTrue(torch.equal(layer.recurrent_state[row:row + 1], exp_s))
                self.assertTrue(torch.equal(layer.conv_state[step, :, :4], exp_c))

        self.assertEqual(stream.sync_count, 0)
        self.assertEqual(len(event_sink), 4)
        # All sink events must be distinct objects recorded on restore stream.
        self.assertEqual(len({id(ev) for ev in event_sink}), 4)
        for ev in event_sink:
            self.assertEqual(ev.record_streams, [stream])

    def test_gpu_compressed_defer_sync_skips_stream_sync_and_guards_pageable_cpu(self):
        from unittest.mock import patch
        from exl3_rdna4.gdn_compress import CompressedGDNTensor

        os.environ["EXL3_GDN_ASYNC_FENCE"] = "1"
        to_calls = []
        copy_calls = []

        class _FakeTensor:
            def __init__(self, dev_type: str, pinned: bool = False):
                self.device = SimpleNamespace(type=dev_type)
                self._pinned = pinned

            def is_pinned(self):
                return self._pinned

            def to(self, dst_dev, non_blocking=False):
                to_calls.append((self.device.type, self._pinned, dst_dev.type, non_blocking))
                return _FakeTensor(dst_dev.type, pinned=False)

            def copy_(self, src, non_blocking=False):
                copy_calls.append((src.device.type, non_blocking))

            def __getitem__(self, sel):
                return self

        layer = SimpleNamespace(
            module=SimpleNamespace(conv_kernel_size=4),
            recurrent_state=_FakeTensor("cuda"),
            conv_state=_FakeTensor("cuda"),
        )
        pageable_comp = CompressedGDNTensor(
            data=_FakeTensor("cpu", pinned=False),
            scales=_FakeTensor("cpu", pinned=False),
            shape=(1, 4, 8),
            dtype=torch.float32,
            orig_itemsize=4,
            mode="int8",
            backend="torch",
            axis=-1,
        )
        pinned_comp = CompressedGDNTensor(
            data=_FakeTensor("cpu", pinned=True),
            scales=_FakeTensor("cpu", pinned=True),
            shape=(1, 4, 8),
            dtype=torch.float32,
            orig_itemsize=4,
            mode="int8",
            backend="torch",
            axis=-1,
        )

        with patch.object(gdn_restore, "decompress_recurrent_state", side_effect=lambda p: p.data):
            # 1) Deferred sync with pageable CPU tensors: no stream.sync(), blocking .to() / copy_() for pageable CPU.
            stream = _MockStream()
            event_sink = []
            upload(
                [("k", layer)],
                {"k": (pageable_comp, _FakeTensor("cpu", pinned=False))},
                slot=1,
                parity=0,
                stream=stream,
                defer_sync=True,
                event_sink=event_sink,
            )
            self.assertEqual(stream.sync_count, 0)
            self.assertEqual(len(event_sink), 1)
            self.assertEqual(event_sink[0].record_streams, [stream])
            self.assertEqual(
                to_calls,
                [("cpu", False, "cuda", False), ("cpu", False, "cuda", False)],
            )
            # decompressed state is on cuda (non_blocking=True); pageable conv is cpu (non_blocking=False)
            self.assertEqual(copy_calls, [("cuda", True), ("cpu", False)])

            # 2) Deferred sync with pinned CPU tensors: non_blocking=True allowed for both .to() and conv copy_().
            to_calls.clear()
            copy_calls.clear()
            stream2 = _MockStream()
            event_sink2 = []
            upload(
                [("k", layer)],
                {"k": (pinned_comp, _FakeTensor("cpu", pinned=True))},
                slot=1,
                parity=0,
                stream=stream2,
                defer_sync=True,
                event_sink=event_sink2,
            )
            self.assertEqual(stream2.sync_count, 0)
            self.assertEqual(len(event_sink2), 1)
            self.assertEqual(
                to_calls,
                [("cpu", True, "cuda", True), ("cpu", True, "cuda", True)],
            )
            self.assertEqual(copy_calls, [("cuda", True), ("cpu", True)])

            # 3) Backward compat: defer_sync=False still calls blocking stream.synchronize().
            stream3 = _MockStream()
            upload(
                [("k", layer)],
                {"k": (pageable_comp, _FakeTensor("cpu", pinned=False))},
                slot=1,
                parity=0,
                stream=stream3,
                defer_sync=False,
            )
            self.assertEqual(stream3.sync_count, 1)


if __name__ == "__main__":
    unittest.main()
