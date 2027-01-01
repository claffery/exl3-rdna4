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


if __name__ == "__main__":
    unittest.main()
