"""Unit tests for SwarmRestoreManager (per-agent GDN compaction, pre-hashing, async restore)."""
from __future__ import annotations

from collections import OrderedDict
from contextlib import contextmanager
from types import SimpleNamespace
import unittest

from exl3_rdna4.swarm_restore import SwarmRestoreManager, attach_swarm_restore_to_generator


def _content_hash(tag: int) -> bytes:
    # Non-zero top 8 bytes so _is_content_hash returns True.
    return b"\x01\x02\x03\x04\x05\x06\x07\x08" + int(tag).to_bytes(8, "big")


class _FakeRecurrentCache(OrderedDict):
    def __init__(self, max_size: int = 2048 * 1024 * 1024):
        super().__init__()
        self.max_size = max_size
        self.current_size = 0
        self.released: list[dict] = []
        self.metrics = {"stash_evictions": 0}

    def add_ckpt(self, key: bytes, size: int = 32 * 1024 * 1024) -> None:
        self[key] = {"checkpoint_size": size, "key": key}
        self.update_total_size()

    def _release(self, stashed: dict) -> None:
        self.released.append(stashed)

    def update_total_size(self) -> int:
        self.current_size = sum(int(v["checkpoint_size"]) for v in self.values())
        return self.current_size


class _FakeEvent:
    def __init__(self, log: list):
        self._log = log
        self.recorded_on = None

    def record(self, stream) -> None:
        self.recorded_on = stream.name
        self._log.append(("event_record", stream.name))


class _FakeStream:
    def __init__(self, name: str, log: list):
        self.name = name
        self._log = log

    def wait_event(self, ev: _FakeEvent) -> None:
        self._log.append(("wait_event", self.name, ev.recorded_on))


class _FakeTorch:
    def __init__(self, log: list):
        self._log = log
        self._default = _FakeStream("compute", log)
        self._cur = self._default
        self._restore = _FakeStream("restore", log)
        self.cuda = self

    def is_available(self) -> bool:
        return True

    def Stream(self, device=None):
        return self._restore

    def Event(self):
        return _FakeEvent(self._log)

    def current_stream(self, device=None):
        return self._cur

    @contextmanager
    def stream(self, s):
        prev = self._cur
        self._cur = s
        try:
            yield
        finally:
            self._cur = prev


class SwarmRestoreTests(unittest.TestCase):
    def test_per_agent_checkpoint_compaction_preserves_shared_prefixes(self) -> None:
        rc = _FakeRecurrentCache()
        h_shared = _content_hash(1)
        h_a1 = _content_hash(10)
        h_a2 = _content_hash(11)
        h_a3 = _content_hash(12)
        h_b1 = _content_hash(20)
        rc.add_ckpt(h_shared, 32)
        rc.add_ckpt(h_a1, 32)
        rc.add_ckpt(h_a2, 32)
        rc.add_ckpt(h_b1, 32)

        gen = SimpleNamespace(recurrent_cache=rc, pagetable=None)
        mgr = SwarmRestoreManager(gen, compact_agent_checkpoints=True, max_checkpoints_per_agent=1)

        # Agent B claims shared prefix + b1; only b1 should be kept for B (shared stays because B owns it? Wait: shared is intermediate on B's chain!)
        # First, register shared as owned by agent-shared so neither A nor B can drop it.
        job_shared = SimpleNamespace(sequences=[SimpleNamespace(allocated_pages=[SimpleNamespace(phash=h_shared)])])
        mgr.on_agent_turn_complete("agent-shared", job_shared)

        # Agent A finishes Turn 1 with [h_shared, h_a1, h_a2]: h_a1 is exclusively intermediate -> superseded; h_shared is owned by agent-shared -> preserved!
        job_a1 = SimpleNamespace(
            sequences=[SimpleNamespace(allocated_pages=[
                SimpleNamespace(phash=h_shared),
                SimpleNamespace(phash=h_a1),
                SimpleNamespace(phash=h_a2),
            ])]
        )
        sup1 = mgr.on_agent_turn_complete("agent-a", job_a1)
        self.assertEqual(sup1, 1)
        self.assertIn(h_shared, rc)
        self.assertNotIn(h_a1, rc)
        self.assertIn(h_a2, rc)

        # Agent A finishes Turn 2 extending to h_a3 -> h_a2 superseded, only h_a3 remains for agent-a!
        rc.add_ckpt(h_a3, 32)
        job_a2 = SimpleNamespace(
            sequences=[SimpleNamespace(allocated_pages=[
                SimpleNamespace(phash=h_shared),
                SimpleNamespace(phash=h_a2),
                SimpleNamespace(phash=h_a3),
            ])]
        )
        sup2 = mgr.on_agent_turn_complete("agent-a", job_a2)
        self.assertEqual(sup2, 1)
        self.assertNotIn(h_a2, rc)
        self.assertIn(h_a3, rc)
        self.assertIn(h_shared, rc)
        self.assertIn(h_b1, rc)
        self.assertEqual(mgr.telemetry()["checkpoints_superseded_total"], 2)

    def test_async_restore_stream_orders_evictions_fetches_and_compute_join(self) -> None:
        log: list = []
        ftorch = _FakeTorch(log)
        fake_dev = SimpleNamespace(type="cuda", index=0)

        class _FakeCPUTier:
            _devices = [fake_dev]
            entries = {_content_hash(100): {}, _content_hash(101): {}}
            max_slots = 1024
            slot_size = 1081344

            def store(self, page, serial, protect=None):
                log.append(("store", ftorch._cur.name, page))

            def fetch(self, phash, page_index, serial):
                log.append(("fetch", ftorch._cur.name, page_index))
                return {"tokens": None}

        cpu_tier = _FakeCPUTier()

        class _FakePageTable:
            page_size = 256
            referenced_pages = {_content_hash(100): SimpleNamespace(kv_position=256)}
            unreferenced_pages = {_content_hash(102): SimpleNamespace(kv_position=256)}

            def __init__(self):
                self.cpu_tier = cpu_tier

            def allocate_pages(self):
                # Evict one dying page (on compute stream), then fetch 2 RAM pages (must run on restore stream!)
                self.cpu_tier.store("evict_page", 1)
                self.cpu_tier.fetch(_content_hash(100), 5, 2)
                self.cpu_tier.fetch(_content_hash(101), 6, 3)
                return "allocated"

        pt = _FakePageTable()

        class _FakeGen:
            def __init__(self):
                self.pagetable = pt
                self.recurrent_cache = _FakeRecurrentCache()

            def iterate_start_jobs(self, results):
                return self.pagetable.allocate_pages()

        gen = _FakeGen()
        mgr = SwarmRestoreManager(gen, async_restore_stream=True, torch_module=ftorch).attach()
        res = gen.iterate_start_jobs([])
        self.assertEqual(res, "allocated")

        # Verify exact GPU event ordering:
        # 1. store runs on compute stream
        # 2. event recorded on compute -> restore waits on compute
        # 3. both fetches run on restore stream
        # 4. event recorded on restore -> compute waits on restore at end of iterate_start_jobs
        self.assertEqual(
            log,
            [
                ("store", "compute", "evict_page"),
                ("event_record", "compute"),
                ("wait_event", "restore", "compute"),
                ("fetch", "restore", 5),
                ("fetch", "restore", 6),
                ("event_record", "restore"),
                ("wait_event", "compute", "restore"),
            ],
        )

        tel = mgr.telemetry()
        self.assertEqual(tel["async_restore_batches_total"], 1)
        self.assertEqual(tel["async_restore_pages_total"], 2)
        self.assertEqual(tel["async_restore_stream_joins_total"], 1)
        # Retained unique pages: {100, 102} VRAM U {100, 101} RAM = 3 unique pages = 768 tokens
        self.assertEqual(tel["retained"]["vram_retained_pages"], 2)
        self.assertEqual(tel["retained"]["ram_retained_pages"], 2)
        self.assertEqual(tel["retained"]["total_retained_unique_pages"], 3)
        self.assertEqual(tel["retained"]["total_retained_unique_tokens"], 768)

        # Clean detach restores exact original methods
        mgr.detach()
        self.assertFalse(mgr.attached)
        self.assertEqual(gen.pagetable.allocate_pages.__self__, pt)

    def test_auto_size_host_caches_geometry_aware_split(self) -> None:
        from exl3_rdna4.adaptive_capacity import HardwareSnapshot, auto_size_host_caches

        hw = HardwareSnapshot(
            backend="rocm",
            ram_total_mib=31698.0,
            ram_available_mib=22000.0,
            gpu_reclaim_mib=10.0,
        )
        kv_mib, state_mib = auto_size_host_caches(
            hw,
            vram_kv_pool_tokens=262144,
            host_kv_bytes_per_token=4224.0,
            gdn_state_bytes_per_agent=31.925 * 1024 * 1024,
            has_recurrent_state=True,
        )
        # Should give Q2 KV ~79% (~8+ GiB = ~2M tokens) and GDN state ~21% (~2 GiB = ~64 lossless agents)
        self.assertGreaterEqual(kv_mib, 7168)
        self.assertGreaterEqual(state_mib, 1792)
        self.assertEqual(kv_mib % 256, 0)
        self.assertEqual(state_mib % 256, 0)


if __name__ == "__main__":
    unittest.main()
