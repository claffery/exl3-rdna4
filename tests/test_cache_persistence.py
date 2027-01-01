import io
import json
import os
import struct
import sys
import tempfile
import threading
import unittest
import unittest.mock
import zlib
from contextlib import contextmanager
from pathlib import Path
from types import SimpleNamespace

from exl3_rdna4.cache_persistence import DailyBudget, Persistence, WriteWindow, budgeted_disk_type, io_write_bytes, _atomic_json


class BudgetTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory(prefix='exl3-ledger-')
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)
        self.day = '2026-12-31'
        self.budget = DailyBudget(self.root, 100, clock=lambda: self.day)

    def test_persist_actual_bytes_and_share_limit(self):
        with self.budget.reserve() as window:
            self.assertEqual(window.capacity, 100)
            self.assertTrue(window.admit(70))
            self.assertFalse(window.admit(40))
            window.finish(70, 65)
            self.assertEqual(window.stats()['committed_cache_bytes'], 65)
            self.assertEqual(window.stats()['denied_payloads'], 1)
        shared = DailyBudget(self.root, 100, clock=lambda: self.day)
        with shared.reserve() as next_window:
            self.assertEqual(next_window.capacity, 35)
            self.assertTrue(next_window.admit(35))
            next_window.finish(35)
        record = json.loads((self.root/'daily.json').read_text())[self.day]
        self.assertEqual(record, {'charged':100, 'committed':65})

    def test_fail_closed_restart_lock_and_utc_day(self):
        with self.assertRaisesRegex(RuntimeError,'test interruption'):
            with self.budget.reserve() as window:
                with self.assertRaises(BlockingIOError):
                    with self.budget.reserve():
                        pass
                self.assertTrue(window.admit(40))
                raise RuntimeError('test interruption')
        with self.budget.reserve() as window:
            self.assertEqual(window.capacity, 0)
        self.day = '2027-01-01'
        with self.budget.reserve() as window:
            self.assertEqual(window.capacity, 100)
            self.day = '2027-01-02'
            self.assertFalse(window.admit(1))

    def test_disabled_interval_and_unchanged_do_not_touch_disk(self):
        disabled = DailyBudget(self.root, 0, clock=lambda: self.day)
        gen = SimpleNamespace(num_remaining_jobs=lambda: 0)
        policy = Persistence(gen, self.root, disabled, 500, 256, checkpoint_interval_s=60)
        self.assertEqual(policy.checkpoint(revision=1, reason='shutdown', now=0)['skipped'], 'disabled')
        policy.last_fully_persisted = 1
        self.assertEqual(policy.checkpoint(revision=1, reason='periodic', now=120)['skipped'], 'unchanged')
        self.assertEqual(policy.checkpoint(revision=2, reason='periodic', now=5)['skipped'], 'interval')
        self.assertEqual(list(self.root.iterdir()), [])


class DiskWriterTests(unittest.TestCase):
    def test_budget_checks_raw_payload_and_cleans_up_refusals(self):
        class FakeDisk:
            def __init__(self, read_threads=4):
                self._lock = threading.Lock()
                self.total_size = 480
                self.pending_pages = {b'a', b'b'}
                self.image_size = 80
                self.pages = {}
                self.states = {}
                self.tp_groups = []
                self.pending_states = {b'a': {}, b'b': {}}

            def _page_header(self, phash, prev_hash, crc):
                return b'h' * 10

            def has_page(self, phash):
                return phash in self.pages

            def _do_write_page(self, conn, phash, prev_hash, tokens_bytes, slot, events, size, markers):
                self.pages[phash] = {'size': 99}
                self.pending_pages.remove(phash)

            def _state_written(self, phash):
                del self.pending_states[phash]

            def _do_write_state(self, conn, phash, stashed, size, layout):
                self.states[phash] = {'size': 31}
                self._state_written(phash)

        native = SimpleNamespace(DiskPageCache=FakeDisk, PAGE_MAGIC=b'page', STATE_MAGIC=b'state',
                                 _HEADER=SimpleNamespace(size=2))
        window = WriteWindow('test', 131, lambda:'test')
        disk = budgeted_disk_type(native)(window=window)
        disk._do_write_page(None, b'a', None, b'data', 0, [], 120)
        disk._do_write_page(None, b'b', None, b'data', 1, [], 120)
        layout = {'image_size':20, 'header':b'head'}
        disk._do_write_state(None, b'a', {}, 120, layout)
        disk._do_write_state(None, b'b', {}, 120, layout)
        self.assertEqual(set(disk.pages), {b'a'})
        self.assertEqual(set(disk.states), {b'a'})
        self.assertEqual(disk.pending_pages, set())
        self.assertEqual(disk.pending_states, {})
        self.assertEqual(disk.total_size, 240)
        self.assertEqual(window.stats()['denied_payloads'], 1)
        self.assertEqual(window.stats()['committed_cache_bytes'], 130)


class _FakeTensor:
    def __init__(self, buf, dtype='long'):
        if isinstance(buf, memoryview):
            self._buf = buf
        elif isinstance(buf, bytearray):
            self._buf = memoryview(buf)
        else:
            self._buf = memoryview(bytearray(buf))
        self._dtype = dtype

    def clone(self):
        return _FakeTensor(self._buf, self._dtype)

    def numpy(self):
        return self

    def tobytes(self):
        return bytes(self._buf)

    def __len__(self):
        return len(self._buf)

    def __eq__(self, other):
        return isinstance(other, _FakeTensor) and self._buf.tobytes() == other._buf.tobytes() and self._dtype == other._dtype

    def __buffer__(self, view=None):
        return self._buf


class _FakeNumpy:
    @staticmethod
    def frombuffer(view):
        return _FakeTensor(view)

    @staticmethod
    def long(x):
        return x


class _FakeTorch:
    long = 'long'
    torch = _FakeNumpy

    @staticmethod
    def frombuffer(view, dtype=None):
        return _FakeNumpy.frombuffer(view)

    @staticmethod
    def long_(x):
        return x


class _FakeHeader:
    size = 8

    @staticmethod
    def unpack(b):
        hlen, tlen = struct.unpack("<II", b)
        return (hlen, tlen)

    @staticmethod
    def pack(hlen, tlen):
        return struct.pack("<II", hlen, tlen)


class _BaseDisk:
    """Fake upstream.DiskPageCache base."""
    def __init__(self, *args, read_threads=4, **kwargs):
        self._lock = threading.Lock()
        self.read_threads = read_threads
        self.total_size = 480
        self.image_size = 80
        self.local_bytes = 80
        self.pages = {}
        self.states = {}
        self.pending_pages = {b'a', b'b'}
        self.pending_states = {b'a': {}, b'b': {}}
        self.tp_groups = []
        self.metrics = {"page_reads": 0, "page_read_bytes": 0}
        self.max_promotions = 3

    def _page_path(self, phash):
        return f"/tmp/{phash.hex()}.page"

    def _page_header(self, phash, prev_hash, crc):
        return b'h' * 10

    def has_page(self, phash):
        return phash in self.pages

    def _stamp(self):
        return 1000

    def _read_missed(self):
        return None

    def _drop(self, kind, phash):
        self.pages.pop(phash, None)

    def read_page_into(self, phash, slab):
        return super().read_page_into(phash, slab) if False else b'default'

    def read_state(self, phash):
        return b'default'


class _NativeUpstream:
    DiskPageCache = _BaseDisk
    PAGE_MAGIC = b'page'
    STATE_MAGIC = b'state'
    _HEADER = _FakeHeader()
    torch = _FakeTorch


class ReadPageIntoTests(unittest.TestCase):
    def test_fast_read_single_open_and_metrics(self):
        phash = b'\x11' * 16
        slab = _FakeTensor(b'\x00' * 80)
        tokens = _FakeTensor(b'\x01\x02' * 4)

        class OpenCounter:
            calls = 0

            @staticmethod
            def patched_open(path, mode='r'):
                OpenCounter.calls += 1
                # Return a BytesIO-like file object
                buf = io.BytesIO()
                crc = zlib.crc32(memoryview(slab.numpy()), zlib.crc32(tokens.numpy().tobytes()))
                hdr = json.dumps({"phash": phash.hex(), "crc32": crc}).encode()
                buf.write(b'page')
                buf.write(struct.pack("<II", len(hdr), len(tokens.numpy().tobytes())))
                buf.write(hdr)
                buf.write(tokens.numpy().tobytes())
                buf.write(slab.numpy().tobytes())
                buf.seek(0)
                return buf

        disk = budgeted_disk_type(_NativeUpstream)('root', [], None, 100, fast_read=True)
        disk.pages[phash] = {"size": 99}

        with unittest.mock.patch('builtins.open', OpenCounter.patched_open):
            result = disk.read_page_into(phash, slab)

        self.assertEqual(OpenCounter.calls, 1)
        self.assertIsNotNone(result)
        self.assertEqual(disk.metrics["page_reads"], 1)
        self.assertEqual(disk.metrics["page_read_bytes"], disk.image_size)
        self.assertEqual(disk.restore_metrics["page_reads"], 1)
        self.assertGreater(disk.restore_metrics["page_read_wall_s"], 0)

    def test_fast_read_corruption_bad_magic(self):
        phash = b'\x11' * 16
        slab = _FakeTensor(b'\x00' * 80)

        class BadMagicOpen:
            calls = 0

            @staticmethod
            def patched_open(path, mode='r'):
                BadMagicOpen.calls += 1
                buf = io.BytesIO(b'XXXX' + b'\x00' * 20)
                return buf

        disk = budgeted_disk_type(_NativeUpstream)('root', [], None, 100, fast_read=True)
        disk.pages[phash] = {"size": 99}

        with unittest.mock.patch('builtins.open', BadMagicOpen.patched_open):
            result = disk.read_page_into(phash, slab)

        self.assertEqual(BadMagicOpen.calls, 1)
        self.assertIsNone(result)
        self.assertNotIn(phash, disk.pages)

    def test_fast_read_corruption_bad_phash(self):
        phash = b'\x11' * 16
        wrong_phash = b'\x22' * 16
        slab = _FakeTensor(b'\x00' * 80)

        class BadPHashOpen:
            @staticmethod
            def patched_open(path, mode='r'):
                buf = io.BytesIO()
                buf.write(b'page')
                buf.write(struct.pack("<II", 2, 0))
                buf.write(json.dumps({"phash": wrong_phash.hex()}).encode())
                buf.seek(0)
                return buf

        disk = budgeted_disk_type(_NativeUpstream)('root', [], None, 100, fast_read=True)
        disk.pages[phash] = {"size": 99}

        with unittest.mock.patch('builtins.open', BadPHashOpen.patched_open):
            result = disk.read_page_into(phash, slab)

        self.assertIsNone(result)
        self.assertNotIn(phash, disk.pages)

    def test_fast_read_corruption_bad_crc32(self):
        phash = b'\x11' * 16
        slab = _FakeTensor(b'\x00' * 80)
        tokens = _FakeTensor(b'\x01\x02' * 4)

        class BadCRCOpen:
            @staticmethod
            def patched_open(path, mode='r'):
                buf = io.BytesIO()
                crc = zlib.crc32(memoryview(slab.numpy()), zlib.crc32(tokens.numpy().tobytes()))
                hdr = json.dumps({"phash": phash.hex(), "crc32": crc ^ 0xFF}).encode()
                buf.write(b'page')
                buf.write(struct.pack("<II", len(hdr), len(tokens.numpy().tobytes())))
                buf.write(hdr)
                buf.write(tokens.numpy().tobytes())
                buf.write(slab.numpy().tobytes())
                buf.seek(0)
                return buf

        disk = budgeted_disk_type(_NativeUpstream)('root', [], None, 100, fast_read=True)
        disk.pages[phash] = {"size": 99}

        with unittest.mock.patch('builtins.open', BadCRCOpen.patched_open):
            result = disk.read_page_into(phash, slab)

        self.assertIsNone(result)
        self.assertNotIn(phash, disk.pages)

    def test_max_promotions_and_read_threads_wiring(self):
        disk = budgeted_disk_type(_NativeUpstream)('root', [], None, 100,
                                                    read_threads=8, max_promotions=5)
        self.assertEqual(disk.read_threads, 8)
        self.assertEqual(disk.max_promotions, 5)

        disk2 = budgeted_disk_type(_NativeUpstream)('root', [], None, 100,
                                                      read_threads=2, max_promotions=1)
        self.assertEqual(disk2.read_threads, 2)
        self.assertEqual(disk2.max_promotions, 3)


class PartialGPURamCheckpointTest(unittest.TestCase):
    """checkpoint() must flush GPU pages to disk BEFORE _checkpoint_ram,
    so RAM tail pages whose root ancestor is on GPU are not skipped."""

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory(prefix='exl3-ckpt-')
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)

    def test_tail_pages_persisted_when_root_is_on_gpu(self):
        """Root page is flushed to disk by flush_cache_to_disk; tail page in RAM
        must be written to disk because its parent is now present in disk.pages."""
        root_hash = b'\x01' * 16
        tail_hash = b'\x02' * 16

        # RAM entries: root (no parent) and tail (parent = root)
        entries = {
            root_hash: {
                'access_serial': 0,
                'prev_hash': None,
                'tokens': [1, 2, 3],
                'slot': 0,
                'pending': None,
            },
            tail_hash: {
                'access_serial': 1,
                'prev_hash': root_hash,
                'tokens': [4, 5, 6],
                'slot': 1,
                'pending': None,
            },
        }

        written = []

        class FakeDisk:
            def __init__(self):
                self.pages = {}
                self.pending_pages = set()
                self.metrics = {}
                self._flushed = False

            def has_page(self, phash):
                return phash in self.pages

            def write_page(self, phash, prev_hash, tokens, slot, events, is_root):
                self.pages[phash] = {'size': 99}
                written.append(phash)

            def flush(self):
                self._flushed = True

        disk = FakeDisk()

        class FakeGenerator:
            def __init__(self):
                self.cpu_page_cache = SimpleNamespace(entries=entries)
                self.disk_page_cache = None

            def num_remaining_jobs(self):
                return 0

            def flush_cache_to_disk(self, wait=True):
                # Simulates GPU root pages being flushed to the disk tier
                disk.pages[root_hash] = {'size': 99}
                return 1

            def get_cache_stats(self):
                return {'gpu_pages': 1}

        gen = FakeGenerator()
        budget = DailyBudget(self.root, 1000, clock=lambda: '2026-12-31')
        policy = Persistence(gen, self.root, budget, 1000, 256)

        @contextmanager
        def fake_attached(window=None):
            yield disk

        policy.attached = fake_attached

        fake_torch = SimpleNamespace(cuda=SimpleNamespace(synchronize=lambda: None))
        with unittest.mock.patch.dict(sys.modules, {'torch': fake_torch}):
            result = policy.checkpoint(revision=1, reason='shutdown', now=0)

        # Root was already on disk (flushed by flush_cache_to_disk)
        self.assertIn(root_hash, disk.pages)
        # Tail must have been written by _checkpoint_ram
        self.assertIn(tail_hash, disk.pages,
                      'RAM tail page was skipped — root page not in disk when _checkpoint_ram ran')
        self.assertIn(tail_hash, written)
        # Verify flush() was called on the disk
        self.assertTrue(disk._flushed, 'disk.flush() was not called')
        self.assertEqual(result['queued'], 1)


class CrossPlatformTests(unittest.TestCase):
    def test_io_write_bytes_returns_non_negative_int(self):
        val = io_write_bytes()
        self.assertIsInstance(val, int)
        self.assertGreaterEqual(val, 0)

    def test_atomic_json_and_reserve_without_optional_os_flags(self):
        with tempfile.TemporaryDirectory(prefix='exl3-xplat-') as tmp:
            root = Path(tmp)
            ledger = root / 'daily.json'

            # Simulate platforms lacking O_NOFOLLOW and O_DIRECTORY
            orig_nofollow = getattr(os, 'O_NOFOLLOW', None)
            orig_directory = getattr(os, 'O_DIRECTORY', None)
            try:
                if hasattr(os, 'O_NOFOLLOW'):
                    del os.O_NOFOLLOW
                if hasattr(os, 'O_DIRECTORY'):
                    del os.O_DIRECTORY

                # _atomic_json must succeed
                _atomic_json(ledger, {'2026-01-01': {'charged': 10, 'committed': 5}})
                self.assertTrue(ledger.exists())
                data = json.loads(ledger.read_text())
                self.assertEqual(data['2026-01-01']['charged'], 10)

                # DailyBudget.reserve must succeed
                budget = DailyBudget(root, 100, clock=lambda: '2026-01-01')
                with budget.reserve() as window:
                    self.assertEqual(window.capacity, 90)
                    self.assertTrue(window.admit(50))
                    window.finish(50)
            finally:
                if orig_nofollow is not None:
                    os.O_NOFOLLOW = orig_nofollow
                if orig_directory is not None:
                    os.O_DIRECTORY = orig_directory
