"""Checkpoint-only policy layer for pinned ExLlamaV3 single-GPU text cache.

Never attach the disk tier during routine inference. The accounting unit is
serialized page/state file bytes, not SQLite metadata or SSD write amplification.
"""
from contextlib import contextmanager
from datetime import datetime, timezone
import ctypes
import errno
import json
import os
from pathlib import Path
import threading
import time
import zlib

try:
    import fcntl
except ImportError:
    fcntl = None

try:
    import msvcrt
except ImportError:
    msvcrt = None


def utc_day():
    return datetime.now(timezone.utc).date().isoformat()


class IO_COUNTERS(ctypes.Structure):
    _fields_ = [
        ("ReadOperationCount", ctypes.c_uint64),
        ("WriteOperationCount", ctypes.c_uint64),
        ("OtherOperationCount", ctypes.c_uint64),
        ("ReadTransferCount", ctypes.c_uint64),
        ("WriteTransferCount", ctypes.c_uint64),
        ("OtherTransferCount", ctypes.c_uint64),
    ]


def io_write_bytes():
    if os.name == "nt":
        try:
            counters = IO_COUNTERS()
            kernel32 = ctypes.windll.kernel32
            handle = kernel32.GetCurrentProcess()
            if not kernel32.GetProcessIoCounters(handle, ctypes.byref(counters)):
                return 0
            return counters.WriteTransferCount
        except (OSError, AttributeError):
            return 0
    else:
        try:
            with open('/proc/self/io', encoding='ascii') as stream:
                return next(int(s.split()[1]) for s in stream if s.startswith('write_bytes:'))
        except (OSError, AttributeError):
            return 0


class WriteWindow:
    def __init__(self, day, capacity, clock):
        self.day, self.capacity, self.clock = day, capacity, clock
        self.admitted = self.actual = self.unconfirmed = self.denied = 0
        self.lock = threading.Lock()

    def admit(self, bound):
        assert bound > 0
        with self.lock:
            if self.clock() != self.day or self.admitted+bound > self.capacity:
                self.denied += 1
                return False
            self.admitted += bound
            return True

    def finish(self, bound, actual=None):
        with self.lock:
            if actual is None:
                # A partial or uncertain write conservatively consumes its full reservation.
                self.unconfirmed += bound
            else:
                if not 0 < actual <= bound:
                    raise RuntimeError('upstream serializer exceeded its audited bound')
                self.actual += actual
                self.admitted -= bound - actual

    def stats(self):
        with self.lock:
            return dict(utc_day=self.day, reserved_bytes=self.capacity, committed_cache_bytes=self.actual,
                        unconfirmed_bytes_charged=self.unconfirmed, charged_bytes=self.admitted,
                        denied_payloads=self.denied)


def _lock_file_nonblocking(lockfile):
    if fcntl is not None:
        fcntl.flock(lockfile, fcntl.LOCK_EX | fcntl.LOCK_NB)
    elif msvcrt is not None:
        if os.fstat(lockfile.fileno()).st_size == 0:
            lockfile.write(" ")
            lockfile.flush()
        lockfile.seek(0)
        try:
            msvcrt.locking(lockfile.fileno(), msvcrt.LK_NBLCK, 1)
        except OSError as exc:
            if exc.errno in (errno.EACCES, errno.EDEADLK, errno.EAGAIN):
                raise BlockingIOError(errno.EAGAIN, "daily ledger lock is already held") from exc
            raise


def _unlock_file(lockfile):
    if fcntl is not None:
        fcntl.flock(lockfile, fcntl.LOCK_UN)
    elif msvcrt is not None:
        try:
            lockfile.seek(0)
            msvcrt.locking(lockfile.fileno(), msvcrt.LK_UNLCK, 1)
        except OSError:
            pass


def _atomic_json(path, obj):
    tmp = path.with_name('.budget.tmp')
    # Both files are in a single-owner 0700 directory under a locked ledger.
    flags = os.O_WRONLY | os.O_CREAT | os.O_TRUNC | getattr(os, "O_NOFOLLOW", 0)
    fd = os.open(tmp, flags, 0o600)
    with os.fdopen(fd, 'w') as f:
        json.dump(obj, f, sort_keys=True)
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp, path)
    if hasattr(os, "O_DIRECTORY"):
        fd = os.open(path.parent, os.O_RDONLY | os.O_DIRECTORY)
        try:
            os.fsync(fd)
        finally:
            os.close(fd)


class DailyBudget:
    """One UTC quota shared across run directories; a crash retains the reservation."""
    def __init__(self, directory, limit_bytes, clock=utc_day):
        self.root = Path(directory)
        self.limit = limit_bytes
        self.clock = clock
        if not isinstance(limit_bytes, int) or limit_bytes < 0:
            raise ValueError('invalid daily write limit')

    @contextmanager
    def reserve(self):
        if os.name != "nt":
            if self.root.is_symlink() or not self.root.is_dir() or self.root.stat().st_mode & 0o077:
                raise PermissionError('daily ledger requires an owner-only directory')
        else:
            if self.root.is_symlink() or not self.root.is_dir():
                raise PermissionError('daily ledger requires an owner-only directory')
        ledger = self.root/'daily.json'
        day = self.clock()
        fd = os.open(self.root/'daily.lock', os.O_RDWR | os.O_CREAT | getattr(os, "O_NOFOLLOW", 0), 0o600)
        with os.fdopen(fd, 'a+') as lockfile:
            _lock_file_nonblocking(lockfile)
            try:
                if ledger.is_symlink():
                    raise PermissionError('symlinked daily ledger')
                data = json.loads(ledger.read_text()) if ledger.exists() else {}
                record = data.get(day, {'charged':0, 'committed':0})
                used, success = record['charged'], record['committed']
                if not isinstance(used, int) or not isinstance(success, int) or not 0 <= success <= used:
                    raise ValueError('invalid ledger; refusing to start disk writes')
                remaining = max(0, self.limit-used)
                window = WriteWindow(day, remaining, self.clock)
                if remaining:
                    data[day] = dict(charged=used+remaining, committed=success)
                    _atomic_json(ledger, data)
                try:
                    yield window
                except BaseException:
                    # A failed drain may leave an upstream writer active. Do not refund.
                    raise
                else:
                    if remaining:
                        out = window.stats()
                        data[day] = dict(charged=used+out['charged_bytes'],
                                         committed=success+out['committed_cache_bytes'])
                        _atomic_json(ledger, data)
            finally:
                _unlock_file(lockfile)


def budgeted_disk_type(upstream):
    """Override only a pinned runtime instance; no installed files are patched."""
    class BudgetedDisk(upstream.DiskPageCache):
        def __init__(self, *args, window=None, read_threads=4, fast_read=False, max_promotions=None, **kwargs):
            self.window = window
            super().__init__(*args, read_threads=read_threads, **kwargs)
            if self.tp_groups:
                raise RuntimeError('checkpoint policy supports single GPU only')
            if max_promotions is not None:
                self.max_promotions = max(self.max_promotions, int(max_promotions))
            self.fast_read = bool(fast_read)
            self.restore_metrics = {
                "page_read_wall_s": 0.0,
                "state_read_wall_s": 0.0,
                "page_reads": 0,
                "state_reads": 0,
            }

        def _can_write(self):
            return self.window is not None and self.window.capacity > 0 and super()._can_write()

        def _touch(self, meta, kind, phash):
            # Restoring does not repeatedly write SQLite recency records.
            meta['last_access'] = self._stamp()

        def _schedule_refresh(self):
            if self.window is not None:
                return super()._schedule_refresh()

        def read_page_into(self, phash, slab):
            t0 = time.perf_counter()
            try:
                if not self.fast_read:
                    result = super().read_page_into(phash, slab)
                    return result
                # fast_read: open the page file ONCE instead of calling _read_tokens and opening it again
                path = self._page_path(phash)
                try:
                    with open(path, "rb") as f:
                        if f.read(len(upstream.PAGE_MAGIC)) != upstream.PAGE_MAGIC:
                            raise ValueError("bad magic")
                        header_bytes = f.read(upstream._HEADER.size)
                        if len(header_bytes) != upstream._HEADER.size:
                            raise ValueError("short header read")
                        hlen, tlen = upstream._HEADER.unpack(header_bytes)
                        meta = json.loads(f.read(hlen))
                        if meta.get("phash") != phash.hex():
                            raise ValueError("bad header")
                        if getattr(self, "fingerprint", None) is not None and meta.get("fingerprint") != self.fingerprint:
                            raise ValueError("fingerprint mismatch")
                        if meta.get("image_size") is not None and meta.get("image_size") != self.image_size:
                            raise ValueError("image size mismatch")
                        tokens_bytes = f.read(tlen)
                        if len(tokens_bytes) != tlen:
                            raise ValueError("short tokens read")
                        tokens = upstream.torch.frombuffer(bytearray(tokens_bytes), dtype=upstream.torch.long).clone()
                        if slab is not None:
                            if f.readinto(memoryview(slab.numpy())) != self.local_bytes:
                                raise ValueError("short read")
                            crc = meta.get("crc32")
                            if crc is not None and zlib.crc32(memoryview(slab.numpy()), zlib.crc32(tokens.numpy().tobytes())) != crc:
                                raise ValueError("checksum mismatch")
                except (OSError, ValueError, KeyError, json.JSONDecodeError):
                    self._read_missed()
                    with self._lock:
                        if phash in self.pages:
                            self._drop("page", phash)
                    return None
                with self._lock:
                    if phash in self.pages:
                        self._touch(self.pages[phash], "page", phash)
                self.metrics["page_reads"] += 1
                self.metrics["page_read_bytes"] += self.image_size
                return tokens
            finally:
                self.restore_metrics["page_reads"] += 1
                self.restore_metrics["page_read_wall_s"] += time.perf_counter() - t0

        def read_state(self, phash):
            t0 = time.perf_counter()
            result = super().read_state(phash)
            self.restore_metrics["state_reads"] += 1
            self.restore_metrics["state_read_wall_s"] += time.perf_counter() - t0
            return result

        def rekey_state(self, old, new, stashed):
            if self.window is not None:
                return super().rekey_state(old, new, stashed)

        def _do_write_page(self, conn, phash, prev_hash, tokens_bytes, slot, events, size, markers=None):
            bound = (len(upstream.PAGE_MAGIC) + upstream._HEADER.size +
                     len(self._page_header(phash, prev_hash, 2**32 - 1)) + len(tokens_bytes) + self.image_size)
            if self.window is None or not self.window.admit(bound):
                with self._lock:
                    self.pending_pages.discard(phash)
                    self.total_size -= size
                return
            try:
                super()._do_write_page(conn, phash, prev_hash, tokens_bytes, slot, events, size, markers)
                actual = self.pages[phash]['size']
            except BaseException:
                self.window.finish(bound)
                raise
            self.window.finish(bound, actual)

        def _do_write_state(self, conn, phash, stashed, size, layout):
            bound = len(upstream.STATE_MAGIC)+upstream._HEADER.size+len(layout['header'])+layout['image_size']
            # The pending anchor may have been denied by the budget.
            if not self.has_page(phash) or self.window is None or not self.window.admit(bound):
                with self._lock:
                    self.total_size -= size
                    self._state_written(phash)
                return
            try:
                super()._do_write_state(conn, phash, stashed, size, layout)
                actual = self.states[phash]['size']
            except BaseException:
                self.window.finish(bound)
                raise
            self.window.finish(bound, actual)

        def flush(self):
            """Write any pending RAM tail pages queued by _checkpoint_ram before stats read."""
            parent_flush = getattr(super(), 'flush', None)
            if parent_flush:
                parent_flush()

    return BudgetedDisk


class Persistence:
    """GPU+RAM by default; caller explicitly opens a restart recovery window or checkpoints while idle."""
    def __init__(self, generator, root, budget, max_bytes, interval_tokens, checkpoint_interval_s=900,
                 read_threads=4, fast_read=False, max_promotions=None):
        self.gen, self.root, self.budget = generator, root, budget
        self.interval_tokens, self.max_bytes = interval_tokens, max_bytes
        self.checkpoint_interval_s = checkpoint_interval_s
        self.read_threads = read_threads
        self.fast_read = fast_read
        self.max_promotions = max_promotions
        self.last_attempt_at = None
        self.last_fully_persisted = None

    @contextmanager
    def attached(self, window=None):
        from exllamav3.generator import disk_cache as upstream

        g = self.gen
        tier, rc = g.cpu_page_cache, g.recurrent_cache
        if tier is None or tier.tp or g.disk_page_cache is not None or g.num_remaining_jobs():
            raise RuntimeError('disk attachment requires idle single-device RAM-first generator')
        if window is None and not any(p.is_dir() for p in Path(self.root).iterdir()):
            # Do not create an empty cache just to handle a startup miss.
            yield None
            return
        disk = budgeted_disk_type(upstream)(str(self.root), [g.cache]+([g.draft_cache] if g.draft_cache else []),
                                             tier, self.max_bytes, min_state_distance=self.interval_tokens,
                                             read_threads=self.read_threads, fast_read=self.fast_read,
                                             max_promotions=self.max_promotions, window=window)
        try:
            g.disk_page_cache = disk
            tier.attach_disk(disk)
            if rc is not None:
                rc.disk_tier = disk
                disk.recurrent_sides = {side:(m,c) for side,m,c,on in (
                    ('target',g.model,g.cache,g.target_recurrent),
                    ('draft',g.draft_model,g.draft_cache,g.draft_recurrent)) if on}
            yield disk
        finally:
            try:
                disk.close()
            finally:
                g.disk_page_cache = tier.disk_tier = None
                if rc is not None:
                    rc.disk_tier = None
                g._cache_stats_memo = (None, None)

    def _checkpoint_ram(self, disk):
        """Existing complete RAM pages, ordered ancestor-first; only text jobs may use this adapter."""
        tier = self.gen.cpu_page_cache
        entries = tier.entries
        offered = set()
        for tip in sorted(entries, key=lambda h: entries[h]['access_serial'], reverse=True):
            chain, seen = [], set()
            h = tip
            while h in entries and h not in offered and h not in seen and not disk.has_page(h):
                chain.append(h)
                seen.add(h)
                h = entries[h]['prev_hash']
            for key in reversed(chain):
                offered.add(key)
                e = entries[key]
                if e['pending'] is not None:
                    e['pending'].wait()
                if e.get('failed'):
                    continue
                parent = e['prev_hash']
                if parent is not None and not (disk.has_page(parent) or parent in disk.pending_pages):
                    continue  # missing even older ancestor: this RAM tail is not independently restorable
                disk.write_page(key, parent, e['tokens'], e['slot'], [], True)

    def checkpoint(self, *, revision, reason, now):
        """Call from inference owner while idle; revision changes when session transcripts change."""
        if reason not in ('periodic', 'shutdown') or self.gen.num_remaining_jobs():
            raise ValueError('checkpoint requires idle generator and a maintenance reason')
        if revision == self.last_fully_persisted:
            return {'reason':reason, 'skipped':'unchanged', 'committed_cache_bytes':0}
        if reason == 'periodic' and self.last_attempt_at is not None and now-self.last_attempt_at < self.checkpoint_interval_s:
            return {'reason':reason, 'skipped':'interval', 'committed_cache_bytes':0}
        self.last_attempt_at = now
        if not self.budget.limit:
            return {'reason':reason, 'skipped':'disabled', 'committed_cache_bytes':0}
        import torch

        process_before = io_write_bytes()
        with self.budget.reserve() as window:
            if not window.capacity:
                return {'reason':reason, 'skipped':'budget', 'committed_cache_bytes':0, **window.stats()}
            with self.attached(window) as disk:
                # CPU entries made with no disk attached have no disk-copy events.
                torch.cuda.synchronize()
                flushed = self.gen.flush_cache_to_disk(wait=True)
                self._checkpoint_ram(disk)
                if hasattr(disk, "flush"):
                    disk.flush()
                # Re-flush recurrent states whose anchor pages just landed from RAM
                flushed2 = self.gen.flush_cache_to_disk(wait=True)
                if isinstance(flushed, dict) and isinstance(flushed2, dict):
                    flushed = {
                        k: (flushed.get(k, 0) + flushed2.get(k, 0)) if isinstance(flushed.get(k), int) else flushed2.get(k, flushed.get(k))
                        for k in set(flushed) | set(flushed2)
                    }
                stats = self.gen.get_cache_stats()
        report = window.stats()
        if not (report['denied_payloads'] or report['unconfirmed_bytes_charged']
                or disk.metrics.get('write_errors') or disk.metrics.get('skipped_low_space')):
            self.last_fully_persisted = revision
        return dict(reason=reason, queued=flushed, engine_cache=stats,
                    process_write_bytes_delta=io_write_bytes()-process_before, **report)
