"""Persistent-agent swarm restoration optimizer for EXL3 on RDNA 4.

Provides four zero-overhead, independently reversible optimizations for scaling
to 50+ persistent 30K-token coding agents (1.5M+ aggregate context) on 6 active
GPU slots without full re-prefills:

1. **Per-agent superseding GDN checkpoint compaction**: keeps at most one
   exclusive tail checkpoint per persistent agent in ``RecurrentCache``
   (never pruning checkpoints shared with another agent), shrinking 50×30K
   lossless GDN RAM from ~11 GiB down to ~1.56 GiB (~0.84 GiB compressed).
2. **Off-loop page-hash precomputation**: hashes 30K-token prompts on HTTP
   worker threads and reuses the precomputed hashes inside ``Sequence.prepare``
   so the single generator loop never stalls on Python blake2b loops.
3. **Dedicated async restore stream**: enqueues ``CPUPageCache.fetch`` H2D DMA
   and GDN checkpoint uploads onto a dedicated CUDA/HIP ``restore_stream``
   ordered cleanly via GPU events against dying-page D2H evictions and compute
   kernels, overlapping PCIe DMA with ongoing decode/prefill of other streams.
4. **Exact retained-context & restore-phase telemetry**: reports deduplicated
   VRAM + RAM retained KV tokens, genuine cached restorations vs full
   re-prefills, and per-phase latency breakdowns.
"""
from __future__ import annotations

import os
import threading
import time
from typing import Any

_TRUTHY = frozenset(("1", "true", "yes", "on"))
_MIB = float(1 << 20)


def _env_truthy(name: str, default: bool = True) -> bool:
    raw = os.environ.get(name)
    if raw is None:
        return default
    return str(raw).strip().lower() in _TRUTHY


def _is_content_hash(h: Any) -> bool:
    return isinstance(h, (bytes, bytearray)) and len(h) >= 8 and h[:8] != b"\x00" * 8


def _get_page_size(pagetable: Any = None) -> int:
    if pagetable is not None:
        ps = getattr(pagetable, "page_size", None)
        if isinstance(ps, int) and ps > 0:
            return ps
    try:
        from exllamav3.constants import PAGE_SIZE

        if isinstance(PAGE_SIZE, int) and PAGE_SIZE > 0:
            return PAGE_SIZE
    except Exception:
        pass
    return 256


class SwarmRestoreManager:
    """Manages per-agent GDN compaction, off-loop hashing, and async H2D restore."""

    def __init__(
        self,
        generator: Any,
        *,
        compact_agent_checkpoints: bool | None = None,
        async_restore_stream: bool | None = None,
        max_checkpoints_per_agent: int = 1,
        torch_module: Any = None,
    ) -> None:
        self.generator = generator
        self.compact_agent_checkpoints: bool = (
            _env_truthy("EXL3_SWARM_COMPACT_CKPTS", default=True)
            if compact_agent_checkpoints is None
            else bool(compact_agent_checkpoints)
        )
        self.async_restore_stream_enabled: bool = (
            _env_truthy("EXL3_SWARM_ASYNC_RESTORE", default=True)
            if async_restore_stream is None
            else bool(async_restore_stream)
        )
        self.max_checkpoints_per_agent: int = max(1, int(max_checkpoints_per_agent))
        self._torch = torch_module
        self._lock = threading.RLock()

        # Agent checkpoint ownership (only prune checkpoints exclusively owned by one agent).
        # agent_id -> ordered list of checkpoint hashes (oldest -> newest)
        self._agent_ckpts: dict[str, list[bytes]] = {}
        # checkpoint hash -> set of owning agent_ids
        self._ckpt_owners: dict[bytes, set[str]] = {}
        # id(job) -> snapshot of RecurrentCache keys that already existed before the job started
        self._job_preexisting_ckpts: dict[int, set[bytes]] = {}

        # Async restore stream state (lazily allocated on CUDA/HIP device)
        self._restore_stream: Any = None
        self._restore_device: Any = None
        self._tls = threading.local()

        # Hook bookkeeping for clean detach()
        self.attached: bool = False
        self._saved_pt_alloc: Any = None
        self._saved_cpu_fetch: Any = None
        self._saved_cpu_store: Any = None
        self._saved_start_jobs: Any = None

        # Telemetry counters
        self.checkpoints_superseded_total: int = 0
        self.checkpoints_superseded_bytes_total: int = 0
        self.prehashed_jobs_total: int = 0
        self.prehash_reuse_hits_total: int = 0
        self.hash_prep_ms_sum: float = 0.0
        self.async_restore_batches_total: int = 0
        self.async_restore_pages_total: int = 0
        self.async_restore_dma_ms_sum: float = 0.0
        self.async_restore_stream_joins_total: int = 0
        self.vram_hot_admissions_total: int = 0
        self.ram_warm_admissions_total: int = 0
        self.cold_prefill_admissions_total: int = 0

    def _get_torch(self) -> Any:
        if self._torch is not None:
            return self._torch
        try:
            import torch

            self._torch = torch
            return torch
        except Exception:
            return None

    def _discover_device(self) -> Any:
        if self._restore_device is not None:
            return self._restore_device
        cpu_tier = getattr(getattr(self.generator, "pagetable", None), "cpu_tier", None)
        devs = getattr(cpu_tier, "_devices", None)
        if devs:
            dev = devs[0]
            if getattr(dev, "type", None) == "cuda":
                self._restore_device = dev
                return dev
        cache = getattr(self.generator, "cache", None)
        layers = getattr(cache, "layers", None)
        if isinstance(layers, dict):
            for layer in layers.values():
                for attr in ("k", "v", "kc", "vc", "key_cache"):
                    t = getattr(layer, attr, None)
                    dev = getattr(t, "device", None)
                    if getattr(dev, "type", None) == "cuda":
                        self._restore_device = dev
                        return dev
        return None

    def _ensure_restore_stream(self) -> Any:
        if not self.async_restore_stream_enabled:
            return None
        if self._restore_stream is not None:
            return self._restore_stream
        torch = self._get_torch()
        if torch is None:
            return None
        cuda = getattr(torch, "cuda", None)
        if cuda is None or not callable(getattr(cuda, "is_available", None)) or not cuda.is_available():
            return None
        dev = self._discover_device()
        if dev is None:
            return None
        try:
            self._restore_stream = cuda.Stream(device=dev)
        except Exception:
            self._restore_stream = None
        return self._restore_stream

    @property
    def active_restore_stream(self) -> Any:
        """Return the dedicated async restore stream when active during job startup."""
        if getattr(self._tls, "in_alloc", False) and self.async_restore_stream_enabled:
            return self._ensure_restore_stream()
        return None

    def attach(self) -> "SwarmRestoreManager":
        """Attach lightweight hooks to ``pagetable``, ``cpu_tier``, and ``generator``."""
        with self._lock:
            if self.attached:
                return self
            pagetable = getattr(self.generator, "pagetable", None)
            if pagetable is not None and hasattr(pagetable, "allocate_pages"):
                self._saved_pt_alloc = pagetable.allocate_pages
                pagetable.allocate_pages = self._wrapped_allocate_pages
                cpu_tier = getattr(pagetable, "cpu_tier", None)
                if cpu_tier is not None and hasattr(cpu_tier, "fetch"):
                    self._saved_cpu_fetch = cpu_tier.fetch
                    cpu_tier.fetch = self._wrapped_cpu_fetch
                if cpu_tier is not None and hasattr(cpu_tier, "store"):
                    self._saved_cpu_store = cpu_tier.store
                    cpu_tier.store = self._wrapped_cpu_store
            if hasattr(self.generator, "iterate_start_jobs"):
                self._saved_start_jobs = self.generator.iterate_start_jobs
                self.generator.iterate_start_jobs = self._wrapped_iterate_start_jobs
            self.attached = True
        return self

    def detach(self) -> None:
        """Restore exact original methods on ``pagetable``, ``cpu_tier``, and ``generator``."""
        with self._lock:
            if not self.attached:
                return
            pagetable = getattr(self.generator, "pagetable", None)
            if pagetable is not None:
                if self._saved_pt_alloc is not None:
                    pagetable.allocate_pages = self._saved_pt_alloc
                cpu_tier = getattr(pagetable, "cpu_tier", None)
                if cpu_tier is not None:
                    if self._saved_cpu_fetch is not None:
                        cpu_tier.fetch = self._saved_cpu_fetch
                    if self._saved_cpu_store is not None:
                        cpu_tier.store = self._saved_cpu_store
            if self._saved_start_jobs is not None and hasattr(self.generator, "iterate_start_jobs"):
                self.generator.iterate_start_jobs = self._saved_start_jobs
            self._saved_pt_alloc = None
            self._saved_cpu_fetch = None
            self._saved_cpu_store = None
            self._saved_start_jobs = None
            self._tls.pending_ready_events = []
            self._job_preexisting_ckpts.clear()
            self.attached = False

    def _tls_ready_events(self) -> list[Any]:
        ev_list = getattr(self._tls, "pending_ready_events", None)
        if ev_list is None:
            ev_list = []
            self._tls.pending_ready_events = ev_list
        return ev_list

    def on_job_admitted(self, job: Any) -> None:
        """Record which checkpoints along ``job`` already exist in ``RecurrentCache``.

        Ensures ``on_agent_turn_complete`` never drops pre-existing shared system
        prompt or anonymous checkpoints that were already cached before this turn.
        """
        rc = getattr(self.generator, "recurrent_cache", None)
        if rc is None:
            return
        try:
            existing = set(rc.keys()) if hasattr(rc, "keys") else set(rc)
        except Exception:
            existing = set()
        with self._lock:
            self._job_preexisting_ckpts[id(job)] = existing

    def on_job_aborted(self, job: Any) -> None:
        """Clean up pre-existing checkpoint snapshot for a cancelled/errored job."""
        with self._lock:
            self._job_preexisting_ckpts.pop(id(job), None)

    # ------------------------------------------------------------------
    # 1. Off-loop page-hash precomputation & reuse
    # ------------------------------------------------------------------
    def precompute_job_hashes(self, job: Any) -> list[bytes]:
        """Compute chained page hashes off the generator loop and bind O(1) reuse.

        Skips wrapping when multimodal embeddings or ``max_cached_pages`` are present
        so vision/indexed-embedding requests never alias KV pages across inputs.
        Returns the list of page hashes for ``job.sequences[0]`` (or ``[]``).
        """
        t0 = time.perf_counter()
        if getattr(job, "embeddings", None):
            return []
        seqs = getattr(job, "sequences", None)
        if not seqs or not isinstance(seqs, (list, tuple)):
            return []
        seq = seqs[0]
        if (
            getattr(seq, "indexed_embeddings", None)
            or getattr(seq, "mm_first_page", None) is not None
            or getattr(seq, "max_cached_pages", None) is not None
        ):
            return []
        existing = getattr(seq, "page_hashes", None)
        if isinstance(existing, list) and existing:
            return existing

        pagetable = getattr(self.generator, "pagetable", None)
        page_size = _get_page_size(pagetable)
        seq_ids = getattr(seq, "sequence_ids", None)
        if seq_ids is None or not hasattr(seq_ids, "torch_slice"):
            return []

        try:
            seq_len = len(seq_ids)
        except TypeError:
            return []
        context_pages = (seq_len - 1) // page_size
        if context_pages <= 0:
            hashes: list[bytes] = []
        else:
            try:
                from exllamav3.generator.pagetable import tensor_hash_checksum
            except Exception:
                return []
            hashes = []
            r_hash: bytes | None = None
            for i in range(context_pages):
                page_ids = seq_ids.torch_slice(i * page_size, (i + 1) * page_size)
                r_hash = tensor_hash_checksum(page_ids, r_hash)
                hashes.append(r_hash)

        dt_ms = (time.perf_counter() - t0) * 1000.0
        with self._lock:
            self.prehashed_jobs_total += 1
            self.hash_prep_ms_sum += dt_ms

        # Bind O(1) reuse wrapper on seq.prepare so generator.enqueue() skips re-hashing.
        orig_prepare = getattr(seq, "prepare", None)
        if callable(orig_prepare) and not getattr(seq, "_swarm_prehashed", False):
            pre_hashes = list(hashes)
            pre_unique = set(pre_hashes)
            pre_seq_len = seq_len
            mgr = self

            def _fast_prepare(has_prefix_token: bool, max_new_tokens: int):
                cur_len = len(seq.sequence_ids)
                if (
                    cur_len == pre_seq_len
                    and not has_prefix_token
                    and getattr(seq, "max_cached_pages", None) is None
                    and getattr(seq, "mm_first_page", None) is None
                    and not getattr(seq, "indexed_embeddings", None)
                ):
                    max_len = cur_len + max_new_tokens
                    total_pages = (max_len + page_size - 1) // page_size
                    seq.page_hashes = list(pre_hashes)
                    seq.new_unique_pages = total_pages - context_pages
                    with mgr._lock:
                        mgr.prehash_reuse_hits_total += 1
                    return set(pre_unique), seq.new_unique_pages
                return orig_prepare(has_prefix_token, max_new_tokens)

            seq._swarm_prehashed = True
            seq.prepare = _fast_prepare

        return hashes

    # ------------------------------------------------------------------
    # 2. Async dedicated-stream KV & GDN restoration
    # ------------------------------------------------------------------
    def _wrapped_cpu_store(self, page: Any, serial: int, protect: set | None = None) -> Any:
        assert self._saved_cpu_store is not None
        if getattr(self._tls, "in_alloc", False):
            pending = getattr(self._tls, "pending_fetches", None)
            if pending:
                pending_hashes = {h for h, _, _ in pending}
                protect = pending_hashes if protect is None else (set(protect) | pending_hashes)
        return self._saved_cpu_store(page, serial, protect)

    def _wrapped_cpu_fetch(self, phash: bytes, page_index: int, serial: int) -> Any:
        assert self._saved_cpu_fetch is not None
        if not getattr(self._tls, "in_alloc", False):
            return self._saved_cpu_fetch(phash, page_index, serial)

        rstream = self._ensure_restore_stream()
        torch = self._get_torch()
        if rstream is None or torch is None:
            return self._saved_cpu_fetch(phash, page_index, serial)

        cpu_tier = getattr(getattr(self.generator, "pagetable", None), "cpu_tier", None)
        entries = getattr(cpu_tier, "entries", None) if cpu_tier is not None else None
        # Fast batched path: defer H2D copy until end of allocate_pages() so all
        # ~117 pages flush in ONE stream context switch after ONE compute->restore fence.
        if isinstance(entries, dict) and phash in entries:
            entry = entries[phash]
            pending = entry.get("pending")
            if pending is None:
                entry["access_serial"] = serial
                self._tls.pending_fetches.append((phash, page_index, serial))
                return entry

        # Fallback for pending disk-tier promotions or mock CPU tiers without entries dict.
        # Unconditionally fence compute_stream -> restore_stream to prevent WAR/WAW races
        # with prior-step kernels or dying-page D2H copies on reclaimed VRAM pages.
        dev = self._restore_device
        cstream = torch.cuda.current_stream(dev)
        ev_compute = torch.cuda.Event()
        ev_compute.record(cstream)
        rstream.wait_event(ev_compute)
        t0 = time.perf_counter()
        with torch.cuda.stream(rstream):
            res = self._saved_cpu_fetch(phash, page_index, serial)
        if res is not None:
            dt_ms = (time.perf_counter() - t0) * 1000.0
            with self._lock:
                self.async_restore_pages_total += 1
                self.async_restore_dma_ms_sum += dt_ms
            ev_ready = torch.cuda.Event()
            ev_ready.record(rstream)
            self._tls_ready_events().append(ev_ready)
        return res

    def _flush_pending_fetches(self) -> int:
        fetches = getattr(self._tls, "pending_fetches", None)
        if not fetches:
            return 0
        self._tls.pending_fetches = []
        assert self._saved_cpu_fetch is not None
        rstream = self._ensure_restore_stream()
        torch = self._get_torch()
        if rstream is None or torch is None:
            for phash, page_index, serial in fetches:
                if self._saved_cpu_fetch(phash, page_index, serial) is None:
                    raise RuntimeError("Deferred CPUPageCache fetch failed: page disappeared before flush")
            return len(fetches)

        # Unconditionally fence compute_stream -> restore_stream before H2D writes so
        # prior-step kernels or cross-job D2H evictions on reclaimed pages complete first.
        dev = self._restore_device
        cstream = torch.cuda.current_stream(dev)
        ev_compute = torch.cuda.Event()
        ev_compute.record(cstream)
        rstream.wait_event(ev_compute)

        t0 = time.perf_counter()
        flushed = 0
        with torch.cuda.stream(rstream):
            for phash, page_index, serial in fetches:
                if self._saved_cpu_fetch(phash, page_index, serial) is None:
                    raise RuntimeError("Deferred CPUPageCache fetch failed: page evicted before flush")
                flushed += 1
        dt_ms = (time.perf_counter() - t0) * 1000.0
        if flushed > 0:
            ev_ready = torch.cuda.Event()
            ev_ready.record(rstream)
            self._tls_ready_events().append(ev_ready)
            with self._lock:
                self.async_restore_batches_total += 1
                self.async_restore_pages_total += flushed
                self.async_restore_dma_ms_sum += dt_ms
        return flushed

    def _join_pending_ready_events(self) -> None:
        ev_list = self._tls_ready_events()
        if not ev_list:
            return
        torch = self._get_torch()
        if torch is not None and self._restore_device is not None:
            cstream = torch.cuda.current_stream(self._restore_device)
            for ev in ev_list:
                cstream.wait_event(ev)
            with self._lock:
                self.async_restore_stream_joins_total += len(ev_list)
        ev_list.clear()

    def _wrapped_allocate_pages(self, *args: Any, **kwargs: Any) -> Any:
        assert self._saved_pt_alloc is not None
        self._tls.in_alloc = True
        self._tls.pending_fetches = []
        try:
            out = self._saved_pt_alloc(*args, **kwargs)
            self._flush_pending_fetches()
            return out
        finally:
            self._tls.pending_fetches = []
            self._tls.in_alloc = False
            if not getattr(self._tls, "in_start_jobs", False):
                self._join_pending_ready_events()

    def _wrapped_iterate_start_jobs(self, results: list) -> Any:
        assert self._saved_start_jobs is not None
        self._tls.in_start_jobs = True
        rstream = self._ensure_restore_stream()
        prev_gdn_ctx = None
        if rstream is not None:
            try:
                from . import gdn_restore

                prev_gdn_ctx = gdn_restore.set_active_restore_stream(
                    rstream, self._tls_ready_events()
                )
            except Exception:
                prev_gdn_ctx = None
        try:
            out = self._saved_start_jobs(results)
        finally:
            self._tls.in_start_jobs = False
            if prev_gdn_ctx is not None:
                try:
                    from . import gdn_restore

                    gdn_restore.set_active_restore_stream(*prev_gdn_ctx)
                except Exception:
                    pass
            self._join_pending_ready_events()
        return out

    # ------------------------------------------------------------------
    # 3. Per-agent superseding GDN checkpoint compaction
    # ------------------------------------------------------------------
    def _release_checkpoint(self, rc: Any, key: bytes) -> int:
        if key not in rc:
            return 0
        popped = rc.pop(key, None)
        if popped is None:
            return 0
        size = int(popped.get("checkpoint_size", 0) or 0) if isinstance(popped, dict) else 0
        release_fn = getattr(rc, "_release", None)
        if callable(release_fn):
            try:
                release_fn(popped)
            except Exception:
                pass
        update_fn = getattr(rc, "update_total_size", None)
        if callable(update_fn):
            try:
                update_fn()
            except Exception:
                pass
        return size

    def on_agent_turn_complete(self, agent_id: str | None, job: Any) -> int:
        """Compact superseded intermediate/older GDN checkpoints for ``agent_id``.

        Keeps the agent's latest ``max_checkpoints_per_agent`` checkpoints (default: 1)
        in ``RecurrentCache`` and immediately releases older checkpoints that are
        exclusively owned by ``agent_id`` (never touching shared prefixes owned by
        other agents). Returns the number of checkpoints superseded.
        """
        if not self.compact_agent_checkpoints or not agent_id:
            return 0
        rc = getattr(self.generator, "recurrent_cache", None)
        if rc is None:
            return 0

        seqs = getattr(job, "sequences", None)
        if not seqs or not isinstance(seqs, (list, tuple)):
            return 0
        seq = seqs[0]

        # Collect candidate hashes along this job's chain (from allocated_pages or page_hashes).
        chain_hashes: list[bytes] = []
        alloc_pages = getattr(seq, "allocated_pages", None)
        if alloc_pages:
            for p in alloc_pages:
                ph = getattr(p, "phash", None)
                if _is_content_hash(ph):
                    chain_hashes.append(ph)
        if not chain_hashes:
            ph_list = getattr(seq, "page_hashes", None)
            if ph_list:
                chain_hashes = [h for h in ph_list if _is_content_hash(h)]
        if not chain_hashes:
            return 0

        # Identify every checkpoint along this job's chain currently present in RecurrentCache.
        present_on_chain = [h for h in chain_hashes if h in rc]
        if not present_on_chain:
            return 0

        latest_ckpt = present_on_chain[-1]
        intermediate_ckpts = present_on_chain[:-1]

        superseded = 0
        freed_bytes = 0
        with self._lock:
            # Prune stale ownership entries that RecurrentCache already evicted via LRU.
            prev_list = [h for h in self._agent_ckpts.get(agent_id, []) if h in rc]
            for h in list(self._ckpt_owners.keys()):
                if h not in rc:
                    self._ckpt_owners.pop(h, None)
            # Prune dead agents whose checkpoints were all evicted so _agent_ckpts never grows unbounded.
            if len(self._agent_ckpts) > 64:
                for aid in list(self._agent_ckpts.keys()):
                    if aid == agent_id:
                        continue
                    live_h = [h for h in self._agent_ckpts[aid] if h in rc]
                    if live_h:
                        self._agent_ckpts[aid] = live_h
                    else:
                        self._agent_ckpts.pop(aid, None)

            # Consume pre-existing checkpoint snapshot for this job (protects shared
            # system-prompt or anonymous checkpoints that existed before this turn started).
            preexisting = self._job_preexisting_ckpts.pop(id(job), None)

            # Register ownership of the latest checkpoint in strict MRU order (handles
            # conversation rewinds/edits where latest_ckpt was already in prev_list).
            if latest_ckpt in prev_list:
                prev_list.remove(latest_ckpt)
            prev_list.append(latest_ckpt)
            self._ckpt_owners.setdefault(latest_ckpt, set()).add(agent_id)

            # Candidate checkpoints to supersede:
            #   (a) intermediate prefill checkpoints newly created by THIS turn (never
            #       pre-existing shared/anonymous checkpoints, and never owned by others)
            #   (b) prior turn checkpoints for this agent beyond max_checkpoints_per_agent
            keep_set = set(prev_list[-self.max_checkpoints_per_agent :])
            keep_set.add(latest_ckpt)

            to_drop: list[bytes] = []
            for h in intermediate_ckpts:
                if h in keep_set:
                    continue
                owners = self._ckpt_owners.get(h)
                if owners and owners != {agent_id}:
                    continue
                # If a checkpoint already existed before this turn started and was NOT
                # explicitly owned by this agent, preserve it (shared prefix / anonymous).
                if preexisting is not None and h in preexisting and owners != {agent_id}:
                    continue
                to_drop.append(h)

            for h in prev_list:
                if h not in keep_set and h not in to_drop:
                    owners = self._ckpt_owners.get(h, set())
                    owners.discard(agent_id)
                    if not owners:
                        self._ckpt_owners.pop(h, None)
                        to_drop.append(h)

            seen_drop: set[bytes] = set()
            for h in to_drop:
                if h in seen_drop or h in keep_set:
                    continue
                seen_drop.add(h)
                self._ckpt_owners.pop(h, None)
                freed = self._release_checkpoint(rc, h)
                if freed > 0 or h not in rc:
                    superseded += 1
                    freed_bytes += freed

            self._agent_ckpts[agent_id] = [h for h in prev_list if h in keep_set and h in rc]
            self.checkpoints_superseded_total += superseded
            self.checkpoints_superseded_bytes_total += freed_bytes

        return superseded

    def record_admission_tier(self, tier: str) -> None:
        with self._lock:
            if tier == "vram_hot":
                self.vram_hot_admissions_total += 1
            elif tier == "ram_warm":
                self.ram_warm_admissions_total += 1
            else:
                self.cold_prefill_admissions_total += 1

    # ------------------------------------------------------------------
    # 4. Exact retained-context & restore telemetry
    # ------------------------------------------------------------------
    def retained_context_snapshot(self) -> dict[str, Any]:
        """Compute exact deduplicated VRAM + RAM retained KV tokens and GDN state usage."""
        pagetable = getattr(self.generator, "pagetable", None)
        page_size = _get_page_size(pagetable)
        vram_hashes: set[bytes] = set()
        ram_hashes: set[bytes] = set()
        cpu_slots_max = 0
        cpu_slot_bytes = 0

        if pagetable is not None:
            for coll_name in ("referenced_pages", "unreferenced_pages"):
                coll = getattr(pagetable, coll_name, None)
                if isinstance(coll, dict):
                    try:
                        items = list(coll.items())
                    except RuntimeError:
                        items = []
                    for h, p in items:
                        if getattr(p, "kv_position", 0) == page_size and _is_content_hash(h):
                            vram_hashes.add(h)
            cpu_tier = getattr(pagetable, "cpu_tier", None)
            if cpu_tier is not None:
                entries = getattr(cpu_tier, "entries", None)
                if isinstance(entries, dict):
                    try:
                        keys = list(entries.keys())
                    except RuntimeError:
                        keys = []
                    for h in keys:
                        if _is_content_hash(h):
                            ram_hashes.add(h)
                cpu_slots_max = int(getattr(cpu_tier, "max_slots", 0) or 0)
                cpu_slot_bytes = int(getattr(cpu_tier, "slot_size", 0) or 0)

        unique_hashes = vram_hashes | ram_hashes
        rc = getattr(self.generator, "recurrent_cache", None)
        rc_count = len(rc) if rc is not None and hasattr(rc, "__len__") else 0
        rc_used_bytes = int(getattr(rc, "current_size", 0) or 0) if rc is not None else 0
        rc_max_bytes = int(getattr(rc, "max_size", 0) or 0) if rc is not None else 0
        rc_metrics = dict(getattr(rc, "metrics", {}) or {}) if rc is not None else {}

        return {
            "page_size": page_size,
            "vram_retained_pages": len(vram_hashes),
            "vram_retained_tokens": len(vram_hashes) * page_size,
            "ram_retained_pages": len(ram_hashes),
            "ram_retained_tokens": len(ram_hashes) * page_size,
            "ram_capacity_pages": cpu_slots_max,
            "ram_capacity_tokens": cpu_slots_max * page_size,
            "ram_slot_bytes": cpu_slot_bytes,
            "total_retained_unique_pages": len(unique_hashes),
            "total_retained_unique_tokens": len(unique_hashes) * page_size,
            "recurrent_checkpoints_active": rc_count,
            "recurrent_cache_used_mib": round(rc_used_bytes / _MIB, 2),
            "recurrent_cache_max_mib": round(rc_max_bytes / _MIB, 2),
            "recurrent_cache_metrics": rc_metrics,
        }

    def telemetry(self) -> dict[str, Any]:
        with self._lock:
            mean_hash_ms = (
                self.hash_prep_ms_sum / self.prehashed_jobs_total
                if self.prehashed_jobs_total > 0
                else 0.0
            )
            mean_dma_ms = (
                self.async_restore_dma_ms_sum / self.async_restore_batches_total
                if self.async_restore_batches_total > 0
                else 0.0
            )
            counters = {
                "attached": self.attached,
                "compact_agent_checkpoints": self.compact_agent_checkpoints,
                "max_checkpoints_per_agent": self.max_checkpoints_per_agent,
                "async_restore_stream_enabled": self.async_restore_stream_enabled,
                "async_restore_stream_active": self._restore_stream is not None,
                "tracked_agents": len(self._agent_ckpts),
                "checkpoints_superseded_total": self.checkpoints_superseded_total,
                "checkpoints_superseded_mib": round(self.checkpoints_superseded_bytes_total / _MIB, 2),
                "prehashed_jobs_total": self.prehashed_jobs_total,
                "prehash_reuse_hits_total": self.prehash_reuse_hits_total,
                "hash_prep_ms_mean": round(mean_hash_ms, 3),
                "async_restore_batches_total": self.async_restore_batches_total,
                "async_restore_pages_total": self.async_restore_pages_total,
                "async_restore_dma_ms_mean": round(mean_dma_ms, 3),
                "async_restore_stream_joins_total": self.async_restore_stream_joins_total,
                "admissions_by_tier": {
                    "vram_hot": self.vram_hot_admissions_total,
                    "ram_warm": self.ram_warm_admissions_total,
                    "cold": self.cold_prefill_admissions_total,
                },
            }
        counters["retained"] = self.retained_context_snapshot()
        return counters


def attach_swarm_restore_to_generator(
    generator: Any,
    *,
    compact_agent_checkpoints: bool | None = None,
    async_restore_stream: bool | None = None,
    max_checkpoints_per_agent: int = 1,
) -> SwarmRestoreManager:
    """Create and attach a :class:`SwarmRestoreManager` to an ExLlamaV3 ``Generator``."""
    mgr = SwarmRestoreManager(
        generator,
        compact_agent_checkpoints=compact_agent_checkpoints,
        async_restore_stream=async_restore_stream,
        max_checkpoints_per_agent=max_checkpoints_per_agent,
    )
    return mgr.attach()


__all__ = [
    "SwarmRestoreManager",
    "attach_swarm_restore_to_generator",
]
