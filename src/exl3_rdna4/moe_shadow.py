#!/usr/bin/env python3
"""Passive shadow-mode MoE expert predictor and online residency simulator.

Safety & architectural guarantees:
- PASSIVE SHADOW MODE ONLY: never offloads, evicts, prefetches, prunes, or
  modifies routing/scheduling. All experts remain in their existing VRAM.
- Non-blocking: inference compacts trace batches and pushes them into a bounded
  queue (drop-on-full) processed by a dedicated spawned subprocess (default,
  zero Python GIL contention with inference) or optional background thread.
- Privacy: persists compact statistical state only; never stores prompts,
  tokens, or conversation text.
"""
from __future__ import annotations

from collections import OrderedDict
import gzip
import heapq
import json
import multiprocessing as mp
import os
from pathlib import Path
import queue
import tempfile
import threading
import time
from typing import Any

try:
    import numpy as np
except ImportError:  # pragma: no cover
    np = None  # type: ignore[assignment]

DEFAULT_EXPERT_SIZE_BYTES = 975 * 1024  # 998,400 bytes (~0.9521 MiB)
DEFAULT_NUM_LAYERS = 40
DEFAULT_NUM_EXPERTS = 256
DEFAULT_ACTIVE_EXPERTS = 8
DEFAULT_BUDGETS_GIB = (4.0, 6.0, 8.0)
DEFAULT_PCIE_GBPS = 10.2  # Measured RX 9070 XT pinned H2D (9.6-10.5 GB/s)
DEFAULT_STATE_PATH = Path.home() / ".local/state/exl3-rdna4/moe-shadow-state.json"
DEFAULT_MAX_DECODE_ROWS = 16

REUSE_BUCKET_LABELS = (
    "1",
    "2",
    "4",
    "8",
    "16",
    "32",
    "64",
    "128",
    "256",
    "512",
    "1024+",
)
_REUSE_BOUNDS = (1, 2, 4, 8, 16, 32, 64, 128, 256, 512)
WORKLOAD_KEYS = ("overall", "prefill", "decode", "speculative", "concurrent")


def _reuse_bucket_index(delta: int) -> int:
    for idx, bound in enumerate(_REUSE_BOUNDS):
        if delta <= bound:
            return idx
    return len(_REUSE_BOUNDS)


def _bounded_inc(table: dict[int, float], key: int, inc: float, cap: int) -> None:
    if key in table:
        table[key] += inc
        return
    table[key] = inc
    if len(table) > cap * 2:
        # Keep top `cap` heavy hitters to bound RAM.
        top = heapq.nlargest(cap, table.items(), key=lambda kv: (kv[1], -kv[0]))
        table.clear()
        table.update(top)


def _new_workload_stats() -> dict[str, int]:
    return {
        "dispatches": 0,
        "total_actual": 0,
        "total_predicted": 0,
        "prediction_hits": 0,
        "prediction_misses": 0,
        "unexpected_activations": 0,
        "cold_activations": 0,
    }


def _classify_workload(
    phase: str | None,
    rows: int,
    active_requests: int,
    is_speculative: bool,
    explicit_workload: str | None = None,
    max_decode_rows: int = DEFAULT_MAX_DECODE_ROWS,
) -> str:
    if explicit_workload in ("prefill", "decode", "speculative", "concurrent"):
        return explicit_workload
    if phase == "prefill" or rows > max_decode_rows:
        return "prefill"
    if active_requests > 1:
        return "concurrent"
    if is_speculative or rows > 1:
        return "speculative"
    return "decode"


def _compact_record(
    rec: dict[str, Any], num_experts: int
) -> tuple[str, str | None, int, bytes | tuple[int, ...]] | None:
    """Compact a trace record into a tiny picklable tuple on the inference thread."""
    layer_name = str(rec["layer"])
    phase = rec.get("phase")
    raw_experts = rec.get("experts", ())

    if np is not None and isinstance(raw_experts, np.ndarray):
        if raw_experts.size == 0:
            return None
        rows = int(raw_experts.shape[0]) if raw_experts.ndim >= 2 else 1
        arr = raw_experts.ravel()
        if arr.size > 64:
            arr = np.unique(arr)
        if num_experts <= 256:
            # Filter out-of-range values before uint8 cast to avoid wraparound.
            if arr.dtype != np.uint8:
                arr = arr[(arr >= 0) & (arr < num_experts)].astype(np.uint8, copy=False)
            return (layer_name, phase, rows, arr.tobytes())
        arr = arr[(arr >= 0) & (arr < num_experts)]
        return (layer_name, phase, rows, tuple(int(x) for x in arr.tolist()))

    if hasattr(raw_experts, "tolist"):
        raw_experts = raw_experts.tolist()
    if not raw_experts:
        return None
    if isinstance(raw_experts[0], (list, tuple)):
        rows = len(raw_experts)
        seen: dict[int, None] = {}
        for row in raw_experts:
            for e in row:
                ei = int(e)
                if 0 <= ei < num_experts:
                    seen[ei] = None
    else:
        rows = 1
        seen = {}
        for e in raw_experts:
            ei = int(e)
            if 0 <= ei < num_experts:
                seen[ei] = None
    if not seen:
        return None
    if num_experts <= 256:
        return (layer_name, phase, rows, bytes(seen.keys()))
    return (layer_name, phase, rows, tuple(seen.keys()))


class _StaticPinPolicy:
    def __init__(self, capacity: int, refresh_steps: int = 250) -> None:
        self.capacity = max(1, capacity)
        self.refresh_steps = max(1, refresh_steps)
        self.pinned: set[tuple[int, int]] = set()
        self.hits = 0
        self.misses = 0
        self.miss_bytes = 0
        self._last_refresh_step = -1

    def maybe_refresh(
        self,
        step: int,
        freq: list[list[int]],
        active_experts: list[list[int]] | None = None,
        force: bool = False,
    ) -> None:
        if not force and self._last_refresh_step >= 0 and (step - self._last_refresh_step) < self.refresh_steps:
            return
        self._last_refresh_step = step
        if active_experts is not None:
            candidates = [
                (freq[l_idx][e_idx], -l_idx, -e_idx, l_idx, e_idx)
                for l_idx, act in enumerate(active_experts)
                for e_idx in act
                if freq[l_idx][e_idx] > 0
            ]
        else:
            candidates = [
                (cnt, -l_idx, -e_idx, l_idx, e_idx)
                for l_idx, row in enumerate(freq)
                for e_idx, cnt in enumerate(row)
                if cnt > 0
            ]
        if not candidates:
            return
        top = heapq.nlargest(self.capacity, candidates)
        self.pinned = {(item[3], item[4]) for item in top}

    def step(self, layer_idx: int, actual: set[int], expert_size_bytes: int) -> None:
        hits = sum(1 for e in actual if (layer_idx, e) in self.pinned)
        misses = len(actual) - hits
        self.hits += hits
        self.misses += misses
        self.miss_bytes += misses * expert_size_bytes


class _LRUPolicy:
    def __init__(self, capacity: int) -> None:
        self.capacity = max(1, capacity)
        self.cache: OrderedDict[tuple[int, int], None] = OrderedDict()
        self.hits = 0
        self.misses = 0
        self.miss_bytes = 0

    def step(self, layer_idx: int, actual: set[int], expert_size_bytes: int) -> None:
        hits = 0
        misses = 0
        for e in actual:
            if (layer_idx, e) in self.cache:
                hits += 1
            else:
                misses += 1
        self.hits += hits
        self.misses += misses
        self.miss_bytes += misses * expert_size_bytes

        for e in actual:
            key = (layer_idx, e)
            if key in self.cache:
                self.cache.move_to_end(key)
            else:
                if len(self.cache) >= self.capacity:
                    self.cache.popitem(last=False)
                self.cache[key] = None


class _AdaptivePredictivePolicy:
    def __init__(
        self,
        capacity: int,
        pin_fraction: float = 0.5,
        prefetch_m: int = 4,
        refresh_steps: int = 250,
    ) -> None:
        self.capacity = max(1, capacity)
        self.pin_cap = int(self.capacity * pin_fraction)
        self.dyn_cap = max(0, self.capacity - self.pin_cap)
        self.prefetch_m = max(0, prefetch_m)
        self.refresh_steps = max(1, refresh_steps)
        self.pinned: set[tuple[int, int]] = set()
        self.dyn_lru: OrderedDict[tuple[int, int], None] = OrderedDict()
        self.prefetched_pending: set[tuple[int, int]] = set()
        self.hits = 0
        self.misses = 0
        self.miss_bytes = 0
        self.prefetch_issued = 0
        self.prefetch_hits = 0
        self.prefetch_bytes = 0
        self._last_refresh_step = -1

    def maybe_refresh(
        self,
        step: int,
        freq: list[list[int]],
        active_experts: list[list[int]] | None = None,
        force: bool = False,
    ) -> None:
        if self.pin_cap <= 0:
            return
        if not force and self._last_refresh_step >= 0 and (step - self._last_refresh_step) < self.refresh_steps:
            return
        self._last_refresh_step = step
        if active_experts is not None:
            candidates = [
                (freq[l_idx][e_idx], -l_idx, -e_idx, l_idx, e_idx)
                for l_idx, act in enumerate(active_experts)
                for e_idx in act
                if freq[l_idx][e_idx] > 0
            ]
        else:
            candidates = [
                (cnt, -l_idx, -e_idx, l_idx, e_idx)
                for l_idx, row in enumerate(freq)
                for e_idx, cnt in enumerate(row)
                if cnt > 0
            ]
        if not candidates:
            return
        top = heapq.nlargest(self.pin_cap, candidates)
        new_pinned = {(item[3], item[4]) for item in top}
        for key in new_pinned:
            if key in self.dyn_lru:
                self.dyn_lru.pop(key, None)
                self.prefetched_pending.discard(key)
        self.pinned = new_pinned

    def pre_observe_prefetch(
        self,
        layer_idx: int,
        predicted: list[int],
        expert_size_bytes: int,
    ) -> None:
        if self.dyn_cap <= 0 or self.prefetch_m <= 0:
            return
        issued = 0
        for e in predicted:
            if issued >= self.prefetch_m:
                break
            key = (layer_idx, e)
            if key in self.pinned or key in self.dyn_lru:
                continue
            if len(self.dyn_lru) >= self.dyn_cap:
                old, _ = self.dyn_lru.popitem(last=False)
                self.prefetched_pending.discard(old)
            self.dyn_lru[key] = None
            self.prefetched_pending.add(key)
            self.prefetch_issued += 1
            self.prefetch_bytes += expert_size_bytes
            issued += 1

    def step(
        self,
        layer_idx: int,
        actual: set[int],
        predicted: list[int],
        expert_size_bytes: int,
    ) -> None:
        self.pre_observe_prefetch(layer_idx, predicted, expert_size_bytes)

        hits = 0
        misses = 0
        for e in actual:
            key = (layer_idx, e)
            if key in self.pinned or key in self.dyn_lru:
                hits += 1
                if key in self.prefetched_pending:
                    self.prefetch_hits += 1
                    self.prefetched_pending.discard(key)
            else:
                misses += 1

        self.hits += hits
        self.misses += misses
        self.miss_bytes += misses * expert_size_bytes

        if self.dyn_cap <= 0:
            return
        for e in actual:
            key = (layer_idx, e)
            if key in self.pinned:
                continue
            if key in self.dyn_lru:
                self.dyn_lru.move_to_end(key)
            else:
                if len(self.dyn_lru) >= self.dyn_cap:
                    old, _ = self.dyn_lru.popitem(last=False)
                    self.prefetched_pending.discard(old)
                self.dyn_lru[key] = None


def _subprocess_worker_main(
    init_kwargs: dict[str, Any],
    data_queue: Any,
    ctrl_conn: Any,
    shared_counters: dict[str, Any],
) -> None:
    """Entry point for the spawned shadow predictor worker process."""
    predictor = MoEShadowPredictor(**init_kwargs, start_worker=False, use_subprocess=False)
    with shared_counters["total_dispatches"].get_lock():
        shared_counters["total_dispatches"].value = predictor.total_dispatches
    with shared_counters["disk_writes_count"].get_lock():
        shared_counters["disk_writes_count"].value = predictor.disk_writes_count
    with shared_counters["disk_bytes_written"].get_lock():
        shared_counters["disk_bytes_written"].value = predictor.disk_bytes_written

    def _sync_shared() -> None:
        with shared_counters["total_dispatches"].get_lock():
            shared_counters["total_dispatches"].value = predictor.total_dispatches
        with shared_counters["disk_writes_count"].get_lock():
            shared_counters["disk_writes_count"].value = predictor.disk_writes_count
        with shared_counters["disk_bytes_written"].get_lock():
            shared_counters["disk_bytes_written"].value = predictor.disk_bytes_written

    def _handle_ctrl() -> bool:
        """Process all pending control messages. Returns True if stop requested."""
        stop_req = False
        while ctrl_conn.poll(0):
            try:
                cmd, arg = ctrl_conn.recv()
            except EOFError:
                return True
            if cmd == "summary":
                ctrl_conn.send(predictor.summary())
            elif cmd == "flush":
                res = predictor.flush(force=bool(arg))
                _sync_shared()
                ctrl_conn.send(res)
            elif cmd == "predict_layer":
                layer_name, top_k = arg
                ctrl_conn.send(predictor.predict_layer(layer_name, top_k=top_k))
            elif cmd == "stop":
                stop_req = True
        return stop_req

    stop_requested = False
    while not stop_requested:
        if _handle_ctrl():
            stop_requested = True
            break
        try:
            item = data_queue.get(timeout=0.05)
        except queue.Empty:
            if predictor._maybe_flush():
                _sync_shared()
            continue

        if item is None:
            break

        # Drain current item and a small burst before re-checking control pipe.
        burst = 0
        while True:
            try:
                predictor._process_item(item)
                if predictor._maybe_flush():
                    _sync_shared()
                else:
                    with shared_counters["total_dispatches"].get_lock():
                        shared_counters["total_dispatches"].value = predictor.total_dispatches
            finally:
                with shared_counters["pending_batches"].get_lock():
                    shared_counters["pending_batches"].value = max(
                        0, shared_counters["pending_batches"].value - 1
                    )
            burst += 1
            if burst >= 16 or ctrl_conn.poll(0):
                break
            try:
                item = data_queue.get_nowait()
            except queue.Empty:
                break
            if item is None:
                stop_requested = True
                break

    # Drain any remaining queued batches before exiting.
    while True:
        try:
            item = data_queue.get_nowait()
        except queue.Empty:
            break
        if item is None:
            continue
        try:
            predictor._process_item(item)
        finally:
            with shared_counters["pending_batches"].get_lock():
                shared_counters["pending_batches"].value = max(
                    0, shared_counters["pending_batches"].value - 1
                )

    predictor.flush(force=False)
    _sync_shared()
    try:
        ctrl_conn.send(("final_summary", predictor.summary()))
    except (BrokenPipeError, EOFError, OSError):
        pass
    try:
        ctrl_conn.close()
    except OSError:
        pass


class MoEShadowPredictor:
    """Asynchronous passive shadow MoE predictor and online cache simulator."""

    def __init__(
        self,
        *,
        state_path: Path | str | None = DEFAULT_STATE_PATH,
        budgets_gib: tuple[float, ...] | list[float] = DEFAULT_BUDGETS_GIB,
        pcie_gbps: float = DEFAULT_PCIE_GBPS,
        expert_size_bytes: int = DEFAULT_EXPERT_SIZE_BYTES,
        num_layers: int = DEFAULT_NUM_LAYERS,
        num_experts: int = DEFAULT_NUM_EXPERTS,
        predict_k: int = DEFAULT_ACTIVE_EXPERTS,
        prefetch_m: int = 4,
        pin_fraction: float = 0.5,
        ewma_decay: float = 0.98,
        max_coact_per_expert: int = 12,
        max_trans_per_expert: int = 12,
        max_decode_rows: int = DEFAULT_MAX_DECODE_ROWS,
        queue_maxsize: int = 256,
        flush_interval_sec: float = 60.0,
        flush_every_steps: int = 500,
        pin_refresh_steps: int = 250,
        start_worker: bool = True,
        use_subprocess: bool = True,
    ) -> None:
        if pcie_gbps <= 0:
            raise ValueError("pcie_gbps must be positive")
        if expert_size_bytes <= 0:
            raise ValueError("expert_size_bytes must be positive")
        if not budgets_gib or any(b <= 0 for b in budgets_gib):
            raise ValueError("budgets_gib must contain positive GiB values")

        self.state_path = Path(state_path) if state_path is not None else None
        self.budgets_gib = tuple(float(b) for b in budgets_gib)
        self.pcie_gbps = float(pcie_gbps)
        self.expert_size_bytes = int(expert_size_bytes)
        self.num_layers = int(num_layers)
        self.num_experts = int(num_experts)
        self.predict_k = int(predict_k)
        self.prefetch_m = int(prefetch_m)
        self.pin_fraction = float(pin_fraction)
        self.ewma_decay = float(ewma_decay)
        self._decay_pow = [self.ewma_decay ** i for i in range(513)]
        self.max_coact_per_expert = int(max_coact_per_expert)
        self.max_trans_per_expert = int(max_trans_per_expert)
        self.max_decode_rows = int(max_decode_rows)
        self.queue_maxsize = int(queue_maxsize)
        self.flush_interval_sec = float(flush_interval_sec)
        self.flush_every_steps = int(flush_every_steps)
        self.pin_refresh_steps = int(pin_refresh_steps)
        self.use_subprocess = bool(use_subprocess and start_worker)

        self._lock = threading.Lock()
        self._ctrl_lock = threading.Lock()
        self._stop_event = threading.Event()
        self._stopped = False

        # Overhead & persistence counters (parent-side).
        self.batches_enqueued = 0
        self.batches_processed = 0
        self.dropped_batches = 0
        self.enqueue_time_ms_total = 0.0
        self.enqueue_time_ms_max = 0.0
        self.process_time_ms_total = 0.0
        self.process_time_ms_max = 0.0
        self._disk_writes_count = 0
        self._disk_bytes_written = 0
        self._dirty = False
        self._steps_since_flush = 0
        self._last_flush_monotonic = time.monotonic()
        self.last_flush_ts: float | None = None
        self._total_dispatches = 0
        self._last_summary: dict[str, Any] | None = None

        self._worker: threading.Thread | None = None
        self._proc: Any = None
        self._mp_queue: Any = None
        self._ctrl_parent: Any = None
        self._shared_counters: dict[str, Any] | None = None
        self._queue: queue.Queue[Any] | None = None

        if self.use_subprocess:
            ctx = mp.get_context("spawn")
            self._mp_queue = ctx.Queue(maxsize=self.queue_maxsize)
            self._ctrl_parent, ctrl_child = ctx.Pipe(duplex=True)
            self._shared_counters = {
                "total_dispatches": ctx.Value("q", 0),
                "pending_batches": ctx.Value("q", 0),
                "disk_writes_count": ctx.Value("q", 0),
                "disk_bytes_written": ctx.Value("q", 0),
            }
            init_kwargs = {
                "state_path": str(self.state_path) if self.state_path is not None else None,
                "budgets_gib": self.budgets_gib,
                "pcie_gbps": self.pcie_gbps,
                "expert_size_bytes": self.expert_size_bytes,
                "num_layers": self.num_layers,
                "num_experts": self.num_experts,
                "predict_k": self.predict_k,
                "prefetch_m": self.prefetch_m,
                "pin_fraction": self.pin_fraction,
                "ewma_decay": self.ewma_decay,
                "max_coact_per_expert": self.max_coact_per_expert,
                "max_trans_per_expert": self.max_trans_per_expert,
                "max_decode_rows": self.max_decode_rows,
                "queue_maxsize": self.queue_maxsize,
                "flush_interval_sec": self.flush_interval_sec,
                "flush_every_steps": self.flush_every_steps,
                "pin_refresh_steps": self.pin_refresh_steps,
            }
            self._proc = ctx.Process(
                target=_subprocess_worker_main,
                args=(init_kwargs, self._mp_queue, ctrl_child, self._shared_counters),
                name="exl3-moe-shadow",
                daemon=True,
            )
            self._proc.start()
            ctrl_child.close()
            # Initialize empty in-process attributes in case of fallback inspection.
            self.layer_names: list[str] = []
            self.layer_to_idx: dict[str, int] = {}
            self.freq: list[list[int]] = []
            self.max_freq: list[int] = []
            self.active_experts: list[list[int]] = []
            self.ewma: list[list[float]] = []
            self.last_step: list[list[int]] = []
            self.layer_step: list[int] = []
            self.reuse_hist: list[list[int]] = []
            self.coact: list[list[dict[int, float]]] = []
            self.trans: list[list[dict[int, float]]] = []
            self._last_active_at_layer: list[list[int]] = []
            self._prev_layer_idx: int | None = None
            self._prev_active_experts: list[int] = []
            self.sessions_count = 1
            self.total_steps = 0
            self.workloads: dict[str, dict[str, int]] = {}
            self._simulators: dict[float, dict[str, Any]] = {}
            return

        # In-process mode (thread worker or synchronous test mode).
        self._queue = queue.Queue(maxsize=self.queue_maxsize)
        self.layer_names = []
        self.layer_to_idx = {}
        self.freq = []
        self.max_freq = []
        self.active_experts = []
        self.ewma = []
        self.last_step = []
        self.layer_step = []
        self.reuse_hist = []
        self.coact = []
        self.trans = []
        self._last_active_at_layer = []
        self._prev_layer_idx = None
        self._prev_active_experts = []

        for _ in range(self.num_layers):
            self._append_layer_storage()

        self.sessions_count = 1
        self.total_steps = 0
        self.workloads = {k: _new_workload_stats() for k in WORKLOAD_KEYS}

        self._simulators = {}
        for b_gib in self.budgets_gib:
            cap = max(1, int(b_gib * (1024 ** 3)) // self.expert_size_bytes)
            self._simulators[b_gib] = {
                "capacity_experts": cap,
                "static_freq": _StaticPinPolicy(cap, refresh_steps=self.pin_refresh_steps),
                "lru": _LRUPolicy(cap),
                "adaptive_predictive": _AdaptivePredictivePolicy(
                    cap,
                    pin_fraction=self.pin_fraction,
                    prefetch_m=self.prefetch_m,
                    refresh_steps=self.pin_refresh_steps,
                ),
            }

        if self.state_path is not None and self.state_path.exists():
            self._load_state(self.state_path)

        if start_worker:
            self._worker = threading.Thread(target=self._worker_loop, name="exl3-moe-shadow", daemon=True)
            self._worker.start()

    @property
    def total_dispatches(self) -> int:
        if self._shared_counters is not None:
            return int(self._shared_counters["total_dispatches"].value)
        return self._total_dispatches

    @total_dispatches.setter
    def total_dispatches(self, value: int) -> None:
        self._total_dispatches = int(value)

    @property
    def disk_writes_count(self) -> int:
        if self._shared_counters is not None:
            return int(self._shared_counters["disk_writes_count"].value)
        return self._disk_writes_count

    @disk_writes_count.setter
    def disk_writes_count(self, value: int) -> None:
        self._disk_writes_count = int(value)

    @property
    def disk_bytes_written(self) -> int:
        if self._shared_counters is not None:
            return int(self._shared_counters["disk_bytes_written"].value)
        return self._disk_bytes_written

    @disk_bytes_written.setter
    def disk_bytes_written(self, value: int) -> None:
        self._disk_bytes_written = int(value)

    def _append_layer_storage(self) -> None:
        n = self.num_experts
        self.freq.append([0] * n)
        self.max_freq.append(0)
        self.active_experts.append([])
        self.ewma.append([0.0] * n)
        self.last_step.append([-1] * n)
        self.layer_step.append(0)
        self.reuse_hist.append([0] * len(REUSE_BUCKET_LABELS))
        self.coact.append([{} for _ in range(n)])
        self.trans.append([{} for _ in range(n)])
        self._last_active_at_layer.append([])

    def _ensure_layer(self, layer_name: str) -> int:
        idx = self.layer_to_idx.get(layer_name)
        if idx is not None:
            return idx
        idx = len(self.layer_names)
        self.layer_names.append(layer_name)
        self.layer_to_idx[layer_name] = idx
        while idx >= len(self.freq):
            self._append_layer_storage()
        return idx

    def submit_batch(
        self,
        records: list[dict[str, Any]],
        *,
        active_requests: int = 1,
        is_speculative: bool = False,
        workload: str | None = None,
    ) -> bool:
        """Non-blocking enqueue of a drained MoETrace batch. Never blocks inference."""
        if not records or self._stopped:
            return False
        t0 = time.perf_counter()
        compacted = []
        n_exp = self.num_experts
        for rec in records:
            c = _compact_record(rec, n_exp)
            if c is not None:
                compacted.append(c)
        if not compacted:
            return False

        item = (compacted, int(active_requests), bool(is_speculative), workload)
        accepted = True
        if self.use_subprocess and self._mp_queue is not None and self._shared_counters is not None:
            try:
                self._mp_queue.put_nowait(item)
                self.batches_enqueued += 1
                with self._shared_counters["pending_batches"].get_lock():
                    self._shared_counters["pending_batches"].value += 1
            except queue.Full:
                self.dropped_batches += 1
                accepted = False
        else:
            assert self._queue is not None
            try:
                self._queue.put_nowait(item)
                self.batches_enqueued += 1
            except queue.Full:
                self.dropped_batches += 1
                accepted = False

        dt_ms = (time.perf_counter() - t0) * 1e3
        self.enqueue_time_ms_total += dt_ms
        if dt_ms > self.enqueue_time_ms_max:
            self.enqueue_time_ms_max = dt_ms
        return accepted

    def process_batch_sync(
        self,
        records: list[dict[str, Any]],
        *,
        active_requests: int = 1,
        is_speculative: bool = False,
        workload: str | None = None,
    ) -> None:
        """Synchronously process a batch (primarily for deterministic unit testing)."""
        if self.use_subprocess:
            raise RuntimeError("process_batch_sync is only supported when use_subprocess=False")
        compacted = []
        for rec in records:
            c = _compact_record(rec, self.num_experts)
            if c is not None:
                compacted.append(c)
        if compacted:
            self._process_item((compacted, int(active_requests), bool(is_speculative), workload))

    def _worker_loop(self) -> None:
        assert self._queue is not None
        while True:
            try:
                item = self._queue.get(timeout=0.25)
            except queue.Empty:
                self._maybe_flush()
                if self._stop_event.is_set():
                    break
                continue
            if item is None:
                self._queue.task_done()
                break
            try:
                self._process_item(item)
                self._maybe_flush()
            finally:
                self._queue.task_done()
        self.flush(force=False)

    def _process_item(self, item: Any) -> None:
        t0 = time.perf_counter()
        if isinstance(item, dict):
            records = item["records"]
            active_requests = item["active_requests"]
            is_speculative = item["is_speculative"]
            explicit_workload = item.get("workload")
        else:
            records, active_requests, is_speculative, explicit_workload = item

        with self._lock:
            self.total_steps += 1
            self._steps_since_flush += 1
            for rec in records:
                self._observe_record(
                    rec,
                    active_requests=active_requests,
                    is_speculative=is_speculative,
                    explicit_workload=explicit_workload,
                )
            self.batches_processed += 1
            self._dirty = True

        dt_ms = (time.perf_counter() - t0) * 1e3
        self.process_time_ms_total += dt_ms
        if dt_ms > self.process_time_ms_max:
            self.process_time_ms_max = dt_ms

    def _extract_experts(self, raw_experts: Any) -> tuple[list[int], int]:
        """Extract unique valid expert IDs and row count from list, bytes, tuple, or ndarray."""
        if isinstance(raw_experts, bytes):
            # Compacted uint8 bytes; caller provides rows.
            return list(dict.fromkeys(raw_experts)), 1
        if isinstance(raw_experts, tuple):
            return list(dict.fromkeys(raw_experts)), 1
        if hasattr(raw_experts, "tolist"):
            raw_experts = raw_experts.tolist()
        if not raw_experts:
            return [], 0
        if isinstance(raw_experts[0], (list, tuple)):
            rows = len(raw_experts)
            flat = [int(e) for row in raw_experts for e in row]
        else:
            rows = 1
            flat = [int(e) for e in raw_experts]
        valid = [e for e in flat if 0 <= e < self.num_experts]
        return list(dict.fromkeys(valid)), rows

    def predict_layer(self, layer_name: str, *, top_k: int | None = None) -> list[int]:
        """Predict top-K expected experts for `layer_name` using only prior state."""
        if self.use_subprocess:
            res = self._ctrl_request("predict_layer", (layer_name, top_k), timeout=2.0)
            return res if isinstance(res, list) else []
        with self._lock:
            idx = self.layer_to_idx.get(layer_name)
            if idx is None:
                return []
            return self._predict_layer_idx(idx, top_k=top_k or self.predict_k)

    def _predict_layer_idx(self, layer_idx: int, *, top_k: int) -> list[int]:
        step = self.layer_step[layer_idx]
        if step == 0:
            return []

        freq_row = self.freq[layer_idx]
        ewma_row = self.ewma[layer_idx]
        last_row = self.last_step[layer_idx]
        decay_pow = self._decay_pow
        max_freq = self.max_freq[layer_idx] or 1
        inv_max_freq = 0.25 / max_freq
        scores: dict[int, float] = {}

        # 1. EWMA recency + normalized frequency (active experts only).
        for e in self.active_experts[layer_idx]:
            f = freq_row[e]
            dt = step - last_row[e] if last_row[e] >= 0 else step
            recency = ewma_row[e] * decay_pow[512 if dt > 512 else (0 if dt < 0 else dt)]
            scores[e] = recency + f * inv_max_freq

        # 2. Cross-layer conditional transition from layer-1 if consecutive.
        if self._prev_layer_idx is not None and self._prev_layer_idx == layer_idx - 1:
            trans_row = self.trans[self._prev_layer_idx]
            for pe in self._prev_active_experts:
                t_map = trans_row[pe]
                if not t_map:
                    continue
                row_total = sum(t_map.values())
                if row_total <= 0:
                    continue
                scale = 1.5 / row_total
                for ne, cnt in t_map.items():
                    scores[ne] = scores.get(ne, 0.0) + cnt * scale

        # 3. Same-layer co-activation from recent active experts at this layer.
        coact_row = self.coact[layer_idx]
        for re in self._last_active_at_layer[layer_idx]:
            c_map = coact_row[re]
            if not c_map:
                continue
            row_total = sum(c_map.values())
            if row_total <= 0:
                continue
            scale = 0.75 / row_total
            for oe, cnt in c_map.items():
                scores[oe] = scores.get(oe, 0.0) + cnt * scale

        if not scores:
            return []
        ranked = heapq.nlargest(top_k, scores.items(), key=lambda kv: (kv[1], -kv[0]))
        return [e for e, _ in ranked]

    def _observe_record(
        self,
        rec: dict[str, Any] | tuple[str, str | None, int, bytes | tuple[int, ...]],
        *,
        active_requests: int,
        is_speculative: bool,
        explicit_workload: str | None,
    ) -> None:
        if isinstance(rec, tuple):
            layer_name, phase, rows, raw_compact = rec
            if isinstance(raw_compact, bytes):
                actual_list = list(dict.fromkeys(raw_compact))
            else:
                actual_list = list(dict.fromkeys(raw_compact))
        else:
            layer_name = str(rec["layer"])
            phase = rec.get("phase")
            actual_list, rows = self._extract_experts(rec.get("experts", []))

        if not actual_list:
            return
        layer_idx = self._ensure_layer(layer_name)
        actual_set = set(actual_list)
        workload = _classify_workload(
            phase,
            rows,
            active_requests,
            is_speculative,
            explicit_workload,
            max_decode_rows=self.max_decode_rows,
        )

        # 1. Predict BEFORE observing actual_set (zero lookahead leakage).
        predicted = self._predict_layer_idx(layer_idx, top_k=self.predict_k)
        pred_set = set(predicted)

        hits = len(pred_set & actual_set)
        misses = len(actual_set - pred_set)
        unexpected = misses
        freq_row = self.freq[layer_idx]
        cold = sum(1 for e in actual_list if freq_row[e] == 0)

        for key in ("overall", workload):
            ws = self.workloads[key]
            ws["dispatches"] += 1
            ws["total_actual"] += len(actual_set)
            ws["total_predicted"] += len(pred_set)
            ws["prediction_hits"] += hits
            ws["prediction_misses"] += misses
            ws["unexpected_activations"] += unexpected
            ws["cold_activations"] += cold

        # 2. Step online shadow cache simulators BEFORE mutating frequency/state.
        for sim in self._simulators.values():
            sim["static_freq"].maybe_refresh(self._total_dispatches, self.freq, self.active_experts)
            sim["static_freq"].step(layer_idx, actual_set, self.expert_size_bytes)
            sim["lru"].step(layer_idx, actual_set, self.expert_size_bytes)
            sim["adaptive_predictive"].maybe_refresh(
                self._total_dispatches, self.freq, self.active_experts
            )
            sim["adaptive_predictive"].step(layer_idx, actual_set, predicted, self.expert_size_bytes)

        # 3. Now update statistical state with observed experts.
        step = self.layer_step[layer_idx]
        ewma_row = self.ewma[layer_idx]
        last_row = self.last_step[layer_idx]
        hist_row = self.reuse_hist[layer_idx]
        decay_pow = self._decay_pow
        act_list = self.active_experts[layer_idx]
        cur_max = self.max_freq[layer_idx]

        for e in actual_list:
            prev = last_row[e]
            if prev >= 0:
                delta = max(1, step - prev)
                hist_row[_reuse_bucket_index(delta)] += 1
                ewma_row[e] = ewma_row[e] * decay_pow[512 if delta > 512 else delta] + 1.0
            else:
                ewma_row[e] = 1.0
            nf = freq_row[e] + 1
            if nf == 1:
                act_list.append(e)
            freq_row[e] = nf
            if nf > cur_max:
                cur_max = nf
            last_row[e] = step
        self.max_freq[layer_idx] = cur_max

        # Skip O(K^2) pairwise co-activation / transition updates on large prefill chunks.
        if workload != "prefill" and len(actual_list) <= 32:
            coact_row = self.coact[layer_idx]
            for i, e1 in enumerate(actual_list):
                t1 = coact_row[e1]
                for j in range(i + 1, len(actual_list)):
                    e2 = actual_list[j]
                    _bounded_inc(t1, e2, 1.0, self.max_coact_per_expert)
                    _bounded_inc(coact_row[e2], e1, 1.0, self.max_coact_per_expert)

            if self._prev_layer_idx is not None and self._prev_layer_idx == layer_idx - 1:
                trans_row = self.trans[self._prev_layer_idx]
                for pe in self._prev_active_experts:
                    t_map = trans_row[pe]
                    for ne in actual_list:
                        _bounded_inc(t_map, ne, 1.0, self.max_trans_per_expert)

            self._last_active_at_layer[layer_idx] = actual_list
            self._prev_layer_idx = layer_idx
            self._prev_active_experts = actual_list
        else:
            self._prev_layer_idx = None
            self._prev_active_experts = []

        self.layer_step[layer_idx] = step + 1
        self._total_dispatches += 1

    def _maybe_flush(self) -> bool:
        if self.state_path is None or not self._dirty:
            return False
        now = time.monotonic()
        if (
            self._steps_since_flush >= self.flush_every_steps
            or (now - self._last_flush_monotonic) >= self.flush_interval_sec
        ):
            return self.flush(force=False)
        return False

    def flush(self, *, force: bool = True) -> bool:
        """Persist compact statistical state atomically to disk. Never saves text."""
        if self.use_subprocess:
            res = self._ctrl_request("flush", bool(force), timeout=5.0)
            return bool(res)
        if self.state_path is None:
            return False
        with self._lock:
            if not force and not self._dirty:
                return False
            payload = self._serialize_state_locked()
            self._dirty = False
            self._steps_since_flush = 0
            self._last_flush_monotonic = time.monotonic()

        self.state_path.parent.mkdir(parents=True, exist_ok=True)
        encoded = json.dumps(payload, separators=(",", ":")).encode("utf-8")
        if self.state_path.name.endswith(".gz"):
            encoded = gzip.compress(encoded, compresslevel=6)

        fd, tmp_name = tempfile.mkstemp(
            prefix=f".{self.state_path.name}.",
            suffix=".tmp",
            dir=str(self.state_path.parent),
        )
        try:
            with os.fdopen(fd, "wb") as fh:
                fh.write(encoded)
                fh.flush()
                os.fsync(fh.fileno())
            os.replace(tmp_name, self.state_path)
        except BaseException:
            try:
                os.unlink(tmp_name)
            except OSError:
                pass
            raise

        with self._lock:
            self._disk_writes_count += 1
            self._disk_bytes_written += len(encoded)
            self.last_flush_ts = time.time()
        return True

    def _serialize_state_locked(self) -> dict[str, Any]:
        layers_data = []
        cap_coact = self.max_coact_per_expert
        cap_trans = self.max_trans_per_expert
        for l_idx, name in enumerate(self.layer_names):
            freq_nz = {str(e): c for e, c in enumerate(self.freq[l_idx]) if c > 0}
            ewma_nz = {str(e): round(v, 4) for e, v in enumerate(self.ewma[l_idx]) if v > 0.0}
            last_nz = {str(e): s for e, s in enumerate(self.last_step[l_idx]) if s >= 0}
            coact_nz = {}
            for e, tbl in enumerate(self.coact[l_idx]):
                if tbl:
                    top = heapq.nlargest(cap_coact, tbl.items(), key=lambda kv: (kv[1], -kv[0]))
                    coact_nz[str(e)] = {str(k): round(v, 4) for k, v in top}
            trans_nz = {}
            for e, tbl in enumerate(self.trans[l_idx]):
                if tbl:
                    top = heapq.nlargest(cap_trans, tbl.items(), key=lambda kv: (kv[1], -kv[0]))
                    trans_nz[str(e)] = {str(k): round(v, 4) for k, v in top}
            layers_data.append(
                {
                    "name": name,
                    "step": self.layer_step[l_idx],
                    "freq": freq_nz,
                    "ewma": ewma_nz,
                    "last_step": last_nz,
                    "reuse_hist": list(self.reuse_hist[l_idx]),
                    "coact": coact_nz,
                    "trans": trans_nz,
                }
            )
        return {
            "version": 1,
            "sessions_count": self.sessions_count,
            "total_steps": self.total_steps,
            "total_dispatches": self._total_dispatches,
            "workloads": {k: dict(v) for k, v in self.workloads.items()},
            "layers": layers_data,
        }

    def _load_state(self, path: Path) -> None:
        try:
            raw = path.read_bytes()
            if path.name.endswith(".gz") or raw[:2] == b"\x1f\x8b":
                raw = gzip.decompress(raw)
            data = json.loads(raw.decode("utf-8"))
        except (OSError, json.JSONDecodeError, EOFError, zlib_error()):
            return
        if not isinstance(data, dict) or data.get("version") != 1:
            return
        self.sessions_count = int(data.get("sessions_count", 0)) + 1
        self.total_steps = int(data.get("total_steps", 0))
        self._total_dispatches = int(data.get("total_dispatches", 0))

        saved_workloads = data.get("workloads", {})
        for k in WORKLOAD_KEYS:
            if isinstance(saved_workloads.get(k), dict):
                for metric in self.workloads[k]:
                    self.workloads[k][metric] = int(saved_workloads[k].get(metric, 0))

        for layer_obj in data.get("layers", []):
            name = layer_obj.get("name")
            if not isinstance(name, str):
                continue
            l_idx = self._ensure_layer(name)
            self.layer_step[l_idx] = int(layer_obj.get("step", 0))
            act = self.active_experts[l_idx]
            cur_max = 0
            for e_str, cnt in layer_obj.get("freq", {}).items():
                e = int(e_str)
                c = int(cnt)
                if 0 <= e < self.num_experts and c > 0:
                    self.freq[l_idx][e] = c
                    act.append(e)
                    if c > cur_max:
                        cur_max = c
            self.max_freq[l_idx] = cur_max
            for e_str, val in layer_obj.get("ewma", {}).items():
                e = int(e_str)
                if 0 <= e < self.num_experts:
                    self.ewma[l_idx][e] = float(val)
            for e_str, st in layer_obj.get("last_step", {}).items():
                e = int(e_str)
                if 0 <= e < self.num_experts:
                    self.last_step[l_idx][e] = int(st)
            hist = layer_obj.get("reuse_hist")
            if isinstance(hist, list) and len(hist) == len(REUSE_BUCKET_LABELS):
                self.reuse_hist[l_idx] = [int(x) for x in hist]
            for e_str, tbl in layer_obj.get("coact", {}).items():
                e = int(e_str)
                if 0 <= e < self.num_experts and isinstance(tbl, dict):
                    self.coact[l_idx][e] = {int(k): float(v) for k, v in tbl.items()}
            for e_str, tbl in layer_obj.get("trans", {}).items():
                e = int(e_str)
                if 0 <= e < self.num_experts and isinstance(tbl, dict):
                    self.trans[l_idx][e] = {int(k): float(v) for k, v in tbl.items()}

        # Warm static/adaptive pin sets from loaded frequencies without lookahead.
        for sim in self._simulators.values():
            sim["static_freq"].maybe_refresh(
                self._total_dispatches, self.freq, self.active_experts, force=True
            )
            sim["adaptive_predictive"].maybe_refresh(
                self._total_dispatches, self.freq, self.active_experts, force=True
            )

    def _ctrl_request(self, cmd: str, arg: Any, *, timeout: float = 2.0) -> Any:
        if self._ctrl_parent is None or self._proc is None or not self._proc.is_alive():
            return None
        with self._ctrl_lock:
            if self._ctrl_parent is None or not self._proc.is_alive():
                return None
            try:
                self._ctrl_parent.send((cmd, arg))
                if self._ctrl_parent.poll(timeout):
                    return self._ctrl_parent.recv()
            except (BrokenPipeError, EOFError, OSError):
                return None
        return None

    def estimated_ram_bytes(self) -> int:
        if self.use_subprocess:
            s = self.summary()
            return int(s.get("overhead", {}).get("estimated_ram_bytes", 0))
        with self._lock:
            n_layers = len(self.freq)
            base = n_layers * self.num_experts * 24
            coact_entries = sum(len(tbl) for row in self.coact for tbl in row)
            trans_entries = sum(len(tbl) for row in self.trans for tbl in row)
            return base + (coact_entries + trans_entries) * 48

    def _policy_report(self, name: str, pol: Any) -> dict[str, Any]:
        total = pol.hits + pol.misses
        miss_bytes = pol.miss_bytes
        pf_bytes = getattr(pol, "prefetch_bytes", 0)
        pf_issued = getattr(pol, "prefetch_issued", 0)
        pf_hits = getattr(pol, "prefetch_hits", 0)
        total_xfer = miss_bytes + pf_bytes
        bw_bytes_per_s = self.pcie_gbps * 1e9
        out: dict[str, Any] = {
            "policy": name,
            "hits": pol.hits,
            "misses": pol.misses,
            "hit_rate": round(pol.hits / total, 6) if total else None,
            "miss_bytes": miss_bytes,
            "miss_mib": round(miss_bytes / (1024 ** 2), 4),
            "stall_transfer_ms": round((miss_bytes / bw_bytes_per_s) * 1e3, 4),
            "total_transfer_bytes": total_xfer,
            "total_transfer_mib": round(total_xfer / (1024 ** 2), 4),
            "total_transfer_ms": round((total_xfer / bw_bytes_per_s) * 1e3, 4),
        }
        if name == "adaptive_predictive":
            out["prefetch_issued"] = pf_issued
            out["prefetch_hits"] = pf_hits
            out["prefetch_useful_rate"] = round(pf_hits / pf_issued, 6) if pf_issued else None
            out["prefetch_bytes"] = pf_bytes
            out["prefetch_mib"] = round(pf_bytes / (1024 ** 2), 4)
        return out

    def _merge_parent_overhead(self, child_summary: dict[str, Any]) -> dict[str, Any]:
        enq_n = max(1, self.batches_enqueued + self.dropped_batches)
        pending = (
            int(self._shared_counters["pending_batches"].value)
            if self._shared_counters is not None
            else 0
        )
        child_summary["queue"] = {
            "maxsize": self.queue_maxsize,
            "qsize": pending,
            "batches_enqueued": self.batches_enqueued,
            "batches_processed": child_summary.get("queue", {}).get("batches_processed", 0),
            "dropped_batches": self.dropped_batches,
        }
        ov = dict(child_summary.get("overhead", {}))
        ov["enqueue_time_ms_total"] = round(self.enqueue_time_ms_total, 4)
        ov["enqueue_time_ms_mean"] = round(self.enqueue_time_ms_total / enq_n, 4)
        ov["enqueue_time_ms_max"] = round(self.enqueue_time_ms_max, 4)
        ov["subprocess_mode"] = True
        child_summary["overhead"] = ov
        return child_summary

    def summary(self) -> dict[str, Any]:
        if self.use_subprocess:
            res = self._ctrl_request("summary", None, timeout=2.0)
            if isinstance(res, dict):
                self._last_summary = self._merge_parent_overhead(res)
                return self._last_summary
            if self._last_summary is not None:
                return self._merge_parent_overhead(dict(self._last_summary))
            return {
                "enabled": True,
                "passive_shadow_only": True,
                "total_dispatches": self.total_dispatches,
                "queue": {
                    "maxsize": self.queue_maxsize,
                    "qsize": 0,
                    "batches_enqueued": self.batches_enqueued,
                    "batches_processed": 0,
                    "dropped_batches": self.dropped_batches,
                },
                "overhead": {"subprocess_mode": True},
            }

        with self._lock:
            workloads_out = {}
            for key, ws in self.workloads.items():
                tp = ws["total_predicted"]
                ta = ws["total_actual"]
                workloads_out[key] = {
                    **ws,
                    "precision": round(ws["prediction_hits"] / tp, 6) if tp else None,
                    "recall": round(ws["prediction_hits"] / ta, 6) if ta else None,
                }

            hist_overall = [0] * len(REUSE_BUCKET_LABELS)
            for row in self.reuse_hist:
                for i, v in enumerate(row):
                    hist_overall[i] += v

            sims_out = []
            for b_gib, sim in self._simulators.items():
                sims_out.append(
                    {
                        "budget_gib": b_gib,
                        "capacity_experts": sim["capacity_experts"],
                        "policies": {
                            "static_freq": self._policy_report("static_freq", sim["static_freq"]),
                            "lru": self._policy_report("lru", sim["lru"]),
                            "adaptive_predictive": self._policy_report(
                                "adaptive_predictive", sim["adaptive_predictive"]
                            ),
                        },
                    }
                )

            ram_bytes = (
                len(self.freq) * self.num_experts * 24
                + (
                    sum(len(tbl) for row in self.coact for tbl in row)
                    + sum(len(tbl) for row in self.trans for tbl in row)
                )
                * 48
            )
            enq_n = max(1, self.batches_enqueued + self.dropped_batches)
            proc_n = max(1, self.batches_processed)

            # Per-layer unused / cold-expert headroom breakdown (strictly observational).
            total_experts = len(self.freq) * self.num_experts
            never_used = 0
            cold_01 = 0
            cold_05 = 0
            exp_mib = self.expert_size_bytes / (1024 ** 2)
            layer_totals = [sum(row) for row in self.freq]
            grand_total = sum(layer_totals)
            sorted_all: list[int] = []
            for row, ltot in zip(self.freq, layer_totals):
                for c in row:
                    sorted_all.append(c)
                    if c == 0:
                        never_used += 1
                    if ltot == 0 or c < 0.001 * ltot:
                        cold_01 += 1
                    if ltot == 0 or c < 0.005 * ltot:
                        cold_05 += 1
            sorted_all.sort(reverse=True)
            cov_curve = {}
            if grand_total > 0 and total_experts > 0:
                for pct in (50, 60, 70, 80, 85, 90):
                    keep_n = max(1, int(round(total_experts * pct / 100.0)))
                    cov_curve[f"top_{pct}pct"] = {
                        "resident_experts": keep_n,
                        "offloaded_experts": total_experts - keep_n,
                        "reclaimed_vram_mib": round((total_experts - keep_n) * exp_mib, 1),
                        "activation_coverage": round(sum(sorted_all[:keep_n]) / grand_total, 6),
                    }
            cold_analysis = {
                "total_experts": total_experts,
                "never_used_experts": never_used,
                "never_used_vram_mib": round(never_used * exp_mib, 1),
                "cold_lt_0_1pct_experts": cold_01,
                "cold_lt_0_1pct_vram_mib": round(cold_01 * exp_mib, 1),
                "cold_lt_0_5pct_experts": cold_05,
                "cold_lt_0_5pct_vram_mib": round(cold_05 * exp_mib, 1),
                "coverage_curve": cov_curve,
            }

            return {
                "enabled": True,
                "passive_shadow_only": True,
                "sessions_count": self.sessions_count,
                "total_steps": self.total_steps,
                "total_dispatches": self._total_dispatches,
                "layers_observed": len(self.layer_names),
                "queue": {
                    "maxsize": self.queue_maxsize,
                    "qsize": self._queue.qsize() if self._queue is not None else 0,
                    "batches_enqueued": self.batches_enqueued,
                    "batches_processed": self.batches_processed,
                    "dropped_batches": self.dropped_batches,
                },
                "overhead": {
                    "subprocess_mode": False,
                    "enqueue_time_ms_total": round(self.enqueue_time_ms_total, 4),
                    "enqueue_time_ms_mean": round(self.enqueue_time_ms_total / enq_n, 4),
                    "enqueue_time_ms_max": round(self.enqueue_time_ms_max, 4),
                    "process_time_ms_total": round(self.process_time_ms_total, 4),
                    "process_time_ms_mean": round(self.process_time_ms_total / proc_n, 4),
                    "process_time_ms_max": round(self.process_time_ms_max, 4),
                    "estimated_ram_bytes": ram_bytes,
                    "estimated_ram_mib": round(ram_bytes / (1024 ** 2), 4),
                },
                "persistence": {
                    "state_path": str(self.state_path) if self.state_path is not None else None,
                    "disk_writes_count": self._disk_writes_count,
                    "disk_bytes_written": self._disk_bytes_written,
                    "last_flush_ts": self.last_flush_ts,
                },
                "workloads": workloads_out,
                "reuse_histogram": {
                    "buckets": list(REUSE_BUCKET_LABELS),
                    "counts_overall": hist_overall,
                },
                "cold_expert_analysis": cold_analysis,
                "simulators": {
                    "pcie_gbps": self.pcie_gbps,
                    "expert_size_bytes": self.expert_size_bytes,
                    "budgets": sims_out,
                },
            }

    def wait_idle(self, timeout: float = 2.0) -> bool:
        """Wait for queued batches to drain (useful in tests)."""
        deadline = time.monotonic() + timeout
        if self.use_subprocess and self._shared_counters is not None:
            while self._shared_counters["pending_batches"].value > 0:
                if self._proc is not None and not self._proc.is_alive():
                    return False
                if time.monotonic() >= deadline:
                    return False
                time.sleep(0.005)
            return True

        assert self._queue is not None
        while self._queue.unfinished_tasks > 0:
            if time.monotonic() >= deadline:
                return False
            time.sleep(0.005)
        return True

    def stop(self, timeout: float = 5.0) -> None:
        """Signal worker shutdown, wait for drain, and flush dirty state."""
        if self._stopped:
            return
        self._stopped = True
        self._stop_event.set()

        if self.use_subprocess:
            if self._proc is not None and self._proc.is_alive():
                try:
                    if self._mp_queue is not None:
                        self._mp_queue.put_nowait(None)
                except (queue.Full, ValueError, OSError):
                    pass
                with self._ctrl_lock:
                    if self._ctrl_parent is not None:
                        try:
                            self._ctrl_parent.send(("stop", None))
                            if self._ctrl_parent.poll(timeout):
                                msg = self._ctrl_parent.recv()
                                if isinstance(msg, tuple) and msg[0] == "final_summary":
                                    self._last_summary = self._merge_parent_overhead(msg[1])
                        except (BrokenPipeError, EOFError, OSError):
                            pass
                self._proc.join(timeout=timeout)
                if self._proc.is_alive():
                    self._proc.terminate()
                    self._proc.join(timeout=1.0)
            if self._ctrl_parent is not None:
                try:
                    self._ctrl_parent.close()
                except OSError:
                    pass
            if self._mp_queue is not None:
                try:
                    self._mp_queue.close()
                    self._mp_queue.join_thread()
                except (OSError, ValueError):
                    pass
            return

        if self._worker is not None and self._worker.is_alive():
            assert self._queue is not None
            try:
                self._queue.put_nowait(None)
            except queue.Full:
                pass
            self._worker.join(timeout=timeout)
        self.flush(force=False)


def zlib_error() -> type[BaseException]:
    import zlib

    return zlib.error
