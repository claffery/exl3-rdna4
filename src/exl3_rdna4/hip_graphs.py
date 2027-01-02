"""Bucketed HIP Graph capture and replay engine for zero-sync RDNA 4 decode.

Decoupled from hard ``torch`` imports so orchestration, eligibility checks,
static arena staging, fallback guards, and telemetry can be unit-tested on CPU
while supporting real ``torch.cuda.CUDAGraph`` / HIP Graph APIs at runtime.

Environment variables:
    EXL3_HIP_GRAPH_DECODE   Opt-in master switch (default: ``0``).
    EXL3_HIP_GRAPH_BUCKETS  Comma-separated decode row buckets
                            (default: ``1,2,4,8,12,16``; aligned with Patch
                            ``0003`` R<=8 / R<=16 fast decode kernels).
    EXL3_HIP_GRAPH_WARMUP   Eager warmup steps per bucket before capture
                            (default: ``3``).
"""
from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from contextlib import nullcontext
from dataclasses import dataclass, field
import os
import threading
import time
from typing import Any, NamedTuple

DEFAULT_BUCKETS: tuple[int, ...] = (1, 2, 4, 8, 12, 16)
DEFAULT_WARMUP_STEPS: int = 3
MAX_CPP_RESIDENCY_POOL_SLOTS: int = 4096

ENV_ENABLE = "EXL3_HIP_GRAPH_DECODE"
ENV_BUCKETS = "EXL3_HIP_GRAPH_BUCKETS"
ENV_WARMUP = "EXL3_HIP_GRAPH_WARMUP"
ENV_MOE_OFFLOAD = "EXL3_MOE_OFFLOAD"
ENV_MOE_CPP_RESIDENCY = "EXL3_MOE_CPP_RESIDENCY"

_TRUTHY = frozenset(("1", "true", "yes", "on"))


def _env_truthy(name: str, default: bool = False, env: Mapping[str, str] | None = None) -> bool:
    src = os.environ if env is None else env
    raw = src.get(name)
    if raw is None:
        return default
    return str(raw).strip().lower() in _TRUTHY


def hip_graph_decode_enabled(env: Mapping[str, str] | None = None) -> bool:
    """Return True if ``EXL3_HIP_GRAPH_DECODE`` is explicitly enabled."""
    return _env_truthy(ENV_ENABLE, default=False, env=env)


def parse_bucket_sizes(
    raw: str | Sequence[int] | None = None,
    env: Mapping[str, str] | None = None,
) -> tuple[int, ...]:
    """Parse, validate, deduplicate, and sort bucket row sizes."""
    if raw is None:
        src = os.environ if env is None else env
        raw = src.get(ENV_BUCKETS, "")
    if isinstance(raw, str):
        parts = [p.strip() for p in raw.split(",") if p.strip()]
        if not parts:
            return DEFAULT_BUCKETS
        values = [int(p) for p in parts]
    else:
        values = [int(v) for v in raw]
    cleaned = sorted({v for v in values if v > 0})
    if not cleaned:
        raise ValueError("HIP graph bucket sizes must contain at least one positive integer")
    return tuple(cleaned)


def parse_warmup_steps(
    raw: str | int | None = None,
    env: Mapping[str, str] | None = None,
) -> int:
    """Parse non-negative eager warmup step count per bucket."""
    if raw is None:
        src = os.environ if env is None else env
        raw = src.get(ENV_WARMUP, "")
        if not str(raw).strip():
            return DEFAULT_WARMUP_STEPS
    steps = int(raw)
    if steps < 0:
        raise ValueError(f"HIP graph warmup steps must be >= 0, got {steps}")
    return steps


def round_up_bucket(num_rows: int, buckets: Sequence[int] = DEFAULT_BUCKETS) -> int | None:
    """Round ``num_rows`` up to the smallest configured bucket, or ``None`` if out of range."""
    if num_rows <= 0:
        return None
    for b in sorted(buckets):
        if num_rows <= b:
            return int(b)
    return None


class GraphEligibility(NamedTuple):
    """Result of decode HIP graph safety eligibility check."""

    eligible: bool
    reason: str


class BucketKey(NamedTuple):
    """Unique capture key for a decode graph bucket."""

    bucket_rows: int
    kv_mode: str
    mtp_rows: int

    def label(self) -> str:
        return f"R{self.bucket_rows}_{self.kv_mode}_mtp{self.mtp_rows}"


def check_decode_eligibility(
    *,
    num_rows: int,
    max_bucket: int = DEFAULT_BUCKETS[-1],
    tp: bool = False,
    is_prefill: bool = False,
    moe_offload: bool | None = None,
    moe_cpp_residency: bool | None = None,
    pool_slots: int | None = None,
    block_table_len: int | None = None,
    max_block_table_len: int | None = None,
    enabled: bool = True,
    env: Mapping[str, str] | None = None,
) -> GraphEligibility:
    """Check strict safety preconditions for HIP Graph decode capture/replay.

    Preconditions:
      - Graph decode enabled.
      - Single-GPU execution (``tp == False``).
      - Decode-only step (``is_prefill == False`` and ``0 < num_rows <= max_bucket``).
      - Zero-sync MoE guarantee: either ``EXL3_MOE_OFFLOAD=0`` (100% resident),
        or ``EXL3_MOE_CPP_RESIDENCY=1`` with ``1 <= pool_slots <= 4096``
        (matches Patch ``0011`` shared-memory protection mask limit).
      - Static block-table width within pre-allocated arena bounds.
    """
    if not enabled:
        return GraphEligibility(False, "hip_graphs_disabled")
    if tp:
        return GraphEligibility(False, "tp_not_supported")
    if is_prefill:
        return GraphEligibility(False, "prefill_step_excluded")
    if max_bucket <= 0:
        return GraphEligibility(False, "invalid_max_bucket")
    if num_rows <= 0:
        return GraphEligibility(False, "invalid_num_rows")
    if num_rows > max_bucket:
        return GraphEligibility(False, f"num_rows_exceeds_max_bucket:{num_rows}>{max_bucket}")

    offload_on = (
        _env_truthy(ENV_MOE_OFFLOAD, default=False, env=env)
        if moe_offload is None
        else bool(moe_offload)
    )
    if offload_on:
        cpp_residency_on = (
            _env_truthy(ENV_MOE_CPP_RESIDENCY, default=False, env=env)
            if moe_cpp_residency is None
            else bool(moe_cpp_residency)
        )
        if not cpp_residency_on:
            return GraphEligibility(False, "moe_python_offload_unsafe")
        if pool_slots is None or pool_slots <= 0:
            return GraphEligibility(False, "moe_pool_slots_invalid")
        if pool_slots > MAX_CPP_RESIDENCY_POOL_SLOTS:
            return GraphEligibility(
                False,
                f"moe_pool_slots_out_of_bounds:{pool_slots}>{MAX_CPP_RESIDENCY_POOL_SLOTS}",
            )

    if max_block_table_len is not None and max_block_table_len <= 0:
        return GraphEligibility(False, "invalid_max_block_table_len")
    if (
        block_table_len is not None
        and max_block_table_len is not None
        and block_table_len > max_block_table_len
    ):
        return GraphEligibility(
            False,
            f"block_table_exceeds_static_bound:{block_table_len}>{max_block_table_len}",
        )

    return GraphEligibility(True, "ok")


class _HostBuffer:
    """Pure-Python static row buffer used when running without ``torch``."""

    def __init__(self, shape: tuple[int, ...], fill_value: Any = 0, dtype: str = "int64") -> None:
        if not shape or any(dim <= 0 for dim in shape):
            raise ValueError(f"Invalid buffer shape: {shape!r}")
        self.shape = tuple(int(d) for d in shape)
        self.dtype = dtype
        self._rows: list[Any] = [
            _make_row(self.shape[1:], fill_value) for _ in range(self.shape[0])
        ]

    @property
    def ndim(self) -> int:
        return len(self.shape)

    def __len__(self) -> int:
        return self.shape[0]

    def __getitem__(self, idx: Any) -> Any:
        return self._rows[idx]

    def __setitem__(self, idx: Any, value: Any) -> None:
        self._rows[idx] = value

    def copy_rows_from(self, src: Sequence[Any], actual_rows: int) -> None:
        """Copy ``actual_rows`` rows from ``src`` into this pre-allocated buffer."""
        if actual_rows < 0 or actual_rows > self.shape[0]:
            raise ValueError(f"actual_rows={actual_rows} out of bounds for capacity {self.shape[0]}")
        if len(self.shape) == 1:
            for i in range(actual_rows):
                self._rows[i] = src[i]
        else:
            width = self.shape[1]
            for i in range(actual_rows):
                row = src[i]
                if len(row) > width:
                    raise ValueError(f"row width {len(row)} exceeds static buffer width {width}")
                dst_row = self._rows[i]
                for j in range(len(row)):
                    dst_row[j] = row[j]
                for j in range(len(row), width):
                    dst_row[j] = 0

    def pad_tail_rows(self, start_row: int, pad_value: Any = 0) -> None:
        """Fill rows ``[start_row : capacity)`` with ``pad_value`` in place."""
        if len(self.shape) == 1:
            for i in range(start_row, self.shape[0]):
                self._rows[i] = pad_value
        else:
            width = self.shape[1]
            for i in range(start_row, self.shape[0]):
                dst_row = self._rows[i]
                for j in range(width):
                    dst_row[j] = pad_value

    def slice_rows(self, actual_rows: int) -> list[Any]:
        """Return the first ``actual_rows`` rows."""
        if len(self.shape) == 1:
            return list(self._rows[:actual_rows])
        return [list(r) for r in self._rows[:actual_rows]]

    def tolist(self) -> list[Any]:
        if len(self.shape) == 1:
            return list(self._rows)
        return [list(r) for r in self._rows]


def _make_row(tail_shape: tuple[int, ...], fill_value: Any) -> Any:
    if not tail_shape:
        return fill_value
    if len(tail_shape) == 1:
        return [fill_value] * tail_shape[0]
    return [_make_row(tail_shape[1:], fill_value) for _ in range(tail_shape[0])]


def _is_torch_tensor(obj: Any) -> bool:
    cls = type(obj)
    return cls.__module__.startswith("torch") and hasattr(obj, "copy_") and hasattr(obj, "fill_")


def _copy_and_pad_buffer(
    dst: Any,
    src: Any,
    actual_rows: int,
    pad_value: Any = 0,
    *,
    non_blocking: bool = True,
) -> None:
    """In-place copy of first ``actual_rows`` rows and neutral padding of tail rows."""
    if isinstance(dst, _HostBuffer):
        dst.copy_rows_from(src, actual_rows)
        if actual_rows < dst.shape[0]:
            dst.pad_tail_rows(actual_rows, pad_value)
        return

    if _is_torch_tensor(dst):
        bucket_rows = int(dst.shape[0])
        if _is_torch_tensor(src):
            src_view = src[:actual_rows]
            if dst.ndim >= 2 and src_view.ndim >= 2:
                src_w = int(src_view.shape[1])
                dst_w = int(dst.shape[1])
                if src_w > dst_w:
                    raise ValueError(f"row width {src_w} exceeds static buffer width {dst_w}")
                dst[:actual_rows, :src_w].copy_(src_view, non_blocking=non_blocking)
                if src_w < dst_w:
                    dst[:actual_rows, src_w:].fill_(pad_value)
            else:
                dst[:actual_rows].copy_(src_view, non_blocking=non_blocking)
        else:
            import torch

            tmp = torch.as_tensor(src, dtype=dst.dtype, device=dst.device)
            _copy_and_pad_buffer(dst, tmp, actual_rows, pad_value, non_blocking=non_blocking)
            return
        if actual_rows < bucket_rows:
            dst[actual_rows:].fill_(pad_value)
        return

    # Generic list/sequence fallback for custom mock buffers.
    capacity = len(dst)
    for i in range(actual_rows):
        dst[i] = src[i]
    for i in range(actual_rows, capacity):
        dst[i] = pad_value


def _slice_buffer_rows(buf: Any, actual_rows: int) -> Any:
    if isinstance(buf, _HostBuffer):
        return buf.slice_rows(actual_rows)
    return buf[:actual_rows]


def _default_host_alloc(shape: tuple[int, ...], dtype: str = "int64") -> _HostBuffer:
    fill: Any = 0.0 if dtype.startswith("float") else 0
    return _HostBuffer(shape, fill_value=fill, dtype=dtype)


class StaticDecodeArena:
    """Pre-allocated static padded buffers for a single HIP graph decode bucket.

    Allocates once per ``(bucket_rows, kv_mode, mtp_rows)`` capture key. On
    every decode step, :meth:`stage_inputs` copies ``R_actual`` rows in-place
    and neutrally pads ``[R_actual : R_bucket)`` with zero allocations.
    """

    def __init__(
        self,
        bucket_rows: int,
        *,
        max_blocks: int = 256,
        vocab_size: int = 1,
        input_seq_len: int = 1,
        extra_shapes: Mapping[str, tuple[tuple[int, ...], str]] | None = None,
        alloc_fn: Callable[[tuple[int, ...], str], Any] | None = None,
    ) -> None:
        if bucket_rows <= 0:
            raise ValueError(f"bucket_rows must be > 0, got {bucket_rows}")
        if max_blocks <= 0:
            raise ValueError(f"max_blocks must be > 0, got {max_blocks}")
        if vocab_size <= 0:
            raise ValueError(f"vocab_size must be > 0, got {vocab_size}")
        if input_seq_len <= 0:
            raise ValueError(f"input_seq_len must be > 0, got {input_seq_len}")

        self.bucket_rows = int(bucket_rows)
        self.max_blocks = int(max_blocks)
        self.vocab_size = int(vocab_size)
        self.input_seq_len = int(input_seq_len)
        alloc = alloc_fn or _default_host_alloc

        token_shape = (
            (self.bucket_rows,)
            if self.input_seq_len == 1
            else (self.bucket_rows, self.input_seq_len)
        )
        self.input_ids: Any = alloc(token_shape, "int64")
        self.position_ids: Any = alloc(token_shape, "int64")
        self.cache_seqlens: Any = alloc((self.bucket_rows,), "int32")
        self.block_table: Any = alloc((self.bucket_rows, self.max_blocks), "int32")
        self.logits: Any = alloc((self.bucket_rows, self.vocab_size), "float32")
        self.extra_state: dict[str, Any] = {}
        if extra_shapes:
            for name, (shape, dtype) in extra_shapes.items():
                self.extra_state[name] = alloc(tuple(shape), str(dtype))

        self.last_actual_rows: int = 0
        self.stage_count: int = 0

    def stage_inputs(
        self,
        input_ids: Any,
        position_ids: Any,
        cache_seqlens: Any,
        block_table: Any,
        *,
        extra: Mapping[str, Any] | None = None,
        pad_token_id: int = 0,
        pad_pos_id: int = 0,
        pad_seqlen: int = 0,
        pad_block_id: int = 0,
        non_blocking: bool = True,
    ) -> int:
        """Stage ``R_actual`` rows in-place and neutrally pad tail rows.

        Returns ``R_actual``. Raises ``ValueError`` if row counts mismatch,
        exceed ``bucket_rows``, or if ``block_table`` width exceeds ``max_blocks``.
        """
        r_actual = int(input_ids.shape[0]) if _is_torch_tensor(input_ids) else len(input_ids)
        if r_actual <= 0 or r_actual > self.bucket_rows:
            raise ValueError(
                f"actual_rows={r_actual} out of range 1..{self.bucket_rows}"
            )

        for label, tensor in (
            ("position_ids", position_ids),
            ("cache_seqlens", cache_seqlens),
            ("block_table", block_table),
        ):
            t_rows = int(tensor.shape[0]) if _is_torch_tensor(tensor) else len(tensor)
            if t_rows != r_actual:
                raise ValueError(
                    f"{label} row count {t_rows} does not match input_ids row count {r_actual}"
                )

        if _is_torch_tensor(block_table):
            if block_table.ndim >= 2 and int(block_table.shape[1]) > self.max_blocks:
                raise ValueError(
                    f"block_table width {int(block_table.shape[1])} exceeds max_blocks {self.max_blocks}"
                )
        else:
            for row in block_table:
                if len(row) > self.max_blocks:
                    raise ValueError(
                        f"block_table width {len(row)} exceeds max_blocks {self.max_blocks}"
                    )

        _copy_and_pad_buffer(self.input_ids, input_ids, r_actual, pad_token_id, non_blocking=non_blocking)
        _copy_and_pad_buffer(self.position_ids, position_ids, r_actual, pad_pos_id, non_blocking=non_blocking)
        _copy_and_pad_buffer(self.cache_seqlens, cache_seqlens, r_actual, pad_seqlen, non_blocking=non_blocking)
        _copy_and_pad_buffer(self.block_table, block_table, r_actual, pad_block_id, non_blocking=non_blocking)

        if extra:
            for name, src in extra.items():
                if name not in self.extra_state:
                    raise KeyError(f"Unknown extra state slot: {name!r}")
                _copy_and_pad_buffer(self.extra_state[name], src, r_actual, 0, non_blocking=non_blocking)

        self.last_actual_rows = r_actual
        self.stage_count += 1
        return r_actual

    def slice_outputs(self, actual_rows: int | None = None) -> Any:
        """Slice ``logits`` to the first ``actual_rows`` active batch rows."""
        rows = self.last_actual_rows if actual_rows is None else int(actual_rows)
        if rows <= 0 or rows > self.bucket_rows:
            raise ValueError(f"actual_rows={rows} out of range 1..{self.bucket_rows}")
        return _slice_buffer_rows(self.logits, rows)

    def buffers(self) -> dict[str, Any]:
        """Return named references to all pre-allocated static buffers."""
        return {
            "input_ids": self.input_ids,
            "position_ids": self.position_ids,
            "cache_seqlens": self.cache_seqlens,
            "block_table": self.block_table,
            "logits": self.logits,
            "extra_state": self.extra_state,
        }


@dataclass
class CapturedBucket:
    """Captured HIP/CUDA graph paired with its static arena and shared pool handle."""

    key: BucketKey
    graph: Any
    arena: StaticDecodeArena
    pool_handle: Any
    capture_count: int = 1
    replay_count: int = 0
    last_capture_ms: float = 0.0
    total_replay_ms: float = 0.0
    captured_at: float = field(default_factory=time.time)

    @property
    def avg_replay_ms(self) -> float:
        return (self.total_replay_ms / self.replay_count) if self.replay_count > 0 else 0.0

    def to_telemetry_dict(self) -> dict[str, Any]:
        return {
            "key": self.key.label(),
            "bucket_rows": self.key.bucket_rows,
            "kv_mode": self.key.kv_mode,
            "mtp_rows": self.key.mtp_rows,
            "capture_count": self.capture_count,
            "replay_count": self.replay_count,
            "last_capture_ms": round(self.last_capture_ms, 4),
            "avg_replay_ms": round(self.avg_replay_ms, 4),
        }


class TorchHIPGraphBackend:
    """Lazy ``torch.cuda.CUDAGraph`` / HIP Graph backend (zero top-level torch import)."""

    def __init__(self, device: Any = None) -> None:
        self._device = device
        self._torch: Any = None

    def _get_torch(self) -> Any:
        if self._torch is None:
            import torch

            if not torch.cuda.is_available():
                raise RuntimeError("HIP/CUDA runtime is not available for graph capture")
            self._torch = torch
        return self._torch

    def create_pool_handle(self) -> Any:
        torch = self._get_torch()
        return torch.cuda.graph_pool_handle()

    def create_graph(self) -> Any:
        torch = self._get_torch()
        return torch.cuda.CUDAGraph()

    def create_stream(self) -> Any:
        torch = self._get_torch()
        return torch.cuda.Stream(device=self._device)

    def allocate_arena(
        self,
        bucket_rows: int,
        *,
        max_blocks: int,
        vocab_size: int,
        input_seq_len: int = 1,
        extra_shapes: Mapping[str, tuple[tuple[int, ...], str]] | None = None,
    ) -> StaticDecodeArena:
        torch = self._get_torch()
        dev = self._device if self._device is not None else torch.device("cuda:0")
        dtype_map = {
            "int64": torch.int64,
            "int32": torch.int32,
            "int16": torch.int16,
            "uint8": torch.uint8,
            "float16": torch.float16,
            "bfloat16": torch.bfloat16,
            "float32": torch.float32,
        }

        def _alloc(shape: tuple[int, ...], dtype_name: str) -> Any:
            return torch.zeros(shape, dtype=dtype_map[dtype_name], device=dev)

        return StaticDecodeArena(
            bucket_rows,
            max_blocks=max_blocks,
            vocab_size=vocab_size,
            input_seq_len=input_seq_len,
            extra_shapes=extra_shapes,
            alloc_fn=_alloc,
        )

    def capture(self, graph: Any, fn: Callable[[], Any], *, pool: Any = None, stream: Any = None) -> None:
        torch = self._get_torch()
        kwargs: dict[str, Any] = {}
        if pool is not None:
            kwargs["pool"] = pool
        if stream is not None:
            kwargs["stream"] = stream
            stream.wait_stream(torch.cuda.current_stream(self._device))
        with torch.cuda.graph(graph, **kwargs):
            fn()
        if stream is not None:
            torch.cuda.current_stream(self._device).wait_stream(stream)

    def replay(self, graph: Any, *, stream: Any = None) -> None:
        torch = self._get_torch()
        ctx = torch.cuda.stream(stream) if stream is not None else nullcontext()
        with ctx:
            graph.replay()


class HIPGraphDecodeManager:
    """Thread-safe bucketed HIP Graph capture, replay, fallback, and telemetry manager.

    Shares a single ``graph_pool_handle`` across all captured buckets to avoid
    VRAM fragmentation/bloat on 16 GiB RDNA 4 GPUs. If capture or replay fails
    for any reason (including OOM), the bucket is blacklisted cleanly, partial
    state is released, and execution falls back seamlessly to the eager path.
    """

    def __init__(
        self,
        *,
        enabled: bool | None = None,
        buckets: Sequence[int] | None = None,
        warmup_steps: int | None = None,
        max_blocks: int = 256,
        vocab_size: int = 1,
        input_seq_len: int = 1,
        extra_shapes: Mapping[str, tuple[tuple[int, ...], str]] | None = None,
        device: Any = None,
        backend: Any = None,
        clock: Callable[[], float] | None = None,
        env: Mapping[str, str] | None = None,
        moe_offload: bool | None = None,
        moe_cpp_residency: bool | None = None,
        pool_slots: int | None = None,
    ) -> None:
        self.enabled: bool = hip_graph_decode_enabled(env=env) if enabled is None else bool(enabled)
        self.buckets: tuple[int, ...] = (
            parse_bucket_sizes(env=env) if buckets is None else parse_bucket_sizes(buckets)
        )
        self.warmup_threshold: int = (
            parse_warmup_steps(env=env) if warmup_steps is None else parse_warmup_steps(warmup_steps)
        )
        self.max_blocks: int = max(1, int(max_blocks))
        self.vocab_size: int = max(1, int(vocab_size))
        self.input_seq_len: int = max(1, int(input_seq_len))
        self._extra_shapes: dict[str, tuple[tuple[int, ...], str]] | None = (
            dict(extra_shapes) if extra_shapes else None
        )
        self._device = device
        self._backend: Any = backend
        self._clock: Callable[[], float] = clock or time.perf_counter
        self._env = env
        self._default_moe_offload = moe_offload
        self._default_moe_cpp_residency = moe_cpp_residency
        self._default_pool_slots = pool_slots

        self._lock = threading.RLock()
        self._pool_handle: Any = None
        self._capture_stream: Any = None
        self._captured: dict[BucketKey, CapturedBucket] = {}
        self._warmup_counts: dict[BucketKey, int] = {}
        self._blacklisted: dict[BucketKey, str] = {}

        # Telemetry counters
        self._captures: int = 0
        self._replays: int = 0
        self._warmup_steps_done: int = 0
        self._fallbacks: int = 0
        self._fallback_reasons: dict[str, int] = {}
        self._replay_ms_sum: float = 0.0
        self._eager_ms_sum: float = 0.0
        self._eager_calls: int = 0
        self._invalidations: int = 0
        self._last_invalidation_reason: str | None = None

    @classmethod
    def from_env(
        cls,
        *,
        max_blocks: int = 256,
        vocab_size: int = 1,
        device: Any = None,
        moe_offload: bool | None = None,
        moe_cpp_residency: bool | None = None,
        pool_slots: int | None = None,
        env: Mapping[str, str] | None = None,
    ) -> "HIPGraphDecodeManager":
        """Construct a manager configured from ``EXL3_HIP_GRAPH_*`` environment variables."""
        return cls(
            enabled=hip_graph_decode_enabled(env=env),
            buckets=parse_bucket_sizes(env=env),
            warmup_steps=parse_warmup_steps(env=env),
            max_blocks=max_blocks,
            vocab_size=vocab_size,
            device=device,
            env=env,
            moe_offload=moe_offload,
            moe_cpp_residency=moe_cpp_residency,
            pool_slots=pool_slots,
        )

    @property
    def max_bucket(self) -> int:
        return self.buckets[-1]

    @property
    def shared_pool_handle(self) -> Any:
        with self._lock:
            return self._pool_handle

    def _get_backend(self) -> Any:
        if self._backend is None:
            self._backend = TorchHIPGraphBackend(device=self._device)
        return self._backend

    def _ensure_pool_handle(self, backend: Any) -> Any:
        if self._pool_handle is None:
            self._pool_handle = backend.create_pool_handle()
        return self._pool_handle

    def _ensure_capture_stream(self, backend: Any) -> Any:
        if self._capture_stream is None and hasattr(backend, "create_stream"):
            self._capture_stream = backend.create_stream()
        return self._capture_stream

    def _record_fallback(self, reason: str) -> None:
        self._fallbacks += 1
        self._fallback_reasons[reason] = self._fallback_reasons.get(reason, 0) + 1

    def _run_eager(self, eager_fn: Callable[[], Any]) -> Any:
        t0 = self._clock()
        out = eager_fn()
        dt_ms = max(0.0, (self._clock() - t0) * 1000.0)
        with self._lock:
            self._eager_calls += 1
            self._eager_ms_sum += dt_ms
        return out

    def check_eligibility(
        self,
        *,
        num_rows: int,
        tp: bool = False,
        is_prefill: bool = False,
        moe_offload: bool | None = None,
        moe_cpp_residency: bool | None = None,
        pool_slots: int | None = None,
        block_table_len: int | None = None,
        max_block_table_len: int | None = None,
    ) -> GraphEligibility:
        """Check whether a decode step is eligible for graph capture/replay."""
        return check_decode_eligibility(
            num_rows=num_rows,
            max_bucket=self.max_bucket,
            tp=tp,
            is_prefill=is_prefill,
            moe_offload=self._default_moe_offload if moe_offload is None else moe_offload,
            moe_cpp_residency=(
                self._default_moe_cpp_residency if moe_cpp_residency is None else moe_cpp_residency
            ),
            pool_slots=self._default_pool_slots if pool_slots is None else pool_slots,
            block_table_len=block_table_len,
            max_block_table_len=(
                self.max_blocks if max_block_table_len is None else max_block_table_len
            ),
            enabled=self.enabled,
            env=self._env,
        )

    def execute_decode(
        self,
        *,
        input_ids: Any,
        position_ids: Any,
        cache_seqlens: Any,
        block_table: Any,
        graph_fn: Callable[[StaticDecodeArena], Any],
        eager_fn: Callable[[], Any],
        kv_mode: str = "q4",
        mtp_rows: int = 1,
        tp: bool = False,
        is_prefill: bool = False,
        extra: Mapping[str, Any] | None = None,
        moe_offload: bool | None = None,
        moe_cpp_residency: bool | None = None,
        pool_slots: int | None = None,
        max_block_table_len: int | None = None,
        pad_token_id: int = 0,
        pad_pos_id: int = 0,
        pad_seqlen: int = 0,
        pad_block_id: int = 0,
        non_blocking: bool = True,
    ) -> Any:
        """Execute a decode step via HIP Graph warmup -> capture -> replay, or eager fallback.

        When a bucket finishes warmup and captures for the first time, the
        newly captured graph is replayed once immediately so that ``arena.logits``
        contains the valid output for the capture step (matching CUDA/HIP graph
        semantics where capture records commands without materializing outputs).
        """
        if not self.enabled:
            return self._run_eager(eager_fn)

        num_rows = int(input_ids.shape[0]) if _is_torch_tensor(input_ids) else len(input_ids)
        bt_len = _infer_block_table_width(block_table)
        elig = self.check_eligibility(
            num_rows=num_rows,
            tp=tp,
            is_prefill=is_prefill,
            moe_offload=moe_offload,
            moe_cpp_residency=moe_cpp_residency,
            pool_slots=pool_slots,
            block_table_len=bt_len,
            max_block_table_len=max_block_table_len,
        )
        if not elig.eligible:
            with self._lock:
                self._record_fallback(elig.reason)
            return self._run_eager(eager_fn)

        bucket_rows = round_up_bucket(num_rows, self.buckets)
        if bucket_rows is None:
            with self._lock:
                self._record_fallback(f"num_rows_exceeds_max_bucket:{num_rows}>{self.max_bucket}")
            return self._run_eager(eager_fn)

        key = BucketKey(bucket_rows=bucket_rows, kv_mode=str(kv_mode), mtp_rows=int(mtp_rows))

        with self._lock:
            if key in self._blacklisted:
                self._record_fallback("bucket_blacklisted")
                return self._run_eager(eager_fn)

            captured = self._captured.get(key)
            if captured is not None:
                return self._replay_captured_locked(
                    captured=captured,
                    key=key,
                    input_ids=input_ids,
                    position_ids=position_ids,
                    cache_seqlens=cache_seqlens,
                    block_table=block_table,
                    eager_fn=eager_fn,
                    extra=extra,
                    pad_token_id=pad_token_id,
                    pad_pos_id=pad_pos_id,
                    pad_seqlen=pad_seqlen,
                    pad_block_id=pad_block_id,
                    non_blocking=non_blocking,
                )

            warmed = self._warmup_counts.get(key, 0)
            if warmed < self.warmup_threshold:
                self._warmup_counts[key] = warmed + 1
                self._warmup_steps_done += 1
                return self._run_eager(eager_fn)

            return self._capture_and_replay_locked(
                key=key,
                input_ids=input_ids,
                position_ids=position_ids,
                cache_seqlens=cache_seqlens,
                block_table=block_table,
                graph_fn=graph_fn,
                eager_fn=eager_fn,
                extra=extra,
                pad_token_id=pad_token_id,
                pad_pos_id=pad_pos_id,
                pad_seqlen=pad_seqlen,
                pad_block_id=pad_block_id,
                non_blocking=non_blocking,
            )

    def _replay_captured_locked(
        self,
        *,
        captured: CapturedBucket,
        key: BucketKey,
        input_ids: Any,
        position_ids: Any,
        cache_seqlens: Any,
        block_table: Any,
        eager_fn: Callable[[], Any],
        extra: Mapping[str, Any] | None,
        pad_token_id: int,
        pad_pos_id: int,
        pad_seqlen: int,
        pad_block_id: int,
        non_blocking: bool,
    ) -> Any:
        try:
            t0 = self._clock()
            actual_rows = captured.arena.stage_inputs(
                input_ids,
                position_ids,
                cache_seqlens,
                block_table,
                extra=extra,
                pad_token_id=pad_token_id,
                pad_pos_id=pad_pos_id,
                pad_seqlen=pad_seqlen,
                pad_block_id=pad_block_id,
                non_blocking=non_blocking,
            )
            backend = self._get_backend()
            backend.replay(captured.graph, stream=self._capture_stream)
            out = captured.arena.slice_outputs(actual_rows)
            dt_ms = max(0.0, (self._clock() - t0) * 1000.0)
            captured.replay_count += 1
            captured.total_replay_ms += dt_ms
            self._replays += 1
            self._replay_ms_sum += dt_ms
            return out
        except Exception as exc:
            reason = f"replay_error:{type(exc).__name__}"
            self._captured.pop(key, None)
            self._blacklisted[key] = reason
            self._record_fallback(reason)
            return self._run_eager(eager_fn)

    def _capture_and_replay_locked(
        self,
        *,
        key: BucketKey,
        input_ids: Any,
        position_ids: Any,
        cache_seqlens: Any,
        block_table: Any,
        graph_fn: Callable[[StaticDecodeArena], Any],
        eager_fn: Callable[[], Any],
        extra: Mapping[str, Any] | None,
        pad_token_id: int,
        pad_pos_id: int,
        pad_seqlen: int,
        pad_block_id: int,
        non_blocking: bool,
    ) -> Any:
        arena: StaticDecodeArena | None = None
        graph: Any = None
        try:
            backend = self._get_backend()
            pool_handle = self._ensure_pool_handle(backend)
            stream = self._ensure_capture_stream(backend)
            arena = backend.allocate_arena(
                key.bucket_rows,
                max_blocks=self.max_blocks,
                vocab_size=self.vocab_size,
                input_seq_len=self.input_seq_len,
                extra_shapes=self._extra_shapes,
            )
            actual_rows = arena.stage_inputs(
                input_ids,
                position_ids,
                cache_seqlens,
                block_table,
                extra=extra,
                pad_token_id=pad_token_id,
                pad_pos_id=pad_pos_id,
                pad_seqlen=pad_seqlen,
                pad_block_id=pad_block_id,
                non_blocking=non_blocking,
            )
            graph = backend.create_graph()
            t_cap = self._clock()
            backend.capture(
                graph,
                lambda: graph_fn(arena),
                pool=pool_handle,
                stream=stream,
            )
            capture_ms = max(0.0, (self._clock() - t_cap) * 1000.0)

            t_rep = self._clock()
            backend.replay(graph, stream=stream)
            out = arena.slice_outputs(actual_rows)
            replay_ms = max(0.0, (self._clock() - t_rep) * 1000.0)

            captured = CapturedBucket(
                key=key,
                graph=graph,
                arena=arena,
                pool_handle=pool_handle,
                capture_count=1,
                replay_count=1,
                last_capture_ms=capture_ms,
                total_replay_ms=replay_ms,
            )
            self._captured[key] = captured
            self._captures += 1
            self._replays += 1
            self._replay_ms_sum += replay_ms
            return out
        except Exception as exc:
            # Release partial state and blacklist this bucket so subsequent calls stay fast.
            arena = None
            graph = None
            reason = f"capture_error:{type(exc).__name__}"
            self._captured.pop(key, None)
            self._blacklisted[key] = reason
            self._record_fallback(reason)
            return self._run_eager(eager_fn)

    def invalidate_all(self, reason: str = "manual") -> int:
        """Invalidate all captured graphs, warmup state, blacklist, and shared pool handle."""
        with self._lock:
            count = len(self._captured)
            self._captured.clear()
            self._warmup_counts.clear()
            self._blacklisted.clear()
            self._pool_handle = None
            self._capture_stream = None
            self._invalidations += 1
            self._last_invalidation_reason = str(reason)
            return count

    def telemetry(self) -> dict[str, Any]:
        """Return JSON-serializable HIP graph telemetry snapshot."""
        with self._lock:
            denom = self._replays + self._warmup_steps_done + self._fallbacks
            hit_rate = (self._replays / denom) if denom > 0 else 0.0
            avg_replay_ms = (self._replay_ms_sum / self._replays) if self._replays > 0 else 0.0
            avg_eager_ms = (
                (self._eager_ms_sum / self._eager_calls) if self._eager_calls > 0 else 0.0
            )
            return {
                "enabled": self.enabled,
                "buckets": list(self.buckets),
                "warmup_threshold": self.warmup_threshold,
                "captured_buckets": [cb.to_telemetry_dict() for cb in self._captured.values()],
                "captured_bucket_count": len(self._captured),
                "blacklisted_buckets": {k.label(): v for k, v in self._blacklisted.items()},
                "shared_pool_active": self._pool_handle is not None,
                "captures": self._captures,
                "replays": self._replays,
                "warmup_steps": self._warmup_steps_done,
                "fallbacks": self._fallbacks,
                "fallback_reasons": dict(self._fallback_reasons),
                "hit_rate": round(hit_rate, 4),
                "avg_replay_ms": round(avg_replay_ms, 4),
                "avg_eager_ms": round(avg_eager_ms, 4),
                "invalidations": self._invalidations,
                "last_invalidation_reason": self._last_invalidation_reason,
            }


def _infer_block_table_width(block_table: Any) -> int | None:
    if block_table is None:
        return None
    if _is_torch_tensor(block_table):
        return int(block_table.shape[1]) if block_table.ndim >= 2 else 0
    if isinstance(block_table, Sequence) and len(block_table) > 0:
        max_w = 0
        for row in block_table:
            if isinstance(row, Sequence):
                max_w = max(max_w, len(row))
        return max_w
    return None


__all__ = [
    "DEFAULT_BUCKETS",
    "DEFAULT_WARMUP_STEPS",
    "MAX_CPP_RESIDENCY_POOL_SLOTS",
    "ENV_ENABLE",
    "ENV_BUCKETS",
    "ENV_WARMUP",
    "hip_graph_decode_enabled",
    "parse_bucket_sizes",
    "parse_warmup_steps",
    "round_up_bucket",
    "GraphEligibility",
    "BucketKey",
    "check_decode_eligibility",
    "StaticDecodeArena",
    "CapturedBucket",
    "TorchHIPGraphBackend",
    "HIPGraphDecodeManager",
]
