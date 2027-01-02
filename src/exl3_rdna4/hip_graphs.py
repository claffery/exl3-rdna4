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

from collections import OrderedDict
from collections.abc import Callable, Mapping, Sequence
from contextlib import nullcontext
from dataclasses import dataclass, field
import os
import threading
import time
from typing import Any, NamedTuple

DEFAULT_BUCKETS: tuple[int, ...] = (1, 2, 4, 8, 12, 16)
DEFAULT_WARMUP_STEPS: int = 3
DEFAULT_MAX_GRAPHS: int = 16
MAX_CPP_RESIDENCY_POOL_SLOTS: int = 4096

ENV_ENABLE = "EXL3_HIP_GRAPH_DECODE"
ENV_BUCKETS = "EXL3_HIP_GRAPH_BUCKETS"
ENV_WARMUP = "EXL3_HIP_GRAPH_WARMUP"
ENV_MAX_GRAPHS = "EXL3_HIP_GRAPH_MAX_GRAPHS"
ENV_MOE_OFFLOAD = "EXL3_MOE_OFFLOAD"
ENV_MOE_CPP_RESIDENCY = "EXL3_MOE_CPP_RESIDENCY"
ENV_ALLOW_OFFLOAD = "EXL3_HIP_GRAPH_ALLOW_OFFLOAD"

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


def parse_max_graphs(
    raw: str | int | None = None,
    env: Mapping[str, str] | None = None,
) -> int:
    """Parse positive maximum number of concurrently captured model graphs."""
    if raw is None:
        src = os.environ if env is None else env
        raw = src.get(ENV_MAX_GRAPHS, "")
        if not str(raw).strip():
            return DEFAULT_MAX_GRAPHS
    limit = int(raw)
    if limit <= 0:
        raise ValueError(f"HIP graph max graphs must be >= 1, got {limit}")
    return limit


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
        if stream is not None:
            cur = torch.cuda.current_stream(self._device)
            if stream != cur:
                stream.wait_stream(cur)
                with torch.cuda.stream(stream):
                    graph.replay()
                cur.wait_stream(stream)
                return
        graph.replay()

    def allocate_like(self, src: Any, *, device: Any = None) -> Any:
        torch = self._get_torch()
        dev = device if device is not None else (self._device if self._device is not None else torch.device("cuda:0"))
        if _is_torch_tensor(src):
            return torch.zeros(tuple(src.shape), dtype=src.dtype, device=dev)
        raise TypeError(f"Unsupported tensor type for allocate_like: {type(src).__name__}")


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
        self._model_hook: "ModelForwardHIPGraphHook | None" = None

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
            hook = self._model_hook
            if hook is not None:
                count += hook._clear_graphs_locked()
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
            captured_list = [cb.to_telemetry_dict() for cb in self._captured.values()]
            blacklisted = {k.label(): v for k, v in self._blacklisted.items()}
            hook_evictions = 0
            hook_max_graphs: int | None = None
            hook_attached = False
            hook_qsa_threshold: int | None = None
            hook = self._model_hook
            if hook is not None:
                hook_attached = hook._attached
                hook_evictions = hook._evictions
                hook_max_graphs = hook.max_graphs
                hook_qsa_threshold = hook.qsa_threshold
                captured_list.extend(entry.to_telemetry_dict() for entry in hook._captured.values())
                for mkey, reason in hook._blacklisted.items():
                    blacklisted[mkey.label()] = reason
            out: dict[str, Any] = {
                "enabled": self.enabled,
                "buckets": list(self.buckets),
                "warmup_threshold": self.warmup_threshold,
                "captured_buckets": captured_list,
                "captured_bucket_count": len(captured_list),
                "blacklisted_buckets": blacklisted,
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
                "hook_attached": hook_attached,
                "hook_evictions": hook_evictions,
            }
            if hook_max_graphs is not None:
                out["max_graphs"] = hook_max_graphs
            if hook_qsa_threshold is not None:
                out["qsa_threshold"] = hook_qsa_threshold
            return out


class ModelGraphKey(NamedTuple):
    """Exact capture key for a live ``Model.forward()`` HIP graph.

    Intentionally does NOT pad across ``bsz``: GDN layers write into
    ``conv_state[slot]`` and ``recurrent_state[2*slot + parity]``, so padding
    a batch row would corrupt a live recurrent slot.
    """

    bsz: int
    q_len: int
    bt_width: int
    regime: int
    recurrent_history: bool
    has_positions: bool
    export_sig: tuple[tuple[str, ...], tuple[str, ...]]

    def label(self) -> str:
        hist_flag = "h1" if self.recurrent_history else "h0"
        pos_flag = "p1" if self.has_positions else "p0"
        exp_flag = "exp" if (self.export_sig[0] or self.export_sig[1]) else "noexp"
        return (
            f"B{self.bsz}_Q{self.q_len}_BT{self.bt_width}_reg{self.regime}"
            f"_{hist_flag}_{pos_flag}_{exp_flag}"
        )


@dataclass
class ModelCapturedEntry:
    """Captured whole-model (or post-embedding) HIP graph with exact static buffers."""

    key: ModelGraphKey
    graph: Any
    pool_handle: Any
    static_x: Any
    static_block_table: Any
    static_cache_seqlens: Any
    static_host_seqlens: Any
    static_positions: Any
    static_recurrent_slots: Any
    static_recurrent_slots_scan: Any
    static_recurrent_slots_scan_in: Any
    static_params: dict[str, Any]
    static_logits: Any = None
    export_states: list[Any] = field(default_factory=list)
    capture_count: int = 1
    replay_count: int = 0
    last_capture_ms: float = 0.0
    total_replay_ms: float = 0.0
    captured_at: float = field(default_factory=time.time)

    @property
    def avg_replay_ms(self) -> float:
        return (self.total_replay_ms / self.replay_count) if self.replay_count > 0 else 0.0

    def release(self) -> None:
        self.graph = None
        self.static_x = None
        self.static_block_table = None
        self.static_cache_seqlens = None
        self.static_host_seqlens = None
        self.static_positions = None
        self.static_recurrent_slots = None
        self.static_recurrent_slots_scan = None
        self.static_recurrent_slots_scan_in = None
        self.static_params.clear()
        self.static_logits = None
        self.export_states.clear()

    def to_telemetry_dict(self) -> dict[str, Any]:
        return {
            "key": self.key.label(),
            "bucket_rows": self.key.bsz * self.key.q_len,
            "bsz": self.key.bsz,
            "q_len": self.key.q_len,
            "bt_width": self.key.bt_width,
            "regime": self.key.regime,
            "recurrent_history": self.key.recurrent_history,
            "kv_mode": f"reg{self.key.regime}",
            "mtp_rows": self.key.q_len,
            "capture_count": self.capture_count,
            "replay_count": self.replay_count,
            "last_capture_ms": round(self.last_capture_ms, 4),
            "avg_replay_ms": round(self.avg_replay_ms, 4),
        }


def _tensor_shape_2d(obj: Any) -> tuple[int, int] | None:
    if obj is None:
        return None
    if _is_torch_tensor(obj):
        if obj.ndim != 2:
            return None
        return (int(obj.shape[0]), int(obj.shape[1]))
    if isinstance(obj, Sequence) and not isinstance(obj, (str, bytes)):
        if len(obj) == 0:
            return None
        first = obj[0]
        if isinstance(first, Sequence) and not isinstance(first, (str, bytes)):
            return (len(obj), len(first))
    return None


def _tensor_shape_1d(obj: Any) -> int | None:
    if obj is None:
        return None
    if _is_torch_tensor(obj):
        if obj.ndim != 1:
            return None
        return int(obj.shape[0])
    if isinstance(obj, Sequence) and not isinstance(obj, (str, bytes)):
        return len(obj)
    return None


def _clone_nested(val: Any) -> Any:
    if _is_torch_tensor(val):
        return val.clone()
    if isinstance(val, _HostBuffer):
        return val.tolist()
    if isinstance(val, list):
        return [_clone_nested(x) for x in val]
    if isinstance(val, tuple):
        return tuple(_clone_nested(x) for x in val)
    return val


def _deep_copy_into_list(dst: list[Any], src: Sequence[Any]) -> None:
    for i, item in enumerate(src):
        if isinstance(dst[i], list) and isinstance(item, Sequence) and not isinstance(item, (str, bytes)):
            _deep_copy_into_list(dst[i], item)
        else:
            dst[i] = item


def _alloc_static_like(backend: Any, src: Any, device: Any) -> Any:
    if _is_torch_tensor(src):
        if hasattr(backend, "allocate_like"):
            return backend.allocate_like(src, device=device)
        import torch

        dev = device if device is not None else src.device
        return torch.zeros(tuple(src.shape), dtype=src.dtype, device=dev)
    if isinstance(src, _HostBuffer):
        return _HostBuffer(src.shape, fill_value=0, dtype=src.dtype)
    if isinstance(src, list):
        return _clone_nested(src)
    if isinstance(src, tuple):
        return _clone_nested(list(src))
    return src


def _copy_static_in_place(dst: Any, src: Any, *, non_blocking: bool = True) -> None:
    if dst is None or src is None:
        return
    if _is_torch_tensor(dst):
        if _is_torch_tensor(src):
            if tuple(dst.shape) != tuple(src.shape):
                raise ValueError(
                    f"static buffer shape mismatch: dst={tuple(dst.shape)} src={tuple(src.shape)}"
                )
            dst.copy_(src, non_blocking=non_blocking)
            return
        import torch

        tmp = torch.as_tensor(src, dtype=dst.dtype, device=dst.device)
        if tuple(dst.shape) != tuple(tmp.shape):
            raise ValueError(
                f"static buffer shape mismatch: dst={tuple(dst.shape)} src={tuple(tmp.shape)}"
            )
        dst.copy_(tmp, non_blocking=non_blocking)
        return
    if isinstance(dst, list):
        raw = src.tolist() if _is_torch_tensor(src) or isinstance(src, _HostBuffer) else src
        _deep_copy_into_list(dst, raw)
        return
    if isinstance(dst, _HostBuffer):
        raw = src.tolist() if _is_torch_tensor(src) or isinstance(src, _HostBuffer) else src
        dst.copy_rows_from(raw, len(raw))
        return
    raise TypeError(f"Unsupported static buffer type: {type(dst).__name__}")


def _make_static_host_seqlens(bsz: int, value: int, template: Any) -> Any:
    if _is_torch_tensor(template):
        import torch

        return torch.full((bsz,), int(value), dtype=torch.int32, device="cpu")
    return [int(value)] * bsz


def _is_cpu_tensor_or_seq(obj: Any) -> bool:
    if obj is None:
        return False
    if _is_torch_tensor(obj):
        return getattr(obj.device, "type", None) == "cpu"
    return isinstance(obj, Sequence) and not isinstance(obj, (str, bytes))


def _max_host_seqlen(params: Mapping[str, Any]) -> int | None:
    """Return max sequence length from CPU-side metadata without any GPU->CPU sync."""
    for key in ("host_seqlens", "cache_seqlens"):
        val = params.get(key)
        if not _is_cpu_tensor_or_seq(val):
            continue
        if _is_torch_tensor(val):
            return int(val.max().item()) if int(val.numel()) > 0 else 0
        if len(val) == 0:
            return 0
        return int(max(val))
    past_len = params.get("past_len")
    if isinstance(past_len, int) and not isinstance(past_len, bool):
        return past_len
    return None


def _extract_export_sig(params: Mapping[str, Any]) -> tuple[tuple[str, ...], tuple[str, ...]]:
    norm_keys = params.get("export_state_norm_keys")
    layer_keys = params.get("export_state_layers")
    nk = tuple(sorted(str(k) for k in norm_keys)) if norm_keys else ()
    lk = tuple(sorted(str(k) for k in layer_keys)) if layer_keys else ()
    return (nk, lk)


def _discover_qsa_threshold(model: Any) -> int | None:
    """Auto-discover the minimum QSA sparse threshold across a model's attention modules."""
    found: list[int] = []
    seen: set[int] = set()

    def _visit(mod: Any) -> None:
        if mod is None or id(mod) in seen:
            return
        seen.add(id(mod))
        direct = getattr(mod, "qsa_threshold", None)
        if isinstance(direct, (int, float)) and not isinstance(direct, bool) and direct > 0:
            found.append(int(direct))
        idx = getattr(mod, "qsa_indexer", None)
        if idx is not None:
            fn = getattr(idx, "sparse_threshold", None)
            if callable(fn):
                try:
                    thr = fn()
                    if isinstance(thr, (int, float)) and not isinstance(thr, bool) and thr > 0:
                        found.append(int(thr))
                except Exception:
                    pass
            idx_thr = getattr(idx, "qsa_threshold", None)
            if isinstance(idx_thr, (int, float)) and not isinstance(idx_thr, bool) and idx_thr > 0:
                found.append(int(idx_thr))
        bc_map = getattr(mod, "bc_attn", None)
        if isinstance(bc_map, Mapping):
            for bca in bc_map.values():
                bthr = getattr(bca, "qsa_threshold", None)
                if isinstance(bthr, (int, float)) and not isinstance(bthr, bool) and bthr > 0:
                    found.append(int(bthr))

    try:
        it = iter(model)
    except TypeError:
        it = iter(getattr(model, "modules", ()) or ())
    for m in it:
        _visit(m)
        sub_attn = getattr(m, "attn", None)
        if sub_attn is not None:
            _visit(sub_attn)
    return min(found) if found else None


def _embedding_split_idx(model: Any) -> int:
    """Return index of first pure-GPU block after any CPU embedding / PLELayer prefix."""
    if not (hasattr(model, "run_section") and hasattr(model, "fwd_modules")):
        return 0
    fwd_mods = model.fwd_modules
    if not fwd_mods or len(fwd_mods) < 2:
        return 0
    first_idx = getattr(model, "first_block_idx", 0)
    last_host_idx = -1
    for idx, entry in enumerate(fwd_mods[:-1]):
        mod = entry[0] if isinstance(entry, tuple) else entry
        dev = getattr(mod, "device", None)
        caps = getattr(mod, "caps", None) or {}
        is_ple = type(mod).__name__ == "PLELayer" or hasattr(mod, "ple_embedding")
        if (
            (dev is not None and str(dev) == "cpu")
            or caps.get("prefer_cpu")
            or caps.get("x_cpu")
            or is_ple
        ):
            last_host_idx = idx
    if last_host_idx < 0:
        return 0
    split_idx = last_host_idx + 1
    if isinstance(first_idx, int) and first_idx > split_idx and first_idx < len(fwd_mods):
        split_idx = first_idx
    return split_idx if 0 < split_idx < len(fwd_mods) else 0


def _infer_target_device(model: Any, split_idx: int, x: Any, manager_device: Any) -> tuple[Any, bool]:
    """Return ``(device, is_single_gpu)`` for the modules executed inside the graph."""
    cuda_devs: set[str] = set()
    fwd_mods = getattr(model, "fwd_modules", None) or ()
    target_mods = fwd_mods[split_idx:] if split_idx > 0 else fwd_mods
    for entry in target_mods:
        mod = entry[0] if isinstance(entry, tuple) else entry
        dev = getattr(mod, "device", None)
        if dev is None:
            continue
        dev_str = str(dev)
        if dev_str.startswith("cuda"):
            cuda_devs.add(dev_str)
    if len(cuda_devs) > 1:
        return (None, False)
    if len(cuda_devs) == 1:
        dev_str = next(iter(cuda_devs))
        try:
            import torch

            return (torch.device(dev_str), True)
        except Exception:
            return (dev_str, True)
    out_dev = getattr(model, "output_device", None)
    if out_dev is not None and str(out_dev).startswith("cuda"):
        return (out_dev, True)
    if manager_device is not None:
        return (manager_device, True)
    if _is_torch_tensor(x):
        return (x.device, True)
    return (None, True)


def _resolve_source_tensor(params: Mapping[str, Any], key: str, device: Any) -> Any:
    val = params.get(key)
    if val is None:
        return None
    dev_cache = params.get("dev_cache")
    if isinstance(dev_cache, Mapping) and device is not None:
        hit = dev_cache.get((id(val), device))
        if hit is not None:
            return hit[1]
    return val


def _populate_dev_cache(
    dev_cache: dict[Any, Any],
    device: Any,
    static_tensors: Sequence[Any],
    *,
    static_cache_seqlens: Any = None,
    static_host_seqlens: Any = None,
) -> None:
    dev_keys: list[Any] = []
    if device is not None:
        dev_keys.append(device)
        dev_keys.append(str(device))
        try:
            import torch

            td = torch.device(device)
            dev_keys.append(td)
            if td.type == "cuda" and td.index is not None:
                dev_keys.append(td.index)
        except Exception:
            pass
    for t in static_tensors:
        if t is None:
            continue
        tid = id(t)
        for dk in dev_keys:
            dev_cache[(tid, dk)] = (t, t)
        t_dev = getattr(t, "device", None)
        if t_dev is not None:
            dev_cache[(tid, t_dev)] = (t, t)
            dev_cache[(tid, str(t_dev))] = (t, t)
    if static_cache_seqlens is not None and static_host_seqlens is not None:
        dev_cache[(id(static_cache_seqlens), "cpu")] = (static_cache_seqlens, static_host_seqlens)
        try:
            import torch

            dev_cache[(id(static_cache_seqlens), torch.device("cpu"))] = (
                static_cache_seqlens,
                static_host_seqlens,
            )
        except Exception:
            pass


def _inference_mode_ctx(obj: Any) -> Any:
    if _is_torch_tensor(obj):
        import torch

        return torch.inference_mode()
    return nullcontext()


def _default_advance_recurrent_states(input_ids: Any, params: dict[str, Any], model: Any) -> None:
    if not params.get("recurrent_states"):
        return
    from exllamav3.cache.recurrent_util import advance_recurrent_states

    advance_recurrent_states(input_ids, params, model)


def _flush_hc_if_available(params: dict[str, Any]) -> None:
    if "hc_pending" not in params:
        return
    try:
        from exllamav3.modules.hyperconnections import hc_flush

        hc_flush(params)
    except Exception:
        params.pop("hc_pending", None)


class ModelForwardHIPGraphHook:
    """Live HIP Graph capture & replay wrapper for ExLlamaV3 ``Model.forward()``.

    Wraps ``model.forward`` (restorable via :meth:`detach`) and captures the
    decode GPU forward pass (post-CPU-embedding when ``Embedding`` is on CPU)
    keyed by exact ``(bsz, q_len, bt_width, regime, recurrent_history,
    has_positions, export_sig)``. Updates ``manager``'s live telemetry counters
    so ``/v1/exl3/telemetry`` reflects real capture/replay activity.
    """

    def __init__(
        self,
        model: Any,
        manager: HIPGraphDecodeManager,
        *,
        cache: Any = None,
        moe_residency: Any = None,
        max_graphs: int | None = None,
        qsa_threshold: int | None = None,
        advance_fn: Callable[[Any, dict[str, Any], Any], Any] | None = None,
    ) -> None:
        self.model = model
        self.manager = manager
        self.cache = cache
        self.moe_residency = moe_residency
        self.max_graphs: int = (
            parse_max_graphs(env=manager._env)
            if max_graphs is None
            else parse_max_graphs(max_graphs)
        )
        self.qsa_threshold: int | None = (
            _discover_qsa_threshold(model) if qsa_threshold is None else int(qsa_threshold)
        )
        self._advance_fn = advance_fn or _default_advance_recurrent_states

        self._captured: OrderedDict[ModelGraphKey, ModelCapturedEntry] = OrderedDict()
        self._warmup_counts: dict[ModelGraphKey, int] = {}
        self._blacklisted: dict[ModelGraphKey, str] = {}
        self._evictions: int = 0
        self._attached: bool = False
        self._orig_forward: Callable[..., Any] | None = None
        self._last_cache_id: int | None = None
        self._last_owner_serial: Any = None
        self._last_moe_residency_state: Any = None

    def attach(self) -> "ModelForwardHIPGraphHook":
        with self.manager._lock:
            if self._attached:
                return self
            self._orig_forward = self.model.forward
            self.model.forward = self._wrapped_forward
            self.manager._model_hook = self
            self._attached = True
            if self.cache is not None:
                self._last_cache_id = id(self.cache)
                self._last_owner_serial = getattr(self.cache, "owner_serial", None)
            if self.moe_residency is not None:
                self._last_moe_residency_state = self._moe_residency_marker()
        return self

    def detach(self) -> None:
        with self.manager._lock:
            if not self._attached:
                return
            if self._orig_forward is not None:
                self.model.forward = self._orig_forward
                self._orig_forward = None
            self._clear_graphs_locked()
            if self.manager._model_hook is self:
                self.manager._model_hook = None
            self._attached = False

    def _clear_graphs_locked(self) -> int:
        count = len(self._captured)
        for entry in self._captured.values():
            entry.release()
        self._captured.clear()
        self._warmup_counts.clear()
        self._blacklisted.clear()
        return count

    def invalidate_all(self, reason: str = "manual") -> int:
        with self.manager._lock:
            removed = self._clear_graphs_locked()
            self.manager._invalidations += 1
            self.manager._last_invalidation_reason = str(reason)
            return removed

    def _moe_residency_marker(self) -> tuple[bool, Any]:
        mr = self.moe_residency
        if mr is None:
            return (False, None)
        detached = bool(getattr(mr, "detached", False))
        gen = getattr(mr, "generation", None)
        return (detached, gen)

    def _check_external_invalidation_locked(self, params: Mapping[str, Any]) -> None:
        active_cache = params.get("cache")
        if active_cache is None:
            active_cache = self.cache
        if active_cache is not None:
            cur_id = id(active_cache)
            cur_serial = getattr(active_cache, "owner_serial", None)
            if self._last_cache_id is not None and (
                cur_id != self._last_cache_id or cur_serial != self._last_owner_serial
            ):
                self._clear_graphs_locked()
                self.manager._invalidations += 1
                self.manager._last_invalidation_reason = "cache_owner_serial_changed"
            self._last_cache_id = cur_id
            self._last_owner_serial = cur_serial

        if self.moe_residency is not None:
            marker = self._moe_residency_marker()
            if marker[0] and (
                self._last_moe_residency_state is None or not self._last_moe_residency_state[0]
            ):
                self._clear_graphs_locked()
                self.manager._invalidations += 1
                self.manager._last_invalidation_reason = "moe_residency_detached"
            elif (
                self._last_moe_residency_state is not None
                and marker != self._last_moe_residency_state
            ):
                self._clear_graphs_locked()
                self.manager._invalidations += 1
                self.manager._last_invalidation_reason = "moe_residency_changed"
            self._last_moe_residency_state = marker

    def _check_pre_prepare(
        self,
        input_ids: Any,
        params: dict[str, Any] | None,
    ) -> GraphEligibility:
        if params is None:
            return GraphEligibility(False, "no_params")
        if getattr(self.model, "pipeline", None) is not None:
            return GraphEligibility(False, "pipeline_active")
        if params.get("attn_mode") != "flash_attn":
            return GraphEligibility(False, "not_flash_attn")
        if params.get("prefill"):
            return GraphEligibility(False, "prefill_step_excluded")
        if not params.get("causal", True):
            return GraphEligibility(False, "non_causal_step")
        if params.get("non_causal_spans") is not None:
            return GraphEligibility(False, "non_causal_spans")
        if params.get("indexed_embeddings"):
            return GraphEligibility(False, "indexed_embeddings_present")
        if params.get("prev_ids") is not None:
            return GraphEligibility(False, "prev_ids_present")
        if params.get("draft_embedding") is not None:
            return GraphEligibility(False, "draft_embedding_present")
        if params.get("last_tokens_only") is not None:
            return GraphEligibility(False, "last_tokens_only_present")
        if params.get("capture") is not None or params.get("capture_sens") is not None:
            return GraphEligibility(False, "calibration_capture_active")
        if params.get("sim_kvq") is not None:
            return GraphEligibility(False, "sim_kvq_active")
        if params.get("recurrent_spec_step"):
            return GraphEligibility(False, "recurrent_spec_step_active")
        if bool(getattr(self.model, "loaded_tp", False)):
            return GraphEligibility(False, "tp_not_supported")
        cfg = getattr(self.model, "config", None)
        if cfg is not None and getattr(cfg, "moe_cpu_hosts", None):
            return GraphEligibility(False, "moe_cpu_offload_active")

        shape = _tensor_shape_2d(input_ids)
        if shape is None or shape[0] <= 0 or shape[1] <= 0:
            return GraphEligibility(False, "invalid_input_shape")
        bsz, q_len = shape
        num_rows = bsz * q_len

        moe_offload = None
        moe_cpp_residency = None
        pool_slots = None
        mr = self.moe_residency
        if mr is not None:
            mr_active = bool(getattr(mr, "enabled", True)) and not bool(getattr(mr, "detached", False))
            if mr_active:
                moe_offload = True
                cpp_attr = getattr(mr, "cpp_residency", None)
                if cpp_attr is not None:
                    moe_cpp_residency = bool(cpp_attr)
                elif getattr(mr, "_cpp_mgr", None) is not None:
                    moe_cpp_residency = True
                else:
                    moe_cpp_residency = False
                pool_slots = getattr(mr, "pool_slots", None)
                if pool_slots is None and hasattr(mr, "stats"):
                    try:
                        mr_st = mr.stats()
                        if not moe_cpp_residency:
                            moe_cpp_residency = bool(mr_st.get("cpp_zero_sync", False))
                        raw_ps = mr_st.get("pool_slots")
                        if raw_ps is not None:
                            pool_slots = int(raw_ps)
                    except Exception:
                        pass

        eff_moe_offload = (
            self.manager._default_moe_offload if moe_offload is None else moe_offload
        )
        eff_offload_on = (
            _env_truthy(ENV_MOE_OFFLOAD, default=False, env=self.manager._env)
            if eff_moe_offload is None
            else bool(eff_moe_offload)
        )
        elig = check_decode_eligibility(
            num_rows=num_rows,
            max_bucket=self.manager.max_bucket,
            tp=bool(getattr(self.model, "loaded_tp", False)),
            is_prefill=bool(params.get("prefill", False)),
            moe_offload=eff_moe_offload,
            moe_cpp_residency=(
                self.manager._default_moe_cpp_residency
                if moe_cpp_residency is None
                else moe_cpp_residency
            ),
            pool_slots=(
                self.manager._default_pool_slots if pool_slots is None else pool_slots
            ),
            block_table_len=None,
            max_block_table_len=None,
            enabled=self.manager.enabled,
            env=self.manager._env,
        )
        if not elig.eligible:
            return elig

        if eff_offload_on:
            env_map = self.manager._env if self.manager._env is not None else os.environ
            # On ROCm gfx1201, instantiating a private HIP graph pool alongside
            # BC_MoEResidencyManager's hipHostRegisterMapped zero-copy slab consumes
            # ~210 MiB VRAM and degrades KFD PCIe/compute scheduling across both
            # decode and eager prefill. Keep HIP graphs enabled by default for
            # resident models (EXL3_MOE_OFFLOAD=0, +73% 1s / +12% 4s) and require
            # explicit opt-in via EXL3_HIP_GRAPH_ALLOW_OFFLOAD=1 under offload.
            if not _env_truthy(ENV_ALLOW_OFFLOAD, default=False, env=env_map):
                return GraphEligibility(False, "moe_offload_hip_graph_disabled_by_default")
            split_on = _env_truthy("EXL3_MOE_SPLIT_OVERLAP", default=True, env=env_map)
            if split_on:
                raw_cap = env_map.get("EXL3_HIP_GRAPH_OFFLOAD_MAX_BSZ", "1")
                try:
                    offload_max_bsz = int(str(raw_cap).strip())
                except ValueError:
                    offload_max_bsz = 1
                if offload_max_bsz > 0 and bsz > offload_max_bsz:
                    return GraphEligibility(
                        False, f"moe_split_overlap_bsz_gt_{offload_max_bsz}"
                    )

        return elig

    def _run_orig_eager(self, input_ids: Any, params: dict[str, Any] | None) -> Any:
        t0 = self.manager._clock()
        assert self._orig_forward is not None
        out = self._orig_forward(input_ids, params)
        dt_ms = max(0.0, (self.manager._clock() - t0) * 1000.0)
        with self.manager._lock:
            self.manager._eager_calls += 1
            self.manager._eager_ms_sum += dt_ms
        return out

    def _run_post_prepare_eager(
        self,
        x: Any,
        input_ids: Any,
        params: dict[str, Any],
        *,
        t0: float | None = None,
    ) -> Any:
        start = self.manager._clock() if t0 is None else t0
        for m in getattr(self.model, "_get_prefetch_layers", ()):
            m.prefetch(x, params)
        y = self.model.forward_ls(x, params)
        self._advance_fn(input_ids, params, self.model)
        dt_ms = max(0.0, (self.manager._clock() - start) * 1000.0)
        with self.manager._lock:
            self.manager._eager_calls += 1
            self.manager._eager_ms_sum += dt_ms
        return y

    def _run_gpu_body(self, x_gpu: Any, static_params: dict[str, Any], split_idx: int) -> Any:
        if split_idx > 0 and hasattr(self.model, "run_section"):
            y = self.model.run_section(
                x_gpu,
                static_params,
                split_idx,
                len(self.model.fwd_modules),
                False,
            )
            _flush_hc_if_available(static_params)
            static_params.pop("_gr_export_next", None)
            static_params.pop("resid_defer", None)
            pending = static_params.pop("resid_pending", None)
            if pending is not None:
                y += pending
            return y
        return self.model.forward_ls(x_gpu, static_params)

    def _stage_entry_inputs(
        self,
        entry: ModelCapturedEntry,
        x_gpu_in: Any,
        params: Mapping[str, Any],
        target_device: Any,
    ) -> None:
        _copy_static_in_place(entry.static_x, x_gpu_in, non_blocking=True)
        src_bt = _resolve_source_tensor(params, "block_table", target_device)
        src_cs = _resolve_source_tensor(params, "cache_seqlens", target_device)
        _copy_static_in_place(entry.static_block_table, src_bt, non_blocking=True)
        _copy_static_in_place(entry.static_cache_seqlens, src_cs, non_blocking=True)
        if entry.static_positions is not None:
            src_pos = _resolve_source_tensor(params, "positions", target_device)
            _copy_static_in_place(entry.static_positions, src_pos, non_blocking=True)
        if entry.static_recurrent_slots is not None:
            src_rslots = _resolve_source_tensor(params, "recurrent_slots", target_device)
            _copy_static_in_place(entry.static_recurrent_slots, src_rslots, non_blocking=True)
        if entry.static_recurrent_slots_scan is not None:
            src_rscan = _resolve_source_tensor(params, "recurrent_slots_scan", target_device)
            _copy_static_in_place(entry.static_recurrent_slots_scan, src_rscan, non_blocking=True)
        if entry.static_recurrent_slots_scan_in is not None:
            src_rscan_in = _resolve_source_tensor(params, "recurrent_slots_scan_in", target_device)
            _copy_static_in_place(entry.static_recurrent_slots_scan_in, src_rscan_in, non_blocking=True)

    def _propagate_export_states(self, entry: ModelCapturedEntry, params: dict[str, Any]) -> None:
        if entry.export_states:
            params["export_states"] = [_clone_nested(t) for t in entry.export_states]

    def _evict_if_needed_locked(self) -> None:
        while len(self._captured) >= self.max_graphs:
            evict_key, evicted = self._captured.popitem(last=False)
            evicted.release()
            self._warmup_counts.pop(evict_key, None)
            self._evictions += 1

    def _wrapped_forward(self, input_ids: Any, params: dict[str, Any] | None = None) -> Any:
        if not self.manager.enabled:
            assert self._orig_forward is not None
            return self._orig_forward(input_ids, params)

        with _inference_mode_ctx(input_ids):
            if params is not None:
                with self.manager._lock:
                    self._check_external_invalidation_locked(params)

            elig = self._check_pre_prepare(input_ids, params)
            if not elig.eligible:
                with self.manager._lock:
                    self.manager._record_fallback(elig.reason)
                return self._run_orig_eager(input_ids, params)

            assert params is not None
            t0 = self.manager._clock()
            x = self.model.prepare_inputs(input_ids, params)

            shape = _tensor_shape_2d(input_ids)
            assert shape is not None
            bsz, q_len = shape

            bt_shape = _tensor_shape_2d(params.get("block_table"))
            cs_len = _tensor_shape_1d(params.get("cache_seqlens"))
            if bt_shape is None or bt_shape[0] != bsz or cs_len != bsz:
                with self.manager._lock:
                    self.manager._record_fallback("invalid_attn_tables")
                return self._run_post_prepare_eager(x, input_ids, params, t0=t0)
            bt_width = bt_shape[1]

            bt_obj = params.get("block_table")
            if _is_torch_tensor(bt_obj) and getattr(bt_obj.device, "type", None) == "cuda":
                if bt_obj.data_ptr() % 16 != 0:
                    with self.manager._lock:
                        self.manager._record_fallback("block_table_unaligned")
                    return self._run_post_prepare_eager(x, input_ids, params, t0=t0)

            rs = params.get("recurrent_states")
            recurrent_history = bool(params.get("recurrent_history", False))
            if rs is not None:
                if len(rs) != bsz:
                    with self.manager._lock:
                        self.manager._record_fallback("recurrent_state_batch_mismatch")
                    return self._run_post_prepare_eager(x, input_ids, params, t0=t0)
                if (
                    params.get("recurrent_slots") is None
                    or params.get("recurrent_slots_scan") is None
                    or (recurrent_history and params.get("recurrent_slots_scan_in") is None)
                ):
                    with self.manager._lock:
                        self.manager._record_fallback("recurrent_slots_missing")
                    return self._run_post_prepare_eager(x, input_ids, params, t0=t0)

            # Determine QSA regime strictly without GPU->CPU sync.
            regime = 0
            if self.qsa_threshold is not None:
                max_seq = _max_host_seqlen(params)
                if max_seq is None:
                    with self.manager._lock:
                        self.manager._record_fallback("qsa_missing_host_seqlens")
                    return self._run_post_prepare_eager(x, input_ids, params, t0=t0)
                t_total = max_seq + q_len
                if t_total > self.qsa_threshold:
                    regime = 1
                    if bsz == 1:
                        with self.manager._lock:
                            self.manager._record_fallback("qsa_single_row_sparse_scalar_pos")
                        return self._run_post_prepare_eager(x, input_ids, params, t0=t0)

            split_idx = _embedding_split_idx(self.model)
            target_device, single_gpu = _infer_target_device(
                self.model, split_idx, x, self.manager._device
            )
            if not single_gpu:
                with self.manager._lock:
                    self.manager._record_fallback("multi_device_split_not_supported")
                return self._run_post_prepare_eager(x, input_ids, params, t0=t0)

            has_positions = params.get("positions") is not None
            export_sig = _extract_export_sig(params)
            key = ModelGraphKey(
                bsz=bsz,
                q_len=q_len,
                bt_width=bt_width,
                regime=regime,
                recurrent_history=recurrent_history,
                has_positions=has_positions,
                export_sig=export_sig,
            )

            with self.manager._lock:
                if key in self._blacklisted:
                    self.manager._record_fallback("bucket_blacklisted")
                    do_eager = True
                    do_capture = False
                    entry: ModelCapturedEntry | None = None
                elif key in self._captured:
                    entry = self._captured[key]
                    self._captured.move_to_end(key)
                    do_eager = False
                    do_capture = False
                else:
                    warmed = self._warmup_counts.get(key, 0)
                    if warmed < self.manager.warmup_threshold:
                        self._warmup_counts[key] = warmed + 1
                        self.manager._warmup_steps_done += 1
                        do_eager = True
                        do_capture = False
                        entry = None
                    else:
                        do_eager = False
                        do_capture = True
                        entry = None

            if do_eager:
                return self._run_post_prepare_eager(x, input_ids, params, t0=t0)

            # Run CPU embedding / PLE prefix eagerly when present before GPU layers.
            x_gpu_in = x
            if split_idx > 0:
                for m in getattr(self.model, "_get_prefetch_layers", ()):
                    m.prefetch(x, params)
                x_gpu_in = self.model.run_section(x, params, 0, split_idx, False)
                _flush_hc_if_available(params)
                params.pop("_gr_export_next", None)
                params.pop("resid_defer", None)
                pending_pre = params.pop("resid_pending", None)
                if pending_pre is not None:
                    x_gpu_in = x_gpu_in + pending_pre

            if do_capture:
                return self._capture_and_replay(
                    key=key,
                    input_ids=input_ids,
                    x_gpu_in=x_gpu_in,
                    params=params,
                    split_idx=split_idx,
                    target_device=target_device,
                    regime=regime,
                    recurrent_history=recurrent_history,
                    has_positions=has_positions,
                    t0=t0,
                )

            assert entry is not None
            return self._replay_captured(
                entry=entry,
                key=key,
                input_ids=input_ids,
                x_gpu_in=x_gpu_in,
                params=params,
                split_idx=split_idx,
                target_device=target_device,
                t0=t0,
            )

    def _replay_captured(
        self,
        *,
        entry: ModelCapturedEntry,
        key: ModelGraphKey,
        input_ids: Any,
        x_gpu_in: Any,
        params: dict[str, Any],
        split_idx: int,
        target_device: Any,
        t0: float,
    ) -> Any:
        try:
            with self.manager._lock:
                t_rep = self.manager._clock()
                self._stage_entry_inputs(entry, x_gpu_in, params, target_device)
                if params.get("recurrent_states") is not None:
                    entry.static_params["recurrent_states"] = params["recurrent_states"]
                try:
                    backend = self.manager._get_backend()
                    backend.replay(entry.graph, stream=self.manager._capture_stream)
                finally:
                    entry.static_params["recurrent_states"] = None
                self._propagate_export_states(entry, params)
                out = _clone_nested(entry.static_logits)
                replay_ms = max(0.0, (self.manager._clock() - t_rep) * 1000.0)
                entry.replay_count += 1
                entry.total_replay_ms += replay_ms
                self.manager._replays += 1
                self.manager._replay_ms_sum += replay_ms
            # Keep GDNLayerState.spec_shape synchronized on host after graph replay so
            # subsequent MTP draft rewinds (replay_job) see the replayed (bsz, q_len, 1).
            if key.recurrent_history:
                rs = params.get("recurrent_states")
                if rs:
                    rcache = getattr(rs[0], "cache", None)
                    if rcache is not None and hasattr(rcache, "get_all_recurrent_layers"):
                        spec_shape = (key.bsz, key.q_len, 1)
                        for rsl in rcache.get_all_recurrent_layers().values():
                            if hasattr(rsl, "spec_shape"):
                                rsl.spec_shape = spec_shape
            self._advance_fn(input_ids, params, self.model)
            return out
        except Exception as exc:
            reason = f"replay_error:{type(exc).__name__}"
            with self.manager._lock:
                removed = self._captured.pop(key, None)
                if removed is not None:
                    removed.release()
                self._blacklisted[key] = reason
                self.manager._record_fallback(reason)
            return self._run_post_prepare_eager_after_embed(
                x_gpu_in, input_ids, params, t0=t0, split_idx=split_idx
            )

    def _run_post_prepare_eager_after_embed(
        self,
        x_gpu_in: Any,
        input_ids: Any,
        params: dict[str, Any],
        *,
        t0: float,
        split_idx: int = 1,
    ) -> Any:
        if split_idx > 0 and hasattr(self.model, "run_section"):
            y = self.model.run_section(x_gpu_in, params, split_idx, len(self.model.fwd_modules), False)
            _flush_hc_if_available(params)
            params.pop("_gr_export_next", None)
            params.pop("resid_defer", None)
            pending = params.pop("resid_pending", None)
            if pending is not None:
                y += pending
        else:
            y = self.model.forward_ls(x_gpu_in, params)
        self._advance_fn(input_ids, params, self.model)
        dt_ms = max(0.0, (self.manager._clock() - t0) * 1000.0)
        with self.manager._lock:
            self.manager._eager_calls += 1
            self.manager._eager_ms_sum += dt_ms
        return y

    def _capture_and_replay(
        self,
        *,
        key: ModelGraphKey,
        input_ids: Any,
        x_gpu_in: Any,
        params: dict[str, Any],
        split_idx: int,
        target_device: Any,
        regime: int,
        recurrent_history: bool,
        has_positions: bool,
        t0: float,
    ) -> Any:
        entry: ModelCapturedEntry | None = None
        try:
            with self.manager._lock:
                backend = self.manager._get_backend()
                pool_handle = self.manager._ensure_pool_handle(backend)
                stream = self.manager._ensure_capture_stream(backend)

                src_bt = _resolve_source_tensor(params, "block_table", target_device)
                src_cs = _resolve_source_tensor(params, "cache_seqlens", target_device)
                src_pos = (
                    _resolve_source_tensor(params, "positions", target_device)
                    if has_positions
                    else None
                )
                src_rslots = _resolve_source_tensor(params, "recurrent_slots", target_device)
                src_rscan = _resolve_source_tensor(params, "recurrent_slots_scan", target_device)
                src_rscan_in = (
                    _resolve_source_tensor(params, "recurrent_slots_scan_in", target_device)
                    if recurrent_history
                    else None
                )

                static_x = _alloc_static_like(backend, x_gpu_in, target_device)
                static_bt = _alloc_static_like(backend, src_bt, target_device)
                static_cs = _alloc_static_like(backend, src_cs, target_device)
                static_pos = _alloc_static_like(backend, src_pos, target_device) if src_pos is not None else None
                static_rslots = (
                    _alloc_static_like(backend, src_rslots, target_device)
                    if src_rslots is not None
                    else None
                )
                static_rscan = (
                    _alloc_static_like(backend, src_rscan, target_device)
                    if src_rscan is not None
                    else None
                )
                static_rscan_in = (
                    _alloc_static_like(backend, src_rscan_in, target_device)
                    if src_rscan_in is not None
                    else None
                )

                static_host_seqlens: Any = None
                if self.qsa_threshold is not None:
                    host_val = (self.qsa_threshold + 1) if regime == 1 else 0
                    template = (
                        params.get("host_seqlens")
                        if params.get("host_seqlens") is not None
                        else params.get("cache_seqlens")
                    )
                    static_host_seqlens = _make_static_host_seqlens(key.bsz, host_val, template)

                dev_cache: dict[Any, Any] = {}
                _populate_dev_cache(
                    dev_cache,
                    target_device,
                    (
                        static_bt,
                        static_cs,
                        static_pos,
                        static_rslots,
                        static_rscan,
                        static_rscan_in,
                    ),
                    static_cache_seqlens=static_cs,
                    static_host_seqlens=static_host_seqlens,
                )

                static_params: dict[str, Any] = {
                    "attn_mode": "flash_attn",
                    "causal": True,
                    "block_table": static_bt,
                    "cache_seqlens": static_cs,
                    "cache": params.get("cache") if params.get("cache") is not None else self.cache,
                    "positions": static_pos,
                    "position_ids": None,
                    "recurrent_history": recurrent_history,
                    "pinned_staging": False,
                    "dev_cache": dev_cache,
                }
                if static_host_seqlens is not None:
                    static_params["host_seqlens"] = static_host_seqlens
                if static_rslots is not None:
                    static_params["recurrent_slots"] = static_rslots
                if static_rscan is not None:
                    static_params["recurrent_slots_scan"] = static_rscan
                if static_rscan_in is not None:
                    static_params["recurrent_slots_scan_in"] = static_rscan_in
                if params.get("export_state_norm_keys") is not None:
                    static_params["export_state_norm_keys"] = set(params["export_state_norm_keys"])
                if params.get("export_state_layers") is not None:
                    static_params["export_state_layers"] = set(params["export_state_layers"])
                if key.export_sig[0] or key.export_sig[1]:
                    static_params["export_states"] = []

                graph = backend.create_graph()
                entry = ModelCapturedEntry(
                    key=key,
                    graph=graph,
                    pool_handle=pool_handle,
                    static_x=static_x,
                    static_block_table=static_bt,
                    static_cache_seqlens=static_cs,
                    static_host_seqlens=static_host_seqlens,
                    static_positions=static_pos,
                    static_recurrent_slots=static_rslots,
                    static_recurrent_slots_scan=static_rscan,
                    static_recurrent_slots_scan_in=static_rscan_in,
                    static_params=static_params,
                )

                self._stage_entry_inputs(entry, x_gpu_in, params, target_device)
                if params.get("recurrent_states") is not None:
                    static_params["recurrent_states"] = params["recurrent_states"]

                def _body() -> None:
                    if "export_states" in static_params:
                        static_params["export_states"].clear()
                    entry.static_logits = self._run_gpu_body(static_x, static_params, split_idx)
                    entry.export_states = list(static_params.get("export_states") or ())

                t_cap = self.manager._clock()
                try:
                    backend.capture(graph, _body, pool=pool_handle, stream=stream)
                finally:
                    static_params["recurrent_states"] = None
                capture_ms = max(0.0, (self.manager._clock() - t_cap) * 1000.0)

                if params.get("recurrent_states") is not None:
                    static_params["recurrent_states"] = params["recurrent_states"]
                t_rep = self.manager._clock()
                try:
                    backend.replay(graph, stream=stream)
                finally:
                    static_params["recurrent_states"] = None
                self._propagate_export_states(entry, params)
                out = _clone_nested(entry.static_logits)
                replay_ms = max(0.0, (self.manager._clock() - t_rep) * 1000.0)

                entry.capture_count = 1
                entry.replay_count = 1
                entry.last_capture_ms = capture_ms
                entry.total_replay_ms = replay_ms
                self._evict_if_needed_locked()
                self._captured[key] = entry
                self.manager._captures += 1
                self.manager._replays += 1
                self.manager._replay_ms_sum += replay_ms

            self._advance_fn(input_ids, params, self.model)
            return out
        except Exception as exc:
            if entry is not None:
                entry.release()
                entry = None
            reason = f"capture_error:{type(exc).__name__}"
            with self.manager._lock:
                self._captured.pop(key, None)
                self._blacklisted[key] = reason
                self.manager._record_fallback(reason)
            return self._run_post_prepare_eager_after_embed(
                x_gpu_in, input_ids, params, t0=t0, split_idx=split_idx
            )


def attach_hip_graphs_to_model(
    model: Any,
    manager: HIPGraphDecodeManager,
    *,
    cache: Any = None,
    moe_residency: Any = None,
    max_graphs: int | None = None,
    qsa_threshold: int | None = None,
    advance_fn: Callable[[Any, dict[str, Any], Any], Any] | None = None,
) -> ModelForwardHIPGraphHook:
    """Attach a :class:`ModelForwardHIPGraphHook` to ``model.forward`` and return it."""
    hook = ModelForwardHIPGraphHook(
        model,
        manager,
        cache=cache,
        moe_residency=moe_residency,
        max_graphs=max_graphs,
        qsa_threshold=qsa_threshold,
        advance_fn=advance_fn,
    )
    return hook.attach()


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
    "DEFAULT_MAX_GRAPHS",
    "MAX_CPP_RESIDENCY_POOL_SLOTS",
    "ENV_ENABLE",
    "ENV_BUCKETS",
    "ENV_WARMUP",
    "ENV_MAX_GRAPHS",
    "hip_graph_decode_enabled",
    "parse_bucket_sizes",
    "parse_warmup_steps",
    "parse_max_graphs",
    "round_up_bucket",
    "GraphEligibility",
    "BucketKey",
    "check_decode_eligibility",
    "StaticDecodeArena",
    "CapturedBucket",
    "TorchHIPGraphBackend",
    "HIPGraphDecodeManager",
    "ModelGraphKey",
    "ModelCapturedEntry",
    "ModelForwardHIPGraphHook",
    "attach_hip_graphs_to_model",
]
