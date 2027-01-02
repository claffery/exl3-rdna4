"""Optional single-device GDN checkpoint upload: enqueue copies, fence once."""
from __future__ import annotations

from functools import lru_cache
import os
import threading

from .gdn_compress import (
    CompressedGDNTensor,
    compress_recurrent_state,
    compress_stashed_checkpoint,
    compressed_gdn_bytes_multiplier,
    decompress_recurrent_state,
    decompress_stashed_checkpoint,
    get_gdn_compress_mode,
)


def _async_fence_enabled() -> bool:
    val = os.environ.get("EXL3_GDN_ASYNC_FENCE", "1").strip().lower()
    return val not in ("0", "false", "off", "no")


def _make_event(stream):
    if hasattr(stream, "create_event"):
        return stream.create_event()
    import torch

    return torch.cuda.Event()


def _alloc_pinned(shape, dtype):
    import torch

    try:
        return torch.empty(shape, dtype=dtype, pin_memory=torch.cuda.is_available())
    except RuntimeError:
        return torch.empty(shape, dtype=dtype)


class _StagingSlot:
    def __init__(self, signature):
        self.state = [_alloc_pinned(state_shape, state_dtype) for _, state_shape, state_dtype, _, _ in signature]
        self.conv = [_alloc_pinned(conv_shape, conv_dtype) for _, _, _, conv_shape, conv_dtype in signature]
        self.event = None
        self.pending = False


class _StagingRing:
    """2-slot pinned host staging ring so stashed HostPool buffers are safe to recycle on return."""

    def __init__(self, signature, num_slots: int = 2):
        self.signature = signature
        self.slots = [_StagingSlot(signature) for _ in range(num_slots)]
        self.cursor = 0

    def next_slot(self) -> _StagingSlot:
        slot = self.slots[self.cursor]
        self.cursor = (self.cursor + 1) % len(self.slots)
        return slot


_RINGS_LOCK = threading.Lock()
_RINGS: dict[tuple, _StagingRing] = {}


def _get_ring(signature: tuple) -> _StagingRing:
    with _RINGS_LOCK:
        ring = _RINGS.get(signature)
        if ring is None:
            ring = _StagingRing(signature, num_slots=2)
            _RINGS[signature] = ring
        return ring


_RESTORE_CTX = threading.local()


def set_active_restore_stream(stream, pending_events: list | None = None):
    """Register (or clear when ``stream`` is ``None``) the active async restore stream."""
    prev = (
        getattr(_RESTORE_CTX, "stream", None),
        getattr(_RESTORE_CTX, "pending_events", None),
    )
    _RESTORE_CTX.stream = stream
    _RESTORE_CTX.pending_events = pending_events
    return prev


def get_active_restore_stream():
    """Return ``(stream, pending_events)`` for the current thread, or ``(None, None)``."""
    return (
        getattr(_RESTORE_CTX, "stream", None),
        getattr(_RESTORE_CTX, "pending_events", None),
    )


def _is_pageable_cpu(tensor) -> bool:
    dev = getattr(tensor, "device", None)
    if getattr(dev, "type", None) != "cpu":
        return False
    is_pinned = getattr(tensor, "is_pinned", None)
    return not (callable(is_pinned) and is_pinned())


def _try_decompress_on_target_device(state, dst_state, *, safe_pageable: bool = False):
    """Transfer compressed int8/fp8 payload to GPU and decompress on-device (~4 ms vs ~450 ms CPU).

    Returns a decompressed tensor on ``dst_state.device`` when both ``state`` is a
    torch-backed ``CompressedGDNTensor`` and ``dst_state`` resides on a CUDA/HIP device,
    otherwise returns ``None`` so callers fall back to CPU decompression.
    When ``safe_pageable=True``, pageable CPU tensors are copied without
    ``non_blocking=True`` so GC or HostPool reuse cannot free host memory mid-DMA.
    """
    if not isinstance(state, CompressedGDNTensor):
        return None
    dst_dev = getattr(dst_state, "device", None)
    if getattr(dst_dev, "type", None) != "cuda":
        return None
    data = getattr(state, "data", None)
    if not hasattr(data, "to"):
        return None
    scales = getattr(state, "scales", None)
    data_nb = not (safe_pageable and _is_pageable_cpu(data))
    gpu_data = data.to(dst_dev, non_blocking=True) if data_nb else data.to(dst_dev)
    if scales is not None and hasattr(scales, "to"):
        scales_nb = not (safe_pageable and _is_pageable_cpu(scales))
        gpu_scales = scales.to(dst_dev, non_blocking=True) if scales_nb else scales.to(dst_dev)
    else:
        gpu_scales = scales
    gpu_packed = CompressedGDNTensor(
        data=gpu_data,
        scales=gpu_scales,
        shape=state.shape,
        dtype=state.dtype,
        orig_itemsize=state.orig_itemsize,
        mode=state.mode,
        backend=state.backend,
        axis=state.axis,
    )
    return decompress_recurrent_state(gpu_packed)


def _upload_compressed_deferred(layers, stashed, slot, parity, stream, event_sink) -> None:
    """Enqueue GPU-compressed GDN checkpoint copies onto ``stream`` without blocking sync."""
    row = 2 * slot + parity
    try:
        for key, layer in layers:
            state, conv = stashed[key]
            dst_state = layer.recurrent_state[row:row + 1]
            width = layer.module.conv_kernel_size
            dst_conv = layer.conv_state[slot, :, :width]
            if isinstance(state, CompressedGDNTensor):
                gpu_recon = _try_decompress_on_target_device(state, dst_state, safe_pageable=True)
                state = gpu_recon if gpu_recon is not None else decompress_recurrent_state(state)
            dst_state.copy_(state, non_blocking=not _is_pageable_cpu(state))
            # Copy tiny HostPool-backed conv_state synchronously so immediate HostPool
            # recycling on eviction/compaction cannot race with async DMA.
            dst_conv.copy_(conv, non_blocking=False)
    except Exception:
        stream.synchronize()
        raise

    ev = _make_event(stream)
    ev.record(stream)
    if event_sink is not None:
        event_sink.append(ev)


def _upload_blocking(layers, stashed, slot, parity, stream) -> None:
    """Original blocking-call path preserving pooled host buffer lifetime."""
    row = 2 * slot + parity
    try:
        for key, layer in layers:
            state, conv = stashed[key]
            dst_state = layer.recurrent_state[row:row + 1]
            if isinstance(state, CompressedGDNTensor):
                gpu_recon = _try_decompress_on_target_device(state, dst_state)
                state = gpu_recon if gpu_recon is not None else decompress_recurrent_state(state)
            width = layer.module.conv_kernel_size
            dst_state.copy_(state, non_blocking=True)
            layer.conv_state[slot, :, :width].copy_(conv, non_blocking=True)
    finally:
        stream.synchronize()


def upload(layers, stashed, slot, parity, stream, defer_sync: bool = False, event_sink: list | None = None):
    """Upload GDN checkpoint tensors to device.

    When EXL3_GDN_ASYNC_FENCE=1 (default), copies stashed HostPool tensors into a
    2-slot pinned host staging ring, enqueues async H2D copies, and records a CUDA
    event without synchronizing compute_stream. When ``stashed`` contains
    torch-backed ``CompressedGDNTensor`` entries targeting CUDA/HIP, transfers the
    2x-smaller compressed payload over PCIe and decompresses directly on GPU (~4 ms
    vs ~450 ms on CPU). When ``defer_sync=True`` (used with a dedicated async
    ``restore_stream``), both uncompressed (via pinned staging ring) and
    GPU-compressed uploads avoid blocking ``stream.synchronize()`` and append a
    recorded CUDA event to ``event_sink``. Falls back to blocking sync when
    EXL3_GDN_ASYNC_FENCE=0 or on any shape/dtype/device mismatch.
    """
    if not _async_fence_enabled() or not layers:
        _upload_blocking(layers, stashed, slot, parity, stream)
        return

    row = 2 * slot + parity
    # Fast path for compressed checkpoints targeting GPU: transfer compact int8/fp8
    # payload over PCIe and decompress directly on-device rather than decompressing on CPU.
    has_gpu_compressed = False
    for key, layer in layers:
        if key not in stashed:
            _upload_blocking(layers, stashed, slot, parity, stream)
            return
        state, _ = stashed[key]
        if isinstance(state, CompressedGDNTensor):
            dst_state = layer.recurrent_state[row:row + 1]
            if getattr(getattr(dst_state, "device", None), "type", None) == "cuda" and hasattr(state.data, "to"):
                has_gpu_compressed = True
                break
    if has_gpu_compressed:
        if defer_sync:
            _upload_compressed_deferred(layers, stashed, slot, parity, stream, event_sink)
        else:
            _upload_blocking(layers, stashed, slot, parity, stream)
        return

    sig_parts = []
    pairs = []
    for key, layer in layers:
        state, conv = stashed[key]
        if isinstance(state, CompressedGDNTensor):
            state = decompress_recurrent_state(state)
        if (
            getattr(getattr(state, "device", None), "type", None) != "cpu"
            or getattr(getattr(conv, "device", None), "type", None) != "cpu"
        ):
            _upload_blocking(layers, stashed, slot, parity, stream)
            return
        width = layer.module.conv_kernel_size
        dst_state = layer.recurrent_state[row:row + 1]
        dst_conv = layer.conv_state[slot, :, :width]
        if (
            state.shape != dst_state.shape
            or state.dtype != dst_state.dtype
            or conv.shape != dst_conv.shape
            or conv.dtype != dst_conv.dtype
        ):
            _upload_blocking(layers, stashed, slot, parity, stream)
            return
        sig_parts.append((key, tuple(state.shape), state.dtype, tuple(conv.shape), conv.dtype))
        pairs.append((state, conv, dst_state, dst_conv))

    ring = _get_ring(tuple(sig_parts))
    ring_slot = ring.next_slot()

    if ring_slot.pending and ring_slot.event is not None:
        ring_slot.event.synchronize()
        ring_slot.pending = False

    # Copy out of HostPool buffers before returning so immediate eviction/reuse is safe.
    for idx, (state, conv, _, _) in enumerate(pairs):
        ring_slot.state[idx].copy_(state)
        ring_slot.conv[idx].copy_(conv)

    try:
        for idx, (_, _, dst_state, dst_conv) in enumerate(pairs):
            dst_state.copy_(ring_slot.state[idx], non_blocking=True)
            dst_conv.copy_(ring_slot.conv[idx], non_blocking=True)
    except Exception:
        stream.synchronize()
        raise

    if ring_slot.event is None:
        ring_slot.event = _make_event(stream)
    ring_slot.event.record(stream)
    ring_slot.pending = True

    if defer_sync and event_sink is not None:
        ev = _make_event(stream)
        ev.record(stream)
        event_sink.append(ev)


@lru_cache(maxsize=1)
def specialized_types():
    import torch
    from exllamav3.cache.recurrent import host_copy
    from exllamav3.modules.gated_delta_net import GDNLayerState, GDNState

    class SingleFenceGDNState(GDNState):
        def __init__(self, *args, **kwargs):
            super().__init__(*args, **kwargs)
            mode = get_gdn_compress_mode()
            if not self.exported and mode != "off":
                total = 0
                for layer in self.cache.get_all_recurrent_layers().values():
                    if type(layer) is GDNLayerState:
                        conv_b = layer.module.fdim_qkv * layer.module.conv_kernel_size * 2
                        elem_sz = layer.recurrent_state.element_size()
                        rec_b = (
                            layer.module.num_v_heads
                            * layer.module.k_head_dim
                            * layer.module.v_head_dim
                            * elem_sz
                        )
                        mult = compressed_gdn_bytes_multiplier(mode, base_bytes_per_elem=elem_sz)
                        total += conv_b + int(round(rec_b * mult))
                    else:
                        total += layer.get_checkpoint_size()
                self.checkpoint_size = total

        def stash(self, *args, **kwargs):
            mode = get_gdn_compress_mode()
            if mode == "off" or self.cache.model.loaded_tp:
                return super().stash(*args, **kwargs)
            layers = list(self.cache.get_all_recurrent_layers().items())
            if not layers:
                return super().stash(*args, **kwargs)

            # Compress CUDA/HIP GDN recurrent states directly on GPU before D2H copy:
            # ~20x faster than CPU quantization and cuts D2H PCIe traffic by ~2x.
            stashed = self.stash_header()
            row = 2 * self.slot + self.parity
            gpu_pending = []
            with torch.no_grad():
                for key, layer in layers:
                    if type(layer) is GDNLayerState and getattr(layer.recurrent_state.device, "type", None) == "cuda":
                        cdim = layer.module.conv_kernel_size
                        packed_gpu = compress_recurrent_state(layer.recurrent_state[row : row + 1], mode=mode)
                        gpu_pending.append((key, packed_gpu, layer.conv_state[self.slot, :, :cdim]))
                    elif isinstance(layer, GDNLayerState):
                        rec_cpu, conv_cpu = layer.stash(self.slot, self.position, self.parity)
                        stashed[key] = (compress_recurrent_state(rec_cpu, mode=mode), conv_cpu)
                    else:
                        stashed[key] = layer.stash(self.slot, self.position)

            for key, pg, conv_gpu in gpu_pending:
                data_cpu = pg.data.to("cpu")
                scales_cpu = (
                    pg.scales.to("cpu")
                    if (pg.scales is not None and hasattr(pg.scales, "to"))
                    else pg.scales
                )
                conv_cpu = host_copy(conv_gpu)
                stashed[key] = (
                    CompressedGDNTensor(
                        data=data_cpu,
                        scales=scales_cpu,
                        shape=pg.shape,
                        dtype=pg.dtype,
                        orig_itemsize=pg.orig_itemsize,
                        mode=pg.mode,
                        backend=pg.backend,
                        axis=pg.axis,
                    ),
                    conv_cpu,
                )
            return stashed

        def unstash(self, stashed):
            layers = list(self.cache.get_all_recurrent_layers().items())
            if (self.position != stashed.get('position') or self.cache.model.loaded_tp or not layers
                    or any(type(layer) is not GDNLayerState for _, layer in layers)):
                if any(isinstance(v, tuple) and len(v) == 2 and isinstance(v[0], CompressedGDNTensor) for v in stashed.values()):
                    stashed = decompress_stashed_checkpoint(stashed)
                return super().unstash(stashed)
            device = layers[0][1].recurrent_state.device
            if device.type != 'cuda' or any(layer.recurrent_state.device != device or layer.conv_state.device != device
                                            for _, layer in layers):
                if any(isinstance(v, tuple) and len(v) == 2 and isinstance(v[0], CompressedGDNTensor) for v in stashed.values()):
                    stashed = decompress_stashed_checkpoint(stashed)
                return super().unstash(stashed)
            active_stream, pending_events = get_active_restore_stream()
            if active_stream is not None:
                # Fence compute_stream -> active_stream before writing reused GDN slot
                # so prior occupant kernels or D2H stashes complete before H2D overwrite.
                cstream = torch.cuda.current_stream(device)
                ev_cstream = _make_event(cstream)
                ev_cstream.record(cstream)
                active_stream.wait_event(ev_cstream)
                with torch.cuda.stream(active_stream):
                    upload(
                        layers,
                        stashed,
                        self.slot,
                        self.parity,
                        active_stream,
                        defer_sync=True,
                        event_sink=pending_events,
                    )
                return
            stream = torch.cuda.current_stream(device)
            upload(layers, stashed, self.slot, self.parity, stream)

    return GDNState, SingleFenceGDNState


def enable(cache):
    base, specialized = specialized_types()
    if cache is None or cache.recurrent_state_cls is not base:
        return False
    cache.recurrent_state_cls = specialized
    return True
