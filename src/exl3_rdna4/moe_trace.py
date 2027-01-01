"""Bounded, passive capture for the native EXL3 std router (single GPU/sequence)."""
from collections import deque
from functools import wraps
import inspect
import time


def _walk(modules):
    seen = set()
    pending = list(reversed(modules))
    while pending:
        module = pending.pop()
        if id(module) not in seen:
            seen.add(id(module))
            yield module
            pending.extend(reversed(module.modules))


def _payload_bytes(layers, device):
    """Routed expert tensor payload only; exclude router/shared experts/allocator padding."""
    intervals = []
    footprint = {}
    for module in layers:
        res_mgr = getattr(module, "_residency_mgr", None)
        if res_mgr is not None and getattr(res_mgr, "packed_bytes", 0) > 0:
            footprint[module.key] = [int(res_mgr.packed_bytes)] * module.num_experts
            continue
        axes = (module.gates, module.ups, module.downs) if module.gated else (module.ups, module.downs)
        if any(len(a) != module.num_experts for a in axes):
            raise RuntimeError(f'unsupported expert sharding: {module.key}')
        sizes = []
        for projections in zip(*axes, strict=True):
            spans = set()
            for proj in projections:
                if getattr(proj.inner, 'quant_type', None) != 'exl3':
                    raise RuntimeError(f'{module.key}: expected loaded native EXL3 expert projections')
                # Direct fields avoid materializing tensor copies just to count bytes.
                for name in ('trellis', 'suh', 'svh', 'bias', 'mcg_tensor', 'mul1_tensor'):
                    tensor = getattr(proj.inner, name, None)
                    if tensor is None or tensor.device != device or not tensor.numel():
                        continue
                    if not tensor.is_contiguous():
                        raise RuntimeError('non-contiguous expert storage cannot be attributed')
                    start = tensor.data_ptr()
                    spans.add((start, start + tensor.numel() * tensor.element_size()))
            sizes.append(sum(end - start for start, end in spans))
            intervals.extend(spans)
        if not all(sizes):
            raise RuntimeError(f'{module.key}: empty expert footprint')
        footprint[module.key] = sizes
    intervals.sort()
    if any(end > start for (_, end), (start, _) in zip(intervals, intervals[1:])):
        raise RuntimeError('overlapping payload shared across experts; refusing to double-count it')
    return footprint


class MoETrace:
    """Use router destinations directly; one stream-ordered D2H per captured forward.

    GPU scratch is reused on the compute stream after its copy. A bounded ring of
    pinned host slots is reused only after its event completes. Pageable NumPy
    snapshots are retained under a hard payload limit; never write raw traces.
    """

    def __init__(self, model, max_rows, limit_mib=384, *, slots=2, allow_multi_batch=False, ids_only=False):
        import torch
        from exllamav3.modules.block_sparse_mlp import BlockSparseMLP
        from exllamav3.modules.block_sparse_mlp_routing import routing_std

        if 'trace_buffers' not in inspect.signature(routing_std).parameters:
            raise RuntimeError('apply and sync the experimental passive MoE routing patch first')
        if model.loaded_tp or model.pipeline is not None:
            raise ValueError('trace supports single-device non-pipelined inference only')
        layers = [m for m in _walk(model.modules) if isinstance(m, BlockSparseMLP)]
        if not layers or any(m.router_type != 'std' or not m.is_quantized or m.routing_fn is not routing_std
                             or m.cpu_offload or m.cpu_split_first is not None or m.routing_cfg is None
                             or m.config.infer_params.no_reconstruct for m in layers):
            raise ValueError('trace requires native resident std-router EXL3 layers')
        shape = {(torch.device(m.device), m.num_experts, m.num_experts_per_tok, m.router_dtype) for m in layers}
        if len(shape) != 1:
            raise ValueError('trace requires a homogeneous router tensor layout on one device')
        self.device, self.experts, self.top_k, score_type = shape.pop()
        if self.device.type != 'cuda' or score_type not in (torch.float, torch.half):
            raise ValueError('unsupported router storage device or dtype')
        self.index = {id(m): i for i, m in enumerate(layers)}
        self.names = [m.key for m in layers]
        if len(set(self.names)) != len(self.names):
            raise ValueError('trace needs unique MoE layer keys')
        self.expert_bytes = _payload_bytes(layers, self.device)
        self.torch = torch
        self.fields = ((score_type, self.experts, 4 if score_type == torch.float else 2),
                       (torch.long, self.top_k, 8), (torch.half, self.top_k, 2))
        self.max_rows = max_rows
        self.allow_multi_batch = bool(allow_multi_batch)
        self.ids_only = bool(ids_only)
        if max_rows <= 0 or limit_mib <= 0 or slots < 2:
            raise ValueError('invalid trace bounds')
        self.limit = limit_mib * (1 << 20)
        self.size = self._layout(max_rows)[-1][1]
        self.gpu = torch.empty(self.size, dtype=torch.uint8, device=self.device)
        self.slots = [torch.empty(self.size, dtype=torch.uint8, pin_memory=True) for _ in range(slots)]
        self.ready = [torch.cuda.Event() for _ in self.slots]
        self.free = deque(range(slots))
        self.pending = deque()
        self.records = []
        self.accounted_bytes = self.dropped_passes = self.dropped_rows = self.wait_count = 0
        self.request = 0
        self.origin_ns = time.monotonic_ns()
        self.stream_id = None
        self.active = None

        for phase, attr in (('prefill', 'prefill'), ('decode', 'forward')):
            original = getattr(model, attr)
            setattr(model, attr, self._wrap(original, phase))

    def _layout(self, rows):
        result = []
        offset = 0
        for dtype, width, itemsize in self.fields:
            offset = (offset + 7) & ~7
            end = offset + len(self.names) * rows * width * itemsize
            result.append((offset, end, dtype, width))
            offset = end
        return result

    def _views(self, buffer, layout, rows):
        return tuple(buffer[a:b].view(dtype).view(len(self.names), rows, width)
                     for a, b, dtype, width in layout)

    def begin_request(self):
        self.request += 1

    def buffers(self, module, rows):
        """Called by the patched layer before native routing solutions are written."""
        ix = self.index[id(module)]
        batch_rows, views, used = self.active
        if rows != batch_rows or ix in used:
            raise RuntimeError('unexpected MoE batch/duplicate layer in one trace pass')
        used.append(ix)
        return tuple(v[ix] for v in views)

    def _wrap(self, forward, phase):
        @wraps(forward)
        def run(input_ids, params=None):
            if not self.request:
                return forward(input_ids, params)
            if input_ids.ndim != 2 or params is None:
                if self.allow_multi_batch:
                    self.dropped_passes += 1
                    return forward(input_ids, params)
                raise RuntimeError('trace expects one active text sequence')
            if not self.allow_multi_batch and input_ids.shape[0] != 1:
                raise RuntimeError('trace expects one active text sequence')
            # Generator staging provides CPU sequence positions. Never read a GPU scalar here.
            pos = params.get('cache_seqlens')
            if self.allow_multi_batch:
                if pos is not None and pos.device.type == 'cpu' and pos.numel() >= 1:
                    position = int(pos.reshape(-1)[0].item())
                else:
                    position = -1
            else:
                if pos is None or pos.device.type != 'cpu' or pos.numel() != 1:
                    raise RuntimeError('missing host sequence position for MoE trace')
                position = int(pos.item())
            rows = int(input_ids.shape[0]) * int(input_ids.shape[-1])
            self._drain()
            if not 0 < rows <= self.max_rows:
                if self.allow_multi_batch:
                    self.dropped_passes += 1
                    self.dropped_rows += max(0, rows)
                    return forward(input_ids, params)
                raise RuntimeError('unexpected forward shape for routing arena')
            layout = self._layout(rows)
            nbytes = layout[-1][1]
            accounted = len(self.names) * rows * self.top_k * 8 if self.ids_only else nbytes
            if self.accounted_bytes + accounted > self.limit:
                self.dropped_passes += 1
                self.dropped_rows += rows
                return forward(input_ids, params)
            if not self.free:
                # Backpressure only when the bounded pinned queue is exhausted.
                self._drain(block_one=True)
            torch = self.torch
            stream = torch.cuda.current_stream(self.device)
            if self.stream_id is None:
                self.stream_id = stream.cuda_stream
            if stream.cuda_stream != self.stream_id:
                raise RuntimeError('trace device stream changed; scratch reuse would be unsafe')
            used = []
            self.active = (rows, self._views(self.gpu, layout, rows), used)
            params['_moe_trace'] = self
            stamp = time.monotonic_ns()
            try:
                result = forward(input_ids, params)
            finally:
                params.pop('_moe_trace', None)
                self.active = None
            if used:
                slot = self.free.popleft()
                self.slots[slot][:nbytes].copy_(self.gpu[:nbytes], non_blocking=True)
                self.ready[slot].record(stream)
                self.pending.append((slot, layout, rows, used, phase, self.request, position, stamp))
                self.accounted_bytes += accounted
            return result
        return run

    def _drain(self, block_one=False):
        while self.pending:
            slot, layout, rows, used, phase, request, position, stamp = self.pending[0]
            ev = self.ready[slot]
            if not ev.query():
                if not block_one:
                    break
                ev.synchronize()
                self.wait_count += 1
            block_one = False
            self.pending.popleft()
            # Exclude layers not actually called, e.g. the final MLP elided by prefill.
            score, ids, weights = self._views(self.slots[slot], layout, rows)
            for ix in used:
                if self.ids_only:
                    self.records.append(dict(layer=self.names[ix], phase=phase, request=request,
                                             position=position, timestamp_ns=stamp - self.origin_ns,
                                             experts=ids[ix].numpy().copy()))
                else:
                    self.records.append(dict(layer=self.names[ix], phase=phase, request=request,
                                             position=position, timestamp_ns=stamp - self.origin_ns,
                                             scores=score[ix].numpy().copy(), experts=ids[ix].numpy().copy(),
                                             weights=weights[ix].numpy().copy()))
            self.free.append(slot)

    def finish(self):
        while self.pending:
            self._drain(block_one=True)
        return self.records

    def coverage(self):
        return dict(requests=self.request, layer_dispatches=len(self.records), payload_bytes=self.accounted_bytes,
                    payload_limit_bytes=self.limit, dropped_passes=self.dropped_passes, dropped_rows=self.dropped_rows,
                    event_waits=self.wait_count, gpu_scratch_bytes=self.size,
                    pinned_scratch_bytes=self.size * len(self.slots))
