"""Standalone ROCm/HIP PCIe H2D transfer microbenchmark for packed EXL3 expert payloads."""
import argparse
import json
import statistics


# Packed 2.5 bpw EXL3 expert payload (~975 KiB = 998,400 bytes across 3 tensor groups):
#   1. gate_up_trellis: 655,360 B (640 KiB)
#   2. down_trellis:    327,680 B (320 KiB)
#   3. suh_svh:          15,360 B (15 KiB, FP16 scales/signs)
GATE_UP_BYTES = 640 * 1024
DOWN_BYTES = 320 * 1024
SUH_SVH_ELEMS = 7680  # 15,360 bytes in float16
EXPERT_PAYLOAD_BYTES = GATE_UP_BYTES + DOWN_BYTES + SUH_SVH_ELEMS * 2
BATCH_SIZES = (1, 2, 4, 8, 16)


def _percentile(values, pct):
    if not values:
        return 0.0
    ordered = sorted(values)
    idx = min(len(ordered) - 1, max(0, int(round((pct / 100.0) * (len(ordered) - 1)))))
    return ordered[idx]


def _make_expert_buffers(torch, batch_size, device):
    """Allocate pinned host tensors and pre-allocated VRAM destination buffers."""
    host_tensors = []
    dev_tensors = []
    for _ in range(batch_size):
        h_gu = torch.empty(GATE_UP_BYTES, dtype=torch.uint8, pin_memory=True)
        h_dn = torch.empty(DOWN_BYTES, dtype=torch.uint8, pin_memory=True)
        h_sc = torch.empty(SUH_SVH_ELEMS, dtype=torch.float16, pin_memory=True)
        d_gu = torch.empty(GATE_UP_BYTES, dtype=torch.uint8, device=device)
        d_dn = torch.empty(DOWN_BYTES, dtype=torch.uint8, device=device)
        d_sc = torch.empty(SUH_SVH_ELEMS, dtype=torch.float16, device=device)
        host_tensors.extend((h_gu, h_dn, h_sc))
        dev_tensors.extend((d_gu, d_dn, d_sc))
    return host_tensors, dev_tensors


def _copy_batch(host_tensors, dev_tensors):
    for h_t, d_t in zip(host_tensors, dev_tensors):
        d_t.copy_(h_t, non_blocking=True)


def run_benchmark(iters=50, warmup=10, batch_sizes=BATCH_SIZES, gemm_k=4096, gemm_n=4096, gemm_m=16):
    """Measure isolated blocking H2D and stream-overlapped H2D + FP16 GEMM/GEMV."""
    import torch

    if not torch.cuda.is_available():
        raise RuntimeError('ROCm/HIP GPU device not available')

    device = torch.device('cuda:0')
    copy_stream = torch.cuda.Stream(device=device)

    # Realistic FP16 compute kernel on default stream to simulate layer compute window.
    a_fp16 = torch.randn((gemm_m, gemm_k), dtype=torch.float16, device=device)
    b_fp16 = torch.randn((gemm_k, gemm_n), dtype=torch.float16, device=device)
    c_fp16 = torch.empty((gemm_m, gemm_n), dtype=torch.float16, device=device)

    # Baseline compute-only timing.
    for _ in range(warmup):
        torch.matmul(a_fp16, b_fp16, out=c_fp16)
    torch.cuda.synchronize()

    compute_only_ms = []
    for _ in range(iters):
        ev0 = torch.cuda.Event(enable_timing=True)
        ev1 = torch.cuda.Event(enable_timing=True)
        ev0.record()
        torch.matmul(a_fp16, b_fp16, out=c_fp16)
        ev1.record()
        torch.cuda.synchronize()
        compute_only_ms.append(ev0.elapsed_time(ev1))

    compute_p50_ms = statistics.median(compute_only_ms)
    records = []

    for batch_size in batch_sizes:
        host_tensors, dev_tensors = _make_expert_buffers(torch, batch_size, device)
        payload_bytes = batch_size * EXPERT_PAYLOAD_BYTES

        # 1. Isolated H2D (non_blocking=True + CUDA event timing on default stream).
        for _ in range(warmup):
            _copy_batch(host_tensors, dev_tensors)
        torch.cuda.synchronize()

        iso_ms = []
        for _ in range(iters):
            ev0 = torch.cuda.Event(enable_timing=True)
            ev1 = torch.cuda.Event(enable_timing=True)
            ev0.record()
            _copy_batch(host_tensors, dev_tensors)
            ev1.record()
            torch.cuda.synchronize()
            iso_ms.append(ev0.elapsed_time(ev1))

        # 2. Overlapped H2D on secondary stream concurrently with FP16 compute on default stream.
        for _ in range(warmup):
            torch.matmul(a_fp16, b_fp16, out=c_fp16)
            with torch.cuda.stream(copy_stream):
                _copy_batch(host_tensors, dev_tensors)
                done_evt = torch.cuda.Event(enable_timing=True)
                done_evt.record(copy_stream)
            torch.cuda.current_stream().wait_event(done_evt)
        torch.cuda.synchronize()

        ov_total_ms = []
        ov_compute_ms = []
        ov_stall_ms = []
        ov_copy_ms = []
        for _ in range(iters):
            t0 = torch.cuda.Event(enable_timing=True)
            comp_end = torch.cuda.Event(enable_timing=True)
            copy_start = torch.cuda.Event(enable_timing=True)
            copy_done = torch.cuda.Event(enable_timing=True)
            total_end = torch.cuda.Event(enable_timing=True)

            default_stream = torch.cuda.current_stream()
            t0.record(default_stream)
            copy_stream.wait_event(t0)

            torch.matmul(a_fp16, b_fp16, out=c_fp16)
            comp_end.record(default_stream)

            with torch.cuda.stream(copy_stream):
                copy_start.record(copy_stream)
                _copy_batch(host_tensors, dev_tensors)
                copy_done.record(copy_stream)

            default_stream.wait_event(copy_done)
            total_end.record(default_stream)
            torch.cuda.synchronize()

            tot = t0.elapsed_time(total_end)
            comp = t0.elapsed_time(comp_end)
            ov_total_ms.append(tot)
            ov_compute_ms.append(comp)
            ov_stall_ms.append(max(0.0, tot - comp))
            ov_copy_ms.append(copy_start.elapsed_time(copy_done))

        iso_p50 = statistics.median(iso_ms)
        ov_tot_p50 = statistics.median(ov_total_ms)
        ov_stall_p50 = statistics.median(ov_stall_ms)
        ov_copy_p50 = statistics.median(ov_copy_ms)

        row = {
            'batch_size': batch_size,
            'expert_payload_bytes': EXPERT_PAYLOAD_BYTES,
            'payload_bytes': payload_bytes,
            'iters': iters,
            'warmup': warmup,
            'isolated_p50_ms': round(iso_p50, 4),
            'isolated_p95_ms': round(_percentile(iso_ms, 95), 4),
            'isolated_gbps': round((payload_bytes / (iso_p50 * 1e-3)) / 1e9, 3) if iso_p50 > 0 else None,
            'compute_only_p50_ms': round(compute_p50_ms, 4),
            'overlapped_total_p50_ms': round(ov_tot_p50, 4),
            'overlapped_compute_p50_ms': round(statistics.median(ov_compute_ms), 4),
            'overlapped_copy_p50_ms': round(ov_copy_p50, 4),
            'stall_wait_p50_ms': round(ov_stall_p50, 4),
            'overlapped_effective_gbps': round((payload_bytes / (ov_copy_p50 * 1e-3)) / 1e9, 3)
            if ov_copy_p50 > 0
            else None,
            'hidden_fraction': round(max(0.0, 1.0 - (ov_stall_p50 / iso_p50)), 3) if iso_p50 > 0 else None,
        }
        records.append(row)
        print(json.dumps(row), flush=True)

    return records


def main(argv=None):
    parser = argparse.ArgumentParser(
        description='Benchmark pinned-host to VRAM PCIe H2D transfer for packed EXL3 experts'
    )
    parser.add_argument('--iters', type=int, default=50, help='Timed iterations per batch size')
    parser.add_argument('--warmup', type=int, default=10, help='Warmup iterations per batch size')
    parser.add_argument('--gemm-m', type=int, default=16, help='M dimension of overlapped FP16 GEMM/GEMV')
    parser.add_argument('--gemm-k', type=int, default=4096, help='K dimension of overlapped FP16 GEMM/GEMV')
    parser.add_argument('--gemm-n', type=int, default=4096, help='N dimension of overlapped FP16 GEMM/GEMV')
    args = parser.parse_args(argv)
    run_benchmark(
        iters=args.iters,
        warmup=args.warmup,
        gemm_m=args.gemm_m,
        gemm_k=args.gemm_k,
        gemm_n=args.gemm_n,
    )
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
