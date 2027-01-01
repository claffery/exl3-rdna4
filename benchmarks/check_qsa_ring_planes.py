#!/usr/bin/env python3
"""Isolated two-row QSA plane equality test; run inside ops/local_gpu_window.py."""
import argparse
import json

import torch
from exllamav3.modules.attention_fn.mla_triton import _mla_plane_update_kernel
from exllamav3.modules.attention_fn.qsa_triton import (
    _qsa_pool_update_kernel,
    _qsa_prefill_pool_update_kernel,
    _qsa_raw_tail_update_kernel,
    _qsa_raw_update_kernel,
)


def check(device, dim, rope_dim):
    page, ratio, ring = 256, 4, 32
    fp = dict(device=device, dtype=torch.float16)
    table = torch.tensor([[5, 0, 7, 2], [6, 3, 1, 4]], dtype=torch.int32, device=device)
    full = torch.zeros((8, page, dim), **fp)
    compact = torch.zeros((8, ring, dim), **fp)
    a = torch.zeros((8, page // ratio, dim), **fp)
    b = torch.zeros_like(a)
    weights = torch.randn(dim, **fp) * 0.2
    freq = torch.logspace(0, -4, rope_dim // 2, device=device, dtype=torch.float32)
    params = dict(page_size=page, P=ratio, D=dim, ROPE_R=rope_dim, attn_factor=1., eps=1e-6)
    pos = [0, 0]
    # Include bulk appends starting from old incomplete pools, a decode rewind over a page
    # boundary and lengths large enough to overwrite ring slots if bulk writes use modulo.
    steps = [(3, 0, 0), (28, 0, 1), (7, 4, 0), (217, 0, 0), (9, 5, 2),
             (256, 0, 0), (273, 0, 0), (16, 12, 6), (11, 0, 0)]
    n = 0
    for length, rewind_a, rewind_b in steps:
        lengths = torch.tensor(pos, dtype=torch.int32, device=device)
        raw = torch.randn((2, length, dim), **fp)
        # Include half values with a wide dynamic range and cancellation.
        raw[..., ::11] *= 2.0 ** -14
        raw[..., 1::11] *= 2.0 ** 9
        grid = (2, length // ratio + 1)
        _mla_plane_update_kernel[(2 * length,)](
            raw, full, table, lengths, 4, length, page_size=page, D=dim, DST_D=0, DST_OFF=0)
        _qsa_pool_update_kernel[grid](
            full, a, weights, freq, table, lengths, 4, length, MAXPOOLS=1, **params)
        if length <= ring - ratio:
            _qsa_raw_update_kernel[(2 * length,)](
                raw, compact, table, lengths, 4, length, page_size=page, D=dim, raw_stride=ring)
            _qsa_pool_update_kernel[grid](
                compact, b, weights, freq, table, lengths, 4, length,
                MAXPOOLS=1, raw_stride=ring, **params)
        else:
            _qsa_prefill_pool_update_kernel[grid](
                raw, compact, b, weights, freq, table, lengths, 4, length, raw_stride=ring, **params)
            _qsa_raw_tail_update_kernel[(2 * ratio,)](
                raw, compact, table, lengths, 4, length,
                page_size=page, raw_stride=ring, P=ratio, D=dim)
        for row in range(2):
            end = pos[row] + length
            pool_indices = torch.arange((end + ratio - 1) // ratio, device=device)
            phys = table[row, pool_indices // (page // ratio)].long()
            offset = pool_indices % (page // ratio)
            ref, candidate = a[phys, offset], b[phys, offset]
            if not torch.equal(ref.view(torch.int16), candidate.view(torch.int16)):
                raise AssertionError(f'pool mismatch: dim={dim}, row={row}, pos={pos[row]}, len={length}, '
                                     f'max_abs={(ref-candidate).abs().max().item()}')
            n += ref.numel()
            tail = torch.arange(end - end % ratio, end, device=device)
            tphys = table[row, tail // page].long()
            if not torch.equal(full[tphys, tail % page], compact[tphys, tail % ring]):
                raise AssertionError(f'tail mismatch: dim={dim}, row={row}, pos={pos[row]}, len={length}')
        pos[0] += length - rewind_a
        pos[1] += length - rewind_b
    return n


def check_archive_layout():
    """Exercise real QSA quantized-cache copy/archive APIs with tiny CPU layers."""
    import os
    from types import SimpleNamespace
    from exllamav3.cache.qsa import CacheLayer_qsa_quant

    def make(flag):
        os.environ['EXL3_QSA_COMPACT_RAW_K'] = flag
        attn = SimpleNamespace(num_kv_heads=2, head_dim=256, qsa_indexer=
                               SimpleNamespace(head_dim=128, compress_ratio=4))
        layer = CacheLayer_qsa_quant(None, attn, 1, 512, 2, 2)
        layer.alloc(torch.device('cpu'))
        return layer

    prior = os.environ.get('EXL3_QSA_COMPACT_RAW_K')
    try:
        full, compact = make('0'), make('1')
    finally:
        if prior is None:
            del os.environ['EXL3_QSA_COMPACT_RAW_K']
        else:
            os.environ['EXL3_QSA_COMPACT_RAW_K'] = prior
    assert compact.raw_k.numel()*8 == full.raw_k.numel()
    assert [t.shape for t in compact.get_archive_tensors()] == [t.shape for t in full.get_archive_tensors()]
    for layer in (full, compact):
        assert layer.get_archive_tensors()[-1] is layer.pooled
        layer.pooled[0].fill_(2)
        layer.raw_k[0].fill_(3)
        layer.copy_page(layer, 0, 1, 256)
        assert torch.equal(layer.pooled[0], layer.pooled[1])
    assert torch.equal(full.raw_k[0], full.raw_k[1])
    assert not compact.raw_k[1].any()
    try:
        compact.copy_page(compact, 0, 1, 15)
    except ValueError:
        pass
    else:
        raise AssertionError('compact copied a partial raw key block')
    print(json.dumps({'qsa_archive_layout_compatible': True}), flush=True)


def compile_gfx1201():
    """Compile the launch ABIs without importing an active GPU driver context."""
    import triton
    from triton.backends.compiler import GPUTarget
    from triton.compiler import ASTSource
    from exllamav3.modules.attention_fn.bc_attn import signature_to_ast

    n = 0
    for dim, rope_dim in [(128, 64), (256, 64), (128, 128)]:
        common = dict(page_size=256, P=4, D=dim, ROPE_R=rope_dim, attn_factor=1., eps=1e-6)
        runtime = dict(raw_plane='*fp16:16', pool_plane='*fp16:16', k_norm_w='*fp16:16',
                       inv_freq='*fp32:16', block_table='*i32:16', cache_seqlens='*i32',
                       num_pages_per_row='i32', append_len='i32')
        launch = dict(rows_new='*fp16:16', plane_cache='*fp16:16', block_table='*i32:16',
                      cache_seqlens='*i32', num_pages_per_seq='i32', append_len='i32')
        for fn, rt, cc, warps, stages in [
            (_qsa_pool_update_kernel, runtime, dict(common, MAXPOOLS=1, raw_stride=256), 2, 1),
            (_qsa_pool_update_kernel, runtime, dict(common, MAXPOOLS=1, raw_stride=32), 2, 1),
            (_qsa_prefill_pool_update_kernel, {'kraw': '*fp16:16', **runtime},
             dict(common, raw_stride=32), 4, 3),
            (_qsa_raw_update_kernel, launch, dict(page_size=256, D=dim, raw_stride=32), 2, 2),
            (_qsa_raw_tail_update_kernel, launch, dict(page_size=256, D=dim, P=4, raw_stride=32), 4, 3),
        ]:
            sig, attrs = signature_to_ast(fn, rt | dict.fromkeys(cc, 'constexpr'), True)
            compiled = triton.compile(ASTSource(fn=fn, signature=sig, constexprs=cc, attrs=attrs),
                                      target=GPUTarget('hip', 'gfx1201', 32),
                                      options={'num_warps': warps, 'num_stages': stages})
            assert compiled.asm['hsaco']
            n += 1
    print(json.dumps({'gfx1201_kernel_variants_compiled': n}), flush=True)


if __name__ == '__main__':
    argp = argparse.ArgumentParser(description=__doc__)
    argp.add_argument('--device', choices=('cuda:0', 'cpu'), default='cuda:0',
                      help='CPU is for Triton interpreter checks only (TRITON_INTERPRET=1)')
    argp.add_argument('--archive-only', action='store_true', help='verify copy/archive layout on CPU')
    argp.add_argument('--compile-only', action='store_true', help='compile gfx1201 HSACO without GPU execution')
    args = argp.parse_args()
    if args.archive_only:
        check_archive_layout()
        raise SystemExit(0)
    if args.compile_only:
        compile_gfx1201()
        raise SystemExit(0)
    device = torch.device(args.device)
    torch.random.default_generator.manual_seed(31415)
    if device.type == 'cuda':
        torch.cuda.manual_seed(31415)
    with torch.inference_mode():
        print(json.dumps({'pooled_fp16_elements_checked': sum(check(device, *shape) for shape in
                          [(128, 64), (256, 64), (128, 128)]), 'bit_exact': True, 'device': args.device}), flush=True)
