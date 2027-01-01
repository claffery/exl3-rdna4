#!/usr/bin/env python3
"""Cycle 4A microbenchmark: fused shared-MLP (EXL3_ROCM_FUSED_SHMLP) & DECODE_MAX_BSZ=16.

Verifies numerical parity (max_abs_err) and HIP-event latency on real Layer-0 BlockSparseMLP
across bsz = 1, 2, 4, 5, 8, 12, 16, plus full-model greedy token parity for M=0 and M=4.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import struct
import time


def bench_cuda(torch, fn, warmup: int = 30, iters: int = 120) -> float:
    for _ in range(warmup):
        fn()
    torch.cuda.synchronize()
    ev0 = torch.cuda.Event(enable_timing=True)
    ev1 = torch.cuda.Event(enable_timing=True)
    ev0.record()
    for _ in range(iters):
        fn()
    ev1.record()
    torch.cuda.synchronize()
    return ev0.elapsed_time(ev1) * 1000.0 / iters  # us


def digest_ids(ids: list[int]) -> str:
    h = hashlib.sha256()
    for i in ids:
        h.update(struct.pack('<I', i))
    return h.hexdigest()


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--model-dir', type=Path, required=True)
    ap.add_argument('--layer', type=int, default=0)
    args = ap.parse_args()

    import torch
    from exllamav3 import Cache, CacheLayer_quant, Config, Model, Tokenizer
    from exllamav3.generator import Generator, Job
    from exllamav3.generator.sampler import ArgmaxSampler
    from exllamav3.util.backend import DECODE_MAX_BSZ

    dev = torch.device('cuda:0')
    print(json.dumps({'DECODE_MAX_BSZ': DECODE_MAX_BSZ}), flush=True)

    config = Config.from_directory(str(args.model_dir))
    tokenizer = Tokenizer.from_config(config)
    cache_opts = dict(max_num_tokens=4096, max_batch_size=1, max_history=4,
                      layer_type=CacheLayer_quant, k_bits=8, v_bits=8)
    draft_model = Model.from_config(config, component='mtp')
    draft_cache = Cache(draft_model, **cache_opts)
    if not draft_model.caps.get('load_with_target'):
        draft_model.load(device=dev, max_chunk_size=1024, max_batch_size=1)
    model = Model.from_config(config, component='text')
    cache = Cache(model, **cache_opts)
    model.load(device=dev, max_chunk_size=1024, max_batch_size=1, draft_model=draft_model)

    moes = [m.mlp for m in model.modules if type(m).__name__ == 'TransformerBlock'
            and getattr(m, 'mlp', None) is not None and type(m.mlp).__name__ == 'BlockSparseMLP']
    mlp = moes[args.layer]

    torch.manual_seed(12345)
    with torch.inference_mode():
        for bsz in (1, 2, 4, 5, 8, 12, 16):
            y = torch.randn((bsz, mlp.hidden_size), dtype=torch.half, device=dev) * 0.5
            # Warmup router once to get deterministic real selections/weights.
            os.environ['EXL3_ROCM_FUSED_SHMLP'] = '0'
            os.environ['EXL3_ROCM_DECODE_MAX_BSZ'] = '16' if bsz > 8 else '8'
            if bsz <= 8:
                out_ref = mlp.forward(y.unsqueeze(0), {}, out_dtype=torch.float).clone()
                t_off = bench_cuda(torch, lambda: mlp.forward(y.unsqueeze(0), {}, out_dtype=torch.float))

                os.environ['EXL3_ROCM_FUSED_SHMLP'] = '1'
                out_on = mlp.forward(y.unsqueeze(0), {}, out_dtype=torch.float).clone()
                t_on = bench_cuda(torch, lambda: mlp.forward(y.unsqueeze(0), {}, out_dtype=torch.float))

                diff = (out_on - out_ref).abs()
                max_err = float(diff.max().item())
                rel_err = float(max_err / max(1e-6, float(out_ref.abs().max().item())))
                print(json.dumps({
                    'phase': 'layer0_shmlp_ab',
                    'bsz': bsz,
                    'off_us': round(t_off, 2),
                    'on_us': round(t_on, 2),
                    'saved_us': round(t_off - t_on, 2),
                    'speedup': round(t_off / t_on, 3),
                    'max_abs_err': max_err,
                    'rel_err': rel_err,
                }), flush=True)
            else:
                # Compare bsz=12, 16 on exl3_rocm_moe_decode (2*S <= 256) vs eager non-rdna fallback
                os.environ['EXL3_ROCM_DECODE_MAX_BSZ'] = '8'  # causes exl3_rocm_moe_decode_fits -> false -> fallback
                out_ref = mlp.forward(y.unsqueeze(0), {}, out_dtype=torch.float).clone()
                t_off = bench_cuda(torch, lambda: mlp.forward(y.unsqueeze(0), {}, out_dtype=torch.float))

                os.environ['EXL3_ROCM_DECODE_MAX_BSZ'] = '16'
                out_on = mlp.forward(y.unsqueeze(0), {}, out_dtype=torch.float).clone()
                t_on = bench_cuda(torch, lambda: mlp.forward(y.unsqueeze(0), {}, out_dtype=torch.float))

                diff = (out_on - out_ref).abs()
                max_err = float(diff.max().item())
                rel_err = float(max_err / max(1e-6, float(out_ref.abs().max().item())))
                print(json.dumps({
                    'phase': 'layer0_maxbsz16_ab',
                    'bsz': bsz,
                    'fallback_us': round(t_off, 2),
                    'rocm_moe_us': round(t_on, 2),
                    'speedup': round(t_off / t_on, 3),
                    'max_abs_err': max_err,
                    'rel_err': rel_err,
                }), flush=True)

        # Full-model 64-token greedy parity check (M=0 and M=4) for EXL3_ROCM_FUSED_SHMLP 0 vs 1
        os.environ['EXL3_ROCM_DECODE_MAX_BSZ'] = '16'
        prompt_text = (
            '<|im_start|>system\nReasoning effort is set to off.<|im_end|>\n'
            '<|im_start|>user\nWrite a concise Python binary search tree with insert, delete, and inorder traversal.<|im_end|>\n'
            '<|im_start|>assistant\n<think></think>'
        )
        pids = tokenizer.encode(prompt_text, encode_special_tokens=True)

        for mtp in (0, 4):
            gen_kwargs = dict(max_batch_size=1, max_chunk_size=1024, max_q_size=1, pipelined_prefill=False,
                              recurrent_cache_size=0)
            if mtp:
                gen_kwargs.update(draft_model=draft_model, draft_cache=draft_cache, num_draft_tokens=mtp,
                                  sparse_draft_head=8192, record_draft_stats=True)
            gen = Generator(model, cache, tokenizer, **gen_kwargs)
            results = {}
            for flag in ('0', '1'):
                os.environ['EXL3_ROCM_FUSED_SHMLP'] = flag
                # warmup
                wjob = Job(input_ids=pids, min_new_tokens=16, max_new_tokens=16, sampler=ArgmaxSampler())
                gen.enqueue(wjob)
                while gen.num_remaining_jobs():
                    gen.iterate()
                # timed 96-token greedy run
                job = Job(input_ids=pids, min_new_tokens=96, max_new_tokens=96, sampler=ArgmaxSampler())
                out_ids = []
                end_ev = None
                gen.enqueue(job)
                while gen.num_remaining_jobs():
                    for ev in gen.iterate():
                        if ev.get('token_ids') is not None:
                            out_ids.extend(ev['token_ids'].reshape(-1).tolist())
                        if ev.get('eos'):
                            end_ev = ev
                dtps = (len(out_ids) - 1) / end_ev['time_generate']
                results[flag] = (out_ids, round(dtps, 2), end_ev.get('accepted_draft_tokens'), end_ev.get('rejected_draft_tokens'))
            gen.close()
            ids0, tps0, acc0, rej0 = results['0']
            ids1, tps1, acc1, rej1 = results['1']
            first_diff = next((i for i, (a, b) in enumerate(zip(ids0, ids1)) if a != b), None)
            print(json.dumps({
                'phase': 'full_model_shmlp_ab',
                'mtp': mtp,
                'off_tps': tps0,
                'on_tps': tps1,
                'gain_pct': round((tps1 - tps0) / tps0 * 100.0, 2),
                'exact_parity': ids0 == ids1,
                'first_diff_tok': first_diff,
                'acc_off': acc0, 'rej_off': rej0,
                'acc_on': acc1, 'rej_on': rej1,
                'sha_off': digest_ids(ids0),
                'sha_on': digest_ids(ids1),
            }), flush=True)
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
