#!/usr/bin/env python3
"""Cycle 5A & 5B verification: MoE prefill H2 bps=2 concurrency & ROCm sliced QKV/GDN GEMV.

Runs clean single-process isolated checks and fresh-config A/B parity/throughput checks
for EXL3_ROCM_MOE_CONC_PROBE (prefill concurrency 4 -> 8) and EXL3_QKV_SLICE=1 +
EXL3_ROCM_SLICE_GEMV=1 (ROCm sliced multi-row GEMV for GDN qkv+z and Attention q+k+v).
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import struct
import time

GPU = Path('/sys/class/drm/renderD128/device')
MIB = 1 << 20


def vram_free_mib() -> int:
    total = int((GPU / 'mem_info_vram_total').read_text())
    used = int((GPU / 'mem_info_vram_used').read_text())
    return (total - used) // MIB


def digest_ids(ids: list[int]) -> str:
    h = hashlib.sha256()
    for i in ids:
        h.update(struct.pack('<I', i))
    return h.hexdigest()


def run_single_arm(model_dir: Path, label: str, prompt_lens: list[int], gen_tokens: int,
                   chunk: int, mtp: int, kv: int, ctx: int) -> dict:
    import torch
    from exllamav3 import Cache, CacheLayer_quant, Config, Model, Tokenizer
    from exllamav3.ext import exllamav3_ext as ext
    from exllamav3.generator import Generator, Job
    from exllamav3.generator.sampler import ArgmaxSampler
    from exllamav3.util.backend import DECODE_MAX_BSZ, QKV_SLICE
    from bench_exl3_speed import build_input_ids

    dev = torch.device('cuda:0')
    conc = ext.exl3_moe_max_concurrency(0)
    config = Config.from_directory(str(model_dir))
    config.infer_params.ngram_stream_from_disk = False
    config.infer_params.ngram_lock = False
    tokenizer = Tokenizer.from_config(config)

    cache_opts = dict(max_num_tokens=ctx, max_batch_size=1, max_history=max(4, mtp) if mtp else 0,
                      layer_type=CacheLayer_quant, k_bits=kv, v_bits=kv)
    load_opts = dict(device=dev, max_chunk_size=chunk, max_batch_size=1)
    draft_model = Model.from_config(config, component='mtp') if mtp else None
    draft_cache = Cache(draft_model, **cache_opts) if draft_model is not None else None
    if draft_model is not None and not draft_model.caps.get('load_with_target'):
        draft_model.load(**load_opts)
    model = Model.from_config(config, component='text')
    cache = Cache(model, **cache_opts)
    model.load(**load_opts, **({'draft_model': draft_model} if draft_model is not None else {}))

    spec = (dict(draft_model=draft_model, draft_cache=draft_cache, num_draft_tokens=mtp,
                 sparse_draft_head=8192, record_draft_stats=True) if draft_model is not None else {})
    gen = Generator(model, cache, tokenizer, max_batch_size=1, max_chunk_size=chunk,
                    max_q_size=1, pipelined_prefill=False, recurrent_cache_size=0, **spec)

    min_free = vram_free_mib()
    # Warmup
    wp = build_input_ids(tokenizer, 2304, 88001)
    wjob = Job(input_ids=torch.tensor([wp], dtype=torch.long), min_new_tokens=24, max_new_tokens=24, sampler=ArgmaxSampler())
    gen.enqueue(wjob)
    while gen.num_remaining_jobs():
        gen.iterate()
    torch.cuda.synchronize()
    min_free = min(min_free, vram_free_mib())

    rows = []
    for plen in prompt_lens:
        for rep in range(2):
            pids = build_input_ids(tokenizer, plen, 91000 + plen * 17 + rep * 997)
            job = Job(input_ids=torch.tensor([pids], dtype=torch.long), min_new_tokens=gen_tokens,
                      max_new_tokens=gen_tokens, sampler=ArgmaxSampler())
            out_ids = []
            end_ev = None
            t0 = time.perf_counter()
            gen.enqueue(job)
            while gen.num_remaining_jobs():
                for ev in gen.iterate():
                    if ev.get('token_ids') is not None:
                        out_ids.extend(ev['token_ids'].reshape(-1).tolist())
                    if ev.get('eos'):
                        end_ev = ev
            torch.cuda.synchronize()
            wall = time.perf_counter() - t0
            free_now = vram_free_mib()
            min_free = min(min_free, free_now)
            pf_tps = plen / end_ev['time_prefill'] if end_ev['time_prefill'] > 0 else 0.0
            dec_tps = (len(out_ids) - 1) / end_ev['time_generate'] if end_ev['time_generate'] > 0 else 0.0
            acc = end_ev.get('accepted_draft_tokens')
            rej = end_ev.get('rejected_draft_tokens')
            row = dict(
                label=label, plen=plen, rep=rep, conc=conc, qkv_slice=QKV_SLICE, dec_max_bsz=DECODE_MAX_BSZ,
                prefill_tps=round(pf_tps, 1), decode_tps=round(dec_tps, 2),
                time_prefill_s=round(end_ev['time_prefill'], 4), time_generate_s=round(end_ev['time_generate'], 4),
                wall_s=round(wall, 4), acc=acc, rej=rej,
                accept_rate=round(acc / (acc + rej), 4) if (acc is not None and (acc + rej) > 0) else None,
                output_sha256=digest_ids(out_ids), free_vram_mib=free_now,
            )
            rows.append(row)
            print(json.dumps(row), flush=True)

    # Also test high-accept coding prompt
    coding_prompt = (
        '<|im_start|>system\nReasoning effort is set to off.<|im_end|>\n'
        '<|im_start|>user\nWrite a complete Python implementation of a thread-safe LRU cache with TTL expiration and unit tests.<|im_end|>\n'
        '<|im_start|>assistant\n<think></think>'
    )
    cpids = tokenizer.encode(coding_prompt, encode_special_tokens=True)
    for rep in range(2):
        job = Job(input_ids=cpids, min_new_tokens=128, max_new_tokens=128, sampler=ArgmaxSampler())
        out_ids = []
        end_ev = None
        gen.enqueue(job)
        while gen.num_remaining_jobs():
            for ev in gen.iterate():
                if ev.get('token_ids') is not None:
                    out_ids.extend(ev['token_ids'].reshape(-1).tolist())
                if ev.get('eos'):
                    end_ev = ev
        torch.cuda.synchronize()
        dec_tps = (len(out_ids) - 1) / end_ev['time_generate'] if end_ev['time_generate'] > 0 else 0.0
        acc = end_ev.get('accepted_draft_tokens')
        rej = end_ev.get('rejected_draft_tokens')
        crow = dict(
            label=label, plen='coding', rep=rep, conc=conc, qkv_slice=QKV_SLICE,
            decode_tps=round(dec_tps, 2), acc=acc, rej=rej,
            accept_rate=round(acc / (acc + rej), 4) if (acc is not None and (acc + rej) > 0) else None,
            output_sha256=digest_ids(out_ids), free_vram_mib=vram_free_mib(),
        )
        rows.append(crow)
        print(json.dumps(crow), flush=True)

    gen.close()
    return dict(label=label, conc=conc, qkv_slice=QKV_SLICE, min_free_vram_mib=min_free, rows=rows)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--model-dir', type=Path, required=True)
    ap.add_argument('--label', type=str, required=True)
    ap.add_argument('--lengths', type=int, nargs='+', default=[4096, 16384])
    ap.add_argument('--tokens', type=int, default=128)
    ap.add_argument('--chunk', type=int, default=2048)
    ap.add_argument('--mtp', type=int, default=4)
    ap.add_argument('--kv', type=int, default=8)
    ap.add_argument('--ctx', type=int, default=24576)
    args = ap.parse_args()
    run_single_arm(args.model_dir, args.label, args.lengths, args.tokens, args.chunk, args.mtp, args.kv, args.ctx)
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
