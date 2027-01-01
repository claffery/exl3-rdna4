#!/usr/bin/env python3
"""Sustained multi-agent concurrency, scheduling fairness, and tool-turn RAM-cache benchmark.

Separates cold prefill, pure decode phase, end-to-end throughput, per-stream ITL/fairness,
speculative acceptance, scheduling overhead, and alternating inference <-> tool-execution turns.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
from statistics import median
import struct
import sys
import time

REPO = Path(__file__).resolve().parents[1]
if str(REPO / 'src') not in sys.path:
    sys.path.insert(0, str(REPO / 'src'))
if str(REPO / 'benchmarks') not in sys.path:
    sys.path.insert(0, str(REPO / 'benchmarks'))

from bench_agent_cache import COUNTERS, MIB, build_input_ids, digest, emit, validate_data

GPU = Path('/sys/class/drm/renderD128/device')


def vram_free_mib() -> int:
    total = int((GPU / 'mem_info_vram_total').read_text())
    used = int((GPU / 'mem_info_vram_used').read_text())
    return (total - used) // MIB


def percentile(values: list[float], q: float) -> float | None:
    if not values:
        return None
    s = sorted(values)
    idx = min(len(s) - 1, max(0, int(round(q * (len(s) - 1)))))
    return s[idx]


def jain_fairness(values: list[float]) -> float | None:
    if not values:
        return None
    s = sum(values)
    ss = sum(v * v for v in values)
    return (s * s) / (len(values) * ss) if ss > 0 else None


def setup_swarm_engine(args, slots: int):
    import torch
    from exllamav3.cache import CacheLayer_quant
    from exllamav3.cache.cache import Cache
    from exllamav3.constants import PAGE_SIZE
    from exllamav3.generator.generator import Generator
    from exllamav3.generator.job import Job
    from exllamav3.generator.sampler import ArgmaxSampler
    from exllamav3.model.config import Config
    from exllamav3.model.model import Model
    from exllamav3.tokenizer.tokenizer import Tokenizer

    assert PAGE_SIZE == 256
    config = Config.from_directory(str(args.model_dir))
    config.infer_params.ngram_stream_from_disk = not args.engram_ram
    config.infer_params.ngram_lock = False
    tokenizer = Tokenizer.from_config(config)
    cache_opts = dict(
        max_num_tokens=args.ctx,
        max_batch_size=slots,
        layer_type=CacheLayer_quant,
        k_bits=args.kv,
        v_bits=args.kv,
        max_history=max(4, args.mtp) if args.mtp else 0,
    )
    load_opts = dict(device=torch.device('cuda:0'), max_chunk_size=args.chunk, max_batch_size=slots)
    draft_model = Model.from_config(config, component='mtp') if args.mtp else None
    draft_cache = Cache(draft_model, **cache_opts) if draft_model is not None else None
    if draft_model is not None and not draft_model.caps.get('load_with_target'):
        draft_model.load(**load_opts)
    model = Model.from_config(config, component='text')
    cache = Cache(model, **cache_opts)
    model.load(**load_opts, **({'draft_model': draft_model} if draft_model is not None else {}))

    if args.gdn_single_fence:
        from exl3_rdna4 import gdn_restore
        gdn_restore.enable(cache)

    spec = (
        dict(
            draft_model=draft_model,
            draft_cache=draft_cache,
            num_draft_tokens=args.mtp,
            record_draft_stats=True,
            draft_max_rows=args.draft_max_rows,
            sparse_draft_head=args.sparse_head,
            dynamic_draft_tokens=args.adaptive_mtp,
        )
        if draft_model is not None
        else {}
    )
    tiers = {}
    if args.cpu_cache_mib > 0:
        tiers['cpu_cache_size'] = args.cpu_cache_mib * MIB
    sched = {}
    if args.shared_chunk > 0:
        sched['shared_chunk_size'] = args.shared_chunk
    if args.prefill_cooldown >= 0:
        sched['prefill_cooldown'] = args.prefill_cooldown

    generator = Generator(
        model,
        cache,
        tokenizer,
        max_batch_size=slots,
        max_chunk_size=args.chunk,
        max_q_size=slots,
        pipelined_prefill=False,
        recurrent_cache_size=args.state_mib * MIB,
        recurrent_checkpoint_interval_pp=args.checkpoint_interval,
        rolling_checkpoint=True,
        **tiers,
        **sched,
        **spec,
    )
    return generator, tokenizer, torch, Job, ArgmaxSampler


def run_simultaneous(engine, length: int, tokens: int, streams: int, salt: int) -> dict:
    generator, tokenizer, torch, Job, ArgmaxSampler = engine
    prompts = [build_input_ids(tokenizer, length, salt + i * 127) for i in range(streams)]
    jobs = [
        Job(
            input_ids=torch.tensor([p], dtype=torch.long),
            min_new_tokens=tokens,
            max_new_tokens=tokens,
            sampler=ArgmaxSampler(),
        )
        for p in prompts
    ]
    ids = {id(job): i for i, job in enumerate(jobs)}
    first_tok_t = [None] * streams
    last_tok_t = [None] * streams
    itls_ms = [[] for _ in range(streams)]
    last_event = [None] * streams
    outputs = [[] for _ in range(streams)]
    min_free = vram_free_mib()

    iter_calls = 0
    started = time.perf_counter()
    for job in jobs:
        generator.enqueue(job)
    while generator.num_remaining_jobs():
        iter_calls += 1
        events = generator.iterate()
        step_now = time.perf_counter() - started
        step_emitted = [0] * streams
        for ev in events:
            i = ids[id(ev['job'])]
            if ev.get('stage') == 'error':
                raise RuntimeError('concurrent job failed') from ev.get('error')
            tids = ev.get('token_ids')
            if tids is not None:
                n_emitted = int(tids.numel())
                step_emitted[i] += n_emitted
                outputs[i].extend(tids.reshape(-1).tolist())
            if ev.get('eos'):
                last_event[i] = ev
        for i, n_emitted in enumerate(step_emitted):
            if n_emitted > 0:
                if first_tok_t[i] is None:
                    first_tok_t[i] = step_now
                elif last_tok_t[i] is not None:
                    # Amortize per-iteration step latency across all tokens accepted in this step.
                    dt_ms = (step_now - last_tok_t[i]) * 1e3 / n_emitted
                    itls_ms[i].extend([dt_ms] * n_emitted)
                last_tok_t[i] = step_now
        if iter_calls % 16 == 0:
            min_free = min(min_free, vram_free_mib())
    wall = time.perf_counter() - started
    min_free = min(min_free, vram_free_mib())

    per_stream = []
    decode_rates = []
    ttfts = []
    all_itls = []
    total_acc = 0
    total_rej = 0
    for i, ev in enumerate(last_event):
        if ev is None or first_tok_t[i] is None or len(outputs[i]) != tokens:
            raise RuntimeError(f'stream {i}: incomplete result ({len(outputs[i])}/{tokens})')
        dtps = (tokens - 1) / ev['time_generate'] if ev['time_generate'] > 0 else 0.0
        ptps = length / ev['time_prefill'] if ev['time_prefill'] > 0 else 0.0
        acc = ev.get('accepted_draft_tokens') or 0
        rej = ev.get('rejected_draft_tokens') or 0
        total_acc += acc
        total_rej += rej
        decode_rates.append(dtps)
        ttfts.append(first_tok_t[i])
        all_itls.extend(itls_ms[i])
        per_stream.append(
            dict(
                stream=i,
                ttft_s=round(first_tok_t[i], 4),
                time_prefill_s=round(ev['time_prefill'], 4),
                time_generate_s=round(ev['time_generate'], 4),
                prefill_tps=round(ptps, 1),
                decode_tps=round(dtps, 1),
                itl_p50_ms=round(percentile(itls_ms[i], 0.50) or 0.0, 2),
                itl_p95_ms=round(percentile(itls_ms[i], 0.95) or 0.0, 2),
                accepted_draft_tokens=acc,
                rejected_draft_tokens=rej,
                output_sha256=digest(outputs[i]),
            )
        )

    decode_start = min(first_tok_t)
    decode_end = max(last_tok_t)
    decode_span = max(1e-9, decode_end - decode_start)
    pure_decode_wall_tps = ((tokens - 1) * streams) / decode_span
    prefill_wall_s = max(ttfts)
    prefill_agg_tps = (length * streams) / max(1e-9, prefill_wall_s)
    draft_total = total_acc + total_rej

    return dict(
        streams=streams,
        length=length,
        tokens=tokens,
        wall_s=round(wall, 4),
        prefill_wall_s=round(prefill_wall_s, 4),
        prefill_agg_tps=round(prefill_agg_tps, 1),
        decode_span_s=round(decode_span, 4),
        pure_decode_wall_tps=round(pure_decode_wall_tps, 1),
        sum_stream_decode_tps=round(sum(decode_rates), 1),
        end_to_end_agg_tps=round((tokens * streams) / wall, 1),
        per_stream_decode_min=round(min(decode_rates), 1),
        per_stream_decode_med=round(median(decode_rates), 1),
        per_stream_decode_max=round(max(decode_rates), 1),
        ttft_min_s=round(min(ttfts), 4),
        ttft_max_s=round(max(ttfts), 4),
        itl_p50_ms=round(percentile(all_itls, 0.50) or 0.0, 2),
        itl_p95_ms=round(percentile(all_itls, 0.95) or 0.0, 2),
        itl_p99_ms=round(percentile(all_itls, 0.99) or 0.0, 2),
        fairness_jain=round(jain_fairness(decode_rates) or 0.0, 5),
        draft_accept_rate=round(total_acc / draft_total, 4) if draft_total else None,
        total_accepted_drafts=total_acc,
        total_rejected_drafts=total_rej,
        iterate_calls=iter_calls,
        min_free_vram_mib=min_free,
        per_stream=per_stream,
    )


def run_agent_loop(engine, streams: int, init_len: int, tool_suffix_len: int,
                   tokens_per_turn: int, turns: int, tool_delay_ms: int, salt: int) -> dict:
    """Simulate N coding agents alternating between generation and async tool execution."""
    generator, tokenizer, torch, Job, ArgmaxSampler = engine

    # Each agent has a unique base prompt and deterministic per-turn tool-output suffixes.
    agents = []
    for i in range(streams):
        base = build_input_ids(tokenizer, init_len, salt + i * 1009)
        suffixes = [
            build_input_ids(tokenizer, tool_suffix_len, salt + i * 1009 + (t + 1) * 97)
            for t in range(turns)
        ]
        # Stagger initial launch slightly (0, 40ms, 80ms, ...) to mirror real multi-agent arrivals.
        agents.append({
            'id': i,
            'history': list(base),
            'suffixes': suffixes,
            'turn': 0,
            'ready_at': i * 0.040,
            'job': None,
            'turn_start': None,
            'first_tok': None,
            'last_tok': None,
            'itls_ms': [],
            'emitted': [],
        })

    before_stats = generator.get_cache_stats()
    min_free = vram_free_mib()
    t0 = time.perf_counter()
    completed_turns = []
    active_by_job = {}
    iter_calls = 0

    while any(a['turn'] < turns for a in agents):
        now = time.perf_counter() - t0
        # Enqueue any idle agent whose simulated tool call has returned.
        for a in agents:
            if a['job'] is None and a['turn'] < turns and now >= a['ready_at']:
                job = Job(
                    input_ids=torch.tensor([a['history']], dtype=torch.long),
                    min_new_tokens=tokens_per_turn,
                    max_new_tokens=tokens_per_turn,
                    sampler=ArgmaxSampler(),
                )
                a['job'] = job
                a['turn_start'] = now
                a['first_tok'] = None
                a['last_tok'] = None
                a['itls_ms'] = []
                a['emitted'] = []
                active_by_job[id(job)] = a
                generator.enqueue(job)

        if not generator.num_remaining_jobs():
            # All unfinished agents are waiting on tool execution timers.
            next_ready = min(a['ready_at'] for a in agents if a['turn'] < turns and a['job'] is None)
            sleep_s = max(0.001, next_ready - (time.perf_counter() - t0))
            time.sleep(min(sleep_s, 0.01))
            continue

        iter_calls += 1
        events = generator.iterate()
        step_now = time.perf_counter() - t0
        step_emitted = {}
        for ev in events:
            a = active_by_job[id(ev['job'])]
            if ev.get('stage') == 'error':
                raise RuntimeError(f"agent {a['id']} turn {a['turn']} failed") from ev.get('error')
            tids = ev.get('token_ids')
            if tids is not None:
                n = int(tids.numel())
                step_emitted[a['id']] = (a, step_emitted.get(a['id'], (a, 0))[1] + n)
                a['emitted'].extend(tids.reshape(-1).tolist())
            if ev.get('eos'):
                if a['first_tok'] is None:
                    a['first_tok'] = step_now
                cached = int(ev.get('cached_tokens', 0))
                plen = int(ev['prompt_tokens'])
                dtps = (tokens_per_turn - 1) / ev['time_generate'] if ev['time_generate'] > 0 else 0.0
                # Include final step ITL before recording turn stats.
                if a['id'] in step_emitted:
                    _, n_fin = step_emitted.pop(a['id'])
                    if a['last_tok'] is not None and n_fin > 0:
                        dt_ms = (step_now - a['last_tok']) * 1e3 / n_fin
                        a['itls_ms'].extend([dt_ms] * n_fin)
                    a['last_tok'] = step_now
                completed_turns.append(dict(
                    agent=a['id'],
                    turn=a['turn'],
                    prompt_tokens=plen,
                    cached_tokens=cached,
                    cache_hit_pct=round(100.0 * cached / max(1, plen), 1),
                    ttft_s=round(a['first_tok'] - a['turn_start'], 4),
                    time_prefill_s=round(ev['time_prefill'], 4),
                    time_generate_s=round(ev['time_generate'], 4),
                    decode_tps=round(dtps, 1),
                    itl_p50_ms=round(percentile(a['itls_ms'], 0.50) or 0.0, 2),
                    itl_p95_ms=round(percentile(a['itls_ms'], 0.95) or 0.0, 2),
                    accepted_draft_tokens=ev.get('accepted_draft_tokens') or 0,
                    rejected_draft_tokens=ev.get('rejected_draft_tokens') or 0,
                ))
                # Advance agent: append generated tokens + tool result suffix, schedule simulated tool delay.
                a['history'].extend(a['emitted'])
                a['history'].extend(a['suffixes'][a['turn']])
                a['turn'] += 1
                active_by_job.pop(id(a['job']), None)
                a['job'] = None
                # Deterministic varied tool latency per agent/turn (tool_delay_ms +/- 30%).
                jitter = 0.7 + 0.15 * ((a['id'] * 3 + a['turn']) % 5)
                a['ready_at'] = step_now + (tool_delay_ms * jitter) / 1e3
        for _, (a, n_emitted) in step_emitted.items():
            if n_emitted > 0:
                if a['first_tok'] is None:
                    a['first_tok'] = step_now
                elif a['last_tok'] is not None:
                    dt_ms = (step_now - a['last_tok']) * 1e3 / n_emitted
                    a['itls_ms'].extend([dt_ms] * n_emitted)
                a['last_tok'] = step_now
        if iter_calls % 16 == 0:
            min_free = min(min_free, vram_free_mib())

    wall = time.perf_counter() - t0
    after_stats = generator.get_cache_stats()
    cache_deltas = {k: after_stats[k] - before_stats[k] for k in COUNTERS}

    warm_turns = [t for t in completed_turns if t['turn'] > 0]
    cold_turns = [t for t in completed_turns if t['turn'] == 0]
    total_emitted = len(completed_turns) * tokens_per_turn
    total_acc = sum(t['accepted_draft_tokens'] for t in completed_turns)
    total_rej = sum(t['rejected_draft_tokens'] for t in completed_turns)
    all_decode_rates = [t['decode_tps'] for t in completed_turns]
    warm_ttfts = [t['ttft_s'] for t in warm_turns]
    warm_hit_pcts = [t['cache_hit_pct'] for t in warm_turns]

    return dict(
        streams=streams,
        turns=turns,
        init_len=init_len,
        tool_suffix_len=tool_suffix_len,
        tokens_per_turn=tokens_per_turn,
        tool_delay_ms=tool_delay_ms,
        wall_s=round(wall, 4),
        total_emitted_tokens=total_emitted,
        sustained_wall_tps=round(total_emitted / wall, 1),
        cold_ttft_med_s=round(median(t['ttft_s'] for t in cold_turns), 4) if cold_turns else None,
        warm_ttft_med_s=round(median(warm_ttfts), 4) if warm_ttfts else None,
        warm_ttft_p95_s=round(percentile(warm_ttfts, 0.95) or 0.0, 4) if warm_ttfts else None,
        warm_cache_hit_med_pct=round(median(warm_hit_pcts), 1) if warm_hit_pcts else None,
        turn_decode_tps_med=round(median(all_decode_rates), 1) if all_decode_rates else None,
        turn_itl_p95_max_ms=round(max(t['itl_p95_ms'] for t in completed_turns), 2) if completed_turns else None,
        draft_accept_rate=round(total_acc / (total_acc + total_rej), 4) if (total_acc + total_rej) else None,
        iterate_calls=iter_calls,
        min_free_vram_mib=min_free,
        cache_deltas=cache_deltas,
        turns_detail=completed_turns,
    )


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--model-dir', type=Path, required=True)
    ap.add_argument('--mode', choices=('sweep', 'agent-loop', 'both'), default='both')
    ap.add_argument('--ctx', type=int, default=65536)
    ap.add_argument('--chunk', type=int, default=2048)
    ap.add_argument('--shared-chunk', type=int, default=512, help='chunk size while other jobs decode (0=default)')
    ap.add_argument('--prefill-cooldown', type=int, default=-1, help='decode steps between shared prefill chunks (-1=default)')
    ap.add_argument('--kv', type=int, choices=(2, 3, 4, 8), default=4)
    ap.add_argument('--mtp', type=int, choices=(0, 1, 2, 3, 4), default=4)
    ap.add_argument('--adaptive-mtp', action='store_true')
    ap.add_argument('--draft-max-rows', type=int, default=8)
    ap.add_argument('--sparse-head', type=int, default=8192)
    ap.add_argument('--engram-ram', action='store_true')
    ap.add_argument('--gdn-single-fence', action='store_true')
    ap.add_argument('--cpu-cache-mib', type=int, default=2048)
    ap.add_argument('--state-mib', type=int, default=1536)
    ap.add_argument('--checkpoint-interval', type=int, default=1024)
    ap.add_argument('--levels', type=int, nargs='+', default=[1, 2, 4, 8])
    ap.add_argument('--lengths', type=int, nargs='+', default=[280, 4096])
    ap.add_argument('--tokens', type=int, default=128)
    ap.add_argument('--repeats', type=int, default=2)
    ap.add_argument('--agent-streams', type=int, nargs='+', default=[4])
    ap.add_argument('--agent-init-len', type=int, default=2048)
    ap.add_argument('--agent-tool-suffix', type=int, default=256)
    ap.add_argument('--agent-tokens', type=int, default=96)
    ap.add_argument('--agent-turns', type=int, default=3)
    ap.add_argument('--agent-tool-delay-ms', type=int, default=150)
    args = ap.parse_args()

    slots = max(max(args.levels), max(args.agent_streams))
    validate_data(args.model_dir)
    t0 = time.perf_counter()
    engine = setup_swarm_engine(args, slots)
    emit(
        phase='setup',
        slots=slots,
        ctx=args.ctx,
        kv=args.kv,
        mtp=args.mtp,
        chunk=args.chunk,
        shared_chunk=args.shared_chunk,
        prefill_cooldown=args.prefill_cooldown,
        draft_max_rows=args.draft_max_rows,
        sparse_head=args.sparse_head,
        cpu_cache_mib=args.cpu_cache_mib,
        state_mib=args.state_mib,
        wall_s=round(time.perf_counter() - t0, 3),
        free_vram_mib=vram_free_mib(),
    )
    generator = engine[0]
    try:
        if args.mode in ('sweep', 'both'):
            for streams in sorted(set(args.levels)):
                emit(phase='warmup', **run_simultaneous(engine, 280, 24, streams, 3100000 + streams * 4096))
                for length in sorted(set(args.lengths)):
                    pure_rates = []
                    e2e_rates = []
                    for rep in range(args.repeats):
                        row = run_simultaneous(
                            engine, length, args.tokens, streams, 4200000 + length * 131 + rep * 2003 + streams * 65521
                        )
                        pure_rates.append(row['pure_decode_wall_tps'])
                        e2e_rates.append(row['end_to_end_agg_tps'])
                        emit(phase='sweep', repeat=rep, **row)
                    emit(
                        phase='sweep_median',
                        streams=streams,
                        length=length,
                        pure_decode_wall_tps=round(median(pure_rates), 1),
                        end_to_end_agg_tps=round(median(e2e_rates), 1),
                    )
        if args.mode in ('agent-loop', 'both'):
            for streams in sorted(set(args.agent_streams)):
                row = run_agent_loop(
                    engine,
                    streams=streams,
                    init_len=args.agent_init_len,
                    tool_suffix_len=args.agent_tool_suffix,
                    tokens_per_turn=args.agent_tokens,
                    turns=args.agent_turns,
                    tool_delay_ms=args.agent_tool_delay_ms,
                    salt=7700000 + streams * 10007,
                )
                emit(phase='agent_loop', **row)
    finally:
        generator.close()
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
