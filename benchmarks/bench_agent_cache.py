#!/usr/bin/env python3
"""Exact-token native prefix, RAM-eviction and restart-cache experiments.

Synthetic cache mechanics benchmark for native prefix, RAM-tier, and disk checkpoint restoration.
"""
import argparse
from contextlib import nullcontext
import hashlib
import json
import os
from pathlib import Path
import struct
import sys
import time

_SRC = Path(__file__).resolve().parents[1] / "src"
if _SRC.is_dir() and str(_SRC) not in sys.path:
    sys.path.insert(0, str(_SRC))

from bench_exl3 import validate_data
from bench_exl3_speed import build_input_ids

PAGE = 256  # Pinned ExLlamaV3 constant; checked against its runtime before use.
MIB = 1024**2
COUNTERS = ('alloc_prompt_pages', 'alloc_cached_pages', 'alloc_tier_pages', 'alloc_disk_pages')


def emit(**data):
    print(json.dumps(data), flush=True)


def digest(ids):
    h = hashlib.sha256()
    for i in ids:
        h.update(struct.pack('<I', i))
    return h.hexdigest()


def proc_io_read_bytes():
    try:
        with open('/proc/self/io', encoding='ascii') as stream:
            return next(int(s.split()[1]) for s in stream if s.startswith('read_bytes:'))
    except OSError:
        return 0


def execute(generator, Job, ArgmaxSampler, torch, label, ids, tokens, repeat, branch=None):
    before = generator.get_cache_stats()
    start_read = proc_io_read_bytes()
    disk = getattr(generator, 'disk_page_cache', None)
    rm_before = dict(disk.restore_metrics) if disk is not None and hasattr(disk, 'restore_metrics') else None
    job = Job(input_ids=torch.tensor([ids], dtype=torch.long), min_new_tokens=tokens,
              max_new_tokens=tokens, sampler=ArgmaxSampler())
    t0 = time.perf_counter()
    generator.enqueue(job)
    first_token = first_text = end = None
    generated = []
    while generator.num_remaining_jobs():
        for event in generator.iterate():
            if event.get('job') is not job:
                continue
            now = time.perf_counter() - t0
            if event.get('stage') == 'error':
                raise RuntimeError('upstream generator job failed') from event.get('error')
            if event.get('token_ids') is not None:
                if first_token is None:
                    first_token = now
                generated.extend(event['token_ids'].reshape(-1).tolist())
            if first_text is None and event.get('text'):
                first_text = now
            if event.get('eos'):
                end = event
    elapsed = time.perf_counter() - t0
    if end is None or end['prompt_tokens'] != len(ids) or end['new_tokens'] != tokens or len(generated) != tokens:
        raise RuntimeError(f'{label}: missing final event or exact token count mismatch: {len(generated)=}')
    after = generator.get_cache_stats()
    values = {k: after[k] - before[k] for k in COUNTERS}
    row = dict(phase=label, repeat=repeat, prompt_sha256=digest(ids), output_sha256=digest(generated),
               prompt_tokens=len(ids), output_tokens=tokens, cached_tokens=end['cached_tokens'],
               text_sha256=hashlib.sha256(end['full_completion'].encode()).hexdigest(),
               uncached_tokens=len(ids)-end['cached_tokens'], time_enqueued=end.get('time_enqueued'),
               time_to_first_token_s=first_token, time_to_first_text_s=first_text, wall_s=elapsed,
               decode_tps=(tokens-1)/end['time_generate'] if tokens > 1 and end['time_generate'] > 0 else None,
               time_prefill_s=end['time_prefill'], accepted_draft_tokens=end.get('accepted_draft_tokens'),
               rejected_draft_tokens=end.get('rejected_draft_tokens'), storage_read_bytes=proc_io_read_bytes()-start_read,
               idle_active_jobs=after['active_jobs'], idle_pending_jobs=after['pending_jobs'], **values)
    if branch is not None:
        row['branch'] = branch
    if rm_before is not None and disk is not None and hasattr(disk, 'restore_metrics'):
        rm_after = disk.restore_metrics
        rm_delta = {k: rm_after[k] - rm_before.get(k, 0) for k in rm_after}
        row['restore_metrics'] = rm_delta
    emit(**row)
    if after['active_jobs'] or after['pending_jobs']:
        raise RuntimeError('job is not released while idle')
    return row


def parse():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--model-dir', type=Path, required=True)
    parser.add_argument('--phase', choices=['baseline', 'cold', 'resident', 'host', 'disk-prime', 'disk-restore', 'ab-host', 'ab-disk'], required=True)
    parser.add_argument('--ctx', type=int, default=32768)
    parser.add_argument('--prefix', type=int, default=16384)
    parser.add_argument('--reference-base', type=int, help='exact published base token count; probe adds the fixed suffix')
    parser.add_argument('--seed-tokens', type=int, default=16)
    parser.add_argument('--suffix', type=int, default=32)
    parser.add_argument('--tokens', type=int, default=24)
    parser.add_argument('--chunk', type=int, default=1024)
    parser.add_argument('--repeats', type=int, default=3)
    parser.add_argument('--kv', type=int, choices=[2, 3, 4, 8], default=8)
    parser.add_argument('--mtp', type=int, choices=[0, 1, 2, 3], default=2)
    parser.add_argument('--idle-ms', type=int, default=0)
    parser.add_argument('--cpu-cache-mib', type=int, default=1024)
    parser.add_argument('--state-mib', type=int, default=1536)
    parser.add_argument('--disk-cache-mib', type=int, default=4096)
    parser.add_argument('--daily-write-mib', type=int, default=1024, help='shared UTC daily serialized KV/state write limit; 0 disables writes')
    parser.add_argument('--checkpoint-interval-s', type=int, default=900)
    parser.add_argument('--checkpoint-kind', choices=['periodic', 'shutdown'], default='shutdown')
    parser.add_argument('--engram-ram', action='store_true')
    parser.add_argument('--retrieval', action='store_true', help='cold exact-length needle retrieval at varied positions')
    parser.add_argument('--retrieval-case-start', type=int, choices=range(5), default=0,
                        help='start case index (split long retrieval sets over bounded runs)')
    parser.add_argument('--gdn-single-fence', action='store_true',
                        help='use single-fence GDN recurrent state upload')
    parser.add_argument('--warmup-sparse', action='store_true',
                        help='run a 2,304-token warmup to load QSA sparse attention Triton kernel')
    parser.add_argument('--warmup-tail', type=int, default=0,
                        help='run an unrelated (256+N)-token warmup to exercise small-tail kernels')
    parser.add_argument('--qc-two-pass-min-q', type=int, default=0,
                        help='override EXL3_QC_PF_TWO_PASS_MIN_Q before importing ExLlamaV3 (0=default)')
    parser.add_argument('--profile-probe', action='store_true',
                        help='cProfile the probe execution (diagnostic only)')
    parser.add_argument('--fast-disk-read', action='store_true',
                        help='pass fast_read=True, read_threads=8, max_promotions=512 to Persistence')
    parser.add_argument('--disk-cache-dir', type=Path, default=None,
                        help='Directory for serialized KV/state disk checkpoints (required for disk phases)')
    parser.add_argument('--disk-ledger-dir', type=Path, default=None,
                        help='Directory for daily write budget ledger (defaults to --disk-cache-dir)')
    parser.add_argument('--require-mount', action='store_true',
                        help='Require disk cache and ledger directories to be dedicated mount points')
    args = parser.parse_args()
    if (args.ctx < 4096 or args.ctx % PAGE or args.prefix < PAGE or args.prefix % PAGE
        or args.chunk < PAGE or args.chunk % PAGE or args.prefix % args.chunk
        or not 1 <= args.suffix <= 1024 or not 2 <= args.tokens <= 256
        or args.prefix+args.suffix+args.tokens+args.mtp+1 > args.ctx):
        parser.error('invalid page/chunk alignment or prompt+decode context budget')
    if not 2 <= args.seed_tokens <= 48 or (args.phase == 'baseline' and args.reference_base is None):
        parser.error('invalid reference seed configuration')
    if args.reference_base is not None and (args.reference_base < args.prefix or
            args.reference_base+args.suffix+args.tokens+args.mtp+1 > args.ctx or args.retrieval):
        parser.error('invalid reference base token budget or incompatible retrieval mode')
    if args.retrieval and (args.phase != 'cold' or args.prefix < 1024):
        parser.error('--retrieval requires cold mode and at least 1024 prefix tokens')
    if (args.retrieval_case_start and not args.retrieval) or (
            args.retrieval and args.retrieval_case_start + args.repeats > 5):
        parser.error('retrieval cases must stay within the five fixed offsets')
    if not 1 <= args.repeats <= 5 or not 0 <= args.idle_ms <= 5000:
        parser.error('invalid repeat count or idle interval')
    if not 256 <= args.cpu_cache_mib <= 4096 or not 256 <= args.disk_cache_mib <= 8192:
        parser.error('cache tier budget outside supported bounds')
    if args.state_mib == 0:
        if args.phase not in ('cold', 'baseline'):
            parser.error('--state-mib 0 requires cold or baseline phase')
    elif not 256 <= args.state_mib <= 4096:
        parser.error('cache tier budget outside supported bounds')
    if not 0 <= args.daily_write_mib <= 8192 or args.checkpoint_interval_s < 60:
        parser.error('invalid disk write budget or checkpoint interval')
    return args


def setup_engine(args, slots=1):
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

    assert PAGE_SIZE == PAGE
    config = Config.from_directory(str(args.model_dir))
    config.infer_params.ngram_stream_from_disk = not args.engram_ram
    config.infer_params.ngram_lock = False
    tokenizer = Tokenizer.from_config(config)
    cache_opts = dict(max_num_tokens=args.ctx, max_batch_size=slots, layer_type=CacheLayer_quant,
                      k_bits=args.kv, v_bits=args.kv, max_history=max(4, args.mtp) if args.mtp else 0)
    load_opts = dict(device=torch.device('cuda:0'), max_chunk_size=args.chunk, max_batch_size=slots)
    draft_model = Model.from_config(config, component='mtp') if args.mtp else None
    draft_cache = Cache(draft_model, **cache_opts) if draft_model is not None else None
    if draft_model is not None and not draft_model.caps.get('load_with_target'):
        draft_model.load(**load_opts)
    model = Model.from_config(config, component='text')
    cache = Cache(model, **cache_opts)
    model.load(**load_opts, **({'draft_model': draft_model} if draft_model is not None else {}))

    if getattr(args, 'gdn_single_fence', False):
        from exl3_rdna4 import gdn_restore
        gdn_restore.enable(cache)

    tiers = {}
    if args.phase == 'host' or args.phase.startswith('disk-') or args.phase in ('ab-host', 'ab-disk'):
        tiers['cpu_cache_size'] = args.cpu_cache_mib*MIB
    spec = dict(draft_model=draft_model, draft_cache=draft_cache, num_draft_tokens=args.mtp,
                record_draft_stats=True,
                draft_max_rows=getattr(args, 'draft_max_rows', 0),
                sparse_draft_head=getattr(args, 'sparse_head', 0)) if draft_model is not None else {}
    generator = Generator(model, cache, tokenizer, max_batch_size=slots, max_chunk_size=args.chunk,
                          max_q_size=slots, pipelined_prefill=False, recurrent_cache_size=args.state_mib*MIB,
                          recurrent_checkpoint_interval_pp=args.prefix, rolling_checkpoint=True,
                          **tiers, **spec)
    return generator, tokenizer, torch, Job, ArgmaxSampler


def retrieval_trial(engine, args, repeat):
    generator, tokenizer, torch, Job, ArgmaxSampler = engine

    def literal(text):
        return tokenizer.encode(text, encode_special_tokens=False)[0].tolist()

    def marker(text):
        return [tokenizer.single_id(text)]

    value = f'RX{713291 + repeat * 1127}QZ'
    start = marker('<|im_start|>') + literal('system\nReasoning effort is set to off.') + marker('<|im_end|>')
    start += literal('\n') + marker('<|im_start|>') + literal('user\nFind the repository value in the following records.\n')
    needle = literal(f'\n# File audit_rules.cfg\nRELEASE_VERIFICATION_CODE={value}\n# End audit_rules.cfg\n')
    finish = literal('\nWhat is the exact RELEASE_VERIFICATION_CODE in audit_rules.cfg? Return only its value, no extra text.')
    finish += marker('<|im_end|>') + literal('\n') + marker('<|im_start|>') + literal('assistant\n')
    finish += marker('<think>') + marker('</think>')
    target = args.prefix + args.suffix
    fill = target - len(start) - len(needle) - len(finish)
    fraction = (0.08, 0.50, 0.90, 0.20, 0.72)[repeat]
    offset = int(fraction * fill)
    filler = build_input_ids(tokenizer, fill, 327939421 + repeat)
    ids = start + filler[:offset] + needle + filler[offset:] + finish
    assert len(ids) == target
    job = Job(input_ids=torch.tensor([ids], dtype=torch.long), max_new_tokens=args.tokens,
              stop_conditions=[tokenizer.eos_token_id, tokenizer.single_id('<|im_end|>'), '<|im_end|>'],
              sampler=ArgmaxSampler())
    t0 = time.perf_counter()
    generator.enqueue(job)
    first = end = None
    while generator.num_remaining_jobs():
        for e in generator.iterate():
            if e.get('job') is not job:
                continue
            if e.get('stage') == 'error':
                raise RuntimeError('retrieval request failed') from e.get('error')
            if first is None and e.get('text'):
                first = time.perf_counter()-t0
            if e.get('eos'):
                end = e
    if end is None or end['prompt_tokens'] != target or end.get('cached_tokens'):
        raise RuntimeError('retrieval trial did not use a cold prefix with the exact token count')
    ok = end['full_completion'].strip() == value
    emit(phase='retrieval', repeat=repeat, prompt_tokens=target,
         needle_token_offset=len(start)+offset, output_tokens=end['new_tokens'],
         correct=ok, ttft_s=first, wall_s=time.perf_counter()-t0,
         expected_output_sha256=hashlib.sha256(value.encode()).hexdigest())
    return ok


def main():
    args = parse()
    validate_data(args.model_dir)
    if args.qc_two_pass_min_q > 0:
        os.environ['EXL3_QC_PF_TWO_PASS_MIN_Q'] = str(args.qc_two_pass_min_q)
    disk_phase = args.phase.startswith('disk-')
    ab_phase = args.phase in ('ab-host', 'ab-disk')
    if disk_phase or args.phase == 'ab-disk':
        disk_cache_dir = args.disk_cache_dir
        disk_ledger_dir = args.disk_ledger_dir or args.disk_cache_dir
        if disk_cache_dir is None:
            raise RuntimeError('disk phases require --disk-cache-dir')
        if args.require_mount:
            if not all(p.is_mount() for p in (disk_cache_dir, disk_ledger_dir)):
                raise RuntimeError('disk benchmark requires dedicated private cache and ledger mounts')
        else:
            disk_cache_dir.mkdir(parents=True, exist_ok=True)
            disk_ledger_dir.mkdir(parents=True, exist_ok=True)

    t0 = time.perf_counter()
    generator, tokenizer, torch, Job, ArgmaxSampler = setup_engine(args)
    emit(phase='setup', wall_s=time.perf_counter()-t0,
         **{k:v for k,v in vars(args).items() if k not in ('phase','model_dir')},
         scenario=args.phase, engine_cache=generator.get_cache_stats())

    def trial(label, ids, tokens, repeat, branch=None):
        return execute(generator, Job, ArgmaxSampler, torch, label, ids, tokens, repeat, branch=branch)

    policy = None
    if disk_phase or args.phase == 'ab-disk':
        from exl3_rdna4.cache_persistence import DailyBudget, Persistence
        kwargs = {}
        if args.fast_disk_read:
            kwargs = dict(fast_read=True, read_threads=8, max_promotions=512)
        policy = Persistence(generator, disk_cache_dir, DailyBudget(disk_ledger_dir, args.daily_write_mib*MIB),
                             args.disk_cache_mib*MIB, args.chunk, args.checkpoint_interval_s, **kwargs)

    try:
        trial('warmup', build_input_ids(tokenizer, 1024, 314159), 12, -1)
        if args.warmup_sparse and args.warmup_tail > 0:
            trial('warmup-sparse-tail', build_input_ids(tokenizer, 2304 + args.warmup_tail, 918273), 4, -1)
        else:
            if args.warmup_sparse:
                trial('warmup-sparse', build_input_ids(tokenizer, 2304, 918273), 4, -1)
            if args.warmup_tail > 0:
                trial('warmup-tail', build_input_ids(tokenizer, 256 + args.warmup_tail, 771231), 4, -1)
        if args.retrieval:
            checks = [retrieval_trial((generator, tokenizer, torch, Job, ArgmaxSampler), args, i)
                      for i in range(args.retrieval_case_start, args.retrieval_case_start + args.repeats)]
            emit(phase='retrieval_summary', passed=sum(checks), total=len(checks))
            return 0 if all(checks) else 1

        # --- ab-host / ab-disk: interleaved A/B oversubscription ---
        if ab_phase:
            base_length = args.reference_base if args.reference_base is not None else args.prefix
            doc_a = build_input_ids(tokenizer, base_length, 4071)
            doc_b = build_input_ids(tokenizer, base_length, 8087)
            suf_a = tokenizer.encode('\nBranch A checks the ledger: ' + 'compare the records. '*args.suffix,
                                     encode_special_tokens=False)[0].tolist()[:args.suffix]
            suf_b = tokenizer.encode('\nBranch B checks the navigation log: ' + 'compare the records. '*args.suffix,
                                     encode_special_tokens=False)[0].tolist()[:args.suffix]
            if len(suf_a) != args.suffix or len(suf_b) != args.suffix or suf_a == suf_b:
                raise RuntimeError('ab fixture branches are not distinct or correctly sized')

            if args.phase == 'ab-disk':
                # In ab-disk, probe against previously persisted A/B checkpoints (fresh process
                # after ab-disk-prime) OR seed+checkpoint+evict if no disk cache exists yet.
                if not any(p.is_dir() for p in disk_cache_dir.iterdir()):
                    trial('seed-A', doc_a, args.seed_tokens, 0, branch='A')
                    trial('seed-B', doc_b, args.seed_tokens, 0, branch='B')
                    t0 = time.perf_counter()
                    result = policy.checkpoint(revision=1, reason=args.checkpoint_kind, now=t0)
                    emit(phase='checkpoint', wall_s=time.perf_counter()-t0, **result)
                    # Clear live GPU + RAM entries so subsequent alternating probes exercise disk tier
                    generator.pagetable.reset_page_table()
                    generator.cpu_page_cache.entries.clear()
                    generator.cpu_page_cache.free_slots.clear()
                    generator.cpu_page_cache.num_slots = 0
                    generator.cpu_page_cache.slot_views.clear()
                    if generator.recurrent_cache is not None:
                        generator.recurrent_cache.clear()
                with policy.attached():
                    for i in range(args.repeats):
                        row_a = trial('probe', doc_a + suf_a, args.tokens, i, branch='A')
                        if i == 0 and not row_a.get('alloc_disk_pages', 0) > 0:
                            raise RuntimeError('ab-disk: probe A had no disk restores')
                        row_b = trial('probe', doc_b + suf_b, args.tokens, i, branch='B')
                        if i == 0 and not row_b.get('alloc_disk_pages', 0) > 0:
                            raise RuntimeError('ab-disk: probe B had no disk restores')
            else:
                # ab-host: RAM-only oversubscription (22K x 2 > 32K GPU pool)
                trial('seed-A', doc_a, args.seed_tokens, 0, branch='A')
                trial('seed-B', doc_b, args.seed_tokens, 0, branch='B')
                for i in range(args.repeats):
                    row_a = trial('probe', doc_a + suf_a, args.tokens, i, branch='A')
                    if not row_a.get('alloc_tier_pages', 0) > 0:
                        raise RuntimeError('ab-host: probe A had no host tier restores')
                    row_b = trial('probe', doc_b + suf_b, args.tokens, i, branch='B')
                    if not row_b.get('alloc_tier_pages', 0) > 0:
                        raise RuntimeError('ab-host: probe B had no host tier restores')
        else:
            # --- existing phases ---
            with policy.attached() if args.phase == 'disk-restore' else nullcontext():
                for i in range(args.repeats):
                    base_length = args.reference_base if args.reference_base is not None else args.prefix
                    shared = build_input_ids(tokenizer, base_length, 4071 + i*37)
                    if args.phase == 'baseline':
                        row = trial('baseline', shared, args.seed_tokens, i)
                        if row['cached_tokens']:
                            raise RuntimeError('cold base unexpectedly hit the prefix cache')
                        continue
                    # Append separately tokenized divergent suffixes; preserve raw IDs.
                    tail = []
                    for branch in ('Branch A checks the ledger', 'Branch B checks the navigation log'):
                        tail.append(tokenizer.encode(f'\n{branch}: ' + 'compare the records. '*args.suffix,
                                                     encode_special_tokens=False)[0].tolist()[:args.suffix])
                    if tail[0] == tail[1] or any(len(t) != args.suffix for t in tail):
                        raise RuntimeError('fixture branches are not distinct or correctly sized')
                    if args.phase in ('resident', 'host', 'disk-prime'):
                        if args.reference_base is not None:
                            trial('seed', shared, args.seed_tokens, i)
                        else:
                            trial('seed', shared + tail[0], args.tokens, i)
                    if args.phase == 'host':
                        target = args.ctx-args.mtp-9  # close enough to reserve the whole rounded page pool
                        trial('evict', build_input_ids(tokenizer, target, 28824+i*71), 8, i)
                    if args.phase == 'disk-prime':
                        continue
                    if args.idle_ms:
                        time.sleep(args.idle_ms/1000)
                    prof = None
                    if args.profile_probe and i == 0:
                        import cProfile
                        prof = cProfile.Profile()
                        prof.enable()
                    row = trial('probe', shared + tail[1], args.tokens, i)
                    if prof is not None:
                        import io, pstats
                        prof.disable()
                        buf = io.StringIO()
                        pstats.Stats(prof, stream=buf).strip_dirs().sort_stats('cumulative').print_stats(35)
                        emit(phase='probe_profile', profile=buf.getvalue())
                    if args.phase == 'cold' and row['cached_tokens'] != 0:
                        raise RuntimeError('cold control unexpectedly reused cached tokens')
                    if args.phase == 'resident' and (not row['cached_tokens'] or row['alloc_tier_pages']):
                        raise RuntimeError('no GPU-resident reuse verified')
                    if args.phase == 'host' and not row['alloc_tier_pages']:
                        raise RuntimeError('no host restores verified')
                    if args.phase == 'disk-restore' and not row['alloc_disk_pages']:
                        raise RuntimeError('no disk restores verified')
        if args.phase == 'disk-prime':
            t0 = time.perf_counter()
            result = policy.checkpoint(revision=args.repeats, reason=args.checkpoint_kind, now=t0)
            emit(phase='checkpoint', wall_s=time.perf_counter()-t0, **result)
            # Do not reattempt an incomplete snapshot merely to test the fast path.
            if policy.last_fully_persisted == args.repeats:
                emit(phase='checkpoint', **policy.checkpoint(revision=args.repeats, reason='shutdown', now=time.perf_counter()))
    finally:
        generator.close()
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
