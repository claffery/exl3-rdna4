#!/usr/bin/env python3
"""Standalone GPU concurrency & populated-context benchmark for multi-slot MoE offload.

Measures:
  1. Concurrency scaling: 1, 2, 4, and 6 simultaneous streams at 280 and 4,096 generated tokens
     (or configurable lengths), plus MTP ON vs MTP OFF at higher concurrency (4 & 6 streams).
  2. Independent populated contexts: 6 simultaneous independent sessions at 32K, 48K, and 64K
     tokens each (192K / 288K / 384K total populated inside the 448K shared pool) with unique
     per-session deep passcodes verifying 6/6 retrieval and zero cross-session contamination.

Tracks: aggregate & per-stream tok/s, Jain fairness, TTFT, P95 ITL, MTP acceptance,
expert cache hit/miss & PCIe MiB, VRAM used/free, GTT used & delta (spillover detection),
process RSS, and host swap delta (pswpin/pswpout).
"""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import random
from statistics import median
import sys
import time
from typing import Any

REPO = Path(__file__).resolve().parents[1]
if str(REPO / "src") not in sys.path:
    sys.path.insert(0, str(REPO / "src"))
if str(REPO / "benchmarks") not in sys.path:
    sys.path.insert(0, str(REPO / "benchmarks"))

MIB = 1 << 20
GPU_SYSFS = Path(os.environ.get("EXL3_AMDGPU_SYSFS", "/sys/class/drm/renderD128/device"))
DEFAULT_MODEL_DIR = os.environ.get("EXL3_MODEL_DIR", "")
DEFAULT_SHADOW_STATE = os.environ.get("EXL3_SHADOW_STATE", "")


def mem_snapshot() -> dict[str, Any]:
    out: dict[str, Any] = {}
    try:
        vt = int((GPU_SYSFS / "mem_info_vram_total").read_text())
        vu = int((GPU_SYSFS / "mem_info_vram_used").read_text())
        out["vram_total_mib"] = round(vt / MIB, 1)
        out["vram_used_mib"] = round(vu / MIB, 1)
        out["vram_free_mib"] = round((vt - vu) / MIB, 1)
    except OSError:
        pass
    try:
        gt = int((GPU_SYSFS / "mem_info_gtt_total").read_text())
        gu = int((GPU_SYSFS / "mem_info_gtt_used").read_text())
        out["gtt_total_mib"] = round(gt / MIB, 1)
        out["gtt_used_mib"] = round(gu / MIB, 1)
    except OSError:
        pass
    # Guard /proc reads for Windows compatibility (files don't exist on Windows)
    try:
        for line in Path("/proc/self/status").read_text().splitlines():
            if line.startswith("VmRSS:"):
                out["rss_mib"] = round(int(line.split()[1]) / 1024.0, 1)
            elif line.startswith("VmSwap:"):
                out["swap_mib"] = round(int(line.split()[1]) / 1024.0, 1)
    except (OSError, ValueError):
        pass
    try:
        for line in Path("/proc/vmstat").read_text().splitlines():
            if line.startswith("pswpin "):
                out["pswpin"] = int(line.split()[1])
            elif line.startswith("pswpout "):
                out["pswpout"] = int(line.split()[1])
    except (OSError, ValueError):
        pass
    return out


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


def build_coding_prompt(tokenizer: Any, length: int, salt: int) -> list[int]:
    rng = random.Random(salt)
    snippets = [
        "def solve_graph(adj: dict[int, list[int]], start: int) -> list[int]:\n"
        "    seen, order, stack = set(), [], [start]\n"
        "    while stack:\n        u = stack.pop()\n        if u in seen: continue\n"
        "        seen.add(u); order.append(u)\n        stack.extend(reversed(adj.get(u, ())))\n    return order\n",
        "class TokenBucket:\n"
        "    def __init__(self, rate: float, cap: float):\n"
        "        self.rate, self.cap, self.tokens = rate, cap, cap\n"
        "    def take(self, n: float, dt: float) -> bool:\n"
        "        self.tokens = min(self.cap, self.tokens + dt * self.rate)\n"
        "        if self.tokens < n: return False\n        self.tokens -= n; return True\n",
        "struct SlabPool {\n"
        "    size_t stride, slots;\n    std::vector<uint8_t> buf;\n"
        "    SlabPool(size_t s, size_t n) : stride(s), slots(n), buf(s * n, 0) {}\n"
        "    uint8_t* ptr(size_t i) { return buf.data() + i * stride; }\n};\n",
    ]
    lines = [
        f"System architecture review #{salt}. Write a detailed, thorough, multi-section technical specification "
        "and complete Python implementation with edge-case analysis, benchmarks, and unit tests. "
        "Continue writing continuously until finished.\n"
    ]
    i = 0
    while True:
        lines.append(f"# Component {i} (id={rng.randrange(100000)})\n{snippets[rng.randrange(len(snippets))]}")
        i += 1
        if i % 16 == 0:
            ids = tokenizer.encode("\n".join(lines), encode_special_tokens=False)[0].tolist()
            if len(ids) >= length:
                return ids[:length]


def build_agent_needle_prompt(
    tokenizer: Any,
    target_len: int,
    agent_id: int,
    secret_code: str,
    depth_frac: float = 0.85,
) -> list[int]:
    prefix = (
        f"Session for Agent-{agent_id} (isolated workspace {agent_id * 97 + 13}). "
        "Memorize the unique agent verification token recorded in this workspace log.\n\n"
    )
    needle = (
        f"\n[WORKSPACE-{agent_id} VERIFICATION TOKEN] Agent-{agent_id} secret passcode is: {secret_code}.\n"
    )
    question = (
        f"\n\nQuestion for Agent-{agent_id}: First output the exact secret passcode for Agent-{agent_id} "
        "from this log, then write a concise 200-word summary of the telemetry anomalies.\nAnswer:"
    )
    p_ids = tokenizer.encode(prefix, encode_special_tokens=False)[0].tolist()
    n_ids = tokenizer.encode(needle, encode_special_tokens=False)[0].tolist()
    q_ids = tokenizer.encode(question, encode_special_tokens=False)[0].tolist()
    budget = target_len - len(p_ids) - len(n_ids) - len(q_ids)
    assert budget >= 64
    before = int(budget * depth_frac)
    after = budget - before

    # Distinct per-agent filler so agents share ZERO prefix pages (true independent contexts!)
    chunk = "\n".join(
        f"agent{agent_id}_log_{k:05d}: node=w{agent_id} shard={(k * (agent_id + 3)) % 991} latency_us={120 + (k % 87)} ok=1"
        for k in range(300)
    ) + "\n"
    c_ids = tokenizer.encode(chunk, encode_special_tokens=False)[0].tolist()
    reps = (budget // len(c_ids)) + 2
    filler = (c_ids * reps)[:budget]
    return p_ids + filler[:before] + n_ids + filler[before : before + after] + q_ids


def load_swarm_engine(args: argparse.Namespace) -> dict[str, Any]:
    use_offload = args.policy not in ("none", "resident", "off")
    os.environ["EXL3_MOE_OFFLOAD"] = "1" if use_offload else "0"
    os.environ["EXL3_QSA_COMPACT_RAW_K"] = "1"
    os.environ["EXL3_QSA_SHARED_SINGLE_SEQ"] = "1"
    os.environ["EXL3_ROCM_DECODE_MAX_BSZ"] = "16"
    os.environ["EXL3_ROCM_FUSED_SHMLP"] = "1"
    os.environ["EXL3_MOE_FUSED_ROWS"] = str(args.moe_fused_rows)

    import torch
    from exllamav3.cache import CacheLayer_quant
    from exllamav3.cache.cache import Cache
    from exllamav3.generator.generator import Generator
    from exllamav3.generator.job import Job
    from exllamav3.generator.sampler import ArgmaxSampler
    from exllamav3.model.config import Config
    from exllamav3.model.model import Model
    from exllamav3.tokenizer.tokenizer import Tokenizer
    from exl3_rdna4.moe_residency import MoEExpertResidencyManager, ResidencyConfig
    from exl3_rdna4.moe_shadow import MoEShadowPredictor
    from exl3_rdna4.moe_trace import MoETrace
    from exl3_rdna4 import gdn_restore

    dev = torch.device("cuda:0")
    config = Config.from_directory(str(args.model_dir))
    config.infer_params.ngram_stream_from_disk = True
    config.infer_params.ngram_lock = False
    tokenizer = Tokenizer.from_config(config)

    cache_opts = dict(
        max_num_tokens=args.ctx,
        max_batch_size=args.slots,
        layer_type=CacheLayer_quant,
        k_bits=args.kv,
        v_bits=args.kv,
        max_history=max(4, args.mtp) if args.mtp else 0,
    )
    load_opts = dict(device=dev, max_chunk_size=args.chunk, max_batch_size=args.slots)

    mem0 = mem_snapshot()
    draft_model = Model.from_config(config, component="mtp") if args.mtp else None
    draft_cache = Cache(draft_model, **cache_opts) if (draft_model is not None and not use_offload) else None
    if draft_model is not None and not draft_model.caps.get("load_with_target"):
        draft_model.load(**load_opts)

    model = Model.from_config(config, component="text")
    cache = Cache(model, **cache_opts) if not use_offload else None
    model.load(**load_opts, **({"draft_model": draft_model} if draft_model is not None else {}))

    mgr = None
    attach_info = None
    if use_offload:
        rcfg = ResidencyConfig(
            policy=args.policy,
            vram_budget_gib=args.budget,
            pool_slots=args.pool_slots,
            per_layer_reserved=args.per_layer_reserved,
            shadow_state_path=Path(args.shadow_state).expanduser() if args.shadow_state else None,
        )
        mgr = MoEExpertResidencyManager(rcfg)
        attach_info = mgr.attach(model)

        cache = Cache(model, **cache_opts)
        for cl in cache.layers.values():
            cl.alloc(dev)
        for rl in cache.recurrent_layers.values():
            rl.alloc(dev)
        cache.initialized = True

        if draft_model is not None:
            draft_cache = Cache(draft_model, **cache_opts)
            for cl in draft_cache.layers.values():
                cl.alloc(dev)
            for rl in draft_cache.recurrent_layers.values():
                rl.alloc(dev)
            draft_cache.initialized = True

    gdn_restore.enable(cache)

    spec = (
        dict(
            draft_model=draft_model,
            draft_cache=draft_cache,
            num_draft_tokens=args.mtp,
            record_draft_stats=True,
            draft_max_rows=args.draft_max_rows,
            sparse_draft_head=args.sparse_head,
        )
        if draft_model is not None
        else {}
    )
    generator = Generator(
        model,
        cache,
        tokenizer,
        max_batch_size=args.slots,
        max_chunk_size=args.chunk,
        max_q_size=args.slots,
        pipelined_prefill=False,
        cpu_cache_size=args.cpu_cache_mib * MIB if args.cpu_cache_mib > 0 else 0,
        recurrent_cache_size=args.state_mib * MIB,
        recurrent_checkpoint_interval_pp=getattr(args, "checkpoint_interval", 32768),
        rolling_checkpoint=True,
        shared_chunk_size=args.shared_chunk,
        prefill_cooldown=args.prefill_cooldown,
        **spec,
    )

    shadow = None
    trace = None
    if args.enable_shadow:
        shadow = MoEShadowPredictor(
            state_path=None,  # don't write benchmark traffic into prod shadow state
            budgets_gib=(4.0, 6.0, 8.0),
            pcie_gbps=10.2,
        )
        trace = MoETrace(
            model,
            max_rows=max(args.chunk, args.draft_max_rows, 64),
            limit_mib=64,
            slots=2,
            allow_multi_batch=True,
            ids_only=True,
        )

    # Short warmup
    warm = torch.tensor([build_coding_prompt(tokenizer, 512, 1)], dtype=torch.long)
    wj = Job(input_ids=warm, min_new_tokens=16, max_new_tokens=16, sampler=ArgmaxSampler())
    generator.enqueue(wj)
    while generator.num_remaining_jobs():
        generator.iterate()
    torch.cuda.synchronize(dev)
    if mgr is not None:
        mgr.reset_stats()
    if trace is not None:
        trace.begin_request()

    mem_ready = mem_snapshot()
    return {
        "torch": torch,
        "model": model,
        "cache": cache,
        "generator": generator,
        "tokenizer": tokenizer,
        "Job": Job,
        "ArgmaxSampler": ArgmaxSampler,
        "mgr": mgr,
        "attach_info": attach_info,
        "shadow": shadow,
        "trace": trace,
        "mem0": mem0,
        "mem_ready": mem_ready,
    }


def _drain_shadow(eng: dict[str, Any], active_jobs: int) -> None:
    trace = eng.get("trace")
    shadow = eng.get("shadow")
    if trace is None or shadow is None:
        return
    if hasattr(trace, "_drain"):
        trace._drain()
    recs = list(trace.records)
    trace.records.clear()
    if hasattr(trace, "accounted_bytes"):
        trace.accounted_bytes = 0
    if recs:
        shadow.submit_batch(
            recs,
            active_requests=active_jobs,
            is_speculative=bool(getattr(eng["generator"], "draft_model", None)),
        )


def run_concurrent_trial(
    eng: dict[str, Any],
    *,
    streams: int,
    prompt_len: int,
    gen_tokens: int,
    draft_max_rows: int,
    adaptive_draft: bool,
    salt: int,
    prompts_override: list[list[int]] | None = None,
    expected_needles: list[str] | None = None,
) -> dict[str, Any]:
    torch = eng["torch"]
    generator = eng["generator"]
    tokenizer = eng["tokenizer"]
    Job = eng["Job"]
    ArgmaxSampler = eng["ArgmaxSampler"]
    mgr = eng["mgr"]

    if mgr is not None:
        mgr.reset_stats()
    mem_before = mem_snapshot()
    base_gtt = eng["mem_ready"].get("gtt_used_mib", 0.0)

    if hasattr(generator, "draft_max_rows"):
        if adaptive_draft and draft_max_rows > 8 and streams <= 2:
            generator.draft_max_rows = 8
        else:
            generator.draft_max_rows = draft_max_rows

    prompt_lists = (
        prompts_override
        if prompts_override is not None
        else [build_coding_prompt(tokenizer, prompt_len, salt + i * 131) for i in range(streams)]
    )

    jobs = []
    for i, pids in enumerate(prompt_lists):
        j = Job(
            input_ids=torch.tensor([pids], dtype=torch.long),
            min_new_tokens=gen_tokens,
            max_new_tokens=gen_tokens,
            sampler=ArgmaxSampler(),
            stop_conditions=[],  # force exact sustained gen_tokens generation!
        )
        jobs.append(j)

    job_idx = {id(j): i for i, j in enumerate(jobs)}
    first_tok_t: list[float | None] = [None] * streams
    last_tok_t: list[float | None] = [None] * streams
    done_t: list[float | None] = [None] * streams
    itls_ms: list[list[float]] = [[] for _ in range(streams)]
    out_ids: list[list[int]] = [[] for _ in range(streams)]
    acc_total = 0
    rej_total = 0
    min_vram_free = mem_before.get("vram_free_mib", 0.0)
    max_gtt_used = mem_before.get("gtt_used_mib", 0.0)
    max_rss = mem_before.get("rss_mib", 0.0)

    t0 = time.perf_counter()
    for j in jobs:
        generator.enqueue(j)

    step = 0
    while generator.num_remaining_jobs():
        events = generator.iterate()
        _drain_shadow(eng, streams)
        now = time.perf_counter()
        for ev in events:
            j = ev.get("job")
            idx = job_idx.get(id(j))
            if idx is None:
                continue
            if ev.get("stage") == "error":
                raise RuntimeError(f"stream {idx} failed: {ev.get('error')}")
            toks = ev.get("token_ids")
            if toks is not None:
                tlist = toks.reshape(-1).tolist()
                if first_tok_t[idx] is None:
                    first_tok_t[idx] = now - t0
                elif last_tok_t[idx] is not None:
                    dt_ms = (now - last_tok_t[idx]) * 1e3
                    per_tok_ms = dt_ms / max(1, len(tlist))
                    itls_ms[idx].extend([per_tok_ms] * len(tlist))
                last_tok_t[idx] = now
                out_ids[idx].extend(tlist)
            if ev.get("eos"):
                done_t[idx] = now - t0
                acc_total += int(ev.get("accepted_draft_tokens", 0) or 0)
                rej_total += int(ev.get("rejected_draft_tokens", 0) or 0)
        step += 1
        if step % 16 == 0:
            ms = mem_snapshot()
            min_vram_free = min(min_vram_free, ms.get("vram_free_mib", min_vram_free))
            max_gtt_used = max(max_gtt_used, ms.get("gtt_used_mib", max_gtt_used))
            max_rss = max(max_rss, ms.get("rss_mib", max_rss))

    torch.cuda.synchronize()
    wall_s = time.perf_counter() - t0
    mem_after = mem_snapshot()
    min_vram_free = min(min_vram_free, mem_after.get("vram_free_mib", min_vram_free))
    max_gtt_used = max(max_gtt_used, mem_after.get("gtt_used_mib", max_gtt_used))
    max_rss = max(max_rss, mem_after.get("rss_mib", max_rss))

    per_stream_tps: list[float] = []
    ttfts: list[float] = []
    all_itls: list[float] = []
    for i in range(streams):
        ft = first_tok_t[i] or wall_s
        dt = max(1e-6, (done_t[i] or wall_s) - ft)
        n_dec = max(0, len(out_ids[i]) - 1)
        per_stream_tps.append(n_dec / dt)
        ttfts.append(ft)
        all_itls.extend(itls_ms[i])

    first_decode_start = min(ttfts)
    last_decode_end = max(done_t[i] or wall_s for i in range(streams))
    decode_span = max(1e-6, last_decode_end - first_decode_start)
    total_dec_toks = sum(max(0, len(o) - 1) for o in out_ids)
    total_out_toks = sum(len(o) for o in out_ids)

    needle_results = None
    contamination = 0
    if expected_needles is not None:
        needle_results = []
        for i, code in enumerate(expected_needles):
            txt = tokenizer.decode(torch.tensor([out_ids[i]], dtype=torch.long))[0]
            hit = code in txt
            foreign = [c for j_idx, c in enumerate(expected_needles) if j_idx != i and c in txt]
            if foreign:
                contamination += 1
            needle_results.append({"agent": i, "passed": hit, "foreign_leaks": foreign, "preview": txt[:90]})

    res_stats = mgr.stats() if mgr is not None else {}
    return {
        "streams": streams,
        "prompt_len": len(prompt_lists[0]),
        "total_populated_tokens": sum(len(p) for p in prompt_lists),
        "gen_tokens": gen_tokens,
        "draft_max_rows_active": getattr(generator, "draft_max_rows", 0),
        "wall_s": round(wall_s, 3),
        "agg_decode_wall_tps": round(total_dec_toks / decode_span, 2),
        "sum_stream_decode_tps": round(sum(per_stream_tps), 2),
        "e2e_agg_tps": round(total_out_toks / max(1e-6, wall_s), 2),
        "per_stream_tps_min": round(min(per_stream_tps), 2),
        "per_stream_tps_med": round(median(per_stream_tps), 2),
        "per_stream_tps_max": round(max(per_stream_tps), 2),
        "fairness_jain": round(jain_fairness(per_stream_tps) or 0.0, 5),
        "ttft_min_s": round(min(ttfts), 3),
        "ttft_med_s": round(median(ttfts), 3),
        "ttft_max_s": round(max(ttfts), 3),
        "itl_p50_ms": round(percentile(all_itls, 0.50) or 0.0, 2),
        "itl_p95_ms": round(percentile(all_itls, 0.95) or 0.0, 2),
        "mtp_accept_rate": round(acc_total / (acc_total + rej_total), 4) if (acc_total + rej_total) else None,
        "min_vram_free_mib": round(min_vram_free, 1),
        "max_gtt_used_mib": round(max_gtt_used, 1),
        "gtt_delta_vs_ready_mib": round(max_gtt_used - base_gtt, 1),
        "max_rss_mib": round(max_rss, 1),
        "swap_in_delta_pages": mem_after.get("pswpin", 0) - mem_before.get("pswpin", 0),
        "swap_out_delta_pages": mem_after.get("pswpout", 0) - mem_before.get("pswpout", 0),
        "decode_hit_rate": res_stats.get("decode_hit_rate"),
        "prefill_hit_rate": res_stats.get("prefill_hit_rate"),
        "demand_miss_mib": res_stats.get("demand_miss_mib", 0.0),
        "evictions": res_stats.get("evictions", 0),
        "sync_ms_total": res_stats.get("sync_ms_total", 0.0),
        "h2d_ms_total": res_stats.get("h2d_ms_total", 0.0),
        "needles_passed": sum(1 for r in needle_results if r["passed"]) if needle_results else None,
        "needles_total": len(needle_results) if needle_results else None,
        "cross_session_contamination": contamination if needle_results else None,
    }


def run_engine_suite(args: argparse.Namespace) -> int:
    out_path = Path(args.output)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    eng = load_swarm_engine(args)
    print(
        f"[swarm6] READY ctx={args.ctx} Q{args.kv} slots={args.slots} mtp={args.mtp} "
        f"policy={args.policy}@{args.budget}G pool={args.pool_slots} | "
        f"vram_free={eng['mem_ready'].get('vram_free_mib')} MiB "
        f"gtt={eng['mem_ready'].get('gtt_used_mib')} MiB rss={eng['mem_ready'].get('rss_mib')} MiB",
        flush=True,
    )

    def record(tag: str, row: dict[str, Any]) -> None:
        full = {
            "tag": tag,
            "ctx": args.ctx,
            "kv": args.kv,
            "slots": args.slots,
            "mtp": args.mtp,
            "policy": args.policy,
            "budget_gib": args.budget,
            "pool_slots": args.pool_slots,
            "attach_info": eng["attach_info"],
            **row,
        }
        with out_path.open("a", encoding="utf-8") as fh:
            fh.write(json.dumps(full) + "\n")
        print(
            f"  [{tag:24s}] s={row['streams']} len={row['prompt_len']:5d} gen={row['gen_tokens']:4d} dmr={row['draft_max_rows_active']:2d} | "
            f"agg={row['agg_decode_wall_tps']:6.1f} tok/s (med={row['per_stream_tps_med']:5.1f} min={row['per_stream_tps_min']:5.1f} jain={row['fairness_jain']:.4f}) | "
            f"ttft={row['ttft_med_s']:.2f}s itl_p95={row['itl_p95_ms']:.1f}ms acc={row['mtp_accept_rate']} | "
            f"vram_min={row['min_vram_free_mib']:.0f}M gtt_d={row['gtt_delta_vs_ready_mib']:+.0f}M swap={row['swap_out_delta_pages']} | "
            f"dec_hr={row['decode_hit_rate']} miss={row['demand_miss_mib']:.0f}M"
            + (f" | needle={row['needles_passed']}/{row['needles_total']} contam={row['cross_session_contamination']}" if row["needles_total"] else ""),
            flush=True,
        )

    modes = [m.strip() for m in args.suites.split(",") if m.strip()]

    if "scaling" in modes:
        levels = [int(x) for x in args.levels.split(",") if x.strip()]
        gen_lens = [int(x) for x in args.gen_lens.split(",") if x.strip()]
        print("\n=== Suite A: Concurrency Scaling (1/2/4/6 streams x 280 & 4096 gen) ===", flush=True)
        for gen_n in gen_lens:
            for s in levels:
                row = run_concurrent_trial(
                    eng,
                    streams=s,
                    prompt_len=args.prompt_len,
                    gen_tokens=gen_n,
                    draft_max_rows=args.draft_max_rows,
                    adaptive_draft=True,
                    salt=7000 + gen_n + s * 19,
                )
                record(f"scale_g{gen_n}_s{s}", row)

    if "mtp_ab" in modes and args.mtp > 0:
        print("\n=== Suite A2: MTP ON vs MTP OFF at High Concurrency (4 & 6 streams) ===", flush=True)
        for s in (4, 6):
            if s > args.slots:
                continue
            for label, dmr in (("mtp_on_r16", 16), ("mtp_off_d0", 1)):
                row = run_concurrent_trial(
                    eng,
                    streams=s,
                    prompt_len=args.prompt_len,
                    gen_tokens=280,
                    draft_max_rows=dmr,
                    adaptive_draft=False,
                    salt=9100 + s * 37,
                )
                record(f"{label}_s{s}", row)

    if "contexts" in modes:
        ctx_lens = [int(x) for x in args.context_lens.split(",") if x.strip()]
        print("\n=== Suite B: 6 Independent Populated Contexts (32K, 48K, 64K + Deep Needles) ===", flush=True)
        for clen in ctx_lens:
            s = min(6, args.slots)
            needles = [f"SWARM6-CTX{clen}-AG{i}-{1000 + i * 73}" for i in range(s)]
            prompts = [
                build_agent_needle_prompt(eng["tokenizer"], clen, i, needles[i], depth_frac=0.85)
                for i in range(s)
            ]
            row = run_concurrent_trial(
                eng,
                streams=s,
                prompt_len=clen,
                gen_tokens=280,
                draft_max_rows=args.draft_max_rows,
                adaptive_draft=True,
                salt=12000 + clen,
                prompts_override=prompts,
                expected_needles=needles,
            )
            record(f"indep_{clen//1024}k_s{s}", row)

    if eng["shadow"] is not None:
        eng["shadow"].stop()
    return 0


def parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser(description="Standalone multi-slot MoE offload concurrency GPU benchmark suite")
    ap.add_argument("--suites", default="scaling,mtp_ab,contexts")
    ap.add_argument("--model-dir", default=DEFAULT_MODEL_DIR,
                    help="Path to EXL3 model directory (or set EXL3_MODEL_DIR)")
    ap.add_argument("--shadow-state", default=DEFAULT_SHADOW_STATE,
                    help="Optional passive MoE shadow-state .json.gz path for frequency seeding")
    ap.add_argument("--output", default="results/bench-swarm-concurrency.jsonl")

    ap.add_argument("--ctx", type=int, default=458752)
    ap.add_argument("--kv", type=int, default=2)
    ap.add_argument("--slots", type=int, default=6)
    ap.add_argument("--mtp", type=int, default=4)
    ap.add_argument("--draft-max-rows", type=int, default=16)
    ap.add_argument("--sparse-head", type=int, default=8192)
    ap.add_argument("--chunk", type=int, default=1024)
    ap.add_argument("--shared-chunk", type=int, default=1024)
    ap.add_argument("--prefill-cooldown", type=int, default=6)
    ap.add_argument("--cpu-cache-mib", type=int, default=2048)
    ap.add_argument("--state-mib", type=int, default=2048)
    ap.add_argument("--checkpoint-interval", type=int, default=32768)
    ap.add_argument("--moe-fused-rows", type=int, default=512)

    ap.add_argument("--policy", default="hybrid_pin_lru")
    ap.add_argument("--budget", type=float, default=6.75)
    ap.add_argument("--pool-slots", type=int, default=1536)
    ap.add_argument("--per-layer-reserved", type=int, default=34)
    ap.add_argument("--enable-shadow", action="store_true", default=True)
    ap.add_argument("--no-shadow", dest="enable_shadow", action="store_false")

    ap.add_argument("--levels", default="1,2,4,6")
    ap.add_argument("--prompt-len", type=int, default=1024)
    ap.add_argument("--gen-lens", default="280,4096")
    ap.add_argument("--context-lens", default="32768,49152,65536")
    return ap.parse_args()


def main() -> int:
    args = parse_args()
    if not args.model_dir:
        raise SystemExit("ERROR: --model-dir (or EXL3_MODEL_DIR env var) is required.")
    return run_engine_suite(args)


if __name__ == "__main__":
    raise SystemExit(main())
