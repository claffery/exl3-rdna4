#!/usr/bin/env python3
"""Controlled GPU Verification & Benchmark Harness for Adaptive MoE Expert Offloading.

Modes:
  --mode parity-sweep   (Gate 1):
    Runs resident baseline first, then sweeps requested offload policies
    (static_pin, lru, hybrid_pin_lru, adaptive_predictive) across VRAM budgets
    in fresh isolated child subprocesses. Verifies 100% bit-exact greedy SHA-256
    parity, real VRAM reclaimed, hit rates, PCIe volume, and prefill/decode tok/s.

  --mode context-unlock (Gate 2):
    Tests using reclaimed VRAM to unlock high-capacity contexts:
    e.g. 320K Q4 KV (327,680) and 512K Q2 KV (524,288), checking real free VRAM
    floor, prefill & decode tok/s, and deep 90%-offset needle retrieval accuracy.

  --single-arm          (internal):
    Runs one isolated arm inside the current process and appends JSONL to --output.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import random
import struct
import subprocess
import sys
import time
from typing import Any

REPO = Path(__file__).resolve().parents[1]
if str(REPO / "src") not in sys.path:
    sys.path.insert(0, str(REPO / "src"))

MIB = 1 << 20
DEFAULT_MODEL_DIR = os.environ.get("EXL3_MODEL_DIR", "")
DEFAULT_SHADOW_STATE = os.environ.get("EXL3_SHADOW_STATE", "")
DEFAULT_OUTPUT = Path("results/bench-moe-offload.jsonl")
DEFAULT_PYTHON = Path(sys.executable)
ALL_POLICIES = ("static_pin", "lru", "hybrid_pin_lru", "adaptive_predictive")

_GPU_SYSFS = Path(os.environ.get("EXL3_AMDGPU_SYSFS", "/sys/class/drm/renderD128/device"))


def vram_free_mib() -> int:
    total = int((_GPU_SYSFS / "mem_info_vram_total").read_text())
    used = int((_GPU_SYSFS / "mem_info_vram_used").read_text())
    return (total - used) // MIB


def vram_used_mib() -> int:
    return int((_GPU_SYSFS / "mem_info_vram_used").read_text()) // MIB


def digest_ids(ids: list[int]) -> str:
    h = hashlib.sha256()
    for i in ids:
        h.update(struct.pack("<I", i))
    return h.hexdigest()


# Held-out realistic Python/C++ coding prompt corpus (never seen during shadow collection)
_CODING_SNIPPETS = [
    (
        "def merge_intervals(intervals: list[tuple[int, int]]) -> list[tuple[int, int]]:\n"
        "    if not intervals:\n        return []\n"
        "    ordered = sorted(intervals, key=lambda pair: (pair[0], pair[1]))\n"
        "    merged = [ordered[0]]\n"
        "    for start, end in ordered[1:]:\n"
        "        prev_s, prev_e = merged[-1]\n"
        "        if start <= prev_e:\n            merged[-1] = (prev_s, max(prev_e, end))\n"
        "        else:\n            merged.append((start, end))\n"
        "    return merged\n"
    ),
    (
        "struct RingBuffer {\n"
        "    std::vector<uint64_t> data;\n"
        "    size_t head = 0, tail = 0, count = 0;\n"
        "    explicit RingBuffer(size_t cap) : data(cap, 0) {}\n"
        "    bool push(uint64_t v) {\n"
        "        if (count == data.size()) return false;\n"
        "        data[tail] = v; tail = (tail + 1) % data.size(); ++count; return true;\n"
        "    }\n};\n"
    ),
    (
        "class LRUCache:\n"
        "    def __init__(self, cap: int) -> None:\n"
        "        self.cap = cap\n        self.items: dict[int, int] = {}\n"
        "    def get(self, k: int) -> int:\n"
        "        v = self.items.pop(k, None)\n"
        "        if v is None: return -1\n"
        "        self.items[k] = v\n        return v\n"
    ),
    (
        "async def fetch_batch(client, urls: list[str], retries: int = 2) -> list[dict]:\n"
        "    out = []\n"
        "    for idx, url in enumerate(urls):\n"
        "        for attempt in range(retries + 1):\n"
        "            resp = await client.get(url, timeout=5.0)\n"
        "            if resp.status == 200:\n                out.append({'idx': idx, 'len': len(resp.body)})\n                break\n"
        "    return out\n"
    ),
]


def build_coding_prompt_ids(tokenizer: Any, target_len: int, salt: int) -> list[int]:
    rng = random.Random(salt)
    blocks = [
        f"# Held-out engineering review task {salt}\n"
        "Analyze the following modules, identify edge cases, and write a concise unit test plan.\n"
    ]
    n = 0
    while True:
        snippet = _CODING_SNIPPETS[rng.randrange(len(_CODING_SNIPPETS))]
        blocks.append(f"# Module {n} (rev {rng.randrange(10000)})\n{snippet}")
        n += 1
        if n % 8 == 0:
            ids = tokenizer.encode("\n".join(blocks), encode_special_tokens=False)[0].tolist()
            if len(ids) >= target_len:
                return ids[:target_len]


def build_needle_prompt_ids(
    tokenizer: Any,
    target_len: int,
    needle_code: str,
    depth_frac: float = 0.90,
    salt: int = 777,
) -> list[int]:
    """Build exact-length filler prompt with a unique needle at `depth_frac` depth."""
    prefix_text = (
        f"You are reading a long technical log (run {salt}). "
        "Carefully remember any calibration code mentioned in the log.\n\n"
    )
    needle_text = (
        f"\n[CRITICAL ARCHIVE ENTRY] The exact verification passcode for run {salt} is: {needle_code}.\n"
    )
    question_text = (
        f"\n\nQuestion: What is the exact verification passcode for run {salt} mentioned in the archive? "
        "Reply with ONLY the exact passcode string and nothing else.\nAnswer:"
    )

    p_ids = tokenizer.encode(prefix_text, encode_special_tokens=False)[0].tolist()
    n_ids = tokenizer.encode(needle_text, encode_special_tokens=False)[0].tolist()
    q_ids = tokenizer.encode(question_text, encode_special_tokens=False)[0].tolist()

    filler_budget = target_len - len(p_ids) - len(n_ids) - len(q_ids)
    if filler_budget < 64:
        raise ValueError(f"target_len {target_len} too small for needle prompt")

    before_len = int(filler_budget * depth_frac)
    after_len = filler_budget - before_len

    # Fast deterministic filler chunk repeated with unique line counters
    chunk_lines = [
        f"log_seq_{i:06d}: sensor_bus=ok thermal_margin=18C throughput_idx={(i * 37 + salt) % 997} status=nominal"
        for i in range(400)
    ]
    chunk_ids = tokenizer.encode("\n".join(chunk_lines) + "\n", encode_special_tokens=False)[0].tolist()
    reps = (filler_budget // len(chunk_ids)) + 2
    filler_ids = (chunk_ids * reps)[:filler_budget]

    return p_ids + filler_ids[:before_len] + n_ids + filler_ids[before_len : before_len + after_len] + q_ids


def load_engine_with_optional_offload(
    model_dir: Path,
    ctx: int,
    kv_bits: int,
    mtp: int,
    chunk: int,
    policy: str,
    budget_gib: float,
    shadow_state: Path | None,
    pool_slots: int | None = None,
    prefetch_top_k: int = 4,
) -> tuple[Any, ...]:
    """Load model, attach MoE offload BEFORE allocating large KV caches (prevents load OOM!)."""
    import torch
    from exllamav3.model.config import Config
    from exllamav3.model.model import Model
    from exllamav3.cache.cache import Cache
    from exllamav3.cache import CacheLayer_quant
    from exllamav3.generator.generator import Generator
    from exllamav3.generator.job import Job
    from exllamav3.generator.sampler import ArgmaxSampler
    from exllamav3.tokenizer.tokenizer import Tokenizer
    from exl3_rdna4.moe_residency import MoEExpertResidencyManager, ResidencyConfig

    # Opt-in expert direct allocation (outside 128 MiB arena slabs) ONLY when offloading
    # so offloaded experts actually release VRAM back to ROCm upon attach().
    os.environ["EXL3_MOE_OFFLOAD"] = "0" if policy == "resident" else "1"

    dev = torch.device("cuda:0")
    config = Config.from_directory(str(model_dir))
    tokenizer = Tokenizer.from_config(config)

    cache_kwargs: dict[str, Any] = {"max_history": max(mtp, 4) if mtp else 0}
    if kv_bits != 16:
        cache_kwargs.update(layer_type=CacheLayer_quant, k_bits=kv_bits, v_bits=kv_bits)

    draft_model = None
    draft_cache = None
    if mtp > 0:
        draft_model = Model.from_config(config, component="mtp")
        if policy == "resident":
            draft_cache = Cache(draft_model, max_num_tokens=ctx, max_batch_size=1, **cache_kwargs)
        if not draft_model.caps.get("load_with_target"):
            draft_model.load(device=dev, max_chunk_size=chunk, max_batch_size=1)

    model = Model.from_config(config, component="text")
    cache = Cache(model, max_num_tokens=ctx, max_batch_size=1, **cache_kwargs) if policy == "resident" else None
    if draft_model is not None:
        model.load(device=dev, max_chunk_size=chunk, max_batch_size=1, draft_model=draft_model)
    else:
        model.load(device=dev, max_chunk_size=chunk, max_batch_size=1)

    torch.cuda.synchronize(dev)
    vram_free_after_model_load = vram_free_mib()

    # Attach MoE offload BEFORE allocating giant 320K/512K KV caches!
    mgr = None
    attach_info: dict[str, Any] | None = None
    if policy != "resident":
        rcfg = ResidencyConfig(
            policy=policy,
            vram_budget_gib=budget_gib,
            pool_slots=pool_slots,
            shadow_state_path=shadow_state,
            prefetch_top_k=prefetch_top_k,
        )
        mgr = MoEExpertResidencyManager(rcfg)
        attach_info = mgr.attach(model)

    torch.cuda.synchronize(dev)
    vram_free_after_attach = vram_free_mib()

    if cache is None:
        cache = Cache(model, max_num_tokens=ctx, max_batch_size=1, **cache_kwargs)
        for cl in cache.layers.values():
            cl.alloc(dev)
        for rl in cache.recurrent_layers.values():
            rl.alloc(dev)
        cache.initialized = True

    if draft_model is not None and draft_cache is None:
        draft_cache = Cache(draft_model, max_num_tokens=ctx, max_batch_size=1, **cache_kwargs)
        for cl in draft_cache.layers.values():
            cl.alloc(dev)
        for rl in draft_cache.recurrent_layers.values():
            rl.alloc(dev)
        draft_cache.initialized = True

    gen_kwargs: dict[str, Any] = {
        "max_batch_size": 1,
        "max_chunk_size": chunk,
        "max_q_size": 1,
        "pipelined_prefill": False,
        "recurrent_cache_size": 0,
    }
    if draft_model is not None:
        gen_kwargs.update(
            draft_model=draft_model,
            draft_cache=draft_cache,
            num_draft_tokens=mtp,
            record_draft_stats=True,
        )
    generator = Generator(model, cache, tokenizer, **gen_kwargs)

    torch.cuda.synchronize(dev)
    vram_free_after_cache = vram_free_mib()

    load_vram = {
        "free_after_model_mib": vram_free_after_model_load,
        "free_after_attach_mib": vram_free_after_attach,
        "free_after_cache_mib": vram_free_after_cache,
        "sysfs_reclaimed_by_attach_mib": vram_free_after_attach - vram_free_after_model_load,
    }
    return model, cache, generator, tokenizer, torch, Job, ArgmaxSampler, mgr, attach_info, load_vram


def run_greedy_job(
    generator: Any,
    torch: Any,
    Job: Any,
    ArgmaxSampler: Any,
    prompt_ids: list[int],
    gen_tokens: int,
) -> dict[str, Any]:
    """Run one deterministic greedy job and measure prefill/decode rates & free VRAM floor."""
    inp = torch.tensor([prompt_ids], dtype=torch.long)
    job = Job(
        input_ids=inp,
        min_new_tokens=gen_tokens,
        max_new_tokens=gen_tokens,
        sampler=ArgmaxSampler(),
    )
    out_ids: list[int] = []
    min_free = vram_free_mib()
    t0 = time.perf_counter()
    t_first: float | None = None

    generator.enqueue(job)
    step = 0
    while generator.num_remaining_jobs():
        for ev in generator.iterate():
            if ev.get("job") is not job:
                continue
            if ev.get("stage") == "error":
                raise RuntimeError(f"Generation job failed: {ev.get('error')}")
            toks = ev.get("token_ids")
            if toks is not None:
                if t_first is None:
                    t_first = time.perf_counter()
                out_ids.extend(toks.reshape(-1).tolist())
        step += 1
        if step % 8 == 0:
            mf = vram_free_mib()
            if mf < min_free:
                min_free = mf

    torch.cuda.synchronize()
    t_end = time.perf_counter()
    mf = vram_free_mib()
    if mf < min_free:
        min_free = mf

    ttft_s = (t_first - t0) if t_first is not None else (t_end - t0)
    decode_s = max(1e-6, t_end - (t_first if t_first is not None else t0))
    decode_toks = max(0, len(out_ids) - 1)
    prefill_tok_s = len(prompt_ids) / max(1e-6, ttft_s)
    decode_tok_s = decode_toks / decode_s if decode_toks > 0 else 0.0

    return {
        "prompt_tokens": len(prompt_ids),
        "gen_tokens": len(out_ids),
        "output_ids": out_ids,
        "output_sha256": digest_ids(out_ids),
        "ttft_s": round(ttft_s, 4),
        "decode_s": round(decode_s, 4),
        "prefill_tok_s": round(prefill_tok_s, 2),
        "decode_tok_s": round(decode_tok_s, 2),
        "free_vram_min_mib": min_free,
    }


def run_single_parity_arm(args: argparse.Namespace) -> int:
    model_dir = Path(args.model_dir)
    shadow = Path(args.shadow_state).expanduser() if args.shadow_state else None
    out_path = Path(args.output)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    (
        _model,
        _cache,
        generator,
        tokenizer,
        torch,
        Job,
        ArgmaxSampler,
        mgr,
        attach_info,
        load_vram,
    ) = load_engine_with_optional_offload(
        model_dir=model_dir,
        ctx=args.ctx,
        kv_bits=args.kv,
        mtp=args.mtp,
        chunk=args.chunk,
        policy=args.policy,
        budget_gib=args.budget,
        shadow_state=shadow,
        pool_slots=args.pool_slots,
        prefetch_top_k=args.prefetch_top_k,
    )

    # Short warmup (excluded from steady-state stats)
    warm_ids = build_coding_prompt_ids(tokenizer, 512, salt=999)
    run_greedy_job(generator, torch, Job, ArgmaxSampler, warm_ids, 16)
    if mgr is not None:
        mgr.reset_stats()

    prompt_lens = [int(x) for x in args.prompt_lens.split(",") if x.strip()]
    trials: list[dict[str, Any]] = []
    min_free_overall = load_vram["free_after_cache_mib"]
    for idx, plen in enumerate(prompt_lens):
        p_ids = build_coding_prompt_ids(tokenizer, plen, salt=4200 + idx * 31)
        res = run_greedy_job(generator, torch, Job, ArgmaxSampler, p_ids, args.gen_tokens)
        min_free_overall = min(min_free_overall, res["free_vram_min_mib"])
        trials.append(
            {
                "prompt_tokens": res["prompt_tokens"],
                "gen_tokens": res["gen_tokens"],
                "output_sha256": res["output_sha256"],
                "ttft_s": res["ttft_s"],
                "decode_s": res["decode_s"],
                "prefill_tok_s": res["prefill_tok_s"],
                "decode_tok_s": res["decode_tok_s"],
                "free_vram_min_mib": res["free_vram_min_mib"],
            }
        )

    res_stats = mgr.stats() if mgr is not None else {}
    record = {
        "mode": "parity-sweep",
        "policy": args.policy,
        "budget_gib": args.budget if args.policy != "resident" else None,
        "ctx": args.ctx,
        "kv_bits": args.kv,
        "mtp": args.mtp,
        "chunk": args.chunk,
        "load_vram": load_vram,
        "attach_info": attach_info,
        "free_vram_min_mib": min_free_overall,
        "trials": trials,
        "residency_stats": res_stats,
    }
    with out_path.open("a", encoding="utf-8") as fh:
        fh.write(json.dumps(record) + "\n")
    print(json.dumps(record), flush=True)
    return 0


def run_single_context_unlock_arm(args: argparse.Namespace) -> int:
    model_dir = Path(args.model_dir)
    shadow = Path(args.shadow_state).expanduser() if args.shadow_state else None
    out_path = Path(args.output)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    (
        _model,
        _cache,
        generator,
        tokenizer,
        torch,
        Job,
        ArgmaxSampler,
        mgr,
        attach_info,
        load_vram,
    ) = load_engine_with_optional_offload(
        model_dir=model_dir,
        ctx=args.ctx,
        kv_bits=args.kv,
        mtp=args.mtp,
        chunk=args.chunk,
        policy=args.policy,
        budget_gib=args.budget,
        shadow_state=shadow,
        pool_slots=args.pool_slots,
        prefetch_top_k=args.prefetch_top_k,
    )

    if mgr is not None:
        mgr.reset_stats()

    pop_tokens = args.populate_tokens or (args.ctx - 256)
    needle_code = f"EXL3-RADON-{args.ctx}-{args.kv}B"
    prompt_ids = build_needle_prompt_ids(
        tokenizer,
        target_len=pop_tokens,
        needle_code=needle_code,
        depth_frac=args.needle_depth,
        salt=args.ctx % 997,
    )
    res = run_greedy_job(generator, torch, Job, ArgmaxSampler, prompt_ids, args.gen_tokens)
    decoded_text = tokenizer.decode(torch.tensor([res["output_ids"]], dtype=torch.long))[0]
    needle_passed = needle_code in decoded_text

    res_stats = mgr.stats() if mgr is not None else {}
    record = {
        "mode": "context-unlock",
        "policy": args.policy,
        "budget_gib": args.budget if args.policy != "resident" else None,
        "allocated_ctx": args.ctx,
        "populated_tokens": len(prompt_ids),
        "kv_bits": args.kv,
        "mtp": args.mtp,
        "chunk": args.chunk,
        "needle_code": needle_code,
        "needle_depth": args.needle_depth,
        "needle_passed": needle_passed,
        "decoded_preview": decoded_text[:120],
        "prefill_tok_s": res["prefill_tok_s"],
        "decode_tok_s": res["decode_tok_s"],
        "ttft_s": res["ttft_s"],
        "decode_s": res["decode_s"],
        "load_vram": load_vram,
        "attach_info": attach_info,
        "free_vram_min_mib": min(load_vram["free_after_cache_mib"], res["free_vram_min_mib"]),
        "residency_stats": res_stats,
    }
    with out_path.open("a", encoding="utf-8") as fh:
        fh.write(json.dumps(record) + "\n")
    print(json.dumps(record), flush=True)
    return 0


def _spawn_arm(python: str, script: str, extra_args: list[str]) -> dict[str, Any]:
    cmd = [python, script, "--single-arm", *extra_args]
    proc = subprocess.run(cmd, capture_output=True, text=True)
    if proc.returncode != 0:
        sys.stderr.write(f"[bench_moe_offload] ARM FAILED ({proc.returncode}): {' '.join(cmd)}\n")
        sys.stderr.write(proc.stderr[-3000:] + "\n")
        raise RuntimeError(f"Arm failed with exit {proc.returncode}")
    lines = [ln.strip() for ln in proc.stdout.splitlines() if ln.strip().startswith("{")]
    if not lines:
        raise RuntimeError(f"No JSON output from arm: {' '.join(cmd)}")
    return json.loads(lines[-1])


def run_parity_sweep_parent(args: argparse.Namespace) -> int:
    python = args.python or str(DEFAULT_PYTHON)
    script = str(Path(__file__).resolve())
    out_path = Path(args.output)
    if out_path.exists() and not args.append:
        out_path.unlink()

    policies = [p.strip() for p in args.policies.split(",") if p.strip()]
    budgets = [float(b.strip()) for b in args.budgets.split(",") if b.strip()]
    mtps = [int(m.strip()) for m in args.mtps.split(",") if m.strip()]

    common = [
        "--mode", "parity-sweep",
        "--model-dir", str(args.model_dir),
        "--ctx", str(args.ctx),
        "--kv", str(args.kv),
        "--chunk", str(args.chunk),
        "--prompt-lens", str(args.prompt_lens),
        "--gen-tokens", str(args.gen_tokens),
        "--shadow-state", str(args.shadow_state),
        "--prefetch-top-k", str(args.prefetch_top_k),
        "--output", str(out_path),
    ]
    if args.pool_slots is not None:
        common += ["--pool-slots", str(args.pool_slots)]

    all_rows: list[dict[str, Any]] = []
    for mtp in mtps:
        print(f"\n=== Gate 1 Parity Sweep (mtp={mtp}, ctx={args.ctx}, kv=Q{args.kv}) ===", flush=True)
        base = _spawn_arm(python, script, [*common, "--policy", "resident", "--budget", "16.0", "--mtp", str(mtp)])
        base_shas = [t["output_sha256"] for t in base["trials"]]
        base["exact_parity"] = True
        all_rows.append(base)
        _print_parity_row(base)

        for budget in budgets:
            for policy in policies:
                row = _spawn_arm(
                    python,
                    script,
                    [*common, "--policy", policy, "--budget", str(budget), "--mtp", str(mtp)],
                )
                row_shas = [t["output_sha256"] for t in row["trials"]]
                row["exact_parity"] = row_shas == base_shas
                all_rows.append(row)
                _print_parity_row(row)

    # Emit consolidated summary line
    parity_failures = [r for r in all_rows if not r.get("exact_parity")]
    print(
        f"\n[SUMMARY] arms={len(all_rows)} parity_failures={len(parity_failures)} output={out_path}",
        flush=True,
    )
    return 1 if parity_failures else 0


def _print_parity_row(row: dict[str, Any]) -> None:
    pol = row["policy"]
    bud = f"{row['budget_gib']:.1f}G" if row["budget_gib"] is not None else "full"
    recl = row["load_vram"]["sysfs_reclaimed_by_attach_mib"]
    free_min = row["free_vram_min_mib"]
    trials = row["trials"]
    pre = sum(t["prefill_tok_s"] for t in trials) / max(1, len(trials))
    dec = sum(t["decode_tok_s"] for t in trials) / max(1, len(trials))
    st = row.get("residency_stats") or {}
    d_hr = st.get("decode_hit_rate")
    p_hr = st.get("prefill_hit_rate")
    pf_u = st.get("prefetch_useful_rate")
    miss_mib = st.get("demand_miss_mib", 0.0)
    par = "EXACT" if row.get("exact_parity") else "MISMATCH!!"
    print(
        f"  {pol:20s} bud={bud:5s} mtp={row['mtp']} | parity={par:10s} | "
        f"reclaim={recl:+5d} MiB min_free={free_min:4d} MiB | "
        f"pre={pre:6.1f} dec={dec:5.1f} tok/s | "
        f"dec_hr={f'{d_hr*100:.2f}%' if d_hr is not None else 'n/a':7s} "
        f"pre_hr={f'{p_hr*100:.2f}%' if p_hr is not None else 'n/a':7s} "
        f"miss={miss_mib:6.1f} MiB pf_use={f'{pf_u*100:.1f}%' if pf_u is not None else 'n/a'}",
        flush=True,
    )


def run_context_unlock_parent(args: argparse.Namespace) -> int:
    python = args.python or str(DEFAULT_PYTHON)
    script = str(Path(__file__).resolve())
    out_path = Path(args.output)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    if args.ctx_configs:
        configs = []
        for item in args.ctx_configs.split(","):
            parts = item.strip().split(":")
            configs.append((int(parts[0]), int(parts[1]), int(parts[2])))
    else:
        configs = [(327680, 4, 4), (524288, 2, 4)]

    failures = 0
    for ctx, kv_bits, mtp in configs:
        print(
            f"\n=== Gate 2 Context Unlock (ctx={ctx}, Q{kv_bits}, mtp={mtp}, policy={args.policy}, budget={args.budget}G) ===",
            flush=True,
        )
        arm_args = [
            "--mode", "context-unlock",
            "--model-dir", str(args.model_dir),
            "--policy", args.policy,
            "--budget", str(args.budget),
            "--ctx", str(ctx),
            "--kv", str(kv_bits),
            "--mtp", str(mtp),
            "--chunk", str(args.chunk),
            "--gen-tokens", str(args.gen_tokens),
            "--needle-depth", str(args.needle_depth),
            "--shadow-state", str(args.shadow_state),
            "--prefetch-top-k", str(args.prefetch_top_k),
            "--output", str(out_path),
        ]
        if args.populate_tokens:
            arm_args += ["--populate-tokens", str(args.populate_tokens)]
        if args.pool_slots is not None:
            arm_args += ["--pool-slots", str(args.pool_slots)]
        row = _spawn_arm(python, script, arm_args)
        ok = bool(row["needle_passed"]) and int(row["free_vram_min_mib"]) >= 300
        if not ok:
            failures += 1
        st = row.get("residency_stats") or {}
        print(
            f"  ctx={ctx} Q{kv_bits} pop={row['populated_tokens']} | "
            f"needle={'PASS' if row['needle_passed'] else 'FAIL'} | "
            f"min_free={row['free_vram_min_mib']} MiB (reclaim={row['load_vram']['sysfs_reclaimed_by_attach_mib']:+d} MiB) | "
            f"pre={row['prefill_tok_s']:.1f} dec={row['decode_tok_s']:.1f} tok/s | "
            f"dec_hr={st.get('decode_hit_rate')} pre_hr={st.get('prefill_hit_rate')}",
            flush=True,
        )
    return 1 if failures else 0


def parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser(description="Adaptive MoE Expert Offload GPU Benchmark Harness")
    ap.add_argument("--mode", choices=("parity-sweep", "context-unlock"), default="parity-sweep")
    ap.add_argument("--single-arm", action="store_true", help="Internal child-process flag")
    ap.add_argument("--model-dir", default=DEFAULT_MODEL_DIR,
                    help="Path to EXL3 model directory (or set EXL3_MODEL_DIR)")
    ap.add_argument("--shadow-state", default=DEFAULT_SHADOW_STATE,
                    help="Optional passive MoE shadow-state .json.gz path for frequency seeding")
    ap.add_argument("--output", "--out", dest="output", default=str(DEFAULT_OUTPUT))
    ap.add_argument("--append", action="store_true")
    ap.add_argument("--python", default=None)

    ap.add_argument("--policy", default="hybrid_pin_lru", choices=("resident", *ALL_POLICIES))
    ap.add_argument("--policies", default=",".join(ALL_POLICIES))
    ap.add_argument("--budget", type=float, default=8.0)
    ap.add_argument("--budgets", "--budgets-gib", dest="budgets", default="8.0,6.5")
    ap.add_argument("--pool-slots", type=int, default=None)
    ap.add_argument("--prefetch-top-k", type=int, default=2)

    ap.add_argument("--ctx", type=int, default=16384)
    ap.add_argument("--kv", type=int, default=4)
    ap.add_argument("--mtp", type=int, default=4)
    ap.add_argument("--mtps", default="0,4")
    ap.add_argument("--chunk", type=int, default=1024)
    ap.add_argument("--prompt-lens", default="2048,4096")
    ap.add_argument("--gen-tokens", type=int, default=128)
    ap.add_argument("--populate-tokens", type=int, default=0)
    ap.add_argument("--needle-depth", type=float, default=0.90)
    ap.add_argument("--ctx-configs", default="", help="Comma list of ctx:kv:mtp, e.g. 327680:4:4,524288:2:4")
    return ap.parse_args()


def main() -> int:
    args = parse_args()
    if not args.model_dir:
        raise SystemExit("ERROR: --model-dir (or EXL3_MODEL_DIR env var) is required.")
    if args.single_arm:
        if args.mode == "parity-sweep":
            return run_single_parity_arm(args)
        return run_single_context_unlock_arm(args)
    if args.mode == "parity-sweep":
        return run_parity_sweep_parent(args)
    return run_context_unlock_parent(args)


if __name__ == "__main__":
    raise SystemExit(main())
