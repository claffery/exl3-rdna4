#!/usr/bin/env python3
"""Throughput-only native ExLlamaV3 v1.7.1 benchmark for the existing Qwen4 EXL3 model.

No service, installs, extra backends or GPU calls beyond the native runtime load.
JSONL rows are emitted for every completed measured job so a failed phase keeps data.
"""
import argparse
import hashlib
import os
import struct
import json
from pathlib import Path
import random
import time

from bench_exl3 import validate_data

# Varied synthetic vocabulary used to build deterministic, natural-looking plain
# token streams. Distinct per-trial salting avoids a shared prompt prefix; the salt
# itself varies so consecutive trials do not collapse into artificial ngram repetition.
WORDS = [
    "harbor", "lantern", "meadow", "engineer", "signal", "compass", "timber", "circuit",
    "pasture", "anchor", "archive", "bridge", "copper", "depot", "ember", "falcon",
    "granite", "harbour", "ivory", "junction", "knot", "ledger", "marble", "notch",
    "oracle", "plank", "quartz", "riddle", "summit", "tavern", "umber", "vault",
    "willow", "yonder", "zephyr", "amber", "beacon", "crater", "delta", "ferry",
]
PHRASES = [
    "The repair crew counted {a} crates before the {b} reached the dock.",
    "Survey notes placed {a} old maps beside {b} brass instruments in the attic.",
    "A patient archivist compared {a} green receipts against {b} handwritten letters.",
    "During the storm, {a} sailors tied {b} lanterns to the rail for guidance.",
    "Factory floor tiles showed {a} bright sparks near {b} quiet conveyor belts.",
    "The gardener marked {a} young shrubs between {b} rows of copper stakes.",
    "Night market vendors weighed {a} sealed jars beside {b} striped canvas tents.",
    "A careful inspector labeled {a} steel tags on {b} crates from the northern depot.",
]


def build_input_ids(tokenizer, length, salt):
    """Use a distinct prefix per repeat with the same seed across profiles."""
    rng = random.Random(salt)
    lines = [f"Independent inventory audit {salt}: record the findings in order."]
    for n in range(length // 10 + 40):
        phrase = PHRASES[rng.randrange(len(PHRASES))].format(a=WORDS[rng.randrange(len(WORDS))], b=WORDS[rng.randrange(len(WORDS))])
        lines.append(f"Record {n}, lot {rng.randrange(100000)}: {phrase}")
    ids = tokenizer.encode("\n".join(lines), encode_special_tokens=False)[0].tolist()
    if len(ids) < length:
        raise RuntimeError(f"synthetic prompt too short: {len(ids)} < {length}")
    return ids[:length]


def io_read():
    try:
        with open("/proc/self/io", encoding="ascii") as stream:
            return {line.split(":")[0]: int(line.split(":")[1]) for line in stream}
    except OSError:
        return {}


def run_speed(generator, torch, Job, ArgmaxSampler, id_sequences, length, tokens, phase, emit_tokens=False):
    """Run one warmup or measured pass; emit a JSONL row per completed job."""
    rows = []
    for repeat_index, ids in enumerate(id_sequences):
        tensor = torch.tensor([ids], dtype=torch.long)
        job = Job(input_ids=tensor, min_new_tokens=tokens, max_new_tokens=tokens,
                  sampler=ArgmaxSampler())
        before_io = io_read()
        started = time.perf_counter()
        first_token = None
        output_ids = []
        first = None
        end = None
        generator.enqueue(job)
        while generator.num_remaining_jobs():
            for event in generator.iterate():
                if event.get("job") is not job:
                    continue
                if event.get("stage") == "error":
                    raise RuntimeError("generation job failed") from event.get("error")
                if event.get("token_ids") is not None:
                    if first_token is None:
                        first_token = time.perf_counter() - started
                    output_ids.extend(event["token_ids"].reshape(-1).tolist())
                if first is None and event.get("text"):
                    first = time.perf_counter() - started
                if event.get("eos"):
                    end = event
        if end is None:
            raise RuntimeError(f"job ended without final event: length={length} repeat={repeat_index}")

        prompt_tokens = int(end["prompt_tokens"])
        cached_tokens = int(end.get("cached_tokens") or 0)
        new_tokens = int(end["new_tokens"])
        time_prefill = float(end["time_prefill"])
        time_generate = float(end["time_generate"])

        if prompt_tokens != length:
            raise RuntimeError(f"prompt length mismatch: expected {length}, got {prompt_tokens}")
        if new_tokens != tokens or len(output_ids) != tokens:
            raise RuntimeError(f"expected {tokens} new tokens; got generator count {new_tokens}, emitted {len(output_ids)}")
        if cached_tokens > 0:
            raise RuntimeError(f"cached_tokens > 0 on measured job: {cached_tokens}")

        prefill_tps = (prompt_tokens - cached_tokens) / time_prefill if time_prefill > 0 else None
        decode_tps = (new_tokens - 1) / time_generate if time_generate > 0 else None
        accepted = int(end.get("accepted_draft_tokens") or 0)
        rejected = int(end.get("rejected_draft_tokens") or 0)
        after_io = io_read()
        row = {
            "prompt_sha256": hashlib.sha256(struct.pack(f"<{length}I", *ids)).hexdigest(),
            "output_sha256": hashlib.sha256(struct.pack(f"<{tokens}I", *output_ids)).hexdigest(),
            "storage_read_bytes": after_io.get("read_bytes", 0) - before_io.get("read_bytes", 0),
            "logical_read_chars": after_io.get("rchar", 0) - before_io.get("rchar", 0),
            "time_enqueued": end.get("time_enqueued"),
            "token_ttft_s": first_token,
            "length": length,
            "repeat": repeat_index,
            "prompt_tokens": prompt_tokens,
            "cached_tokens": cached_tokens,
            "new_tokens": new_tokens,
            "time_prefill": time_prefill,
            "time_generate": time_generate,
            "accepted_draft_tokens": accepted,
            "rejected_draft_tokens": rejected,
            "draft_acceptance_observed": accepted / (accepted + rejected) if accepted + rejected else None,
            "prefill_tps": prefill_tps,
            "decode_tps": decode_tps,
            "client_ttft_s": round(first, 6) if first is not None else None,
        }
        if emit_tokens:
            row["output_token_ids"] = output_ids
        rows.append(row)
        print(json.dumps({"phase": phase, **row}), flush=True)
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-dir", type=Path, required=True)
    parser.add_argument("--ctx", type=int, required=True, help="cache size, multiple of 256")
    parser.add_argument("--lengths", type=int, nargs="+", required=True, help="actual input lengths")
    parser.add_argument("--tokens", type=int, default=128)
    parser.add_argument("--chunk", type=int, default=512)
    parser.add_argument("--kv", type=int, choices=[16, 8, 4, 3, 2], default=8)
    parser.add_argument("--mtp", type=int, choices=[0, 1, 2, 3, 4], default=0, help="draft depth")
    parser.add_argument("--repeats", type=int, default=1)
    parser.add_argument("--sparse-head", type=int, default=0, help="draft-only shortlist capacity")
    parser.add_argument("--adaptive-mtp", action="store_true", help="upstream draft confidence policy")
    parser.add_argument("--engram-ram", action="store_true", help="load Engram into RAM without mlock")
    parser.add_argument("--moe-fused-rows", type=int, default=0, help="override EXL3_MOE_FUSED_ROWS before importing ExLlamaV3 (0=default)")
    parser.add_argument("--qkv-prefill-slice", action="store_true", help="enable experimental Attention prefill slices only")
    parser.add_argument("--rocm-moe-group", type=int, choices=(0, 2, 8), default=0,
                        help="set EXL3_ROCM_MOE_GROUP before importing ExLlamaV3 (0=upstream default)")
    parser.add_argument("--int8-gemv", type=int, choices=[-1, 0, 1, 2], default=-1, help="override EXL3_INT8_GEMV before importing ExLlamaV3 (-1=default)")
    parser.add_argument("--int8-prefill", type=int, choices=[-1, 0, 1], default=-1, help="override EXL3_INT8_PREFILL before importing ExLlamaV3 (-1=default)")
    parser.add_argument("--profile-host", action="store_true", help="instrument measured requests with cProfile; do not compare these rates to plain runs")
    parser.add_argument("--profile-layers", action="store_true", help="record per-module-type GPU event timings on measured requests (diagnostic only)")
    parser.add_argument("--emit-token-ids", action="store_true", help="include emitted synthetic-fixture token IDs for parity diagnosis")
    args = parser.parse_args()
    if args.sparse_head not in (0, 4096, 8192, 16384) or (not args.mtp and (args.sparse_head or args.adaptive_mtp)):
        parser.error("draft-only options require --mtp; shortlist capacities: 0, 4096, 8192, 16384")
    if args.moe_fused_rows < 0 or args.moe_fused_rows > 4096:
        parser.error("--moe-fused-rows must be between 0 and 4096")

    if args.ctx < 2048 or args.ctx % 256 != 0:
        parser.error("--ctx must be a multiple of 256")
    if args.tokens < 2:
        parser.error("--tokens must be >= 2")
    if args.repeats < 1:
        parser.error("--repeats must be >= 1")
    if args.chunk < 1:
        parser.error("--chunk must be >= 1")
    if any(length < 1 for length in args.lengths):
        parser.error("--lengths must be positive")

    if max(args.lengths) + args.tokens + args.mtp + 1 > args.ctx:
        parser.error("input + output + draft budget exceeds context")

    validate_data(args.model_dir)

    if args.moe_fused_rows:
        os.environ["EXL3_MOE_FUSED_ROWS"] = str(args.moe_fused_rows)
    if args.qkv_prefill_slice:
        os.environ["EXL3_QKV_SLICE"] = "0"
        os.environ["EXL3_QKV_SLICE_PREFILL"] = "1"
    if args.rocm_moe_group:
        os.environ["EXL3_ROCM_MOE_GROUP"] = str(args.rocm_moe_group)
    if args.int8_gemv >= 0:
        os.environ["EXL3_INT8_GEMV"] = str(args.int8_gemv)
    if args.int8_prefill >= 0:
        os.environ["EXL3_INT8_PREFILL"] = str(args.int8_prefill)

    import torch
    from exllamav3.model.config import Config
    from exllamav3.model.model import Model
    from exllamav3.cache.cache import Cache
    from exllamav3.cache import CacheLayer_quant
    from exllamav3.generator.generator import Generator
    from exllamav3.generator.job import Job
    from exllamav3.generator.sampler import ArgmaxSampler
    from exllamav3.tokenizer.tokenizer import Tokenizer

    config = Config.from_directory(str(args.model_dir))
    if args.engram_ram:
        config.infer_params.ngram_stream_from_disk = False
        config.infer_params.ngram_lock = False
    tokenizer = Tokenizer.from_config(config)

    lengths = sorted(set(args.lengths))
    per_length = {n: [build_input_ids(tokenizer, n, n * 17 + i) for i in range(args.repeats)] for n in lengths}

    # Quantized cache: k/v bits per --kv; max_history from draft depth (>=4 when drafting).
    cache_kwargs = {"max_history": max(args.mtp, 4) if args.mtp else 0}
    if args.kv != 16:
        cache_kwargs.update(layer_type=CacheLayer_quant, k_bits=args.kv, v_bits=args.kv)

    dev = torch.device("cuda:0")
    if args.mtp:
        draft_model = Model.from_config(config, component="mtp")
        draft_cache = Cache(draft_model, max_num_tokens=args.ctx, max_batch_size=1, **cache_kwargs)
        if not draft_model.caps.get("load_with_target"):
            draft_model.load(device=dev, max_chunk_size=args.chunk, max_batch_size=1)
        model = Model.from_config(config, component="text")
        cache = Cache(model, max_num_tokens=args.ctx, max_batch_size=1, **cache_kwargs)
        model.load(
            device=dev, max_chunk_size=args.chunk, max_batch_size=1,
            draft_model=draft_model,
        )
        generator = Generator(
            model, cache, tokenizer,
            draft_model=draft_model, draft_cache=draft_cache,
            num_draft_tokens=args.mtp, record_draft_stats=True,
            sparse_draft_head=args.sparse_head, dynamic_draft_tokens=args.adaptive_mtp,
            max_batch_size=1, max_chunk_size=args.chunk, max_q_size=1,
            pipelined_prefill=False, recurrent_cache_size=0,
        )
    else:
        model = Model.from_config(config, component="text")
        cache = Cache(model, max_num_tokens=args.ctx, max_batch_size=1, **cache_kwargs)
        model.load(device=dev, max_chunk_size=args.chunk, max_batch_size=1)
        generator = Generator(
            model, cache, tokenizer,
            max_batch_size=1, max_chunk_size=args.chunk, max_q_size=1,
            pipelined_prefill=False, recurrent_cache_size=0,
        )

    qkv_prefill_layers = 0
    if args.qkv_prefill_slice:
        qkv_prefill_layers = sum(
            getattr(a, "qkv_prefill_only", False) and getattr(a, "multi_qkv", None) is not None
            for layer in model.modules if (a := getattr(layer, "attn", None)) is not None
        )
        if not qkv_prefill_layers:
            raise RuntimeError("prefill slicing candidate did not select any Attention layers")

    warmup_ids = build_input_ids(tokenizer, 1024, 1)
    warmup = run_speed(generator, torch, Job, ArgmaxSampler, [warmup_ids], 1024, 24, "warmup")

    profile = None
    if args.profile_host:
        import cProfile
        profile = cProfile.Profile()
        profile.enable()
    layer_records = []
    layer_originals = []
    if args.profile_layers:
        def _wrap_module(mod, tag):
            orig = mod.forward
            layer_originals.append((mod, orig))
            def _wrapped(*fargs, **fkwargs):
                bsz_seq = fargs[0].shape[0] * fargs[0].shape[1] if fargs and hasattr(fargs[0], "shape") and fargs[0].dim() >= 2 else 0
                ev0 = torch.cuda.Event(enable_timing=True)
                ev1 = torch.cuda.Event(enable_timing=True)
                ev0.record()
                out = orig(*fargs, **fkwargs)
                ev1.record()
                layer_records.append((tag, bsz_seq, ev0, ev1))
                return out
            mod.forward = _wrapped
        for m in model.modules:
            cname = type(m).__name__
            if cname == "TransformerBlock":
                if getattr(m, "attn_hc", None) is not None:
                    _wrap_module(m.attn_hc, "hc_attn")
                if getattr(m, "attn", None) is not None:
                    _wrap_module(m.attn, type(m.attn).__name__)
                if getattr(m, "mlp_hc", None) is not None:
                    _wrap_module(m.mlp_hc, "hc_mlp")
                if getattr(m, "mlp", None) is not None:
                    _wrap_module(m.mlp, type(m.mlp).__name__)
            else:
                _wrap_module(m, cname)
        if args.mtp and draft_model is not None:
            for m in draft_model.modules:
                cname = type(m).__name__
                if cname == "TransformerBlock":
                    if getattr(m, "attn_hc", None) is not None:
                        _wrap_module(m.attn_hc, "MTP_hc_attn")
                    if getattr(m, "attn", None) is not None:
                        _wrap_module(m.attn, "MTP_" + type(m.attn).__name__)
                    if getattr(m, "mlp_hc", None) is not None:
                        _wrap_module(m.mlp_hc, "MTP_hc_mlp")
                    if getattr(m, "mlp", None) is not None:
                        _wrap_module(m.mlp, "MTP_" + type(m.mlp).__name__)
                else:
                    _wrap_module(m, "MTP_" + cname)
    measured = []
    for length in lengths:
        measured.extend(run_speed(
            generator, torch, Job, ArgmaxSampler,
            per_length[length], length, args.tokens, "measured", args.emit_token_ids,
        ))
    if args.profile_layers:
        torch.cuda.synchronize()
        for mod, orig in layer_originals:
            mod.forward = orig
        buckets = {"prefill": {}, "decode": {}}
        for tag, ntok, ev0, ev1 in layer_records:
            phase_key = "prefill" if ntok > 16 else "decode"
            ms = ev0.elapsed_time(ev1)
            entry = buckets[phase_key].setdefault(tag, {"calls": 0, "gpu_ms": 0.0})
            entry["calls"] += 1
            entry["gpu_ms"] += ms
        for phase_key in buckets:
            for tag in buckets[phase_key]:
                buckets[phase_key][tag]["gpu_ms"] = round(buckets[phase_key][tag]["gpu_ms"], 3)
        print(json.dumps({"phase": "layer_profile", "buckets": buckets}), flush=True)

    if profile is not None:
        import io
        import pstats
        buf = io.StringIO()
        pstats.Stats(profile, stream=buf).strip_dirs().sort_stats("cumulative").print_stats(30)
        print(json.dumps({"phase": "host_profile", "profile": buf.getvalue()}), flush=True)

    print(json.dumps({
        "phase": "complete",
        "model_dir": str(args.model_dir),
        "ctx": args.ctx, "lengths": lengths, "tokens": args.tokens,
        "chunk": args.chunk, "kv": args.kv, "mtp": args.mtp,
        "sparse_head": args.sparse_head, "adaptive_mtp": args.adaptive_mtp, "engram_ram": args.engram_ram,
        "moe_fused_rows": args.moe_fused_rows,
        "rocm_moe_group": args.rocm_moe_group, "qkv_prefill_slice": args.qkv_prefill_slice,
        "qkv_prefill_layers": qkv_prefill_layers,
        "int8_gemv": args.int8_gemv, "int8_prefill": args.int8_prefill,
        "instrumented": args.profile_host or args.profile_layers,
        "repeats": args.repeats,
        "warmup": warmup, "measured": measured,
    }), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
