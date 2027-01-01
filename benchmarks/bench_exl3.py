#!/usr/bin/env python3
"""Offline single-slot smoke for pinned ExLlamaV3 1.7.1; no model-supplied Python."""
import argparse
import json
from pathlib import Path
import sys
import time

from fixtures import FIXTURES

DATA_FILES = {
    "config.json", "tokenizer_config.json", "tokenizer.json",
    "model.safetensors.index.json", "model-00001-of-00002.safetensors",
    "model-00002-of-00002.safetensors", "ngram_embedding.safetensors",
}
SYSTEM = "Answer concisely. For JSON return the keys action, reason, map_query, task_done."
SMOKE = {"name": "text_smoke", "kind": "smoke", "prompt": "Reply with exactly the word READY.",
         "check": lambda text: text.strip() == "READY"}


def validate_data(directory):
    files = {p.name: p for p in directory.iterdir()}
    if files.keys() != DATA_FILES or any(p.is_symlink() or not p.is_file() for p in files.values()):
        raise ValueError("model directory must contain exactly the seven allowlisted data files")
    cfg = json.loads(files["config.json"].read_text())
    if (cfg.get("architectures") != ["Qwen4MoeForConditionalGeneration"]
            or cfg.get("quantization_config", {}).get("quant_method") != "exl3"):
        raise ValueError("unexpected model architecture or quantization")
    shards = set(json.loads(files["model.safetensors.index.json"].read_text())["weight_map"].values())
    if shards != {"model-00001-of-00002.safetensors", "model-00002-of-00002.safetensors"}:
        raise ValueError("unexpected model shards in index")


def prompt_ids(tokenizer, prompt):
    # Qwen4 single-turn protocol, matching upstream v1.7.1's PromptFormat_qwen4.
    # Only the fixed protocol markers are encoded as special tokens.
    ids = []
    def literal(text):
        ids.extend(tokenizer.encode(text, encode_special_tokens=False)[0].tolist())
    def control(piece):
        ids.append(tokenizer.single_id(piece))
    for role, text in (("system", "Reasoning effort is set to off."), ("system", SYSTEM), ("user", prompt)):
        control("<|im_start|>")
        literal(f"{role}\n")
        literal(text)
        control("<|im_end|>")
        literal("\n")
    control("<|im_start|>")
    literal("assistant\n")
    control("<think>")
    control("</think>")
    return ids


def run_job(generator, tokenizer, fixture, torch, Job, ArgmaxSampler):
    kind = fixture["kind"]
    ids = torch.tensor([prompt_ids(tokenizer, fixture["prompt"])], dtype=torch.long)
    stops = [tokenizer.single_id("<|im_end|>"), tokenizer.eos_token_id, "<|im_end|>"]
    limit = {"smoke": 16, "tactical": 160, "coding": 220}[kind]
    job = Job(input_ids=ids, max_new_tokens=limit, stop_conditions=stops, sampler=ArgmaxSampler())
    started = time.perf_counter()
    first = None
    end = None
    generator.enqueue(job)
    while generator.num_remaining_jobs():
        for event in generator.iterate():
            if event.get("job") is not job:
                continue
            if first is None and event.get("text"):
                first = time.perf_counter() - started
            if event.get("eos"):
                end = event
    elapsed = time.perf_counter() - started
    if end is None or first is None:
        raise RuntimeError("generation stopped without text or EOS")
    text = end["full_completion"]
    parsed = None
    if kind == "tactical":
        try:
            parsed = json.loads(text)
        except json.JSONDecodeError:
            pass
    passed = False
    leak = "<think>" in text or "</think>" in text
    if end.get("eos_reason") != "max_new_tokens" and not leak:
        if kind == "tactical":
            passed = (isinstance(parsed, dict) and isinstance(parsed.get("action"), str)
                      and isinstance(parsed.get("reason"), str) and parsed.get("map_query", False) is None
                      and parsed.get("task_done") is False and bool(fixture["check"](text.lower())))
        else:
            passed = bool(fixture["check"](text))
    decode = end["time_generate"]
    return {"fixture": fixture["name"], "kind": kind, "ttft_ms": round(first * 1000, 2),
            "e2e_ms": round(elapsed * 1000, 2), "completion_tokens": end["new_tokens"],
            "tokens_per_s": round(max(0, end["new_tokens"] - 1) / decode, 2) if decode > 0 else None,
            "cached_tokens": end.get("cached_tokens"), "thinking_leak": leak, "stop": end["eos_reason"],
            "valid_json": isinstance(parsed, dict) if kind == "tactical" else None,
            "valid_objective": passed, "response": parsed if isinstance(parsed, dict) else text}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-dir", type=Path, required=True)
    parser.add_argument("--validate-only", action="store_true", help="validate data filenames/metadata; do not import EXL3")
    parser.add_argument("--tokenizer-only", action="store_true", help="check native tokenizer without loading weights")
    parser.add_argument("--fixtures", action="store_true", help="after the smoke, also run the four short fixtures")
    parser.add_argument("--repeats", type=int, default=1)
    args = parser.parse_args()
    if not 1 <= args.repeats <= 5:
        parser.error("repeats must be 1–5")
    validate_data(args.model_dir)
    if args.validate_only:
        print("EXL3 data-file allowlist and metadata OK")
        return 0

    # Only imports from the verified upstream runtime; no transformers or model-local modules.
    import torch
    from exllamav3.model.config import Config
    from exllamav3.model.model import Model
    from exllamav3.cache.cache import Cache
    from exllamav3.generator.generator import Generator
    from exllamav3.generator.job import Job
    from exllamav3.generator.sampler import ArgmaxSampler
    from exllamav3.tokenizer.tokenizer import Tokenizer

    config = Config.from_directory(str(args.model_dir))
    tokenizer = Tokenizer.from_config(config)
    if args.tokenizer_only:
        ids = prompt_ids(tokenizer, SMOKE["prompt"])
        if not ids:
            raise RuntimeError("tokenizer produced no prompt IDs")
        print(f"Native Qwen4 tokenizer OK: {len(ids)} prompt tokens")
        return 0
    model = Model.from_config(config, component="text")
    cache = Cache(model, max_num_tokens=8192, max_batch_size=1)
    print("Loading text weights with 8192 cache tokens; MTP and vision disabled", file=sys.stderr, flush=True)
    model.load(device="cuda:0", max_chunk_size=512, max_batch_size=1)
    generator = Generator(model, cache, tokenizer, max_batch_size=1, max_chunk_size=512,
                          max_q_size=1, pipelined_prefill=False, recurrent_cache_size=0)
    smoke = run_job(generator, tokenizer, SMOKE, torch, Job, ArgmaxSampler)
    rows = [run_job(generator, tokenizer, f, torch, Job, ArgmaxSampler)
            for _ in range(args.repeats) for f in FIXTURES] if args.fixtures and smoke["valid_objective"] else []
    print(json.dumps({"context": 8192, "slots": 1, "smoke": smoke, "per_run": rows}, indent=2))
    return 0 if smoke["valid_objective"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
