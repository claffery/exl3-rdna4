#!/usr/bin/env python3
"""Comprehensive Phase 4 validation & benchmarking suite for KRAFTON/Raon-1-nano.

Works on both BF16 checkpoints and EXL3 quantized directories using `exllamav3`
(`Config`, `Model`, `Cache`, `DynamicGenerator`, optional `CPUPageCache` RAM tier,
optional MTP draft model).

Suites (`--suites`, comma-separated or `all`):
  - memory:     On-disk size breakdown, loaded VRAM, host RAM RSS, peak VRAM
  - throughput: Prefill tok/s (1K/4K/16K) & decode tok/s across 1/4/8/16 seqs
                (MTP0 and optional MTP1)
  - ppl:        Sliding-window/chunked NLL perplexity vs optional BF16 baseline
  - tools:      10 realistic NPC/game + general tool-calling prompts using Raon's
                exact `<tool_call><function=...><parameter=...>` XML format
  - json:       10 structured JSON prompts (parse validity + schema compliance)
  - chat:       English + Korean multi-turn coherence checks
  - needle:     Long-context needle-in-a-haystack retrieval (4K/16K/32K)
  - multiseq:   Independent 4/8/16-sequence state correctness + greedy parity
                (with optional CPUPageCache RAM-tier stash/unstash)

Use `--dry-run` with `HIP_VISIBLE_DEVICES=""` to validate all prompt sets,
parsers, config wiring, and disk breakdown on CPU without touching the GPU.
"""
from __future__ import annotations

import argparse
import datetime as dt
import json
import math
import os
from pathlib import Path
import re
import sys
import time
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[2]
for _p in (REPO_ROOT / "third_party" / "exllamav3", REPO_ROOT / "src"):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

ALL_SUITES = ("memory", "throughput", "ppl", "tools", "json", "chat", "needle", "multiseq")

# ---------------------------------------------------------------------------------------------
# Deterministic evaluation datasets
# ---------------------------------------------------------------------------------------------
TOOL_SPECS: list[dict[str, Any]] = [
    {
        "type": "function",
        "function": {
            "name": "move_npc",
            "description": "Move an NPC to a map coordinate.",
            "parameters": {
                "type": "object",
                "properties": {"npc_id": {"type": "string"}, "x": {"type": "integer"}, "y": {"type": "integer"}},
                "required": ["npc_id", "x", "y"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "give_item",
            "description": "Transfer items to a player inventory.",
            "parameters": {
                "type": "object",
                "properties": {"player_id": {"type": "string"}, "item": {"type": "string"}, "count": {"type": "integer"}},
                "required": ["player_id", "item", "count"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "update_quest_stage",
            "description": "Advance a quest to a new stage.",
            "parameters": {
                "type": "object",
                "properties": {"quest_id": {"type": "string"}, "stage": {"type": "integer"}},
                "required": ["quest_id", "stage"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "play_emote",
            "description": "Play an animation emote on an actor.",
            "parameters": {
                "type": "object",
                "properties": {"actor_id": {"type": "string"}, "emote": {"type": "string"}},
                "required": ["actor_id", "emote"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "get_weather",
            "description": "Fetch current weather for a city.",
            "parameters": {
                "type": "object",
                "properties": {"city": {"type": "string"}, "unit": {"type": "string"}},
                "required": ["city"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "search_docs",
            "description": "Search internal documentation.",
            "parameters": {
                "type": "object",
                "properties": {"query": {"type": "string"}, "top_k": {"type": "integer"}},
                "required": ["query"],
            },
        },
    },
]

TOOL_CASES: list[dict[str, Any]] = [
    {"prompt": "Move the blacksmith npc_smith to coordinates x=14, y=28.", "fn": "move_npc", "args": {"npc_id": "npc_smith", "x": 14, "y": 28}},
    {"prompt": "Give player p_101 exactly 3 iron_sword items.", "fn": "give_item", "args": {"player_id": "p_101", "item": "iron_sword", "count": 3}},
    {"prompt": "Advance quest q_harbor to stage 4.", "fn": "update_quest_stage", "args": {"quest_id": "q_harbor", "stage": 4}},
    {"prompt": "Make actor guard_02 perform the salute emote.", "fn": "play_emote", "args": {"actor_id": "guard_02", "emote": "salute"}},
    {"prompt": "Give player hero_9 5 health_potion items.", "fn": "give_item", "args": {"player_id": "hero_9", "item": "health_potion", "count": 5}},
    {"prompt": "Send merchant_a to tile x=7, y=19.", "fn": "move_npc", "args": {"npc_id": "merchant_a", "x": 7, "y": 19}},
    {"prompt": "Update quest q_dragons to stage 2.", "fn": "update_quest_stage", "args": {"quest_id": "q_dragons", "stage": 2}},
    {"prompt": "Have bard_01 play the bow emote.", "fn": "play_emote", "args": {"actor_id": "bard_01", "emote": "bow"}},
    {"prompt": "Check the weather in Seoul in celsius.", "fn": "get_weather", "args": {"city": "Seoul", "unit": "celsius"}},
    {"prompt": "Search the docs for 'EXL3 KV cache' returning top_k=5.", "fn": "search_docs", "args": {"query": "EXL3 KV cache", "top_k": 5}},
]

JSON_CASES: list[dict[str, Any]] = [
    {"prompt": "Return JSON with keys action (str), target (str), priority (int) for attacking goblin_3 with priority 2.", "schema": {"action": str, "target": str, "priority": int}},
    {"prompt": "Return JSON with keys city (str), country (str), population_millions (int) for Seoul, South Korea, 9.", "schema": {"city": str, "country": str, "population_millions": int}},
    {"prompt": "Return JSON with keys npc (str), mood (str), willing_to_trade (bool) for a cheerful blacksmith willing to trade.", "schema": {"npc": str, "mood": str, "willing_to_trade": bool}},
    {"prompt": "Return JSON with keys ok (bool), code (int), message (str) for HTTP 200 status OK.", "schema": {"ok": bool, "code": int, "message": str}},
    {"prompt": "Return JSON with keys name (str), hp (int), mp (int), alive (bool) for a mage with 80 HP and 120 MP.", "schema": {"name": str, "hp": int, "mp": int, "alive": bool}},
    {"prompt": "Return JSON with keys items (list), total (int) for 2 apples and 3 pears (total 5).", "schema": {"items": list, "total": int}},
    {"prompt": "Return JSON with keys quest (str), completed (bool), reward_gold (int) for q_bridge finished for 150 gold.", "schema": {"quest": str, "completed": bool, "reward_gold": int}},
    {"prompt": "Return JSON with keys language (str), greeting (str) for Korean greeting 안녕하세요.", "schema": {"language": str, "greeting": str}},
    {"prompt": "Return JSON with keys host (str), port (int), tls (bool) for localhost port 8081 without TLS.", "schema": {"host": str, "port": int, "tls": bool}},
    {"prompt": "Return JSON with keys summary (str), risk_level (str), approved (bool) for a low-risk docs update that is approved.", "schema": {"summary": str, "risk_level": str, "approved": bool}},
]

CHAT_TURNS: list[dict[str, Any]] = [
    {
        "name": "en_multiturn",
        "lang": "en",
        "messages": [
            {"role": "user", "content": "You are a tavern keeper named Bram. Greet the traveler briefly."},
            {"role": "assistant", "content": "Welcome to the Copper Lantern! I'm Bram. What can I pour for you tonight?"},
            {"role": "user", "content": "What was your name again, and what is a warm dish you recommend?"},
        ],
        "must_contain_any": ["bram"],
    },
    {
        "name": "ko_multiturn",
        "lang": "ko",
        "messages": [
            {"role": "user", "content": "당신은 마을 대장장이 '민수'입니다. 간단히 인사해 주세요."},
            {"role": "assistant", "content": "어서 오세요! 마을 대장장이 민수입니다. 어떤 장비가 필요하신가요?"},
            {"role": "user", "content": "방금 말한 이름과 추천하는 초보자용 무기 하나를 한국어로 답해 주세요."},
        ],
        "must_contain_any": ["민수"],
    },
]

BUILTIN_PPL_CORPUS = (
    "Modern neural language models combine attention layers with feedforward networks to predict the next token. "
    "In hybrid architectures, recurrent linear attention layers maintain a fixed-size state while periodic "
    "full-attention layers provide exact content-based retrieval across long contexts.\n\n"
    "def moving_average(values, window=3):\n"
    "    if window <= 0:\n"
    "        raise ValueError('window must be positive')\n"
    "    return [sum(values[i:i+window]) / window for i in range(len(values) - window + 1)]\n\n"
    "한국어 자연어 처리는 교착어의 특성상 형태소 분석과 서브워드 토크나이징의 균형이 매우 중요합니다. "
    "다국어 모델에서는 영어와 한국어 성능 모두를 균형 있게 평가해야 합니다.\n\n"
    "{\"service\": \"raon1-nano\", \"layers\": 24, \"mla_layers\": [4, 8, 12, 16, 20, 24], \"ple_dim\": 256}\n\n"
    "The harbor bell rang three times before the northern convoy emerged from the morning fog. "
    "Dockworkers hurried to secure the mooring lines while the quartermaster checked the manifest against "
    "the brass ledger chained beside the warehouse door.\n"
)


# ---------------------------------------------------------------------------------------------
# Helpers: memory, template, parsers
# ---------------------------------------------------------------------------------------------
def read_rss_mib() -> float:
    try:
        for line in Path("/proc/self/status").read_text(encoding="utf-8").splitlines():
            if line.startswith("VmRSS:"):
                return int(line.split()[1]) / 1024.0
    except Exception:
        pass
    return 0.0


def disk_size_breakdown(model_dir: Path) -> dict[str, Any]:
    total = 0
    buckets: dict[str, int] = {
        "backbone_shards": 0,
        "tied_lm_head": 0,
        "mtp": 0,
        "tokenizer_config": 0,
        "other": 0,
    }
    files = []
    for p in sorted(model_dir.rglob("*")):
        if not p.is_file() or "/.cache/" in str(p):
            continue
        rel = p.relative_to(model_dir).as_posix()
        sz = p.stat().st_size
        total += sz
        if rel.startswith("mtp/"):
            buckets["mtp"] += sz
        elif rel == "model-tied-lm-head.safetensors":
            buckets["tied_lm_head"] += sz
        elif rel.endswith(".safetensors"):
            buckets["backbone_shards"] += sz
        elif rel in {"config.json", "generation_config.json", "tokenizer.json", "tokenizer_config.json", "chat_template.jinja", "model.safetensors.index.json"}:
            buckets["tokenizer_config"] += sz
        else:
            buckets["other"] += sz
        files.append({"path": rel, "bytes": sz})
    return {
        "total_bytes": total,
        "total_gib": round(total / (1024**3), 4),
        "components_mib": {k: round(v / (1024**2), 2) for k, v in buckets.items()},
        "file_count": len(files),
    }


def render_chat(model_dir: Path, messages: list[dict[str, Any]], tools: list[dict[str, Any]] | None = None) -> str:
    from jinja2 import Environment

    tmpl_path = model_dir / "chat_template.jinja"
    if not tmpl_path.exists():
        # Minimal ChatML fallback
        parts = []
        for m in messages:
            parts.append(f"<|im_start|>{m['role']}\n{m['content']}<|im_end|>\n")
        parts.append("<|im_start|>assistant\n<think></think>\n\n")
        return "".join(parts)
    src = tmpl_path.read_text(encoding="utf-8")
    src = src.replace("{%- generation %}", "").replace("{%- endgeneration %}", "")
    return Environment(autoescape=False).from_string(src).render(
        messages=messages,
        tools=tools or [],
        add_generation_prompt=True,
        enable_thinking=False,
    )


_TOOL_BLOCK_RE = re.compile(r"<tool_call>\s*<function=([^>\s]+)>\s*(.*?)\s*</function>\s*</tool_call>", re.S)
_PARAM_RE = re.compile(r"<parameter=([^>\s]+)>\s*(.*?)\s*</parameter>", re.S)


def parse_raon_tool_call(text: str) -> tuple[bool, str | None, dict[str, Any]]:
    m = _TOOL_BLOCK_RE.search(text)
    if not m:
        return False, None, {}
    fn_name = m.group(1).strip()
    body = m.group(2)
    args: dict[str, Any] = {}
    for pm in _PARAM_RE.finditer(body):
        k = pm.group(1).strip()
        raw_v = pm.group(2).strip()
        try:
            args[k] = json.loads(raw_v)
        except Exception:
            args[k] = raw_v
    return True, fn_name, args


def score_json_output(text: str, schema: dict[str, type]) -> dict[str, Any]:
    s = text.strip()
    # Strip optional markdown code fences
    if s.startswith("```"):
        s = re.sub(r"^```(?:json)?\s*", "", s)
        s = re.sub(r"\s*```$", "", s)
    try:
        obj = json.loads(s)
    except Exception:
        return {"valid_json": False, "schema_ok": False, "parsed": None}
    if not isinstance(obj, dict):
        return {"valid_json": False, "schema_ok": False, "parsed": obj}
    schema_ok = True
    for k, expected_t in schema.items():
        if k not in obj:
            schema_ok = False
            break
        val = obj[k]
        if expected_t is int and isinstance(val, bool):
            schema_ok = False
            break
        if not isinstance(val, expected_t):
            schema_ok = False
            break
    return {"valid_json": True, "schema_ok": schema_ok, "parsed": obj}


def repetition_ratio(text: str, n: int = 3) -> float:
    words = text.split()
    if len(words) < n:
        return 0.0
    ngrams = [tuple(words[i : i + n]) for i in range(len(words) - n + 1)]
    return 1.0 - (len(set(ngrams)) / max(1, len(ngrams)))


def has_hangul(text: str) -> bool:
    return any("\uac00" <= ch <= "\ud7a3" for ch in text)


def make_needle_prompt(tokenizer: Any, target_len: int, depth: float, secret: str) -> tuple[list[int], list[int]]:
    header = "Archive log begins. Memorize the exact passkey token embedded below.\n\n"
    needle = f"\n[VERIFIED RECORD] The secret passkey is: {secret}.\n"
    question = "\n\nQuestion: Reply ONLY with the exact secret passkey from the log above.\nAnswer:"
    h_ids = tokenizer.encode(header, add_special_tokens=False).ids
    n_ids = tokenizer.encode(needle, add_special_tokens=False).ids
    q_ids = tokenizer.encode(question, add_special_tokens=False).ids
    budget = max(64, target_len - len(h_ids) - len(n_ids) - len(q_ids))
    before = int(budget * depth)
    after = budget - before
    filler_txt = "\n".join(
        f"entry_{i:05d}: zone=harbor_{i % 7} temp={18 + (i % 9)}C pressure={1010 + (i % 15)}hPa ok=true"
        for i in range(250)
    ) + "\n"
    f_ids = tokenizer.encode(filler_txt, add_special_tokens=False).ids
    filler = (f_ids * ((budget // max(1, len(f_ids))) + 2))[:budget]
    return h_ids + filler[:before] + n_ids + filler[before : before + after], q_ids


# ---------------------------------------------------------------------------------------------
# Suite runners (GPU path)
# ---------------------------------------------------------------------------------------------
def run_jobs_batch(
    generator: Any,
    Job: Any,
    ArgmaxSampler: Any,
    torch: Any,
    id_lists: list[list[int]],
    max_new_tokens: int,
    stop_conditions: list[Any],
    min_new_tokens: int = 0,
) -> list[dict[str, Any]]:
    jobs = [
        Job(
            input_ids=torch.tensor([ids], dtype=torch.long),
            min_new_tokens=min_new_tokens,
            max_new_tokens=max_new_tokens,
            stop_conditions=stop_conditions,
            sampler=ArgmaxSampler(),
        )
        for ids in id_lists
    ]
    out: dict[int, dict[str, Any]] = {}
    t0 = time.perf_counter()
    for j in jobs:
        generator.enqueue(j)
    while generator.num_remaining_jobs():
        for ev in generator.iterate():
            j = ev.get("job")
            if j is None:
                continue
            if ev.get("stage") == "error":
                raise RuntimeError(f"Generation job failed: {ev.get('error')}")
            if ev.get("eos"):
                out[id(j)] = ev
    wall_s = time.perf_counter() - t0
    results = []
    for j in jobs:
        ev = out[id(j)]
        results.append(
            {
                "text": ev.get("full_completion", ""),
                "new_tokens": int(ev.get("new_tokens", 0)),
                "time_prefill": float(ev.get("time_prefill", 0.0) or 0.0),
                "time_generate": float(ev.get("time_generate", 0.0) or 0.0),
                "eos_reason": ev.get("eos_reason"),
                "batch_wall_s": wall_s,
            }
        )
    return results


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--model-dir", type=Path, required=True)
    p.add_argument("--suites", type=str, default="all", help="all or comma-separated subset")
    p.add_argument("--kv-bits", choices=["fp16", "q4", "q2"], default="fp16")
    p.add_argument("--ple-gpu", type=int, choices=[0, 1], default=1)
    p.add_argument("--ram-cache-mib", type=int, default=0)
    p.add_argument("--mtp", type=int, choices=[0, 1], default=0)
    p.add_argument("--max-seq-len", type=int, default=32768)
    p.add_argument("--cache-size", type=int, default=0, help="Explicit KV token budget (0=auto)")
    p.add_argument("--prefill-lengths", type=str, default="1024,4096,16384")
    p.add_argument("--decode-tokens", type=int, default=128)
    p.add_argument("--batch-sizes", type=str, default="1,4,8,16")
    p.add_argument("--needle-lengths", type=str, default="4096,16384,32768")
    p.add_argument("--needle-depths", type=str, default="0.1,0.5,0.9")
    p.add_argument("--ppl-file", type=Path, default=None)
    p.add_argument("--ppl-window", type=int, default=512)
    p.add_argument("--ppl-stride", type=int, default=256)
    p.add_argument("--baseline-ppl-json", type=Path, default=None)
    p.add_argument("--out-json", type=Path, default=None)
    p.add_argument("--dry-run", action="store_true", help="Validate suites/parsers/disk layout on CPU only")
    return p.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    if not args.model_dir.exists():
        print(f"[error] Model directory not found: {args.model_dir}", file=sys.stderr)
        return 1

    suites = list(ALL_SUITES) if args.suites == "all" else [s.strip() for s in args.suites.split(",") if s.strip()]
    unknown = [s for s in suites if s not in ALL_SUITES]
    if unknown:
        print(f"[error] Unknown suites: {unknown}. Valid: {ALL_SUITES}", file=sys.stderr)
        return 2

    prefill_lens = [int(x) for x in args.prefill_lengths.split(",") if x.strip()]
    batch_sizes = [int(x) for x in args.batch_sizes.split(",") if x.strip()]
    needle_lens = [int(x) for x in args.needle_lengths.split(",") if x.strip()]
    needle_depths = [float(x) for x in args.needle_depths.split(",") if x.strip()]

    report: dict[str, Any] = {
        "schema": "raon1_nano.bench_suite.v1",
        "timestamp_utc": dt.datetime.now(dt.timezone.utc).isoformat(),
        "model_dir": str(args.model_dir),
        "config": {
            "suites": suites,
            "kv_bits": args.kv_bits,
            "ple_gpu": args.ple_gpu,
            "ram_cache_mib": args.ram_cache_mib,
            "mtp": args.mtp,
            "max_seq_len": args.max_seq_len,
            "batch_sizes": batch_sizes,
            "prefill_lengths": prefill_lens,
            "decode_tokens": args.decode_tokens,
            "needle_lengths": needle_lens,
            "needle_depths": needle_depths,
        },
        "results": {},
    }

    if "memory" in suites or args.dry_run:
        report["results"]["disk"] = disk_size_breakdown(args.model_dir)

    if args.dry_run:
        # CPU self-checks of parsers & prompt construction
        sample_xml = "<tool_call>\n<function=move_npc>\n<parameter=npc_id>\nnpc_smith\n</parameter>\n<parameter=x>\n14\n</parameter>\n</function>\n</tool_call>"
        ok_xml, fn_name, parsed_args = parse_raon_tool_call(sample_xml)
        assert ok_xml and fn_name == "move_npc" and parsed_args == {"npc_id": "npc_smith", "x": 14}
        jcheck = score_json_output('{"action":"attack","target":"goblin_3","priority":2}', JSON_CASES[0]["schema"])
        assert jcheck["valid_json"] and jcheck["schema_ok"]
        rendered_tool = render_chat(args.model_dir, [{"role": "user", "content": TOOL_CASES[0]["prompt"]}], tools=TOOL_SPECS)
        report["dry_run"] = {
            "tool_cases": len(TOOL_CASES),
            "json_cases": len(JSON_CASES),
            "chat_turns": len(CHAT_TURNS),
            "rendered_tool_prompt_chars": len(rendered_tool),
            "parsers_ok": True,
        }
        print(json.dumps(report, indent=2))
        if args.out_json:
            args.out_json.parent.mkdir(parents=True, exist_ok=True)
            args.out_json.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
        return 0

    # --- GPU path ---
    os.environ["EXL3_PLE_GPU"] = str(args.ple_gpu)
    import torch
    import torch.nn.functional as F
    from tokenizers import Tokenizer
    from exllamav3.model.config import Config
    from exllamav3.model.model import Model
    from exllamav3.cache.cache import Cache
    from exllamav3.cache.quant import CacheLayer_fp16, CacheLayer_quant
    from exllamav3.generator import DynamicGenerator, Job
    from exllamav3.generator.sampler import ArgmaxSampler

    tok = Tokenizer.from_file(str(args.model_dir / "tokenizer.json"))
    im_end_id = tok.token_to_id("<|im_end|>")
    stop_conds = [im_end_id] if im_end_id is not None else []

    free_before, total_vram = torch.cuda.mem_get_info(0)
    rss_before = read_rss_mib()
    torch.cuda.reset_peak_memory_stats(0)

    exl_cfg = Config.from_directory(str(args.model_dir))
    model = Model.from_config(exl_cfg, component="text")
    model.load(progressbar=False)
    draft_model = None
    draft_cache = None
    if args.mtp and (args.model_dir / "mtp" / "model.safetensors").exists():
        draft_model = Model.from_config(exl_cfg, component="mtp")
        draft_model.load(progressbar=False)

    cache_tokens = args.cache_size or max(args.max_seq_len, max(prefill_lens) + args.decode_tokens + 256)
    if args.kv_bits == "fp16":
        layer_type = CacheLayer_fp16
        cache = Cache(model, max_num_tokens=cache_tokens, layer_type=layer_type)
    else:
        k_bits = 4 if args.kv_bits == "q4" else 2
        cache = Cache(model, max_num_tokens=cache_tokens, layer_type=CacheLayer_quant, k_bits=k_bits, v_bits=k_bits)
    if draft_model is not None:
        draft_cache = Cache(draft_model, max_num_tokens=cache_tokens)

    cpu_page_cache = None
    if args.ram_cache_mib > 0:
        from exllamav3.cache.cpu_page_cache import CPUPageCache

        cpu_page_cache = CPUPageCache(max_bytes=args.ram_cache_mib * 1024 * 1024)

    gen_kwargs: dict[str, Any] = {
        "model": model,
        "cache": cache,
        "max_batch_size": max(batch_sizes),
        "max_q_size": max(batch_sizes),
    }
    if draft_model is not None:
        gen_kwargs["draft_model"] = draft_model
        gen_kwargs["draft_cache"] = draft_cache
        gen_kwargs["num_draft_tokens"] = args.mtp
    if cpu_page_cache is not None:
        gen_kwargs["cpu_page_cache"] = cpu_page_cache
    generator = DynamicGenerator(**gen_kwargs)

    free_after, _ = torch.cuda.mem_get_info(0)
    rss_after = read_rss_mib()
    if "memory" in suites:
        report["results"]["memory"] = {
            "vram_total_gib": round(total_vram / (1024**3), 3),
            "vram_loaded_mib": round((free_before - free_after) / (1024**2), 2),
            "vram_free_after_load_mib": round(free_after / (1024**2), 2),
            "host_rss_before_mib": round(rss_before, 2),
            "host_rss_after_load_mib": round(rss_after, 2),
            "host_rss_delta_mib": round(rss_after - rss_before, 2),
        }

    # --- throughput ---
    if "throughput" in suites:
        tp: dict[str, Any] = {"prefill": {}, "decode_by_batch": {}}
        base_txt = "The harbor clock struck midnight while ships unloaded timber crates along the stone quay. "
        base_ids = tok.encode(base_txt, add_special_tokens=False).ids
        for plen in prefill_lens:
            if plen + args.decode_tokens > cache_tokens:
                tp["prefill"][str(plen)] = {"skipped": f"exceeds cache_tokens={cache_tokens}"}
                continue
            ids = (base_ids * ((plen // max(1, len(base_ids))) + 2))[:plen]
            res = run_jobs_batch(generator, Job, ArgmaxSampler, torch, [ids], 1, [], min_new_tokens=1)[0]
            t_pf = max(res["time_prefill"], 1e-6)
            tp["prefill"][str(plen)] = {
                "prefill_tok_s": round(plen / t_pf, 2),
                "prefill_s": round(t_pf, 4),
            }
        short_ids = (base_ids * 4)[:128]
        for bsz in batch_sizes:
            if bsz * (128 + args.decode_tokens) > cache_tokens:
                tp["decode_by_batch"][str(bsz)] = {"skipped": f"exceeds cache_tokens={cache_tokens}"}
                continue
            try:
                batch_res = run_jobs_batch(
                    generator, Job, ArgmaxSampler, torch, [short_ids] * bsz, args.decode_tokens, [], min_new_tokens=args.decode_tokens
                )
                wall_s = batch_res[0]["batch_wall_s"]
                total_toks = sum(r["new_tokens"] for r in batch_res)
                avg_gen_s = max(1e-6, sum(r["time_generate"] for r in batch_res) / len(batch_res))
                tp["decode_by_batch"][str(bsz)] = {
                    "aggregate_tok_s": round(total_toks / max(wall_s, 1e-6), 2),
                    "per_seq_tok_s": round((args.decode_tokens / avg_gen_s), 2),
                    "wall_s": round(wall_s, 4),
                }
            except RuntimeError as exc:
                tp["decode_by_batch"][str(bsz)] = {"skipped": str(exc)}
        report["results"]["throughput"] = tp

    # --- ppl ---
    if "ppl" in suites:
        corpus = args.ppl_file.read_text(encoding="utf-8") if args.ppl_file else BUILTIN_PPL_CORPUS
        all_ids = tok.encode(corpus, add_special_tokens=False).ids
        nll_sum = 0.0
        tok_count = 0
        win = max(64, min(args.ppl_window, len(all_ids)))
        stride = max(32, args.ppl_stride)
        with torch.inference_mode():
            for start in range(0, max(1, len(all_ids) - 1), stride):
                end = min(len(all_ids), start + win)
                chunk = all_ids[start:end]
                if len(chunk) < 2:
                    break
                inp = torch.tensor([chunk[:-1]], dtype=torch.long)
                tgt = torch.tensor(chunk[1:], dtype=torch.long)
                logits = model.forward(inp, params={"cache": Cache(model, max_num_tokens=len(chunk) + 16), "past_len": 0})
                logits_2d = logits[0].float().cpu()
                loss = F.cross_entropy(logits_2d, tgt, reduction="sum")
                nll_sum += float(loss.item())
                tok_count += tgt.numel()
                if end == len(all_ids):
                    break
        ppl_val = math.exp(nll_sum / max(1, tok_count))
        ppl_res: dict[str, Any] = {"tokens": tok_count, "nll": round(nll_sum / max(1, tok_count), 6), "ppl": round(ppl_val, 4)}
        if args.baseline_ppl_json and args.baseline_ppl_json.exists():
            base = json.loads(args.baseline_ppl_json.read_text(encoding="utf-8"))
            base_ppl = base.get("results", {}).get("ppl", {}).get("ppl")
            if base_ppl:
                ppl_res["baseline_ppl"] = base_ppl
                ppl_res["delta_ppl"] = round(ppl_val - base_ppl, 4)
                ppl_res["rel_delta_pct"] = round(100.0 * (ppl_val - base_ppl) / base_ppl, 3)
        report["results"]["ppl"] = ppl_res

    # --- tools ---
    if "tools" in suites:
        details = []
        valid_xml = fn_ok = args_ok = 0
        for case in TOOL_CASES:
            prompt = render_chat(args.model_dir, [{"role": "user", "content": case["prompt"]}], tools=TOOL_SPECS)
            ids = tok.encode(prompt, add_special_tokens=False).ids
            r = run_jobs_batch(generator, Job, ArgmaxSampler, torch, [ids], 192, stop_conds)[0]
            ok, fn_name, parsed_args = parse_raon_tool_call(r["text"])
            f_match = ok and fn_name == case["fn"]
            a_match = f_match and all(parsed_args.get(k) == v for k, v in case["args"].items())
            valid_xml += int(ok)
            fn_ok += int(f_match)
            args_ok += int(a_match)
            details.append({"expected_fn": case["fn"], "got_fn": fn_name, "valid_xml": ok, "fn_match": f_match, "args_match": a_match})
        n = len(TOOL_CASES)
        report["results"]["tools"] = {
            "total": n,
            "xml_valid_rate": round(valid_xml / n, 4),
            "fn_match_rate": round(fn_ok / n, 4),
            "args_match_rate": round(args_ok / n, 4),
            "details": details,
        }

    # --- json ---
    if "json" in suites:
        details = []
        valid_j = schema_j = 0
        for case in JSON_CASES:
            prompt = render_chat(args.model_dir, [{"role": "user", "content": case["prompt"]}])
            ids = tok.encode(prompt, add_special_tokens=False).ids
            r = run_jobs_batch(generator, Job, ArgmaxSampler, torch, [ids], 160, stop_conds)[0]
            sc = score_json_output(r["text"], case["schema"])
            valid_j += int(sc["valid_json"])
            schema_j += int(sc["schema_ok"])
            details.append({"valid_json": sc["valid_json"], "schema_ok": sc["schema_ok"]})
        n = len(JSON_CASES)
        report["results"]["json"] = {
            "total": n,
            "valid_json_rate": round(valid_j / n, 4),
            "schema_ok_rate": round(schema_j / n, 4),
            "details": details,
        }

    # --- chat ---
    if "chat" in suites:
        chat_res = []
        for turn in CHAT_TURNS:
            prompt = render_chat(args.model_dir, turn["messages"])
            ids = tok.encode(prompt, add_special_tokens=False).ids
            r = run_jobs_batch(generator, Job, ArgmaxSampler, torch, [ids], 160, stop_conds)[0]
            txt = r["text"].strip()
            rep = repetition_ratio(txt)
            lang_ok = has_hangul(txt) if turn["lang"] == "ko" else len(txt) > 0
            inst_ok = any(kw in txt.lower() for kw in turn["must_contain_any"])
            chat_res.append(
                {
                    "name": turn["name"],
                    "non_empty": len(txt) > 0,
                    "lang_ok": lang_ok,
                    "instruction_ok": inst_ok,
                    "repetition_ratio": round(rep, 4),
                    "pass": bool(txt) and lang_ok and inst_ok and rep < 0.4,
                    "sample": txt[:240],
                }
            )
        report["results"]["chat"] = chat_res

    # --- needle ---
    if "needle" in suites:
        needle_res = []
        for nlen in needle_lens:
            if nlen + 64 > cache_tokens:
                needle_res.append({"length": nlen, "skipped": f"exceeds cache_tokens={cache_tokens}"})
                continue
            for depth in needle_depths:
                secret = f"RAON-{nlen}-{int(depth * 100)}"
                prefix, q = make_needle_prompt(tok, nlen, depth, secret)
                r = run_jobs_batch(generator, Job, ArgmaxSampler, torch, [prefix + q], 32, stop_conds)[0]
                needle_res.append(
                    {
                        "length": nlen,
                        "depth": depth,
                        "secret": secret,
                        "found": secret in r["text"],
                        "output": r["text"][:80],
                    }
                )
        report["results"]["needle"] = needle_res

    # --- multiseq ---
    if "multiseq" in suites:
        ms_res: dict[str, Any] = {}
        for bsz in [b for b in batch_sizes if b >= 4]:
            if bsz * 512 > cache_tokens:
                ms_res[str(bsz)] = {"skipped": f"exceeds cache_tokens={cache_tokens}"}
                continue
            secrets = [f"SEQ{i}-TOKEN-{(i * 73 + 19) % 997:03d}" for i in range(bsz)]
            prompts_ids = [
                tok.encode(
                    render_chat(
                        args.model_dir,
                        [{"role": "user", "content": f"Remember this secret code: {sec}. Reply ONLY with the exact code."}],
                    ),
                    add_special_tokens=False,
                ).ids
                for sec in secrets
            ]
            # Single-seq greedy baseline for first 4 sequences
            solo_out = [
                run_jobs_batch(generator, Job, ArgmaxSampler, torch, [prompts_ids[i]], 24, stop_conds)[0]["text"]
                for i in range(min(4, bsz))
            ]
            # Concurrent interleaved execution
            conc = run_jobs_batch(generator, Job, ArgmaxSampler, torch, prompts_ids, 24, stop_conds)
            exact_recall = sum(1 for i, c in enumerate(conc) if secrets[i] in c["text"])
            leaks = sum(
                1 for i, c in enumerate(conc) if any(secrets[j] in c["text"] for j in range(bsz) if j != i)
            )
            greedy_parity = sum(1 for i in range(len(solo_out)) if conc[i]["text"] == solo_out[i])
            ms_res[str(bsz)] = {
                "sequences": bsz,
                "exact_recall": exact_recall,
                "cross_sequence_leaks": leaks,
                "greedy_parity_checked": len(solo_out),
                "greedy_parity_matches": greedy_parity,
                "pass": (exact_recall == bsz and leaks == 0 and greedy_parity == len(solo_out)),
            }
        report["results"]["multiseq"] = ms_res

    if "memory" in suites:
        report["results"]["memory"]["peak_vram_mib"] = round(
            torch.cuda.max_memory_allocated(0) / (1024**2), 2
        )

    print(json.dumps(report, indent=2, ensure_ascii=False))
    if args.out_json:
        args.out_json.parent.mkdir(parents=True, exist_ok=True)
        args.out_json.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
        print(f"Wrote benchmark report to {args.out_json}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
