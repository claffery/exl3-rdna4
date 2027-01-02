#!/usr/bin/env python3
"""Phase 3 Combined Optimization Live HTTP Benchmark Matrix on RX 9070 XT.

Benchmarks 6 real HTTP server configurations on identical hardware & prompts:
  1. prod_baseline            (main branch, default prod flags)
  2. exp_baseline             (experimental branch, all new toggles OFF)
  3. hip_graphs_only          (EXL3_HIP_GRAPH_DECODE=1)
  4. hybrid_spec_only         (--prompt-lookup --adaptive-per-stream-spec)
  5. hip_and_hybrid           (HIP graphs + Hybrid spec)
  6. all_experimental         (HIP graphs + Hybrid spec + gdn_compress=int8_per_channel + qsa_gfx1201_tune)

Plus long-context sweep (4K, 16K, 42K, 64K, 128K) and multi-stream sweep (1, 2, 4, 6 streams),
recording prefill tok/s, decode tok/s, TTFT, context-switch restore latency, acceptance rates,
real HIP graph capture/replay counts, VRAM/RAM/GTT, MoE hit rates, GPU power (W), and
exact greedy SHA-256 parity + needle retrieval accuracy.
"""
from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor, as_completed
import glob
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import time
import urllib.request

BASE = "http://127.0.0.1:8081"
VENV_PY = "/home/cole/Projects/qwen4-exl3-performance-lab/.local/runtime-prod/venv/bin/python"
MODEL_DIR = "/home/cole/Models/EXL3-staging/Qwen4-35B-A3B-EXL3-v3-16GB-197e5d7"
SHADOW_PATH = "/home/cole/.local/state/exl3-prod/moe-shadow-state.json.gz"
MAIN_SRC = "/home/cole/Projects/exl3-rdna4/src"
EXP_SRC = "/home/cole/Projects/exl3-rdna4/.worktrees/experimental/src"
TRITON_DIR = "/home/cole/Projects/qwen4-exl3-performance-lab/.local/triton"
OUT_PATH = Path("/home/cole/.gemini/antigravity-cli/brain/6eeee5d8-a075-4140-b171-2ec9fe247ffa/scratch/phase3_results.json")


def read_gpu_power_w() -> float | None:
    for p in glob.glob("/sys/class/drm/card*/device/hwmon/hwmon*/power1_average"):
        try:
            return round(int(Path(p).read_text().strip()) / 1e6, 1)
        except OSError:
            pass
    return None


def read_vram_gtt_mib() -> dict[str, float]:
    out = {}
    base = Path("/sys/class/drm/renderD128/device")
    for k, fn in (
        ("vram_used_mib", "mem_info_vram_used"),
        ("vram_total_mib", "mem_info_vram_total"),
        ("gtt_used_mib", "mem_info_gtt_used"),
    ):
        try:
            out[k] = round(int((base / fn).read_text().strip()) / (1024 ** 2), 1)
        except OSError:
            pass
    if "vram_total_mib" in out and "vram_used_mib" in out:
        out["vram_free_mib"] = round(out["vram_total_mib"] - out["vram_used_mib"], 1)
    return out


def http_get(path: str, timeout: float = 15.0) -> dict:
    with urllib.request.urlopen(f"{BASE}{path}", timeout=timeout) as r:
        return json.loads(r.read().decode("utf-8"))


def http_chat(
    messages: list[dict],
    *,
    max_tokens: int = 128,
    agent_id: str | None = None,
    stream: bool = True,
    timeout: float = 240.0,
) -> dict:
    payload = {
        "model": "qwen4-35b-a3b-exl3",
        "messages": messages,
        "max_tokens": max_tokens,
        "temperature": 0.0,
        "stream": stream,
        "chat_template_kwargs": {"enable_thinking": False},
    }
    if stream:
        payload["stream_options"] = {"include_usage": True}
    hdrs = {"Content-Type": "application/json"}
    if agent_id:
        hdrs["X-Agent-Id"] = agent_id
    req = urllib.request.Request(f"{BASE}/v1/chat/completions", data=json.dumps(payload).encode(), headers=hdrs, method="POST")
    t0 = time.perf_counter()
    if not stream:
        with urllib.request.urlopen(req, timeout=timeout) as r:
            obj = json.loads(r.read().decode("utf-8"))
        dt = time.perf_counter() - t0
        txt = (obj["choices"][0]["message"].get("content") or "")
        u = obj.get("usage") or {}
        return {
            "text": txt,
            "sha": hashlib.sha256(txt.encode()).hexdigest()[:16],
            "wall_s": dt,
            "ttft_s": dt,
            "decode_s": max(1e-6, dt),
            "prompt_tokens": int(u.get("prompt_tokens", 0)),
            "completion_tokens": int(u.get("completion_tokens", 0)),
        }
    ttft = None
    parts = []
    usage = {}
    with urllib.request.urlopen(req, timeout=timeout) as r:
        for raw in r:
            line = raw.decode("utf-8", errors="replace").strip()
            if not line.startswith("data: "):
                continue
            val = line[6:]
            if val == "[DONE]":
                break
            obj = json.loads(val)
            if obj.get("usage"):
                usage = obj["usage"]
            choices = obj.get("choices") or []
            if choices:
                delta = choices[0].get("delta") or {}
                txt = delta.get("content") or ""
                if txt:
                    if ttft is None:
                        ttft = time.perf_counter() - t0
                    parts.append(txt)
    wall = time.perf_counter() - t0
    ttft = ttft if ttft is not None else wall
    dec_s = max(1e-6, wall - ttft)
    full = "".join(parts)
    ctoks = int(usage.get("completion_tokens") or max(1, len(parts)))
    ptoks = int(usage.get("prompt_tokens") or 0)
    return {
        "text": full,
        "sha": hashlib.sha256(full.encode()).hexdigest()[:16],
        "wall_s": wall,
        "ttft_s": ttft,
        "decode_s": dec_s,
        "prompt_tokens": ptoks,
        "completion_tokens": ctoks,
        "decode_tps": ctoks / dec_s if ctoks > 1 else 0.0,
        "prefill_tps": ptoks / ttft if ptoks > 0 and ttft > 0 else 0.0,
    }


def start_server(
    *,
    src_path: str,
    extra_args: list[str],
    extra_env: dict[str, str],
    ctx: int = 262144,
    max_batch: int = 6,
    use_offload: bool = True,
    budget_gib: float = 7.25,
) -> subprocess.Popen:
    env = os.environ.copy()
    env.update({
        "PYTHONPATH": src_path,
        "ROCM_PATH": "/opt/rocm",
        "EXL3_RUNTIME_ROOT": "/home/cole/Projects/qwen4-exl3-performance-lab/.local/runtime-prod",
        "EXL3_MODEL_DIR": MODEL_DIR,
        "EXL3_QSA_COMPACT_RAW_K": "1",
        "EXL3_QSA_SHARED_SINGLE_SEQ": "1",
        "EXL3_ROCM_DECODE_MAX_BSZ": "16",
        "EXL3_ROCM_FUSED_SHMLP": "1",
        "EXL3_MOE_FUSED_ROWS": "2048",
        "EXL3_MOE_OFFLOAD": "1" if use_offload else "0",
        "EXL3_MOE_PREFILL_PREFETCH": "1",
        "EXL3_MOE_PREFILL_SDMA": "1",
        "EXL3_MOE_PREFILL_PREFETCH_WRAP": "1",
        "TRITON_CACHE_DIR": TRITON_DIR,
        # Default new toggles explicitly OFF unless enabled by config
        "EXL3_HIP_GRAPH_DECODE": "0",
        "EXL3_HYBRID_SPEC": "0",
        "EXL3_PROMPT_LOOKUP": "0",
        "EXL3_ADAPTIVE_PER_STREAM_DEPTH": "0",
        "EXL3_GDN_CKPT_COMPRESS": "off",
        "EXL3_QSA_GFX1201_TUNE": "0",
    })
    env.update(extra_env)

    cmd = [
        VENV_PY, "-s", "-B", "-u", "-m", "exl3_rdna4.server",
        "--model-dir", MODEL_DIR,
        "--port", "8081",
        "--ctx", str(ctx), "--kv", "2", "--mtp", "4",
        "--max-batch", str(max_batch), "--draft-max-rows", "16",
        "--sparse-head", "8192", "--chunk", "2048", "--shared-chunk", "1024",
        "--prefill-cooldown", "6",
        "--cpu-cache-mib", "0", "--state-mib", "2048",
        "--checkpoint-interval", "4096", "--gdn-single-fence",
        "--min-free-vram-mib", "0",
    ]
    if use_offload:
        cmd.extend([
            "--moe-offload-policy", "hybrid_pin_lru",
            "--moe-offload-budget-gib", str(budget_gib),
            "--moe-offload-shadow-state", SHADOW_PATH,
            "--moe-offload-pool-slots", "1536",
            "--moe-offload-per-layer-reserved", "31",
        ])
    cmd.extend(extra_args)

    log = open("/tmp/phase3_server.log", "wb")
    proc = subprocess.Popen(cmd, env=env, stdin=subprocess.DEVNULL, stdout=log, stderr=subprocess.STDOUT, start_new_session=True)
    for _ in range(90):
        time.sleep(1.5)
        try:
            h = http_get("/health", timeout=2.0)
            if h.get("status") == "ok":
                return proc
        except Exception:
            if proc.poll() is not None:
                tail = Path("/tmp/phase3_server.log").read_text(errors="replace")[-1200:]
                raise RuntimeError(f"Server exited rc={proc.returncode}:\n{tail}")
    proc.terminate()
    raise RuntimeError("Server health timeout")


def stop_server(proc: subprocess.Popen) -> None:
    proc.terminate()
    try:
        proc.wait(timeout=15)
    except subprocess.TimeoutExpired:
        proc.kill()
        proc.wait(timeout=5)
    time.sleep(2.5)


def make_filler_prompt(target_tokens: int, needle: str, tag: str) -> str:
    # ~16 tokens per sentence
    sent = f"Architecture log [{tag}]: deterministic paged KV block allocation and RDNA4 wave32 scheduling telemetry check. "
    n_rep = max(10, target_tokens // 18)
    half = n_rep // 2
    return (
        f"Archive {tag}:\n"
        + (sent * half)
        + f"\nCRITICAL_NEEDLE={needle}\n"
        + (sent * (n_rep - half))
        + "\nReply with ONLY the exact CRITICAL_NEEDLE value."
    )


CODING_REFACTOR = (
    "Refactor this Python class by adding `max_entries: int = 1024` and `evict_count: int = 0` "
    "while keeping all existing methods and docstrings verbatim:\n```python\n"
    "class PageCacheIndex:\n"
    "    \"\"\"Tracks page hashes and reference counts for prefix reuse.\"\"\"\n"
    "    def __init__(self, page_size: int = 256, enable_crc: bool = True):\n"
    "        self.page_size = page_size\n"
    "        self.enable_crc = enable_crc\n"
    "        self.entries = {}\n"
    "        self.hits = 0\n"
    "        self.misses = 0\n\n"
    "    def lookup(self, key: bytes):\n"
    "        if key in self.entries:\n"
    "            self.hits += 1\n"
    "            return self.entries[key]\n"
    "        self.misses += 1\n"
    "        return None\n\n"
    "    def insert(self, key: bytes, value):\n"
    "        self.entries[key] = value\n"
    "```\nReturn ONLY the refactored Python code."
)

PROSE_PROMPT = (
    "Describe the architectural tradeoffs between GDDR6 bandwidth, PCIe Gen5 SDMA engines, "
    "and sparse MoE expert caching on RDNA 4 GPUs in two crisp technical paragraphs."
)


def run_concurrent(messages_list: list[tuple[str, list[dict]]], max_tokens: int = 96) -> dict:
    t0 = time.perf_counter()
    results = []
    with ThreadPoolExecutor(max_workers=len(messages_list)) as ex:
        futs = [
            ex.submit(http_chat, msgs, max_tokens=max_tokens, agent_id=aid, stream=True)
            for aid, msgs in messages_list
        ]
        for f in as_completed(futs):
            results.append(f.result())
    wall = time.perf_counter() - t0
    tot_gen = sum(r["completion_tokens"] for r in results)
    min_ttft = min(r["ttft_s"] for r in results)
    max_ttft = max(r["ttft_s"] for r in results)
    dec_window = max(1e-6, wall - min_ttft)
    return {
        "streams": len(messages_list),
        "wall_s": round(wall, 3),
        "total_gen_tokens": tot_gen,
        "agg_decode_tps": round(tot_gen / dec_window, 1),
        "agg_wall_tps": round(tot_gen / wall, 1),
        "mean_ttft_s": round(sum(r["ttft_s"] for r in results) / len(results), 3),
        "max_ttft_s": round(max_ttft, 3),
    }


def benchmark_config(name: str, cfg: dict) -> dict:
    print(f"\n================ [{name}] ================", flush=True)
    proc = start_server(
        src_path=cfg["src"],
        extra_args=cfg.get("args", []),
        extra_env=cfg.get("env", {}),
        ctx=cfg.get("ctx", 262144),
        max_batch=cfg.get("max_batch", 6),
        use_offload=cfg.get("use_offload", True),
        budget_gib=cfg.get("budget_gib", 7.25),
    )
    try:
        # Warmup (primes Triton & HIP Graph buckets)
        for w in range(3):
            http_chat([{"role": "user", "content": CODING_REFACTOR}], max_tokens=32, agent_id=f"warm-{w}")

        # 1. Single-stream 4K coding decode (steady state)
        r_1s_code = http_chat([{"role": "user", "content": CODING_REFACTOR}], max_tokens=160, agent_id="bench-1s-code")
        r_1s_prose = http_chat([{"role": "user", "content": PROSE_PROMPT}], max_tokens=128, agent_id="bench-1s-prose")
        pwr_1s = read_gpu_power_w()

        # 2. Multi-stream 4K scaling (2, 4, 6 concurrent streams)
        multi = {}
        for n in (2, 4, 6):
            if n > cfg.get("max_batch", 6):
                continue
            batch_msgs = []
            for i in range(n):
                p = CODING_REFACTOR if (i % 2 == 0) else PROSE_PROMPT
                batch_msgs.append((f"ms-{n}-{i}", [{"role": "user", "content": f"[Stream {i}] " + p}]))
            multi[f"{n}s"] = run_concurrent(batch_msgs, max_tokens=96)
        pwr_ms = read_gpu_power_w()

        # 3. Context lengths + Needle + Context-switch restore (16K on all configs; 42K/64K/128K on full_sweep configs)
        ctx_results = {}
        ctx_list = [16384, 42000, 65536, 131072] if cfg.get("full_ctx_sweep") else [16384]
        for target_ctx in ctx_list:
            if target_ctx > cfg.get("ctx", 262144) - 2048:
                continue
            needle = f"KEY-{target_ctx}-{name[:6].upper()}-9070"
            prompt = make_filler_prompt(target_ctx - 256, needle, f"ctx{target_ctx}")
            # Cold prefill + needle
            rc = http_chat(
                [{"role": "system", "content": prompt}, {"role": "user", "content": "Acknowledge with OK."}],
                max_tokens=8,
                agent_id=f"ctx-{target_ctx}",
            )
            # Warm context-switch restore + needle check
            rw = http_chat(
                [{"role": "system", "content": prompt}, {"role": "user", "content": "What is the exact CRITICAL_NEEDLE? Output ONLY the value."}],
                max_tokens=24,
                agent_id=f"ctx-{target_ctx}",
            )
            ctx_results[f"{target_ctx // 1024}K"] = {
                "prompt_tokens": rc["prompt_tokens"],
                "prefill_s": round(rc["ttft_s"], 3),
                "prefill_tps": round(rc["prefill_tps"], 1),
                "warm_restore_ttft_s": round(rw["ttft_s"], 3),
                "needle_pass": needle in rw["text"],
                "needle_out": rw["text"].strip()[:48],
            }
            print(
                f"  ctx {target_ctx//1024:3d}K ({rc['prompt_tokens']} tok): prefill={rc['prefill_tps']:.1f} tok/s ({rc['ttft_s']:.2f}s) | "
                f"warm_ttft={rw['ttft_s']:.3f}s | needle={needle in rw['text']}",
                flush=True,
            )

        # 4. Telemetry & hardware snapshot
        telem = http_get("/v1/exl3/telemetry")
        health = http_get("/health")
        hw = read_vram_gtt_mib()
        mem = telem.get("memory") or {}
        mtp = telem.get("mtp") or {}
        moe = telem.get("moe_residency") or {}
        hg = telem.get("hip_graphs") or {}
        hs = telem.get("hybrid_spec") or {}
        gc = telem.get("gdn_compress") or {}

        row = {
            "config": name,
            "1s_coding_tps": round(r_1s_code["decode_tps"], 1),
            "1s_coding_ttft_s": round(r_1s_code["ttft_s"], 3),
            "1s_coding_sha": r_1s_code["sha"],
            "1s_prose_tps": round(r_1s_prose["decode_tps"], 1),
            "1s_prose_sha": r_1s_prose["sha"],
            "multi_stream": multi,
            "contexts": ctx_results,
            "mtp_accept_rate": mtp.get("acceptance_rate"),
            "mtp_accepted": mtp.get("accepted_draft_tokens"),
            "mtp_rejected": mtp.get("rejected_draft_tokens"),
            "hip_graphs": {
                "enabled": hg.get("enabled", False),
                "captures": hg.get("captures", 0),
                "replays": hg.get("replays", 0),
                "avg_replay_ms": hg.get("avg_replay_ms"),
                "fallback_reasons": hg.get("fallback_reasons"),
            },
            "hybrid_spec": {
                "enabled": hs.get("enabled", False),
                "rounds_total": hs.get("rounds_total", 0),
                "mtp_drafts_skipped": hs.get("mtp_drafts_skipped", 0),
                "lookup_row_overrides": hs.get("lookup_row_overrides", 0),
                "mode_counts": hs.get("mode_counts"),
                "lookup_accept_rate": (hs.get("arbiter") or {}).get("lookup_acceptance_rate"),
                "mtp_spec_accept_rate": (hs.get("arbiter") or {}).get("mtp_acceptance_rate"),
            },
            "gdn_compress": gc,
            "moe_decode_hit_rate": moe.get("decode_hit_rate"),
            "vram_free_mib": health.get("free_vram_mib"),
            "vram_used_mib": hw.get("vram_used_mib"),
            "gtt_used_mib": hw.get("gtt_used_mib"),
            "process_rss_mib": mem.get("process_rss_mib"),
            "gpu_power_1s_w": pwr_1s,
            "gpu_power_ms_w": pwr_ms,
        }
        print(
            f"  SUMMARY [{name}]: 1s_code={row['1s_coding_tps']} 1s_prose={row['1s_prose_tps']} | "
            f"2s={multi.get('2s',{}).get('agg_decode_tps')} 4s={multi.get('4s',{}).get('agg_decode_tps')} 6s={multi.get('6s',{}).get('agg_decode_tps')} | "
            f"graphs={row['hip_graphs']['captures']}/{row['hip_graphs']['replays']} | "
            f"hyb_skip={row['hybrid_spec']['mtp_drafts_skipped']} | "
            f"moe_hr={(row['moe_decode_hit_rate'] or 0)*100:.2f}% | free_vram={row['vram_free_mib']}MiB | pwr={pwr_ms}W",
            flush=True,
        )
        return row
    finally:
        stop_server(proc)


def main() -> int:
    configs = [
        ("1_prod_baseline", {"src": MAIN_SRC, "args": [], "env": {}, "full_ctx_sweep": True}),
        ("2_exp_baseline", {"src": EXP_SRC, "args": [], "env": {}, "full_ctx_sweep": False}),
        ("3_hip_graphs_only", {"src": EXP_SRC, "args": ["--hip-graphs"], "env": {"EXL3_HIP_GRAPH_DECODE": "1"}, "full_ctx_sweep": False}),
        ("4_hybrid_spec_only", {"src": EXP_SRC, "args": ["--prompt-lookup", "--adaptive-per-stream-spec"], "env": {}, "full_ctx_sweep": False}),
        ("5_hip_and_hybrid", {"src": EXP_SRC, "args": ["--hip-graphs", "--prompt-lookup", "--adaptive-per-stream-spec"], "env": {"EXL3_HIP_GRAPH_DECODE": "1"}, "full_ctx_sweep": False}),
        (
            "6_all_experimental",
            {
                "src": EXP_SRC,
                "args": ["--hip-graphs", "--prompt-lookup", "--adaptive-per-stream-spec", "--gdn-ckpt-compress", "int8_per_channel", "--qsa-gfx1201-tune"],
                "env": {"EXL3_HIP_GRAPH_DECODE": "1"},
                "full_ctx_sweep": True,
            },
        ),
        (
            "7_resident_hip_and_hybrid",
            {
                "src": EXP_SRC,
                "args": ["--hip-graphs", "--prompt-lookup", "--adaptive-per-stream-spec"],
                "env": {"EXL3_HIP_GRAPH_DECODE": "1"},
                "ctx": 32768,
                "max_batch": 4,
                "use_offload": False,
                "full_ctx_sweep": False,
            },
        ),
    ]

    all_rows = []
    for name, cfg in configs:
        all_rows.append(benchmark_config(name, cfg))
        OUT_PATH.write_text(json.dumps(all_rows, indent=2), encoding="utf-8")

    # Parity check against 1_prod_baseline
    base_code_sha = all_rows[0]["1s_coding_sha"]
    base_prose_sha = all_rows[0]["1s_prose_sha"]
    print("\n=== PHASE 3 EXACT GREEDY PARITY CHECK ===")
    for r in all_rows:
        print(
            f"  {r['config']:26s} | code_exact={r['1s_coding_sha']==base_code_sha} ({r['1s_coding_sha']}) | "
            f"prose_exact={r['1s_prose_sha']==base_prose_sha} ({r['1s_prose_sha']})"
        )
    print(f"\nSaved full JSON results to {OUT_PATH}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
