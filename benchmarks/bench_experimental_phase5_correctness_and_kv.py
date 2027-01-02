#!/usr/bin/env python3
"""Phase 5 Part A & B: Correctness Matrix (GDN/KV Precision) + Progressive RAM KV Sweep (2/4/6/8 GiB).

Part A — Correctness & Byte-Density Comparison on ACTUAL tokenizer-measured 30K contexts:
  1. uncompressed_gdn_q2  (--kv 2, --gdn-ckpt-compress off)
  2. int8_gdn_q2          (--kv 2, --gdn-ckpt-compress int8_per_channel)
  3. fp8_gdn_q2           (--kv 2, --gdn-ckpt-compress fp8_e4m3)
  4. uncompressed_gdn_q4  (--kv 4, --ctx 131072, --gdn-ckpt-compress off)
  Measures: exact bytes/KV token, exact bytes/GDN checkpoint, 30K coding-agent multi-turn
  retrieval accuracy, native tool-call accuracy (max_tokens=128, non-injection code metadata),
  and synthetic 24K repetitive needle retrieval.

Part B — Progressive Host RAM KV Sweep (2, 4, 6, 8 GiB --cpu-cache-mib):
  Measures exact CPUPageCache slot geometry, retained token capacity, physical RAM/swap/GTT,
  and real 30K-token VRAM->RAM eviction + async restore latency breakdown.
"""
from __future__ import annotations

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
EXP_SRC = "/home/cole/Projects/exl3-rdna4/.worktrees/experimental/src"
TRITON_DIR = "/home/cole/Projects/qwen4-exl3-performance-lab/.local/triton"
OUT_PATH = Path("/home/cole/.gemini/antigravity-cli/brain/6eeee5d8-a075-4140-b171-2ec9fe247ffa/scratch/phase5_correctness_kv_results.json")


def read_host_mem_mib() -> dict[str, float]:
    out: dict[str, float] = {}
    try:
        for line in Path("/proc/meminfo").read_text().splitlines():
            parts = line.split()
            if len(parts) >= 2:
                k = parts[0].rstrip(":")
                if k in ("MemAvailable", "SwapTotal", "SwapFree", "GPUReclaim"):
                    out[k] = round(int(parts[1]) / 1024.0, 1)
    except OSError:
        pass
    if "SwapTotal" in out and "SwapFree" in out and out["SwapTotal"] > 0:
        out["SwapUsedPct"] = round(100.0 * (out["SwapTotal"] - out["SwapFree"]) / out["SwapTotal"], 1)
    return out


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
    agent_id: str,
    max_tokens: int = 128,
    tools: list[dict] | None = None,
    timeout: float = 240.0,
) -> dict:
    payload: dict = {
        "model": "qwen4-35b-a3b-exl3",
        "messages": messages,
        "max_tokens": max_tokens,
        "temperature": 0.0,
        "stream": False,
        "chat_template_kwargs": {"enable_thinking": False},
    }
    if tools:
        payload["tools"] = tools
        payload["tool_choice"] = "auto"
    req = urllib.request.Request(
        f"{BASE}/v1/chat/completions",
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json", "X-Agent-Id": agent_id},
        method="POST",
    )
    t0 = time.perf_counter()
    with urllib.request.urlopen(req, timeout=timeout) as r:
        body = json.loads(r.read().decode("utf-8"))
    dt = time.perf_counter() - t0
    msg = body["choices"][0]["message"]
    usage = body.get("usage") or {}
    pt_det = usage.get("prompt_tokens_details") or {}
    return {
        "wall_s": round(dt, 4),
        "content": msg.get("content") or "",
        "tool_calls": msg.get("tool_calls") or [],
        "finish_reason": body["choices"][0].get("finish_reason"),
        "prompt_tokens": int(usage.get("prompt_tokens", 0)),
        "cached_tokens": int(pt_det.get("cached_tokens", 0)),
        "completion_tokens": int(usage.get("completion_tokens", 0)),
    }


def start_server(
    *,
    ctx: int = 262144,
    kv: int = 2,
    cpu_cache_mib: int = 2048,
    state_mib: int = 2048,
    gdn_compress: str = "off",
    checkpoint_interval: int = 65536,
    max_batch: int = 6,
) -> subprocess.Popen:
    env = os.environ.copy()
    env.update({
        "PYTHONPATH": EXP_SRC,
        "ROCM_PATH": "/opt/rocm",
        "EXL3_RUNTIME_ROOT": "/home/cole/Projects/qwen4-exl3-performance-lab/.local/runtime-prod",
        "EXL3_MODEL_DIR": MODEL_DIR,
        "EXL3_QSA_COMPACT_RAW_K": "1",
        "EXL3_QSA_SHARED_SINGLE_SEQ": "1",
        "EXL3_ROCM_DECODE_MAX_BSZ": "16",
        "EXL3_ROCM_FUSED_SHMLP": "1",
        "EXL3_MOE_FUSED_ROWS": "2048",
        "EXL3_MOE_OFFLOAD": "1",
        "EXL3_MOE_PREFILL_PREFETCH": "1",
        "EXL3_MOE_PREFILL_SDMA": "1",
        "EXL3_MOE_PREFILL_PREFETCH_WRAP": "1",
        "EXL3_HIP_GRAPH_DECODE": "1",
        "EXL3_SWARM_COMPACT_CKPTS": "1",
        "EXL3_SWARM_ASYNC_RESTORE": "1",
        "TRITON_CACHE_DIR": TRITON_DIR,
    })
    cmd = [
        VENV_PY, "-s", "-B", "-u", "-m", "exl3_rdna4.server",
        "--model-dir", MODEL_DIR,
        "--port", "8081",
        "--ctx", str(ctx), "--kv", str(kv), "--mtp", "4",
        "--max-batch", str(max_batch), "--draft-max-rows", "16",
        "--sparse-head", "8192", "--chunk", "2048", "--shared-chunk", "1024",
        "--prefill-cooldown", "6",
        "--cpu-cache-mib", str(cpu_cache_mib), "--state-mib", str(state_mib),
        "--checkpoint-interval", str(checkpoint_interval), "--gdn-single-fence",
        "--gdn-ckpt-compress", gdn_compress,
        "--prompt-lookup", "--adaptive-per-stream-spec",
        "--hip-graphs",
        "--max-agent-slots", "96",
        "--agent-idle-ttl", "900",
        "--moe-offload-policy", "hybrid_pin_lru",
        "--moe-offload-budget-gib", "7.25",
        "--moe-offload-shadow-state", SHADOW_PATH,
        "--moe-offload-pool-slots", "1536",
        "--moe-offload-per-layer-reserved", "31",
        "--min-free-vram-mib", "0",
    ]
    with open("/tmp/phase5_corr_server.log", "wb") as log:
        proc = subprocess.Popen(cmd, env=env, stdin=subprocess.DEVNULL, stdout=log, stderr=subprocess.STDOUT, start_new_session=True)
    for _ in range(90):
        time.sleep(1.5)
        try:
            h = http_get("/health", timeout=2.0)
            if h.get("status") == "ok":
                return proc
        except Exception:
            if proc.poll() is not None:
                tail = Path("/tmp/phase5_corr_server.log").read_text(errors="replace")[-1200:]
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


TOOL_DEF = [
    {
        "type": "function",
        "function": {
            "name": "record_service_audit",
            "description": "Record a service module metadata audit result (module name, issue_id, service_port).",
            "parameters": {
                "type": "object",
                "properties": {
                    "module": {"type": "string"},
                    "issue_id": {"type": "string"},
                    "service_port": {"type": "integer"},
                },
                "required": ["module", "issue_id", "service_port"],
            },
        },
    }
]


def build_realistic_30k_codebase(agent_idx: int, n_blocks: int = 396) -> tuple[str, str, str, int]:
    """Build a unique ~30,000-token Python microservice codebase with real config constants."""
    module = f"payment_shard_{agent_idx:03d}.py"
    issue_id = f"ENG-{4100 + agent_idx * 17}-S{agent_idx:03d}"
    port = 7100 + agent_idx
    half = n_blocks // 2
    parts = [
        f'"""Microservice module {module} — shard {agent_idx:03d}."""\n'
        f"from dataclasses import dataclass\n\n"
    ]
    for b in range(n_blocks):
        if b == half:
            parts.append(
                f"\n@dataclass(frozen=True)\n"
                f"class ServiceAuditConfig_{agent_idx:03d}:\n"
                f'    module_name: str = "{module}"\n'
                f'    tracked_issue_id: str = "{issue_id}"\n'
                f"    service_port: int = {port}\n"
                f"    max_retries: int = {(agent_idx % 5) + 2}\n\n"
            )
        parts.append(
            f"# Worker {agent_idx:03d} handler unit {b:03d} (partition={(agent_idx * 19 + b) % 131})\n"
            f"def process_shard_{agent_idx:03d}_op_{b:03d}(ctx, payload_len: int, epoch: int) -> int:\n"
            f"    if epoch < ctx.min_epoch or payload_len <= 0:\n"
            f"        return ctx.fallback_code + {(agent_idx + b) % 23}\n"
            f"    ctx.processed_bytes += payload_len\n"
            f"    return (ctx.processed_bytes ^ {b * 7 + agent_idx}) & 0xFFFF\n\n"
        )
    return "".join(parts), module, issue_id, port


def build_synthetic_24k_needle(needle: str) -> str:
    sent = "Architecture log [ctx16384]: deterministic paged KV block allocation and RDNA4 wave32 scheduling telemetry check. "
    n_rep = 1280
    half = n_rep // 2
    return (
        "Archive ctx16384:\n"
        + (sent * half)
        + f"\nCRITICAL_NEEDLE={needle}\n"
        + (sent * (n_rep - half))
        + "\nReply with ONLY the exact CRITICAL_NEEDLE value."
    )


def run_correctness_config(name: str, *, ctx: int, kv: int, gdn_compress: str) -> dict:
    print(f"\n================ PART A CORRECTNESS: {name} (kv=Q{kv}, gdn={gdn_compress}) ================", flush=True)
    proc = start_server(ctx=ctx, kv=kv, cpu_cache_mib=2048, state_mib=2048, gdn_compress=gdn_compress)
    try:
        # 1. Realistic 30K coding agents (4 agents, 2 turns each: Turn 1 = populate + tool call; Turn 2 = warm multi-turn retrieval)
        n_agents = 4
        tool_passes = 0
        retrieval_passes = 0
        prompt_toks = []
        cached_toks_t2 = []
        t2_walls = []
        agents_turn1 = []

        for i in range(n_agents):
            code, mod, issue, port = build_realistic_30k_codebase(i, n_blocks=388)
            aid = f"corr-{name}-{i}"
            msgs1 = [
                {"role": "system", "content": f"You are a code auditing assistant. Use the provided tools when asked.\n\n{code}"},
                {"role": "user", "content": f"Inspect ServiceAuditConfig_{i:03d} in {mod} and call record_service_audit with module, issue_id, and service_port."},
            ]
            r1 = http_chat(msgs1, agent_id=aid, max_tokens=128, tools=TOOL_DEF)
            prompt_toks.append(r1["prompt_tokens"])
            ok_tool = False
            if r1["tool_calls"]:
                tc = r1["tool_calls"][0]
                if tc["function"]["name"] == "record_service_audit":
                    try:
                        args = json.loads(tc["function"]["arguments"])
                        ok_tool = (args.get("module") == mod and args.get("issue_id") == issue and int(args.get("service_port", -1)) == port)
                    except Exception:
                        pass
            if ok_tool:
                tool_passes += 1
            # Build exact Turn-2 continuation appending assistant reply + follow-up user turn
            asst_msg: dict = {"role": "assistant", "content": r1["content"] or None}
            if r1["tool_calls"]:
                asst_msg["tool_calls"] = r1["tool_calls"]
            agents_turn1.append((aid, msgs1, asst_msg, mod, issue, port))

        # Turn 2: reverse order warm multi-turn restoration & exact constant retrieval
        for aid, msgs1, asst_msg, mod, issue, port in reversed(agents_turn1):
            msgs2 = list(msgs1) + [asst_msg]
            if asst_msg.get("tool_calls"):
                msgs2.append({
                    "role": "tool",
                    "tool_call_id": asst_msg["tool_calls"][0]["id"],
                    "content": json.dumps({"status": "recorded"}),
                })
            msgs2.append({
                "role": "user",
                "content": f"Confirm the exact tracked_issue_id and service_port for {mod} in one line: ISSUE=<id> PORT=<port>.",
            })
            r2 = http_chat(msgs2, agent_id=aid, max_tokens=48, tools=TOOL_DEF)
            cached_toks_t2.append(r2["cached_tokens"])
            t2_walls.append(r2["wall_s"])
            if issue in r2["content"] and str(port) in r2["content"]:
                retrieval_passes += 1

        # 2. Synthetic 24K repetitive needle check (the exact test that missed once under int8_per_channel!)
        needle = f"KEY-24K-{name.upper()}-9070"
        syn_prompt = build_synthetic_24k_needle(needle)
        s1 = http_chat(
            [{"role": "system", "content": syn_prompt}, {"role": "user", "content": "Acknowledge with OK."}],
            agent_id=f"syn-{name}",
            max_tokens=8,
        )
        s2 = http_chat(
            [
                {"role": "system", "content": syn_prompt},
                {"role": "user", "content": "Acknowledge with OK."},
                {"role": "assistant", "content": s1["content"] or "OK"},
                {"role": "user", "content": "What is the exact CRITICAL_NEEDLE? Output ONLY the value."},
            ],
            agent_id=f"syn-{name}",
            max_tokens=32,
        )
        syn_pass = needle in s2["content"]

        telem = http_get("/v1/exl3/telemetry")
        cap_hw = (telem.get("capacity") or {}).get("hardware") or {}
        sr = telem.get("swarm_restore") or {}
        gdn = telem.get("gdn_compress") or {}

        res = {
            "config": name,
            "kv_bits": kv,
            "gdn_compress": gdn_compress,
            "mean_prompt_tokens": round(sum(prompt_toks) / len(prompt_toks), 1),
            "mean_t2_cached_tokens": round(sum(cached_toks_t2) / len(cached_toks_t2), 1),
            "mean_t2_wall_s": round(sum(t2_walls) / len(t2_walls), 3),
            "tool_calls_passed": f"{tool_passes}/{n_agents}",
            "tool_calls_pct": round(100.0 * tool_passes / n_agents, 1),
            "coding_30k_retrieval": f"{retrieval_passes}/{n_agents}",
            "coding_30k_pct": round(100.0 * retrieval_passes / n_agents, 1),
            "synthetic_24k_needle_pass": syn_pass,
            "synthetic_24k_cached_tokens": s2["cached_tokens"],
            "synthetic_24k_out": s2["content"].strip()[:64],
            "vram_kv_bytes_per_token": cap_hw.get("vram_kv_bytes_per_token"),
            "host_kv_bytes_per_token": cap_hw.get("host_kv_bytes_per_token"),
            "gdn_state_bytes_per_agent": cap_hw.get("gdn_state_bytes_per_agent"),
            "gdn_compression_ratio": gdn.get("compression_ratio"),
            "active_checkpoints": (sr.get("retained") or {}).get("recurrent_checkpoints_active"),
            "checkpoints_superseded": sr.get("checkpoints_superseded_total"),
            "vram_free_mib": read_vram_gtt_mib().get("vram_free_mib"),
            "process_rss_mib": cap_hw.get("process_rss_mib"),
        }
        print(
            f"  [{name}] tok={res['mean_prompt_tokens']:.0f} | t2_cached={res['mean_t2_cached_tokens']:.0f} ({res['mean_t2_wall_s']:.3f}s) | "
            f"tool={res['tool_calls_passed']} | 30K_ret={res['coding_30k_retrieval']} | syn24K={syn_pass} | "
            f"kv_bpt={res['host_kv_bytes_per_token']} | gdn_mib={(res['gdn_state_bytes_per_agent'] or 0)/(1024**2):.2f}",
            flush=True,
        )
        return res
    finally:
        stop_server(proc)


def run_ram_kv_sweep_point(ram_gib: int) -> dict:
    ram_mib = ram_gib * 1024
    print(f"\n================ PART B RAM KV SWEEP: {ram_gib} GiB ({ram_mib} MiB) ================", flush=True)
    hm_pre = read_host_mem_mib()
    if hm_pre.get("MemAvailable", 99999.0) < ram_mib + 4096.0:
        return {"ram_gib": ram_gib, "skipped": True, "reason": f"insufficient_mem_available:{hm_pre}"}

    proc = start_server(ctx=262144, kv=2, cpu_cache_mib=ram_mib, state_mib=2048, gdn_compress="off")
    try:
        # Populate 10 x 30K agents (300K > 262K VRAM) to force real VRAM -> RAM KV eviction,
        # then restore agent #0 (guaranteed evicted to RAM!) and measure exact RAM restore latency!
        agents = []
        for i in range(10):
            code, mod, issue, port = build_realistic_30k_codebase(100 + i, n_blocks=388)
            aid = f"ram{ram_gib}g-agent-{i}"
            msgs = [
                {"role": "system", "content": code},
                {"role": "user", "content": "Acknowledge with OK."},
            ]
            r = http_chat(msgs, agent_id=aid, max_tokens=8)
            agents.append((aid, msgs, r["content"] or "OK", mod, issue, port, r["prompt_tokens"]))

        telem_mid = http_get("/v1/exl3/telemetry")
        sr_mid = telem_mid.get("swarm_restore") or {}
        ret_mid = sr_mid.get("retained") or {}

        # Restore agent 0 and agent 1 (oldest -> evicted from 262K VRAM into CPUPageCache!)
        restore_samples = []
        for aid, msgs, reply, mod, issue, port, ptok in agents[:2]:
            msgs2 = list(msgs) + [
                {"role": "assistant", "content": reply},
                {"role": "user", "content": f"What is tracked_issue_id in {mod}? Output ONLY the ID."},
            ]
            r2 = http_chat(msgs2, agent_id=aid, max_tokens=24)
            restore_samples.append({
                "agent": aid,
                "prompt_tokens": r2["prompt_tokens"],
                "cached_tokens": r2["cached_tokens"],
                "wall_s": r2["wall_s"],
                "hit": issue in r2["content"],
            })

        telem = http_get("/v1/exl3/telemetry")
        cap = telem.get("capacity") or {}
        hw = cap.get("hardware") or {}
        sr = telem.get("swarm_restore") or {}
        ret = sr.get("retained") or {}
        cr = telem.get("context_restore") or {}
        hm_post = read_host_mem_mib()
        gpu_hw = read_vram_gtt_mib()

        res = {
            "ram_gib": ram_gib,
            "cpu_cache_mib": ram_mib,
            "ram_capacity_pages": ret.get("ram_capacity_pages"),
            "ram_capacity_tokens": ret.get("ram_capacity_tokens"),
            "ram_slot_bytes": ret.get("ram_slot_bytes"),
            "total_kv_capacity_tokens": 262144 + int(ret.get("ram_capacity_tokens") or 0),
            "vram_retained_tokens_mid": ret_mid.get("vram_retained_tokens"),
            "ram_retained_tokens_mid": ret_mid.get("ram_retained_tokens"),
            "total_retained_unique_tokens_mid": ret_mid.get("total_retained_unique_tokens"),
            "active_checkpoints": ret.get("recurrent_checkpoints_active"),
            "checkpoints_superseded": sr.get("checkpoints_superseded_total"),
            "async_restore_batches": sr.get("async_restore_batches_total"),
            "async_restore_pages": sr.get("async_restore_pages_total"),
            "async_restore_dma_ms_mean": sr.get("async_restore_dma_ms_mean"),
            "ram_restore_count": cr.get("ram_restore_count"),
            "kv_ram_restore_ms_mean": cr.get("kv_ram_restore_ms_mean"),
            "gdn_unstash_ms_mean": cr.get("gdn_unstash_ms_mean"),
            "restore_samples": restore_samples,
            "process_rss_mib": hw.get("process_rss_mib"),
            "process_swap_mib": hw.get("process_swap_mib"),
            "vram_free_mib": gpu_hw.get("vram_free_mib"),
            "gtt_used_mib": gpu_hw.get("gtt_used_mib"),
            "host_mem_post": hm_post,
        }
        print(
            f"  [{ram_gib} GiB RAM KV] cap_tok={res['total_kv_capacity_tokens']:,} | retained={res['total_retained_unique_tokens_mid']:,} | "
            f"ram_restores={res['ram_restore_count']} (async_pages={res['async_restore_pages']}, dma_ms={res['async_restore_dma_ms_mean']}) | "
            f"s0={restore_samples[0]['cached_tokens']}/{restore_samples[0]['prompt_tokens']} ({restore_samples[0]['wall_s']:.3f}s, hit={restore_samples[0]['hit']}) | "
            f"rss={res['process_rss_mib']}MiB swap={res['process_swap_mib']}MiB avail={hm_post.get('MemAvailable')}MiB",
            flush=True,
        )
        return res
    finally:
        stop_server(proc)


def main() -> int:
    out: dict = {"part_a_correctness": [], "part_b_ram_kv_sweep": []}
    for name, ctx, kv, gdn in (
        ("uncompressed_gdn_q2", 262144, 2, "off"),
        ("int8_gdn_q2", 262144, 2, "int8_per_channel"),
        ("fp8_gdn_q2", 262144, 2, "fp8_e4m3"),
        ("uncompressed_gdn_q4", 131072, 4, "off"),
    ):
        out["part_a_correctness"].append(run_correctness_config(name, ctx=ctx, kv=kv, gdn_compress=gdn))
        OUT_PATH.write_text(json.dumps(out, indent=2), encoding="utf-8")

    for ram_gib in (2, 4, 6, 8):
        out["part_b_ram_kv_sweep"].append(run_ram_kv_sweep_point(ram_gib))
        OUT_PATH.write_text(json.dumps(out, indent=2), encoding="utf-8")

    print(f"\n=== PHASE 5 PART A & B COMPLETE -> {OUT_PATH} ===", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
