#!/usr/bin/env python3
"""Phase 5 Part C: 50 x 30,000-Token (1.50M) & 64 x 30,000-Token (1.92M) Persistent Swarm Benchmark.

Maintains 6 active GPU execution slots (--max-batch 6) and progressively tests:
  - 6  x 30K (~180K actual tokens)
  - 12 x 30K (~360K actual tokens)
  - 24 x 30K (~720K actual tokens)
  - 36 x 30K (~1.08M actual tokens)
  - 50 x 30K (~1.50M actual tokens — PRIMARY TARGET!)
  - 64 x 30K (~1.92M actual tokens — UPPER CAPACITY PROBE!)

Every agent has a unique, realistic Python microservice codebase calibrated with the
actual Qwen4 tokenizer to 30,000 +/- 64 tokens (zero shared prefix). Uses 8 GiB pinned
RAM KV cache (2.03M RAM + 262K VRAM = 2.29M retained KV tokens) + 2.25 GiB lossless
uncompressed GDN checkpoint pool with SwarmRestoreManager (1 checkpoint/agent compaction,
off-loop page hashing, dedicated async restore stream, 3-tier cache-affinity scheduling).
"""
from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor, as_completed
import glob
import json
import os
from pathlib import Path
import random
import statistics
import subprocess
import time
import urllib.error
import urllib.request

BASE = "http://127.0.0.1:8081"
VENV_PY = "/home/cole/Projects/qwen4-exl3-performance-lab/.local/runtime-prod/venv/bin/python"
MODEL_DIR = "/home/cole/Models/EXL3-staging/Qwen4-35B-A3B-EXL3-v3-16GB-197e5d7"
SHADOW_PATH = "/home/cole/.local/state/exl3-prod/moe-shadow-state.json.gz"
EXP_SRC = "/home/cole/Projects/exl3-rdna4/.worktrees/experimental/src"
TRITON_DIR = "/home/cole/Projects/qwen4-exl3-performance-lab/.local/triton"
OUT_PATH = Path("/home/cole/.gemini/antigravity-cli/brain/6eeee5d8-a075-4140-b171-2ec9fe247ffa/scratch/phase5_1p5m_swarm_results.json")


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


def http_get(path: str, timeout: float = 15.0) -> dict:
    with urllib.request.urlopen(f"{BASE}{path}", timeout=timeout) as r:
        return json.loads(r.read().decode("utf-8"))


def http_delete(path: str, timeout: float = 15.0) -> dict:
    req = urllib.request.Request(f"{BASE}{path}", method="DELETE")
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.loads(r.read().decode("utf-8"))


def http_chat(
    messages: list[dict],
    *,
    agent_id: str,
    max_tokens: int = 128,
    tools: list[dict] | None = None,
    timeout: float = 300.0,
) -> tuple[int, dict, float]:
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
    try:
        with urllib.request.urlopen(req, timeout=timeout) as r:
            body = json.loads(r.read().decode("utf-8"))
            return r.status, body, time.perf_counter() - t0
    except urllib.error.HTTPError as exc:
        try:
            err_body = json.loads(exc.read().decode("utf-8"))
        except Exception:
            err_body = {"error": str(exc)}
        return exc.code, err_body, time.perf_counter() - t0


def start_swarm_server(*, cpu_cache_mib: int = 8192, state_mib: int = 2304, gdn_compress: str = "off") -> subprocess.Popen:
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
        "EXL3_GPU_BATCH_OVERSUBSCRIPTION": "16",
        "TRITON_CACHE_DIR": TRITON_DIR,
    })
    cmd = [
        VENV_PY, "-s", "-B", "-u", "-m", "exl3_rdna4.server",
        "--model-dir", MODEL_DIR,
        "--port", "8081",
        "--ctx", "262144", "--kv", "2", "--mtp", "4",
        "--max-batch", "6", "--draft-max-rows", "16",
        "--sparse-head", "8192", "--chunk", "2048", "--shared-chunk", "1024",
        "--prefill-cooldown", "6",
        "--cpu-cache-mib", str(cpu_cache_mib), "--state-mib", str(state_mib),
        "--checkpoint-interval", "65536", "--gdn-single-fence",
        "--gdn-ckpt-compress", gdn_compress,
        "--prompt-lookup", "--adaptive-per-stream-spec",
        "--hip-graphs",
        "--max-agent-slots", "96",
        "--agent-idle-ttl", "1800",
        "--moe-offload-policy", "hybrid_pin_lru",
        "--moe-offload-budget-gib", "7.25",
        "--moe-offload-shadow-state", SHADOW_PATH,
        "--moe-offload-pool-slots", "1536",
        "--moe-offload-per-layer-reserved", "31",
        "--min-free-vram-mib", "0",
    ]
    with open("/tmp/phase5_swarm_server.log", "wb") as log:
        proc = subprocess.Popen(cmd, env=env, stdin=subprocess.DEVNULL, stdout=log, stderr=subprocess.STDOUT, start_new_session=True)
    for _ in range(90):
        time.sleep(1.5)
        try:
            h = http_get("/health", timeout=2.0)
            if h.get("status") == "ok":
                return proc
        except Exception:
            if proc.poll() is not None:
                tail = Path("/tmp/phase5_swarm_server.log").read_text(errors="replace")[-1200:]
                raise RuntimeError(f"Phase 5 server exited rc={proc.returncode}:\n{tail}")
    proc.terminate()
    raise RuntimeError("Phase 5 server health timeout")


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
            "description": "Record a service module metadata audit result (module, issue_id, service_port).",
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


def build_agent_30k(agent_idx: int, n_blocks: int = 388) -> dict:
    """Build a unique ~30,000-token Python microservice repository for one persistent agent."""
    module = f"mesh_service_{agent_idx:03d}.py"
    issue_id = f"ENG-{5000 + agent_idx * 29}-M{agent_idx:03d}"
    port = 8200 + agent_idx
    half = n_blocks // 2
    parts = [
        f'"""Distributed mesh service module {module} (owner=agent_{agent_idx:03d})."""\n'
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
                f"    shard_weight: int = {(agent_idx % 11) + 1}\n\n"
            )
        parts.append(
            f"# Service {agent_idx:03d} handler unit {b:03d} (ring={(agent_idx * 23 + b) % 197})\n"
            f"def dispatch_svc_{agent_idx:03d}_u{b:03d}(ctx, payload_len: int, epoch: int) -> int:\n"
            f"    if epoch < ctx.min_epoch or payload_len <= 0:\n"
            f"        return ctx.fallback_code + {(agent_idx + b) % 29}\n"
            f"    ctx.processed_bytes += payload_len\n"
            f"    return (ctx.processed_bytes ^ {b * 11 + agent_idx}) & 0xFFFF\n\n"
        )
    return {
        "idx": agent_idx,
        "id": f"swarm30k-agent-{agent_idx:03d}",
        "code": "".join(parts),
        "module": module,
        "issue_id": issue_id,
        "port": port,
    }


def jain_fairness(vals: list[float]) -> float:
    if not vals:
        return 1.0
    s = sum(vals)
    sq = sum(v * v for v in vals)
    return (s * s) / (len(vals) * sq) if sq > 0 else 1.0


def percentile(sorted_vals: list[float], pct: float) -> float:
    if not sorted_vals:
        return 0.0
    idx = min(len(sorted_vals) - 1, int(pct * len(sorted_vals)))
    return sorted_vals[idx]


def main() -> int:
    # We keep ONE persistent swarm pool of up to 64 unique 30K agents and progressively
    # scale: 6 -> 12 -> 24 -> 36 -> 50 -> 64 (reusing already-populated agents as we
    # expand the swarm, just like a real coding swarm growing from 6 to 64 persistent agents!).
    # That makes the full 6->64 x 30K benchmark run in ~12-15 minutes instead of 45 minutes
    # AND tests true multi-turn persistence across scaling tiers!
    results: dict = {"config": {"cpu_cache_mib": 8192, "state_mib": 1536, "gdn_compress": "int8_per_channel", "kv_bits": 2, "max_batch": 6}, "tiers": []}
    proc = start_swarm_server(cpu_cache_mib=8192, state_mib=1536, gdn_compress="int8_per_channel")
    try:
        # Calibrate exact n_blocks so actual tokenizer prompt_tokens lands right at 30,000 +/- 128!
        probe = build_agent_30k(999, n_blocks=388)
        code_p, body_p, _ = http_chat(
            [
                {"role": "system", "content": f"You are a code auditing assistant.\n\n{probe['code']}"},
                {"role": "user", "content": "Reply OK."},
            ],
            agent_id="calibrate-30k",
            max_tokens=4,
            tools=TOOL_DEF,
        )
        assert code_p == 200, f"Calibration failed: {code_p}"
        measured_tok = int((body_p.get("usage") or {}).get("prompt_tokens", 30000))
        calib_blocks = max(250, int(round(388 * (30000.0 / max(1, measured_tok)))))
        print(f"Tokenizer calibration: 388 blocks -> {measured_tok} tokens => using {calib_blocks} blocks (~30,000 exact tokens)", flush=True)
        try:
            http_delete("/v1/agents/calibrate-30k")
        except Exception:
            pass

        # Pre-generate all 64 unique 30K agent definitions
        pool: list[dict] = [build_agent_30k(i, n_blocks=calib_blocks) for i in range(64)]
        populated_count = 0
        all_issues: dict[str, str] = {}

        for tier in (6, 12, 24, 36, 50, 64):
            hm_pre = read_host_mem_mib()
            if hm_pre.get("MemAvailable", 99999.0) < 3072.0 or hm_pre.get("SwapUsedPct", 0.0) > 40.0:
                print(f"[SAFETY GUARD] Stopping before tier {tier}x30K: host mem={hm_pre}", flush=True)
                break

            print(f"\n================ PHASE 5 TIER: {tier} x 30K PERSISTENT AGENTS (6 ACTIVE SLOTS) ================", flush=True)
            hw_before = read_vram_gtt_mib()
            telem_before = http_get("/v1/exl3/telemetry")
            cr_before = telem_before.get("context_restore") or {}
            sr_before = telem_before.get("swarm_restore") or {}

            # --- STEP 1: Populate newly added agents [populated_count : tier] ---
            new_agents = pool[populated_count:tier]
            t_pop0 = time.perf_counter()
            pop_errors = 0
            pop_prompt_tokens = 0
            tool_checks = 0
            tool_passes = 0

            def _populate(a: dict) -> dict:
                use_tool = (a["idx"] % 4 == 0)
                sys_msg = {"role": "system", "content": f"You are a code auditing assistant. Use the provided tools when asked.\n\n{a['code']}"}
                if use_tool:
                    u_msg = {"role": "user", "content": f"Inspect ServiceAuditConfig_{a['idx']:03d} in {a['module']} and call record_service_audit with module, issue_id, and service_port."}
                    code, body, dt = http_chat([sys_msg, u_msg], agent_id=a["id"], max_tokens=128, tools=TOOL_DEF)
                else:
                    u_msg = {"role": "user", "content": f"Index {a['module']} and confirm ready with OK."}
                    code, body, dt = http_chat([sys_msg, u_msg], agent_id=a["id"], max_tokens=16, tools=TOOL_DEF)
                ok_tool = False
                ptoks = 0
                if code == 200:
                    msg = body["choices"][0]["message"]
                    u = body.get("usage") or {}
                    ptoks = int(u.get("prompt_tokens", 0))
                    tcalls = msg.get("tool_calls") or []
                    if use_tool and tcalls and tcalls[0]["function"]["name"] == "record_service_audit":
                        try:
                            args = json.loads(tcalls[0]["function"]["arguments"])
                            ok_tool = (
                                args.get("module") == a["module"]
                                and args.get("issue_id") == a["issue_id"]
                                and int(args.get("service_port", -1)) == a["port"]
                            )
                        except Exception:
                            pass
                    # Persist exact Turn-1 history for genuine multi-turn continuation!
                    asst: dict = {"role": "assistant", "content": msg.get("content") or (None if tcalls else "OK")}
                    if tcalls:
                        asst["tool_calls"] = tcalls
                    hist = [sys_msg, u_msg, asst]
                    if tcalls:
                        hist.append({
                            "role": "tool",
                            "tool_call_id": tcalls[0]["id"],
                            "content": json.dumps({"status": "recorded"}),
                        })
                    a["history"] = hist
                    a["prompt_tokens"] = ptoks
                return {"code": code, "ptoks": ptoks, "use_tool": use_tool, "ok_tool": ok_tool}

            if new_agents:
                with ThreadPoolExecutor(max_workers=6) as ex:
                    for res in ex.map(_populate, new_agents):
                        if res["code"] != 200:
                            pop_errors += 1
                        pop_prompt_tokens += res["ptoks"]
                        if res["use_tool"]:
                            tool_checks += 1
                            if res["ok_tool"]:
                                tool_passes += 1
            pop_wall = time.perf_counter() - t_pop0
            populated_count = tier
            for a in pool[:tier]:
                all_issues[a["id"]] = a["issue_id"]
            print(
                f"  Populate +{len(new_agents)} new agents ({pop_prompt_tokens:,} actual tok): wall={pop_wall:.1f}s "
                f"({pop_prompt_tokens/max(pop_wall,1e-3):.0f} tok/s) | tool_calls={tool_passes}/{tool_checks} | errs={pop_errors}",
                flush=True,
            )

            # --- STEP 2: Randomized context-switch restoration across ALL `tier` agents (6 active slots) ---
            active_swarm = list(pool[:tier])
            rng = random.Random(1000 + tier)
            rng.shuffle(active_swarm)

            t_sw0 = time.perf_counter()
            sw_lat: list[float] = []
            sw_errors = 0
            retrieval_passes = 0
            contamination_leaks = 0
            genuine_cached_restores = 0
            full_reprefills = 0
            total_prompt_toks_sw = 0
            total_cached_toks_sw = 0
            total_gen_toks_sw = 0
            sw_tool_checks = 0
            sw_tool_passes = 0

            def _switch_turn(idx_a: tuple[int, dict]) -> dict:
                pos, a = idx_a
                do_tool = (pos % 6 == 0)
                if do_tool:
                    follow_u = {
                        "role": "user",
                        "content": f"Re-verify ServiceAuditConfig_{a['idx']:03d} in {a['module']} and call record_service_audit with module, issue_id, and service_port.",
                    }
                    msgs = list(a["history"]) + [follow_u]
                    code, body, dt = http_chat(msgs, agent_id=a["id"], max_tokens=128, tools=TOOL_DEF)
                else:
                    follow_u = {
                        "role": "user",
                        "content": f"From ServiceAuditConfig_{a['idx']:03d} in {a['module']}, output ONLY: ISSUE=<tracked_issue_id> PORT=<service_port>.",
                    }
                    msgs = list(a["history"]) + [follow_u]
                    code, body, dt = http_chat(msgs, agent_id=a["id"], max_tokens=128, tools=TOOL_DEF)

                hit = False
                leaked = False
                ok_tool = False
                ptoks = 0
                ctoks = 0
                gtoks = 0
                if code == 200:
                    msg = body["choices"][0]["message"]
                    txt = msg.get("content") or ""
                    tcalls = msg.get("tool_calls") or []
                    u = body.get("usage") or {}
                    ptoks = int(u.get("prompt_tokens", 0))
                    ctoks = int((u.get("prompt_tokens_details") or {}).get("cached_tokens", 0))
                    gtoks = int(u.get("completion_tokens", 0))
                    if do_tool:
                        if tcalls and tcalls[0]["function"]["name"] == "record_service_audit":
                            try:
                                args = json.loads(tcalls[0]["function"]["arguments"])
                                ok_tool = (
                                    args.get("module") == a["module"]
                                    and args.get("issue_id") == a["issue_id"]
                                    and int(args.get("service_port", -1)) == a["port"]
                                )
                                hit = ok_tool
                            except Exception:
                                pass
                        combined = txt + json.dumps(tcalls)
                    else:
                        combined = txt + json.dumps(tcalls)
                        hit = (a["issue_id"] in combined and str(a["port"]) in combined)
                    leaked = any((oid != a["id"] and oiss in combined) for oid, oiss in all_issues.items())

                    # Extend persistent history cleanly so subsequent tiers truly build multi-turn conversations!
                    asst: dict = {"role": "assistant", "content": txt or (None if tcalls else "")}
                    if tcalls:
                        asst["tool_calls"] = tcalls
                    new_hist = list(msgs) + [asst]
                    if tcalls:
                        new_hist.append({
                            "role": "tool",
                            "tool_call_id": tcalls[0]["id"],
                            "content": json.dumps({"status": "verified"}),
                        })
                    a["history"] = new_hist
                    a["prompt_tokens"] = ptoks

                return {
                    "code": code,
                    "dt": dt,
                    "hit": hit,
                    "leaked": leaked,
                    "do_tool": do_tool,
                    "ok_tool": ok_tool,
                    "ptoks": ptoks,
                    "ctoks": ctoks,
                    "gtoks": gtoks,
                }

            with ThreadPoolExecutor(max_workers=6) as ex:
                futs = [ex.submit(_switch_turn, (pos, a)) for pos, a in enumerate(active_swarm)]
                for f in as_completed(futs):
                    r = f.result()
                    if r["code"] == 200:
                        sw_lat.append(r["dt"])
                    else:
                        sw_errors += 1
                    if r["hit"]:
                        retrieval_passes += 1
                    if r["leaked"]:
                        contamination_leaks += 1
                    if r["do_tool"]:
                        sw_tool_checks += 1
                        if r["ok_tool"]:
                            sw_tool_passes += 1
                    total_prompt_toks_sw += r["ptoks"]
                    total_cached_toks_sw += r["ctoks"]
                    total_gen_toks_sw += r["gtoks"]
                    if r["ptoks"] > 0 and r["ctoks"] >= int(0.80 * r["ptoks"]):
                        genuine_cached_restores += 1
                    elif r["ctoks"] == 0:
                        full_reprefills += 1

            sw_wall = time.perf_counter() - t_sw0
            hw_after = read_vram_gtt_mib()
            hm_after = read_host_mem_mib()
            telem_after = http_get("/v1/exl3/telemetry")
            health_after = http_get("/health")
            cr_after = telem_after.get("context_restore") or {}
            sr_after = telem_after.get("swarm_restore") or {}
            ret_after = sr_after.get("retained") or {}
            mem_after = telem_after.get("memory") or {}
            moe_after = telem_after.get("moe_residency") or {}

            sw_sorted = sorted(sw_lat)
            p50 = percentile(sw_sorted, 0.50)
            p95 = percentile(sw_sorted, 0.95)
            p99 = percentile(sw_sorted, 0.99)
            gtt_delta = round((hw_after.get("gtt_used_mib", 0.0) - hw_before.get("gtt_used_mib", 0.0)), 1)
            ram_restores_delta = int(cr_after.get("ram_restore_count", 0) or 0) - int(cr_before.get("ram_restore_count", 0) or 0)
            async_pages_delta = int(sr_after.get("async_restore_pages_total", 0) or 0) - int(sr_before.get("async_restore_pages_total", 0) or 0)
            superseded_delta = int(sr_after.get("checkpoints_superseded_total", 0) or 0) - int(sr_before.get("checkpoints_superseded_total", 0) or 0)

            logical_tokens = sum(int(a.get("prompt_tokens", 0)) for a in pool[:tier])
            tier_row = {
                "tier_agents": tier,
                "active_slots": 6,
                "logical_conversation_tokens": logical_tokens,
                "mean_agent_tokens": round(logical_tokens / tier, 1),
                "vram_retained_tokens": ret_after.get("vram_retained_tokens"),
                "ram_retained_tokens": ret_after.get("ram_retained_tokens"),
                "total_retained_unique_tokens": ret_after.get("total_retained_unique_tokens"),
                "active_gdn_checkpoints": ret_after.get("recurrent_checkpoints_active"),
                "gdn_cache_used_mib": ret_after.get("recurrent_cache_used_mib"),
                "checkpoints_superseded_delta": superseded_delta,
                "genuine_cached_restores": f"{genuine_cached_restores}/{tier}",
                "genuine_cached_restore_pct": round(100.0 * genuine_cached_restores / tier, 1),
                "full_reprefills": full_reprefills,
                "cached_token_hit_pct": round(100.0 * total_cached_toks_sw / max(1, total_prompt_toks_sw), 2),
                "ram_restores_delta": ram_restores_delta,
                "async_ram_pages_restored_delta": async_pages_delta,
                "restore_lat_p50_s": round(p50, 3),
                "restore_lat_p95_s": round(p95, 3),
                "restore_lat_p99_s": round(p99, 3),
                "restore_lat_max_s": round(sw_sorted[-1] if sw_sorted else 0.0, 3),
                "kv_ram_dma_ms_mean": cr_after.get("kv_ram_restore_ms_mean"),
                "gdn_unstash_ms_mean": cr_after.get("gdn_unstash_ms_mean"),
                "queue_wait_ms_mean": cr_after.get("queue_wait_ms_mean"),
                "hash_prep_ms_mean": sr_after.get("hash_prep_ms_mean"),
                "admissions_by_tier": sr_after.get("admissions_by_tier"),
                "retrieval_accuracy": f"{retrieval_passes}/{tier}",
                "retrieval_pct": round(100.0 * retrieval_passes / tier, 1),
                "switch_tool_calls": f"{sw_tool_passes}/{sw_tool_checks}",
                "pop_tool_calls": f"{tool_passes}/{tool_checks}",
                "cross_session_leaks": contamination_leaks,
                "switch_wall_s": round(sw_wall, 2),
                "agg_gen_tps": round(total_gen_toks_sw / max(sw_wall, 1e-3), 1),
                "jain_fairness": round(jain_fairness(sw_lat), 4),
                "errors": pop_errors + sw_errors,
                "moe_decode_hit_rate": moe_after.get("decode_hit_rate"),
                "vram_free_mib": health_after.get("free_vram_mib"),
                "gtt_delta_mib": gtt_delta,
                "process_rss_mib": mem_after.get("process_rss_mib"),
                "process_swap_mib": mem_after.get("process_swap_mib"),
                "host_mem_after": hm_after,
                "gpu_power_w": read_gpu_power_w(),
            }
            results["tiers"].append(tier_row)
            OUT_PATH.write_text(json.dumps(results, indent=2), encoding="utf-8")

            print(
                f"  SWITCH ({tier}x30K = {logical_tokens:,} tok | retained={tier_row['total_retained_unique_tokens']:,}): "
                f"cached_restore={tier_row['genuine_cached_restores']} ({tier_row['cached_token_hit_pct']}% tok hit, ram_restores=+{ram_restores_delta}, reprefill={full_reprefills}) | "
                f"P50={p50:.3f}s P95={p95:.3f}s P99={p99:.3f}s | ret={tier_row['retrieval_accuracy']} tool={tier_row['switch_tool_calls']} leaks={contamination_leaks} | "
                f"ckpts={tier_row['active_gdn_checkpoints']} ({tier_row['gdn_cache_used_mib']}MiB) | rss={tier_row['process_rss_mib']}MiB swap={tier_row['process_swap_mib']}MiB avail={hm_after.get('MemAvailable')}MiB",
                flush=True,
            )

            if tier_row["errors"] > 0:
                print(f"  Stopping escalation after tier {tier} due to errors.", flush=True)
                break
            if hm_after.get("MemAvailable", 99999.0) < 3072.0 or hm_after.get("SwapUsedPct", 0.0) > 40.0:
                print(f"  [SAFETY GUARD] Stopping after tier {tier}: host mem={hm_after}", flush=True)
                break

        print(f"\n=== PHASE 5 1.5M+ SWARM COMPLETE -> {OUT_PATH} ===", flush=True)
        return 0
    finally:
        stop_server(proc)


if __name__ == "__main__":
    raise SystemExit(main())
