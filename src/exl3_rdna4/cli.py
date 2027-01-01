"""Cross-platform CLI controller (`exl3-ctl`) for the exl3-rdna4 OpenAI server.

Defaults strictly to CLI-only operation. An optional lightweight local web GUI
can be launched explicitly with `exl3-ctl gui` or `exl3-ctl start ... --gui`.
"""
from __future__ import annotations

import argparse
from collections import deque
import ctypes
import json
import os
from pathlib import Path
import signal
import subprocess
import sys
import time
from typing import Any, Iterator
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen

from .adaptive_spec import EngineProfile, PROFILES, read_gpu_memory_mib

STATE_FILENAME = "server.json"
LOG_FILENAME = "server.log"
DEFAULT_PORT = 8081
LOW_VRAM_THRESHOLD_MIB = 13500.0


def select_profile(
    profile_name: str = "auto",
    vram_total_mib: float | None = None,
) -> EngineProfile:
    """Resolve a named EngineProfile or auto-select based on GPU VRAM."""
    if profile_name != "auto":
        if profile_name not in PROFILES:
            raise KeyError(
                f"Unknown profile {profile_name!r}; expected one of {sorted(PROFILES)}"
            )
        return PROFILES[profile_name]

    total = vram_total_mib
    if total is None:
        total = read_gpu_memory_mib().get("vram_total_mib")
    if total is not None and total <= LOW_VRAM_THRESHOLD_MIB:
        return PROFILES["rtx4070ti-12g"]
    return PROFILES["balanced"]


def get_state_dir() -> Path:
    """Return the cross-platform state directory for server metadata and logs."""
    env_dir = os.environ.get("EXL3_STATE_DIR", "").strip()
    if env_dir:
        return Path(env_dir)
    if os.name == "nt":
        base = Path(os.environ.get("LOCALAPPDATA", str(Path.home())))
        return base / "exl3-rdna4"
    return Path.home() / ".local" / "state" / "exl3-rdna4"


def _state_file() -> Path:
    return get_state_dir() / STATE_FILENAME


def _log_file() -> Path:
    return get_state_dir() / LOG_FILENAME


def _load_state() -> dict[str, Any]:
    path = _state_file()
    if not path.is_file():
        return {}
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
        return data if isinstance(data, dict) else {}
    except (OSError, json.JSONDecodeError):
        return {}


def _save_state(data: dict[str, Any]) -> None:
    state_dir = get_state_dir()
    state_dir.mkdir(parents=True, exist_ok=True)
    _state_file().write_text(json.dumps(data, indent=2) + "\n", encoding="utf-8")


def _clear_state() -> None:
    try:
        _state_file().unlink(missing_ok=True)
    except OSError:
        pass


def is_pid_running(pid: int) -> bool:
    """Return True if a process with the given PID appears to be alive."""
    try:
        pid_int = int(pid)
    except (TypeError, ValueError):
        return False
    if pid_int <= 0:
        return False

    if os.name == "nt":
        process_query_limited_information = 0x1000
        still_active = 259
        kernel32 = ctypes.windll.kernel32  # type: ignore[attr-defined]
        handle = kernel32.OpenProcess(process_query_limited_information, False, pid_int)
        if not handle:
            return False
        try:
            exit_code = ctypes.c_ulong()
            if not kernel32.GetExitCodeProcess(handle, ctypes.byref(exit_code)):
                return False
            return exit_code.value == still_active
        finally:
            kernel32.CloseHandle(handle)

    try:
        os.kill(pid_int, 0)
        return True
    except ProcessLookupError:
        return False
    except PermissionError:
        return True
    except OSError:
        return False


def terminate_pid(pid: int, force: bool = False, timeout: float = 8.0) -> bool:
    """Terminate a process cross-platform and return True when it is no longer running."""
    try:
        pid_int = int(pid)
    except (TypeError, ValueError):
        return True
    if pid_int <= 0 or not is_pid_running(pid_int):
        return True

    if os.name == "nt":
        args = ["taskkill", "/PID", str(pid_int), "/T"]
        if force:
            args.append("/F")
        subprocess.run(
            args,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            check=False,
            creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0x08000000),
        )
        deadline = time.monotonic() + max(0.2, timeout)
        while time.monotonic() < deadline:
            if not is_pid_running(pid_int):
                return True
            time.sleep(0.2)
        if is_pid_running(pid_int):
            process_terminate = 0x0001
            kernel32 = ctypes.windll.kernel32  # type: ignore[attr-defined]
            handle = kernel32.OpenProcess(process_terminate, False, pid_int)
            if handle:
                try:
                    kernel32.TerminateProcess(handle, 1)
                finally:
                    kernel32.CloseHandle(handle)
            else:
                subprocess.run(
                    ["taskkill", "/PID", str(pid_int), "/T", "/F"],
                    stdout=subprocess.DEVNULL,
                    stderr=subprocess.DEVNULL,
                    check=False,
                    creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0x08000000),
                )
            time.sleep(0.3)
        return not is_pid_running(pid_int)

    sig = signal.SIGKILL if force else signal.SIGTERM
    try:
        os.kill(pid_int, sig)
    except ProcessLookupError:
        return True
    except OSError:
        return not is_pid_running(pid_int)

    deadline = time.monotonic() + max(0.2, timeout)
    while time.monotonic() < deadline:
        if not is_pid_running(pid_int):
            return True
        time.sleep(0.15)

    if not force:
        try:
            os.kill(pid_int, signal.SIGKILL)
        except ProcessLookupError:
            return True
        except OSError:
            pass
        kill_deadline = time.monotonic() + 2.0
        while time.monotonic() < kill_deadline:
            if not is_pid_running(pid_int):
                return True
            time.sleep(0.1)
    return not is_pid_running(pid_int)


def _resolve_chat_port(port: int | None = None) -> int:
    """Resolve the OpenAI server port from an explicit value, saved state, or default."""
    if port is not None:
        return int(port)
    saved = _load_state()
    saved_port = saved.get("port")
    if saved_port is not None:
        try:
            return int(saved_port)
        except (TypeError, ValueError):
            pass
    return DEFAULT_PORT


def _discover_model_id(host: str, port: int, timeout: float = 3.0) -> str:
    """Discover the served model ID from GET /v1/models, falling back to 'default'."""
    url = f"http://{_probe_host(host)}:{int(port)}/v1/models"
    try:
        with urlopen(url, timeout=timeout) as resp:
            payload = json.loads(resp.read().decode("utf-8"))
        if isinstance(payload, dict):
            data = payload.get("data")
            if isinstance(data, list) and data and isinstance(data[0], dict):
                model_id = data[0].get("id")
                if isinstance(model_id, str) and model_id.strip():
                    return model_id.strip()
    except (OSError, URLError, ValueError, json.JSONDecodeError):
        pass
    return "default"


def _iter_chat_response_events(resp: Any, *, expect_sse: bool) -> Iterator[tuple[str, str]]:
    """Yield ('reasoning'|'content', text) tuples from an SSE or JSON chat response."""
    content_type = ""
    headers = getattr(resp, "headers", None)
    if headers is not None and hasattr(headers, "get"):
        content_type = str(headers.get("Content-Type") or "").lower()

    is_sse = expect_sse and ("text/event-stream" in content_type or content_type == "")
    if not is_sse:
        raw = resp.read().decode("utf-8")
        payload = json.loads(raw)
        choices = payload.get("choices") if isinstance(payload, dict) else None
        if isinstance(choices, list) and choices and isinstance(choices[0], dict):
            msg = choices[0].get("message") or choices[0].get("delta") or {}
            if isinstance(msg, dict):
                reasoning = msg.get("reasoning_content")
                if isinstance(reasoning, str) and reasoning:
                    yield ("reasoning", reasoning)
                content = msg.get("content")
                if isinstance(content, str) and content:
                    yield ("content", content)
        return

    for raw_line in resp:
        if isinstance(raw_line, bytes):
            line = raw_line.decode("utf-8", errors="replace").strip()
        else:
            line = str(raw_line).strip()
        if not line or line.startswith(":"):
            continue
        if not line.startswith("data:"):
            continue
        data_str = line[5:].strip()
        if data_str == "[DONE]":
            break
        try:
            chunk = json.loads(data_str)
        except json.JSONDecodeError:
            continue
        if not isinstance(chunk, dict):
            continue
        choices = chunk.get("choices")
        if not isinstance(choices, list) or not choices or not isinstance(choices[0], dict):
            continue
        delta = choices[0].get("delta") or choices[0].get("message") or {}
        if not isinstance(delta, dict):
            continue
        reasoning = delta.get("reasoning_content")
        if isinstance(reasoning, str) and reasoning:
            yield ("reasoning", reasoning)
        content = delta.get("content")
        if isinstance(content, str) and content:
            yield ("content", content)


def stream_chat_events(
    messages: list[dict[str, Any]],
    *,
    host: str = "127.0.0.1",
    port: int | None = None,
    model: str | None = None,
    temperature: float = 0.7,
    max_tokens: int = 1024,
    stream: bool = True,
    timeout: float = 300.0,
) -> Iterator[tuple[str, str]]:
    """Yield ('reasoning'|'content', text) events from POST /v1/chat/completions."""
    target_host = _probe_host(host)
    target_port = _resolve_chat_port(port)
    target_model = (
        model.strip()
        if isinstance(model, str) and model.strip()
        else _discover_model_id(target_host, target_port, timeout=min(timeout, 3.0))
    )
    body: dict[str, Any] = {
        "model": target_model,
        "messages": messages,
        "temperature": float(temperature),
        "max_tokens": int(max_tokens),
        "stream": bool(stream),
    }
    req = Request(
        f"http://{target_host}:{target_port}/v1/chat/completions",
        data=json.dumps(body).encode("utf-8"),
        headers={
            "Content-Type": "application/json",
            "Accept": "text/event-stream" if stream else "application/json",
        },
        method="POST",
    )
    with urlopen(req, timeout=timeout) as resp:
        yield from _iter_chat_response_events(resp, expect_sse=bool(stream))


def chat_completion(
    messages: list[dict[str, Any]],
    *,
    host: str = "127.0.0.1",
    port: int | None = None,
    model: str | None = None,
    temperature: float = 0.7,
    max_tokens: int = 1024,
    stream: bool = True,
    timeout: float = 300.0,
) -> dict[str, Any]:
    """Send a chat completion request via stdlib urllib and return parsed content/reasoning."""
    target_host = _probe_host(host)
    target_port = _resolve_chat_port(port)
    target_model = (
        model.strip()
        if isinstance(model, str) and model.strip()
        else _discover_model_id(target_host, target_port, timeout=min(timeout, 3.0))
    )

    if not stream:
        body: dict[str, Any] = {
            "model": target_model,
            "messages": messages,
            "temperature": float(temperature),
            "max_tokens": int(max_tokens),
            "stream": False,
        }
        req = Request(
            f"http://{target_host}:{target_port}/v1/chat/completions",
            data=json.dumps(body).encode("utf-8"),
            headers={
                "Content-Type": "application/json",
                "Accept": "application/json",
            },
            method="POST",
        )
        with urlopen(req, timeout=timeout) as resp:
            payload = json.loads(resp.read().decode("utf-8"))
        content = ""
        reasoning = ""
        usage: dict[str, Any] | None = None
        resp_model = target_model
        if isinstance(payload, dict):
            if isinstance(payload.get("model"), str) and payload["model"]:
                resp_model = payload["model"]
            if isinstance(payload.get("usage"), dict):
                usage = payload["usage"]
            choices = payload.get("choices")
            if isinstance(choices, list) and choices and isinstance(choices[0], dict):
                msg = choices[0].get("message") or choices[0].get("delta") or {}
                if isinstance(msg, dict):
                    if isinstance(msg.get("content"), str):
                        content = msg["content"]
                    if isinstance(msg.get("reasoning_content"), str):
                        reasoning = msg["reasoning_content"]
        return {
            "content": content,
            "reasoning_content": reasoning,
            "model": resp_model,
            "usage": usage,
        }

    content_parts: list[str] = []
    reasoning_parts: list[str] = []
    for kind, text in stream_chat_events(
        messages,
        host=target_host,
        port=target_port,
        model=target_model,
        temperature=temperature,
        max_tokens=max_tokens,
        stream=True,
        timeout=timeout,
    ):
        if kind == "reasoning":
            reasoning_parts.append(text)
        elif kind == "content":
            content_parts.append(text)
    return {
        "content": "".join(content_parts),
        "reasoning_content": "".join(reasoning_parts),
        "model": target_model,
        "usage": None,
    }


def run_chat_repl(
    *,
    host: str = "127.0.0.1",
    port: int | None = None,
    model: str | None = None,
    system: str | None = None,
    temperature: float = 0.7,
    max_tokens: int = 1024,
    stream: bool = True,
) -> int:
    """Run an interactive multi-turn CLI chat REPL against the local OpenAI server."""
    target_host = _probe_host(host)
    target_port = _resolve_chat_port(port)
    target_model = (
        model.strip()
        if isinstance(model, str) and model.strip()
        else _discover_model_id(target_host, target_port)
    )
    print(
        f"Connected to http://{target_host}:{target_port}/v1 (model: {target_model}). "
        "Commands: /clear, /status, /exit",
        flush=True,
    )

    history: list[dict[str, str]] = []
    if system and system.strip():
        history.append({"role": "system", "content": system.strip()})

    while True:
        try:
            prompt = input("you> ")
        except (EOFError, KeyboardInterrupt):
            print("", flush=True)
            return 0

        text = prompt.strip()
        if not text:
            continue
        if text in ("/exit", "/quit"):
            return 0
        if text == "/clear":
            history = (
                [{"role": "system", "content": system.strip()}]
                if system and system.strip()
                else []
            )
            print("(cleared)", flush=True)
            continue
        if text == "/status":
            print(format_status_summary(get_status()), flush=True)
            continue

        history.append({"role": "user", "content": text})
        content_parts: list[str] = []
        reasoning_parts: list[str] = []
        saw_reasoning = False
        saw_content = False

        try:
            for kind, chunk in stream_chat_events(
                history,
                host=target_host,
                port=target_port,
                model=target_model,
                temperature=temperature,
                max_tokens=max_tokens,
                stream=stream,
            ):
                if kind == "reasoning":
                    if not saw_reasoning:
                        sys.stdout.write("[think] ")
                        saw_reasoning = True
                    sys.stdout.write(chunk)
                    sys.stdout.flush()
                    reasoning_parts.append(chunk)
                elif kind == "content":
                    if saw_reasoning and not saw_content:
                        sys.stdout.write("\n")
                    saw_content = True
                    sys.stdout.write(chunk)
                    sys.stdout.flush()
                    content_parts.append(chunk)
            if saw_reasoning or saw_content:
                sys.stdout.write("\n")
                sys.stdout.flush()
        except KeyboardInterrupt:
            sys.stdout.write("\n(interrupted)\n")
            sys.stdout.flush()
        except HTTPError as exc:
            detail = ""
            try:
                detail = exc.read().decode("utf-8", errors="replace").strip()
            except OSError:
                pass
            print(f"\nError: HTTP {exc.code} {detail or exc.reason}", file=sys.stderr, flush=True)
            history.pop()
            continue
        except (URLError, OSError, ValueError, json.JSONDecodeError) as exc:
            print(f"\nError: {exc}", file=sys.stderr, flush=True)
            history.pop()
            continue

        reply = "".join(content_parts)
        if not reply and reasoning_parts:
            reply = "".join(reasoning_parts)
        if reply:
            history.append({"role": "assistant", "content": reply})


def _probe_host(host: str) -> str:
    if host in ("0.0.0.0", "::", ""):
        return "127.0.0.1"
    return host


def _probe_health(host: str, port: int, timeout: float = 1.5) -> dict[str, Any] | None:
    url = f"http://{_probe_host(host)}:{int(port)}/health"
    try:
        with urlopen(url, timeout=timeout) as resp:
            if getattr(resp, "status", 200) != 200:
                return None
            payload = json.loads(resp.read().decode("utf-8"))
            return payload if isinstance(payload, dict) else None
    except (OSError, URLError, ValueError, json.JSONDecodeError):
        return None


def _build_serve_env(
    profile: str = "auto",
    *,
    swarm_size: int | None = None,
    moe_policy: str | None = None,
    backend: str = "auto",
) -> dict[str, str]:
    """Build subprocess environment variables from the resolved EngineProfile."""
    prof = select_profile(profile)
    eff_max_batch = max(
        1,
        min(8, int(swarm_size) if swarm_size is not None else int(prof.max_batch)),
    )
    eff_moe_policy = (
        moe_policy
        if moe_policy is not None and str(moe_policy).strip() != ""
        else prof.moe_offload_policy
    )
    env_map = prof.env_overrides(backend=backend)
    offload_enabled = eff_moe_policy not in ("", "none", "resident", "off")
    env_map["EXL3_MOE_OFFLOAD"] = "1" if offload_enabled else "0"
    if backend != "cuda" and (eff_max_batch >= 4 or prof.draft_max_rows > 8):
        env_map["EXL3_ROCM_DECODE_MAX_BSZ"] = "16"
    env = os.environ.copy()
    env.update(env_map)
    return env


def build_serve_command(
    model_dir: str | Path,
    *,
    profile: str = "auto",
    swarm_size: int | None = None,
    ctx: int | None = None,
    kv_bits: int | None = None,
    moe_policy: str | None = None,
    moe_budget_gib: float | None = None,
    host: str = "127.0.0.1",
    port: int = DEFAULT_PORT,
    backend: str = "auto",
    model_name: str | None = None,
    max_agent_slots: int | None = None,
    agent_idle_ttl: float | None = None,
    enforce_agent_slots: bool = False,
    max_concurrent_prefills: int | None = None,
    heavy_prefill_tokens: int | None = None,
    cpu_cache_mib: int | None = None,
    state_cache_mib: int | None = None,
    adaptive_capacity: bool | None = None,
    gpu_batch_oversubscription: int | None = None,
) -> list[str]:
    """Build the subprocess argv list for `python -m exl3_rdna4.server`."""
    del host, backend
    prof = select_profile(profile)
    eff_ctx = int(ctx) if ctx is not None else int(prof.ctx)
    eff_kv = int(kv_bits) if kv_bits is not None else int(prof.kv_bits)
    eff_max_batch = max(
        1,
        min(8, int(swarm_size) if swarm_size is not None else int(prof.max_batch)),
    )
    eff_draft_max_rows = (
        16
        if (eff_max_batch >= 4 or int(prof.draft_max_rows) > 8)
        else int(prof.draft_max_rows)
    )
    eff_moe_policy = (
        moe_policy
        if moe_policy is not None and str(moe_policy).strip() != ""
        else prof.moe_offload_policy
    )
    eff_moe_budget = (
        float(moe_budget_gib)
        if moe_budget_gib is not None
        else float(prof.moe_offload_budget_gib)
    )
    eff_cpu_cache_mib = (
        max(0, int(cpu_cache_mib))
        if cpu_cache_mib is not None
        else int(prof.cpu_cache_mib)
    )
    eff_state_cache_mib = (
        max(0, int(state_cache_mib))
        if state_cache_mib is not None
        else int(prof.state_cache_mib)
    )
    if max_agent_slots is not None:
        eff_agent_slots = max(0, int(max_agent_slots))
    elif adaptive_capacity is False:
        eff_agent_slots = int(prof.max_agent_slots)
    else:
        eff_agent_slots = 0

    cmd = [
        sys.executable,
        "-m",
        "exl3_rdna4.server",
        "--model-dir",
        str(model_dir),
        "--port",
        str(int(port)),
        "--ctx",
        str(eff_ctx),
        "--kv",
        str(eff_kv),
        "--mtp",
        str(prof.mtp_depth),
        "--sparse-head",
        str(prof.sparse_head),
        "--draft-max-rows",
        str(eff_draft_max_rows),
        "--max-batch",
        str(eff_max_batch),
        "--chunk",
        str(prof.chunk_size),
        "--shared-chunk",
        str(prof.shared_chunk_size),
        "--prefill-cooldown",
        str(prof.prefill_cooldown),
        "--cpu-cache-mib",
        str(eff_cpu_cache_mib),
        "--state-mib",
        str(eff_state_cache_mib),
        "--checkpoint-interval",
        str(prof.checkpoint_interval),
        "--moe-offload-policy",
        eff_moe_policy,
        "--moe-offload-budget-gib",
        str(eff_moe_budget),
        "--moe-offload-per-layer-reserved",
        str(prof.moe_offload_per_layer_reserved),
        "--spec-disable-at-batch",
        str(prof.spec_disable_at_batch),
    ]
    cmd.extend(["--max-agent-slots", str(eff_agent_slots)])
    if adaptive_capacity is False:
        cmd.append("--no-adaptive-capacity")
    if agent_idle_ttl is not None:
        cmd.extend(["--agent-idle-ttl", str(float(agent_idle_ttl))])
    if enforce_agent_slots:
        cmd.append("--enforce-agent-slots")
    if max_concurrent_prefills is not None:
        cmd.extend(["--max-concurrent-prefills", str(max(0, int(max_concurrent_prefills)))])
    if heavy_prefill_tokens is not None:
        cmd.extend(["--heavy-prefill-tokens", str(max(1, int(heavy_prefill_tokens)))])
    if gpu_batch_oversubscription is not None:
        cmd.extend(["--gpu-batch-oversubscription", str(max(1, int(gpu_batch_oversubscription)))])
    if prof.gdn_single_fence:
        cmd.append("--gdn-single-fence")
    if prof.moe_offload_pool_slots is not None:
        cmd.extend(["--moe-offload-pool-slots", str(prof.moe_offload_pool_slots)])
    if model_name is not None and str(model_name).strip() != "":
        cmd.extend(["--model-alias", str(model_name)])
    return cmd


def get_status() -> dict[str, Any]:
    """Inspect saved state, live PID status, live `/health`, and GPU VRAM."""
    saved = _load_state()
    pid = saved.get("pid")
    host = str(saved.get("host") or "127.0.0.1")
    port = int(saved.get("port") or DEFAULT_PORT)
    running = bool(pid) and is_pid_running(int(pid))
    health = _probe_health(host, port, timeout=1.5) if running else None
    healthy = health is not None and health.get("status") == "ok"

    vram = (health or {}).get("vram") or read_gpu_memory_mib()
    if isinstance(vram, dict):
        vram = dict(vram)
        health_free = (health or {}).get("free_vram_mib")
        if health_free is not None:
            try:
                free_mib = float(health_free)
                vram["vram_free_mib"] = free_mib
                if vram.get("vram_total_mib") is not None:
                    vram["vram_used_mib"] = max(0.0, float(vram["vram_total_mib"]) - free_mib)
            except (TypeError, ValueError):
                pass
    agent_slots = (health or {}).get("agent_slots")
    if not isinstance(agent_slots, dict):
        agent_slots = None
    capacity = (health or {}).get("capacity")
    if not isinstance(capacity, dict):
        capacity = None
    queued_requests = (health or {}).get("queued_requests")
    slots_processing = (health or {}).get("slots_processing")
    max_batch = (health or {}).get("max_batch")
    started_at = saved.get("started_at")
    uptime_s: float | None = None
    if health is not None and health.get("uptime_s") is not None:
        try:
            uptime_s = float(health["uptime_s"])
        except (TypeError, ValueError):
            uptime_s = None
    elif running and started_at is not None:
        try:
            uptime_s = round(max(0.0, time.time() - float(started_at)), 1)
        except (TypeError, ValueError):
            uptime_s = None

    display_host = _probe_host(host)
    url = f"http://{display_host}:{port}/v1"

    return {
        "state": "RUNNING" if running else "STOPPED",
        "running": running,
        "healthy": healthy,
        "pid": int(pid) if running and pid is not None else None,
        "host": host,
        "port": port,
        "url": url,
        "model": (health or {}).get("model") or saved.get("model_name") or (
            Path(str(saved["model_dir"])).name if saved.get("model_dir") else None
        ),
        "model_dir": saved.get("model_dir"),
        "profile": (health or {}).get("profile") or saved.get("profile"),
        "swarm_size": (health or {}).get("swarm_size", saved.get("swarm_size")),
        "ctx": (health or {}).get("ctx", saved.get("ctx")),
        "kv_bits": (health or {}).get("kv_bits", saved.get("kv_bits")),
        "moe_offload": (health or {}).get("moe_offload"),
        "moe_policy": (health or {}).get("moe_policy", saved.get("moe_policy")),
        "moe_budget_gib": (health or {}).get("moe_budget_gib", saved.get("moe_budget_gib")),
        "backend": saved.get("backend"),
        "agent_slots": agent_slots if isinstance(agent_slots, dict) else None,
        "capacity": capacity,
        "queued_requests": queued_requests,
        "slots_processing": slots_processing,
        "max_batch": max_batch,
        "max_agent_slots": (agent_slots or {}).get("total", saved.get("max_agent_slots")),
        "uptime_s": uptime_s,
        "started_at": started_at,
        "vram": vram if isinstance(vram, dict) else {},
        "log_file": str(saved.get("log_file") or _log_file()),
        "health": health,
        "saved": saved,
    }


def start_server(
    model_dir: str | Path,
    *,
    profile: str = "auto",
    swarm_size: int | None = None,
    ctx: int | None = None,
    kv_bits: int | None = None,
    moe_policy: str | None = None,
    moe_budget_gib: float | None = None,
    host: str = "127.0.0.1",
    port: int = DEFAULT_PORT,
    backend: str = "auto",
    model_name: str | None = None,
    max_agent_slots: int | None = None,
    agent_idle_ttl: float | None = None,
    enforce_agent_slots: bool = False,
    max_concurrent_prefills: int | None = None,
    heavy_prefill_tokens: int | None = None,
    cpu_cache_mib: int | None = None,
    state_cache_mib: int | None = None,
    adaptive_capacity: bool | None = None,
    gpu_batch_oversubscription: int | None = None,
    foreground: bool = False,
    wait: bool = True,
    wait_timeout: float = 120.0,
) -> dict[str, Any]:
    """Launch `exl3_rdna4.server` detached (or foreground) and optionally wait for `/health`."""
    current = get_status()
    if current["running"]:
        return {
            "ok": False,
            "error": (
                f"Server is already running (PID {current['pid']}) at {current['url']}. "
                "Stop it first or use restart."
            ),
            **current,
        }

    if not model_dir or not str(model_dir).strip():
        return {"ok": False, "error": "model_dir is required", **current}

    resolved_backend = backend
    if resolved_backend == "auto":
        try:
            import torch

            if getattr(torch.version, "hip", None):
                resolved_backend = "rocm"
            elif getattr(torch.version, "cuda", None):
                resolved_backend = "cuda"
        except Exception:
            pass

    cmd = build_serve_command(
        model_dir,
        profile=profile,
        swarm_size=swarm_size,
        ctx=ctx,
        kv_bits=kv_bits,
        moe_policy=moe_policy,
        moe_budget_gib=moe_budget_gib,
        host=host,
        port=port,
        backend=resolved_backend,
        model_name=model_name,
        max_agent_slots=max_agent_slots,
        agent_idle_ttl=agent_idle_ttl,
        enforce_agent_slots=enforce_agent_slots,
        max_concurrent_prefills=max_concurrent_prefills,
        heavy_prefill_tokens=heavy_prefill_tokens,
        cpu_cache_mib=cpu_cache_mib,
        state_cache_mib=state_cache_mib,
        adaptive_capacity=adaptive_capacity,
        gpu_batch_oversubscription=gpu_batch_oversubscription,
    )
    env = _build_serve_env(
        profile=profile,
        swarm_size=swarm_size,
        moe_policy=moe_policy,
        backend=resolved_backend,
    )

    if foreground:
        completed = subprocess.run(cmd, env=env, check=False)
        return {
            "ok": completed.returncode == 0,
            "returncode": completed.returncode,
            "foreground": True,
            "cmd": cmd,
        }

    state_dir = get_state_dir()
    state_dir.mkdir(parents=True, exist_ok=True)
    log_path = _log_file()

    popen_kwargs: dict[str, Any] = {
        "stdin": subprocess.DEVNULL,
        "stderr": subprocess.STDOUT,
        "env": env,
    }
    if os.name == "nt":
        create_new_process_group = getattr(subprocess, "CREATE_NEW_PROCESS_GROUP", 0x00000200)
        create_no_window = getattr(subprocess, "CREATE_NO_WINDOW", 0x08000000)
        popen_kwargs["creationflags"] = create_new_process_group | create_no_window
    else:
        popen_kwargs["start_new_session"] = True

    with log_path.open("a", encoding="utf-8") as log_fh:
        popen_kwargs["stdout"] = log_fh
        proc = subprocess.Popen(cmd, **popen_kwargs)

    started_at = time.time()
    state = {
        "pid": proc.pid,
        "host": host,
        "port": int(port),
        "model_dir": str(model_dir),
        "model_name": model_name,
        "profile": profile,
        "swarm_size": int(swarm_size) if swarm_size is not None else None,
        "ctx": int(ctx) if ctx is not None else None,
        "kv_bits": int(kv_bits) if kv_bits is not None else None,
        "moe_policy": moe_policy,
        "moe_budget_gib": float(moe_budget_gib) if moe_budget_gib is not None else None,
        "backend": resolved_backend,
        "max_agent_slots": int(max_agent_slots) if max_agent_slots is not None else None,
        "agent_idle_ttl": float(agent_idle_ttl) if agent_idle_ttl is not None else None,
        "enforce_agent_slots": enforce_agent_slots,
        "cpu_cache_mib": int(cpu_cache_mib) if cpu_cache_mib is not None else None,
        "state_cache_mib": int(state_cache_mib) if state_cache_mib is not None else None,
        "adaptive_capacity": adaptive_capacity,
        "max_concurrent_prefills": int(max_concurrent_prefills) if max_concurrent_prefills is not None else None,
        "heavy_prefill_tokens": int(heavy_prefill_tokens) if heavy_prefill_tokens is not None else None,
        "gpu_batch_oversubscription": (
            int(gpu_batch_oversubscription) if gpu_batch_oversubscription is not None else None
        ),
        "started_at": started_at,
        "log_file": str(log_path),
        "cmd": cmd,
    }
    _save_state(state)

    ready = False
    error: str | None = None
    if wait:
        deadline = time.monotonic() + max(0.5, float(wait_timeout))
        while time.monotonic() < deadline:
            exit_code = proc.poll()
            if exit_code is not None:
                error = f"Server process exited early with code {exit_code}. Check logs: {log_path}"
                break
            health = _probe_health(host, int(port), timeout=1.5)
            if health is not None and health.get("status") == "ok":
                ready = True
                break
            time.sleep(0.25)
        if not ready and error is None:
            error = f"Timed out waiting for /health after {wait_timeout}s. Process may still be loading."

    status = get_status()
    ok = (ready if wait else True) and error is None and status["running"]
    result: dict[str, Any] = {"ok": ok, "ready": ready, **status}
    if error:
        result["error"] = error
    return result


def stop_server(force: bool = False) -> dict[str, Any]:
    """Stop the tracked server process if running."""
    saved = _load_state()
    pid = saved.get("pid")
    if not pid:
        return {
            "ok": True,
            "stopped": False,
            "pid": None,
            "message": "No tracked server is running.",
            **get_status(),
        }

    pid_int = int(pid)
    if not is_pid_running(pid_int):
        _clear_state()
        return {
            "ok": True,
            "stopped": False,
            "pid": pid_int,
            "message": f"Cleared stale state for exited PID {pid_int}.",
            **get_status(),
        }

    stopped = terminate_pid(pid_int, force=force)
    if stopped:
        _clear_state()
    return {
        "ok": stopped,
        "stopped": stopped,
        "pid": pid_int,
        "message": (
            f"Stopped server PID {pid_int}."
            if stopped
            else f"Failed to stop server PID {pid_int}."
        ),
        **get_status(),
    }


def read_logs(tail: int = 50) -> str:
    """Return the last `tail` lines from the server log file."""
    path = _log_file()
    if not path.is_file():
        return ""
    limit = max(1, int(tail))
    try:
        with path.open("r", encoding="utf-8", errors="replace") as fh:
            lines = deque(fh, maxlen=limit)
        return "".join(lines)
    except OSError:
        return ""


def list_profiles_data() -> list[dict[str, Any]]:
    """Return serializable engine profile metadata."""
    items: list[dict[str, Any]] = []
    for name in sorted(PROFILES):
        prof = PROFILES[name]
        items.append(
            {
                "name": prof.name,
                "description": prof.description,
                "ctx": prof.ctx,
                "kv_bits": prof.kv_bits,
                "max_batch": prof.max_batch,
                "draft_max_rows": prof.draft_max_rows,
                "moe_offload_policy": prof.moe_offload_policy,
                "moe_offload_budget_gib": prof.moe_offload_budget_gib,
                "max_agent_slots": prof.max_agent_slots,
            }
        )
    return items


def _fmt_uptime(seconds: float | None) -> str:
    if seconds is None:
        return "-"
    total = int(max(0, round(seconds)))
    hours, rem = divmod(total, 3600)
    minutes, secs = divmod(rem, 60)
    if hours:
        return f"{hours}h {minutes}m {secs}s"
    if minutes:
        return f"{minutes}m {secs}s"
    return f"{secs}s"


def format_status_summary(info: dict[str, Any]) -> str:
    """Format a concise multi-line terminal summary of server status."""
    state = info.get("state") or ("RUNNING" if info.get("running") else "STOPPED")
    url = info.get("url") or f"http://{info.get('host', '127.0.0.1')}:{info.get('port', DEFAULT_PORT)}/v1"
    pid = info.get("pid")
    uptime = _fmt_uptime(info.get("uptime_s"))
    model = info.get("model") or "-"
    profile = info.get("profile") or "-"
    swarm_size = info.get("swarm_size")
    ctx = info.get("ctx")
    kv_bits = info.get("kv_bits")
    moe_offload = info.get("moe_offload")
    moe_policy = info.get("moe_policy") or "none"
    moe_budget = info.get("moe_budget_gib")
    log_file = info.get("log_file") or str(_log_file())

    agent_slots = info.get("agent_slots")
    slots_processing = info.get("slots_processing")
    max_batch = info.get("max_batch")
    max_agent_slots = info.get("max_agent_slots")

    vram = info.get("vram") or {}
    vram_used = vram.get("vram_used_mib")
    vram_total = vram.get("vram_total_mib")
    if vram_used is not None and vram_total is not None:
        vram_str = f"{vram_used:.0f} / {vram_total:.0f} MiB"
    else:
        vram_str = "-"

    if moe_offload is True:
        moe_str = f"on ({moe_policy}, {moe_budget} GiB)" if moe_budget else f"on ({moe_policy})"
    elif moe_offload is False:
        moe_str = "off"
    else:
        moe_str = moe_policy if moe_policy not in ("none", "") else "-"

    agent_slots_str = ""
    if isinstance(agent_slots, dict):
        total = agent_slots.get("total", max_agent_slots or "-")
        occupied = agent_slots.get("occupied", 0)
        processing = agent_slots.get("processing", 0)
        warm = agent_slots.get("warm", 0)
        available = agent_slots.get("available", 0)
        is_full = agent_slots.get("is_full", False)
        oversubscribed = agent_slots.get("oversubscribed", 0)
        suffix = ""
        if oversubscribed and oversubscribed > 0:
            suffix = f" [OVERSUBSCRIBED +{oversubscribed}]"
        elif is_full:
            suffix = " [FULL]"
        agent_slots_str = (
            f"Agent slots: {occupied}/{total} occupied "
            f"({processing} processing, {warm} warm, {available} free){suffix}"
        )

    gpu_batch_str = ""
    if slots_processing is not None and max_batch is not None:
        gpu_batch_str = f"GPU batch:   {slots_processing}/{max_batch} processing"

    lines = [
        f"State:      {state}",
        f"OpenAI URL: {url}",
        f"PID:        {pid if pid is not None else '-'}",
        f"Uptime:     {uptime}",
        f"Model:      {model}",
        f"Profile:    {profile}",
        f"Swarm Size: {swarm_size if swarm_size is not None else '-'}",
        f"Context:    {ctx if ctx is not None else '-'}",
        f"KV Bits:    {f'Q{kv_bits}' if kv_bits is not None else '-'}",
        f"MoE Offload:{' ' + moe_str}",
        f"VRAM:       {vram_str}",
        f"Log File:   {log_file}",
    ]
    if gpu_batch_str:
        lines.append(gpu_batch_str)
    if agent_slots_str:
        lines.append(agent_slots_str)

    capacity = info.get("capacity")
    if isinstance(capacity, dict):
        cap_mode = capacity.get("mode", "adaptive")
        cap_rec = capacity.get("recommended_agent_slots", "-")
        cap_avail = capacity.get("available_agent_slots", "-")
        cap_lim = capacity.get("limiting_resource", "-")
        cap_press = capacity.get("pressure_level", "-")
        lines.append(
            f"Capacity:   {cap_mode} | recommended={cap_rec}, available={cap_avail}, "
            f"limiting={cap_lim}, pressure={cap_press}"
        )
        cur_tok = int(capacity.get("current_context_tokens") or 0)
        cur_mib = float(capacity.get("current_context_mib") or 0.0)
        proj_tok = int(capacity.get("projected_context_tokens") or 0)
        proj_mib = float(capacity.get("projected_context_mib") or 0.0)
        ram_res = capacity.get("ram_resident_agents", 0)
        queued = capacity.get("queued_requests")
        if queued is None:
            queued = info.get("queued_requests")
        queued_val = queued if queued is not None else 0
        lines.append(
            f"Contexts:   {cur_tok:,} tok ({cur_mib:.0f} MiB) -> projected {proj_tok:,} tok "
            f"({proj_mib:.0f} MiB) | RAM-resident={ram_res}, queued={queued_val}"
        )
        deferral_reason = capacity.get("deferral_reason")
        if deferral_reason:
            lines.append(f"Deferral:   {deferral_reason}")
    return "\n".join(lines)


def _add_server_options(parser: argparse.ArgumentParser, *, model_required: bool) -> None:
    env_model = os.environ.get("EXL3_MODEL_DIR", "").strip()
    parser.add_argument(
        "--model-dir",
        default=env_model or None,
        required=model_required and not bool(env_model),
        help="Path to EXL3 model directory (or set EXL3_MODEL_DIR)",
    )
    parser.add_argument(
        "--profile",
        choices=("auto", *sorted(PROFILES.keys())),
        default=None,
        help="Engine profile preset (default: auto)",
    )
    parser.add_argument(
        "--swarm-size",
        "--max-batch",
        dest="swarm_size",
        type=int,
        default=None,
        help="Override max concurrent streams / swarm size",
    )
    parser.add_argument("--ctx", type=int, default=None, help="Override KV context pool tokens")
    parser.add_argument("--kv-bits", type=int, default=None, choices=(2, 3, 4, 8, 16), help="Override KV bits")
    parser.add_argument("--moe-policy", default=None, help="Override MoE offload policy")
    parser.add_argument("--moe-budget-gib", type=float, default=None, help="Override MoE VRAM budget (GiB)")
    parser.add_argument("--host", default=None, help="Bind address (default: 127.0.0.1)")
    parser.add_argument("--port", type=int, default=None, help=f"Listen port (default: {DEFAULT_PORT})")
    parser.add_argument("--backend", choices=("auto", "rocm", "cuda"), default=None, help="Backend mode")
    parser.add_argument("--model-name", default=None, help="Display model ID for /v1/models")
    parser.add_argument("--max-agent-slots", type=int, default=None, help="Max concurrent agent slots")
    parser.add_argument("--agent-idle-ttl", type=float, default=None, help="Agent idle TTL in seconds")
    parser.add_argument("--enforce-agent-slots", action="store_true", default=False, help="Enforce agent slot limits")
    parser.add_argument(
        "--max-concurrent-prefills",
        type=int,
        default=None,
        help="Max concurrent heavy cold prefills admitted to GPU slots (default: 1; 0 = unlimited)",
    )
    parser.add_argument(
        "--heavy-prefill-tokens",
        type=int,
        default=None,
        help="Uncached token threshold for heavy cold prefill classification (default: 4096)",
    )
    parser.add_argument(
        "--cpu-cache-mib",
        type=int,
        default=None,
        help="Host KV cache MiB (0 = auto-size from system RAM)",
    )
    parser.add_argument(
        "--state-mib",
        type=int,
        default=None,
        help="Host state cache MiB (0 = auto-size from system RAM)",
    )
    parser.add_argument(
        "--adaptive-capacity",
        action=argparse.BooleanOptionalAction,
        default=None,
        help="Enable or disable hardware-aware adaptive capacity (default: enabled)",
    )
    parser.add_argument(
        "--gpu-batch-oversubscription",
        type=int,
        default=None,
        help="Adaptive agent-slot multiplier over --max-batch (default: 4)",
    )


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(
        prog="exl3-ctl",
        description="CLI controller for the standalone exl3-rdna4 OpenAI server (CLI-only by default).",
    )
    sub = ap.add_subparsers(dest="command", required=True)

    p_start = sub.add_parser("start", help="Start the exl3-rdna4 OpenAI server")
    _add_server_options(p_start, model_required=True)
    p_start.add_argument("--foreground", action="store_true", help="Run server in the foreground")
    p_start.add_argument("--no-wait", action="store_true", help="Do not wait for /health readiness")
    p_start.add_argument("--wait-timeout", type=float, default=120.0, help="Readiness wait timeout (seconds)")
    p_start.add_argument("--gui", action="store_true", help="Also open the optional local web GUI after starting")
    p_start.add_argument("--gui-host", default="127.0.0.1", help="Optional web GUI bind address")
    p_start.add_argument("--gui-port", type=int, default=5050, help="Optional web GUI port")
    p_start.add_argument("--json", action="store_true", help="Output JSON")

    p_stop = sub.add_parser("stop", help="Stop the running server")
    p_stop.add_argument("--force", action="store_true", help="Force terminate immediately")
    p_stop.add_argument("--json", action="store_true", help="Output JSON")

    p_restart = sub.add_parser("restart", help="Restart the server (reuses saved config with optional overrides)")
    _add_server_options(p_restart, model_required=False)
    p_restart.add_argument("--force", action="store_true", help="Force terminate previous server")
    p_restart.add_argument("--no-wait", action="store_true", help="Do not wait for /health readiness")
    p_restart.add_argument("--wait-timeout", type=float, default=120.0, help="Readiness wait timeout (seconds)")
    p_restart.add_argument("--json", action="store_true", help="Output JSON")

    p_status = sub.add_parser("status", help="Show server status, OpenAI URL, and VRAM usage")
    p_status.add_argument("--json", action="store_true", help="Output JSON")

    p_logs = sub.add_parser("logs", help="Show tail of server logs")
    p_logs.add_argument("--tail", type=int, default=50, help="Number of trailing lines (default: 50)")

    p_profiles = sub.add_parser("profiles", help="List built-in engine profiles")
    p_profiles.add_argument("--json", action="store_true", help="Output JSON")

    p_gui = sub.add_parser("gui", help="Launch optional local web control GUI")
    p_gui.add_argument("--host", default="127.0.0.1", help="Bind address (default: 127.0.0.1)")
    p_gui.add_argument("--port", type=int, default=5050, help="Listen port (default: 5050)")
    p_gui.add_argument("--open", action="store_true", help="Open GUI URL in default browser")

    p_chat = sub.add_parser("chat", help="Interactive streaming chat REPL against the local server")
    p_chat.add_argument("--host", default="127.0.0.1", help="Server host (default: 127.0.0.1)")
    p_chat.add_argument("--port", type=int, default=None, help=f"Server port (default: saved or {DEFAULT_PORT})")
    p_chat.add_argument("--model", default=None, help="Model ID (default: auto-discover from /v1/models)")
    p_chat.add_argument("--system", default=None, help="Optional system prompt")
    p_chat.add_argument("--temperature", type=float, default=0.7, help="Sampling temperature (default: 0.7)")
    p_chat.add_argument("--max-tokens", type=int, default=1024, help="Max tokens per reply (default: 1024)")
    p_chat.add_argument("--no-stream", action="store_true", help="Disable SSE streaming and wait for full JSON")

    return ap


def _print_json(data: Any) -> None:
    print(json.dumps(data, indent=2))


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)

    if args.command == "profiles":
        profiles = list_profiles_data()
        if args.json:
            _print_json(profiles)
        else:
            for item in profiles:
                moe = item["moe_offload_policy"]
                if moe and moe != "none":
                    moe_str = f"{moe} ({item['moe_offload_budget_gib']} GiB)"
                else:
                    moe_str = "resident"
                print(
                    f"{item['name']:<14} ctx={item['ctx']:<7} Q{item['kv_bits']:<2} "
                    f"batch={item['max_batch']:<2} moe={moe_str}  {item['description']}"
                )
        return 0

    if args.command == "status":
        info = get_status()
        if args.json:
            _print_json(info)
        else:
            print(format_status_summary(info))
        return 0

    if args.command == "logs":
        text = read_logs(tail=args.tail)
        if text:
            sys.stdout.write(text)
            if not text.endswith("\n"):
                sys.stdout.write("\n")
        return 0

    if args.command == "stop":
        result = stop_server(force=args.force)
        if args.json:
            _print_json(result)
        else:
            print(result.get("message", "Done."))
        return 0 if result.get("ok") else 1

    if args.command == "start":
        result = start_server(
            args.model_dir,
            profile=args.profile or "auto",
            swarm_size=args.swarm_size,
            ctx=args.ctx,
            kv_bits=args.kv_bits,
            moe_policy=args.moe_policy,
            moe_budget_gib=args.moe_budget_gib,
            host=args.host or "127.0.0.1",
            port=args.port if args.port is not None else DEFAULT_PORT,
            backend=args.backend or "auto",
            model_name=args.model_name,
            max_agent_slots=args.max_agent_slots,
            agent_idle_ttl=args.agent_idle_ttl,
            enforce_agent_slots=args.enforce_agent_slots,
            max_concurrent_prefills=args.max_concurrent_prefills,
            heavy_prefill_tokens=args.heavy_prefill_tokens,
            cpu_cache_mib=args.cpu_cache_mib,
            state_cache_mib=args.state_mib,
            adaptive_capacity=args.adaptive_capacity,
            gpu_batch_oversubscription=args.gpu_batch_oversubscription,
            foreground=args.foreground,
            wait=not args.no_wait,
            wait_timeout=args.wait_timeout,
        )
        if args.json:
            _print_json(result)
        elif not args.foreground:
            if not result.get("ok") and result.get("error"):
                print(f"Error: {result['error']}", file=sys.stderr)
            print(format_status_summary(result))

        if args.gui and not args.foreground and result.get("ok"):
            from .gui import run_gui

            return run_gui(host=args.gui_host, port=args.gui_port, open_browser=False)
        return 0 if result.get("ok") else 1

    if args.command == "restart":
        saved = _load_state()
        model_dir = args.model_dir or saved.get("model_dir")
        if not model_dir:
            msg = "No saved server configuration found. Pass --model-dir to restart."
            if args.json:
                _print_json({"ok": False, "error": msg})
            else:
                print(f"Error: {msg}", file=sys.stderr)
            return 1

        cfg = {
            "model_dir": model_dir,
            "profile": args.profile if args.profile is not None else (saved.get("profile") or "auto"),
            "swarm_size": args.swarm_size if args.swarm_size is not None else saved.get("swarm_size"),
            "ctx": args.ctx if args.ctx is not None else saved.get("ctx"),
            "kv_bits": args.kv_bits if args.kv_bits is not None else saved.get("kv_bits"),
            "moe_policy": args.moe_policy if args.moe_policy is not None else saved.get("moe_policy"),
            "moe_budget_gib": args.moe_budget_gib if args.moe_budget_gib is not None else saved.get("moe_budget_gib"),
            "host": args.host if args.host is not None else (saved.get("host") or "127.0.0.1"),
            "port": args.port if args.port is not None else int(saved.get("port") or DEFAULT_PORT),
            "backend": args.backend if args.backend is not None else (saved.get("backend") or "auto"),
            "model_name": args.model_name if args.model_name is not None else saved.get("model_name"),
            "max_agent_slots": args.max_agent_slots if args.max_agent_slots is not None else saved.get("max_agent_slots"),
            "agent_idle_ttl": args.agent_idle_ttl if args.agent_idle_ttl is not None else saved.get("agent_idle_ttl"),
            "enforce_agent_slots": args.enforce_agent_slots if args.enforce_agent_slots else saved.get("enforce_agent_slots", False),
            "cpu_cache_mib": args.cpu_cache_mib if args.cpu_cache_mib is not None else saved.get("cpu_cache_mib"),
            "state_cache_mib": args.state_mib if args.state_mib is not None else saved.get("state_cache_mib"),
            "adaptive_capacity": args.adaptive_capacity if args.adaptive_capacity is not None else saved.get("adaptive_capacity"),
            "max_concurrent_prefills": (
                args.max_concurrent_prefills
                if args.max_concurrent_prefills is not None
                else saved.get("max_concurrent_prefills")
            ),
            "heavy_prefill_tokens": (
                args.heavy_prefill_tokens
                if args.heavy_prefill_tokens is not None
                else saved.get("heavy_prefill_tokens")
            ),
            "gpu_batch_oversubscription": (
                args.gpu_batch_oversubscription
                if args.gpu_batch_oversubscription is not None
                else saved.get("gpu_batch_oversubscription")
            ),
        }
        stop_res = stop_server(force=args.force)
        if not stop_res.get("ok"):
            if args.json:
                _print_json(stop_res)
            else:
                print(f"Error: {stop_res.get('message', 'Failed to stop previous server.')}", file=sys.stderr)
            return 1

        start_res = start_server(
            cfg["model_dir"],
            profile=cfg["profile"],
            swarm_size=cfg["swarm_size"],
            ctx=cfg["ctx"],
            kv_bits=cfg["kv_bits"],
            moe_policy=cfg["moe_policy"],
            moe_budget_gib=cfg["moe_budget_gib"],
            host=cfg["host"],
            port=cfg["port"],
            backend=cfg["backend"],
            model_name=cfg["model_name"],
            max_agent_slots=cfg["max_agent_slots"],
            agent_idle_ttl=cfg["agent_idle_ttl"],
            enforce_agent_slots=cfg["enforce_agent_slots"],
            cpu_cache_mib=cfg["cpu_cache_mib"],
            state_cache_mib=cfg["state_cache_mib"],
            adaptive_capacity=cfg["adaptive_capacity"],
            max_concurrent_prefills=cfg["max_concurrent_prefills"],
            heavy_prefill_tokens=cfg["heavy_prefill_tokens"],
            gpu_batch_oversubscription=cfg["gpu_batch_oversubscription"],
            foreground=False,
            wait=not args.no_wait,
            wait_timeout=args.wait_timeout,
        )
        if args.json:
            _print_json(start_res)
        else:
            if not start_res.get("ok") and start_res.get("error"):
                print(f"Error: {start_res['error']}", file=sys.stderr)
            print(format_status_summary(start_res))
        return 0 if start_res.get("ok") else 1

    if args.command == "gui":
        from .gui import run_gui

        return run_gui(host=args.host, port=args.port, open_browser=args.open)

    if args.command == "chat":
        return run_chat_repl(
            host=args.host,
            port=args.port,
            model=args.model,
            system=args.system,
            temperature=args.temperature,
            max_tokens=args.max_tokens,
            stream=not args.no_stream,
        )

    return 1


if __name__ == "__main__":
    raise SystemExit(main())
