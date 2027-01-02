#!/usr/bin/env python3
"""OpenAI / Open WebUI-compatible HTTP server with continuous-batching EXL3 engine."""
from __future__ import annotations

import argparse
import base64
import binascii
from dataclasses import dataclass
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import inspect
import io
import json
import math
import os
from pathlib import Path
import queue
import re
import signal
import socket
import sys
import threading
import time
from typing import Any
import urllib.parse
import uuid

from .adaptive_capacity import (
    AdaptiveCapacityManager,
    AdmissionDecision,
    CacheGeometry,
    HardwareSnapshot,
    auto_size_host_caches,
    discover_cache_geometry,
    discover_hardware,
)
from .adaptive_spec import AdaptiveSpeculativeController
from .adaptive_scheduler import (
    AdaptiveWorkloadScheduler,
    CooperativeChunkController,
    RequestMetadata,
    SchedulerConfig,
    TELEMETRY_SCHEMA_VERSION as ADAPTIVE_SCHEDULER_SCHEMA_VERSION,
    adaptive_scheduler_enabled,
    parse_request_metadata,
)
from .workload_estimator import RequestCostInput
from .hip_graphs import HIPGraphDecodeManager, attach_hip_graphs_to_model
from .hybrid_spec import (
    HybridDraftArbiter,
    PerStreamSpecController,
    adaptive_per_stream_depth_enabled,
    attach_hybrid_spec_to_generator,
    hybrid_spec_enabled,
    prompt_lookup_enabled,
)
from .swarm_restore import SwarmRestoreManager, attach_swarm_restore_to_generator
from .agent_slots import (
    AgentSlotTracker,
    AgentSlotsFullError,
    DEFAULT_AGENT_IDLE_TTL_S,
    DEFAULT_AGENT_SLOTS,
    chat_prefix_hashes,
    detect_ephemeral_task,
    extract_explicit_agent_id,
    extract_release_flag,
    text_prefix_hashes,
)
from .tool_parser import (
    QwenStreamParser,
    build_qwen_segments,
    format_qwen_messages,
    format_raon_messages,
    is_reasoning_enabled,
    render_qwen_ids,
    render_raon_ids,
)

MODEL_ID = "qwen4-35b-a3b-exl3"
MODEL_VARIANTS = {
    MODEL_ID: "off",
    f"{MODEL_ID}-low": "low",
    f"{MODEL_ID}-think": "high",
}


def build_allowed_models(model_aliases: list[str] | tuple[str, ...] | None = None) -> dict[str, str]:
    """Return mapping of advertised model ID -> default reasoning_effort."""
    allowed = dict(MODEL_VARIANTS)
    for alias in model_aliases or ():
        name = alias.strip()
        if name and name not in allowed:
            allowed[name] = "off"
    return allowed
MAX_BODY = 32 << 20  # 32 MiB for tool schemas + multi-turn history + 20 MiB images
MAX_IMAGE_BYTES = 20 << 20  # 20 MiB per decoded image
MIB = 1 << 20
_DATA_IMAGE_URI_RE = re.compile(r"^data:image/([a-zA-Z0-9.+-]+);base64,([A-Za-z0-9+/=\s]+)$", re.DOTALL)
_GPU = Path("/sys/class/drm/renderD128/device")

_DATA_FILES = {
    "config.json",
    "tokenizer.json",
    "tokenizer_config.json",
    "model.safetensors.index.json",
    "model-00001-of-00002.safetensors",
    "model-00002-of-00002.safetensors",
    "ngram_embedding.safetensors",
}

_SERVICE_STATUS = {
    "service": "exl3-rdna4",
    "status": "ok",
    "endpoints": [
        "/v1/models",
        "/v1/chat/completions",
        "/v1/completions",
        "/health",
        "/slots",
        "/props",
        "/metrics",
        "/v1/exl3/telemetry",
    ],
}


def validate_model(path: Path) -> None:
    files = {p.name: p for p in path.iterdir()}
    required = {"config.json", "tokenizer.json", "tokenizer_config.json", "model.safetensors.index.json"}
    if not required.issubset(files.keys()) or any(files[name].is_symlink() or not files[name].is_file() for name in required):
        raise ValueError("expected config.json, tokenizer files, and model.safetensors.index.json in model directory")
    config = json.loads(files["config.json"].read_text())
    shards = set(json.loads(files["model.safetensors.index.json"].read_text())["weight_map"].values())
    if (
        not shards
        or not shards.issubset(files.keys())
        or any(files[name].is_symlink() or not files[name].is_file() for name in shards)
        or config.get("quantization_config", {}).get("quant_method") != "exl3"
    ):
        raise ValueError("unexpected model quantization or missing EXL3 safetensors shards")


def read_free_vram_mib() -> int | None:
    try:
        total = int((_GPU / "mem_info_vram_total").read_text())
        used = int((_GPU / "mem_info_vram_used").read_text())
        return (total - used) // MIB
    except OSError:
        pass
    try:
        from .adaptive_spec import read_gpu_memory_mib

        info = read_gpu_memory_mib()
        if "vram_free_mib" in info:
            return int(info["vram_free_mib"])
    except Exception:
        pass
    return None


def read_memory_telemetry() -> dict[str, Any]:
    """Read live GPU VRAM, GTT, process RSS, and host swap counters (read-only sysfs/proc or CUDA fallback)."""
    out: dict[str, Any] = {}
    try:
        vtot = int((_GPU / "mem_info_vram_total").read_text())
        vused = int((_GPU / "mem_info_vram_used").read_text())
        out["vram_total_mib"] = round(vtot / MIB, 1)
        out["vram_used_mib"] = round(vused / MIB, 1)
        out["vram_free_mib"] = round((vtot - vused) / MIB, 1)
    except OSError:
        try:
            from .adaptive_spec import read_gpu_memory_mib

            for k in ("vram_total_mib", "vram_used_mib", "vram_free_mib"):
                info = read_gpu_memory_mib()
                if k in info:
                    out[k] = info[k]
        except Exception:
            pass
    try:
        gtot = int((_GPU / "mem_info_gtt_total").read_text())
        gused = int((_GPU / "mem_info_gtt_used").read_text())
        out["gtt_total_mib"] = round(gtot / MIB, 1)
        out["gtt_used_mib"] = round(gused / MIB, 1)
    except OSError:
        pass
    try:
        for line in Path("/proc/self/status").read_text().splitlines():
            if line.startswith("VmRSS:"):
                out["process_rss_mib"] = round(int(line.split()[1]) / 1024.0, 1)
            elif line.startswith("VmSwap:"):
                out["process_swap_mib"] = round(int(line.split()[1]) / 1024.0, 1)
    except (OSError, ValueError):
        pass
    try:
        for line in Path("/proc/vmstat").read_text().splitlines():
            if line.startswith("pswpin "):
                out["vmstat_pswpin"] = int(line.split()[1])
            elif line.startswith("pswpout "):
                out["vmstat_pswpout"] = int(line.split()[1])
    except (OSError, ValueError):
        pass
    return out


@dataclass
class RequestState:
    prompt_tokens: int = 0
    prompt_tokens_processed: int = 0
    cached_tokens: int = 0
    completion_tokens: int = 0
    decoded_tokens: int = 0
    finish_reason: str | None = None
    accepted_draft_tokens: int = 0
    rejected_draft_tokens: int = 0
    time_prefill: float = 0.0
    time_generate: float = 0.0
    error: Exception | None = None
    ram_restored: bool = False
    ssd_restored: bool = False


class RequestHandle:
    def __init__(
        self,
        job: object,
        prompt_tokens: int,
        task_id: int = 0,
        *,
        return_probs: bool = False,
        return_top_tokens: int = 0,
    ) -> None:
        self.job = job
        self.task_id = task_id
        self.slot_id: int | None = None
        self.state = RequestState(prompt_tokens=prompt_tokens)
        self.queue: queue.Queue = queue.Queue()
        self.return_probs = bool(return_probs)
        self.return_top_tokens = max(0, int(return_top_tokens))
        self.cancelled = False
        self.finished = False
        self.agent_id: str | None = None
        self.agent_turn_number: int = 1
        self._agent_released: bool = False
        self.submitted_at: float = time.monotonic()
        self.admitted_at: float | None = None
        self.estimated_uncached_tokens: int = prompt_tokens
        self.cache_tier_hint: str = "cold"
        self.is_heavy_prefill: bool = False
        self.prefill_done: bool = False
        self._page_hashes: list[bytes] | None = None
        self.scheduling_metadata: RequestMetadata | None = None
        self.max_tokens: int = 0
        self.has_tools: bool = False


def _read_proc_io_write_bytes() -> int:
    """Return physical write_bytes from /proc/self/io, or 0 if unreadable."""
    try:
        with open("/proc/self/io", "r", encoding="utf-8") as fh:
            for line in fh:
                if line.startswith("write_bytes:"):
                    return int(line.split(":", 1)[1].strip())
    except (OSError, ValueError):
        pass
    return 0


def _inspect_sig(callable_obj) -> tuple[set[str], bool]:
    if callable_obj is None:
        return set(), False
    try:
        sig = inspect.signature(callable_obj)
        names = set(sig.parameters.keys())
        has_varkw = any(p.kind == inspect.Parameter.VAR_KEYWORD for p in sig.parameters.values())
        return names, has_varkw
    except (TypeError, ValueError):
        return set(), False


def _to_flat_list(val) -> list:
    if val is None:
        return []
    if hasattr(val, "reshape") and hasattr(val, "tolist"):
        return val.reshape(-1).tolist()
    if hasattr(val, "tolist"):
        val = val.tolist()
    if isinstance(val, (list, tuple)):
        if val and isinstance(val[0], (list, tuple)):
            out: list = []
            for item in val:
                out.extend(item)
            return out
        return list(val)
    return [val]


def _to_2d_list(val) -> list[list]:
    if val is None:
        return []
    if hasattr(val, "tolist"):
        val = val.tolist()
    if not isinstance(val, (list, tuple)) or not val:
        return []
    if isinstance(val[0], (list, tuple)):
        if val[0] and isinstance(val[0][0], (list, tuple)):
            return [list(row) for row in val[0]]
        return [list(row) for row in val]
    return [list(val)]


def _parse_data_image_url(url: str):
    """Validate and decode a data:image/...;base64,... URI into an RGB PIL Image."""
    if not isinstance(url, str):
        raise ValueError("image_url.url must be a string")
    if not url.startswith("data:"):
        raise ValueError("only data:image/...;base64,... URIs are allowed for image_url")
    match = _DATA_IMAGE_URI_RE.fullmatch(url)
    if not match:
        raise ValueError("image_url.url must match data:image/<subtype>;base64,<data>")
    b64_payload = "".join(match.group(2).split())
    if not b64_payload:
        raise ValueError("image_url base64 payload must not be empty")
    if len(b64_payload) > (MAX_IMAGE_BYTES * 4 // 3 + 64):
        raise ValueError("image exceeds 20 MiB maximum size")
    try:
        raw = base64.b64decode(b64_payload, validate=True)
    except (binascii.Error, ValueError) as exc:
        raise ValueError("invalid base64 image payload") from exc
    if not raw or len(raw) > MAX_IMAGE_BYTES:
        raise ValueError("image must be between 1 byte and 20 MiB")
    from PIL import Image
    try:
        with Image.open(io.BytesIO(raw)) as img:
            img.load()
            return img.convert("RGB")
    except Exception as exc:
        raise ValueError("invalid or corrupted image data") from exc


def _extract_multimodal_messages(messages: list[dict]) -> tuple[list[dict], list, bool]:
    """Validate messages and extract any data-URI images without mutating caller input."""
    has_images = False
    images: list = []
    sanitized: list[dict] = []
    for msg in messages:
        if not isinstance(msg, dict):
            raise ValueError("each message must be an object")
        content = msg.get("content")
        if isinstance(content, list):
            new_parts: list[dict] = []
            msg_has_image = False
            for part in content:
                if not isinstance(part, dict):
                    raise ValueError("content array items must be objects")
                if part.get("type") == "image_url":
                    if msg.get("role") != "user":
                        raise ValueError("image_url content parts are only supported in user messages")
                    img_obj = part.get("image_url")
                    if not isinstance(img_obj, dict) or "url" not in img_obj:
                        raise ValueError("image_url part must contain an image_url object with 'url'")
                    images.append(_parse_data_image_url(img_obj["url"]))
                    has_images = True
                    msg_has_image = True
                    new_parts.append({"type": "text", "text": "<__image_placeholder__>"})
                else:
                    new_parts.append(part)
            if msg_has_image:
                copied = dict(msg)
                copied["content"] = new_parts
                sanitized.append(copied)
            else:
                sanitized.append(msg)
        else:
            sanitized.append(msg)
    return (sanitized if has_images else messages), images, has_images


class ContinuousBatchEngine:
    """Thread-safe continuous-batching wrapper over ExLlamaV3 Generator."""

    def __init__(
        self,
        *,
        generator,
        tokenizer,
        ctx: int,
        max_batch_size: int = 4,
        stop_ids: list | None = None,
        mtp: int = 0,
        job_cls=None,
        sampler_cls=None,
        argmax_sampler_cls=None,
        filter_cls=None,
        vision_model=None,
        vision_pinned: bool = False,
        tensor_fn=None,
        free_vram_fn=None,
        moe_shadow=None,
        moe_trace=None,
        moe_residency=None,
        hip_graphs: HIPGraphDecodeManager | None = None,
        adaptive_draft_rows: bool | None = None,
        draft_max_rows: int | None = None,
        spec_disable_at_batch: int = 0,
        prompt_lookup: bool | None = None,
        adaptive_per_stream_spec: bool | None = None,
        max_agent_slots: int | None = None,
        agent_idle_ttl_s: float = DEFAULT_AGENT_IDLE_TTL_S,
        enforce_agent_slots: bool = False,
        agent_clock: Any = None,
        max_concurrent_prefills: int = 1,
        heavy_prefill_tokens: int = 4096,
        heavy_prefill_starve_s: float = 30.0,
        adaptive_scheduler: bool | None = None,
        adaptive_capacity: bool = True,
        adaptive_max_agents: int = 12,
        gpu_batch_oversubscription: int = 4,
        cpu_cache_mib: float = 0.0,
        state_cache_mib: float = 0.0,
        kv_bits: int = 4,
        cache_geometry: CacheGeometry | None = None,
        capacity_hardware_probe: Any = None,
        capacity_clock: Any = None,
        chat_template_style: str = "qwen",
    ) -> None:
        self.generator = generator
        self.chat_template_style = chat_template_style
        self.tokenizer = tokenizer
        self.ctx = ctx
        self.max_batch_size = max_batch_size
        self.stop_ids = list(stop_ids or [])
        self.mtp = mtp
        self._job_cls = job_cls
        self._sampler_cls = sampler_cls
        self._argmax_sampler_cls = argmax_sampler_cls
        self._filter_cls = filter_cls
        self.vision_model = vision_model
        self.vision_pinned = bool(vision_pinned)
        self._tensor_fn = tensor_fn
        self._free_vram_fn = free_vram_fn or read_free_vram_mib
        self.moe_shadow = moe_shadow
        self._moe_trace = moe_trace
        self.moe_residency = moe_residency
        if hip_graphs is not None:
            self.hip_graphs: HIPGraphDecodeManager = hip_graphs
        else:
            res_pool_slots = None
            if moe_residency is not None and hasattr(moe_residency, "stats"):
                try:
                    raw_ps = moe_residency.stats().get("pool_slots")
                    if raw_ps is not None:
                        res_pool_slots = int(raw_ps)
                except Exception:
                    res_pool_slots = None
            self.hip_graphs = HIPGraphDecodeManager.from_env(
                device=None,
                moe_offload=True if moe_residency is not None else None,
                pool_slots=res_pool_slots,
            )
        self._spec_disable_at_batch = max(0, int(spec_disable_at_batch))
        self._base_draft_max_rows: int = (
            max(0, int(draft_max_rows))
            if draft_max_rows is not None
            else max(0, int(getattr(generator, "draft_max_rows", 0) or 0))
        )
        self._adaptive_draft_rows: bool = (
            os.environ.get("EXL3_ADAPTIVE_DRAFT_ROWS", "1") != "0"
            if adaptive_draft_rows is None
            else bool(adaptive_draft_rows)
        )
        self._prompt_lookup_enabled: bool = (
            prompt_lookup_enabled() if prompt_lookup is None else bool(prompt_lookup)
        )
        self._adaptive_per_stream_spec_enabled: bool = (
            adaptive_per_stream_depth_enabled()
            if adaptive_per_stream_spec is None
            else bool(adaptive_per_stream_spec)
        )
        self._hybrid_spec_enabled: bool = (
            hybrid_spec_enabled()
            or self._prompt_lookup_enabled
            or self._adaptive_per_stream_spec_enabled
        )
        self._per_stream_spec: PerStreamSpecController | None = (
            PerStreamSpecController(
                base_depth=max(0, int(mtp)),
                low_accept_threshold=0.18,
                min_dwell_steps=5,
            )
            if self._adaptive_per_stream_spec_enabled
            else None
        )
        self._hybrid_arbiter: HybridDraftArbiter | None = (
            HybridDraftArbiter(use_lookup=self._prompt_lookup_enabled)
            if (self._hybrid_spec_enabled or self._prompt_lookup_enabled)
            else None
        )
        self._spec_controller = AdaptiveSpeculativeController(
            generator,
            base_draft_max_rows=self._base_draft_max_rows,
            adaptive=self._adaptive_draft_rows,
            spec_disable_at_batch=self._spec_disable_at_batch,
            per_stream_controller=self._per_stream_spec,
        )
        self._hip_graph_hook = None
        gen_model = getattr(generator, "model", None)
        if (
            self.hip_graphs.enabled
            and gen_model is not None
            and hasattr(gen_model, "forward")
        ):
            self._hip_graph_hook = attach_hip_graphs_to_model(
                gen_model,
                self.hip_graphs,
                cache=getattr(generator, "cache", None),
                moe_residency=self.moe_residency,
            )
        self._hybrid_spec_hook = None
        if self._hybrid_spec_enabled and hasattr(generator, "iterate"):
            self._hybrid_spec_hook = attach_hybrid_spec_to_generator(
                generator,
                prompt_lookup=self._prompt_lookup_enabled,
                adaptive_per_stream=self._adaptive_per_stream_spec_enabled,
                moe_residency=self.moe_residency,
                base_draft_max_rows=self._base_draft_max_rows or None,
                base_depth=max(0, int(mtp)),
                controller=self._per_stream_spec,
                arbiter=self._hybrid_arbiter,
            )
        self._swarm_restore: SwarmRestoreManager | None = None
        if hasattr(generator, "pagetable") or hasattr(generator, "recurrent_cache"):
            self._swarm_restore = attach_swarm_restore_to_generator(generator)
        self._job_params, self._job_has_varkw = _inspect_sig(job_cls)
        self._job_accepts_decode_special = (
            "decode_special_tokens" in self._job_params or self._job_has_varkw
        )
        self._sampler_params, self._sampler_has_varkw = _inspect_sig(sampler_cls)
        tok_enc_params, tok_enc_varkw = _inspect_sig(getattr(tokenizer, "encode", None))
        self._tokenizer_accepts_embeddings = (
            "embeddings" in tok_enc_params or tok_enc_varkw
        )

        self._cond = threading.Condition()
        self._render_lock = threading.Lock()
        self._pending_submit: list[RequestHandle] = []
        self._pending_cancel: list[RequestHandle] = []
        self._active_jobs: dict[int, RequestHandle] = {}
        self._slots: list[RequestHandle | None] = [None] * max_batch_size
        self._next_task_id: int = 1
        self._prompt_tokens_total: int = 0
        self._prompt_tokens_cached_total: int = 0
        self._tokens_predicted_total: int = 0
        self._prompt_seconds_total: float = 0.0
        self._tokens_predicted_seconds_total: float = 0.0
        self._mtp_accepted_total: int = 0
        self._mtp_rejected_total: int = 0
        self._restore_count: int = 0
        self._restore_latency_ms_sum: float = 0.0
        self._restore_latency_ms_last: float = 0.0
        self._restore_latency_ms_max: float = 0.0
        self._queue_wait_ms_sum: float = 0.0
        self._prefix_lookup_ms_sum: float = 0.0
        self._kv_ram_restore_ms_sum: float = 0.0
        self._kv_ssd_restore_ms_sum: float = 0.0
        self._gdn_unstash_ms_sum: float = 0.0
        self._uncached_prefill_count: int = 0
        self._uncached_prefill_ms_sum: float = 0.0
        self._uncached_prefill_ms_last: float = 0.0
        self._ttft_count: int = 0
        self._ttft_ms_sum: float = 0.0
        self._ttft_ms_last: float = 0.0
        self._ram_restore_count: int = 0
        self._ssd_restore_count: int = 0
        init_stats = self._safe_cache_stats()
        self._last_alloc_tier_pages: int = int(init_stats.get("alloc_tier_pages", 0) or 0)
        self._last_alloc_disk_pages: int = int(init_stats.get("alloc_disk_pages", 0) or 0)
        self._startup_proc_write_bytes: int = _read_proc_io_write_bytes()
        self._closed = False
        self.max_concurrent_prefills: int = max(0, int(max_concurrent_prefills))
        self.heavy_prefill_tokens: int = max(1, int(heavy_prefill_tokens))
        self.heavy_prefill_starve_s: float = max(1.0, float(heavy_prefill_starve_s))
        self._warm_admissions_total: int = 0
        self._heavy_admissions_total: int = 0
        self._warm_bypasses_total: int = 0
        self._shared_prefix_promotions_total: int = 0
        self._sched_wait_count: int = 0
        self._sched_wait_ms_sum: float = 0.0
        self._sched_wait_ms_max: float = 0.0
        self._adaptive_scheduler_enabled: bool = (
            adaptive_scheduler_enabled()
            if adaptive_scheduler is None
            else bool(adaptive_scheduler)
        )
        base_chunk_sz = max(512, int(getattr(generator, "max_chunk_size", 2048) or 2048))
        base_cooldown = max(1, int(getattr(generator, "prefill_cooldown", 1) or 1))
        self._base_chunk_size: int = base_chunk_sz
        self._base_prefill_cooldown: int = base_cooldown
        self._consecutive_prefill_yields: int = 0
        self._adaptive_scheduler: AdaptiveWorkloadScheduler | None = (
            AdaptiveWorkloadScheduler(
                SchedulerConfig(
                    max_batch_size=max_batch_size,
                    max_concurrent_prefills=self.max_concurrent_prefills,
                    heavy_prefill_tokens=self.heavy_prefill_tokens,
                    starvation_threshold_s=self.heavy_prefill_starve_s,
                ),
                chunk_controller=CooperativeChunkController(
                    min_chunk_size=512,
                    max_chunk_size=min(4096, max(512, base_chunk_sz)),
                    uncontended_max_chunk_size=min(4096, max(512, base_chunk_sz)),
                    base_cooldown=base_cooldown,
                ),
            )
            if self._adaptive_scheduler_enabled
            else None
        )
        resolved_max_agent_slots = int(max_agent_slots) if (max_agent_slots is not None and int(max_agent_slots) > 0) else max(self.max_batch_size, DEFAULT_AGENT_SLOTS)
        tracker_kwargs: dict[str, Any] = {}
        if agent_clock is not None:
            tracker_kwargs["clock"] = agent_clock
        self.agent_slots = AgentSlotTracker(
            max_slots=resolved_max_agent_slots,
            idle_ttl_s=agent_idle_ttl_s,
            enforce=enforce_agent_slots,
            **tracker_kwargs,
        )
        geometry = cache_geometry or discover_cache_geometry(
            cache=getattr(generator, "cache", None),
            draft_cache=getattr(generator, "draft_cache", None),
            generator=generator,
            ctx=ctx,
            kv_bits=kv_bits,
            cpu_cache_mib=cpu_cache_mib,
            state_cache_mib=state_cache_mib,
            max_batch_size=max_batch_size,
            max_history=(max(4, mtp) if mtp else 0),
        )
        manual_cap = (
            int(max_agent_slots)
            if (max_agent_slots is not None and int(max_agent_slots) > 0)
            else (None if adaptive_capacity else max(self.max_batch_size, DEFAULT_AGENT_SLOTS))
        )
        self.capacity = AdaptiveCapacityManager(
            geometry=geometry,
            max_gpu_batch=max_batch_size,
            gpu_batch_oversubscription=max(1, int(gpu_batch_oversubscription)),
            manual_max_agent_slots=manual_cap,
            max_adaptive_agents=(
                int(adaptive_max_agents)
                if adaptive_max_agents is not None and int(adaptive_max_agents) > 0
                else None
            ),
            enforce=enforce_agent_slots,
            hardware_probe=capacity_hardware_probe,
            clock=capacity_clock or time.monotonic,
        )
        self._thread = threading.Thread(target=self._loop, name="exl3-gen-loop", daemon=True)
        self._thread.start()

    @property
    def max_agent_slots(self) -> int:
        return self.agent_slots.max_slots

    @property
    def agent_idle_ttl_s(self) -> float:
        return self.agent_slots.idle_ttl_s

    @property
    def enforce_agent_slots(self) -> bool:
        return self.agent_slots.enforce

    def agent_slots_summary(self) -> dict[str, Any]:
        return self.agent_slots.summary()

    def agent_slots_snapshot(self) -> dict[str, Any]:
        return self.agent_slots.snapshot()

    def capacity_snapshot(self, *, force_probe: bool = False) -> dict[str, Any]:
        snap = self.capacity.evaluate(
            self.agent_slots.records_snapshot(),
            active_gpu_slots=self.slots_processing,
            queued_requests=self.queued_requests,
            force_probe=force_probe,
        )
        if snap["mode"] == "adaptive":
            self.agent_slots.set_max_slots(snap["effective_agent_slots"])
        return snap

    def check_agent_admission(
        self,
        *,
        is_existing_agent: bool,
        estimated_prompt_tokens: int = 0,
    ) -> AdmissionDecision:
        decision = self.capacity.check_admission(
            self.agent_slots.records_snapshot(),
            is_existing_agent=is_existing_agent,
            estimated_prompt_tokens=estimated_prompt_tokens,
            active_gpu_slots=self.slots_processing,
            queued_requests=self.queued_requests,
        )
        if decision.capacity_snapshot.get("mode") == "adaptive":
            self.agent_slots.set_max_slots(decision.capacity_snapshot["effective_agent_slots"])
        return decision

    @classmethod
    def load(
        cls,
        model_dir: Path,
        *,
        ctx: int = 32768,
        kv: int = 4,
        mtp: int = 4,
        sparse_head: int = 8192,
        draft_max_rows: int = 16,
        max_batch: int = 4,
        chunk: int = 2048,
        shared_chunk: int = 256,
        prefill_cooldown: int = 1,
        cpu_cache_mib: int = 0,
        state_mib: int = 0,
        checkpoint_interval: int = 32768,
        gdn_single_fence: bool = False,
        gdn_ckpt_compress: str | None = None,
        qsa_gfx1201_tune: bool = False,
        engram_ram: bool = False,
        moe_shadow=None,
        adaptive_draft_rows: bool | None = None,
        moe_offload_policy: str = "none",
        moe_offload_budget_gib: float = 7.5,
        moe_offload_pool_slots: int | None = None,
        moe_offload_per_layer_reserved: int = 0,
        moe_offload_shadow_state: Path | None = None,
        min_free_vram_mib: int = 300,
        spec_disable_at_batch: int = 0,
        prompt_lookup: bool | None = None,
        adaptive_per_stream_spec: bool | None = None,
        vision_pinned: bool = False,
        max_agent_slots: int = 0,
        agent_idle_ttl_s: float = DEFAULT_AGENT_IDLE_TTL_S,
        enforce_agent_slots: bool = False,
        max_concurrent_prefills: int = 1,
        heavy_prefill_tokens: int = 4096,
        adaptive_scheduler: bool | None = None,
        adaptive_capacity: bool = True,
        adaptive_max_agents: int = 12,
        gpu_batch_oversubscription: int = 4,
    ) -> "ContinuousBatchEngine":
        validate_model(model_dir)
        use_offload = bool(moe_offload_policy and moe_offload_policy.lower() not in ("none", "resident", "off"))
        os.environ["EXL3_MOE_OFFLOAD"] = "1" if use_offload else "0"
        if gdn_ckpt_compress is not None:
            from .gdn_compress import normalize_compress_mode
            os.environ["EXL3_GDN_CKPT_COMPRESS"] = normalize_compress_mode(gdn_ckpt_compress)
        import torch
        from exllamav3.cache import CacheLayer_quant
        from exllamav3.cache.cache import Cache
        from exllamav3.generator.filter import LLGuidanceFilter
        from exllamav3.generator.generator import Generator
        from exllamav3.generator.job import Job
        from exllamav3.generator.sampler import ArgmaxSampler, ComboSampler
        from exllamav3.model.config import Config
        from exllamav3.model.model import Model
        from exllamav3.tokenizer.tokenizer import Tokenizer

        if not torch.cuda.is_available():
            raise RuntimeError("exl3-rdna4-server requires a ROCm or CUDA GPU runtime")
        if torch.version.hip:
            arch = getattr(torch.cuda.get_device_properties(0), "gcnArchName", "")
            if not arch.startswith("gfx1201"):
                raise RuntimeError(f"exl3-rdna4-server ROCm runtime expects gfx1201 (found {arch or 'unknown'})")
        else:
            # NVIDIA CUDA uses CUDA Graph capture in BC_GatedDeltaNetSplit::run_bszN;
            # patch 0008 records GP_conv1d_state/GP_conv1d_slots (verified on sm_89).
            # Set EXL3_ROCM_GDN_FUSE_OP3=0 to opt out if using an older wheel.
            os.environ.setdefault("EXL3_ROCM_GDN_FUSE_OP3", "1")

        config = Config.from_directory(str(model_dir))
        config.infer_params.ngram_stream_from_disk = not engram_ram
        config.infer_params.ngram_lock = False
        tokenizer = Tokenizer.from_config(config)
        stop_ids = list(dict.fromkeys([*config.eos_token_id_list, tokenizer.single_id("<|im_end|>")]))

        cache_opts = dict(
            max_num_tokens=ctx,
            max_batch_size=max_batch,
            layer_type=CacheLayer_quant,
            k_bits=kv,
            v_bits=kv,
            max_history=max(4, mtp) if mtp else 0,
        )
        dev = torch.device("cuda:0")
        load_opts = dict(device=dev, max_chunk_size=chunk, max_batch_size=max_batch)

        print(
            f"Loading Qwen4 EXL3 (ctx={ctx}, kv=Q{kv}, mtp={mtp}, max_batch={max_batch}, "
            f"draft_max_rows={draft_max_rows}, sparse_head={sparse_head}, "
            f"moe_offload={moe_offload_policy}@{moe_offload_budget_gib}G, "
            f"vision_pinned={vision_pinned})…",
            flush=True,
        )
        vision_model = None
        has_vision = bool(
            getattr(config, "vision_config", None) is not None
            or getattr(config, "vision", None) is not None
            or "vision" in getattr(config, "model_classes", {})
        )
        if vision_pinned and has_vision:
            config.infer_params.vision_pinned = True
            vision_model = Model.from_config(config, component="vision")
            vision_model.load(device=dev)

        draft_model = Model.from_config(config, component="mtp") if mtp else None
        draft_cache = (
            Cache(draft_model, **cache_opts)
            if (draft_model is not None and not use_offload)
            else None
        )
        if draft_model is not None and not draft_model.caps.get("load_with_target"):
            draft_model.load(**load_opts)

        residency_mgr = None
        if use_offload:
            from .moe_residency import MoEExpertResidencyManager, ResidencyConfig

            rcfg = ResidencyConfig(
                policy=moe_offload_policy,
                vram_budget_gib=float(moe_offload_budget_gib),
                pool_slots=moe_offload_pool_slots,
                per_layer_reserved=int(moe_offload_per_layer_reserved),
                shadow_state_path=moe_offload_shadow_state,
            )
            residency_mgr = MoEExpertResidencyManager(rcfg)

        hw_before_load = discover_hardware()
        model = Model.from_config(config, component="text")
        cache = Cache(model, **cache_opts) if not use_offload else None
        model_load_kwargs = dict(load_opts, **({"draft_model": draft_model} if draft_model is not None else {}))
        if use_offload and hasattr(residency_mgr, "streaming_load"):
            with residency_mgr.streaming_load(model, dev):
                model.load(**model_load_kwargs)
            att = residency_mgr.stats() if hasattr(residency_mgr, "stats") else {}
        else:
            model.load(**model_load_kwargs)
            if use_offload:
                att = residency_mgr.attach(model)

        if use_offload:
            print(
                f"Attached MoE residency ({att.get('policy', moe_offload_policy)} @ "
                f"{att.get('vram_budget_gib', moe_offload_budget_gib)}G): "
                f"pinned={att.get('pinned_experts', 0)} offloaded={att.get('offloaded_experts', 0)} "
                f"pool={att.get('pool_slots', 0)} reclaimed={float(att.get('vram_reclaimed_mib', 0.0)):.1f} MiB "
                f"pinned_ram={float(att.get('pinned_ram_mib', 0.0)):.1f} MiB",
                flush=True,
            )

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

        if gdn_single_fence:
            from . import gdn_restore
            gdn_restore.enable(cache)

        if qsa_gfx1201_tune or os.environ.get("EXL3_QSA_GFX1201_TUNE", "0").strip().lower() in ("1", "true", "yes", "on"):
            os.environ["EXL3_QSA_GFX1201_TUNE"] = "1"
            from . import qsa_tuner
            qsa_tuner.enable_gfx1201_qsa_tuning()

        spec = (
            dict(
                draft_model=draft_model,
                draft_cache=draft_cache,
                num_draft_tokens=mtp,
                record_draft_stats=True,
                draft_max_rows=draft_max_rows,
                sparse_draft_head=sparse_head,
            )
            if draft_model is not None
            else {}
        )
        hw_after_load = discover_hardware()
        if cpu_cache_mib == 0 or state_mib == 0:
            pre_geom = discover_cache_geometry(
                model=model,
                cache=cache,
                draft_cache=draft_cache,
                ctx=ctx,
                kv_bits=kv,
                cpu_cache_mib=cpu_cache_mib,
                state_cache_mib=state_mib,
                max_batch_size=max_batch,
                max_history=(max(4, mtp) if mtp else 0),
                vram_used_before_mib=hw_before_load.vram_used_mib,
                vram_used_after_mib=hw_after_load.vram_used_mib,
                gdn_compress_mode=gdn_ckpt_compress,
            )
            auto_cpu, auto_state = auto_size_host_caches(
                hw_after_load,
                vram_kv_pool_tokens=pre_geom.vram_kv_pool_tokens,
                host_kv_bytes_per_token=pre_geom.host_kv_bytes_per_token,
                gdn_state_bytes_per_agent=pre_geom.gdn_state_bytes_per_agent,
                has_recurrent_state=pre_geom.has_recurrent_state,
                requested_cpu_cache_mib=cpu_cache_mib,
                requested_state_mib=state_mib,
            )
            print(
                f"Auto-sized host caches from {hw_after_load.ram_available_mib:.0f} MiB free RAM: "
                f"cpu_cache_mib={cpu_cache_mib}->{auto_cpu}, state_mib={state_mib}->{auto_state}",
                flush=True,
            )
            cpu_cache_mib = auto_cpu
            state_mib = auto_state
        if os.name == "nt" and (cpu_cache_mib > 0 or state_mib > 0):
            try:
                import ctypes

                class _MEMORYSTATUSEX(ctypes.Structure):
                    _fields_ = [
                        ("dwLength", ctypes.c_ulong),
                        ("dwMemoryLoad", ctypes.c_ulong),
                        ("ullTotalPhys", ctypes.c_ulonglong),
                        ("ullAvailPhys", ctypes.c_ulonglong),
                        ("ullTotalPageFile", ctypes.c_ulonglong),
                        ("ullAvailPageFile", ctypes.c_ulonglong),
                        ("ullTotalVirtual", ctypes.c_ulonglong),
                        ("ullAvailVirtual", ctypes.c_ulonglong),
                        ("ullAvailExtendedVirtual", ctypes.c_ulonglong),
                    ]

                ms = _MEMORYSTATUSEX(dwLength=ctypes.sizeof(_MEMORYSTATUSEX))
                if ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(ms)):
                    avail_commit_mib = max(0, int(ms.ullAvailPageFile // MIB) - 1536)
                    requested_mib = max(0, cpu_cache_mib) + max(0, state_mib)
                    if requested_mib > avail_commit_mib:
                        new_state = (
                            min(state_mib, max(256, avail_commit_mib // 3))
                            if avail_commit_mib >= 256
                            else min(state_mib, avail_commit_mib)
                        )
                        new_cpu = max(0, min(cpu_cache_mib, avail_commit_mib - new_state))
                        print(
                            f"Windows commit charge low ({ms.ullAvailPageFile // MIB} MiB free); "
                            f"clamping cpu_cache_mib {cpu_cache_mib}->{new_cpu}, state_mib {state_mib}->{new_state}",
                            flush=True,
                        )
                        cpu_cache_mib = new_cpu
                        state_mib = new_state
            except Exception:
                pass
        tiers = {"cpu_cache_size": cpu_cache_mib * MIB} if cpu_cache_mib > 0 else {}
        if max_agent_slots > 0:
            resolved_max_agent_slots: int | None = max_agent_slots
        elif adaptive_capacity:
            resolved_max_agent_slots = None
        else:
            resolved_max_agent_slots = max(max_batch, DEFAULT_AGENT_SLOTS) if cpu_cache_mib > 0 else max_batch
        sched = {}
        if shared_chunk > 0:
            sched["shared_chunk_size"] = shared_chunk
        if prefill_cooldown >= 0:
            sched["prefill_cooldown"] = prefill_cooldown

        generator = Generator(
            model,
            cache,
            tokenizer,
            max_batch_size=max_batch,
            max_chunk_size=chunk,
            max_q_size=max_batch,
            pipelined_prefill=False,
            recurrent_cache_size=state_mib * MIB,
            recurrent_checkpoint_interval=checkpoint_interval,
            recurrent_checkpoint_interval_pp=checkpoint_interval,
            rolling_checkpoint=True,
            **tiers,
            **sched,
            **spec,
        )

        moe_trace = None
        if moe_shadow is not None:
            from .moe_trace import MoETrace

            moe_trace = MoETrace(
                model,
                max_rows=max(chunk, draft_max_rows, 64),
                limit_mib=64,
                slots=2,
                allow_multi_batch=True,
                ids_only=True,
            )

        discovered_geometry = discover_cache_geometry(
            model=model,
            cache=cache,
            draft_cache=draft_cache,
            generator=generator,
            ctx=ctx,
            kv_bits=kv,
            cpu_cache_mib=cpu_cache_mib,
            state_cache_mib=state_mib,
            max_batch_size=max_batch,
            max_history=(max(4, mtp) if mtp else 0),
            vram_used_before_mib=hw_before_load.vram_used_mib,
            vram_used_after_mib=hw_after_load.vram_used_mib,
            gdn_compress_mode=gdn_ckpt_compress,
        )
        engine = cls(
            generator=generator,
            tokenizer=tokenizer,
            ctx=ctx,
            max_batch_size=max_batch,
            stop_ids=stop_ids,
            mtp=mtp,
            job_cls=Job,
            sampler_cls=ComboSampler,
            argmax_sampler_cls=ArgmaxSampler,
            filter_cls=LLGuidanceFilter,
            vision_model=vision_model,
            vision_pinned=vision_pinned,
            tensor_fn=lambda ids: torch.tensor([ids], dtype=torch.long),
            moe_shadow=moe_shadow,
            moe_trace=None,
            moe_residency=residency_mgr,
            adaptive_draft_rows=adaptive_draft_rows,
            draft_max_rows=draft_max_rows,
            spec_disable_at_batch=spec_disable_at_batch,
            prompt_lookup=prompt_lookup,
            adaptive_per_stream_spec=adaptive_per_stream_spec,
            max_agent_slots=resolved_max_agent_slots,
            agent_idle_ttl_s=agent_idle_ttl_s,
            enforce_agent_slots=enforce_agent_slots,
            max_concurrent_prefills=max_concurrent_prefills,
            heavy_prefill_tokens=heavy_prefill_tokens,
            adaptive_scheduler=adaptive_scheduler,
            adaptive_capacity=adaptive_capacity,
            adaptive_max_agents=adaptive_max_agents,
            gpu_batch_oversubscription=gpu_batch_oversubscription,
            cpu_cache_mib=cpu_cache_mib,
            state_cache_mib=state_mib,
            kv_bits=kv,
            cache_geometry=discovered_geometry,
            chat_template_style=(
                "raon" if getattr(config, "architecture", "") == "Raon1NanoForCausalLM" else "qwen"
            ),
        )

        print("Warming up continuous-batching engine…", flush=True)
        for warmup_words in (500, 52):
            prompt = engine.render([{"role": "user", "content": "hello " * warmup_words}])
            handle = engine.submit(prompt, max_tokens=8, temperature=0.0, top_p=1.0)
            while handle.queue.get() is not None:
                pass
            if handle.state.error is not None:
                raise handle.state.error
        torch.cuda.synchronize()
        if residency_mgr is not None:
            residency_mgr.reset_stats()
        engine.capacity.reset_observations()
        if engine._adaptive_scheduler is not None:
            engine._adaptive_scheduler.reset_telemetry_and_calibration()
        if moe_trace is not None:
            moe_trace.begin_request()
            engine._moe_trace = moe_trace
        free = engine.free_vram_mib()
        mem = read_memory_telemetry()
        print(
            f"Free VRAM after warmup: {free} MiB "
            f"(gtt_used={mem.get('gtt_used_mib')} MiB, rss={mem.get('process_rss_mib')} MiB)",
            flush=True,
        )
        if min_free_vram_mib > 0 and free is not None and free < min_free_vram_mib:
            engine.close()
            raise RuntimeError(
                f"less than {min_free_vram_mib} MiB free VRAM after warmup ({free} MiB); reduce --ctx"
            )
        return engine

    def free_vram_mib(self) -> int | None:
        return self._free_vram_fn()

    @property
    def active_requests(self) -> int:
        with self._cond:
            return len(self._active_jobs) + len(self._pending_submit)

    @property
    def slots_processing(self) -> int:
        with self._cond:
            return len(self._active_jobs)

    @property
    def queued_requests(self) -> int:
        with self._cond:
            return len(self._pending_submit)

    @property
    def active_heavy_prefills(self) -> int:
        with self._cond:
            return sum(
                1
                for h in self._active_jobs.values()
                if h.is_heavy_prefill and not h.prefill_done
            )

    def scheduler_telemetry(self) -> dict[str, Any]:
        with self._cond:
            queued_warm = sum(1 for h in self._pending_submit if not h.is_heavy_prefill)
            queued_heavy = len(self._pending_submit) - queued_warm
            active_heavy = sum(
                1
                for h in self._active_jobs.values()
                if h.is_heavy_prefill and not h.prefill_done
            )
            return {
                "adaptive_scheduler_enabled": self._adaptive_scheduler is not None,
                "max_concurrent_prefills": self.max_concurrent_prefills,
                "heavy_prefill_tokens": self.heavy_prefill_tokens,
                "queued_requests": len(self._pending_submit),
                "queued_warm_requests": queued_warm,
                "queued_heavy_prefills": queued_heavy,
                "active_heavy_prefills": active_heavy,
                "warm_admissions_total": self._warm_admissions_total,
                "heavy_admissions_total": self._heavy_admissions_total,
                "warm_bypasses_total": self._warm_bypasses_total,
                "shared_prefix_promotions_total": self._shared_prefix_promotions_total,
                "queue_wait_ms_mean": (
                    round(self._sched_wait_ms_sum / self._sched_wait_count, 3)
                    if self._sched_wait_count > 0
                    else 0.0
                ),
                "queue_wait_ms_max": round(self._sched_wait_ms_max, 3),
            }

    def render_with_embeddings(
        self,
        messages: list[dict],
        *,
        tools: list[dict] | None = None,
        reasoning_effort: str | None = "off",
        enable_thinking: bool | None = None,
        images: list | None = None,
    ) -> tuple[Any, list]:
        if images is None:
            _, images, _ = _extract_multimodal_messages(messages)

        if not images:
            with self._render_lock:
                if self.chat_template_style == "raon":
                    raon_think = True if enable_thinking is None else bool(enable_thinking)
                    ids = render_raon_ids(
                        self.tokenizer,
                        messages,
                        tools=tools,
                        enable_thinking=raon_think,
                    )
                else:
                    ids = render_qwen_ids(
                        self.tokenizer,
                        messages,
                        tools=tools,
                        reasoning_effort=reasoning_effort,
                        enable_thinking=enable_thinking,
                    )
            prompt = self._tensor_fn(ids) if self._tensor_fn is not None else ids
            return prompt, []

        with self._render_lock:
            if self.vision_model is None:
                raise ValueError(
                    "vision_model is not loaded; start the server with --vision-pinned to enable image inputs"
                )
            embeddings = [
                self.vision_model.get_image_embeddings(self.tokenizer, img)
                for img in images
            ]
            emb_iter = iter(embeddings)
            replaced_messages: list[dict] = []
            for msg in messages:
                content = msg.get("content")
                if isinstance(content, list) and any(
                    isinstance(p, dict) and p.get("type") == "image_url" for p in content
                ):
                    new_parts = []
                    for part in content:
                        if isinstance(part, dict) and part.get("type") == "image_url":
                            emb = next(emb_iter)
                            new_parts.append({"type": "text", "text": emb.text_alias})
                        else:
                            new_parts.append(part)
                    copied = dict(msg)
                    copied["content"] = new_parts
                    replaced_messages.append(copied)
                else:
                    replaced_messages.append(msg)

            segments = build_qwen_segments(
                replaced_messages,
                tools=tools,
                reasoning_effort=reasoning_effort,
                enable_thinking=enable_thinking,
            )
            aliases = {e.text_alias: e for e in embeddings}
            split_re = re.compile(r"(" + "|".join(re.escape(k) for k in aliases) + r")")
            ids: list[int] = []
            for is_special, text in segments:
                if is_special:
                    ids.append(self.tokenizer.single_id(text))
                elif any(alias in text for alias in aliases):
                    if self._tokenizer_accepts_embeddings:
                        ids.extend(
                            self.tokenizer.encode(
                                text, encode_special_tokens=False, embeddings=embeddings
                            )[0].tolist()
                        )
                    else:
                        for part in split_re.split(text):
                            if not part:
                                continue
                            if part in aliases:
                                emb = aliases[part]
                                if hasattr(emb, "token_list_at"):
                                    ids.extend(emb.token_list_at(len(ids)))
                                elif getattr(emb, "token_list", None) is not None:
                                    ids.extend(list(emb.token_list))
                                else:
                                    ids.append(int(getattr(emb, "first_index", 0)))
                            else:
                                ids.extend(
                                    self.tokenizer.encode(part, encode_special_tokens=False)[0].tolist()
                                )
                else:
                    ids.extend(
                        self.tokenizer.encode(text, encode_special_tokens=False)[0].tolist()
                    )

        prompt = self._tensor_fn(ids) if self._tensor_fn is not None else ids
        return prompt, embeddings

    def render(
        self,
        messages: list[dict],
        *,
        tools: list[dict] | None = None,
        reasoning_effort: str | None = "off",
        enable_thinking: bool | None = None,
    ):
        prompt, _ = self.render_with_embeddings(
            messages,
            tools=tools,
            reasoning_effort=reasoning_effort,
            enable_thinking=enable_thinking,
        )
        return prompt

    def render_raw(self, prompt_text: str):
        with self._render_lock:
            ids = self.tokenizer.encode(prompt_text, encode_special_tokens=False)[0].tolist()
        if self._tensor_fn is not None:
            return self._tensor_fn(ids)
        return ids

    def _resolve_filter_cls(self):
        if self._filter_cls is not None:
            return self._filter_cls
        try:
            from exllamav3.generator.filter import LLGuidanceFilter
            return LLGuidanceFilter
        except Exception:
            return None

    def build_filters(
        self,
        *,
        response_format: dict | None = None,
        tool_choice: str | dict | None = None,
    ) -> list:
        filters: list = []
        rf_type = response_format.get("type") if isinstance(response_format, dict) else None
        if rf_type in ("json_object", "json_schema"):
            filter_cls = self._resolve_filter_cls()
            if filter_cls is None:
                raise RuntimeError("LLGuidanceFilter is not available for response_format")
            schema = (
                {"type": "object"}
                if rf_type == "json_object"
                else response_format["json_schema"]["schema"]
            )
            filters.append(filter_cls(self.tokenizer, eos_after_completed=True, json_schema=schema))
        elif isinstance(tool_choice, dict) and tool_choice.get("type") == "function":
            fn_name = tool_choice["function"]["name"]
            filter_cls = self._resolve_filter_cls()
            if filter_cls is not None:
                try:
                    tc_open = self.tokenizer.single_id("<tool_call>")
                    lark = f"start: {json.dumps(chr(10) + '<function=' + fn_name + '>' + chr(10))}"
                    filters.append(
                        filter_cls(
                            self.tokenizer,
                            trigger_token=tc_open,
                            eos_after_completed=False,
                            lark_grammar=lark,
                        )
                    )
                except (KeyError, AttributeError, ValueError, RuntimeError):
                    pass
        return filters

    def count(self, prompt) -> int:
        if hasattr(prompt, "shape"):
            return int(prompt.shape[-1])
        return len(prompt)

    def submit(
        self,
        prompt,
        *,
        max_tokens: int,
        temperature: float = 0.7,
        top_p: float = 1.0,
        top_k: int = 0,
        min_p: float = 0.0,
        repetition_penalty: float = 1.0,
        presence_penalty: float = 0.0,
        frequency_penalty: float = 0.0,
        logit_bias: dict[int, float] | None = None,
        seed: int | None = None,
        stop: list[str] | None = None,
        filters: list | None = None,
        embeddings: list | None = None,
        return_probs: bool = False,
        return_top_tokens: int = 0,
        agent_id: str | None = None,
        scheduling_metadata: RequestMetadata | None = None,
        has_tools: bool = False,
    ) -> RequestHandle:
        prompt_tokens = self.count(prompt)
        if prompt_tokens + max_tokens + 1 > self.ctx:
            raise ValueError(f"prompt plus max_tokens exceeds {self.ctx}-token context")

        stop_conditions = list(self.stop_ids)
        if stop:
            stop_conditions.extend(stop)

        has_penalties_or_bias = (
            presence_penalty != 0.0
            or frequency_penalty != 0.0
            or repetition_penalty != 1.0
            or bool(logit_bias)
        )
        if temperature == 0.0 and not has_penalties_or_bias and self._argmax_sampler_cls is not None:
            sampler = self._argmax_sampler_cls()
        elif self._sampler_cls is not None:
            sampler_kwargs: dict[str, Any] = {"temperature": temperature, "top_p": top_p}
            optional_sampler_args = {
                "top_k": top_k,
                "min_p": min_p,
                "rep_p": repetition_penalty,
                "pres_p": presence_penalty,
                "freq_p": frequency_penalty,
                "logit_bias": logit_bias,
            }
            for key, val in optional_sampler_args.items():
                if key in self._sampler_params or self._sampler_has_varkw:
                    sampler_kwargs[key] = val
            sampler = self._sampler_cls(**sampler_kwargs)
        else:
            sampler = None

        job_kwargs: dict[str, Any] = dict(
            input_ids=prompt,
            max_new_tokens=max_tokens,
            sampler=sampler,
            stop_conditions=stop_conditions,
        )
        if self._job_accepts_decode_special:
            job_kwargs["decode_special_tokens"] = True
        if seed is not None and ("seed" in self._job_params or self._job_has_varkw):
            job_kwargs["seed"] = seed
        if filters and ("filters" in self._job_params or self._job_has_varkw):
            job_kwargs["filters"] = list(filters)
        if embeddings and ("embeddings" in self._job_params or self._job_has_varkw):
            job_kwargs["embeddings"] = list(embeddings)
        if return_probs and ("return_probs" in self._job_params or self._job_has_varkw):
            job_kwargs["return_probs"] = True
        if return_top_tokens > 0 and ("return_top_tokens" in self._job_params or self._job_has_varkw):
            job_kwargs["return_top_tokens"] = int(return_top_tokens)

        job = self._job_cls(**job_kwargs)
        handle = RequestHandle(
            job=job,
            prompt_tokens=prompt_tokens,
            return_probs=return_probs,
            return_top_tokens=return_top_tokens,
        )
        handle.agent_id = agent_id
        handle.agent_turn_number = max(1, self.agent_slots.get_agent_turns(agent_id)) if agent_id else 1
        handle.scheduling_metadata = scheduling_metadata
        handle.max_tokens = max_tokens
        handle.has_tools = bool(has_tools)
        if self._swarm_restore is not None:
            pre_hashes = self._swarm_restore.precompute_job_hashes(job)
            if pre_hashes:
                handle._page_hashes = pre_hashes
        prev_ctx = self.agent_slots.get_agent_context_tokens(agent_id)
        same_agent_cached = prev_ctx if (prev_ctx > 0 and prompt_tokens >= prev_ctx) else 0
        prefix_cached, prefix_tier = self._classify_cached_prefix(job, handle=handle)
        cached_est = max(same_agent_cached, prefix_cached)
        est_uncached = max(0, prompt_tokens - cached_est)
        handle.estimated_uncached_tokens = est_uncached
        handle.is_heavy_prefill = est_uncached >= self.heavy_prefill_tokens
        if not handle.is_heavy_prefill:
            handle.cache_tier_hint = prefix_tier if prefix_cached > 0 else ("vram_hot" if same_agent_cached > 0 else "cold")
        else:
            handle.cache_tier_hint = "cold"
        handle.submitted_at = time.monotonic()
        with self._cond:
            if self._closed:
                raise RuntimeError("engine is closed")
            handle.task_id = self._next_task_id
            self._next_task_id += 1
            if self._adaptive_scheduler is not None:
                meta = scheduling_metadata or RequestMetadata(agent_id=agent_id)
                self._adaptive_scheduler.register_request(
                    RequestCostInput(
                        request_id=handle.task_id,
                        prompt_tokens=prompt_tokens,
                        uncached_tokens=est_uncached,
                        max_tokens=max_tokens,
                        cache_tier=handle.cache_tier_hint,
                        agent_id=agent_id or meta.agent_id,
                        workload_type=meta.workload_type,
                        expected_output_tokens=meta.expected_output_tokens,
                        active_batch_size=max(1, len(self._active_jobs) + 1),
                        memory_pressure=self._current_memory_pressure(),
                        has_tools=bool(has_tools),
                        latency_sensitive=meta.latency_sensitive,
                    ),
                    meta,
                    now=handle.submitted_at,
                )
            self._pending_submit.append(handle)
            self._cond.notify()
        return handle

    def cancel(self, handle: RequestHandle) -> None:
        if handle is None or handle.finished:
            return
        with self._cond:
            handle.cancelled = True
            self._pending_cancel.append(handle)
            self._cond.notify()

    def close(self) -> None:
        with self._cond:
            self._closed = True
            pending = list(self._pending_submit)
            self._pending_submit.clear()
            for h in pending:
                h.cancelled = True
                h.finished = True
                if self._adaptive_scheduler is not None:
                    self._adaptive_scheduler.cancel_request(h.task_id)
                slot_id = h.slot_id
                if slot_id is not None and self._slots[slot_id] is h:
                    self._slots[slot_id] = None
                    h.slot_id = None
                if h.agent_id is not None and not h._agent_released:
                    h._agent_released = True
                    self.agent_slots.finish_request(h.agent_id, slot_id=slot_id)
                h.queue.put(None)
            for h in self._active_jobs.values():
                h.cancelled = True
                self._pending_cancel.append(h)
            self._cond.notify_all()
        if self._thread.is_alive():
            self._thread.join(timeout=5.0)
        if self._moe_trace is not None:
            if hasattr(self._moe_trace, "finish"):
                self._moe_trace.finish()
            self._drain_moe_trace(0)
        if self._hip_graph_hook is not None:
            try:
                self._hip_graph_hook.detach()
            except Exception:
                pass
        if self._hybrid_spec_hook is not None:
            try:
                self._hybrid_spec_hook.detach()
            except Exception:
                pass
        if self._swarm_restore is not None:
            try:
                self._swarm_restore.detach()
            except Exception:
                pass
        if self.moe_shadow is not None:
            self.moe_shadow.stop()

    def _drain_moe_trace(self, active_count: int) -> None:
        if self._moe_trace is None or self.moe_shadow is None:
            return
        try:
            if hasattr(self._moe_trace, "_drain"):
                self._moe_trace._drain()
            records = list(self._moe_trace.records)
            self._moe_trace.records.clear()
            if hasattr(self._moe_trace, "accounted_bytes"):
                self._moe_trace.accounted_bytes = 0
            if not records:
                return
            is_spec = self.mtp > 0 and any(
                r.get("phase") == "decode" and len(r.get("experts", [])) > 1 for r in records
            )
            self.moe_shadow.submit_batch(
                records,
                active_requests=active_count,
                is_speculative=is_spec,
            )
        except Exception as exc:
            print(f"[moe-shadow] trace drain warning: {exc}", file=sys.stderr, flush=True)

    def _finish_handle(self, handle: RequestHandle) -> None:
        with self._cond:
            slot_id = handle.slot_id
            if slot_id is not None and self._slots[slot_id] is handle:
                self._slots[slot_id] = None
                handle.slot_id = None
        if handle.agent_id is not None and not handle._agent_released:
            handle._agent_released = True
            self.agent_slots.finish_request(
                handle.agent_id,
                slot_id=slot_id,
                prompt_tokens=handle.state.prompt_tokens,
                decoded_tokens=handle.state.decoded_tokens,
                cached_tokens=handle.state.cached_tokens,
                ram_restored=handle.state.ram_restored,
                ssd_restored=handle.state.ssd_restored,
            )
        handle.finished = True
        handle.queue.put(None)

    def slots_snapshot(self) -> list[dict]:
        with self._cond:
            result: list[dict] = []
            for i in range(self.max_batch_size):
                h = self._slots[i]
                if h is not None:
                    result.append(
                        {
                            "id": i,
                            "id_task": h.task_id,
                            "is_processing": True,
                            "n_ctx": self.ctx,
                            "n_prompt_tokens": h.state.prompt_tokens,
                            "n_prompt_tokens_processed": h.state.prompt_tokens_processed,
                            "next_token": [{"n_decoded": h.state.decoded_tokens}],
                        }
                    )
                else:
                    result.append(
                        {
                            "id": i,
                            "id_task": -1,
                            "is_processing": False,
                            "n_ctx": self.ctx,
                            "n_prompt_tokens": 0,
                            "n_prompt_tokens_processed": 0,
                            "next_token": [{"n_decoded": 0}],
                        }
                    )
            return result

    def _safe_cache_stats(self) -> dict:
        fn = getattr(self.generator, "get_cache_stats", None)
        if not callable(fn):
            return {}
        try:
            res = fn()
            return res if isinstance(res, dict) else {}
        except Exception:
            return {}

    def exl3_telemetry(self) -> dict:
        """Return comprehensive EXL3-specific telemetry across all 6 metric groups."""
        stats = self._safe_cache_stats()
        alloc_prompt = int(stats.get("alloc_prompt_pages", 0) or 0)
        alloc_cached = int(stats.get("alloc_cached_pages", 0) or 0)
        alloc_tier = int(stats.get("alloc_tier_pages", 0) or 0)
        alloc_disk = int(stats.get("alloc_disk_pages", 0) or 0)
        vram_pages = max(0, alloc_cached - alloc_tier)
        ram_pages = max(0, alloc_tier - alloc_disk)
        ssd_pages = max(0, alloc_disk)

        with self._cond:
            prompt_tokens_total = self._prompt_tokens_total
            prompt_tokens_cached_total = self._prompt_tokens_cached_total
            restore_count = self._restore_count
            restore_sum = self._restore_latency_ms_sum
            restore_last = self._restore_latency_ms_last
            restore_max = self._restore_latency_ms_max
            queue_wait_sum = self._queue_wait_ms_sum
            prefix_lookup_sum = self._prefix_lookup_ms_sum
            kv_ram_restore_sum = self._kv_ram_restore_ms_sum
            kv_ssd_restore_sum = self._kv_ssd_restore_ms_sum
            gdn_unstash_sum = self._gdn_unstash_ms_sum
            uncached_prefill_count = self._uncached_prefill_count
            uncached_prefill_sum = self._uncached_prefill_ms_sum
            uncached_prefill_last = self._uncached_prefill_ms_last
            ttft_count = self._ttft_count
            ttft_sum = self._ttft_ms_sum
            ttft_last = self._ttft_ms_last
            ram_restore_count = self._ram_restore_count
            ssd_restore_count = self._ssd_restore_count
            mtp_accepted = self._mtp_accepted_total
            mtp_rejected = self._mtp_rejected_total

        total_prompt = prompt_tokens_total + prompt_tokens_cached_total
        cache_payload = {
            "vram_hit_rate": (vram_pages / alloc_prompt) if alloc_prompt > 0 else None,
            "ram_hit_rate": (ram_pages / alloc_prompt) if alloc_prompt > 0 else None,
            "ssd_hit_rate": (ssd_pages / alloc_prompt) if alloc_prompt > 0 else None,
            "alloc_prompt_pages": alloc_prompt,
            "alloc_cached_pages": alloc_cached,
            "alloc_tier_pages": alloc_tier,
            "alloc_disk_pages": alloc_disk,
            "cached_tokens": int(stats.get("cached_tokens", 0) or 0),
            "tier_cached_tokens": int(stats.get("tier_cached_tokens", 0) or 0),
            "disk_cached_tokens": int(stats.get("disk_cached_tokens", 0) or 0),
            "overall_cached_token_rate": (
                (prompt_tokens_cached_total / total_prompt) if total_prompt > 0 else None
            ),
        }

        context_restore_payload = {
            "restore_count": restore_count,
            "restore_latency_ms_last": restore_last if restore_count > 0 else 0.0,
            "restore_latency_ms_mean": (restore_sum / restore_count) if restore_count > 0 else 0.0,
            "restore_latency_ms_max": restore_max if restore_count > 0 else 0.0,
            "queue_wait_ms_mean": (queue_wait_sum / restore_count) if restore_count > 0 else 0.0,
            "prefix_lookup_ms_mean": (prefix_lookup_sum / restore_count) if restore_count > 0 else 0.0,
            "kv_ram_restore_ms_mean": (kv_ram_restore_sum / restore_count) if restore_count > 0 else 0.0,
            "kv_ssd_restore_ms_mean": (kv_ssd_restore_sum / restore_count) if restore_count > 0 else 0.0,
            "gdn_unstash_ms_mean": (gdn_unstash_sum / restore_count) if restore_count > 0 else 0.0,
            "uncached_prefill_ms_last": uncached_prefill_last if uncached_prefill_count > 0 else 0.0,
            "uncached_prefill_ms_mean": (
                (uncached_prefill_sum / uncached_prefill_count) if uncached_prefill_count > 0 else 0.0
            ),
            "ttft_ms_last": ttft_last if ttft_count > 0 else 0.0,
            "ttft_ms_mean": (ttft_sum / ttft_count) if ttft_count > 0 else 0.0,
            "ram_restore_count": ram_restore_count,
            "ssd_restore_count": ssd_restore_count,
        }

        mtp_total = mtp_accepted + mtp_rejected
        mtp_payload = {
            "mtp_depth": self.mtp,
            "mtp_accepted_total": mtp_accepted,
            "mtp_rejected_total": mtp_rejected,
            "mtp_acceptance_rate": (mtp_accepted / mtp_total) if mtp_total > 0 else None,
        }

        if self.moe_shadow is not None:
            summary = self.moe_shadow.summary()
            overall = (summary.get("workloads") or {}).get("overall") or summary
            hits = int(overall.get("prediction_hits", 0) or 0)
            misses = int(overall.get("prediction_misses", 0) or 0)
            pred_total = int(overall.get("total_predicted", 0) or 0)
            precision = overall.get("precision")
            if precision is None and pred_total > 0:
                precision = hits / pred_total
            elif precision is None and (hits + misses) > 0:
                precision = hits / (hits + misses)
            miss_rate = (1.0 - precision) if precision is not None else None
            moe_payload = {
                "enabled": bool(summary.get("enabled", True)),
                "passive_shadow_only": True,
                "total_dispatches": int(summary.get("total_dispatches", overall.get("dispatches", 0)) or 0),
                "prediction_hits": hits,
                "prediction_misses": misses,
                "prediction_hit_rate": precision,
                "prediction_miss_rate": miss_rate,
                "selection_recall": overall.get("recall"),
                "unexpected_activations": int(overall.get("unexpected_activations", 0) or 0),
                "cold_activations": int(overall.get("cold_activations", 0) or 0),
            }
            simulators = summary.get("simulators") or {}
            if isinstance(simulators, dict):
                if "pcie_gbps" in simulators:
                    moe_payload["pcie_gbps"] = simulators["pcie_gbps"]
                budgets_list = simulators.get("budgets")
                if isinstance(budgets_list, list):
                    for b in budgets_list:
                        if isinstance(b, dict) and abs(float(b.get("budget_gib", 0)) - 8.0) < 0.01:
                            pols = b.get("policies") or {}
                            if isinstance(pols.get("lru"), dict) and "hit_rate" in pols["lru"]:
                                moe_payload["lru_hit_rate"] = pols["lru"]["hit_rate"]
                            if isinstance(pols.get("static_freq"), dict) and "hit_rate" in pols["static_freq"]:
                                moe_payload["static_freq_hit_rate"] = pols["static_freq"]["hit_rate"]
                            break
                sim_8g = (
                    simulators.get("8GiB")
                    or simulators.get("8.0GiB")
                    or simulators.get("8")
                )
                if isinstance(sim_8g, dict):
                    if "lru_hit_rate" in sim_8g:
                        moe_payload["lru_hit_rate"] = sim_8g["lru_hit_rate"]
                    if "static_freq_hit_rate" in sim_8g:
                        moe_payload["static_freq_hit_rate"] = sim_8g["static_freq_hit_rate"]
                    if "pcie_gbps" in sim_8g:
                        moe_payload["pcie_gbps"] = sim_8g["pcie_gbps"]

            overhead = summary.get("overhead") or {}
            queue = summary.get("queue") or {}
            overhead_payload = {
                "subprocess_mode": bool(overhead.get("subprocess_mode", False)),
                "enqueue_time_ms_mean": float(overhead.get("enqueue_time_ms_mean", 0.0) or 0.0),
                "enqueue_time_ms_max": float(overhead.get("enqueue_time_ms_max", 0.0) or 0.0),
                "process_time_ms_mean": float(overhead.get("process_time_ms_mean", 0.0) or 0.0),
                "dropped_batches": int(queue.get("dropped_batches", 0) or 0),
                "estimated_ram_mib": float(overhead.get("estimated_ram_mib", 0.0) or 0.0),
            }
            shadow_disk_bytes = int(getattr(self.moe_shadow, "disk_bytes_written", 0) or 0)
        else:
            moe_payload = {"enabled": False, "passive_shadow_only": True}
            overhead_payload = {
                "subprocess_mode": False,
                "enqueue_time_ms_mean": 0.0,
                "enqueue_time_ms_max": 0.0,
                "process_time_ms_mean": 0.0,
                "dropped_batches": 0,
                "estimated_ram_mib": 0.0,
            }
            shadow_disk_bytes = 0

        proc_written = max(0, _read_proc_io_write_bytes() - self._startup_proc_write_bytes)
        kv_disk_used = int(stats.get("disk_used_bytes", 0) or 0)
        total_ssd_bytes = max(proc_written, shadow_disk_bytes + kv_disk_used)
        ssd_payload = {
            "process_ssd_bytes_written": proc_written,
            "shadow_disk_bytes_written": shadow_disk_bytes,
            "kv_disk_used_bytes": kv_disk_used,
            "total_ssd_bytes_written": total_ssd_bytes,
            "total_ssd_mib_written": round(total_ssd_bytes / (1024**2), 4),
        }

        residency_payload = (
            {"enabled": True, **self.moe_residency.stats()}
            if self.moe_residency is not None
            else {"enabled": False}
        )
        from .gdn_compress import get_compression_stats
        from .qsa_tuner import get_qsa_tuner_telemetry
        cap_snap = self.capacity_snapshot()
        hybrid_payload: dict[str, Any] = {
            "enabled": self._hybrid_spec_enabled,
            "prompt_lookup_enabled": self._prompt_lookup_enabled,
            "adaptive_per_stream_spec_enabled": self._adaptive_per_stream_spec_enabled,
            "attached": bool(self._hybrid_spec_hook is not None and self._hybrid_spec_hook.attached),
            "per_stream": (
                self._per_stream_spec.telemetry()
                if self._per_stream_spec is not None
                else None
            ),
            "arbiter": (
                self._hybrid_arbiter.telemetry()
                if self._hybrid_arbiter is not None
                else None
            ),
        }
        if self._hybrid_spec_hook is not None:
            hook_telem = self._hybrid_spec_hook.telemetry()
            hybrid_payload.update(hook_telem)
            hybrid_payload["enabled"] = self._hybrid_spec_enabled
            hybrid_payload["prompt_lookup_enabled"] = self._prompt_lookup_enabled
            hybrid_payload["adaptive_per_stream_spec_enabled"] = self._adaptive_per_stream_spec_enabled
        return {
            "cache": cache_payload,
            "context_restore": context_restore_payload,
            "mtp": mtp_payload,
            "moe_predictor": moe_payload,
            "predictor_overhead": overhead_payload,
            "ssd_writes": ssd_payload,
            "moe_residency": residency_payload,
            "gdn_compress": get_compression_stats(),
            "hip_graphs": self.hip_graphs.telemetry(),
            "qsa_tuner": get_qsa_tuner_telemetry(),
            "memory": read_memory_telemetry(),
            "agent_slots": self.agent_slots_summary(),
            "scheduler": self.scheduler_telemetry(),
            "adaptive_scheduler": (
                self._adaptive_scheduler.telemetry_snapshot(
                    persistent_agents_override=self.agent_slots_summary().get("occupied")
                )
                if self._adaptive_scheduler is not None
                else {
                    "schema_version": ADAPTIVE_SCHEDULER_SCHEMA_VERSION,
                    "enabled": False,
                }
            ),
            "capacity": cap_snap,
            "hybrid_spec": hybrid_payload,
            "swarm_restore": (
                self._swarm_restore.telemetry()
                if self._swarm_restore is not None
                else {"attached": False}
            ),
        }

    def metrics_prometheus(self) -> str:
        with self._cond:
            prompt_tokens_total = self._prompt_tokens_total
            prompt_tokens_cached_total = self._prompt_tokens_cached_total
            tokens_predicted_total = self._tokens_predicted_total
            prompt_seconds_total = self._prompt_seconds_total
            tokens_predicted_seconds_total = self._tokens_predicted_seconds_total
        prompt_tps = (
            prompt_tokens_total / prompt_seconds_total if prompt_seconds_total > 0 else 0.0
        )
        predicted_tps = (
            tokens_predicted_total / tokens_predicted_seconds_total
            if tokens_predicted_seconds_total > 0
            else 0.0
        )
        lines = [
            "# TYPE llamacpp:prompt_tokens_total counter",
            f"llamacpp:prompt_tokens_total {prompt_tokens_total}",
            "# TYPE llamacpp:prompt_tokens_cached_total counter",
            f"llamacpp:prompt_tokens_cached_total {prompt_tokens_cached_total}",
            "# TYPE llamacpp:tokens_predicted_total counter",
            f"llamacpp:tokens_predicted_total {tokens_predicted_total}",
            "# TYPE llamacpp:prompt_seconds_total counter",
            f"llamacpp:prompt_seconds_total {prompt_seconds_total:.6f}",
            "# TYPE llamacpp:tokens_predicted_seconds_total counter",
            f"llamacpp:tokens_predicted_seconds_total {tokens_predicted_seconds_total:.6f}",
            "# TYPE llamacpp:prompt_tokens_seconds gauge",
            f"llamacpp:prompt_tokens_seconds {prompt_tps:.3f}",
            "# TYPE llamacpp:predicted_tokens_seconds gauge",
            f"llamacpp:predicted_tokens_seconds {predicted_tps:.3f}",
        ]
        tel = self.exl3_telemetry()
        cache = tel["cache"]
        restore = tel["context_restore"]
        mtp = tel["mtp"]
        moe = tel["moe_predictor"]
        ovh = tel["predictor_overhead"]
        ssd = tel["ssd_writes"]

        def _num(val, default=0.0):
            return float(val) if val is not None else default

        lines.extend(
            [
                "# TYPE exl3:cache_vram_hit_rate gauge",
                f"exl3:cache_vram_hit_rate {_num(cache['vram_hit_rate']):.6f}",
                "# TYPE exl3:cache_ram_hit_rate gauge",
                f"exl3:cache_ram_hit_rate {_num(cache['ram_hit_rate']):.6f}",
                "# TYPE exl3:cache_ssd_hit_rate gauge",
                f"exl3:cache_ssd_hit_rate {_num(cache['ssd_hit_rate']):.6f}",
                "# TYPE exl3:context_restore_ms_last gauge",
                f"exl3:context_restore_ms_last {restore['restore_latency_ms_last']:.3f}",
                "# TYPE exl3:context_restore_ms_mean gauge",
                f"exl3:context_restore_ms_mean {restore['restore_latency_ms_mean']:.3f}",
                "# TYPE exl3:mtp_acceptance_rate gauge",
                f"exl3:mtp_acceptance_rate {_num(mtp['mtp_acceptance_rate']):.6f}",
                "# TYPE exl3:mtp_accepted_total counter",
                f"exl3:mtp_accepted_total {mtp['mtp_accepted_total']}",
                "# TYPE exl3:mtp_rejected_total counter",
                f"exl3:mtp_rejected_total {mtp['mtp_rejected_total']}",
                "# TYPE exl3:moe_predictor_hit_rate gauge",
                f"exl3:moe_predictor_hit_rate {_num(moe.get('prediction_hit_rate')):.6f}",
                "# TYPE exl3:moe_predictor_miss_rate gauge",
                f"exl3:moe_predictor_miss_rate {_num(moe.get('prediction_miss_rate')):.6f}",
                "# TYPE exl3:moe_predictor_enqueue_ms_mean gauge",
                f"exl3:moe_predictor_enqueue_ms_mean {ovh['enqueue_time_ms_mean']:.3f}",
                "# TYPE exl3:moe_predictor_ram_mib gauge",
                f"exl3:moe_predictor_ram_mib {ovh['estimated_ram_mib']:.3f}",
                "# TYPE exl3:moe_predictor_dropped_batches counter",
                f"exl3:moe_predictor_dropped_batches {ovh['dropped_batches']}",
                "# TYPE exl3:ssd_bytes_written_total counter",
                f"exl3:ssd_bytes_written_total {ssd['total_ssd_bytes_written']}",
            ]
        )
        agent_summary = self.agent_slots_summary()
        cap = tel.get("capacity") or {}
        pressure_map = {"nominal": 0, "elevated": 1, "high": 2, "critical": 3}
        pressure_val = pressure_map.get(str(cap.get("pressure_level", "nominal")), 0)
        cap_hw = cap.get("hardware") or {}
        lines.extend(
            [
                "# TYPE exl3:agent_slots_total gauge",
                f"exl3:agent_slots_total {agent_summary.get('total', 0)}",
                "# TYPE exl3:agent_slots_occupied gauge",
                f"exl3:agent_slots_occupied {agent_summary.get('occupied', 0)}",
                "# TYPE exl3:agent_slots_processing gauge",
                f"exl3:agent_slots_processing {agent_summary.get('processing', 0)}",
                "# TYPE exl3:agent_slots_warm gauge",
                f"exl3:agent_slots_warm {agent_summary.get('warm', 0)}",
                "# TYPE exl3:agent_slots_available gauge",
                f"exl3:agent_slots_available {agent_summary.get('available', 0)}",
                "# TYPE exl3:agent_slots_oversubscribed gauge",
                f"exl3:agent_slots_oversubscribed {agent_summary.get('oversubscribed', 0)}",
                "# TYPE exl3:capacity_recommended_agent_slots gauge",
                f"exl3:capacity_recommended_agent_slots {cap.get('recommended_agent_slots', 0)}",
                "# TYPE exl3:capacity_available_agent_slots gauge",
                f"exl3:capacity_available_agent_slots {cap.get('available_agent_slots', 0)}",
                "# TYPE exl3:capacity_projected_context_mib gauge",
                f"exl3:capacity_projected_context_mib {float(cap.get('projected_context_mib', 0.0) or 0.0):.2f}",
                "# TYPE exl3:capacity_ram_available_mib gauge",
                f"exl3:capacity_ram_available_mib {float(cap_hw.get('ram_available_mib', 0.0) or 0.0):.1f}",
                "# TYPE exl3:capacity_pressure_level gauge",
                f"exl3:capacity_pressure_level {pressure_val}",
                "# TYPE exl3:capacity_deferrals_total counter",
                f"exl3:capacity_deferrals_total {cap.get('deferrals_total', 0)}",
                "# TYPE exl3:capacity_evictions_detected_total counter",
                f"exl3:capacity_evictions_detected_total {cap.get('evictions_detected_total', 0)}",
            ]
        )
        return "\n".join(lines) + "\n"

    def _token_piece(self, tok_id: int, fallback: str = "") -> str:
        fn = getattr(self.tokenizer, "get_id_to_piece_list", None)
        if callable(fn):
            try:
                pieces = fn(True)
                if 0 <= tok_id < len(pieces):
                    return pieces[tok_id]
            except Exception:
                pass
        dec = getattr(self.tokenizer, "decode", None)
        if callable(dec):
            try:
                out = dec([tok_id], decode_special_tokens=True)
                if isinstance(out, (list, tuple)):
                    return str(out[0]) if out else fallback
                if isinstance(out, str):
                    return out
            except TypeError:
                try:
                    out = dec([tok_id])
                    if isinstance(out, (list, tuple)):
                        return str(out[0]) if out else fallback
                    if isinstance(out, str):
                        return out
                except Exception:
                    pass
            except Exception:
                pass
        id_map = getattr(self.tokenizer, "id_to_piece", None)
        if isinstance(id_map, dict) and tok_id in id_map:
            return str(id_map[tok_id])
        if isinstance(id_map, (list, tuple)) and 0 <= tok_id < len(id_map):
            return str(id_map[tok_id])
        controls = getattr(self.tokenizer, "controls", None)
        if isinstance(controls, dict):
            for piece, cid in controls.items():
                if cid == tok_id:
                    return piece
        return fallback if fallback else f"token_{tok_id}"

    def _extract_step_logprobs(
        self,
        event: dict,
        text: str,
        raw_text: str,
        return_top_tokens: int,
    ) -> list[dict]:
        tok_ids = [int(x) for x in _to_flat_list(event.get("token_ids"))]
        tok_probs = [float(x) for x in _to_flat_list(event.get("token_probs"))]
        if not tok_probs:
            return []
        top_k_toks = _to_2d_list(event.get("top_k_tokens"))
        top_k_probs = _to_2d_list(event.get("top_k_probs"))
        if text != raw_text and tok_ids and self.stop_ids:
            while tok_ids and len(tok_probs) > 0 and tok_ids[-1] in self.stop_ids:
                tok_ids.pop()
                tok_probs.pop()
                if top_k_toks and len(top_k_toks) > len(tok_probs):
                    top_k_toks.pop()
                if top_k_probs and len(top_k_probs) > len(tok_probs):
                    top_k_probs.pop()
        n_toks = len(tok_probs)
        entries: list[dict] = []
        for i in range(n_toks):
            tid = tok_ids[i] if i < len(tok_ids) else None
            fallback = text if n_toks == 1 else ""
            tok_str = self._token_piece(tid, fallback=fallback) if tid is not None else fallback
            prob = tok_probs[i]
            lp = math.log(max(prob, 1e-38))
            top_list: list[dict] = []
            if return_top_tokens > 0 and i < len(top_k_toks) and i < len(top_k_probs):
                for ktid, kp in zip(
                    top_k_toks[i][:return_top_tokens],
                    top_k_probs[i][:return_top_tokens],
                ):
                    kstr = self._token_piece(int(ktid))
                    top_list.append(
                        {
                            "token": kstr,
                            "logprob": math.log(max(float(kp), 1e-38)),
                            "bytes": list(kstr.encode("utf-8")),
                        }
                    )
            entries.append(
                {
                    "token": tok_str,
                    "logprob": lp,
                    "bytes": list(tok_str.encode("utf-8")),
                    "top_logprobs": top_list,
                }
            )
        return entries

    def _update_adaptive_draft_rows(self, active_jobs: int) -> None:
        """Adapt draft_max_rows / speculative drafting by live batch concurrency."""
        if (
            self._hybrid_spec_hook is not None
            and self._hybrid_spec_hook.attached
            and not (self._spec_disable_at_batch > 0 and active_jobs >= self._spec_disable_at_batch)
        ):
            return
        self._spec_controller.update(active_jobs)

    def _classify_cached_prefix(
        self,
        job,
        *,
        handle: RequestHandle | None = None,
    ) -> tuple[int, str]:
        """Read-only probe of cached prefix tokens and cache tier (``vram_hot``, ``ram_warm``, ``cold``).

        Probes live ``pagetable`` (VRAM referenced/unreferenced pages + CPU
        RAM/disk tier) and ``recurrent_cache`` checkpoints without mutating
        ``pagetable`` or ``job``. On hybrid models with a ``recurrent_cache``,
        only prefixes backed by a matching recurrent checkpoint are counted as
        reusable.
        """
        try:
            pagetable = getattr(self.generator, "pagetable", None)
            if pagetable is None:
                return 0, "cold"

            try:
                from exllamav3.constants import PAGE_SIZE as _EXL_PAGE_SIZE
                page_size = int(_EXL_PAGE_SIZE)
            except Exception:
                page_size = 256
            if page_size <= 0:
                page_size = 256

            hashes: list[bytes] | None = None
            if handle is not None and handle._page_hashes is not None:
                hashes = handle._page_hashes
            else:
                sequences = getattr(job, "sequences", None)
                if not sequences or not isinstance(sequences, (list, tuple)):
                    return 0, "cold"
                seq = sequences[0]
                existing_hashes = getattr(seq, "page_hashes", None)
                if isinstance(existing_hashes, (list, tuple)) and existing_hashes:
                    hashes = list(existing_hashes)
                else:
                    seq_ids = getattr(seq, "sequence_ids", None)
                    if seq_ids is None or not hasattr(seq_ids, "torch_slice"):
                        return 0, "cold"
                    seq_len = len(seq_ids)
                    context_pages = (seq_len - 1) // page_size
                    if context_pages <= 0:
                        hashes = []
                    else:
                        from exllamav3.generator.pagetable import tensor_hash_checksum
                        computed: list[bytes] = []
                        r_hash: bytes | None = None
                        for i in range(context_pages):
                            page_ids = seq_ids.torch_slice(i * page_size, (i + 1) * page_size)
                            r_hash = tensor_hash_checksum(page_ids, r_hash)
                            computed.append(r_hash)
                        hashes = computed
                max_cached = getattr(seq, "max_cached_pages", None)
                if (
                    isinstance(max_cached, int)
                    and not isinstance(max_cached, bool)
                    and max_cached >= 0
                ):
                    hashes = hashes[:max_cached]
                if handle is not None:
                    handle._page_hashes = hashes

            if not hashes:
                return 0, "cold"

            ref_pages = getattr(pagetable, "referenced_pages", None)
            unref_pages = getattr(pagetable, "unreferenced_pages", None)
            if not isinstance(ref_pages, dict):
                ref_pages = {}
            if not isinstance(unref_pages, dict):
                unref_pages = {}
            cpu_tier = getattr(pagetable, "cpu_tier", None)
            disk_tier = getattr(cpu_tier, "disk_tier", None) if cpu_tier is not None else None
            disk_has_page = getattr(disk_tier, "has_page", None) if disk_tier is not None else None

            kv_hit_pages = 0
            ram_hit_pages = 0
            for h in hashes:
                p = ref_pages.get(h)
                if p is not None and getattr(p, "kv_position", page_size) == page_size:
                    kv_hit_pages += 1
                    continue
                p = unref_pages.get(h)
                if p is not None and getattr(p, "kv_position", page_size) == page_size:
                    kv_hit_pages += 1
                    continue
                if cpu_tier is not None:
                    in_cpu = False
                    try:
                        in_cpu = h in cpu_tier
                    except Exception:
                        in_cpu = False
                    if in_cpu:
                        kv_hit_pages += 1
                        ram_hit_pages += 1
                        continue
                    if callable(disk_has_page) and disk_has_page(h):
                        kv_hit_pages += 1
                        ram_hit_pages += 1
                        continue
                break

            if kv_hit_pages <= 0:
                return 0, "cold"

            recurrent_cache = getattr(self.generator, "recurrent_cache", None)
            if recurrent_cache is not None:
                has_fn = getattr(recurrent_cache, "has", None)
                last_rec_pi = -1
                if callable(has_fn):
                    for pi in range(kv_hit_pages):
                        res = has_fn(hashes[pi])
                        if isinstance(res, (bool, int)) and res:
                            last_rec_pi = pi
                else:
                    for pi in range(kv_hit_pages):
                        if hashes[pi] in recurrent_cache:
                            last_rec_pi = pi
                effective_cached_pages = last_rec_pi + 1 if last_rec_pi >= 0 else 0
            else:
                effective_cached_pages = kv_hit_pages

            if effective_cached_pages <= 0:
                return 0, "cold"
            tier = "ram_warm" if ram_hit_pages > 0 else "vram_hot"
            return effective_cached_pages * page_size, tier
        except Exception:
            return 0, "cold"

    def _estimate_cached_prefix_tokens(
        self,
        job,
        *,
        handle: RequestHandle | None = None,
    ) -> int:
        tokens, _ = self._classify_cached_prefix(job, handle=handle)
        return tokens

    def _current_memory_pressure(self) -> float:
        """Map live AdaptiveCapacityManager pressure level into a [0.0, 1.0] scalar."""
        try:
            snap = self.capacity.last_snapshot
            if snap is None:
                return 0.0
            level = str(getattr(snap, "pressure_level", "nominal") or "nominal").lower()
            return {"nominal": 0.1, "elevated": 0.55, "high": 0.80, "critical": 0.95}.get(level, 0.1)
        except Exception:
            return 0.0

    def _apply_cooperative_chunk_policy(self) -> None:
        """Safely adjust generator chunk size/cooldown between Generator.iterate() calls."""
        if self._adaptive_scheduler is None:
            return
        try:
            with self._cond:
                active_vals = list(self._active_jobs.values())
                has_any_prefill = any(not h.prefill_done for h in active_vals)
                if not has_any_prefill:
                    self._consecutive_prefill_yields = 0
                    return
                has_heavy_prefill = any(
                    h.is_heavy_prefill and not h.prefill_done for h in active_vals
                )
                active_short_prefill = sum(
                    1
                    for h in active_vals
                    if (not h.is_heavy_prefill) and (not h.prefill_done)
                )
                active_decode_cnt = sum(1 for h in active_vals if h.prefill_done)
                pending_cnt = len(self._pending_submit)
                pending_short_cnt = sum(
                    1 for h in self._pending_submit if not h.is_heavy_prefill
                )

            if has_heavy_prefill and (active_short_prefill > 0 or pending_short_cnt > 0):
                decision = self._adaptive_scheduler.chunk_controller.select_chunk_policy(
                    pending_interactive_count=active_short_prefill + pending_short_cnt,
                    pending_short_count=active_short_prefill + pending_short_cnt,
                    pending_total=pending_cnt + active_short_prefill,
                    active_decode_count=active_decode_cnt,
                    memory_pressure=self._current_memory_pressure(),
                    cache_pressure=0.0,
                    allow_4096_uncontended=(self._base_chunk_size >= 4096),
                )
            else:
                decision = self._adaptive_scheduler.select_chunk_policy(
                    memory_pressure=self._current_memory_pressure(),
                    cache_pressure=0.0,
                )

            # Never exceed the chunk ceiling the model/buffers were loaded with.
            safe_chunk = min(self._base_chunk_size, max(512, int(decision.chunk_size)))
            safe_shared = min(safe_chunk, max(512, int(decision.shared_chunk_size)))
            safe_cooldown = max(0, int(decision.prefill_cooldown))

            if hasattr(self.generator, "max_chunk_size"):
                self.generator.max_chunk_size = safe_chunk
            if hasattr(self.generator, "shared_chunk_size"):
                self.generator.shared_chunk_size = safe_shared
            if hasattr(self.generator, "prefill_cooldown"):
                self.generator.prefill_cooldown = safe_cooldown

            # Cooperative prefill yield when short requests are waiting or actively decoding:
            # defer heavy prefill chunk for up to 8 decode steps so short streams finish and
            # free slots immediately, without ever starving the heavy prefill.
            if (
                has_heavy_prefill
                and active_decode_cnt > 0
                and pending_short_cnt > 0
                and self._consecutive_prefill_yields < 8
                and hasattr(self.generator, "prefill_cooldown_left")
            ):
                if int(getattr(self.generator, "prefill_cooldown_left", 0) or 0) <= 0:
                    self.generator.prefill_cooldown_left = 1
                self._consecutive_prefill_yields += 1
                self._adaptive_scheduler.chunk_controller.record_yield()
            else:
                if self._consecutive_prefill_yields > 0:
                    self._adaptive_scheduler.chunk_controller.record_resumption()
                self._consecutive_prefill_yields = 0

            sched_obj = getattr(self.generator, "scheduler", None)
            if sched_obj is not None:
                if hasattr(sched_obj, "shared_chunk_size"):
                    sched_obj.shared_chunk_size = safe_shared
                if hasattr(sched_obj, "prefill_cooldown"):
                    sched_obj.prefill_cooldown = safe_cooldown
        except Exception:
            pass

    def _pop_next_admissible_locked(self, now: float) -> RequestHandle | None:
        """Select the next queued request to admit into a free GPU batch slot.

        Prioritizes warm/short continuations ahead of heavy cold prefills and enforces
        `max_concurrent_prefills` so heavy cold prefills cannot lock up all GPU batch
        slots and starve returning tool-call agents. Anti-starvation aging guarantees
        long-waiting heavy prefills still make steady progress.
        """
        if not self._pending_submit or len(self._active_jobs) >= self.max_batch_size:
            return None

        if self._adaptive_scheduler is not None:
            for h in self._pending_submit:
                if h.is_heavy_prefill:
                    prefix_cached, prefix_tier = self._classify_cached_prefix(h.job, handle=h)
                    if prefix_cached > 0:
                        new_uncached = max(0, h.state.prompt_tokens - prefix_cached)
                        if new_uncached < h.estimated_uncached_tokens:
                            h.estimated_uncached_tokens = new_uncached
                        if new_uncached < self.heavy_prefill_tokens:
                            h.is_heavy_prefill = False
                            h.cache_tier_hint = prefix_tier
                            self._shared_prefix_promotions_total += 1
                        self._adaptive_scheduler.update_prefix_cache_hint(
                            h.task_id,
                            cached_tokens=prefix_cached,
                            cache_tier=prefix_tier,
                            active_batch_size=max(1, len(self._active_jobs) + 1),
                        )
            decision = self._adaptive_scheduler.select_next(
                now=now,
                memory_pressure=self._current_memory_pressure(),
                available_batch_slots=max(0, self.max_batch_size - len(self._active_jobs)),
                allow_preemption=False,
            )
            if decision.action != "admit" or decision.request_id is None:
                return None
            chosen_idx = None
            for idx, h in enumerate(self._pending_submit):
                if h.task_id == decision.request_id:
                    chosen_idx = idx
                    break
            if chosen_idx is None:
                return None
            handle = self._pending_submit.pop(chosen_idx)
            if handle.is_heavy_prefill:
                self._heavy_admissions_total += 1
            else:
                self._warm_admissions_total += 1
                if any(other.is_heavy_prefill for other in self._pending_submit):
                    self._warm_bypasses_total += 1
            if self._swarm_restore is not None:
                self._swarm_restore.record_admission_tier(
                    "cold" if handle.is_heavy_prefill else handle.cache_tier_hint
                )
            handle.admitted_at = now
            wait_ms = max(0.0, (now - handle.submitted_at) * 1000.0)
            self._sched_wait_count += 1
            self._sched_wait_ms_sum += wait_ms
            if wait_ms > self._sched_wait_ms_max:
                self._sched_wait_ms_max = wait_ms
            for i, occupant in enumerate(self._slots):
                if occupant is None:
                    self._slots[i] = handle
                    handle.slot_id = i
                    break
            if handle.agent_id is not None:
                self.agent_slots.attach_slot(handle.agent_id, handle.slot_id)
            return handle

        active_heavy = sum(
            1
            for h in self._active_jobs.values()
            if h.is_heavy_prefill and not h.prefill_done
        )
        can_admit_heavy = (
            self.max_concurrent_prefills <= 0
            or active_heavy < self.max_concurrent_prefills
        )

        warm_idxs: list[int] = []
        heavy_idxs: list[int] = []
        for idx, h in enumerate(self._pending_submit):
            if h.is_heavy_prefill:
                prefix_cached, prefix_tier = self._classify_cached_prefix(h.job, handle=h)
                if prefix_cached > 0:
                    new_uncached = max(0, h.state.prompt_tokens - prefix_cached)
                    if new_uncached < h.estimated_uncached_tokens:
                        h.estimated_uncached_tokens = new_uncached
                    if new_uncached < self.heavy_prefill_tokens:
                        h.is_heavy_prefill = False
                        h.cache_tier_hint = prefix_tier
                        self._shared_prefix_promotions_total += 1
            if h.is_heavy_prefill:
                heavy_idxs.append(idx)
            else:
                warm_idxs.append(idx)

        chosen_idx: int | None = None
        if can_admit_heavy and heavy_idxs:
            starving = [
                idx
                for idx in heavy_idxs
                if (now - self._pending_submit[idx].submitted_at) >= self.heavy_prefill_starve_s
            ]
            if starving and warm_idxs:
                chosen_idx = min(
                    starving,
                    key=lambda idx: (
                        self._pending_submit[idx].submitted_at,
                        self._pending_submit[idx].task_id,
                    ),
                )
                self._heavy_admissions_total += 1

        if chosen_idx is None and warm_idxs:
            # Cache-affinity ordering: admit VRAM-hot agents first (preventing
            # eviction of their resident pages while waiting), then RAM-warm agents
            # (overlapping async H2D DMA across all 6 slots), with aging fairness.
            chosen_idx = min(
                warm_idxs,
                key=lambda idx: (
                    0 if self._pending_submit[idx].cache_tier_hint == "vram_hot" else 1,
                    self._pending_submit[idx].estimated_uncached_tokens
                    - (now - self._pending_submit[idx].submitted_at) * 500.0,
                    self._pending_submit[idx].task_id,
                ),
            )
            self._warm_admissions_total += 1
            if heavy_idxs:
                self._warm_bypasses_total += 1
        elif chosen_idx is None and can_admit_heavy and heavy_idxs:
            chosen_idx = min(
                heavy_idxs,
                key=lambda idx: (
                    self._pending_submit[idx].estimated_uncached_tokens
                    - (now - self._pending_submit[idx].submitted_at) * 2000.0,
                    self._pending_submit[idx].task_id,
                ),
            )
            self._heavy_admissions_total += 1

        if chosen_idx is None:
            return None

        handle = self._pending_submit.pop(chosen_idx)
        if self._swarm_restore is not None:
            self._swarm_restore.record_admission_tier(
                "cold" if handle.is_heavy_prefill else handle.cache_tier_hint
            )
        handle.admitted_at = now
        wait_ms = max(0.0, (now - handle.submitted_at) * 1000.0)
        self._sched_wait_count += 1
        self._sched_wait_ms_sum += wait_ms
        if wait_ms > self._sched_wait_ms_max:
            self._sched_wait_ms_max = wait_ms
        for i, occupant in enumerate(self._slots):
            if occupant is None:
                self._slots[i] = handle
                handle.slot_id = i
                break
        if handle.agent_id is not None:
            self.agent_slots.attach_slot(handle.agent_id, handle.slot_id)
        return handle

    def _loop(self) -> None:
        while True:
            cancelled_queued: list[RequestHandle] = []
            admits: list[RequestHandle] = []
            with self._cond:
                while (
                    not self._closed
                    and not self._pending_submit
                    and not self._pending_cancel
                    and not self._active_jobs
                ):
                    self._cond.wait()
                if self._closed and not self._active_jobs and not self._pending_submit:
                    break
                cancels = list(self._pending_cancel)
                self._pending_cancel.clear()

                # Remove any cancelled or closing handles still waiting in queue
                if self._pending_submit:
                    kept: list[RequestHandle] = []
                    for h in self._pending_submit:
                        if h.cancelled or self._closed:
                            cancelled_queued.append(h)
                        else:
                            kept.append(h)
                    self._pending_submit = kept

            for handle in cancelled_queued:
                if self._adaptive_scheduler is not None:
                    self._adaptive_scheduler.cancel_request(handle.task_id)
                self._finish_handle(handle)

            for handle in cancels:
                job_id = id(handle.job)
                if self._swarm_restore is not None:
                    self._swarm_restore.on_job_aborted(handle.job)
                if self._adaptive_scheduler is not None:
                    self._adaptive_scheduler.cancel_request(handle.task_id)
                if job_id in self._active_jobs:
                    try:
                        self.generator.cancel(handle.job)
                    except Exception:
                        pass
                    with self._cond:
                        self._active_jobs.pop(job_id, None)
                    self._finish_handle(handle)

            now = time.monotonic()
            with self._cond:
                while (
                    not self._closed
                    and len(self._active_jobs) < self.max_batch_size
                    and self._pending_submit
                ):
                    nxt = self._pop_next_admissible_locked(now)
                    if nxt is None:
                        break
                    self._active_jobs[id(nxt.job)] = nxt
                    admits.append(nxt)

            for handle in admits:
                if handle.cancelled or self._closed:
                    if self._adaptive_scheduler is not None:
                        self._adaptive_scheduler.cancel_request(handle.task_id)
                    with self._cond:
                        self._active_jobs.pop(id(handle.job), None)
                    self._finish_handle(handle)
                    continue
                try:
                    if self._swarm_restore is not None:
                        self._swarm_restore.on_job_admitted(handle.job)
                    self.generator.enqueue(handle.job)
                except Exception as exc:
                    if self._swarm_restore is not None:
                        self._swarm_restore.on_job_aborted(handle.job)
                    if self._adaptive_scheduler is not None:
                        self._adaptive_scheduler.cancel_request(handle.task_id)
                    handle.state.error = exc
                    with self._cond:
                        self._active_jobs.pop(id(handle.job), None)
                    self._finish_handle(handle)

            if not self._active_jobs:
                continue

            active_before = len(self._active_jobs)
            self._update_adaptive_draft_rows(active_before)
            self._apply_cooperative_chunk_policy()
            try:
                events = self.generator.iterate()
            except Exception as exc:
                with self._cond:
                    failed_handles = list(self._active_jobs.values())
                    self._active_jobs.clear()
                for handle in failed_handles:
                    if self._adaptive_scheduler is not None:
                        self._adaptive_scheduler.cancel_request(handle.task_id)
                    handle.state.error = exc
                    self._finish_handle(handle)
                continue

            self._drain_moe_trace(active_before)

            for event in events:
                job = event.get("job")
                handle = self._active_jobs.get(id(job))
                if handle is None:
                    continue
                if event.get("stage") == "error":
                    err = event.get("error")
                    handle.state.error = RuntimeError("EXL3 generation job failed") if err is None else err
                    with self._cond:
                        self._active_jobs.pop(id(job), None)
                    if self._swarm_restore is not None:
                        self._swarm_restore.on_job_aborted(job)
                    if self._adaptive_scheduler is not None:
                        self._adaptive_scheduler.cancel_request(handle.task_id)
                    try:
                        self.generator.cancel(job)
                    except Exception:
                        pass
                    self._finish_handle(handle)
                    continue
                st = handle.state
                if "prefill_tokens" in event and event["prefill_tokens"] is not None:
                    st.prompt_tokens_processed = int(event["prefill_tokens"])
                    if st.prompt_tokens_processed >= st.prompt_tokens:
                        handle.prefill_done = True
                elif event.get("stage") == "prefill" and event.get("curr_progress") is not None:
                    st.prompt_tokens_processed = max(
                        st.prompt_tokens_processed, int(event["curr_progress"])
                    )
                    if st.prompt_tokens_processed >= st.prompt_tokens:
                        handle.prefill_done = True
                token_ids = event.get("token_ids")
                if token_ids is not None:
                    delta_tokens = (
                        len(token_ids.reshape(-1))
                        if hasattr(token_ids, "reshape")
                        else len(token_ids)
                    )
                elif event.get("text"):
                    delta_tokens = 1
                else:
                    delta_tokens = 0
                if delta_tokens > 0:
                    handle.prefill_done = True
                    st.decoded_tokens += delta_tokens
                    if st.prompt_tokens_processed < st.prompt_tokens and "prefill_tokens" not in event:
                        st.prompt_tokens_processed = st.prompt_tokens
                    with self._cond:
                        self._tokens_predicted_total += delta_tokens
                if self._adaptive_scheduler is not None and not event.get("eos"):
                    self._adaptive_scheduler.update_progress(
                        handle.task_id,
                        prompt_tokens_processed=st.prompt_tokens_processed,
                        decoded_tokens=st.decoded_tokens,
                        active_batch_size=active_before,
                        memory_pressure=self._current_memory_pressure(),
                    )
                raw_text = event.get("text")
                text = raw_text
                if text:
                    while True:
                        stripped_any = False
                        for stop_tok in ("<|im_end|>", "<|endoftext|>"):
                            if text.endswith(stop_tok):
                                text = text[: -len(stop_tok)]
                                stripped_any = True
                        if not stripped_any:
                            break
                    if text:
                        if handle.return_probs:
                            step_lp = self._extract_step_logprobs(
                                event, text, raw_text, handle.return_top_tokens
                            )
                            handle.queue.put((text, step_lp))
                        else:
                            handle.queue.put(text)
                if event.get("eos"):
                    st.finish_reason = "length" if event.get("eos_reason") == "max_new_tokens" else "stop"
                    if "prefill_tokens" not in event:
                        st.prompt_tokens_processed = st.prompt_tokens
                    final_new_tokens = event.get("new_tokens", st.decoded_tokens)
                    reconcile_delta = final_new_tokens - st.decoded_tokens
                    st.decoded_tokens = final_new_tokens
                    st.completion_tokens = final_new_tokens
                    cached = event.get("cached_tokens", 0)
                    st.cached_tokens = cached
                    st.accepted_draft_tokens = event.get("accepted_draft_tokens", 0)
                    st.rejected_draft_tokens = event.get("rejected_draft_tokens", 0)
                    t_prefill = float(event.get("time_prefill", 0.0) or 0.0)
                    t_generate = float(event.get("time_generate", 0.0) or 0.0)
                    t_enqueued = float(event.get("time_enqueued", 0.0) or 0.0)
                    t_queue_wait = float(event.get("time_queue_wait", t_enqueued) or 0.0)
                    t_prefix_lookup = float(event.get("time_prefix_lookup", 0.0) or 0.0)
                    t_kv_ram_restore = float(event.get("time_kv_ram_restore", 0.0) or 0.0)
                    t_kv_ssd_restore = float(event.get("time_kv_ssd_restore", 0.0) or 0.0)
                    t_gdn_unstash = float(event.get("time_gdn_unstash", 0.0) or 0.0)
                    if "time_cache_restore" in event and event["time_cache_restore"] is not None:
                        t_cache_restore = float(event["time_cache_restore"])
                    else:
                        t_cache_restore = (
                            t_prefix_lookup
                            + t_kv_ram_restore
                            + t_kv_ssd_restore
                            + t_gdn_unstash
                        )
                    st.time_prefill = t_prefill
                    st.time_generate = t_generate
                    uncached_prompt = max(0, st.prompt_tokens - cached)
                    accepted = event.get("accepted_draft_tokens")
                    rejected = event.get("rejected_draft_tokens")
                    tier_inc = 0
                    disk_inc = 0
                    cstats_eos: dict = {}
                    if cached > 0:
                        cstats_eos = self._safe_cache_stats()
                        cur_tier = int(cstats_eos.get("alloc_tier_pages", 0) or 0)
                        cur_disk = int(cstats_eos.get("alloc_disk_pages", 0) or 0)
                        if cur_tier > self._last_alloc_tier_pages:
                            tier_inc = 1
                            self._last_alloc_tier_pages = cur_tier
                        if cur_disk > self._last_alloc_disk_pages:
                            disk_inc = 1
                            self._last_alloc_disk_pages = cur_disk
                        if int(event.get("ram_pages_restored", 0) or 0) > 0:
                            tier_inc = 1
                        if int(event.get("ssd_pages_restored", 0) or 0) > 0:
                            disk_inc = 1
                    else:
                        cstats_eos = self._safe_cache_stats()
                    if tier_inc > 0:
                        st.ram_restored = True
                    if disk_inc > 0:
                        st.ssd_restored = True
                    uncached_prefill_ms = t_prefill * 1000.0
                    ttft_ms = (t_queue_wait + t_cache_restore + t_prefill) * 1000.0
                    with self._cond:
                        self._tokens_predicted_total += reconcile_delta
                        self._prompt_tokens_total += uncached_prompt
                        self._prompt_tokens_cached_total += cached
                        self._prompt_seconds_total += t_prefill
                        self._tokens_predicted_seconds_total += t_generate
                        self._uncached_prefill_count += 1
                        self._uncached_prefill_ms_sum += uncached_prefill_ms
                        self._uncached_prefill_ms_last = uncached_prefill_ms
                        self._ttft_count += 1
                        self._ttft_ms_sum += ttft_ms
                        self._ttft_ms_last = ttft_ms
                        if isinstance(accepted, int) and not isinstance(accepted, bool) and accepted >= 0:
                            self._mtp_accepted_total += accepted
                        if isinstance(rejected, int) and not isinstance(rejected, bool) and rejected >= 0:
                            self._mtp_rejected_total += rejected
                        if cached > 0:
                            restore_ms = t_cache_restore * 1000.0
                            self._restore_count += 1
                            self._restore_latency_ms_sum += restore_ms
                            self._restore_latency_ms_last = restore_ms
                            if restore_ms > self._restore_latency_ms_max:
                                self._restore_latency_ms_max = restore_ms
                            self._queue_wait_ms_sum += t_queue_wait * 1000.0
                            self._prefix_lookup_ms_sum += t_prefix_lookup * 1000.0
                            self._kv_ram_restore_ms_sum += t_kv_ram_restore * 1000.0
                            self._kv_ssd_restore_ms_sum += t_kv_ssd_restore * 1000.0
                            self._gdn_unstash_ms_sum += t_gdn_unstash * 1000.0
                            self._ram_restore_count += tier_inc
                            self._ssd_restore_count += disk_inc
                        self._active_jobs.pop(id(job), None)
                    if self._swarm_restore is not None and handle.agent_id is not None:
                        try:
                            self._swarm_restore.on_agent_turn_complete(handle.agent_id, job)
                        except Exception:
                            pass
                    try:
                        rc = getattr(self.generator, "recurrent_cache", None)
                        rc_entry_bytes = 0.0
                        if rc is not None:
                            rc_cur = getattr(rc, "current_size", None)
                            rc_len = len(rc) if hasattr(rc, "__len__") else 0
                            if (
                                isinstance(rc_cur, (int, float))
                                and not isinstance(rc_cur, bool)
                                and rc_cur > 0
                                and rc_len > 0
                            ):
                                rc_entry_bytes = float(rc_cur) / float(rc_len)
                        self.capacity.observe_turn(
                            prompt_tokens=st.prompt_tokens,
                            decoded_tokens=st.completion_tokens,
                            cached_tokens=cached,
                            is_returning_agent=(handle.agent_turn_number > 1),
                            restore_ms=(t_cache_restore * 1000.0 if cached > 0 else 0.0),
                            ttft_s=(t_queue_wait + t_cache_restore + t_prefill),
                            decode_tps=(st.completion_tokens / t_generate if t_generate > 0.001 else 0.0),
                            queue_wait_s=t_queue_wait,
                            tier_cached_tokens=int(cstats_eos.get("tier_cached_tokens", 0) or 0),
                            alloc_tier_bytes=int(cstats_eos.get("cpu_cache_used_bytes", 0) or 0),
                            recurrent_state_bytes_per_entry=rc_entry_bytes,
                        )
                    except Exception:
                        pass
                    if self._adaptive_scheduler is not None:
                        try:
                            spec_rate = None
                            if (
                                isinstance(accepted, int)
                                and isinstance(rejected, int)
                                and (accepted + rejected) > 0
                            ):
                                spec_rate = float(accepted) / float(accepted + rejected)
                            self._adaptive_scheduler.complete_request(
                                handle.task_id,
                                actual_uncached_tokens=uncached_prompt,
                                actual_cached_tokens=cached,
                                actual_output_tokens=final_new_tokens,
                                actual_prefill_s=t_prefill,
                                actual_decode_s=t_generate,
                                actual_kv_ram_restore_s=t_kv_ram_restore,
                                actual_gdn_unstash_s=t_gdn_unstash,
                                actual_total_s=t_cache_restore + t_prefill + t_generate,
                                spec_accept_rate=spec_rate,
                            )
                        except Exception:
                            pass
                    self._finish_handle(handle)

            # Guard against a job disappearing from the generator without an EOS event.
            if self._active_jobs and self.generator.num_remaining_jobs() == 0:
                with self._cond:
                    orphans = list(self._active_jobs.values())
                    self._active_jobs.clear()
                for handle in orphans:
                    if self._adaptive_scheduler is not None:
                        self._adaptive_scheduler.cancel_request(handle.task_id)
                    if handle.state.finish_reason is None and handle.state.error is None:
                        handle.state.error = RuntimeError("EXL3 job ended without EOS")
                    self._finish_handle(handle)


def _parse_sampling_and_stream_params(
    data: dict,
    *,
    max_batch_size: int | None = None,
    default_limit: int = 2048,
    limit_value: int | None = None,
) -> dict:
    limit = limit_value if limit_value is not None else data.get("max_tokens", default_limit)
    if limit is None:
        limit = default_limit
    if type(limit) is not int or limit <= 0:
        raise ValueError("max_tokens must be a positive integer")

    temp = data.get("temperature", 0.7)
    if temp is None:
        temp = 0.7
    if type(temp) not in (int, float) or not 0 <= temp <= 2 or not math.isfinite(temp):
        raise ValueError("temperature must be between 0 and 2")

    top_p = data.get("top_p", 1.0)
    if top_p is None:
        top_p = 1.0
    if type(top_p) not in (int, float) or not 0 < top_p <= 1 or not math.isfinite(top_p):
        raise ValueError("top_p must be greater than 0 and at most 1")

    top_k = data.get("top_k", 0)
    if top_k is None:
        top_k = 0
    if type(top_k) is not int or top_k < 0:
        raise ValueError("top_k must be a non-negative integer")

    min_p = data.get("min_p", 0.0)
    if min_p is None:
        min_p = 0.0
    if type(min_p) not in (int, float) or not 0.0 <= min_p <= 1.0 or not math.isfinite(min_p):
        raise ValueError("min_p must be between 0 and 1")

    rep_p = data.get("repetition_penalty", 1.0)
    if rep_p is None:
        rep_p = 1.0
    if type(rep_p) not in (int, float) or not 0.0 < rep_p <= 10.0 or not math.isfinite(rep_p):
        raise ValueError("repetition_penalty must be greater than 0 and at most 10")

    pres_p = data.get("presence_penalty", 0.0)
    if pres_p is None:
        pres_p = 0.0
    if type(pres_p) not in (int, float) or not -2 <= pres_p <= 2 or not math.isfinite(pres_p):
        raise ValueError("presence_penalty must be between -2 and 2")

    freq_p = data.get("frequency_penalty", 0.0)
    if freq_p is None:
        freq_p = 0.0
    if type(freq_p) not in (int, float) or not -2 <= freq_p <= 2 or not math.isfinite(freq_p):
        raise ValueError("frequency_penalty must be between -2 and 2")

    logit_bias_raw = data.get("logit_bias")
    logit_bias: dict[int, float] | None = None
    if logit_bias_raw is not None:
        if not isinstance(logit_bias_raw, dict):
            raise ValueError("logit_bias must be an object mapping token IDs to numbers")
        parsed_bias: dict[int, float] = {}
        for k, v in logit_bias_raw.items():
            if isinstance(k, bool):
                raise ValueError("logit_bias keys must be integer token IDs")
            try:
                tid = int(k) if isinstance(k, (int, str)) and str(k).strip().lstrip("+-").isdigit() else -1
            except ValueError:
                tid = -1
            if tid < 0:
                raise ValueError("logit_bias keys must be non-negative integer token IDs")
            if type(v) not in (int, float) or not math.isfinite(v) or not -100.0 <= v <= 100.0:
                raise ValueError("logit_bias values must be finite numbers between -100 and 100")
            parsed_bias[tid] = float(v)
        logit_bias = parsed_bias or None

    seed = data.get("seed")
    if seed is not None and type(seed) is not int:
        raise ValueError("seed must be an integer")

    stream = data.get("stream", False)
    if type(stream) is not bool:
        raise ValueError("stream must be a boolean")

    n = data.get("n", 1)
    if n is None:
        n = 1
    if type(n) is not int or n < 1:
        raise ValueError("n must be a positive integer")
    if max_batch_size is not None and n > max_batch_size:
        raise ValueError(f"n must be between 1 and {max_batch_size}")
    if n > 1 and stream:
        raise ValueError("n > 1 is not supported with stream=true")

    include_usage = False
    stream_options = data.get("stream_options")
    if stream_options is not None:
        if (
            not stream
            or not isinstance(stream_options, dict)
            or stream_options.keys() - {"include_usage"}
            or type(stream_options.get("include_usage", False)) is not bool
        ):
            raise ValueError("stream_options only supports boolean include_usage with stream=true")
        include_usage = stream_options.get("include_usage", False)

    stop_raw = data.get("stop")
    stop: list[str] = []
    if stop_raw is not None:
        if isinstance(stop_raw, str):
            if not stop_raw:
                raise ValueError("stop string must be nonempty")
            stop = [stop_raw]
        elif isinstance(stop_raw, list) and len(stop_raw) <= 4 and all(isinstance(s, str) and s for s in stop_raw):
            stop = list(stop_raw)
        else:
            raise ValueError("stop must be a nonempty string or list of up to 4 nonempty strings")

    return {
        "limit": limit,
        "temp": float(temp),
        "top_p": float(top_p),
        "top_k": top_k,
        "min_p": float(min_p),
        "repetition_penalty": float(rep_p),
        "presence_penalty": float(pres_p),
        "frequency_penalty": float(freq_p),
        "logit_bias": logit_bias,
        "seed": seed,
        "n": n,
        "stream": stream,
        "include_usage": include_usage,
        "stop": stop,
    }


def _validate_response_format(rf) -> dict | None:
    if rf is None:
        return None
    if not isinstance(rf, dict):
        raise ValueError("response_format must be an object")
    rf_type = rf.get("type")
    if rf_type == "text":
        return {"type": "text"}
    if rf_type == "json_object":
        return {"type": "json_object"}
    if rf_type == "json_schema":
        js = rf.get("json_schema")
        if not isinstance(js, dict):
            raise ValueError("response_format.json_schema must be an object")
        name = js.get("name")
        if not isinstance(name, str) or not name.strip():
            raise ValueError("response_format.json_schema.name must be a nonempty string")
        schema = js.get("schema")
        if not isinstance(schema, dict):
            raise ValueError("response_format.json_schema.schema must be a JSON Schema object")
        if "strict" in js and js["strict"] is not None and type(js["strict"]) is not bool:
            raise ValueError("response_format.json_schema.strict must be a boolean")
        if "description" in js and js["description"] is not None and not isinstance(js["description"], str):
            raise ValueError("response_format.json_schema.description must be a string")
        try:
            from llguidance import JsonCompiler
            JsonCompiler().compile(json.dumps(schema))
        except ImportError:
            schema_type = schema.get("type")
            valid_types = {"object", "array", "string", "number", "integer", "boolean", "null"}
            if schema_type is not None:
                if isinstance(schema_type, str):
                    if schema_type not in valid_types:
                        raise ValueError(f"invalid response_format.json_schema.schema type: {schema_type!r}")
                elif isinstance(schema_type, list):
                    if not schema_type or any(not isinstance(t, str) or t not in valid_types for t in schema_type):
                        raise ValueError(f"invalid response_format.json_schema.schema type: {schema_type!r}")
                else:
                    raise ValueError(f"invalid response_format.json_schema.schema type: {schema_type!r}")
        except Exception as exc:
            raise ValueError(f"invalid response_format.json_schema.schema: {exc}") from exc
        return {
            "type": "json_schema",
            "json_schema": {
                "name": name,
                "schema": schema,
                **({"strict": js["strict"]} if js.get("strict") is not None else {}),
                **({"description": js["description"]} if js.get("description") is not None else {}),
            },
        }
    raise ValueError("response_format.type must be 'text', 'json_object', or 'json_schema'")


def _tool_names(tools: list[dict] | None) -> set[str]:
    names: set[str] = set()
    for t in tools or ():
        fn = t.get("function") if isinstance(t, dict) else None
        if isinstance(fn, dict) and isinstance(fn.get("name"), str) and fn["name"]:
            names.add(fn["name"])
        elif isinstance(t, dict) and isinstance(t.get("name"), str) and t["name"]:
            names.add(t["name"])
    return names


def _validate_tool_choice(tool_choice, tools: list[dict] | None) -> str | dict | None:
    if tool_choice is None:
        return None
    if isinstance(tool_choice, str):
        if tool_choice not in ("auto", "none", "required"):
            raise ValueError("tool_choice string must be 'auto', 'none', or 'required'")
        if tool_choice == "required" and not tools:
            raise ValueError("tool_choice='required' requires non-empty tools")
        return tool_choice
    if isinstance(tool_choice, dict):
        if tool_choice.get("type") != "function" or not isinstance(tool_choice.get("function"), dict):
            raise ValueError("tool_choice object must have type='function' and a 'function' object")
        fn_name = tool_choice["function"].get("name")
        if not isinstance(fn_name, str) or not fn_name.strip():
            raise ValueError("tool_choice.function.name must be a nonempty string")
        if not tools or fn_name not in _tool_names(tools):
            raise ValueError(f"tool_choice references unknown function: {fn_name!r}")
        return {"type": "function", "function": {"name": fn_name}}
    raise ValueError("tool_choice must be a string or object")


def _inject_system_directive(messages: list[dict], directive: str) -> list[dict]:
    copied = list(messages)
    idx = 0
    while idx < len(copied) and isinstance(copied[idx], dict) and copied[idx].get("role") in ("system", "developer"):
        idx += 1
    copied.insert(idx, {"role": "system", "content": directive})
    return copied


def _apply_tool_choice_to_messages(
    messages: list[dict],
    tools: list[dict] | None,
    tool_choice: str | dict | None,
) -> tuple[list[dict], list[dict] | None]:
    if tool_choice == "none":
        return messages, None
    if tool_choice == "required":
        directive = (
            "Tool use is required. You must call one of the provided functions using the "
            "<tool_call> format and must not respond with plain text alone."
        )
        return _inject_system_directive(messages, directive), tools
    if isinstance(tool_choice, dict) and tool_choice.get("type") == "function":
        fn_name = tool_choice["function"]["name"]
        directive = (
            f'Tool use is required. You must call the function "{fn_name}" using '
            f"<tool_call>\n<function={fn_name}>\n...\n</function>\n</tool_call> "
            "and must not respond with plain text alone."
        )
        return _inject_system_directive(messages, directive), tools
    return messages, tools


def completion_request(
    data: dict,
    *,
    allowed_models: dict[str, str] | None = None,
    max_batch_size: int | None = None,
) -> dict:
    """Validate and normalize an OpenAI /v1/chat/completions request."""
    model_map = allowed_models if allowed_models is not None else MODEL_VARIANTS
    if not isinstance(data, dict):
        raise ValueError("request body must be a JSON object")
    requested_model = data.get("model", MODEL_ID)
    if not isinstance(requested_model, str) or requested_model not in model_map:
        raise ValueError(f"model must be one of {', '.join(model_map)}")
    default_effort = model_map[requested_model]

    messages = data.get("messages")
    if not isinstance(messages, list) or not messages:
        raise ValueError("messages must be a nonempty list")

    tools = data.get("tools")
    if tools is not None:
        if not isinstance(tools, list) or any(not isinstance(t, dict) for t in tools):
            raise ValueError("tools must be a list of tool objects")

    tool_choice = _validate_tool_choice(data.get("tool_choice"), tools)
    response_format = _validate_response_format(data.get("response_format"))

    limit_val = data.get("max_completion_tokens")
    if limit_val is None:
        limit_val = data.get("max_tokens")
    if limit_val is None:
        limit_val = 2048
    sampling = _parse_sampling_and_stream_params(
        data,
        max_batch_size=max_batch_size,
        limit_value=limit_val,
    )

    logprobs_flag = data.get("logprobs", False)
    if logprobs_flag is None:
        logprobs_flag = False
    if type(logprobs_flag) is not bool:
        raise ValueError("logprobs must be a boolean")

    top_logprobs = data.get("top_logprobs")
    if top_logprobs is not None:
        if type(top_logprobs) is not int or not 0 <= top_logprobs <= 20:
            raise ValueError("top_logprobs must be an integer between 0 and 20")
        if not logprobs_flag:
            raise ValueError("top_logprobs requires logprobs=true")
    else:
        top_logprobs = 0

    raw_effort = data.get("reasoning_effort")
    if raw_effort is not None and not isinstance(raw_effort, str):
        raise ValueError("reasoning_effort must be a string")
    reasoning_effort = raw_effort if raw_effort is not None else default_effort

    enable_thinking = None
    chat_kwargs = data.get("chat_template_kwargs")
    if chat_kwargs is not None:
        if not isinstance(chat_kwargs, dict):
            raise ValueError("chat_template_kwargs must be an object")
        if "enable_thinking" in chat_kwargs:
            if type(chat_kwargs["enable_thinking"]) is not bool:
                raise ValueError("chat_template_kwargs.enable_thinking must be a boolean")
            enable_thinking = chat_kwargs["enable_thinking"]

    # Validate reasoning_effort / enable_thinking early.
    is_reasoning_enabled(reasoning_effort, enable_thinking)

    unsupported = {"functions", "function_call"} & data.keys()
    if unsupported:
        raise ValueError("unsupported options: " + ", ".join(sorted(unsupported)))

    sanitized_messages, images, _ = _extract_multimodal_messages(messages)

    # Validate message formatting eagerly so malformed roles/content return HTTP 400.
    format_qwen_messages(
        sanitized_messages,
        tools=tools,
        reasoning_effort=reasoning_effort,
        enable_thinking=enable_thinking,
    )

    return {
        "model": requested_model,
        "messages": messages,
        "images": images,
        "tools": tools,
        "tool_choice": tool_choice,
        "response_format": response_format,
        "logprobs": logprobs_flag,
        "top_logprobs": top_logprobs,
        "reasoning_effort": reasoning_effort,
        "enable_thinking": enable_thinking,
        **sampling,
    }


def legacy_completion_request(
    data: dict,
    *,
    allowed_models: dict[str, str] | None = None,
    max_batch_size: int | None = None,
) -> dict:
    """Validate and normalize an OpenAI /v1/completions request."""
    model_map = allowed_models if allowed_models is not None else MODEL_VARIANTS
    if not isinstance(data, dict):
        raise ValueError("request body must be a JSON object")
    requested_model = data.get("model", MODEL_ID)
    if not isinstance(requested_model, str) or requested_model not in model_map:
        raise ValueError(f"model must be one of {', '.join(model_map)}")

    prompt_raw = data.get("prompt")
    if isinstance(prompt_raw, str):
        prompt = prompt_raw
    elif isinstance(prompt_raw, list) and len(prompt_raw) == 1 and isinstance(prompt_raw[0], str):
        prompt = prompt_raw[0]
    else:
        raise ValueError("prompt must be a nonempty string or single-element list of strings")
    if not prompt:
        raise ValueError("prompt must be nonempty")

    echo = data.get("echo", False)
    if type(echo) is not bool:
        raise ValueError("echo must be a boolean")

    logprobs = data.get("logprobs")
    if logprobs is not None:
        if type(logprobs) is not int or not 0 <= logprobs <= 5:
            raise ValueError("logprobs must be an integer between 0 and 5")

    sampling = _parse_sampling_and_stream_params(
        data,
        max_batch_size=max_batch_size,
        default_limit=2048,
    )

    return {
        "model": requested_model,
        "prompt": prompt,
        "echo": echo,
        "logprobs": logprobs,
        **sampling,
    }


def _format_legacy_logprobs(
    entries: list[dict],
    top_k: int,
    *,
    start_offset: int = 0,
) -> dict:
    tokens: list[str] = []
    token_logprobs: list[float] = []
    top_logprobs_list: list[dict[str, float]] = []
    text_offset: list[int] = []
    cursor = start_offset
    for entry in entries:
        tok = entry["token"]
        tokens.append(tok)
        token_logprobs.append(entry["logprob"])
        text_offset.append(cursor)
        cursor += len(tok)
        if top_k > 0:
            top_logprobs_list.append({t["token"]: t["logprob"] for t in entry.get("top_logprobs", [])})
    return {
        "text_offset": text_offset,
        "token_logprobs": token_logprobs,
        "tokens": tokens,
        "top_logprobs": top_logprobs_list if top_k > 0 else None,
    }


def _usage_dict(state: RequestState) -> dict:
    return {
        "prompt_tokens": state.prompt_tokens,
        "completion_tokens": state.completion_tokens,
        "total_tokens": state.prompt_tokens + state.completion_tokens,
        "prompt_tokens_details": {"cached_tokens": state.cached_tokens},
    }


def _usage_dict_multi(states: list[RequestState]) -> dict:
    prompt_tokens = states[0].prompt_tokens if states else 0
    completion_tokens = sum(s.completion_tokens for s in states)
    cached_tokens = states[0].cached_tokens if states else 0
    return {
        "prompt_tokens": prompt_tokens,
        "completion_tokens": completion_tokens,
        "total_tokens": prompt_tokens + completion_tokens,
        "prompt_tokens_details": {"cached_tokens": cached_tokens},
    }


def make_server(
    port: int,
    engine,
    *,
    activate: bool = True,
    request_metrics: bool = False,
    model_aliases: list[str] | tuple[str, ...] | None = None,
):
    """Create a loopback-only ThreadingHTTPServer exposing OpenAI + Open WebUI endpoints."""
    allowed_models = build_allowed_models(model_aliases)

    class Handler(BaseHTTPRequestHandler):
        def handle(self):
            try:
                super().handle()
            except (ConnectionError, TimeoutError):
                pass

        def setup(self):
            super().setup()
            self.connection.settimeout(60)

        def log_message(self, *_):
            pass

        @staticmethod
        def _is_loopback_hostname(host: str | None) -> bool:
            if not host:
                return False
            h = host.lower()
            if h in ("127.0.0.1", "localhost", "::1"):
                return True
            return (
                h.endswith(".localhost")
                and not h.startswith(".")
                and ".." not in h
                and not any(c in h for c in "/@ \\")
            )

        def _is_loopback_origin(self, origin: str | None) -> bool:
            if not origin:
                return True
            parsed = urllib.parse.urlsplit(origin)
            return (
                parsed.scheme in ("http", "https")
                and self._is_loopback_hostname(parsed.hostname)
                and not parsed.path
                and not parsed.query
                and not parsed.fragment
            )

        def _send_cors_headers(self):
            origin = self.headers.get("Origin")
            if origin and self._is_loopback_origin(origin):
                self.send_header("Access-Control-Allow-Origin", origin)
                self.send_header("Vary", "Origin")
                self.send_header("Access-Control-Allow-Methods", "GET, POST, DELETE, OPTIONS")
                self.send_header(
                    "Access-Control-Allow-Headers",
                    "Authorization, Content-Type, X-Agent-Id, X-Session-Id, X-Agent-Release, X-Agent-Ephemeral",
                )
                self.send_header("Access-Control-Expose-Headers", "X-Agent-Id, X-Capacity-Advisory")

        def respond(
            self,
            status: int,
            data,
            content_type: str = "application/json; charset=utf-8",
            extra_headers: dict[str, str] | None = None,
        ):
            if isinstance(data, (dict, list)):
                data = json.dumps(data).encode()
            elif isinstance(data, str):
                data = data.encode()
            self.send_response(status)
            self.send_header("Content-Type", content_type)
            self.send_header("Content-Length", str(len(data)))
            self.send_header("X-Content-Type-Options", "nosniff")
            self.send_header("Cache-Control", "no-store")
            self._send_cors_headers()
            if extra_headers:
                for k, v in extra_headers.items():
                    self.send_header(k, v)
            self.end_headers()
            self.wfile.write(data)

        def error(self, status: int, message: str):
            self.respond(
                status,
                {
                    "error": {
                        "message": message,
                        "type": "server_error" if status >= 500 else "invalid_request_error",
                    }
                },
            )

        def _respond_agent_slots_full(self, exc: AgentSlotsFullError):
            self.respond(
                429,
                {
                    "error": {
                        "message": str(exc),
                        "type": "rate_limit_error",
                        "code": "agent_slots_full",
                        "agent_slots": exc.summary,
                    }
                },
                extra_headers={"Retry-After": str(max(1, int(math.ceil(exc.retry_after_s))))},
            )

        def _respond_capacity_deferred(self, eng, decision: AdmissionDecision):
            code = "agent_slots_full" if decision.limiting_resource == "manual_cap" else "agent_capacity_deferred"
            self.respond(
                429,
                {
                    "error": {
                        "message": f"agent admission deferred: {decision.reason}",
                        "type": "rate_limit_error",
                        "code": code,
                        "reason": decision.reason,
                        "limiting_resource": decision.limiting_resource,
                        "capacity": decision.capacity_snapshot,
                        "agent_slots": eng.agent_slots_summary(),
                    }
                },
                extra_headers={"Retry-After": str(max(1, int(math.ceil(decision.retry_after_s))))},
            )

        def local(self) -> bool:
            srv_port = self.server.server_port
            host_hdr = self.headers.get("Host") or ""
            suffix = f":{srv_port}"
            host_ok = host_hdr in {f"{host}{suffix}" for host in ("127.0.0.1", "localhost", "[::1]")}
            if not host_ok and host_hdr.endswith(suffix):
                host_ok = self._is_loopback_hostname(host_hdr[: -len(suffix)])
            origin = self.headers.get("Origin")
            if not host_ok or not self._is_loopback_origin(origin):
                self.error(403, "loopback clients only")
                return False
            return True

        def do_OPTIONS(self):
            if not self.local():
                return
            self.send_response(204)
            self._send_cors_headers()
            self.send_header("Content-Length", "0")
            self.end_headers()

        def do_GET(self):
            if not self.local():
                return
            eng = self.server.engine
            req_path = self.path.split("?", 1)[0]
            if req_path == "/health":
                active = eng.active_requests
                slots_proc = eng.slots_processing
                cap = eng.capacity_snapshot()
                agent_summary = eng.agent_slots_summary()
                if cap["mode"] == "adaptive":
                    agent_summary = dict(agent_summary)
                    agent_summary["total"] = cap["effective_agent_slots"]
                    agent_summary["available"] = cap["available_agent_slots"]
                    agent_summary["is_full"] = cap["available_agent_slots"] == 0
                payload = {
                    "status": "ok",
                    "model": MODEL_ID,
                    "context": eng.ctx,
                    "max_batch": eng.max_batch_size,
                    "mtp": eng.mtp,
                    "active_requests": active,
                    "slots_processing": slots_proc,
                    "slots_idle": max(0, eng.max_batch_size - slots_proc),
                    "queued_requests": eng.queued_requests,
                    "active_heavy_prefills": eng.active_heavy_prefills,
                    "max_concurrent_prefills": eng.max_concurrent_prefills,
                    "free_vram_mib": eng.free_vram_mib(),
                    "agent_slots_total": agent_summary["total"],
                    "agent_slots_occupied": agent_summary["occupied"],
                    "agent_slots_processing": agent_summary["processing"],
                    "agent_slots_warm": agent_summary["warm"],
                    "agent_slots_available": agent_summary["available"],
                    "agent_slots": agent_summary,
                    "capacity": cap,
                }
                if getattr(eng, "moe_shadow", None) is not None:
                    payload["moe_shadow"] = {
                        "enabled": True,
                        "total_dispatches": eng.moe_shadow.total_dispatches,
                        "dropped_batches": eng.moe_shadow.dropped_batches,
                    }
                self.respond(200, payload)
            elif req_path == "/slots":
                self.respond(200, eng.slots_snapshot())
            elif req_path == "/metrics":
                body = eng.metrics_prometheus().encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Type", "text/plain; version=0.0.4; charset=utf-8")
                self.send_header("Content-Length", str(len(body)))
                self._send_cors_headers()
                self.end_headers()
                self.wfile.write(body)
            elif req_path == "/props":
                self.respond(
                    200,
                    {
                        "total_slots": eng.max_batch_size,
                        "default_generation_settings": {"n_ctx": eng.ctx},
                        "model_id": MODEL_ID,
                        "engine": "exl3-rocm",
                        "mtp": eng.mtp,
                        "max_agent_slots": eng.max_agent_slots,
                        "agent_idle_ttl_s": eng.agent_idle_ttl_s,
                        "enforce_agent_slots": eng.enforce_agent_slots,
                    },
                )
            elif req_path == "/v1/agents":
                cap = eng.capacity_snapshot()
                snap = eng.agent_slots_snapshot()
                snap["capacity"] = cap
                self.respond(200, snap)
            elif req_path == "/v1/exl3/telemetry":
                self.respond(200, eng.exl3_telemetry())
            elif req_path == "/v1/moe/shadow":
                if getattr(eng, "moe_shadow", None) is not None:
                    self.respond(200, eng.moe_shadow.summary())
                else:
                    self.respond(200, {"enabled": False, "passive_shadow_only": True})
            elif req_path == "/v1/models":
                self.respond(
                    200,
                    {
                        "object": "list",
                        "data": [
                            {
                                "id": mid,
                                "object": "model",
                                "created": 0,
                                "owned_by": "local",
                                "context_length": eng.ctx,
                            }
                            for mid in allowed_models
                        ],
                    },
                )
            elif req_path.startswith("/v1/models/"):
                mid = urllib.parse.unquote(req_path[len("/v1/models/"):])
                if mid in allowed_models:
                    self.respond(
                        200,
                        {
                            "id": mid,
                            "object": "model",
                            "created": 0,
                            "owned_by": "local",
                            "context_length": eng.ctx,
                        },
                    )
                else:
                    self.error(404, f"model not found: {mid}")
            elif req_path == "/":
                self.respond(200, _SERVICE_STATUS)
            else:
                self.error(404, "not found")

        def event(self, obj):
            payload = obj if isinstance(obj, str) else json.dumps(obj)
            self.wfile.write(f"data: {payload}\n\n".encode())
            self.wfile.flush()

        def _emit_parsed_events(
            self,
            events: list[dict],
            chunk_fn,
            pending_logprobs: list[dict] | None = None,
        ) -> bool:
            saw_tools = False
            for ev in events:
                kind = ev["type"]
                lp_batch = None
                if pending_logprobs:
                    lp_batch = list(pending_logprobs)
                    pending_logprobs.clear()
                if kind == "reasoning":
                    chunk_fn({"reasoning_content": ev["text"]}, chunk_logprobs=lp_batch)
                elif kind == "content":
                    chunk_fn({"content": ev["text"]}, chunk_logprobs=lp_batch)
                elif kind == "tool_call":
                    saw_tools = True
                    chunk_fn(
                        {
                            "tool_calls": [
                                {
                                    "index": ev["index"],
                                    "id": ev["id"],
                                    "type": "function",
                                    "function": {"name": ev["name"], "arguments": ev["arguments"]},
                                }
                            ]
                        },
                        chunk_logprobs=lp_batch,
                    )
            return saw_tools

        def do_POST(self):
            if not self.local():
                return
            req_path = self.path.split("?", 1)[0]
            if req_path in ("/v1/agents", "/v1/agents/acquire"):
                eng = self.server.engine
                try:
                    size = int(self.headers.get("Content-Length", "0"))
                except ValueError:
                    return self.error(400, "invalid Content-Length")
                if size < 0 or size > MAX_BODY:
                    return self.error(413, f"request body must be between 0 bytes and {MAX_BODY} bytes")
                if size == 0:
                    body = {}
                else:
                    if self.headers.get_content_type() != "application/json" or self.headers.get("Transfer-Encoding"):
                        return self.error(415, "send application/json with Content-Length")
                    try:
                        body = json.loads(self.rfile.read(size))
                    except (ValueError, RecursionError):
                        return self.error(400, "invalid JSON request")
                    except TimeoutError:
                        return self.error(408, "request body timed out")
                if not isinstance(body, dict):
                    return self.error(400, "body must be a JSON object")
                agent_id = body.get("agent_id")
                if agent_id is not None and (not isinstance(agent_id, str) or not agent_id.strip()):
                    return self.error(400, "agent_id must be a non-empty string")
                ttl_s = body.get("ttl_s")
                if ttl_s is not None and (not isinstance(ttl_s, (int, float)) or isinstance(ttl_s, bool) or ttl_s <= 0):
                    return self.error(400, "ttl_s must be a positive number")
                metadata = body.get("metadata")
                if metadata is not None and not isinstance(metadata, dict):
                    return self.error(400, "metadata must be an object")
                extra_headers: dict[str, str] = {}
                if eng.capacity.mode == "adaptive":
                    is_existing = eng.agent_slots.is_known_agent(explicit_id=agent_id)
                    decision = eng.check_agent_admission(
                        is_existing_agent=is_existing,
                        estimated_prompt_tokens=0,
                    )
                    if not decision.allowed:
                        if eng.enforce_agent_slots:
                            return self._respond_capacity_deferred(eng, decision)
                        extra_headers["X-Capacity-Advisory"] = (
                            f"defer; reason={decision.reason}; limiting={decision.limiting_resource}"
                        )
                try:
                    agent, created = eng.agent_slots.acquire(agent_id, ttl_s=ttl_s, metadata=metadata)
                except AgentSlotsFullError as exc:
                    return self._respond_agent_slots_full(exc)
                extra_headers["X-Agent-Id"] = agent["agent_id"]
                return self.respond(
                    200,
                    {
                        "agent_id": agent["agent_id"],
                        "created": created,
                        "agent": agent,
                        "agent_slots": eng.agent_slots_summary(),
                    },
                    extra_headers=extra_headers,
                )
            if req_path not in ("/v1/chat/completions", "/v1/completions"):
                return self.error(404, "not found")
            if self.headers.get_content_type() != "application/json" or self.headers.get("Transfer-Encoding"):
                return self.error(415, "send application/json with Content-Length")
            try:
                size = int(self.headers.get("Content-Length", "0"))
            except ValueError:
                return self.error(400, "invalid Content-Length")
            if not 0 < size <= MAX_BODY:
                return self.error(413, f"request body must be between 1 byte and {MAX_BODY} bytes")

            eng = self.server.engine
            try:
                raw_data = json.loads(self.rfile.read(size))
                if req_path == "/v1/completions":
                    req = legacy_completion_request(
                        raw_data,
                        allowed_models=allowed_models,
                        max_batch_size=eng.max_batch_size,
                    )
                else:
                    req = completion_request(
                        raw_data,
                        allowed_models=allowed_models,
                        max_batch_size=eng.max_batch_size,
                    )
                explicit_id, id_source = extract_explicit_agent_id(self.headers, raw_data)
                release_on_finish = extract_release_flag(self.headers, raw_data)
                ephemeral_reason: str | None = None
                if explicit_id is None:
                    if req_path == "/v1/completions":
                        prefix_hashes, min_prefix_len = text_prefix_hashes(raw_data.get("prompt"))
                    else:
                        ephemeral_reason = detect_ephemeral_task(raw_data)
                        if ephemeral_reason:
                            release_on_finish = True
                            prefix_hashes, min_prefix_len = [], 1
                        else:
                            prefix_hashes, min_prefix_len = chat_prefix_hashes(raw_data.get("messages") or [])
                else:
                    prefix_hashes, min_prefix_len = [], 1
            except (ValueError, RecursionError) as exc:
                message = str(exc) if type(exc) is ValueError else "invalid JSON request"
                return self.error(400, message)
            except TimeoutError:
                return self.error(408, "request body timed out")

            req_extra_headers: dict[str, str] = {}
            if eng.capacity.mode == "adaptive" and ephemeral_reason is None:
                if req_path == "/v1/completions":
                    est_tokens = len(str(raw_data.get("prompt") or "")) // 4
                else:
                    est_chars = 0
                    est_images = 0
                    for msg in (raw_data.get("messages") or []):
                        if not isinstance(msg, dict):
                            continue
                        content = msg.get("content")
                        if isinstance(content, str):
                            est_chars += len(content)
                        elif isinstance(content, list):
                            for part in content:
                                if isinstance(part, dict):
                                    if part.get("type") == "image_url":
                                        est_images += 1
                                    else:
                                        est_chars += len(str(part.get("text") or ""))
                        elif content is not None:
                            est_chars += len(str(content))
                    est_tokens = (est_chars // 4) + (est_images * 256)
                is_existing = eng.agent_slots.is_known_agent(
                    explicit_id=explicit_id,
                    prefix_hashes=prefix_hashes,
                    min_prefix_len=min_prefix_len,
                )
                decision = eng.check_agent_admission(
                    is_existing_agent=is_existing,
                    estimated_prompt_tokens=est_tokens,
                )
                if not decision.allowed:
                    if eng.enforce_agent_slots:
                        return self._respond_capacity_deferred(eng, decision)
                    req_extra_headers["X-Capacity-Advisory"] = (
                        f"defer; reason={decision.reason}; limiting={decision.limiting_resource}"
                    )

            try:
                agent_id = eng.agent_slots.begin_request(
                    explicit_id=explicit_id,
                    identity_source=id_source,
                    prefix_hashes=prefix_hashes,
                    min_prefix_len=min_prefix_len,
                    release_on_finish=release_on_finish,
                    ephemeral_reason=ephemeral_reason,
                )
            except AgentSlotsFullError as exc:
                return self._respond_agent_slots_full(exc)

            sched_meta = parse_request_metadata(raw_data, self.headers, agent_id=agent_id)
            if req_path == "/v1/completions":
                self._handle_legacy_completions(
                    eng,
                    req,
                    agent_id=agent_id,
                    extra_headers=req_extra_headers or None,
                    scheduling_metadata=sched_meta,
                )
            else:
                self._handle_chat_completions(
                    eng,
                    req,
                    agent_id=agent_id,
                    extra_headers=req_extra_headers or None,
                    scheduling_metadata=sched_meta,
                )

        def _handle_legacy_completions(
            self,
            eng,
            req: dict,
            agent_id: str | None = None,
            extra_headers: dict[str, str] | None = None,
            scheduling_metadata: RequestMetadata | None = None,
        ):
            started = False
            submitted = False
            handles: list[RequestHandle] = []
            start_time = time.perf_counter()
            try:
                prompt = eng.render_raw(req["prompt"])
                for i in range(req["n"]):
                    job_seed = None if req["seed"] is None else (req["seed"] + i)
                    handles.append(
                        eng.submit(
                            prompt,
                            max_tokens=req["limit"],
                            temperature=req["temp"],
                            top_p=req["top_p"],
                            top_k=req["top_k"],
                            min_p=req["min_p"],
                            repetition_penalty=req["repetition_penalty"],
                            presence_penalty=req["presence_penalty"],
                            frequency_penalty=req["frequency_penalty"],
                            logit_bias=req["logit_bias"],
                            seed=job_seed,
                            stop=req["stop"],
                            return_probs=(req["logprobs"] is not None),
                            return_top_tokens=(req["logprobs"] or 0),
                            agent_id=agent_id if i == 0 else None,
                            scheduling_metadata=scheduling_metadata if i == 0 else None,
                        )
                    )
                    submitted = True
                base = {"id": "cmpl-" + uuid.uuid4().hex, "created": int(time.time()), "model": req["model"]}

                if req["stream"]:
                    handle = handles[0]
                    self.send_response(200)
                    self.send_header("Content-Type", "text/event-stream; charset=utf-8")
                    self.send_header("Cache-Control", "no-store")
                    self.send_header("Connection", "close")
                    if agent_id is not None:
                        self.send_header("X-Agent-Id", agent_id)
                    if extra_headers:
                        for k, v in extra_headers.items():
                            self.send_header(k, v)
                    self._send_cors_headers()
                    self.end_headers()
                    started = True
                    self.close_connection = True

                    def emit_chunk(text_piece: str, lp_obj=None, reason=None):
                        self.event(
                            {
                                **base,
                                "object": "text_completion",
                                "choices": [
                                    {
                                        "text": text_piece,
                                        "index": 0,
                                        "logprobs": lp_obj,
                                        "finish_reason": reason,
                                    }
                                ],
                                **({"usage": None} if req["include_usage"] else {}),
                            }
                        )

                    char_offset = 0
                    if req["echo"]:
                        emit_chunk(req["prompt"], None, None)
                        char_offset = len(req["prompt"])

                    while True:
                        item = handle.queue.get()
                        if item is None:
                            break
                        if handle.return_probs:
                            piece, step_lp = item
                            lp_obj = _format_legacy_logprobs(
                                step_lp, req["logprobs"], start_offset=char_offset
                            )
                        else:
                            piece = item
                            lp_obj = None
                        char_offset += len(piece)
                        emit_chunk(piece, lp_obj, None)

                    if handle.state.error is not None:
                        raise handle.state.error
                    emit_chunk("", None, handle.state.finish_reason or "stop")
                    if req["include_usage"]:
                        self.event(
                            {
                                **base,
                                "object": "text_completion",
                                "choices": [],
                                "usage": _usage_dict(handle.state),
                            }
                        )
                    self.event("[DONE]")
                else:
                    choices: list[dict] = []
                    for i, handle in enumerate(handles):
                        parts: list[str] = []
                        all_lp: list[dict] = []
                        while True:
                            item = handle.queue.get()
                            if item is None:
                                break
                            if handle.return_probs:
                                piece, step_lp = item
                                all_lp.extend(step_lp)
                            else:
                                piece = item
                            parts.append(piece)
                        if handle.state.error is not None:
                            raise handle.state.error
                        prefix = req["prompt"] if req["echo"] else ""
                        lp_obj = (
                            _format_legacy_logprobs(
                                all_lp, req["logprobs"], start_offset=len(prefix)
                            )
                            if req["logprobs"] is not None
                            else None
                        )
                        choices.append(
                            {
                                "text": prefix + "".join(parts),
                                "index": i,
                                "logprobs": lp_obj,
                                "finish_reason": handle.state.finish_reason or "stop",
                            }
                        )
                    resp_headers = dict(extra_headers or {})
                    if agent_id is not None:
                        resp_headers["X-Agent-Id"] = agent_id
                    self.respond(
                        200,
                        {
                            **base,
                            "object": "text_completion",
                            "choices": choices,
                            "usage": _usage_dict_multi([h.state for h in handles]),
                        },
                        extra_headers=resp_headers or None,
                    )
            except (ConnectionError, socket.timeout):
                self.close_connection = True
                for h in handles:
                    eng.cancel(h)
            except Exception as exc:
                for h in handles:
                    eng.cancel(h)
                if started:
                    try:
                        self.event({"error": {"message": "generation failed"}})
                        self.event("[DONE]")
                    except OSError:
                        pass
                else:
                    if isinstance(exc, ValueError):
                        self.error(400, str(exc))
                    else:
                        import traceback as _tb
                        _tb.print_exc(file=sys.stderr)
                        self.error(500, "could not process completion request")
            finally:
                for h in handles:
                    if not h.finished:
                        eng.cancel(h)
                if agent_id is not None and not submitted:
                    eng.agent_slots.finish_request(agent_id)

        def _handle_chat_completions(
            self,
            eng,
            req: dict,
            agent_id: str | None = None,
            extra_headers: dict[str, str] | None = None,
            scheduling_metadata: RequestMetadata | None = None,
        ):
            started = False
            submitted = False
            handles: list[RequestHandle] = []
            start_time = time.perf_counter()
            try:
                render_msgs, render_tools = _apply_tool_choice_to_messages(
                    req["messages"], req["tools"], req["tool_choice"]
                )
                rf_type = req["response_format"].get("type") if req["response_format"] else None
                effective_thinking = False if rf_type in ("json_object", "json_schema") else req["enable_thinking"]
                prompt, embeddings = eng.render_with_embeddings(
                    render_msgs,
                    tools=render_tools,
                    reasoning_effort=req["reasoning_effort"],
                    enable_thinking=effective_thinking,
                    images=req["images"],
                )
                for i in range(req["n"]):
                    job_filters = eng.build_filters(
                        response_format=req["response_format"],
                        tool_choice=req["tool_choice"],
                    )
                    job_seed = None if req["seed"] is None else (req["seed"] + i)
                    handles.append(
                        eng.submit(
                            prompt,
                            max_tokens=req["limit"],
                            temperature=req["temp"],
                            top_p=req["top_p"],
                            top_k=req["top_k"],
                            min_p=req["min_p"],
                            repetition_penalty=req["repetition_penalty"],
                            presence_penalty=req["presence_penalty"],
                            frequency_penalty=req["frequency_penalty"],
                            logit_bias=req["logit_bias"],
                            seed=job_seed,
                            stop=req["stop"],
                            filters=job_filters,
                            embeddings=embeddings,
                            return_probs=req["logprobs"],
                            return_top_tokens=req["top_logprobs"],
                            agent_id=agent_id if i == 0 else None,
                            scheduling_metadata=scheduling_metadata if i == 0 else None,
                            has_tools=bool(render_tools),
                        )
                    )
                    if i == 0:
                        submitted = True
                base = {"id": "chatcmpl-" + uuid.uuid4().hex, "created": int(time.time()), "model": req["model"]}

                raon_initial_thinking = (
                    getattr(eng, "chat_template_style", "qwen") == "raon"
                    and effective_thinking is not False
                )
                if req["stream"]:
                    handle = handles[0]
                    parser = QwenStreamParser(initial_thinking=raon_initial_thinking)
                    self.send_response(200)
                    self.send_header("Content-Type", "text/event-stream; charset=utf-8")
                    self.send_header("Cache-Control", "no-store")
                    self.send_header("Connection", "close")
                    if agent_id is not None:
                        self.send_header("X-Agent-Id", agent_id)
                    if extra_headers:
                        for k, v in extra_headers.items():
                            self.send_header(k, v)
                    self._send_cors_headers()
                    self.end_headers()
                    started = True
                    self.close_connection = True

                    def chunk(delta, reason=None, chunk_logprobs=None):
                        choice_obj: dict[str, Any] = {
                            "index": 0,
                            "delta": delta,
                            "finish_reason": reason,
                        }
                        if req["logprobs"]:
                            choice_obj["logprobs"] = (
                                {"content": chunk_logprobs} if chunk_logprobs else None
                            )
                        self.event(
                            {
                                **base,
                                "object": "chat.completion.chunk",
                                "choices": [choice_obj],
                                **({"usage": None} if req["include_usage"] else {}),
                            }
                        )

                    chunk({"role": "assistant"})
                    saw_tools = False
                    pending_logprobs: list[dict] = []
                    while True:
                        item = handle.queue.get()
                        if item is None:
                            break
                        if handle.return_probs:
                            piece, step_lp = item
                            pending_logprobs.extend(step_lp)
                        else:
                            piece = item
                        if self._emit_parsed_events(parser.feed(piece), chunk, pending_logprobs):
                            saw_tools = True
                    if self._emit_parsed_events(parser.finalize(), chunk, pending_logprobs):
                        saw_tools = True
                    if handle.state.error is not None:
                        raise handle.state.error
                    finish_reason = (
                        "tool_calls"
                        if saw_tools and handle.state.finish_reason == "stop"
                        else (handle.state.finish_reason or "stop")
                    )
                    chunk({}, finish_reason, chunk_logprobs=(pending_logprobs or None))
                    if req["include_usage"]:
                        self.event(
                            {
                                **base,
                                "object": "chat.completion.chunk",
                                "choices": [],
                                "usage": _usage_dict(handle.state),
                            }
                        )
                    self.event("[DONE]")
                else:
                    choices: list[dict] = []
                    for idx, handle in enumerate(handles):
                        parser = QwenStreamParser(initial_thinking=raon_initial_thinking)
                        reasoning_parts: list[str] = []
                        content_parts: list[str] = []
                        tool_calls: list[dict] = []
                        collected_logprobs: list[dict] = []

                        def collect(events: list[dict]) -> None:
                            for ev in events:
                                if ev["type"] == "reasoning":
                                    reasoning_parts.append(ev["text"])
                                elif ev["type"] == "content":
                                    content_parts.append(ev["text"])
                                elif ev["type"] == "tool_call":
                                    tool_calls.append(
                                        {
                                            "id": ev["id"],
                                            "type": "function",
                                            "function": {"name": ev["name"], "arguments": ev["arguments"]},
                                        }
                                    )

                        while True:
                            item = handle.queue.get()
                            if item is None:
                                break
                            if handle.return_probs:
                                piece, step_lp = item
                                collected_logprobs.extend(step_lp)
                            else:
                                piece = item
                            collect(parser.feed(piece))
                        collect(parser.finalize())
                        if handle.state.error is not None:
                            raise handle.state.error

                        finish_reason = (
                            "tool_calls"
                            if tool_calls and handle.state.finish_reason == "stop"
                            else (handle.state.finish_reason or "stop")
                        )
                        content_str = "".join(content_parts)
                        message: dict = {
                            "role": "assistant",
                            "content": content_str if content_str else (None if tool_calls else ""),
                        }
                        if reasoning_parts:
                            message["reasoning_content"] = "".join(reasoning_parts)
                        if tool_calls:
                            message["tool_calls"] = tool_calls

                        choice_obj = {
                            "index": idx,
                            "message": message,
                            "finish_reason": finish_reason,
                        }
                        if req["logprobs"]:
                            choice_obj["logprobs"] = {"content": collected_logprobs}
                        choices.append(choice_obj)

                    resp_headers = dict(extra_headers or {})
                    if agent_id is not None:
                        resp_headers["X-Agent-Id"] = agent_id
                    self.respond(
                        200,
                        {
                            **base,
                            "object": "chat.completion",
                            "choices": choices,
                            "usage": _usage_dict_multi([h.state for h in handles]),
                        },
                        extra_headers=resp_headers or None,
                    )

                if request_metrics:
                    st = handles[0].state
                    print(
                        json.dumps(
                            {
                                "event": "chat_complete",
                                "id": base["id"],
                                "stream": req["stream"],
                                "request_wall_ms": round((time.perf_counter() - start_time) * 1e3, 2),
                                **_usage_dict_multi([h.state for h in handles]),
                                "accepted_draft_tokens": st.accepted_draft_tokens,
                                "rejected_draft_tokens": st.rejected_draft_tokens,
                                "time_prefill": st.time_prefill,
                                "time_generate": st.time_generate,
                            }
                        ),
                        flush=True,
                    )
            except (ConnectionError, socket.timeout):
                self.close_connection = True
                for h in handles:
                    eng.cancel(h)
            except Exception as exc:
                for h in handles:
                    eng.cancel(h)
                if started:
                    try:
                        self.event({"error": {"message": "generation failed"}})
                        self.event("[DONE]")
                    except OSError:
                        pass
                else:
                    if isinstance(exc, ValueError):
                        self.error(400, str(exc))
                    else:
                        import traceback as _tb
                        _tb.print_exc(file=sys.stderr)
                        self.error(500, "could not process chat request")
            finally:
                for h in handles:
                    if not h.finished:
                        eng.cancel(h)
                if agent_id is not None and not submitted:
                    eng.agent_slots.finish_request(agent_id)

        def do_DELETE(self):
            if not self.local():
                return
            eng = self.server.engine
            parsed = urllib.parse.urlsplit(self.path)
            req_path = parsed.path
            if req_path == "/v1/agents":
                qs = urllib.parse.parse_qs(parsed.query)
                include_processing = str((qs.get("include_processing") or ["false"])[0]).lower() in ("1", "true", "yes")
                implicit_only = str((qs.get("implicit_only") or ["false"])[0]).lower() in ("1", "true", "yes")
                res = eng.agent_slots.release_warm(
                    include_explicit=not implicit_only,
                    include_processing=include_processing,
                )
                return self.respond(
                    200,
                    {
                        **res,
                        "agent_slots": eng.agent_slots_summary(),
                    },
                )
            if req_path.startswith("/v1/agents/"):
                agent_id = urllib.parse.unquote(req_path[len("/v1/agents/"):]).strip()
                if not agent_id:
                    return self.error(400, "agent_id is required")
                found, deferred = eng.agent_slots.release(agent_id)
                if not found:
                    return self.error(404, f"agent not found: {agent_id}")
                return self.respond(
                    200,
                    {
                        "released": True,
                        "deferred": deferred,
                        "agent_id": agent_id,
                        "agent_slots": eng.agent_slots_summary(),
                    },
                )
            self.error(404, "not found")

    class _Server(ThreadingHTTPServer):
        daemon_threads = True

    server = _Server(("127.0.0.1", port), Handler, bind_and_activate=False)
    try:
        server.server_bind()
        server.engine = engine
        if activate:
            server.server_activate()
        return server
    except BaseException:
        server.server_close()
        raise


def _suppress_windows_console_popups() -> None:
    if os.name != "nt":
        return
    import subprocess

    if getattr(subprocess.Popen.__init__, "_exl3_no_window", False):
        return
    orig_init = subprocess.Popen.__init__
    create_no_window = getattr(subprocess, "CREATE_NO_WINDOW", 0x08000000)
    console_flags = (
        create_no_window
        | getattr(subprocess, "CREATE_NEW_CONSOLE", 0x00000010)
        | getattr(subprocess, "DETACHED_PROCESS", 0x00000008)
    )

    def _no_window_init(self, *args, **kwargs):
        flags = kwargs.get("creationflags", 0)
        if not (flags & console_flags):
            kwargs["creationflags"] = flags | create_no_window
        return orig_init(self, *args, **kwargs)

    _no_window_init._exl3_no_window = True  # type: ignore[attr-defined]
    subprocess.Popen.__init__ = _no_window_init  # type: ignore[method-assign]


def main() -> int:
    _suppress_windows_console_popups()
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--model-dir", type=Path, required=True)
    ap.add_argument("--port", type=int, default=8081)
    ap.add_argument("--ctx", type=int, default=32768)
    ap.add_argument("--kv", type=int, choices=(2, 3, 4, 8), default=4)
    ap.add_argument("--mtp", type=int, choices=(0, 1, 2, 3, 4), default=4)
    ap.add_argument("--sparse-head", type=int, default=8192)
    ap.add_argument("--draft-max-rows", type=int, default=16)
    ap.add_argument(
        "--adaptive-draft-rows",
        action=argparse.BooleanOptionalAction,
        default=os.environ.get("EXL3_ADAPTIVE_DRAFT_ROWS", "1") != "0",
        help="Cap draft_max_rows to 8 at <=2 active jobs and restore configured ceiling at >=3 (default: enabled)",
    )
    ap.add_argument("--max-batch", type=int, choices=range(1, 9), default=4)
    ap.add_argument("--chunk", type=int, default=2048)
    ap.add_argument("--shared-chunk", type=int, default=256)
    ap.add_argument("--prefill-cooldown", type=int, default=1)
    ap.add_argument(
        "--cpu-cache-mib",
        type=int,
        default=0,
        help="Host RAM KV cache size in MiB (0 = auto-size from available system RAM)",
    )
    ap.add_argument(
        "--state-mib",
        type=int,
        default=0,
        help="Host RAM recurrent state cache size in MiB (0 = auto-size from available system RAM)",
    )
    ap.add_argument(
        "--adaptive-capacity",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Dynamically size agent capacity and admission control from live RAM/VRAM/KV telemetry (default: enabled)",
    )
    ap.add_argument("--checkpoint-interval", type=int, default=32768)
    ap.add_argument("--gdn-single-fence", action="store_true")
    ap.add_argument(
        "--gdn-ckpt-compress",
        type=str,
        choices=("off", "int8_per_head", "int8_per_channel", "fp8_e4m3"),
        default=None,
        help="Compress stashed GDN recurrent checkpoints (default: env EXL3_GDN_CKPT_COMPRESS or off)",
    )
    ap.add_argument(
        "--qsa-gfx1201-tune",
        action="store_true",
        help="Enable opt-in RDNA 4 (gfx1201) QSA sparse attention auto-tuner (sets EXL3_QSA_GFX1201_TUNE=1)",
    )
    ap.add_argument("--engram-ram", action="store_true")
    ap.add_argument("--request-metrics", action="store_true")
    ap.add_argument("--moe-shadow", action="store_true", default=os.environ.get("EXL3_MOE_SHADOW") == "1")
    ap.add_argument("--moe-shadow-state", type=Path, default=Path(".local/moe-shadow-state.json.gz"))
    ap.add_argument("--moe-shadow-pcie-gbps", type=float, default=10.2)
    ap.add_argument("--moe-shadow-budgets", type=str, default="4.0,6.0,8.0")
    ap.add_argument("--moe-shadow-flush-sec", type=float, default=60.0)
    ap.add_argument(
        "--moe-offload-policy",
        type=str,
        choices=("none", "resident", "static_pin", "lru", "hybrid_pin_lru", "adaptive_predictive"),
        default="none",
    )
    ap.add_argument("--moe-offload-budget-gib", type=float, default=7.5)
    ap.add_argument("--moe-offload-pool-slots", type=int, default=None)
    ap.add_argument("--moe-offload-per-layer-reserved", type=int, default=0)
    ap.add_argument("--moe-offload-shadow-state", type=Path, default=None)
    ap.add_argument(
        "--hip-graphs",
        action="store_true",
        help="Enable bucketed HIP Graph capture/replay for zero-sync decode (sets EXL3_HIP_GRAPH_DECODE=1)",
    )
    ap.add_argument("--min-free-vram-mib", type=int, default=300)
    ap.add_argument("--spec-disable-at-batch", type=int, default=0)
    ap.add_argument(
        "--prompt-lookup",
        action="store_true",
        help="Enable zero-cost suffix n-gram prompt lookup drafter (opt-in; env EXL3_PROMPT_LOOKUP=1)",
    )
    ap.add_argument(
        "--adaptive-per-stream-spec",
        action="store_true",
        help="Enable per-stream EWMA acceptance-rate speculative depth controller (opt-in; env EXL3_ADAPTIVE_PER_STREAM_DEPTH=1)",
    )
    ap.add_argument(
        "--vision-pinned",
        action="store_true",
        help="Load vision encoder pinned in host memory when the model provides a vision tower",
    )
    ap.add_argument(
        "--model-alias",
        action="append",
        default=[],
        help="Optional extra model ID alias(es), repeatable or comma-separated",
    )
    ap.add_argument(
        "--max-agent-slots",
        type=int,
        default=0,
        help="Max logical agent slots to report/enforce (0 = auto: 12 with RAM cache, else max_batch)",
    )
    ap.add_argument(
        "--agent-idle-ttl",
        type=float,
        default=DEFAULT_AGENT_IDLE_TTL_S,
        help="Seconds an idle warm agent retains its agent slot before expiring",
    )
    ap.add_argument(
        "--enforce-agent-slots",
        action="store_true",
        help="Reject new agents with HTTP 429 when all agent slots are occupied",
    )
    ap.add_argument(
        "--max-concurrent-prefills",
        type=int,
        default=1,
        help="Max concurrent heavy cold prefills admitted to GPU batch slots (0 = unlimited)",
    )
    ap.add_argument(
        "--heavy-prefill-tokens",
        type=int,
        default=4096,
        help="Estimated uncached token threshold for classifying a request as a heavy cold prefill",
    )
    ap.add_argument(
        "--adaptive-scheduler",
        action=argparse.BooleanOptionalAction,
        default=None,
        help="Enable opt-in Adaptive Workload-Aware Scheduler and cooperative chunked prefill (env: EXL3_ADAPTIVE_SCHEDULER=1)",
    )
    ap.add_argument(
        "--adaptive-max-agents",
        type=int,
        default=12,
        help="Configurable adaptive agent safety ceiling (default: 12; 0 = uncapped hardware-only)",
    )
    _env_oversub = os.environ.get("EXL3_GPU_BATCH_OVERSUBSCRIPTION", "").strip()
    try:
        _default_oversub = max(1, int(_env_oversub)) if _env_oversub else 4
    except ValueError:
        _default_oversub = 4
    ap.add_argument(
        "--gpu-batch-oversubscription",
        type=int,
        default=_default_oversub,
        help="Adaptive agent-slot multiplier over --max-batch (default: 4; env: EXL3_GPU_BATCH_OVERSUBSCRIPTION)",
    )
    args = ap.parse_args()
    if args.hip_graphs:
        os.environ["EXL3_HIP_GRAPH_DECODE"] = "1"

    if args.qsa_gfx1201_tune:
        os.environ["EXL3_QSA_GFX1201_TUNE"] = "1"

    model_aliases: list[str] = []
    for item in args.model_alias:
        for part in item.split(","):
            part = part.strip()
            if part:
                model_aliases.append(part)

    shadow_predictor = None
    if args.moe_shadow:
        from .moe_shadow import MoEShadowPredictor

        budgets = [float(x.strip()) for x in args.moe_shadow_budgets.split(",") if x.strip()]
        shadow_predictor = MoEShadowPredictor(
            state_path=args.moe_shadow_state,
            budgets_gib=budgets,
            pcie_gbps=args.moe_shadow_pcie_gbps,
            flush_interval_sec=args.moe_shadow_flush_sec,
        )

    # Reserve port before loading the model; do not serve until warmup completes.
    with make_server(
        args.port,
        None,
        activate=False,
        request_metrics=args.request_metrics,
        model_aliases=model_aliases,
    ) as server:
        engine = ContinuousBatchEngine.load(
            args.model_dir,
            ctx=args.ctx,
            kv=args.kv,
            mtp=args.mtp,
            sparse_head=args.sparse_head,
            draft_max_rows=args.draft_max_rows,
            max_batch=args.max_batch,
            chunk=args.chunk,
            shared_chunk=args.shared_chunk,
            prefill_cooldown=args.prefill_cooldown,
            cpu_cache_mib=args.cpu_cache_mib,
            state_mib=args.state_mib,
            checkpoint_interval=args.checkpoint_interval,
            gdn_single_fence=args.gdn_single_fence,
            gdn_ckpt_compress=args.gdn_ckpt_compress,
            qsa_gfx1201_tune=args.qsa_gfx1201_tune,
            engram_ram=args.engram_ram,
            moe_shadow=shadow_predictor,
            adaptive_draft_rows=args.adaptive_draft_rows,
            moe_offload_policy=args.moe_offload_policy,
            moe_offload_budget_gib=args.moe_offload_budget_gib,
            moe_offload_pool_slots=args.moe_offload_pool_slots,
            moe_offload_per_layer_reserved=args.moe_offload_per_layer_reserved,
            moe_offload_shadow_state=args.moe_offload_shadow_state or args.moe_shadow_state,
            min_free_vram_mib=args.min_free_vram_mib,
            spec_disable_at_batch=args.spec_disable_at_batch,
            prompt_lookup=True if args.prompt_lookup else None,
            adaptive_per_stream_spec=True if args.adaptive_per_stream_spec else None,
            vision_pinned=args.vision_pinned,
            max_agent_slots=args.max_agent_slots,
            agent_idle_ttl_s=args.agent_idle_ttl,
            enforce_agent_slots=args.enforce_agent_slots,
            max_concurrent_prefills=args.max_concurrent_prefills,
            heavy_prefill_tokens=args.heavy_prefill_tokens,
            adaptive_scheduler=args.adaptive_scheduler,
            adaptive_capacity=args.adaptive_capacity,
            adaptive_max_agents=args.adaptive_max_agents,
            gpu_batch_oversubscription=args.gpu_batch_oversubscription,
        )
        server.engine = engine
        server.server_activate()

        def _stop(*_):
            raise KeyboardInterrupt

        signal.signal(signal.SIGTERM, _stop)
        print(
            f"exl3-rdna4 server ready: http://127.0.0.1:{args.port}/ "
            f"(ctx={args.ctx}, max_batch={args.max_batch}, "
            f"max_agent_slots={engine.max_agent_slots}, mtp={args.mtp})",
            flush=True,
        )
        try:
            server.serve_forever()
        except KeyboardInterrupt:
            pass
        finally:
            engine.close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
