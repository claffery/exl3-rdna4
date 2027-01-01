"""Standalone OpenAI-compatible HTTP server natively wired to exl3-rdna4 engine modules.

Wires `MoEExpertResidencyManager` (0011 zero-sync GPU residency + 0012 split overlap),
async event-fenced `gdn_restore`, `AdaptiveSpeculativeController`, and RAM-first
`CPUPageCache`/`RecurrentCache` directly into ExLlamaV3 `v1.7.1`.

Usage:
    python -m exl3_rdna4.serve --model-dir /path/to/model --profile auto --port 5000
"""
from __future__ import annotations

import argparse
from collections.abc import Iterator
import inspect
import json
import os
from pathlib import Path
import threading
import time
from typing import Any
import uuid

from . import gdn_restore
from .adaptive_spec import (
    AdaptiveSpeculativeController,
    EngineProfile,
    PROFILES,
    read_gpu_memory_mib,
)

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


def format_chat_prompt(tokenizer: Any, messages: list[dict[str, Any]]) -> str:
    """Format OpenAI chat messages using the tokenizer template or a clean fallback."""
    if not messages:
        return ""
    apply_tpl = getattr(tokenizer, "apply_chat_template", None)
    if callable(apply_tpl):
        try:
            rendered = apply_tpl(messages, tokenize=False, add_generation_prompt=True)
            if isinstance(rendered, str):
                return rendered
        except Exception:
            pass
    parts: list[str] = []
    for msg in messages:
        role = str(msg.get("role", "user")).strip() or "user"
        content = msg.get("content", "")
        if isinstance(content, list):
            content = "".join(
                str(part.get("text", ""))
                for part in content
                if isinstance(part, dict) and part.get("type") == "text"
            )
        parts.append(f"<|im_start|>{role}\n{content}<|im_end|>")
    parts.append("<|im_start|>assistant\n")
    return "\n".join(parts)


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    ap = argparse.ArgumentParser(
        description="Standalone OpenAI-compatible server with native exl3-rdna4 engine hooks."
    )
    env_model = os.environ.get("EXL3_MODEL_DIR", "").strip()
    ap.add_argument(
        "--model-dir",
        type=Path,
        default=Path(env_model) if env_model else None,
        required=not bool(env_model),
        help="Path to EXL3 model directory (or set EXL3_MODEL_DIR)",
    )
    ap.add_argument(
        "--profile",
        choices=("auto", *sorted(PROFILES.keys())),
        default="auto",
        help="Engine profile preset (default: auto selects rtx4070ti-12g <=13.5 GiB, else balanced)",
    )
    ap.add_argument("--host", default="127.0.0.1", help="Bind address (default: 127.0.0.1)")
    ap.add_argument("--port", type=int, default=5000, help="Listen port (default: 5000)")
    ap.add_argument("--model-name", default=None, help="Display model ID for /v1/models")
    ap.add_argument("--ctx", type=int, default=None, help="Override profile KV context pool tokens")
    ap.add_argument(
        "--swarm-size",
        "--max-batch",
        dest="swarm_size",
        type=int,
        default=None,
        help="Override max concurrent streams / swarm size",
    )
    ap.add_argument("--kv-bits", type=int, default=None, choices=(2, 3, 4, 8, 16), help="Override KV bits")
    ap.add_argument("--moe-budget-gib", type=float, default=None, help="Override MoE VRAM budget (GiB)")
    ap.add_argument("--moe-policy", default=None, help="Override MoE offload policy (e.g. none, hybrid_pin_lru)")
    ap.add_argument("--backend", choices=("auto", "rocm", "cuda"), default="auto", help="Backend env mode")
    return ap.parse_args(argv)


class EngineRuntime:
    """Loads ExLlamaV3 v1.7.1 and attaches exl3-rdna4 engine modules cleanly."""

    def __init__(
        self,
        model_dir: Path | str,
        profile: EngineProfile,
        *,
        model_name: str | None = None,
        ctx: int | None = None,
        swarm_size: int | None = None,
        kv_bits: int | None = None,
        moe_budget_gib: float | None = None,
        moe_policy: str | None = None,
        backend: str = "auto",
    ) -> None:
        self.model_dir = Path(model_dir)
        self.profile = profile
        self.model_name = model_name or self.model_dir.name
        self.ctx = int(ctx) if ctx is not None else int(profile.ctx)
        self.max_batch = int(swarm_size) if swarm_size is not None else int(profile.max_batch)
        self.draft_max_rows = (
            16
            if (self.max_batch >= 4 or int(profile.draft_max_rows) > 8)
            else int(profile.draft_max_rows)
        )
        self.kv_bits = int(kv_bits) if kv_bits is not None else int(profile.kv_bits)
        self.moe_policy = (
            moe_policy if moe_policy is not None else profile.moe_offload_policy
        )
        self.moe_budget_gib = (
            float(moe_budget_gib)
            if moe_budget_gib is not None
            else float(profile.moe_offload_budget_gib)
        )
        self.backend = backend
        self.started_at = time.time()
        self._lock = threading.Lock()
        self.config: Any = None
        self.model: Any = None
        self.cache: Any = None
        self.cpu_cache: Any = None
        self.state_cache: Any = None
        self.tokenizer: Any = None
        self.generator: Any = None
        self.moe_manager: Any = None
        self.spec_controller: AdaptiveSpeculativeController | None = None
        self.moe_offload_active: bool = False

    def _effective_backend(self) -> str:
        if self.backend != "auto":
            return self.backend
        try:
            import torch

            if getattr(torch.version, "hip", None):
                return "rocm"
            if getattr(torch.version, "cuda", None):
                return "cuda"
        except Exception:
            pass
        return "auto"

    def load(self) -> None:
        """Apply profile env switches, load model, attach MoE residency, cache, GDN, and generator."""
        backend = self._effective_backend()
        env_map = self.profile.env_overrides(backend=backend)
        offload_enabled = self.moe_policy not in ("", "none", "resident", "off")
        env_map["EXL3_MOE_OFFLOAD"] = "1" if offload_enabled else "0"
        if backend != "cuda" and (self.max_batch >= 4 or self.profile.draft_max_rows > 8):
            env_map["EXL3_ROCM_DECODE_MAX_BSZ"] = "16"
        for key, value in env_map.items():
            os.environ.setdefault(key, value)

        import exllamav3
        from exllamav3 import Cache, Config, Generator, Model, Tokenizer
        from exllamav3.cache import CacheLayer_quant

        self.config = Config.from_directory(str(self.model_dir))
        self.model = Model.from_config(self.config)
        if hasattr(self.model, "load") and callable(self.model.load):
            load_sig = inspect.signature(self.model.load).parameters
            load_kwargs: dict[str, Any] = {}
            if "max_chunk_size" in load_sig:
                load_kwargs["max_chunk_size"] = self.profile.chunk_size
            if "max_batch_size" in load_sig:
                load_kwargs["max_batch_size"] = self.max_batch
            self.model.load(**load_kwargs)

        # Attach MoE expert residency BEFORE allocating KV cache so reclaimed VRAM is available.
        if offload_enabled:
            from .moe_residency import MoEExpertResidencyManager, ResidencyConfig

            rcfg = ResidencyConfig(
                policy=self.moe_policy,
                vram_budget_gib=self.moe_budget_gib,
                pool_slots=self.profile.moe_offload_pool_slots,
                per_layer_reserved=self.profile.moe_offload_per_layer_reserved,
            )
            self.moe_manager = MoEExpertResidencyManager(rcfg)
            self.moe_manager.attach(self.model)
            self.moe_offload_active = True

        cache_kwargs: dict[str, Any] = {"max_num_tokens": self.ctx}
        if self.kv_bits != 16:
            cache_kwargs.update(
                layer_type=CacheLayer_quant,
                k_bits=self.kv_bits,
                v_bits=self.kv_bits,
            )
        self.cache = Cache(self.model, **cache_kwargs)

        if self.profile.gdn_single_fence:
            gdn_restore.enable(self.cache)

        cpu_cache_cls = getattr(exllamav3.cache, "CPUPageCache", None)
        if cpu_cache_cls is not None and self.profile.cpu_cache_mib > 0:
            self.cpu_cache = cpu_cache_cls(
                self.cache,
                max_bytes=self.profile.cpu_cache_mib * (1 << 20),
            )
        rec_cache_cls = getattr(exllamav3.cache, "RecurrentCache", None)
        if rec_cache_cls is not None and self.profile.state_cache_mib > 0:
            self.state_cache = rec_cache_cls(
                self.cache,
                max_bytes=self.profile.state_cache_mib * (1 << 20),
            )

        self.tokenizer = Tokenizer.from_config(self.config)

        gen_kwargs: dict[str, Any] = {}
        gen_params = inspect.signature(Generator.__init__).parameters
        if "draft_max_rows" in gen_params:
            gen_kwargs["draft_max_rows"] = self.draft_max_rows
        if "max_batch_size" in gen_params:
            gen_kwargs["max_batch_size"] = self.max_batch
        if "max_chunk_size" in gen_params:
            gen_kwargs["max_chunk_size"] = self.profile.chunk_size
        if "cpu_page_cache" in gen_params and self.cpu_cache is not None:
            gen_kwargs["cpu_page_cache"] = self.cpu_cache
        if "recurrent_cache" in gen_params and self.state_cache is not None:
            gen_kwargs["recurrent_cache"] = self.state_cache
        if "checkpoint_interval" in gen_params:
            gen_kwargs["checkpoint_interval"] = self.profile.checkpoint_interval

        self.generator = Generator(
            model=self.model,
            cache=self.cache,
            tokenizer=self.tokenizer,
            **gen_kwargs,
        )

        self.spec_controller = AdaptiveSpeculativeController(
            self.generator,
            base_draft_max_rows=self.draft_max_rows,
            spec_disable_at_batch=self.profile.spec_disable_at_batch,
        )

    def generate(
        self,
        prompt: str,
        *,
        max_tokens: int = 512,
        temperature: float = 0.7,
        top_p: float = 0.95,
        stop: list[str] | str | None = None,
    ) -> Iterator[str]:
        """Run one ExLlamaV3 generation job and yield text deltas."""
        from exllamav3 import ArgmaxSampler, ComboSampler, Job

        input_ids = self.tokenizer.encode(prompt, add_bos=True, encode_special_tokens=True)
        sampler = (
            ArgmaxSampler()
            if temperature <= 0.0
            else ComboSampler(temperature=temperature, top_p=top_p)
        )
        stop_conditions: list[Any] = []
        eos_id = getattr(self.tokenizer, "eos_token_id", None)
        if eos_id is not None:
            stop_conditions.append(eos_id)
        if isinstance(stop, str):
            stop_conditions.append(stop)
        elif isinstance(stop, list):
            stop_conditions.extend(stop)

        job = Job(
            input_ids=input_ids,
            max_new_tokens=max_tokens,
            sampler=sampler,
            stop_conditions=stop_conditions or None,
        )

        with self._lock:
            self.generator.enqueue(job)
            if self.spec_controller is not None:
                self.spec_controller.update(max(1, int(self.generator.num_remaining_jobs())))
            try:
                while self.generator.num_remaining_jobs():
                    for event in self.generator.iterate():
                        if event.get("job") is not job:
                            continue
                        if event.get("stage") == "error":
                            raise RuntimeError("Generator job failed") from event.get("error")
                        text = event.get("text")
                        if text:
                            yield text
                        if event.get("eos"):
                            return
            finally:
                if self.spec_controller is not None:
                    self.spec_controller.update(int(self.generator.num_remaining_jobs()))


def create_app(runtime: EngineRuntime) -> Any:
    """Create a FastAPI app exposing OpenAI-compatible endpoints."""
    from fastapi import FastAPI
    from fastapi.responses import StreamingResponse
    from pydantic import BaseModel

    class ChatCompletionRequest(BaseModel):
        model: str | None = None
        messages: list[dict[str, Any]]
        max_tokens: int = 512
        temperature: float = 0.7
        top_p: float = 0.95
        stream: bool = False
        stop: list[str] | str | None = None

    app = FastAPI(title="exl3-rdna4 Inference Server")

    @app.get("/health")
    def health() -> dict[str, Any]:
        return {
            "status": "ok",
            "model": runtime.model_name,
            "profile": runtime.profile.name,
            "swarm_size": runtime.max_batch,
            "ctx": runtime.ctx,
            "kv_bits": runtime.kv_bits,
            "moe_offload": runtime.moe_offload_active,
            "moe_policy": runtime.moe_policy,
            "moe_budget_gib": runtime.moe_budget_gib,
            "uptime_s": round(time.time() - runtime.started_at, 1),
            "vram": read_gpu_memory_mib(),
        }

    @app.get("/v1/models")
    def list_models() -> dict[str, Any]:
        return {
            "object": "list",
            "data": [
                {
                    "id": runtime.model_name,
                    "object": "model",
                    "created": int(time.time()),
                    "owned_by": "exl3-rdna4",
                }
            ],
        }

    @app.post("/v1/chat/completions")
    def chat_completions(request: ChatCompletionRequest) -> Any:
        prompt = format_chat_prompt(runtime.tokenizer, request.messages)
        cmpl_id = f"chatcmpl-{uuid.uuid4().hex[:12]}"
        created = int(time.time())
        model_id = request.model or runtime.model_name

        if not request.stream:
            text = "".join(
                runtime.generate(
                    prompt,
                    max_tokens=request.max_tokens,
                    temperature=request.temperature,
                    top_p=request.top_p,
                    stop=request.stop,
                )
            )
            return {
                "id": cmpl_id,
                "object": "chat.completion",
                "created": created,
                "model": model_id,
                "choices": [
                    {
                        "index": 0,
                        "message": {"role": "assistant", "content": text},
                        "finish_reason": "stop",
                    }
                ],
                "usage": {
                    "prompt_tokens": 0,
                    "completion_tokens": 0,
                    "total_tokens": 0,
                },
            }

        def event_stream() -> Iterator[str]:
            for delta in runtime.generate(
                prompt,
                max_tokens=request.max_tokens,
                temperature=request.temperature,
                top_p=request.top_p,
                stop=request.stop,
            ):
                chunk = {
                    "id": cmpl_id,
                    "object": "chat.completion.chunk",
                    "created": created,
                    "model": model_id,
                    "choices": [
                        {
                            "index": 0,
                            "delta": {"content": delta},
                            "finish_reason": None,
                        }
                    ],
                }
                yield f"data: {json.dumps(chunk)}\n\n"
            final_chunk = {
                "id": cmpl_id,
                "object": "chat.completion.chunk",
                "created": created,
                "model": model_id,
                "choices": [
                    {
                        "index": 0,
                        "delta": {},
                        "finish_reason": "stop",
                    }
                ],
            }
            yield f"data: {json.dumps(final_chunk)}\n\n"
            yield "data: [DONE]\n\n"

        return StreamingResponse(event_stream(), media_type="text/event-stream")

    return app


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    profile = select_profile(args.profile)
    runtime = EngineRuntime(
        args.model_dir,
        profile,
        model_name=args.model_name,
        ctx=args.ctx,
        swarm_size=args.swarm_size,
        kv_bits=args.kv_bits,
        moe_budget_gib=args.moe_budget_gib,
        moe_policy=args.moe_policy,
        backend=args.backend,
    )
    runtime.load()
    app = create_app(runtime)

    import uvicorn

    uvicorn.run(app, host=args.host, port=args.port)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
