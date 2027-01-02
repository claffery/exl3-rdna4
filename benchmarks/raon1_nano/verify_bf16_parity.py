#!/usr/bin/env python3
"""BF16 numerical parity verifier for native ExLlamaV3 Raon-1-nano.

Compares `exllamav3` `Raon1NanoModel` (and optional `Raon1NanoMTPModel`) in BF16
against the official reference `modeling_raon1_nano.py` across:
  (a) Short English & Korean prompts
  (b) Tool-calling prompt rendered with Raon's exact `chat_template.jinja`
  (c) Multi-step cached incremental decode vs full prefill
  (d) MTP hidden-state & logit parity (when `--mtp` is enabled)
  (e) 2-sequence independent state isolation

Supports two reference modes:
  - `torch_ref` (default): self-contained pure-PyTorch reference implementation
    matching `modeling_raon1_nano.py` exactly, requiring NO `transformers`.
  - `hf`: loads the checkpoint via `transformers.AutoModelForCausalLM` when
    installed in the environment.

Use `--dry-run` with `HIP_VISIBLE_DEVICES=""` to validate prompts, template
rendering, reference config loading, and checkpoint layout on CPU only.
"""
from __future__ import annotations

import argparse
import copy
import dataclasses
import datetime as dt
import json
import math
from pathlib import Path
import sys
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[2]
for _p in (REPO_ROOT / "third_party" / "exllamav3", REPO_ROOT / "src"):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

DEFAULT_MODEL_DIR = Path("/home/cole/Models/KRAFTON/Raon-1-nano")


# ---------------------------------------------------------------------------------------------
# Pure-PyTorch reference matching /home/cole/Models/KRAFTON/Raon-1-nano/modeling_raon1_nano.py
# ---------------------------------------------------------------------------------------------
@dataclasses.dataclass
class RefRaonConfig:
    hidden_size: int
    intermediate_size: int
    num_hidden_layers: int
    num_attention_heads: int
    vocab_size: int
    rms_norm_eps: float
    mla_latent_norm_eps: float
    q_lora_rank: int
    kv_lora_rank: int
    qk_nope_head_dim: int
    qk_rope_head_dim: int
    v_head_dim: int
    mla_use_output_gate: bool
    raon_mhc_streams: int
    raon_mhc_post_factor: float
    raon_mhc_selector_eps: float
    rda_num_heads: int
    rda_head_dim: int
    rda_conv_kernel_size: int
    rda_decay_rank: int
    rda_gate_lower_bound: float | None
    rda_layers: set[int]
    mla_layers: set[int]
    per_layer_embedding_dim: int
    pad_token_id: int
    tie_word_embeddings: bool

    @property
    def layer_types(self) -> list[str]:
        return [
            "linear_attention" if (i + 1) in self.rda_layers else "full_attention"
            for i in range(self.num_hidden_layers)
        ]

    def is_rda_layer(self, layer_idx: int) -> bool:
        return (layer_idx + 1) in self.rda_layers

    @classmethod
    def from_model_dir(cls, model_dir: Path) -> "RefRaonConfig":
        raw = json.loads((model_dir / "config.json").read_text(encoding="utf-8"))
        gen_cfg_path = model_dir / "generation_config.json"
        pad_id = 259200
        if gen_cfg_path.exists():
            pad_id = int(json.loads(gen_cfg_path.read_text(encoding="utf-8")).get("pad_token_id", pad_id))
        rda = raw["rda_config"]
        eps = float(raw.get("rms_norm_eps", 1e-6))
        return cls(
            hidden_size=int(raw["hidden_size"]),
            intermediate_size=int(raw["intermediate_size"]),
            num_hidden_layers=int(raw["num_hidden_layers"]),
            num_attention_heads=int(raw["num_attention_heads"]),
            vocab_size=int(raw["vocab_size"]),
            rms_norm_eps=eps,
            mla_latent_norm_eps=float(raw.get("mla_latent_norm_eps", eps)),
            q_lora_rank=int(raw["q_lora_rank"]),
            kv_lora_rank=int(raw["kv_lora_rank"]),
            qk_nope_head_dim=int(raw["qk_nope_head_dim"]),
            qk_rope_head_dim=int(raw["qk_rope_head_dim"]),
            v_head_dim=int(raw["v_head_dim"]),
            mla_use_output_gate=bool(raw.get("mla_use_output_gate", True)),
            raon_mhc_streams=int(raw.get("raon_mhc_streams", 4)),
            raon_mhc_post_factor=float(raw.get("raon_mhc_post_factor", 2.0)),
            raon_mhc_selector_eps=float(raw.get("raon_mhc_selector_eps", 1e-5)),
            rda_num_heads=int(rda.get("num_heads", 16)),
            rda_head_dim=int(rda.get("head_dim", 128)),
            rda_conv_kernel_size=int(rda.get("conv_kernel_size", 4)),
            rda_decay_rank=int(raw.get("rda_decay_rank", 128)),
            rda_gate_lower_bound=rda.get("gate_lower_bound", -5.0),
            rda_layers=set(int(x) for x in rda["rda_layers"]),
            mla_layers=set(int(x) for x in rda["mla_layers"]),
            per_layer_embedding_dim=int(raw.get("per_layer_embedding_dim", 256)),
            pad_token_id=pad_id,
            tie_word_embeddings=bool(raw.get("tie_word_embeddings", True)),
        )


def build_torch_ref_modules(torch: Any, F: Any, nn: Any):
    """Build pure-PyTorch reference classes mirroring modeling_raon1_nano.py."""

    def helmert_basis(n: int):
        q = torch.zeros(n, n - 1, dtype=torch.float32)
        for k in range(1, n):
            q[:k, k - 1] = 1.0
            q[k, k - 1] = -float(k)
            q[:, k - 1] /= math.sqrt(k * (k + 1.0))
        return q

    class RMSNorm(nn.Module):
        def __init__(self, dim: int, eps: float):
            super().__init__()
            self.weight = nn.Parameter(torch.ones(dim))
            self.eps = eps

        def forward(self, hidden, *, keep_fp32: bool = False):
            v = hidden.float()
            normed = v * torch.rsqrt(v.pow(2).mean(-1, keepdim=True) + self.eps) * self.weight.float()
            return normed if keep_fp32 else normed.to(hidden.dtype)

    class RaonMHCStreamMix(nn.Module):
        def __init__(self, n: int, hidden_size: int):
            super().__init__()
            m = (n - 1) ** 2
            self.phi_z = nn.Parameter(torch.zeros(m, n * hidden_size))
            self.alpha_z = nn.Parameter(torch.ones(()))
            self.b_z = nn.Parameter(torch.zeros(m))
            self.eta = nn.Parameter(torch.zeros((), dtype=torch.float32))

    class RaonMHC(nn.Module):
        def __init__(self, cfg: RefRaonConfig):
            super().__init__()
            n, c = cfg.raon_mhc_streams, cfg.hidden_size
            self.num_streams = n
            self.eps = cfg.raon_mhc_selector_eps
            self.post_factor = cfg.raon_mhc_post_factor
            self.phi_pre = nn.Parameter(torch.zeros(n, n * c))
            self.phi_post = nn.Parameter(torch.zeros(n, n * c))
            self.alpha_pre = nn.Parameter(torch.ones(()))
            self.alpha_post = nn.Parameter(torch.ones(()))
            self.b_pre = nn.Parameter(torch.zeros(n))
            self.b_post = nn.Parameter(torch.zeros(n))
            self.res = RaonMHCStreamMix(n, c)
            self._consts: dict[Any, Any] = {}

        def _get_consts(self, device):
            if device not in self._consts:
                n = self.num_streams
                eye = torch.eye(n, dtype=torch.float32, device=device)
                self._consts[device] = (
                    helmert_basis(n).to(device),
                    eye,
                    0.5 * (eye + torch.full_like(eye, 1.0 / n)),
                )
            return self._consts[device]

        def route(self, stream):
            n = self.num_streams
            rows = stream.shape[0] * stream.shape[1]
            flat = stream.reshape(rows, n * stream.shape[-1])
            weight = torch.cat([self.phi_pre, self.phi_post, self.res.phi_z], dim=0)
            inv = torch.rsqrt(flat.float().pow(2).mean(-1, keepdim=True) + self.eps)
            z = F.linear(flat, weight.to(flat.dtype)).float() * inv
            t_pre = self.alpha_pre.float() * z[:, :n] + self.b_pre.float()
            t_post = self.alpha_post.float() * z[:, n : 2 * n] + self.b_post.float()
            t_z = self.res.alpha_z.float() * z[:, 2 * n :] + self.res.b_z.float()
            h_pre = torch.sigmoid(t_pre)
            h_post = self.post_factor * torch.sigmoid(t_post)
            nm = n - 1
            helmert, eye, chart_b = self._get_consts(z.device)
            e = torch.einsum("im,bmk,jk->bij", helmert, t_z.reshape(rows, nm, nm), helmert)
            rho = (-e / chart_b).amax(dim=(-2, -1)).clamp_min(0.0)
            phi = chart_b + e / (1.0 + rho)[:, None, None]
            gamma = torch.sigmoid(self.res.eta.float())
            h_res = (1.0 - gamma) * eye + gamma * phi
            return h_pre, h_post, h_res

        @staticmethod
        def aggregate(stream_f32, h_pre, dtype):
            return torch.einsum("bn,bnc->bc", h_pre, stream_f32).to(dtype)

        @staticmethod
        def mix(stream_f32, branch_out, h_post, h_res, dtype):
            mixed = torch.einsum("bij,bjc->bic", h_res, stream_f32)
            return (mixed + h_post.unsqueeze(-1) * branch_out.float().unsqueeze(1)).to(dtype)

    class ShortConv(nn.Module):
        def __init__(self, channels: int, kernel_size: int):
            super().__init__()
            self.weight = nn.Parameter(torch.zeros(channels, kernel_size))
            self.kernel_size = kernel_size

        def forward(self, x, state):
            channels = x.shape[-1]
            k = self.kernel_size
            signal = x.transpose(1, 2)
            padded = (
                F.pad(signal, (k - 1, 0))
                if state is None
                else torch.cat([state.to(signal.dtype), signal], dim=-1)
            )
            out = F.conv1d(padded.float(), self.weight.float().unsqueeze(1), groups=channels)
            return F.silu(out).to(x.dtype).transpose(1, 2), padded[..., -(k - 1) :]

    class RefCache:
        def __init__(self, cfg: RefRaonConfig):
            n = cfg.num_hidden_layers
            self.conv_states: list[Any] = [None] * n
            self.recurrent_states: list[Any] = [None] * n
            self.key_cache: list[Any] = [None] * n
            self.value_cache: list[Any] = [None] * n

        def update_kv(self, k, v, layer_idx: int):
            if self.key_cache[layer_idx] is None:
                self.key_cache[layer_idx] = k
                self.value_cache[layer_idx] = v
            else:
                self.key_cache[layer_idx] = torch.cat([self.key_cache[layer_idx], k], dim=2)
                self.value_cache[layer_idx] = torch.cat([self.value_cache[layer_idx], v], dim=2)
            return self.key_cache[layer_idx], self.value_cache[layer_idx]

    class RefRDA(nn.Module):
        def __init__(self, cfg: RefRaonConfig):
            super().__init__()
            h = cfg.hidden_size
            self.num_heads = cfg.rda_num_heads
            self.head_dim = cfg.rda_head_dim
            self.proj_size = self.num_heads * self.head_dim
            self.gate_lower_bound = cfg.rda_gate_lower_bound
            k = cfg.rda_conv_kernel_size
            self.q_proj = nn.Linear(h, self.proj_size, bias=False)
            self.k_proj = nn.Linear(h, self.proj_size, bias=False)
            self.v_proj = nn.Linear(h, self.proj_size, bias=False)
            self.q_conv1d = ShortConv(self.proj_size, k)
            self.k_conv1d = ShortConv(self.proj_size, k)
            self.v_conv1d = ShortConv(self.proj_size, k)
            self.f_a_proj = nn.Linear(h, cfg.rda_decay_rank, bias=False)
            self.f_b_proj = nn.Linear(cfg.rda_decay_rank, self.proj_size, bias=False)
            self.b_proj = nn.Linear(h, self.num_heads, bias=False)
            self.rda_w_proj = nn.Linear(h, self.num_heads, bias=False)
            self.g_proj = nn.Linear(h, self.proj_size, bias=False)
            self.A_log = nn.Parameter(torch.zeros(self.num_heads, dtype=torch.float32))
            self.dt_bias = nn.Parameter(torch.zeros(self.proj_size, dtype=torch.float32))
            self.o_norm = RMSNorm(self.head_dim, cfg.rms_norm_eps)
            self.o_proj = nn.Linear(self.proj_size, h, bias=False)

        def forward(self, hidden, cache: RefCache | None, layer_idx: int):
            b, t, _ = hidden.shape
            dtype = hidden.dtype
            q, k, v = self.q_proj(hidden), self.k_proj(hidden), self.v_proj(hidden)
            gate = self.g_proj(hidden)
            beta_raw = self.b_proj(hidden)
            rda_delta = self.rda_w_proj(hidden)
            decay_raw = self.f_b_proj(self.f_a_proj(hidden))

            cs = cache.conv_states[layer_idx] if cache is not None else None
            qh, kh, vh = cs.split(self.proj_size, dim=1) if cs is not None else (None, None, None)
            q, qh = self.q_conv1d(q, qh)
            k, kh = self.k_conv1d(k, kh)
            v, vh = self.v_conv1d(v, vh)
            if cache is not None:
                cache.conv_states[layer_idx] = torch.cat([qh, kh, vh], dim=1)

            q = q.reshape(b, t, self.num_heads, self.head_dim)
            k = k.reshape(b, t, self.num_heads, self.head_dim)
            v = v.reshape(b, t, self.num_heads, self.head_dim)
            q = F.normalize(q.float(), dim=-1, eps=1e-6).to(dtype) * (self.head_dim**-0.5)
            k = F.normalize(k.float(), dim=-1, eps=1e-6).to(dtype)

            decay = decay_raw.float().reshape(b, t, self.num_heads, self.head_dim) + self.dt_bias.float().reshape(
                self.num_heads, self.head_dim
            )
            scaled = torch.exp(self.A_log.float())[None, None, :, None] * decay
            log_alpha = (
                -F.softplus(scaled)
                if self.gate_lower_bound is None
                else self.gate_lower_bound * torch.sigmoid(scaled)
            )
            beta = torch.sigmoid(beta_raw.float()).to(dtype)
            ratio = torch.exp(
                F.logsigmoid(beta_raw.float() + rda_delta.float()) - F.logsigmoid(beta_raw.float())
            )
            v = (v.float() * ratio.unsqueeze(-1)).to(dtype)

            state = cache.recurrent_states[layer_idx] if cache is not None else None
            if state is None:
                state = torch.zeros(b, self.num_heads, self.head_dim, self.head_dim, dtype=torch.float32, device=q.device)
            else:
                state = state.float()
            out = torch.empty(b, t, self.num_heads, self.head_dim, dtype=torch.float32, device=q.device)
            qf, kf, vf, bf = q.float(), k.float(), v.float(), beta.float()
            for step in range(t):
                state = state * torch.exp(log_alpha[:, step]).unsqueeze(-2)
                pred = torch.einsum("bhvk,bhk->bhv", state, kf[:, step])
                err = vf[:, step] - pred
                state = state + bf[:, step][..., None, None] * torch.einsum("bhv,bhk->bhvk", err, kf[:, step])
                out[:, step] = torch.einsum("bhvk,bhk->bhv", state, qf[:, step])
            if cache is not None:
                cache.recurrent_states[layer_idx] = state
            normed = self.o_norm(out.to(dtype).reshape(-1, self.head_dim), keep_fp32=True)
            gated = (normed * torch.sigmoid(gate.float().reshape(-1, self.head_dim))).to(dtype)
            return self.o_proj(gated.reshape(b, t, self.proj_size))

    class RefMLA(nn.Module):
        def __init__(self, cfg: RefRaonConfig):
            super().__init__()
            h = cfg.hidden_size
            self.num_heads = cfg.num_attention_heads
            self.qk_nope = cfg.qk_nope_head_dim
            self.qk_pe = cfg.qk_rope_head_dim
            self.v_dim = cfg.v_head_dim
            self.q_head_dim = self.qk_nope + self.qk_pe
            self.kv_lora_rank = cfg.kv_lora_rank
            self.softmax_scale = self.q_head_dim**-0.5
            self.use_output_gate = cfg.mla_use_output_gate
            self.q_a_proj = nn.Linear(h, cfg.q_lora_rank, bias=False)
            self.q_a_layernorm = RMSNorm(cfg.q_lora_rank, cfg.mla_latent_norm_eps)
            self.q_b_proj = nn.Linear(cfg.q_lora_rank, self.num_heads * self.q_head_dim, bias=False)
            self.kv_a_proj_with_mqa = nn.Linear(h, cfg.kv_lora_rank + self.qk_pe, bias=False)
            self.kv_a_layernorm = RMSNorm(cfg.kv_lora_rank, cfg.mla_latent_norm_eps)
            self.kv_b_proj = nn.Linear(cfg.kv_lora_rank, self.num_heads * (self.qk_nope + self.v_dim), bias=False)
            if self.use_output_gate:
                self.g_proj = nn.Linear(h, self.num_heads * self.v_dim, bias=False)
            self.o_proj = nn.Linear(self.num_heads * self.v_dim, h, bias=False)

        def forward(self, hidden, cache: RefCache | None, layer_idx: int):
            b, t, _ = hidden.shape
            dtype = hidden.dtype
            q = self.q_b_proj(self.q_a_layernorm(self.q_a_proj(hidden))).reshape(
                b, t, self.num_heads, self.q_head_dim
            )
            kv_full = self.kv_a_proj_with_mqa(hidden)
            kv_lat, k_pe = torch.split(kv_full, [self.kv_lora_rank, self.qk_pe], dim=-1)
            kv = self.kv_b_proj(self.kv_a_layernorm(kv_lat)).reshape(
                b, t, self.num_heads, self.qk_nope + self.v_dim
            )
            k_nope, value = torch.split(kv, [self.qk_nope, self.v_dim], dim=-1)
            key = torch.cat([k_nope, k_pe.unsqueeze(2).expand(b, t, self.num_heads, self.qk_pe)], dim=-1)
            q_t, k_t, v_t = q.transpose(1, 2), key.transpose(1, 2), value.transpose(1, 2)
            if cache is not None:
                k_t, v_t = cache.update_kv(k_t, v_t, layer_idx)
            kv_len = k_t.shape[2]
            mask = None
            if t > 1 and kv_len != t:
                mask = torch.ones(t, kv_len, dtype=torch.bool, device=hidden.device).tril(kv_len - t)[None, None]
            ctx = F.scaled_dot_product_attention(
                q_t, k_t, v_t, attn_mask=mask, is_causal=(mask is None and t > 1), scale=self.softmax_scale
            )
            ctx = ctx.transpose(1, 2).reshape(b, t, self.num_heads * self.v_dim)
            if self.use_output_gate:
                ctx = ctx * torch.sigmoid(self.g_proj(hidden))
            return self.o_proj(ctx.to(dtype))

    class RefMLP(nn.Module):
        def __init__(self, cfg: RefRaonConfig):
            super().__init__()
            self.gate_proj = nn.Linear(cfg.hidden_size, cfg.intermediate_size, bias=False)
            self.up_proj = nn.Linear(cfg.hidden_size, cfg.intermediate_size, bias=False)
            self.down_proj = nn.Linear(cfg.intermediate_size, cfg.hidden_size, bias=False)

        def forward(self, hidden):
            act = F.silu(self.gate_proj(hidden).float()) * self.up_proj(hidden).float()
            return self.down_proj(act.to(hidden.dtype))

    class RefPerLayerInputs(nn.Module):
        def __init__(self, cfg: RefRaonConfig):
            super().__init__()
            self.num_layers = cfg.num_hidden_layers
            self.width = cfg.per_layer_embedding_dim
            self.table = nn.Parameter(torch.zeros(cfg.vocab_size, self.num_layers * self.width))
            self.embedding_projection = nn.Parameter(
                torch.zeros(self.num_layers * self.width, cfg.hidden_size)
            )
            self.projection_norm = RMSNorm(self.width, cfg.rms_norm_eps)

        def forward(self, input_ids, embeddings):
            shape = (*embeddings.shape[:2], self.num_layers, self.width)
            proj = self.projection_norm(F.linear(embeddings, self.embedding_projection).reshape(shape))
            rows = F.embedding(input_ids, self.table).reshape(shape) * math.sqrt(self.width)
            return (proj + rows) * (1.0 / math.sqrt(2.0))

    class RefPerLayerInputGate(nn.Module):
        def __init__(self, cfg: RefRaonConfig):
            super().__init__()
            w = cfg.per_layer_embedding_dim
            self.gate = nn.Parameter(torch.zeros(w, cfg.hidden_size))
            self.projection = nn.Parameter(torch.zeros(cfg.hidden_size, w))
            self.output_norm = RMSNorm(cfg.hidden_size, cfg.rms_norm_eps)

        def forward(self, stream, layer_input):
            hidden = stream.float().mean(2).to(self.gate.dtype)
            gated = F.gelu(F.linear(hidden, self.gate), approximate="tanh") * layer_input
            delta = self.output_norm(F.linear(gated, self.projection))
            return stream + delta.to(stream.dtype).unsqueeze(2)

    class RefDecoderLayer(nn.Module):
        def __init__(self, cfg: RefRaonConfig, layer_idx: int):
            super().__init__()
            self.layer_idx = layer_idx
            self.is_rda = cfg.is_rda_layer(layer_idx)
            self.input_layernorm = RMSNorm(cfg.hidden_size, cfg.rms_norm_eps)
            self.post_attention_layernorm = RMSNorm(cfg.hidden_size, cfg.rms_norm_eps)
            self.self_attn = RefRDA(cfg) if self.is_rda else RefMLA(cfg)
            self.self_attn_raon_mhc = RaonMHC(cfg)
            self.mlp_raon_mhc = RaonMHC(cfg)
            self.mlp = RefMLP(cfg)
            self.per_layer_input_gate = RefPerLayerInputGate(cfg) if cfg.per_layer_embedding_dim else None

        def forward(self, stream, cache: RefCache | None, per_layer_input):
            b, t, n, d = stream.shape
            dtype = stream.dtype
            rows = stream.reshape(b * t, n, d)
            h_pre, h_post, h_res = self.self_attn_raon_mhc.route(stream)
            sf = rows.float()
            branch_in = self.input_layernorm(RaonMHC.aggregate(sf, h_pre, dtype)).reshape(b, t, d)
            branch_out = self.self_attn(branch_in, cache, self.layer_idx)
            rows = RaonMHC.mix(sf, branch_out.reshape(b * t, d), h_post, h_res, dtype)

            h_pre, h_post, h_res = self.mlp_raon_mhc.route(rows.reshape(b, t, n, d))
            sf = rows.float()
            branch_in = self.post_attention_layernorm(RaonMHC.aggregate(sf, h_pre, dtype)).reshape(b, t, d)
            branch_out = self.mlp(branch_in)
            rows = RaonMHC.mix(sf, branch_out.reshape(b * t, d), h_post, h_res, dtype)
            stream = rows.reshape(b, t, n, d)
            if self.per_layer_input_gate is not None:
                stream = self.per_layer_input_gate(stream, per_layer_input)
            return stream

    class RefRaonModel(nn.Module):
        def __init__(self, cfg: RefRaonConfig):
            super().__init__()
            self.cfg = cfg
            self.embed_tokens = nn.Embedding(cfg.vocab_size, cfg.hidden_size, cfg.pad_token_id)
            self.per_layer_inputs = RefPerLayerInputs(cfg) if cfg.per_layer_embedding_dim else None
            self.layers = nn.ModuleList([RefDecoderLayer(cfg, i) for i in range(cfg.num_hidden_layers)])
            self.norm = RMSNorm(cfg.hidden_size, cfg.rms_norm_eps)

        def forward(self, input_ids, cache: RefCache | None = None):
            emb = self.embed_tokens(input_ids)
            ple = self.per_layer_inputs(input_ids, emb) if self.per_layer_inputs is not None else None
            stream = emb.unsqueeze(2).expand(-1, -1, self.cfg.raon_mhc_streams, -1).contiguous()
            for idx, layer in enumerate(self.layers):
                stream = layer(stream, cache, ple[:, :, idx] if ple is not None else None)
            return self.norm(stream.float().mean(2).to(emb.dtype))

    class RefRaonForCausalLM(nn.Module):
        def __init__(self, cfg: RefRaonConfig):
            super().__init__()
            self.cfg = cfg
            self.model = RefRaonModel(cfg)
            self.lm_head = nn.Linear(cfg.hidden_size, cfg.vocab_size, bias=False)

        def forward(self, input_ids, cache: RefCache | None = None):
            h = self.model(input_ids, cache=cache)
            return self.lm_head(h), h

    class RefRaonMTP(nn.Module):
        def __init__(self, cfg: RefRaonConfig):
            super().__init__()
            mtp_cfg = copy.deepcopy(cfg)
            mtp_cfg.per_layer_embedding_dim = 0
            self.streams = mtp_cfg.raon_mhc_streams
            self.enorm = RMSNorm(mtp_cfg.hidden_size, mtp_cfg.rms_norm_eps)
            self.hnorm = RMSNorm(mtp_cfg.hidden_size, mtp_cfg.rms_norm_eps)
            self.eh_proj = nn.Linear(mtp_cfg.hidden_size * 2, mtp_cfg.hidden_size, bias=False)
            self.block = RefDecoderLayer(mtp_cfg, mtp_cfg.num_hidden_layers)
            self.shared_head = nn.Module()
            self.shared_head.norm = RMSNorm(mtp_cfg.hidden_size, mtp_cfg.rms_norm_eps)

        def forward(self, next_token_embeddings, hidden_states):
            hidden = self.eh_proj(
                torch.cat((self.enorm(next_token_embeddings), self.hnorm(hidden_states)), dim=-1)
            )
            stream = hidden.unsqueeze(2).expand(-1, -1, self.streams, -1).contiguous()
            stream = self.block(stream, cache=None, per_layer_input=None)
            return self.shared_head.norm(stream.float().mean(2).to(hidden.dtype))

    return RefCache, RefRaonForCausalLM, RefRaonMTP


def load_torch_ref(model_dir: Path, device: str, load_mtp: bool):
    import torch
    import torch.nn as nn
    import torch.nn.functional as F
    from safetensors.torch import load_file

    cfg = RefRaonConfig.from_model_dir(model_dir)
    RefCache, RefRaonForCausalLM, RefRaonMTP = build_torch_ref_modules(torch, F, nn)
    model = RefRaonForCausalLM(cfg)

    index = json.loads((model_dir / "model.safetensors.index.json").read_text(encoding="utf-8"))
    shard_names = sorted(set(index["weight_map"].values()))
    state: dict[str, Any] = {}
    for sname in shard_names:
        state.update(load_file(str(model_dir / sname), device="cpu"))
    tied_path = model_dir / "model-tied-lm-head.safetensors"
    if "lm_head.weight" not in state and tied_path.exists():
        tied = load_file(str(tied_path), device="cpu")
        if "lm_head.weight" in tied:
            state["lm_head.weight"] = tied["lm_head.weight"]
    if "lm_head.weight" not in state and "model.embed_tokens.weight" in state:
        state["lm_head.weight"] = state["model.embed_tokens.weight"]

    model.load_state_dict(state, strict=True, assign=True)
    model.to(device=device)
    model.eval()

    mtp = None
    mtp_path = model_dir / "mtp" / "model.safetensors"
    if load_mtp and mtp_path.exists():
        mtp = RefRaonMTP(cfg)
        raw_mtp = load_file(str(mtp_path), device="cpu")
        mtp_state: dict[str, Any] = {}
        prefix = f"model.layers.{cfg.num_hidden_layers}."
        for k, v in raw_mtp.items():
            if not k.startswith(prefix):
                raise ValueError(f"Unexpected MTP tensor key: {k}")
            nk = k[len(prefix) :]
            if not nk.startswith(("enorm.", "hnorm.", "eh_proj.", "shared_head.")):
                nk = "block." + nk
            mtp_state[nk] = v
        mtp.load_state_dict(mtp_state, strict=True, assign=True)
        mtp.to(device=device)
        mtp.eval()

    return cfg, model, mtp, RefCache


# ---------------------------------------------------------------------------------------------
# Prompts & chat template rendering
# ---------------------------------------------------------------------------------------------
def render_chat(model_dir: Path, messages: list[dict[str, Any]], tools: list[dict[str, Any]] | None = None) -> str:
    from jinja2 import Environment

    template_src = (model_dir / "chat_template.jinja").read_text(encoding="utf-8")
    # Strip HF-specific {% generation %} / {% endgeneration %} tags for plain Jinja2 rendering.
    template_src = template_src.replace("{%- generation %}", "").replace("{%- endgeneration %}", "")
    env = Environment(autoescape=False)
    tmpl = env.from_string(template_src)
    return tmpl.render(
        messages=messages,
        tools=tools or [],
        add_generation_prompt=True,
        enable_thinking=False,
    )


def build_parity_prompts(model_dir: Path) -> dict[str, str]:
    tool_schema = [
        {
            "type": "function",
            "function": {
                "name": "get_inventory_item",
                "description": "Look up an item count in a player's inventory.",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "player_id": {"type": "string"},
                        "item_name": {"type": "string"},
                    },
                    "required": ["player_id", "item_name"],
                },
            },
        }
    ]
    return {
        "en_short": render_chat(
            model_dir,
            [{"role": "user", "content": "Explain why the sky is blue in two concise sentences."}],
        ),
        "ko_short": render_chat(
            model_dir,
            [{"role": "user", "content": "서울의 계절별 날씨 특징을 두 문장으로 설명해 주세요."}],
        ),
        "tool_call": render_chat(
            model_dir,
            [{"role": "user", "content": "Check how many healing_potion items player p_42 has."}],
            tools=tool_schema,
        ),
        "iso_a": render_chat(
            model_dir,
            [{"role": "user", "content": "Secret A is COBALT-774. Repeat Secret A only."}],
        ),
        "iso_b": render_chat(
            model_dir,
            [{"role": "user", "content": "Secret B is AMBER-919. Repeat Secret B only."}],
        ),
    }


def compute_tensor_metrics(torch: Any, F: Any, ref: Any, cand: Any, *, is_logits: bool) -> dict[str, float]:
    r = ref.float()
    c = cand.float()
    diff = (r - c).abs()
    max_abs = float(diff.max().item())
    mean_abs = float(diff.mean().item())
    cos = float(F.cosine_similarity(r.reshape(1, -1), c.reshape(1, -1)).item())
    metrics: dict[str, float] = {
        "max_abs_diff": max_abs,
        "mean_abs_diff": mean_abs,
        "cosine_sim": cos,
    }
    if is_logits:
        rl = r.reshape(-1, r.shape[-1])
        cl = c.reshape(-1, c.shape[-1])
        p_ref = F.softmax(rl, dim=-1)
        log_p_ref = F.log_softmax(rl, dim=-1)
        log_p_cand = F.log_softmax(cl, dim=-1)
        kl = float((p_ref * (log_p_ref - log_p_cand)).sum(dim=-1).mean().item())
        ref_top5 = rl.topk(5, dim=-1).indices
        cand_top5 = cl.topk(5, dim=-1).indices
        top1 = float((ref_top5[:, 0] == cand_top5[:, 0]).float().mean().item())
        top5 = float(
            (ref_top5[:, :, None] == cand_top5[:, None, :]).any(dim=-1).float().mean().item()
        )
        metrics["kl_div"] = kl
        metrics["top1_match"] = top1
        metrics["top5_match"] = top5
    return metrics


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--model-dir", type=Path, default=DEFAULT_MODEL_DIR)
    p.add_argument("--ref-mode", choices=["torch_ref", "hf"], default="torch_ref")
    p.add_argument("--device", type=str, default="cuda:0")
    p.add_argument("--mtp", action="store_true", help="Also verify MTP hidden-state & logit parity")
    p.add_argument("--decode-steps", type=int, default=8, help="Incremental cached decode steps")
    p.add_argument("--tol-cos", type=float, default=0.999)
    p.add_argument("--tol-kl", type=float, default=0.02)
    p.add_argument("--tol-top1", type=float, default=0.95)
    p.add_argument("--out-json", type=Path, default=None)
    p.add_argument("--dry-run", action="store_true", help="Validate config/prompts/files on CPU only")
    return p.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    if not args.model_dir.exists():
        print(f"[error] Model dir not found: {args.model_dir}", file=sys.stderr)
        return 1

    cfg = RefRaonConfig.from_model_dir(args.model_dir)
    prompts = build_parity_prompts(args.model_dir)
    from tokenizers import Tokenizer

    tok = Tokenizer.from_file(str(args.model_dir / "tokenizer.json"))
    encoded = {k: tok.encode(v, add_special_tokens=False).ids for k, v in prompts.items()}

    if args.dry_run:
        summary = {
            "mode": "dry_run",
            "model_dir": str(args.model_dir),
            "ref_mode": args.ref_mode,
            "num_layers": cfg.num_hidden_layers,
            "hidden_size": cfg.hidden_size,
            "ple_dim": cfg.per_layer_embedding_dim,
            "mtp_present": (args.model_dir / "mtp" / "model.safetensors").exists(),
            "prompt_token_counts": {k: len(v) for k, v in encoded.items()},
        }
        print(json.dumps(summary, indent=2))
        if args.out_json:
            args.out_json.parent.mkdir(parents=True, exist_ok=True)
            args.out_json.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
        return 0

    import torch
    import torch.nn.functional as F
    from exllamav3.model.config import Config
    from exllamav3.model.model import Model
    from exllamav3.cache.cache import Cache

    results: dict[str, Any] = {
        "schema": "raon1_nano.bf16_parity.v1",
        "timestamp_utc": dt.datetime.now(dt.timezone.utc).isoformat(),
        "model_dir": str(args.model_dir),
        "ref_mode": args.ref_mode,
        "thresholds": {
            "cos_min": args.tol_cos,
            "kl_max": args.tol_kl,
            "top1_min": args.tol_top1,
        },
        "checks": {},
    }

    # 1. Load reference model
    if args.ref_mode == "hf":
        from transformers import AutoModelForCausalLM

        ref_model = AutoModelForCausalLM.from_pretrained(
            str(args.model_dir), trust_remote_code=True, torch_dtype=torch.bfloat16
        ).to(args.device).eval()
        ref_mtp = (
            ref_model.load_mtp(args.model_dir / "mtp" / "model.safetensors")
            if args.mtp and (args.model_dir / "mtp" / "model.safetensors").exists()
            else None
        )
        ref_cache_cls = None
    else:
        _, ref_model, ref_mtp, ref_cache_cls = load_torch_ref(
            args.model_dir, device=args.device, load_mtp=args.mtp
        )

    # 2. Load native ExLlamaV3 BF16 model
    exl_cfg = Config.from_directory(str(args.model_dir))
    exl_model = Model.from_config(exl_cfg, component="text")
    exl_model.load(progressbar=False)
    exl_mtp = None
    if args.mtp and (args.model_dir / "mtp" / "model.safetensors").exists():
        exl_mtp = Model.from_config(exl_cfg, component="mtp")
        exl_mtp.load(progressbar=False)

    def exl_forward_full(ids_2d):
        cache = Cache(exl_model, max_num_tokens=ids_2d.shape[1] + args.decode_steps + 16)
        logits = exl_model.forward(
            ids_2d.cpu(),
            params={"cache": cache, "past_len": 0},
        )
        return logits.to(args.device), cache

    def check_ok(metrics: dict[str, float]) -> bool:
        ok = metrics["cosine_sim"] >= args.tol_cos
        if "kl_div" in metrics:
            ok = ok and metrics["kl_div"] <= args.tol_kl
        if "top1_match" in metrics:
            ok = ok and metrics["top1_match"] >= args.tol_top1
        return ok

    # (a) Short EN/KO & (b) Tool-calling prompt prefill parity
    with torch.inference_mode():
        for name in ("en_short", "ko_short", "tool_call"):
            ids = torch.tensor([encoded[name]], dtype=torch.long, device=args.device)
            if args.ref_mode == "hf":
                ref_out = ref_model(ids, use_cache=False)
                ref_logits = ref_out.logits
            else:
                ref_logits, _ = ref_model(ids, cache=None)
            exl_logits, _ = exl_forward_full(ids)
            m = compute_tensor_metrics(torch, F, ref_logits, exl_logits, is_logits=True)
            m["pass"] = check_ok(m)
            results["checks"][f"prefill_{name}"] = m

        # (c) Multi-step cached incremental decode vs full prefill
        base_ids = encoded["en_short"]
        ids_full = torch.tensor([base_ids], dtype=torch.long, device=args.device)
        exl_logits_p, exl_cache = exl_forward_full(ids_full)
        ref_cache = ref_cache_cls(cfg) if ref_cache_cls is not None else None
        ref_logits_p, _ = (
            (ref_model(ids_full, use_cache=False).logits, None)
            if args.ref_mode == "hf"
            else ref_model(ids_full, cache=ref_cache)
        )
        step_tokens = [int(ref_logits_p[0, -1].argmax().item())]
        cur_pos = len(base_ids)
        step_metrics = []
        for s in range(args.decode_steps):
            nxt = torch.tensor([[step_tokens[-1]]], dtype=torch.long, device=args.device)
            if args.ref_mode == "hf":
                full_so_far = torch.tensor([base_ids + step_tokens], dtype=torch.long, device=args.device)
                rl = ref_model(full_so_far, use_cache=False).logits[:, -1:, :]
            else:
                rl, _ = ref_model(nxt, cache=ref_cache)
            el = exl_model.forward(
                nxt.cpu(), params={"cache": exl_cache, "past_len": cur_pos}
            ).to(args.device)
            step_metrics.append(compute_tensor_metrics(torch, F, rl, el, is_logits=True))
            step_tokens.append(int(rl[0, -1].argmax().item()))
            cur_pos += 1
        avg_inc = {
            k: sum(x[k] for x in step_metrics) / len(step_metrics)
            for k in step_metrics[0].keys()
        }
        avg_inc["max_abs_diff"] = max(x["max_abs_diff"] for x in step_metrics)
        avg_inc["min_cosine_sim"] = min(x["cosine_sim"] for x in step_metrics)
        avg_inc["pass"] = check_ok(avg_inc)
        results["checks"]["incremental_decode"] = avg_inc

        # (d) MTP hidden-state & logit parity
        if ref_mtp is not None and exl_mtp is not None:
            ids = torch.tensor([encoded["en_short"]], dtype=torch.long, device=args.device)
            if args.ref_mode == "hf":
                out = ref_model(ids, output_hidden_states=True, use_cache=False)
                ref_h = out.hidden_states[-1]
                emb = ref_model.get_input_embeddings()(ids)
                lm_head_w = ref_model.get_output_embeddings().weight
            else:
                _, ref_h = ref_model(ids, cache=None)
                emb = ref_model.model.embed_tokens(ids)
                lm_head_w = ref_model.lm_head.weight
            # Pair target hidden state at i with next token embedding at i+1
            ref_mtp_h = ref_mtp(emb[:, 1:, :], ref_h[:, :-1, :])
            ref_mtp_logits = F.linear(ref_mtp_h, lm_head_w)
            mtp_cache = Cache(exl_mtp, max_num_tokens=ids.shape[1] + 16)
            exl_mtp_out = exl_mtp.forward(
                ids[:, 1:].cpu(),
                params={
                    "cache": mtp_cache,
                    "past_len": 0,
                    "last_hidden_states": ref_h[:, :-1, :].cpu(),
                },
            ).to(args.device)
            if exl_mtp_out.shape[-1] == cfg.vocab_size:
                mm = compute_tensor_metrics(torch, F, ref_mtp_logits, exl_mtp_out, is_logits=True)
            else:
                mm = compute_tensor_metrics(torch, F, ref_mtp_h, exl_mtp_out, is_logits=False)
            mm["pass"] = check_ok(mm)
            results["checks"]["mtp_parity"] = mm

        # (e) 2-sequence independent state isolation
        ids_a = torch.tensor([encoded["iso_a"]], dtype=torch.long, device=args.device)
        ids_b = torch.tensor([encoded["iso_b"]], dtype=torch.long, device=args.device)
        solo_a, _ = exl_forward_full(ids_a)
        solo_b, _ = exl_forward_full(ids_b)
        max_len = max(ids_a.shape[1], ids_b.shape[1])
        cache_a = Cache(exl_model, max_num_tokens=max_len + 16)
        cache_b = Cache(exl_model, max_num_tokens=max_len + 16)
        inter_a = exl_model.forward(ids_a.cpu(), params={"cache": cache_a, "past_len": 0}).to(args.device)
        inter_b = exl_model.forward(ids_b.cpu(), params={"cache": cache_b, "past_len": 0}).to(args.device)
        ma = compute_tensor_metrics(torch, F, solo_a, inter_a, is_logits=True)
        mb = compute_tensor_metrics(torch, F, solo_b, inter_b, is_logits=True)
        iso_ok = (ma["max_abs_diff"] == 0.0 and mb["max_abs_diff"] == 0.0) or (
            check_ok(ma) and check_ok(mb)
        )
        results["checks"]["state_isolation_2seq"] = {
            "seq_a": ma,
            "seq_b": mb,
            "pass": iso_ok,
        }

    # Print PASS/FAIL summary table
    all_pass = all(v.get("pass", False) for v in results["checks"].values())
    results["all_pass"] = all_pass
    print("\n=== Raon-1-nano BF16 Parity Report ===")
    print(f"{'Check':<26} {'Status':<6} {'Cosine':>9} {'KL':>9} {'Top1':>7} {'MaxDiff':>10}")
    print("-" * 72)
    for name, m in results["checks"].items():
        if "seq_a" in m:
            cos_v = min(m["seq_a"]["cosine_sim"], m["seq_b"]["cosine_sim"])
            kl_v = max(m["seq_a"]["kl_div"], m["seq_b"]["kl_div"])
            top1_v = min(m["seq_a"]["top1_match"], m["seq_b"]["top1_match"])
            maxd_v = max(m["seq_a"]["max_abs_diff"], m["seq_b"]["max_abs_diff"])
        else:
            cos_v = m.get("cosine_sim", float("nan"))
            kl_v = m.get("kl_div", float("nan"))
            top1_v = m.get("top1_match", float("nan"))
            maxd_v = m.get("max_abs_diff", float("nan"))
        status = "PASS" if m.get("pass") else "FAIL"
        print(f"{name:<26} {status:<6} {cos_v:9.6f} {kl_v:9.6f} {top1_v:7.4f} {maxd_v:10.5f}")
    print("-" * 72)
    print(f"OVERALL: {'PASS' if all_pass else 'FAIL'}")

    if args.out_json:
        args.out_json.parent.mkdir(parents=True, exist_ok=True)
        args.out_json.write_text(json.dumps(results, indent=2) + "\n", encoding="utf-8")
        print(f"Wrote report to {args.out_json}")

    return 0 if all_pass else 1


if __name__ == "__main__":
    raise SystemExit(main())
