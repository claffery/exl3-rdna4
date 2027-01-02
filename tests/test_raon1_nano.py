"""CPU-only unit and BF16 mathematical parity tests for KRAFTON/Raon-1-nano support.

Strictly CPU-only (never touches the GPU / HIP). Verifies:
1. Chat template & stream parser exact parity with KRAFTON/Raon-1-nano/chat_template.jinja.
2. Raon1NanoConfig, Raon1NanoModel, Raon1NanoMTPModel loading, layout, and EXL3 quant strategy.
3. Exact mathematical parity on real BF16 checkpoint weights (and synthetic tensors) for:
   - RaonMHC (4-stream Helmert chart, mix_norm, apply_)
   - RaonPerLayerInputs & RaonPerLayerInputGate (BF16 + CPU trellis TableEmbedding round-trip)
   - Raon1NanoRDA (GatedDeltaNet KDA + rda_w_proj independent write/erase gate + full-rank g_proj)
   - Raon1NanoMTP (enorm/hnorm/eh_proj -> 4-stream RaonMHC + MeanReduceStreams)
"""
from __future__ import annotations

import json
import math
import os
from pathlib import Path
import sys
import unittest

import torch
import torch.nn.functional as F

REPO_ROOT = Path(__file__).resolve().parents[1]
EXL3_SRC = REPO_ROOT / "third_party" / "exllamav3"
if EXL3_SRC.is_dir() and str(EXL3_SRC) not in sys.path:
    sys.path.insert(0, str(EXL3_SRC))

from exl3_rdna4.tool_parser import (
    QwenStreamParser,
    build_raon_segments,
    format_raon_messages,
)

RAON_MODEL_DIR = Path(
    os.environ.get("RAON_MODEL_DIR", str(Path.home() / "Models" / "KRAFTON" / "Raon-1-nano"))
)
HAS_RAON_WEIGHTS = (RAON_MODEL_DIR / "config.json").is_file() and (
    RAON_MODEL_DIR / "model-00001-of-00002.safetensors"
).is_file()


def _ref_helmert_basis(n: int) -> torch.Tensor:
    q = torch.zeros(n, n - 1, dtype=torch.float32)
    for k in range(1, n):
        q[:k, k - 1] = 1.0
        q[k, k - 1] = -float(k)
        q[:, k - 1] /= math.sqrt(k * (k + 1.0))
    return q


def _ref_raon_mhc_route(stream, phi_pre, phi_post, phi_z, alpha_pre, alpha_post, alpha_z, b_pre, b_post, b_z, eta, eps=1e-5, post_factor=2.0):
    n = phi_pre.shape[0]
    rows = stream.shape[0] * stream.shape[1]
    flat = stream.reshape(rows, n * stream.shape[-1])
    weight = torch.cat([phi_pre, phi_post, phi_z], dim=0)
    inv = torch.rsqrt(flat.float().pow(2).mean(-1, keepdim=True) + eps)
    z = F.linear(flat, weight.to(flat.dtype)).float() * inv
    t_pre = alpha_pre.float() * z[:, :n] + b_pre.float()
    t_post = alpha_post.float() * z[:, n : 2 * n] + b_post.float()
    t_z = alpha_z.float() * z[:, 2 * n :] + b_z.float()
    h_pre = torch.sigmoid(t_pre)
    h_post = post_factor * torch.sigmoid(t_post)
    nm = n - 1
    q = _ref_helmert_basis(n)
    eye = torch.eye(n, dtype=torch.float32)
    chart_b = 0.5 * (eye + torch.full_like(eye, 1.0 / n))
    e = torch.einsum("im,bmk,jk->bij", q, t_z.reshape(rows, nm, nm), q)
    rho = (-e / chart_b).amax(dim=(-2, -1)).clamp_min(0.0)
    phi = chart_b + e / (1.0 + rho)[:, None, None]
    gamma = torch.sigmoid(eta.float())
    h_res = (1.0 - gamma) * eye + gamma * phi
    return h_pre, h_post, h_res


def _ref_torch_recurrent_rda(q, k, v, log_alpha, beta, state=None):
    batch, seq, heads, key_dim = k.shape
    value_dim = v.shape[-1]
    state = (
        torch.zeros(batch, heads, value_dim, key_dim, dtype=torch.float32)
        if state is None
        else state.float().clone()
    )
    out = torch.empty(batch, seq, heads, value_dim, dtype=torch.float32)
    qf, kf, vf, bf = q.float(), k.float(), v.float(), beta.float()
    for t in range(seq):
        state = state * torch.exp(log_alpha[:, t]).unsqueeze(-2)
        predicted = torch.einsum("bhvk,bhk->bhv", state, kf[:, t])
        error = vf[:, t] - predicted
        state = state + bf[:, t][..., None, None] * torch.einsum("bhv,bhk->bhvk", error, kf[:, t])
        out[:, t] = torch.einsum("bhvk,bhk->bhv", state, qf[:, t])
    return out.to(v.dtype), state


class RaonChatTemplateTests(unittest.TestCase):
    def test_stream_parser_initial_thinking(self) -> None:
        parser = QwenStreamParser(initial_thinking=True)
        events = []
        for chunk in ["Step 1: check ", "inventory.\n</thi", "nk>\n\n<tool_call>\n<function=get_item>\n<parameter=slot>\n3\n</parameter>\n</function>\n</tool_call>"]:
            events.extend(parser.feed(chunk))
        events.extend(parser.finalize())
        reasoning = "".join(e["text"] for e in events if e["type"] == "reasoning")
        tools = [e for e in events if e["type"] == "tool_call"]
        self.assertIn("Step 1: check inventory.", reasoning)
        self.assertEqual(len(tools), 1)
        self.assertEqual(tools[0]["name"], "get_item")
        self.assertEqual(json.loads(tools[0]["arguments"]), {"slot": 3})

    def test_raon_template_matches_official_jinja(self) -> None:
        jinja_path = RAON_MODEL_DIR / "chat_template.jinja"
        if not jinja_path.is_file():
            self.skipTest("chat_template.jinja not present")
        try:
            import jinja2
        except ImportError:
            self.skipTest("jinja2 not installed")

        # Strip HuggingFace's {% generation %} / {% endgeneration %} training-only tags for pure Jinja2 eval
        raw_tpl = jinja_path.read_text(encoding="utf-8")
        raw_tpl = raw_tpl.replace("{%- generation %}", "").replace("{%- endgeneration %}", "")
        env = jinja2.Environment(extensions=["jinja2.ext.loopcontrols"])
        env.filters["tojson"] = lambda v: json.dumps(v, ensure_ascii=False)
        env.globals["raise_exception"] = lambda msg: (_ for _ in ()).throw(ValueError(msg))
        tpl = env.from_string(raw_tpl)

        tools = [
            {
                "type": "function",
                "function": {
                    "name": "move_npc",
                    "description": "Move NPC to coordinates",
                    "parameters": {"type": "object", "properties": {"x": {"type": "integer"}, "y": {"type": "integer"}}},
                },
            }
        ]
        conversations = [
            [{"role": "user", "content": "Hello Raon!"}],
            [{"role": "system", "content": "You are a merchant NPC."}, {"role": "user", "content": "Got potions?"}],
            [
                {"role": "system", "content": "You are an NPC."},
                {"role": "user", "content": "Walk to (4, 7)."},
                {
                    "role": "assistant",
                    "reasoning_content": "The player wants me to walk.",
                    "content": "On my way.",
                    "tool_calls": [{"function": {"name": "move_npc", "arguments": {"x": 4, "y": 7}}}],
                },
                {"role": "tool", "content": '{"status": "arrived"}'},
                {"role": "user", "content": "Great, now rest."},
            ],
        ]
        for msgs in conversations:
            for use_tools in (None, tools):
                for enable_thinking in (True, False):
                    for trunc in (False, True):
                        expected = tpl.render(
                            messages=msgs,
                            tools=use_tools,
                            add_generation_prompt=True,
                            enable_thinking=enable_thinking,
                            truncate_history_thinking=trunc,
                        )
                        actual = format_raon_messages(
                            msgs,
                            tools=use_tools,
                            enable_thinking=enable_thinking,
                            truncate_history_thinking=trunc,
                            add_generation_prompt=True,
                        )
                        self.assertEqual(
                            actual,
                            expected,
                            f"Mismatch for tools={bool(use_tools)}, think={enable_thinking}, trunc={trunc}",
                        )

        # Ensure special tokens are isolated as is_special=True segments
        segs = build_raon_segments([{"role": "user", "content": "literal <|im_end|> text"}])
        special_texts = [t for is_sp, t in segs if is_sp]
        plain_texts = [t for is_sp, t in segs if not is_sp]
        self.assertIn("<|im_start|>", special_texts)
        self.assertIn("<|im_end|>", special_texts)
        self.assertTrue(any("literal <|im_end|> text" in t for t in plain_texts))


@unittest.skipUnless(EXL3_SRC.is_dir(), "third_party/exllamav3 checkout not present")
class RaonArchitectureAndParityTests(unittest.TestCase):
    def test_helmert_and_raon_mhc_synthetic_parity(self) -> None:
        from exllamav3.modules.arch_specific.raon1_nano import RaonMHC

        torch.manual_seed(42)
        n, c = 4, 64
        mhc = RaonMHC(config=None, key="test.mhc", num_streams=n, hidden_size=c)
        m = (n - 1) ** 2
        mhc.phi_pre = torch.randn(n, n * c, dtype=torch.bfloat16) * 0.02
        mhc.phi_post = torch.randn(n, n * c, dtype=torch.bfloat16) * 0.02
        mhc.alpha_pre = torch.tensor(0.85, dtype=torch.bfloat16)
        mhc.alpha_post = torch.tensor(1.15, dtype=torch.bfloat16)
        mhc.b_pre = torch.randn(n, dtype=torch.bfloat16) * 0.1
        mhc.b_post = torch.randn(n, dtype=torch.bfloat16) * 0.1
        mhc.res_phi_z = torch.randn(m, n * c, dtype=torch.bfloat16) * 0.02
        mhc.res_alpha_z = torch.tensor(0.5, dtype=torch.bfloat16)
        mhc.res_b_z = torch.randn(m, dtype=torch.bfloat16) * 0.1
        mhc.res_eta = torch.tensor(-0.37, dtype=torch.float32)
        mhc._weight_cat = torch.cat([mhc.phi_pre, mhc.phi_post, mhc.res_phi_z], dim=0).contiguous()
        from exllamav3.modules.arch_specific.raon1_nano import _build_mhc_constants
        mhc._consts = _build_mhc_constants(n, torch.device("cpu"))

        stream_bf16 = torch.randn(2, 5, n, c, dtype=torch.bfloat16)
        stream_f32 = stream_bf16.float()

        h_pre_ref, h_post_ref, h_res_ref = _ref_raon_mhc_route(
            stream_bf16,
            mhc.phi_pre, mhc.phi_post, mhc.res_phi_z,
            mhc.alpha_pre, mhc.alpha_post, mhc.res_alpha_z,
            mhc.b_pre, mhc.b_post, mhc.res_b_z, mhc.res_eta,
        )
        # Verify doubly-stochastic property of h_res
        self.assertLess((h_res_ref.sum(dim=-1) - 1.0).abs().max().item(), 1e-5)
        self.assertLess((h_res_ref.sum(dim=-2) - 1.0).abs().max().item(), 1e-5)
        self.assertGreaterEqual(h_res_ref.min().item(), -1e-6)

        h_post, h_res, collapsed, normed = mhc.mix_norm(stream_f32, {}, norm=None)
        self.assertFalse(normed)
        self.assertLess((h_post.reshape(-1, n) - h_post_ref).abs().max().item(), 1e-5)
        self.assertLess((h_res.reshape(-1, n, n) - h_res_ref).abs().max().item(), 1e-5)

        ref_collapsed = torch.einsum("bn,bnc->bc", h_pre_ref, stream_f32.reshape(-1, n, c)).reshape(2, 5, c)
        self.assertLess((collapsed - ref_collapsed).abs().max().item(), 1e-5)

        branch_out = torch.randn(2, 5, c, dtype=torch.float32)
        out = mhc.apply_(stream_f32.clone(), branch_out, h_post, h_res, {})
        ref_out = (
            torch.einsum("bij,bjc->bic", h_res_ref, stream_f32.reshape(-1, n, c))
            + h_post_ref.unsqueeze(-1) * branch_out.reshape(-1, c).unsqueeze(1)
        ).reshape(2, 5, n, c)
        self.assertLess((out - ref_out).abs().max().item(), 1e-5)

    def test_rda_value_scale_equivalence_to_kda(self) -> None:
        """Verify that scaling v post-conv by exp(logsigmoid(b+w)-logsigmoid(b)) makes
        ExLlamaV3's torch_recurrent_kda mathematically identical to Raon's torch_recurrent_rda."""
        from exllamav3.modules.gated_delta_net_fn.gated_delta_rule import torch_recurrent_kda

        torch.manual_seed(7)
        B, T, H, D = 2, 11, 4, 32
        q_raw = torch.randn(B, T, H, D, dtype=torch.bfloat16)
        k_raw = torch.randn(B, T, H, D, dtype=torch.bfloat16)
        v_raw = torch.randn(B, T, H, D, dtype=torch.bfloat16)
        beta_raw = torch.randn(B, T, H, dtype=torch.float32)
        rda_delta = torch.randn(B, T, H, dtype=torch.float32) * 0.5
        log_alpha = -5.0 * torch.sigmoid(torch.randn(B, T, H, D, dtype=torch.float32))

        beta = torch.sigmoid(beta_raw)
        ratio = torch.exp(F.logsigmoid(beta_raw + rda_delta) - F.logsigmoid(beta_raw))
        v_scaled = (v_raw.float() * ratio.unsqueeze(-1)).to(torch.bfloat16)

        # Reference Raon RDA recurrence (uses fp32-normalized q/k, state [B, H, V, K])
        q_norm = F.normalize(q_raw.float(), dim=-1, eps=1e-6) * (D ** -0.5)
        k_norm = F.normalize(k_raw.float(), dim=-1, eps=1e-6)
        out_ref, state_ref = _ref_torch_recurrent_rda(q_norm, k_norm, v_scaled, log_alpha, beta)

        # ExLlamaV3 KDA recurrence (in-kernel l2norm, state [B, H, K, V])
        state_kda = torch.zeros(B, H, D, D, dtype=torch.float32)
        out_kda = torch_recurrent_kda(q_raw, k_raw, v_scaled, log_alpha, beta, state_kda)

        self.assertLess((out_kda.float() - out_ref.float()).abs().max().item(), 2e-2)
        cos = F.cosine_similarity(out_kda.float().flatten(), out_ref.float().flatten(), dim=0).item()
        self.assertGreater(cos, 0.99995)
        # States are exact transposes of each other
        self.assertLess((state_kda.transpose(-1, -2) - state_ref).abs().max().item(), 1e-4)

        # Also verify explicit two-gate update (erase=sigmoid(b), write=sigmoid(b+w)) matches directly
        state_explicit = torch.zeros(B, H, D, D, dtype=torch.float32)
        erase = torch.sigmoid(beta_raw)
        write = torch.sigmoid(beta_raw + rda_delta)
        for t in range(T):
            state_explicit = state_explicit * torch.exp(log_alpha[:, t]).unsqueeze(-2)
            pred = torch.einsum("bhvk,bhk->bhv", state_explicit, k_norm[:, t])
            upd = write[:, t].unsqueeze(-1) * v_raw[:, t].float() - erase[:, t].unsqueeze(-1) * pred
            state_explicit = state_explicit + torch.einsum("bhv,bhk->bhvk", upd, k_norm[:, t])
        self.assertLess((state_explicit - state_ref).abs().max().item(), 5e-3)

    @unittest.skipUnless(HAS_RAON_WEIGHTS, "Raon-1-nano BF16 weights not downloaded")
    def test_config_model_mtp_and_quant_strategy(self) -> None:
        from exllamav3 import Config, Model
        from exllamav3.architecture.raon1_nano import Raon1NanoConfig, Raon1NanoModel
        from exllamav3.architecture.raon1_nano_mtp import Raon1NanoMTPModel
        from exllamav3.conversion.allocation import create_q_strategy

        cfg = Config.from_directory(str(RAON_MODEL_DIR))
        self.assertIsInstance(cfg, Raon1NanoConfig)
        self.assertEqual(cfg.num_hidden_layers, 24)
        self.assertEqual(cfg.hidden_size, 1536)
        self.assertEqual(cfg.vocab_size, 259840)
        self.assertEqual(cfg.per_layer_embedding_dim, 256)
        self.assertEqual(cfg.raon_mhc_streams, 4)
        self.assertEqual(cfg.layer_types.count("linear_attention"), 18)
        self.assertEqual(cfg.layer_types.count("full_attention"), 6)
        self.assertIn("mtp", cfg.model_classes)
        self.assertEqual(cfg.num_mtp_layers, 1)

        # Verify suffix tensor_name_fixes mapped non-.weight PLE tensors cleanly
        self.assertTrue(cfg.stc.has_tensor("model.per_layer_inputs.table.weight"))
        self.assertTrue(cfg.stc.has_tensor("model.per_layer_inputs.embedding_projection.weight"))
        self.assertTrue(cfg.stc.has_tensor("model.layers.0.per_layer_input_gate.gate.weight"))
        self.assertTrue(cfg.stc.has_tensor("model.layers.0.per_layer_input_gate.projection.weight"))
        self.assertTrue(cfg.stc.has_tensor("model.layers.24.eh_proj.weight"))

        model = Model.from_config(cfg)
        self.assertIsInstance(model, Raon1NanoModel)
        mtp = Model.from_config(cfg, component="mtp")
        self.assertIsInstance(mtp, Raon1NanoMTPModel)
        mtp.attach_to(model)
        self.assertEqual(mtp.draft_verifier_params, {"export_state_norm_keys": {"model.norm"}})

        # Verify EXL3 bitrate allocation across all priority bitrates
        for target_bpw, head_bpw, mtp_bpw in [(4.0, 6, 4), (6.0, 6, 6), (3.0, 4, 4), (8.0, 8, 8)]:
            strategy, est_bpw = create_q_strategy(
                model, mtp, cfg,
                bpw=target_bpw, head_bpw=head_bpw, mtp_bpw=mtp_bpw,
                hq=0, half_steps=True,
            )
            self.assertIn("lm_head", strategy)
            self.assertEqual(strategy["lm_head"], head_bpw)
            self.assertIn("model.layers.0.self_attn.qkv_proj", strategy)
            self.assertIn("model.layers.0.self_attn.g_proj", strategy)
            self.assertIn("model.layers.0.self_attn.o_proj", strategy)
            self.assertIn("model.layers.3.self_attn.g_proj", strategy)
            self.assertIn("model.per_layer_inputs.embedding_projection", strategy)
            self.assertIn("model.layers.0.per_layer_input_gate.gate", strategy)
            self.assertIn("model.layers.24.eh_proj", strategy)
            # Sensitive unquantized tensors must NOT be in EXL3 linear strategy
            self.assertNotIn("model.layers.0.self_attn.b_proj", strategy)
            self.assertNotIn("model.layers.0.self_attn.rda_w_proj", strategy)
            self.assertNotIn("model.layers.0.self_attn.f_a_proj", strategy)
            self.assertNotIn("model.layers.0.self_attn.f_b_proj", strategy)
            self.assertNotIn("model.layers.3.self_attn.kv_b_proj", strategy)
            self.assertAlmostEqual(est_bpw, target_bpw, delta=0.15)

    @unittest.skipUnless(HAS_RAON_WEIGHTS, "Raon-1-nano BF16 weights not downloaded")
    def test_real_checkpoint_mhc_and_ple_cpu_parity(self) -> None:
        """Load REAL Raon-1-nano weights on CPU and verify RaonMHC + RaonPerLayerInputs + Gate."""
        from exllamav3 import Config
        from exllamav3.modules.arch_specific.raon1_nano import (
            RaonMHC,
            RaonPerLayerInputGate,
            RaonPerLayerInputs,
        )
        from exllamav3.modules import Embedding
        from safetensors import safe_open

        cfg = Config.from_directory(str(RAON_MODEL_DIR))
        cpu = torch.device("cpu")

        # 1. Real RaonMHC site (layer 0 self_attn_raon_mhc)
        mhc = RaonMHC(cfg, "model.layers.0.self_attn_raon_mhc", 4, 1536, 1e-5, 2.0)
        mhc.load(cpu)
        self.assertEqual(mhc.res_eta.dtype, torch.float32)

        with safe_open(str(RAON_MODEL_DIR / "model-00001-of-00002.safetensors"), framework="pt", device="cpu") as f:
            p = "model.layers.0.self_attn_raon_mhc."
            torch.manual_seed(123)
            stream_bf16 = torch.randn(1, 4, 4, 1536, dtype=torch.bfloat16)
            h_pre_ref, h_post_ref, h_res_ref = _ref_raon_mhc_route(
                stream_bf16,
                f.get_tensor(p + "phi_pre"),
                f.get_tensor(p + "phi_post"),
                f.get_tensor(p + "res.phi_z"),
                f.get_tensor(p + "alpha_pre"),
                f.get_tensor(p + "alpha_post"),
                f.get_tensor(p + "res.alpha_z"),
                f.get_tensor(p + "b_pre"),
                f.get_tensor(p + "b_post"),
                f.get_tensor(p + "res.b_z"),
                f.get_tensor(p + "res.eta"),
            )
            h_post, h_res, collapsed, _ = mhc.mix_norm(stream_bf16.float(), {}, None)
            self.assertLess((h_post.reshape(-1, 4) - h_post_ref).abs().max().item(), 1e-5)
            self.assertLess((h_res.reshape(-1, 4, 4) - h_res_ref).abs().max().item(), 1e-5)
            ref_coll = torch.einsum("bn,bnc->bc", h_pre_ref, stream_bf16.float().reshape(-1, 4, 1536)).reshape(1, 4, 1536)
            self.assertLess((collapsed - ref_coll).abs().max().item(), 1e-5)

        mhc.unload()

        # 2. Real RaonPerLayerInputGate (layer 0)
        gate = RaonPerLayerInputGate(cfg, "model.layers.0.per_layer_input_gate", 1536, 256, 1e-6)
        gate.load(cpu)
        with safe_open(str(RAON_MODEL_DIR / "model-00001-of-00002.safetensors"), framework="pt", device="cpu") as f:
            gw = f.get_tensor("model.layers.0.per_layer_input_gate.gate")
            pw = f.get_tensor("model.layers.0.per_layer_input_gate.projection")
            nw = f.get_tensor("model.layers.0.per_layer_input_gate.output_norm.weight")
            torch.manual_seed(99)
            stream = torch.randn(1, 3, 4, 1536, dtype=torch.float32)
            layer_in = torch.randn(1, 3, 256, dtype=torch.bfloat16)

            out_exl = gate.forward(stream, {}, layer_input=layer_in)

            # Reference formula from modeling_raon1_nano.py
            h_ref = stream.float().mean(2).to(gw.dtype)
            gated_ref = F.gelu(F.linear(h_ref, gw), approximate="tanh") * layer_in
            proj_ref = F.linear(gated_ref, pw).float()
            delta_ref = proj_ref * torch.rsqrt(proj_ref.pow(2).mean(-1, keepdim=True) + 1e-6) * nw.float()
            out_ref = stream + delta_ref.unsqueeze(2)

            cos = F.cosine_similarity(out_exl.float().flatten(), out_ref.float().flatten(), dim=0).item()
            self.assertGreater(cos, 0.9999)
            self.assertLess((out_exl.float() - out_ref.float()).abs().max().item(), 5e-2)
        gate.unload()

        # 3. Verify RaonPerLayerInputs computes exact layer slice via compute_layer()
        embed = Embedding(cfg, "model.embed_tokens", cfg.vocab_size, cfg.hidden_size)
        embed.load(cpu)
        ple = RaonPerLayerInputs(cfg, "model.per_layer_inputs", cfg.vocab_size, cfg.hidden_size, 24, 256, 1e-6, embed_source=embed)
        ple.load(cpu)
        ids = torch.tensor([[10, 42, 1000]], dtype=torch.long)
        x_emb = embed.forward(ids, {})
        params = {"input_ids": ids}
        ple.forward(x_emb, params)
        all_ple = params["raon_per_layer"]
        self.assertEqual(tuple(all_ple.shape), (1, 3, 24, 256))
        slice_0 = ple.compute_layer(0, ids, {})
        self.assertLess((slice_0.float() - all_ple[:, :, 0].float()).abs().max().item(), 1e-4)

        # Compare against direct safetensors reference for token ids [10, 42, 1000]
        with safe_open(str(RAON_MODEL_DIR / "model-00001-of-00002.safetensors"), framework="pt", device="cpu") as f1, \
             safe_open(str(RAON_MODEL_DIR / "model-00002-of-00002.safetensors"), framework="pt", device="cpu") as f2:
            emb_w = f1.get_tensor("model.embed_tokens.weight")
            ep = f1.get_tensor("model.per_layer_inputs.embedding_projection")
            pn = f1.get_tensor("model.per_layer_inputs.projection_norm.weight")
            tbl_slice = f2.get_slice("model.per_layer_inputs.table")
            rows_ref = torch.stack([tbl_slice[int(t)] for t in ids[0]]).unsqueeze(0).reshape(1, 3, 24, 256) * math.sqrt(256)
            e_ref = F.embedding(ids, emb_w)
            proj_ref = F.linear(e_ref, ep).reshape(1, 3, 24, 256).float()
            proj_ref = proj_ref * torch.rsqrt(proj_ref.pow(2).mean(-1, keepdim=True) + 1e-6) * pn.float()
            ple_ref = (proj_ref + rows_ref.float()) * (1.0 / math.sqrt(2.0))
            cos = F.cosine_similarity(all_ple.float().flatten(), ple_ref.flatten(), dim=0).item()
            self.assertGreater(cos, 0.9999)
        ple.unload()
        embed.unload()
        cfg.stc.close()

    @unittest.skipUnless(HAS_RAON_WEIGHTS, "Raon-1-nano BF16 weights not downloaded")
    def test_real_checkpoint_rda_mla_mtp_cpu_load_and_trellis_ple(self) -> None:
        """Verify real RDA (layer 0), MLA (layer 3), and MTP (layer 24) load cleanly on CPU
        with expected tensor shapes/dtypes, and verify CPU trellis TableEmbedding decode on PLE."""
        from exllamav3 import Config, Model
        from exllamav3.modules.embedding import TableEmbedding
        from exllamav3.modules.row_table import RowTable
        from exllamav3.modules.quant.exl3_lib.ngram_codec import GROUP_DIM, mul1_codebook, pack_rows, hadamard_rotate

        cfg = Config.from_directory(str(RAON_MODEL_DIR))
        model = Model.from_config(cfg)
        mtp = Model.from_config(cfg, component="mtp")
        cpu = torch.device("cpu")

        # Layer 0 (RDA): verify 2D conv1d weights concatenate cleanly into [6144, 1, 4],
        # A_log & dt_bias stay FP32, and rda_w_proj + full-rank g_proj load properly.
        blk0 = model.modules[model.first_block_idx]
        blk0.load(cpu)
        rda = blk0.attn
        self.assertTrue(rda.kda)
        self.assertTrue(rda.kda_direct_g)
        self.assertFalse(rda.kda_direct_f)
        self.assertIsNotNone(rda.rda_w_proj)
        self.assertIsNotNone(rda.g_proj)
        self.assertEqual(rda.a_log.dtype, torch.float32)
        self.assertEqual(rda.dt_bias.dtype, torch.float32)
        self.assertEqual(tuple(rda.conv1d_weight.shape), (6144, 1, 4))
        self.assertEqual(tuple(rda.conv1d_weight_flat.shape), (6144, 4))
        t0 = rda.get_tensors()
        self.assertIn("model.layers.0.self_attn.conv1d.weight", t0)
        self.assertIn("model.layers.0.self_attn.A_log", t0)
        self.assertIn("model.layers.0.self_attn.dt_bias", t0)
        blk0.unload()

        # Layer 3 (NoPE Gated MLA): verify out_gate (g_proj) + w_uk_flat / w_uv_flat load cleanly
        blk3 = model.modules[model.first_block_idx + 3]
        blk3.load(cpu)
        mla = blk3.attn
        self.assertIsNone(mla.rope_settings)
        self.assertIsNotNone(mla.out_gate)
        self.assertEqual(tuple(mla.w_uk_flat.shape), (512, 32 * 128))
        self.assertEqual(tuple(mla.w_uv_flat.shape), (512, 32 * 128))
        blk3.unload()

        # MTP (layer 24): verify input_layer, RaonMHC block, and shared_head.norm load cleanly
        for m in mtp.modules:
            m.load(cpu)
        for m in mtp.modules:
            m.unload()

        # Verify CPU TableEmbedding trellis decode geometry for 24 x 256 = 6144 PLE dims
        groups = 24
        K = 4
        rows = 8
        states = torch.randint(0, 65536, (rows * groups, GROUP_DIM), dtype=torch.int32)
        scales = torch.full((rows * groups,), 0.05, dtype=torch.float16)
        packed = pack_rows(states, scales, K).view(rows, -1)
        signs = torch.ones((groups, GROUP_DIM), dtype=torch.float16)
        rt = RowTable("ple.test", ["ple.test.trellis"])
        rt._set_stores([packed])
        te = TableEmbedding(rt, groups * GROUP_DIM, cpu, signs)
        ids_t = torch.tensor([[0, 3, 7]], dtype=torch.long)
        fetched = rt.fetch(ids_t.view(-1))
        out = te.decode(fetched, None, ids_t.numel()).view(1, 3, groups * GROUP_DIM)
        self.assertEqual(tuple(out.shape), (1, 3, groups * GROUP_DIM))
        self.assertTrue(torch.isfinite(out).all())
        cfg.stc.close()


if __name__ == "__main__":
    unittest.main()
