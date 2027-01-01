"""CPU unit tests for exl3_rdna4.serve (standalone OpenAI server & engine wiring)."""
from __future__ import annotations

import dataclasses
import os
from pathlib import Path
import sys
import types
import unittest
from unittest.mock import MagicMock, patch

from exl3_rdna4.adaptive_spec import PROFILES
from exl3_rdna4.serve import (
    EngineRuntime,
    format_chat_prompt,
    parse_args,
    select_profile,
)


def _make_exllamav3_stubs():
    exl3 = types.ModuleType("exllamav3")
    cache_mod = types.ModuleType("exllamav3.cache")

    exl3.Config = MagicMock()
    exl3.Config.from_directory = MagicMock(return_value=MagicMock())
    model_inst = MagicMock()
    model_inst.load = MagicMock()
    exl3.Model = MagicMock()
    exl3.Model.from_config = MagicMock(return_value=model_inst)
    exl3.Cache = MagicMock(return_value=MagicMock())
    exl3.Tokenizer = MagicMock()
    exl3.Tokenizer.from_config = MagicMock(return_value=MagicMock())

    class _FakeGenerator:
        def __init__(
            self,
            model,
            cache,
            tokenizer,
            draft_max_rows=None,
            max_batch_size=None,
            max_chunk_size=None,
            cpu_page_cache=None,
            recurrent_cache=None,
            checkpoint_interval=None,
        ):
            self.model = model
            self.cache = cache
            self.tokenizer = tokenizer
            self.draft_max_rows = draft_max_rows
            self.max_batch_size = max_batch_size
            self.checkpoint_interval = checkpoint_interval
            self.cpu_page_cache = cpu_page_cache
            self.recurrent_cache = recurrent_cache

    exl3.Generator = _FakeGenerator
    cache_mod.CacheLayer_quant = object
    cache_mod.CPUPageCache = MagicMock(return_value=MagicMock())
    cache_mod.RecurrentCache = MagicMock(return_value=MagicMock())
    exl3.cache = cache_mod
    return exl3, cache_mod, model_inst


class SelectProfileTests(unittest.TestCase):
    def test_auto_picks_rtx4070ti_for_12g(self):
        self.assertEqual(select_profile("auto", vram_total_mib=12282.0).name, "rtx4070ti-12g")

    def test_auto_picks_balanced_for_16g(self):
        self.assertEqual(select_profile("auto", vram_total_mib=16304.0).name, "balanced")

    def test_auto_falls_back_to_balanced_when_unknown(self):
        with patch("exl3_rdna4.serve.read_gpu_memory_mib", return_value={}):
            self.assertEqual(select_profile("auto").name, "balanced")

    def test_named_profile_and_invalid_key(self):
        self.assertEqual(select_profile("swarm6").name, "swarm6")
        with self.assertRaises(KeyError):
            select_profile("nonexistent")


class FormatChatPromptTests(unittest.TestCase):
    def test_uses_tokenizer_chat_template(self):
        tok = MagicMock()
        tok.apply_chat_template.return_value = "<rendered>"
        msgs = [{"role": "user", "content": "hi"}]
        self.assertEqual(format_chat_prompt(tok, msgs), "<rendered>")
        tok.apply_chat_template.assert_called_once_with(
            msgs, tokenize=False, add_generation_prompt=True
        )

    def test_fallback_chatml(self):
        tok = object()
        out = format_chat_prompt(tok, [{"role": "user", "content": "hello"}])
        self.assertIn("<|im_start|>user\nhello<|im_end|>", out)
        self.assertTrue(out.endswith("<|im_start|>assistant\n"))


class ParseArgsTests(unittest.TestCase):
    def test_defaults_and_overrides(self):
        args = parse_args(["--model-dir", "/models/qwen", "--profile", "rtx4070ti-12g", "--port", "8088"])
        self.assertEqual(args.model_dir, Path("/models/qwen"))
        self.assertEqual(args.profile, "rtx4070ti-12g")
        self.assertEqual(args.port, 8088)
        self.assertEqual(args.host, "127.0.0.1")

    def test_env_model_dir(self):
        with patch.dict(os.environ, {"EXL3_MODEL_DIR": "/models/env-model"}):
            args = parse_args([])
            self.assertEqual(args.model_dir, Path("/models/env-model"))


class EngineRuntimeTests(unittest.TestCase):
    def test_load_wires_moe_residency_gdn_and_spec_controller(self):
        exl3, cache_mod, model_inst = _make_exllamav3_stubs()
        fake_res_mod = types.ModuleType("exl3_rdna4.moe_residency")
        fake_mgr = MagicMock()
        fake_res_mod.ResidencyConfig = MagicMock(side_effect=lambda **kw: kw)
        fake_res_mod.MoEExpertResidencyManager = MagicMock(return_value=fake_mgr)

        saved = {
            k: sys.modules.get(k)
            for k in ("exllamav3", "exllamav3.cache", "exl3_rdna4.moe_residency")
        }
        sys.modules["exllamav3"] = exl3
        sys.modules["exllamav3.cache"] = cache_mod
        sys.modules["exl3_rdna4.moe_residency"] = fake_res_mod
        try:
            with patch("exl3_rdna4.serve.gdn_restore.enable") as mock_gdn:
                rt = EngineRuntime(
                    Path("/models/test-qwen"),
                    PROFILES["rtx4070ti-12g"],
                    backend="cuda",
                )
                rt.load()
                model_inst.load.assert_called_once()
                fake_res_mod.MoEExpertResidencyManager.assert_called_once()
                fake_mgr.attach.assert_called_once_with(model_inst)
                self.assertTrue(rt.moe_offload_active)
                mock_gdn.assert_called_once_with(rt.cache)
                self.assertIsNotNone(rt.spec_controller)
                self.assertEqual(rt.generator.draft_max_rows, PROFILES["rtx4070ti-12g"].draft_max_rows)
                self.assertEqual(rt.generator.checkpoint_interval, PROFILES["rtx4070ti-12g"].checkpoint_interval)
        finally:
            for k, v in saved.items():
                if v is None:
                    sys.modules.pop(k, None)
                else:
                    sys.modules[k] = v

    def test_load_skips_moe_and_gdn_when_disabled(self):
        exl3, cache_mod, _ = _make_exllamav3_stubs()
        saved = {k: sys.modules.get(k) for k in ("exllamav3", "exllamav3.cache")}
        sys.modules["exllamav3"] = exl3
        sys.modules["exllamav3.cache"] = cache_mod
        try:
            prof = dataclasses.replace(PROFILES["balanced"], gdn_single_fence=False)
            with patch("exl3_rdna4.serve.gdn_restore.enable") as mock_gdn:
                rt = EngineRuntime(Path("/models/test"), prof, backend="rocm")
                rt.load()
                self.assertIsNone(rt.moe_manager)
                self.assertFalse(rt.moe_offload_active)
                mock_gdn.assert_not_called()
        finally:
            for k, v in saved.items():
                if v is None:
                    sys.modules.pop(k, None)
                else:
                    sys.modules[k] = v


if __name__ == "__main__":
    unittest.main()
