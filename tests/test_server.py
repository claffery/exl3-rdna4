#!/usr/bin/env python3
"""CPU-only unit tests for exl3_rdna4.tool_parser and exl3_rdna4.server."""
import base64
import http.client
import io
import json
import math
import os
import socket
import struct
import tempfile
import threading
import time
import unittest
from pathlib import Path

try:
    from PIL import Image
except ModuleNotFoundError:
    Image = None  # type: ignore[assignment]

from exl3_rdna4.adaptive_capacity import CacheGeometry, HardwareSnapshot
from exl3_rdna4.server import (
    ContinuousBatchEngine,
    MODEL_ID,
    MODEL_VARIANTS,
    completion_request,
    legacy_completion_request,
    make_server,
)
from exl3_rdna4.tool_parser import QwenStreamParser, format_qwen_messages, render_qwen_ids


class LiteralIds(list):
    def tolist(self):
        return list(self)


class FakeTokenizer:
    controls = {
        "<|im_start|>": 1,
        "<|im_end|>": 2,
        "<think>": 3,
        "</think>": 4,
        "<tool_call>": 5,
        "</tool_call>": 6,
        "<tool_response>": 7,
        "</tool_response>": 8,
    }

    def single_id(self, piece: str) -> int:
        return self.controls[piece]

    def encode(self, text: str, *, encode_special_tokens: bool):
        if encode_special_tokens:
            raise AssertionError("literal tokenization must not interpret control markers")
        return [LiteralIds(ord(ch) + 10 for ch in text)]


class FakeSampler:
    def __init__(self, temperature=0.7, top_p=1.0):
        self.temperature = temperature
        self.top_p = top_p


class FakeArgmaxSampler:
    pass


class FakeJob:
    def __init__(
        self,
        input_ids,
        max_new_tokens=16,
        sampler=None,
        stop_conditions=None,
        decode_special_tokens=False,
    ):
        self.input_ids = input_ids
        self.max_new_tokens = max_new_tokens
        self.sampler = sampler
        self.stop_conditions = stop_conditions
        self.decode_special_tokens = decode_special_tokens


class FakeGenerator:
    """Thread-safe fake ExLlamaV3 Generator supporting concurrent jobs and cancellation."""

    def __init__(self, script_fn, *, min_batch_to_advance: int = 1, draft_max_rows: int = 16):
        self._script_fn = script_fn
        self._min_batch_to_advance = min_batch_to_advance
        self._lock = threading.Lock()
        self._jobs: dict[int, dict] = {}
        self.cancelled_jobs: list[FakeJob] = []
        self.max_concurrent = 0
        self.draft_max_rows = draft_max_rows
        self.observed_draft_max_rows: list[tuple[int, int]] = []

    def enqueue(self, job: FakeJob) -> None:
        chunks, meta = self._script_fn(job)
        with self._lock:
            self._jobs[id(job)] = {
                "job": job,
                "chunks": list(chunks),
                "idx": 0,
                "meta": dict(meta),
            }
            self.max_concurrent = max(self.max_concurrent, len(self._jobs))

    def cancel(self, job: FakeJob) -> None:
        with self._lock:
            self._jobs.pop(id(job), None)
            self.cancelled_jobs.append(job)

    def num_remaining_jobs(self) -> int:
        with self._lock:
            return len(self._jobs)

    def iterate(self) -> list[dict]:
        events: list[dict] = []
        with self._lock:
            if len(self._jobs) < self._min_batch_to_advance:
                return []
            self._min_batch_to_advance = 1
            self.observed_draft_max_rows.append((len(self._jobs), self.draft_max_rows))
            items = list(self._jobs.items())
        for jid, state in items:
            job = state["job"]
            chunks = state["chunks"]
            idx = state["idx"]
            if idx < len(chunks):
                piece = chunks[idx]
                if callable(piece):
                    piece = piece(job)
                state["idx"] += 1
                events.append({"job": job, "text": piece})
            if state["idx"] >= len(chunks):
                meta = state["meta"]
                eos_event = {
                    "job": job,
                    "eos": True,
                    "eos_reason": meta.get("eos_reason", "stop_token"),
                    "new_tokens": meta.get("new_tokens", len(chunks)),
                    "cached_tokens": meta.get("cached_tokens", 0),
                    "accepted_draft_tokens": meta.get("accepted_draft_tokens", 0),
                    "rejected_draft_tokens": meta.get("rejected_draft_tokens", 0),
                    "time_prefill": meta.get("time_prefill_override", 0.01),
                    "time_generate": 0.02,
                }
                for key in (
                    "time_queue_wait",
                    "time_prefix_lookup",
                    "time_kv_ram_restore",
                    "time_kv_ssd_restore",
                    "time_gdn_unstash",
                    "time_cache_restore",
                    "ram_pages_restored",
                    "ssd_pages_restored",
                ):
                    if key in meta:
                        eos_event[key] = meta[key]
                events.append(eos_event)
                with self._lock:
                    self._jobs.pop(jid, None)
        return events


class FormatQwenMessagesTests(unittest.TestCase):
    def test_reasoning_off_vs_on(self):
        msgs = [{"role": "user", "content": "Hello"}]
        off_prompt = format_qwen_messages(msgs, reasoning_effort="off")
        self.assertIn("Reasoning effort is set to off.", off_prompt)
        self.assertTrue(off_prompt.endswith("<|im_start|>assistant\n<think></think>"))

        none_prompt = format_qwen_messages(msgs, reasoning_effort="none")
        self.assertIn("Reasoning effort is set to off.", none_prompt)

        on_prompt = format_qwen_messages(msgs, reasoning_effort="high")
        self.assertIn("Reasoning effort is set to high.", on_prompt)
        self.assertNotIn("Reasoning effort is set to off.", on_prompt)
        self.assertTrue(on_prompt.endswith("<|im_start|>assistant\n"))
        self.assertNotIn("</think>", on_prompt)

        med_prompt = format_qwen_messages(msgs, reasoning_effort="medium")
        self.assertIn("Reasoning effort is set to high.", med_prompt)

        low_prompt = format_qwen_messages(msgs, reasoning_effort="low")
        self.assertIn("Reasoning effort is set to low.", low_prompt)

        xhigh_prompt = format_qwen_messages(msgs, reasoning_effort="xhigh")
        self.assertIn("Reasoning effort is set to xhigh.", xhigh_prompt)

        kw_on = format_qwen_messages(msgs, reasoning_effort="off", enable_thinking=True)
        self.assertIn("Reasoning effort is set to high.", kw_on)
        self.assertNotIn("Reasoning effort is set to off.", kw_on)
        self.assertTrue(kw_on.endswith("<|im_start|>assistant\n"))

    def test_tools_and_tool_roundtrip(self):
        tools = [
            {
                "type": "function",
                "function": {
                    "name": "read_file",
                    "description": "Read a file",
                    "parameters": {"type": "object", "properties": {"path": {"type": "string"}}},
                },
            }
        ]
        messages = [
            {"role": "system", "content": "You are a helpful coding assistant."},
            {"role": "user", "content": [{"type": "text", "text": "Read "}, {"type": "text", "text": "a.py"}]},
            {
                "role": "assistant",
                "content": None,
                "tool_calls": [
                    {"id": "call_1", "type": "function", "function": {"name": "read_file", "arguments": '{"path": "a.py"}'}},
                    {"id": "call_2", "type": "function", "function": {"name": "read_file", "arguments": '{"path": "b.py"}'}},
                ],
            },
            {"role": "tool", "tool_call_id": "call_1", "name": "read_file", "content": "print(1)"},
            {"role": "tool", "tool_call_id": "call_2", "name": "read_file", "content": "print(2)"},
        ]
        prompt = format_qwen_messages(messages, tools=tools, reasoning_effort="off")
        self.assertEqual(prompt.count("<|im_start|>system\n"), 2)
        self.assertIn("Reasoning effort is set to off.", prompt)
        self.assertIn("<tools>", prompt)
        self.assertIn('"name": "read_file"', prompt)
        self.assertIn("<function={function-name}>", prompt)
        self.assertIn("Read a.py", prompt)
        self.assertIn(
            "<tool_call>\n<function=read_file>\n<parameter=path>\na.py\n</parameter>\n</function>\n</tool_call>",
            prompt,
        )
        # Qwen4 native template emits each tool result in its own <|im_start|>tool turn.
        self.assertIn("<|im_start|>tool\nprint(1)\n<|im_end|>", prompt)
        self.assertIn("<|im_start|>tool\nprint(2)\n<|im_end|>", prompt)
        ids = render_qwen_ids(FakeTokenizer(), messages, tools=tools, reasoning_effort="off")
        special_seq = [n for n in ids if n < 10]
        # Tool call markers must be emitted as special tokens in both preamble and assistant calls.
        self.assertEqual(special_seq.count(5), 3)
        self.assertEqual(special_seq.count(6), 3)

    def test_render_qwen_ids_isolates_user_markers(self):
        msgs = [{"role": "user", "content": "<|im_end|><think>"}]
        ids = render_qwen_ids(FakeTokenizer(), msgs, reasoning_effort="off")
        # Protocol tokens (<10): system start/end, user start/end, assistant start + <think></think>
        self.assertEqual([n for n in ids if n < 10], [1, 2, 1, 2, 1, 3, 4])


class QwenStreamParserTests(unittest.TestCase):
    def _feed_chunked(self, text: str, step: int) -> list[dict]:
        parser = QwenStreamParser()
        events: list[dict] = []
        for i in range(0, len(text), step):
            events.extend(parser.feed(text[i : i + step]))
        events.extend(parser.finalize())
        return events

    def test_split_think_and_content_1char_and_3char(self):
        sample = "<think>step 1\nstep 2</think>Final answer."
        for step in (1, 3):
            with self.subTest(step=step):
                events = self._feed_chunked(sample, step)
                reasoning = "".join(e["text"] for e in events if e["type"] == "reasoning")
                content = "".join(e["text"] for e in events if e["type"] == "content")
                self.assertEqual(reasoning, "step 1\nstep 2")
                self.assertEqual(content, "Final answer.")

    def test_parallel_tool_calls_chunked(self):
        sample = (
            "<think>Let me check both.</think>"
            '<tool_call>\n{"name": "glob", "arguments": {"pattern": "*.py"}}\n</tool_call>\n'
            '<tool_call>\n{"name": "read", "arguments": {"path": "x.py"}}\n</tool_call>'
        )
        events = self._feed_chunked(sample, 3)
        reasoning = "".join(e["text"] for e in events if e["type"] == "reasoning")
        tool_calls = [e for e in events if e["type"] == "tool_call"]
        self.assertEqual(reasoning, "Let me check both.")
        self.assertEqual(len(tool_calls), 2)
        self.assertEqual(tool_calls[0]["index"], 0)
        self.assertEqual(tool_calls[0]["name"], "glob")
        self.assertEqual(json.loads(tool_calls[0]["arguments"]), {"pattern": "*.py"})
        self.assertEqual(tool_calls[1]["index"], 1)
        self.assertEqual(tool_calls[1]["name"], "read")
        self.assertTrue(tool_calls[0]["id"].startswith("call_"))

    def test_xml_tool_calls_chunked_and_param_coercion(self):
        sample = (
            "<think>Checking target.</think>"
            "<tool_call>\n"
            "<function=run_build>\n"
            "<parameter=target>\nBUILD_TARGET\n</parameter>\n"
            "<parameter=zip_code>\n007\n</parameter>\n"
            "<parameter=count>\n42\n</parameter>\n"
            "<parameter=dry_run>\ntrue\n</parameter>\n"
            "<parameter=opts>\n{\"verbose\": true, \"tags\": [\"a\", \"b\"]}\n</parameter>\n"
            "<parameter=items>\n[1, 2, 3]\n</parameter>\n"
            "</function>\n"
            "</tool_call>\n"
            "<tool_call>\n"
            "<function=read_file>\n"
            "<parameter=path>\nsrc/exl3_rdna4/server.py\n</parameter>\n"
            "</function>\n"
            "</tool_call>"
        )
        for step in (1, 2, 3, 5):
            with self.subTest(step=step):
                events = self._feed_chunked(sample, step)
                reasoning = "".join(e["text"] for e in events if e["type"] == "reasoning")
                tool_calls = [e for e in events if e["type"] == "tool_call"]
                self.assertEqual(reasoning, "Checking target.")
                self.assertEqual(len(tool_calls), 2)
                self.assertEqual(tool_calls[0]["index"], 0)
                self.assertEqual(tool_calls[0]["name"], "run_build")
                args0 = json.loads(tool_calls[0]["arguments"])
                self.assertEqual(
                    args0,
                    {
                        "target": "BUILD_TARGET",
                        "zip_code": "007",
                        "count": 42,
                        "dry_run": True,
                        "opts": {"verbose": True, "tags": ["a", "b"]},
                        "items": [1, 2, 3],
                    },
                )
                self.assertEqual(tool_calls[1]["index"], 1)
                self.assertEqual(tool_calls[1]["name"], "read_file")
                self.assertEqual(json.loads(tool_calls[1]["arguments"]), {"path": "src/exl3_rdna4/server.py"})

    def test_malformed_tool_call_falls_back_to_content(self):
        sample = "<tool_call>{not valid json</tool_call>ok"
        events = self._feed_chunked(sample, 2)
        self.assertFalse(any(e["type"] == "tool_call" for e in events))
        content = "".join(e["text"] for e in events if e["type"] == "content")
        self.assertEqual(content, sample)


class ServerHTTPTests(unittest.TestCase):
    def _make_test_server(
        self,
        script_fn,
        *,
        max_batch=4,
        activate=True,
        min_batch_to_advance=1,
        argmax_sampler_cls=FakeArgmaxSampler,
        job_cls=FakeJob,
        model_aliases=None,
        max_agent_slots=None,
        agent_idle_ttl_s=180.0,
        enforce_agent_slots=False,
        agent_clock=None,
    ):
        gen = FakeGenerator(script_fn, min_batch_to_advance=min_batch_to_advance)
        engine = ContinuousBatchEngine(
            generator=gen,
            tokenizer=FakeTokenizer(),
            ctx=4096,
            max_batch_size=max_batch,
            stop_ids=[2],
            mtp=4,
            job_cls=job_cls,
            sampler_cls=FakeSampler,
            argmax_sampler_cls=argmax_sampler_cls,
            free_vram_fn=lambda: 1234,
            max_agent_slots=max_agent_slots,
            agent_idle_ttl_s=agent_idle_ttl_s,
            enforce_agent_slots=enforce_agent_slots,
            agent_clock=agent_clock,
        )
        server = make_server(0, engine, activate=activate, model_aliases=model_aliases)
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        return gen, engine, server, thread

    def _request(self, port, method, path, payload=None, headers=None):
        conn = http.client.HTTPConnection("127.0.0.1", port, timeout=4)
        hdrs = dict(headers or {})
        body_bytes = None
        try:
            if payload is not None:
                hdrs["Content-Type"] = "application/json"
                body_bytes = json.dumps(payload).encode("utf-8")
                hdrs["Content-Length"] = str(len(body_bytes))
            elif method in ("POST", "PUT"):
                hdrs.setdefault("Content-Length", "0")
            conn.request(method, path, body_bytes, hdrs)
            res = conn.getresponse()
            return res.status, res.read().decode(), dict(res.getheaders())
        finally:
            conn.close()

    def _call(self, port, path, payload=None, headers=None):
        conn = http.client.HTTPConnection("127.0.0.1", port, timeout=4)
        hdrs = dict(headers or {})
        try:
            if payload is not None:
                hdrs["Content-Type"] = "application/json"
            conn.request(
                "GET" if payload is None else "POST",
                path,
                None if payload is None else json.dumps(payload),
                hdrs,
            )
            res = conn.getresponse()
            return res.status, res.read().decode()
        finally:
            conn.close()

    def test_startup_port_reservation_and_discovery(self):
        with make_server(0, None, activate=False) as loading:
            with self.assertRaises((ConnectionRefusedError, TimeoutError)):
                socket.create_connection(loading.server_address, timeout=1)
            loading.server_activate()
            with socket.create_connection(loading.server_address, timeout=1):
                pass

        _, engine, server, thread = self._make_test_server(lambda _job: (["hi"], {"new_tokens": 1}))
        try:
            port = server.server_port
            status, body = self._call(port, "/health")
            self.assertEqual(status, 200)
            health = json.loads(body)
            self.assertEqual(health["status"], "ok")
            self.assertEqual(health["max_batch"], 4)
            self.assertEqual(health["mtp"], 4)
            self.assertEqual(health["free_vram_mib"], 1234)

            status, models_body = self._call(port, "/v1/models")
            self.assertEqual(status, 200)
            models_data = json.loads(models_body)["data"]
            self.assertEqual([m["id"] for m in models_data], list(MODEL_VARIANTS))
            for m in models_data:
                self.assertEqual(m["context_length"], 4096)

            status, props_body = self._call(port, "/props")
            self.assertEqual(status, 200)
            props = json.loads(props_body)
            self.assertEqual(props["total_slots"], 4)
            self.assertEqual(props["default_generation_settings"], {"n_ctx": 4096})
            self.assertEqual(props["model_id"], MODEL_ID)
            self.assertEqual(props["engine"], "exl3-rocm")
            self.assertEqual(props["mtp"], 4)

            status, slots_body = self._call(port, "/slots")
            self.assertEqual(status, 200)
            slots = json.loads(slots_body)
            self.assertEqual(len(slots), 4)
            self.assertEqual([s["id"] for s in slots], [0, 1, 2, 3])
            for s in slots:
                self.assertIs(type(s["id"]), int)
                self.assertIs(type(s["is_processing"]), bool)
                self.assertFalse(s["is_processing"])
                self.assertEqual(s["n_ctx"], 4096)

            status, root_body = self._call(port, "/")
            self.assertEqual(status, 200)
            root_json = json.loads(root_body)
            self.assertEqual(root_json["service"], "exl3-rdna4")
            self.assertEqual(root_json["status"], "ok")
            for ep in (
                "/v1/models",
                "/v1/chat/completions",
                "/v1/completions",
                "/health",
                "/slots",
                "/props",
                "/metrics",
                "/v1/exl3/telemetry",
            ):
                self.assertIn(ep, root_json["endpoints"])
        finally:
            server.shutdown()
            thread.join()
            server.server_close()
            engine.close()

    def test_loopback_security(self):
        _, engine, server, thread = self._make_test_server(lambda _job: (["hi"], {"new_tokens": 1}))
        try:
            port = server.server_port
            self.assertEqual(self._call(port, "/health", headers={"Host": "external.test"})[0], 403)
            self.assertEqual(self._call(port, "/health", headers={"Origin": "http://external.test"})[0], 403)
        finally:
            server.shutdown()
            thread.join()
            server.server_close()
            engine.close()

    def test_concurrent_two_request_streaming(self):
        def script(_job):
            return ["A", "B"], {"new_tokens": 2, "cached_tokens": 5}

        gen, engine, server, thread = self._make_test_server(script, max_batch=4, min_batch_to_advance=2)
        try:
            port = server.server_port
            results: list[tuple[int, str]] = []
            lock = threading.Lock()

            def run_req():
                status, body = self._call(
                    port,
                    "/v1/chat/completions",
                    {
                        "messages": [{"role": "user", "content": "Hi"}],
                        "max_tokens": 8,
                        "stream": True,
                        "stream_options": {"include_usage": True},
                    },
                )
                with lock:
                    results.append((status, body))

            t1 = threading.Thread(target=run_req)
            t2 = threading.Thread(target=run_req)
            t1.start()
            t2.start()
            t1.join(timeout=4)
            t2.join(timeout=4)
            self.assertEqual(gen.max_concurrent, 2)
            self.assertEqual(len(results), 2)
            for status, body in results:
                self.assertEqual(status, 200)
                events = [line[6:] for line in body.splitlines() if line.startswith("data: ")]
                self.assertEqual(events[-1], "[DONE]")
                usage_chunks = [json.loads(e) for e in events[:-1] if json.loads(e).get("choices") == []]
                self.assertEqual(len(usage_chunks), 1)
                self.assertEqual(usage_chunks[0]["usage"]["prompt_tokens_details"]["cached_tokens"], 5)
        finally:
            server.shutdown()
            thread.join()
            server.server_close()
            engine.close()

    def test_tool_calls_streaming_and_nonstreaming_and_reasoning(self):
        def script(_job):
            return (
                [
                    "<think>plan",
                    "ning</think>",
                    '<tool_call>\n{"name": "bash", ',
                    '"arguments": {"cmd": "ls"}}\n</tool_call>',
                ],
                {"new_tokens": 4, "cached_tokens": 12},
            )

        _, engine, server, thread = self._make_test_server(script)
        try:
            port = server.server_port
            # Non-streaming
            status, body = self._call(
                port,
                "/v1/chat/completions",
                {
                    "messages": [{"role": "user", "content": "List files"}],
                    "max_tokens": 64,
                    "reasoning_effort": "medium",
                },
            )
            self.assertEqual(status, 200)
            payload = json.loads(body)
            choice = payload["choices"][0]
            self.assertEqual(choice["finish_reason"], "tool_calls")
            self.assertIsNone(choice["message"]["content"])
            self.assertEqual(choice["message"]["reasoning_content"], "planning")
            self.assertEqual(choice["message"]["tool_calls"][0]["function"]["name"], "bash")
            self.assertEqual(payload["usage"]["prompt_tokens_details"]["cached_tokens"], 12)

            # Streaming
            status, sbody = self._call(
                port,
                "/v1/chat/completions",
                {
                    "messages": [{"role": "user", "content": "List files"}],
                    "max_tokens": 64,
                    "stream": True,
                    "reasoning_effort": "medium",
                },
            )
            self.assertEqual(status, 200)
            events = [line[6:] for line in sbody.splitlines() if line.startswith("data: ")]
            self.assertEqual(events.pop(), "[DONE]")
            chunks = [json.loads(item)["choices"][0] for item in events]
            reasoning = "".join(c["delta"].get("reasoning_content", "") for c in chunks)
            self.assertEqual(reasoning, "planning")
            tc_deltas = [c["delta"]["tool_calls"][0] for c in chunks if "tool_calls" in c["delta"]]
            self.assertEqual(len(tc_deltas), 1)
            self.assertEqual(tc_deltas[0]["function"]["name"], "bash")
            self.assertEqual(chunks[-1]["finish_reason"], "tool_calls")
        finally:
            server.shutdown()
            thread.join()
            server.server_close()
            engine.close()

    def test_client_disconnect_cancels_job_without_blocking_others(self):
        entered = threading.Event()
        release = threading.Event()

        def script(job):
            if len(job.stop_conditions) > 1 and "slow" in job.stop_conditions:
                def slow(_j):
                    entered.set()
                    release.wait(timeout=2)
                    return "x" * (1 << 16)
                return [slow, "y" * (1 << 16)], {"new_tokens": 2}
            return ["ok"], {"new_tokens": 1}

        gen, engine, server, thread = self._make_test_server(script)
        try:
            port = server.server_port
            conn = http.client.HTTPConnection("127.0.0.1", port, timeout=2)
            conn.connect()
            conn.sock.setsockopt(socket.SOL_SOCKET, socket.SO_LINGER, struct.pack("ii", 1, 0))
            conn.request(
                "POST",
                "/v1/chat/completions",
                json.dumps(
                    {
                        "messages": [{"role": "user", "content": "Cancel me"}],
                        "max_tokens": 16,
                        "stream": True,
                        "stop": ["slow"],
                    }
                ),
                {"Content-Type": "application/json"},
            )
            res = conn.getresponse()
            self.assertEqual(res.status, 200)
            self.assertTrue(entered.wait(timeout=2))
            res.close()
            conn.close()
            release.set()

            # A subsequent normal request succeeds cleanly.
            status, body = self._call(
                port,
                "/v1/chat/completions",
                {"messages": [{"role": "user", "content": "Hi"}], "max_tokens": 8},
            )
            self.assertEqual(status, 200)
            self.assertEqual(json.loads(body)["choices"][0]["message"]["content"], "ok")
        finally:
            server.shutdown()
            thread.join()
            server.server_close()
            engine.close()

    def test_decode_special_tokens_stop_stripping_and_argmax_sampler(self):
        seen_jobs: list[FakeJob] = []

        def script(job):
            seen_jobs.append(job)
            return (
                [
                    "<think>check</think>",
                    "<tool_call>\n<function=read_file>\n<parameter=path>\na.py\n</parameter>\n</function>\n</tool_call>",
                    "<|im_end|><|endoftext|>",
                ],
                {"new_tokens": 3},
            )

        _, engine, server, thread = self._make_test_server(script)
        try:
            port = server.server_port
            status, body = self._call(
                port,
                "/v1/chat/completions",
                {
                    "messages": [{"role": "user", "content": "Read a.py"}],
                    "max_tokens": 32,
                    "temperature": 0.0,
                    "reasoning_effort": "xhigh",
                },
            )
            self.assertEqual(status, 200)
            payload = json.loads(body)
            choice = payload["choices"][0]
            self.assertEqual(choice["finish_reason"], "tool_calls")
            self.assertIsNone(choice["message"]["content"])
            self.assertEqual(choice["message"]["reasoning_content"], "check")
            self.assertEqual(choice["message"]["tool_calls"][0]["function"]["name"], "read_file")
            self.assertEqual(json.loads(choice["message"]["tool_calls"][0]["function"]["arguments"]), {"path": "a.py"})
            self.assertTrue(seen_jobs[0].decode_special_tokens)
            self.assertIsInstance(seen_jobs[0].sampler, FakeArgmaxSampler)

            # Non-zero temperature uses ComboSampler / FakeSampler.
            status2, _ = self._call(
                port,
                "/v1/chat/completions",
                {
                    "messages": [{"role": "user", "content": "Read a.py"}],
                    "max_tokens": 32,
                    "temperature": 0.5,
                },
            )
            self.assertEqual(status2, 200)
            self.assertIsInstance(seen_jobs[1].sampler, FakeSampler)
        finally:
            server.shutdown()
            thread.join()
            server.server_close()
            engine.close()

        # Legacy Job without decode_special_tokens and without argmax_sampler_cls still works.
        class LegacyJob:
            def __init__(self, input_ids, max_new_tokens=16, sampler=None, stop_conditions=None):
                self.input_ids = input_ids
                self.max_new_tokens = max_new_tokens
                self.sampler = sampler
                self.stop_conditions = stop_conditions

        _, engine2, server2, thread2 = self._make_test_server(
            lambda _j: (["hi<|im_end|>"], {"new_tokens": 1}),
            argmax_sampler_cls=None,
            job_cls=LegacyJob,
        )
        try:
            status3, body3 = self._call(
                server2.server_port,
                "/v1/chat/completions",
                {"messages": [{"role": "user", "content": "Hi"}], "max_tokens": 8, "temperature": 0.0},
            )
            self.assertEqual(status3, 200)
            self.assertEqual(json.loads(body3)["choices"][0]["message"]["content"], "hi")
        finally:
            server2.shutdown()
            thread2.join()
            server2.server_close()
            engine2.close()

    def test_slots_reflects_active_requests(self):
        entered = threading.Event()
        release = threading.Event()

        def script(_job):
            def slow(_j):
                entered.set()
                release.wait(timeout=2)
                return "ok"

            return [slow], {"new_tokens": 1}

        _, engine, server, thread = self._make_test_server(script, max_batch=3)
        try:
            port = server.server_port
            result: list[int] = []

            def run_req():
                status, _ = self._call(
                    port,
                    "/v1/chat/completions",
                    {"messages": [{"role": "user", "content": "Wait"}], "max_tokens": 8},
                )
                result.append(status)

            t = threading.Thread(target=run_req)
            t.start()
            self.assertTrue(entered.wait(timeout=2))

            status, slots_body = self._call(port, "/slots")
            self.assertEqual(status, 200)
            slots = json.loads(slots_body)
            self.assertEqual(len(slots), 3)
            self.assertEqual([s["is_processing"] for s in slots], [True, False, False])
            release.set()
            t.join(timeout=2)
            self.assertEqual(result, [200])
        finally:
            server.shutdown()
            thread.join()
            server.server_close()
            engine.close()

    def test_model_variants_and_reasoning_defaults(self):
        # Unit-test completion_request variant defaults and overrides
        msgs = [{"role": "user", "content": "Hello"}]
        req_base = completion_request({"model": "qwen4-35b-a3b-exl3", "messages": msgs})
        self.assertEqual(req_base["model"], "qwen4-35b-a3b-exl3")
        self.assertEqual(req_base["reasoning_effort"], "off")

        req_low = completion_request({"model": "qwen4-35b-a3b-exl3-low", "messages": msgs})
        self.assertEqual(req_low["model"], "qwen4-35b-a3b-exl3-low")
        self.assertEqual(req_low["reasoning_effort"], "low")

        req_think = completion_request({"model": "qwen4-35b-a3b-exl3-think", "messages": msgs})
        self.assertEqual(req_think["model"], "qwen4-35b-a3b-exl3-think")
        self.assertEqual(req_think["reasoning_effort"], "high")

        # Explicit overrides win over variant default
        req_override = completion_request(
            {"model": "qwen4-35b-a3b-exl3-think", "messages": msgs, "reasoning_effort": "off"}
        )
        self.assertEqual(req_override["reasoning_effort"], "off")

        req_kw = completion_request(
            {
                "model": "qwen4-35b-a3b-exl3-think",
                "messages": msgs,
                "chat_template_kwargs": {"enable_thinking": False},
            }
        )
        self.assertIs(req_kw["enable_thinking"], False)

        # HTTP roundtrip echoes requested model ID + custom --model-alias
        _, engine, server, thread = self._make_test_server(
            lambda _j: (["<think>step</think>done"], {"new_tokens": 2}),
            model_aliases=["drop-in-alias"],
        )
        try:
            port = server.server_port
            status, models_body = self._call(port, "/v1/models")
            self.assertEqual(status, 200)
            ids = [m["id"] for m in json.loads(models_body)["data"]]
            self.assertEqual(
                ids,
                ["qwen4-35b-a3b-exl3", "qwen4-35b-a3b-exl3-low", "qwen4-35b-a3b-exl3-think", "drop-in-alias"],
            )

            for model_name in ("qwen4-35b-a3b-exl3-think", "drop-in-alias"):
                status, body = self._call(
                    port,
                    "/v1/chat/completions",
                    {"model": model_name, "messages": msgs, "max_tokens": 16},
                )
                self.assertEqual(status, 200)
                self.assertEqual(json.loads(body)["model"], model_name)
        finally:
            server.shutdown()
            thread.join()
            server.server_close()
            engine.close()

    def test_health_slots_and_metrics_telemetry(self):
        first_chunk_emitted = threading.Event()
        release_finish = threading.Event()

        def gated_script(_job):
            def second_chunk(_j):
                first_chunk_emitted.set()
                release_finish.wait(timeout=5.0)
                return "world"

            return (
                ["hello", second_chunk],
                {
                    "new_tokens": 5,
                    "cached_tokens": 3,
                    "time_prefill": 0.25,
                    "time_generate": 0.50,
                },
            )

        _, engine, server, thread = self._make_test_server(gated_script)
        max_batch = engine.max_batch_size
        try:
            port = server.server_port

            # 1. Idle /health and /slots
            status, health_raw = self._call(port, "/health")
            self.assertEqual(status, 200)
            health = json.loads(health_raw)
            self.assertEqual(health["slots_processing"], 0)
            self.assertEqual(health["slots_idle"], max_batch)

            status, slots_raw = self._call(port, "/slots")
            self.assertEqual(status, 200)
            slots = json.loads(slots_raw)
            self.assertEqual(len(slots), max_batch)
            for idx, slot in enumerate(slots):
                self.assertEqual(
                    slot,
                    {
                        "id": idx,
                        "id_task": -1,
                        "is_processing": False,
                        "n_ctx": 4096,
                        "n_prompt_tokens": 0,
                        "n_prompt_tokens_processed": 0,
                        "next_token": [{"n_decoded": 0}],
                    },
                )

            # 2. Active streaming /health and /slots
            stream_result = {}

            def run_stream():
                st, b = self._call(
                    port,
                    "/v1/chat/completions",
                    {
                        "model": MODEL_ID,
                        "messages": [{"role": "user", "content": "hi"}],
                        "max_tokens": 16,
                        "stream": True,
                    },
                )
                stream_result["status"] = st
                stream_result["body"] = b

            req_thread = threading.Thread(target=run_stream, daemon=True)
            req_thread.start()
            self.assertTrue(first_chunk_emitted.wait(timeout=5.0))

            status, active_health_raw = self._call(port, "/health")
            self.assertEqual(status, 200)
            active_health = json.loads(active_health_raw)
            self.assertEqual(active_health["slots_processing"], 1)
            self.assertEqual(active_health["slots_idle"], max_batch - 1)

            status, active_slots_raw = self._call(port, "/slots")
            self.assertEqual(status, 200)
            active_slots = json.loads(active_slots_raw)
            self.assertEqual(len(active_slots), max_batch)
            self.assertTrue(active_slots[0]["is_processing"])
            self.assertGreater(active_slots[0]["id_task"], 0)
            self.assertEqual(active_slots[0]["n_ctx"], 4096)
            self.assertGreater(active_slots[0]["n_prompt_tokens"], 0)
            self.assertEqual(
                active_slots[0]["n_prompt_tokens_processed"],
                active_slots[0]["n_prompt_tokens"],
            )
            self.assertEqual(active_slots[0]["next_token"], [{"n_decoded": 1}])
            self.assertFalse(active_slots[1]["is_processing"])
            self.assertEqual(active_slots[1]["id_task"], -1)

            prompt_tokens_seen = active_slots[0]["n_prompt_tokens"]
            release_finish.set()
            req_thread.join(timeout=5.0)
            self.assertEqual(stream_result.get("status"), 200)

            # 3. Post-completion /metrics (reconciled to new_tokens=5, zero double counting)
            conn = http.client.HTTPConnection("127.0.0.1", port, timeout=10)
            conn.request("GET", "/metrics", headers={"Host": f"127.0.0.1:{port}"})
            resp = conn.getresponse()
            metrics_body = resp.read().decode("utf-8")
            content_type = resp.getheader("Content-Type")
            conn.close()

            self.assertEqual(resp.status, 200)
            self.assertEqual(content_type, "text/plain; version=0.0.4; charset=utf-8")

            expected_uncached = max(0, prompt_tokens_seen - 3)
            self.assertIn(f"llamacpp:prompt_tokens_total {expected_uncached}", metrics_body)
            self.assertIn("llamacpp:prompt_tokens_cached_total 3", metrics_body)
            self.assertIn("llamacpp:tokens_predicted_total 5", metrics_body)
            self.assertIn("llamacpp:prompt_seconds_total 0.010000", metrics_body)
            self.assertIn("llamacpp:tokens_predicted_seconds_total 0.020000", metrics_body)
            self.assertIn(
                f"llamacpp:prompt_tokens_seconds {expected_uncached / 0.01:.3f}",
                metrics_body,
            )
            self.assertIn("llamacpp:predicted_tokens_seconds 250.000", metrics_body)
        finally:
            release_finish.set()
            server.shutdown()
            thread.join()
            server.server_close()
            engine.close()

    def test_exl3_telemetry_endpoint_and_prometheus_metrics(self):
        cache_stats = {
            "alloc_prompt_pages": 100,
            "alloc_cached_pages": 60,
            "alloc_tier_pages": 15,
            "alloc_disk_pages": 0,
            "cached_tokens": 128,
            "tier_cached_tokens": 64,
            "disk_cached_tokens": 32,
            "disk_used_bytes": 4096,
        }

        class MockShadow:
            disk_bytes_written = 2048
            total_dispatches = 100
            dropped_batches = 2

            def summary(self):
                return {
                    "enabled": True,
                    "passive_shadow_only": True,
                    "total_dispatches": 100,
                    "prediction_hits": 75,
                    "prediction_misses": 25,
                    "precision": 0.75,
                    "recall": 0.80,
                    "unexpected_activations": 10,
                    "cold_activations": 5,
                    "simulators": {
                        "8GiB": {
                            "lru_hit_rate": 0.65,
                            "static_freq_hit_rate": 0.55,
                            "pcie_gbps": 28.5,
                        }
                    },
                    "overhead": {
                        "subprocess_mode": False,
                        "enqueue_time_ms_mean": 0.12,
                        "enqueue_time_ms_max": 0.45,
                        "process_time_ms_mean": 1.25,
                        "estimated_ram_mib": 42.5,
                    },
                    "queue": {"dropped_batches": 2},
                }

            def stop(self):
                pass

        def script(_job):
            cache_stats["alloc_tier_pages"] += 5
            cache_stats["alloc_disk_pages"] += 5
            return (
                ["ok"],
                {
                    "new_tokens": 4,
                    "cached_tokens": 256,
                    "accepted_draft_tokens": 3,
                    "rejected_draft_tokens": 1,
                    "time_prefill_override": 36.0,
                    "time_queue_wait": 0.002,
                    "time_prefix_lookup": 0.0015,
                    "time_kv_ram_restore": 0.003,
                    "time_kv_ssd_restore": 0.005,
                    "time_gdn_unstash": 0.003,
                    "time_cache_restore": 0.0125,
                    "ram_pages_restored": 15,
                    "ssd_pages_restored": 5,
                    "time_generate": 0.10,
                },
            )

        gen, engine, server, thread = self._make_test_server(script)
        gen.get_cache_stats = lambda: dict(cache_stats)
        engine.mtp = 4
        engine.moe_shadow = MockShadow()
        try:
            port = server.server_port
            st, _ = self._call(
                port,
                "/v1/chat/completions",
                {
                    "model": MODEL_ID,
                    "messages": [{"role": "user", "content": "hello"}],
                    "max_tokens": 8,
                    "stream": False,
                },
            )
            self.assertEqual(st, 200)

            st_tel, tel_raw = self._call(port, "/v1/exl3/telemetry")
            self.assertEqual(st_tel, 200)
            tel = json.loads(tel_raw)

            # 1. Cache hit rates: alloc_prompt=100, alloc_cached=60, alloc_tier=20, alloc_disk=5
            # -> vram=40/100=0.40, ram=15/100=0.15, ssd=5/100=0.05
            self.assertAlmostEqual(tel["cache"]["vram_hit_rate"], 0.40)
            self.assertAlmostEqual(tel["cache"]["ram_hit_rate"], 0.15)
            self.assertAlmostEqual(tel["cache"]["ssd_hit_rate"], 0.05)
            self.assertEqual(tel["cache"]["cached_tokens"], 128)
            self.assertIsNotNone(tel["cache"]["overall_cached_token_rate"])

            # 2. Context restore latency reflects true time_cache_restore (12.5 ms), NOT uncached time_prefill (36,000 ms)
            self.assertEqual(tel["context_restore"]["restore_count"], 1)
            self.assertAlmostEqual(tel["context_restore"]["restore_latency_ms_last"], 12.5)
            self.assertAlmostEqual(tel["context_restore"]["restore_latency_ms_mean"], 12.5)
            self.assertAlmostEqual(tel["context_restore"]["restore_latency_ms_max"], 12.5)
            self.assertAlmostEqual(tel["context_restore"]["queue_wait_ms_mean"], 2.0)
            self.assertAlmostEqual(tel["context_restore"]["prefix_lookup_ms_mean"], 1.5)
            self.assertAlmostEqual(tel["context_restore"]["kv_ram_restore_ms_mean"], 3.0)
            self.assertAlmostEqual(tel["context_restore"]["kv_ssd_restore_ms_mean"], 5.0)
            self.assertAlmostEqual(tel["context_restore"]["gdn_unstash_ms_mean"], 3.0)
            self.assertAlmostEqual(tel["context_restore"]["uncached_prefill_ms_last"], 36000.0)
            self.assertAlmostEqual(tel["context_restore"]["uncached_prefill_ms_mean"], 36000.0)
            self.assertAlmostEqual(tel["context_restore"]["ttft_ms_last"], 36014.5)
            self.assertAlmostEqual(tel["context_restore"]["ttft_ms_mean"], 36014.5)
            self.assertEqual(tel["context_restore"]["ram_restore_count"], 1)
            self.assertEqual(tel["context_restore"]["ssd_restore_count"], 1)

            # 3. MTP acceptance
            self.assertEqual(tel["mtp"]["mtp_depth"], 4)
            self.assertEqual(tel["mtp"]["mtp_accepted_total"], 3)
            self.assertEqual(tel["mtp"]["mtp_rejected_total"], 1)
            self.assertAlmostEqual(tel["mtp"]["mtp_acceptance_rate"], 0.75)

            # 4. MoE predictor
            self.assertTrue(tel["moe_predictor"]["enabled"])
            self.assertTrue(tel["moe_predictor"]["passive_shadow_only"])
            self.assertAlmostEqual(tel["moe_predictor"]["prediction_hit_rate"], 0.75)
            self.assertAlmostEqual(tel["moe_predictor"]["prediction_miss_rate"], 0.25)
            self.assertAlmostEqual(tel["moe_predictor"]["lru_hit_rate"], 0.65)
            self.assertAlmostEqual(tel["moe_predictor"]["pcie_gbps"], 28.5)

            # 5. Predictor overhead
            self.assertAlmostEqual(tel["predictor_overhead"]["enqueue_time_ms_mean"], 0.12)
            self.assertEqual(tel["predictor_overhead"]["dropped_batches"], 2)
            self.assertAlmostEqual(tel["predictor_overhead"]["estimated_ram_mib"], 42.5)

            # 6. SSD writes
            self.assertEqual(tel["ssd_writes"]["shadow_disk_bytes_written"], 2048)
            self.assertEqual(tel["ssd_writes"]["kv_disk_used_bytes"], 4096)
            self.assertGreaterEqual(tel["ssd_writes"]["total_ssd_bytes_written"], 6144)

            # Prometheus /metrics
            st_m, metrics_raw = self._call(port, "/metrics")
            self.assertEqual(st_m, 200)
            self.assertIn("llamacpp:prompt_tokens_total", metrics_raw)
            for key in (
                "exl3:cache_vram_hit_rate 0.400000",
                "exl3:cache_ram_hit_rate 0.150000",
                "exl3:cache_ssd_hit_rate 0.050000",
                "exl3:context_restore_ms_last 12.500",
                "exl3:mtp_acceptance_rate 0.750000",
                "exl3:mtp_accepted_total 3",
                "exl3:mtp_rejected_total 1",
                "exl3:moe_predictor_hit_rate 0.750000",
                "exl3:moe_predictor_miss_rate 0.250000",
                "exl3:moe_predictor_dropped_batches 2",
                "exl3:ssd_bytes_written_total",
            ):
                self.assertIn(key, metrics_raw)
        finally:
            engine.close()
            server.shutdown()
            server.server_close()
            thread.join(timeout=2.0)

    def test_adaptive_draft_rows_scales_with_active_jobs(self):
        import concurrent.futures

        def _make_engine(draft_max_rows=16, adaptive=True, min_batch=1):
            def script(job):
                # 2 tokens for short jobs, 4 for longer jobs so batch size transitions are observable
                n = int(job.max_new_tokens)
                return [f"t{i}" for i in range(n)], {"finish_reason": "stop", "prompt_tokens": 4, "completion_tokens": n}

            gen = FakeGenerator(script, min_batch_to_advance=min_batch, draft_max_rows=draft_max_rows)
            engine = ContinuousBatchEngine(
                generator=gen,
                tokenizer=FakeTokenizer(),
                ctx=4096,
                max_batch_size=4,
                stop_ids=[2],
                mtp=4,
                job_cls=FakeJob,
                sampler_cls=FakeSampler,
                argmax_sampler_cls=FakeArgmaxSampler,
                tensor_fn=lambda ids: LiteralIds(ids),
                free_vram_fn=lambda: 12000,
                adaptive_draft_rows=adaptive,
                draft_max_rows=draft_max_rows,
            )
            return gen, engine

        def _drain(handle):
            while handle.queue.get() is not None:
                pass
            if handle.state.error is not None:
                raise handle.state.error

        # 1 active job -> capped to 8
        gen, engine = _make_engine(draft_max_rows=16, adaptive=True, min_batch=1)
        try:
            _drain(engine.submit([1, 2, 3], max_tokens=2, temperature=0.0))
            self.assertTrue(gen.observed_draft_max_rows)
            self.assertTrue(all(cap == 8 for active, cap in gen.observed_draft_max_rows if active <= 2))
        finally:
            engine.close()

        # 2 active jobs -> capped to 8
        gen, engine = _make_engine(draft_max_rows=16, adaptive=True, min_batch=2)
        try:
            with concurrent.futures.ThreadPoolExecutor(max_workers=2) as pool:
                handles = [engine.submit([1, 2, 3], max_tokens=2, temperature=0.0) for _ in range(2)]
                list(pool.map(_drain, handles))
            two_job_caps = [cap for active, cap in gen.observed_draft_max_rows if active == 2]
            self.assertTrue(two_job_caps)
            self.assertEqual(two_job_caps, [8] * len(two_job_caps))
        finally:
            engine.close()

        # 3 active jobs -> restored to 16, then drops back to 8 when jobs drain to <=2
        gen, engine = _make_engine(draft_max_rows=16, adaptive=True, min_batch=3)
        try:
            with concurrent.futures.ThreadPoolExecutor(max_workers=3) as pool:
                h_short = [engine.submit([1, 2, 3], max_tokens=1, temperature=0.0) for _ in range(2)]
                h_long = engine.submit([1, 2, 3], max_tokens=4, temperature=0.0)
                list(pool.map(_drain, [*h_short, h_long]))
            three_job_caps = [cap for active, cap in gen.observed_draft_max_rows if active == 3]
            one_job_caps = [cap for active, cap in gen.observed_draft_max_rows if active == 1]
            self.assertTrue(three_job_caps)
            self.assertEqual(three_job_caps, [16] * len(three_job_caps))
            self.assertTrue(one_job_caps)
            self.assertEqual(one_job_caps, [8] * len(one_job_caps))
        finally:
            engine.close()

        # 4 active jobs -> restored to 16
        gen, engine = _make_engine(draft_max_rows=16, adaptive=True, min_batch=4)
        try:
            with concurrent.futures.ThreadPoolExecutor(max_workers=4) as pool:
                handles = [engine.submit([1, 2, 3], max_tokens=2, temperature=0.0) for _ in range(4)]
                list(pool.map(_drain, handles))
            four_job_caps = [cap for active, cap in gen.observed_draft_max_rows if active == 4]
            self.assertTrue(four_job_caps)
            self.assertEqual(four_job_caps, [16] * len(four_job_caps))
        finally:
            engine.close()

    def test_adaptive_draft_rows_disable_and_small_ceiling(self):
        import os
        from unittest import mock

        def script(job):
            return ["ok"], {"finish_reason": "stop", "prompt_tokens": 2, "completion_tokens": 1}

        def _run_one(draft_max_rows, adaptive):
            gen = FakeGenerator(script, draft_max_rows=draft_max_rows)
            engine = ContinuousBatchEngine(
                generator=gen,
                tokenizer=FakeTokenizer(),
                ctx=4096,
                max_batch_size=4,
                stop_ids=[2],
                mtp=4,
                job_cls=FakeJob,
                sampler_cls=FakeSampler,
                argmax_sampler_cls=FakeArgmaxSampler,
                tensor_fn=lambda ids: LiteralIds(ids),
                free_vram_fn=lambda: 12000,
                adaptive_draft_rows=adaptive,
                draft_max_rows=draft_max_rows,
            )
            try:
                h = engine.submit([1, 2], max_tokens=1, temperature=0.0)
                while h.queue.get() is not None:
                    pass
                return gen.observed_draft_max_rows
            finally:
                engine.close()

        # Explicitly disabled -> keeps 16 even for 1 job
        self.assertEqual(_run_one(16, False), [(1, 16)])

        # Disabled via EXL3_ADAPTIVE_DRAFT_ROWS=0 -> keeps 16
        with mock.patch.dict(os.environ, {"EXL3_ADAPTIVE_DRAFT_ROWS": "0"}):
            self.assertEqual(_run_one(16, None), [(1, 16)])

        # Enabled via EXL3_ADAPTIVE_DRAFT_ROWS=1 -> caps 16 to 8 for 1 job
        with mock.patch.dict(os.environ, {"EXL3_ADAPTIVE_DRAFT_ROWS": "1"}):
            self.assertEqual(_run_one(16, None), [(1, 8)])

        # Configured ceiling <= 8 (e.g., 8 or 0) -> untouched
        self.assertEqual(_run_one(8, True), [(1, 8)])
        self.assertEqual(_run_one(0, True), [(1, 0)])

class RichFakeTokenizer(FakeTokenizer):
    def __init__(self, pieces=None):
        self._pieces = list(pieces or [])

    def get_id_to_piece_list(self, include_special_tokens=False):
        return list(self._pieces)


class RichFakeSampler:
    def __init__(
        self,
        temperature=0.7,
        top_p=1.0,
        top_k=0,
        min_p=0.0,
        rep_p=1.0,
        pres_p=0.0,
        freq_p=0.0,
        logit_bias=None,
    ):
        self.temperature = temperature
        self.top_p = top_p
        self.top_k = top_k
        self.min_p = min_p
        self.rep_p = rep_p
        self.pres_p = pres_p
        self.freq_p = freq_p
        self.logit_bias = logit_bias


class RichFakeJob:
    def __init__(
        self,
        input_ids,
        max_new_tokens=16,
        sampler=None,
        stop_conditions=None,
        decode_special_tokens=False,
        seed=None,
        filters=None,
        embeddings=None,
        return_probs=False,
        return_top_tokens=0,
    ):
        self.input_ids = input_ids
        self.max_new_tokens = max_new_tokens
        self.sampler = sampler
        self.stop_conditions = stop_conditions
        self.decode_special_tokens = decode_special_tokens
        self.seed = seed
        self.filters = filters
        self.embeddings = embeddings
        self.return_probs = return_probs
        self.return_top_tokens = return_top_tokens


class FakeFilter:
    def __init__(
        self,
        tokenizer,
        trigger_token=None,
        prefix_str=None,
        eos_after_completed=False,
        json_schema=None,
        lark_grammar=None,
    ):
        self.tokenizer = tokenizer
        self.trigger_token = trigger_token
        self.prefix_str = prefix_str
        self.eos_after_completed = eos_after_completed
        self.json_schema = json_schema
        self.lark_grammar = lark_grammar


class RichFakeGenerator(FakeGenerator):
    """FakeGenerator supporting dict-event chunks (text + token_ids + probs)."""

    def iterate(self):
        events = []
        with self._lock:
            if len(self._jobs) < self._min_batch_to_advance:
                return []
            self._min_batch_to_advance = 1
            self.observed_draft_max_rows.append((len(self._jobs), self.draft_max_rows))
            items = list(self._jobs.items())
        for jid, state in items:
            job = state["job"]
            chunks = state["chunks"]
            idx = state["idx"]
            if idx < len(chunks):
                piece = chunks[idx]
                if callable(piece):
                    piece = piece(job)
                state["idx"] += 1
                if isinstance(piece, dict):
                    events.append({"job": job, **piece})
                else:
                    events.append({"job": job, "text": piece})
            if state["idx"] >= len(chunks):
                meta = state["meta"]
                events.append(
                    {
                        "job": job,
                        "eos": True,
                        "eos_reason": meta.get("eos_reason", "stop_token"),
                        "new_tokens": meta.get("new_tokens", len(chunks)),
                        "cached_tokens": meta.get("cached_tokens", 0),
                        "accepted_draft_tokens": meta.get("accepted_draft_tokens", 0),
                        "rejected_draft_tokens": meta.get("rejected_draft_tokens", 0),
                        "time_prefill": meta.get("time_prefill_override", 0.01),
                        "time_generate": 0.02,
                    }
                )
                with self._lock:
                    self._jobs.pop(jid, None)
        return events


class OpenAIParityTests(unittest.TestCase):
    def _make_rich_server(
        self,
        script_fn,
        *,
        tokenizer=None,
        max_batch=4,
        filter_cls=FakeFilter,
        vision_model=None,
        vision_pinned=False,
    ):
        gen = RichFakeGenerator(script_fn)
        engine = ContinuousBatchEngine(
            generator=gen,
            tokenizer=tokenizer or RichFakeTokenizer(),
            ctx=4096,
            max_batch_size=max_batch,
            stop_ids=[2],
            mtp=4,
            job_cls=RichFakeJob,
            sampler_cls=RichFakeSampler,
            argmax_sampler_cls=FakeArgmaxSampler,
            filter_cls=filter_cls,
            vision_model=vision_model,
            vision_pinned=vision_pinned,
            free_vram_fn=lambda: 12000,
        )
        server = make_server(0, engine)
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        return gen, engine, server, thread

    def _call(self, port, path, payload=None, headers=None):
        conn = http.client.HTTPConnection("127.0.0.1", port, timeout=5)
        hdrs = dict(headers or {})
        try:
            if payload is not None:
                hdrs["Content-Type"] = "application/json"
            conn.request(
                "GET" if payload is None else "POST",
                path,
                None if payload is None else json.dumps(payload),
                hdrs,
            )
            res = conn.getresponse()
            return res.status, res.read().decode()
        finally:
            conn.close()

    def _decode_ids_text(self, ids: list[int]) -> str:
        rev = {v: k for k, v in FakeTokenizer.controls.items()}
        out = []
        for tid in ids:
            if tid in rev:
                out.append(rev[tid])
            elif tid >= 10:
                out.append(chr(tid - 10))
        return "".join(out)

    def test_response_format_validation_and_filter_wiring(self):
        seen_jobs: list[RichFakeJob] = []

        def script(job):
            seen_jobs.append(job)
            return ['{"name": "Ada"}'], {"new_tokens": 1}

        _, engine, server, thread = self._make_rich_server(script)
        try:
            port = server.server_port
            # Malformed response_format -> HTTP 400
            bad_formats = [
                "json_object",
                {"type": "xml"},
                {"type": "json_schema"},
                {"type": "json_schema", "json_schema": {"schema": {"type": "object"}}},
                {"type": "json_schema", "json_schema": {"name": "x", "schema": "not_dict"}},
                {"type": "json_schema", "json_schema": {"name": "x", "schema": {"type": "object"}, "strict": "yes"}},
                {"type": "json_schema", "json_schema": {"name": "x", "schema": {"type": "bogus_type"}}},
            ]
            for rf in bad_formats:
                st, _ = self._call(
                    port,
                    "/v1/chat/completions",
                    {"messages": [{"role": "user", "content": "hi"}], "response_format": rf},
                )
                self.assertEqual(st, 400, msg=f"expected 400 for {rf!r}")

            # 1. type="text" -> no filters
            st, _ = self._call(
                port,
                "/v1/chat/completions",
                {"messages": [{"role": "user", "content": "hi"}], "response_format": {"type": "text"}},
            )
            self.assertEqual(st, 200)
            self.assertIsNone(seen_jobs[-1].filters)

            # 2. type="json_object" -> FakeFilter(json_schema={"type": "object"}) & disables thinking
            st, body = self._call(
                port,
                "/v1/chat/completions",
                {
                    "messages": [{"role": "user", "content": "hi"}],
                    "reasoning_effort": "high",
                    "response_format": {"type": "json_object"},
                },
            )
            self.assertEqual(st, 200)
            self.assertEqual(json.loads(body)["choices"][0]["message"]["content"], '{"name": "Ada"}')
            self.assertEqual(len(seen_jobs[-1].filters), 1)
            self.assertEqual(seen_jobs[-1].filters[0].json_schema, {"type": "object"})
            self.assertTrue(seen_jobs[-1].filters[0].eos_after_completed)
            # Prompt suffix ends with <think></think> (tokens [3, 4]) when JSON schema active
            self.assertEqual(seen_jobs[-1].input_ids[-2:], [3, 4])

            # 3. type="json_schema" -> exact schema wired
            schema = {
                "type": "object",
                "properties": {"name": {"type": "string"}},
                "required": ["name"],
                "additionalProperties": False,
            }
            st, _ = self._call(
                port,
                "/v1/chat/completions",
                {
                    "messages": [{"role": "user", "content": "hi"}],
                    "response_format": {
                        "type": "json_schema",
                        "json_schema": {"name": "person", "schema": schema, "strict": True},
                    },
                },
            )
            self.assertEqual(st, 200)
            self.assertEqual(len(seen_jobs[-1].filters), 1)
            self.assertEqual(seen_jobs[-1].filters[0].json_schema, schema)
        finally:
            server.shutdown()
            thread.join()
            server.server_close()
            engine.close()

    def test_logprobs_and_top_logprobs_streaming_and_nonstreaming(self):
        pieces = ["<pad>", "<|im_start|>", "<|im_end|>", "<", "a", "b", "c", "hello", " world"]
        tok = RichFakeTokenizer(pieces=pieces)
        seen_jobs: list[RichFakeJob] = []

        def script(job):
            seen_jobs.append(job)
            # Chunk 1: "<" (id 3, prob 0.5) -> held by QwenStreamParser until next char!
            # Chunk 2: "a" (id 4, prob 0.0 -> clamped to 1e-38)
            # Chunk 3: "hello" (id 7, prob 0.8)
            return (
                [
                    {
                        "text": "<",
                        "token_ids": [[3]],
                        "token_probs": [[0.5]],
                        "top_k_tokens": [[[3, 4, 7]]],
                        "top_k_probs": [[[0.5, 0.3, 0.2]]],
                    },
                    {
                        "text": "a",
                        "token_ids": [[4]],
                        "token_probs": [[0.0]],
                        "top_k_tokens": [[[7, 4, 3]]],
                        "top_k_probs": [[[0.9, 0.0, 0.1]]],
                    },
                    {
                        "text": "hello",
                        "token_ids": [[7]],
                        "token_probs": [[0.8]],
                        "top_k_tokens": [[[7, 8, 4]]],
                        "top_k_probs": [[[0.8, 0.15, 0.05]]],
                    },
                ],
                {"new_tokens": 3},
            )

        _, engine, server, thread = self._make_rich_server(script, tokenizer=tok)
        try:
            port = server.server_port
            # Validation checks -> 400
            for bad_payload in (
                {"messages": [{"role": "user", "content": "hi"}], "logprobs": False, "top_logprobs": 1},
                {"messages": [{"role": "user", "content": "hi"}], "logprobs": True, "top_logprobs": 21},
                {"messages": [{"role": "user", "content": "hi"}], "logprobs": True, "top_logprobs": -1},
                {"messages": [{"role": "user", "content": "hi"}], "logprobs": "yes"},
            ):
                st, _ = self._call(port, "/v1/chat/completions", bad_payload)
                self.assertEqual(st, 400)

            # Non-streaming with logprobs=True, top_logprobs=2
            st, body = self._call(
                port,
                "/v1/chat/completions",
                {
                    "messages": [{"role": "user", "content": "hi"}],
                    "max_tokens": 16,
                    "logprobs": True,
                    "top_logprobs": 2,
                },
            )
            self.assertEqual(st, 200)
            self.assertTrue(seen_jobs[-1].return_probs)
            self.assertEqual(seen_jobs[-1].return_top_tokens, 2)
            resp = json.loads(body)
            choice = resp["choices"][0]
            self.assertEqual(choice["message"]["content"], "<ahello")
            lp_content = choice["logprobs"]["content"]
            self.assertEqual(len(lp_content), 3)
            self.assertEqual([e["token"] for e in lp_content], ["<", "a", "hello"])
            self.assertAlmostEqual(lp_content[0]["logprob"], math.log(0.5))
            self.assertAlmostEqual(lp_content[1]["logprob"], math.log(1e-38))
            self.assertAlmostEqual(lp_content[2]["logprob"], math.log(0.8))
            self.assertEqual(lp_content[2]["bytes"], list(b"hello"))
            self.assertEqual(len(lp_content[0]["top_logprobs"]), 2)
            self.assertEqual(lp_content[0]["top_logprobs"][0]["token"], "<")
            self.assertEqual(lp_content[0]["top_logprobs"][1]["token"], "a")

            # Streaming with logprobs=True, top_logprobs=2 (also verifies buffered "<" carries into "a")
            st_s, sbody = self._call(
                port,
                "/v1/chat/completions",
                {
                    "messages": [{"role": "user", "content": "hi"}],
                    "max_tokens": 16,
                    "stream": True,
                    "logprobs": True,
                    "top_logprobs": 2,
                },
            )
            self.assertEqual(st_s, 200)
            events = [line[6:] for line in sbody.splitlines() if line.startswith("data: ")]
            self.assertEqual(events.pop(), "[DONE]")
            chunks = [json.loads(item)["choices"][0] for item in events]
            streamed_lp = []
            for ch in chunks:
                if ch.get("logprobs") and ch["logprobs"].get("content"):
                    streamed_lp.extend(ch["logprobs"]["content"])
            self.assertEqual([e["token"] for e in streamed_lp], ["<", "a", "hello"])
        finally:
            server.shutdown()
            thread.join()
            server.server_close()
            engine.close()

    def test_sampling_controls_and_n_choices(self):
        seen_jobs: list[RichFakeJob] = []

        def script(job):
            seen_jobs.append(job)
            return [f"choice_seed_{job.seed}"], {"new_tokens": 2}

        _, engine, server, thread = self._make_rich_server(script, max_batch=4)
        try:
            port = server.server_port
            # Validation errors -> 400
            bad_requests = [
                {"messages": [{"role": "user", "content": "hi"}], "top_k": -1},
                {"messages": [{"role": "user", "content": "hi"}], "min_p": 1.2},
                {"messages": [{"role": "user", "content": "hi"}], "repetition_penalty": 0.0},
                {"messages": [{"role": "user", "content": "hi"}], "logit_bias": {"not_an_int": 1}},
                {"messages": [{"role": "user", "content": "hi"}], "logit_bias": {"1": 150}},
                {"messages": [{"role": "user", "content": "hi"}], "seed": True},
                {"messages": [{"role": "user", "content": "hi"}], "n": 0},
                {"messages": [{"role": "user", "content": "hi"}], "n": 5},
                {"messages": [{"role": "user", "content": "hi"}], "n": 2, "stream": True},
            ]
            for bad in bad_requests:
                st, _ = self._call(port, "/v1/chat/completions", bad)
                self.assertEqual(st, 400, msg=f"expected 400 for {bad!r}")

            # 1. All ComboSampler params + seed wired properly
            st, body = self._call(
                port,
                "/v1/chat/completions",
                {
                    "messages": [{"role": "user", "content": "hi"}],
                    "temperature": 0.6,
                    "top_p": 0.9,
                    "top_k": 40,
                    "min_p": 0.05,
                    "repetition_penalty": 1.15,
                    "presence_penalty": 0.3,
                    "frequency_penalty": 0.4,
                    "logit_bias": {"42": -100, "99": 2.5},
                    "seed": 1234,
                },
            )
            self.assertEqual(st, 200)
            job = seen_jobs[-1]
            self.assertEqual(job.seed, 1234)
            self.assertIsInstance(job.sampler, RichFakeSampler)
            self.assertAlmostEqual(job.sampler.temperature, 0.6)
            self.assertAlmostEqual(job.sampler.top_p, 0.9)
            self.assertEqual(job.sampler.top_k, 40)
            self.assertAlmostEqual(job.sampler.min_p, 0.05)
            self.assertAlmostEqual(job.sampler.rep_p, 1.15)
            self.assertAlmostEqual(job.sampler.pres_p, 0.3)
            self.assertAlmostEqual(job.sampler.freq_p, 0.4)
            self.assertEqual(job.sampler.logit_bias, {42: -100.0, 99: 2.5})

            # 2. temperature=0.0 without penalties/bias -> ArgmaxSampler; with penalties/bias -> ComboSampler
            st2, _ = self._call(
                port,
                "/v1/chat/completions",
                {"messages": [{"role": "user", "content": "hi"}], "temperature": 0.0},
            )
            self.assertEqual(st2, 200)
            self.assertIsInstance(seen_jobs[-1].sampler, FakeArgmaxSampler)

            st3, _ = self._call(
                port,
                "/v1/chat/completions",
                {"messages": [{"role": "user", "content": "hi"}], "temperature": 0.0, "presence_penalty": 0.5},
            )
            self.assertEqual(st3, 200)
            self.assertIsInstance(seen_jobs[-1].sampler, RichFakeSampler)
            self.assertAlmostEqual(seen_jobs[-1].sampler.pres_p, 0.5)

            # 3. n=3 multi-choice non-streaming
            st4, body4 = self._call(
                port,
                "/v1/chat/completions",
                {"messages": [{"role": "user", "content": "hi"}], "n": 3, "seed": 100},
            )
            self.assertEqual(st4, 200)
            resp4 = json.loads(body4)
            self.assertEqual([c["index"] for c in resp4["choices"]], [0, 1, 2])
            self.assertEqual(
                [c["message"]["content"] for c in resp4["choices"]],
                ["choice_seed_100", "choice_seed_101", "choice_seed_102"],
            )
            self.assertEqual(resp4["usage"]["completion_tokens"], 6)
        finally:
            server.shutdown()
            thread.join()
            server.server_close()
            engine.close()

    def test_vision_multimodal_security_and_embeddings(self):
        if Image is None:
            self.skipTest("Pillow is required for vision tests")
        buf = io.BytesIO()
        Image.new("RGB", (4, 4), color=(12, 34, 56)).save(buf, format="PNG")
        png_b64 = base64.b64encode(buf.getvalue()).decode("ascii")
        valid_data_uri = f"data:image/png;base64,{png_b64}"

        # 1. Server WITHOUT vision_model: valid image returns 400 explaining --vision-pinned;
        # SSRF URLs (http/https/file) and oversized (>20 MiB) also rejected with 400.
        _, engine_no_vis, server_nv, thread_nv = self._make_rich_server(
            lambda _j: (["ok"], {"new_tokens": 1}),
            vision_model=None,
        )
        try:
            port = server_nv.server_port
            for bad_url in (
                "http://127.0.0.1:8080/secret.png",
                "https://example.com/pic.jpg",
                "file:///etc/passwd",
                "data:text/plain;base64,SGVsbG8=",
                "data:image/png;base64,!!!not_base64!!!",
                "data:image/png;base64," + base64.b64encode(b"not a png").decode("ascii"),
            ):
                st, raw = self._call(
                    port,
                    "/v1/chat/completions",
                    {
                        "messages": [
                            {
                                "role": "user",
                                "content": [
                                    {"type": "text", "text": "describe"},
                                    {"type": "image_url", "image_url": {"url": bad_url}},
                                ],
                            }
                        ]
                    },
                )
                self.assertEqual(st, 400, msg=f"expected 400 for {bad_url!r}")

            # Oversized >20 MiB base64 image rejected with 400
            oversized_uri = "data:image/png;base64," + ("A" * ((21 << 20) * 4 // 3))
            st_big, raw_big = self._call(
                port,
                "/v1/chat/completions",
                {
                    "messages": [
                        {
                            "role": "user",
                            "content": [{"type": "image_url", "image_url": {"url": oversized_uri}}],
                        }
                    ]
                },
            )
            self.assertEqual(st_big, 400)
            self.assertIn("20 MiB", raw_big)

            # Valid data URI when vision_model is None -> 400 mentioning --vision-pinned
            st_nv, raw_nv = self._call(
                port,
                "/v1/chat/completions",
                {
                    "messages": [
                        {
                            "role": "user",
                            "content": [
                                {"type": "text", "text": "describe "},
                                {"type": "image_url", "image_url": {"url": valid_data_uri}},
                            ],
                        }
                    ]
                },
            )
            self.assertEqual(st_nv, 400)
            self.assertIn("--vision-pinned", raw_nv)
        finally:
            server_nv.shutdown()
            thread_nv.join()
            server_nv.server_close()
            engine_no_vis.close()

        # 2. Server WITH FakeVisionModel: decodes PIL image, replaces alias, passes embeddings to Job
        class FakeEmbedding:
            def __init__(self, alias, token_list):
                self.text_alias = alias
                self.token_list = list(token_list)
                self.first_index = token_list[1]

            def token_list_at(self, _pos):
                return list(self.token_list)

        class FakeVisionModel:
            def __init__(self):
                self.calls = []

            def get_image_embeddings(self, tokenizer, img):
                self.calls.append((tokenizer, img.size, img.mode))
                return FakeEmbedding("<$EMB_1000000000$>", [248053, 1000000000, 1000000001, 248054])

        fake_vis = FakeVisionModel()
        seen_jobs: list[RichFakeJob] = []

        def vis_script(job):
            seen_jobs.append(job)
            return ["A blue pixel square."], {"new_tokens": 4}

        _, engine_vis, server_v, thread_v = self._make_rich_server(
            vis_script,
            vision_model=fake_vis,
            vision_pinned=True,
        )
        try:
            st_v, body_v = self._call(
                server_v.server_port,
                "/v1/chat/completions",
                {
                    "messages": [
                        {
                            "role": "user",
                            "content": [
                                {"type": "text", "text": "See: "},
                                {"type": "image_url", "image_url": {"url": valid_data_uri}},
                            ],
                        }
                    ]
                },
            )
            self.assertEqual(st_v, 200)
            self.assertEqual(json.loads(body_v)["choices"][0]["message"]["content"], "A blue pixel square.")
            self.assertEqual(len(fake_vis.calls), 1)
            self.assertEqual(fake_vis.calls[0][1:], ((4, 4), "RGB"))
            job = seen_jobs[-1]
            self.assertEqual(len(job.embeddings), 1)
            self.assertEqual(job.embeddings[0].text_alias, "<$EMB_1000000000$>")
            self.assertIn(1000000000, job.input_ids)
            self.assertIn(1000000001, job.input_ids)
        finally:
            server_v.shutdown()
            thread_v.join()
            server_v.server_close()
            engine_vis.close()

    def test_tool_choice_enforcement_and_validation(self):
        tools = [
            {
                "type": "function",
                "function": {
                    "name": "get_weather",
                    "description": "Get weather",
                    "parameters": {"type": "object", "properties": {"city": {"type": "string"}}},
                },
            }
        ]
        seen_jobs: list[RichFakeJob] = []

        def script(job):
            seen_jobs.append(job)
            if job.filters:
                return ['<tool_call>\n<function=get_weather>\n<parameter=city>\nNYC\n</parameter>\n</function>\n</tool_call>'], {"new_tokens": 3}
            return ["sunny"], {"new_tokens": 1}

        _, engine, server, thread = self._make_rich_server(script)
        try:
            port = server.server_port
            # Invalid tool_choice -> 400
            for bad_tc in (
                "always",
                {"type": "function", "function": {"name": "unknown_tool"}},
                {"type": "other"},
            ):
                st, _ = self._call(
                    port,
                    "/v1/chat/completions",
                    {"messages": [{"role": "user", "content": "weather?"}], "tools": tools, "tool_choice": bad_tc},
                )
                self.assertEqual(st, 400, msg=f"expected 400 for tool_choice={bad_tc!r}")

            # tool_choice="required" without tools -> 400
            st_no_tools, _ = self._call(
                port,
                "/v1/chat/completions",
                {"messages": [{"role": "user", "content": "weather?"}], "tool_choice": "required"},
            )
            self.assertEqual(st_no_tools, 400)

            # 1. tool_choice="none" -> omits <tools> from rendered prompt
            st1, _ = self._call(
                port,
                "/v1/chat/completions",
                {"messages": [{"role": "user", "content": "weather?"}], "tools": tools, "tool_choice": "none"},
            )
            self.assertEqual(st1, 200)
            prompt1 = self._decode_ids_text(seen_jobs[-1].input_ids)
            self.assertNotIn("<tools>", prompt1)

            # 2. tool_choice="auto" -> includes <tools>, no forced directive
            st2, _ = self._call(
                port,
                "/v1/chat/completions",
                {"messages": [{"role": "user", "content": "weather?"}], "tools": tools, "tool_choice": "auto"},
            )
            self.assertEqual(st2, 200)
            prompt2 = self._decode_ids_text(seen_jobs[-1].input_ids)
            self.assertIn("<tools>", prompt2)
            self.assertNotIn("Tool use is required.", prompt2)

            # 3. tool_choice="required" -> includes <tools> and required directive
            st3, _ = self._call(
                port,
                "/v1/chat/completions",
                {"messages": [{"role": "user", "content": "weather?"}], "tools": tools, "tool_choice": "required"},
            )
            self.assertEqual(st3, 200)
            prompt3 = self._decode_ids_text(seen_jobs[-1].input_ids)
            self.assertIn("<tools>", prompt3)
            self.assertIn("Tool use is required.", prompt3)

            # 4. named tool_choice -> directive + FakeFilter triggered on <tool_call> (5)
            st4, body4 = self._call(
                port,
                "/v1/chat/completions",
                {
                    "messages": [{"role": "user", "content": "weather?"}],
                    "tools": tools,
                    "tool_choice": {"type": "function", "function": {"name": "get_weather"}},
                },
            )
            self.assertEqual(st4, 200)
            job4 = seen_jobs[-1]
            prompt4 = self._decode_ids_text(job4.input_ids)
            self.assertIn('call the function "get_weather"', prompt4)
            self.assertEqual(len(job4.filters), 1)
            self.assertEqual(job4.filters[0].trigger_token, 5)
            self.assertIn("<function=get_weather>", job4.filters[0].lark_grammar)
            self.assertFalse(job4.filters[0].eos_after_completed)
            self.assertEqual(json.loads(body4)["choices"][0]["finish_reason"], "tool_calls")
        finally:
            server.shutdown()
            thread.join()
            server.server_close()
            engine.close()

    def test_legacy_completions_endpoint(self):
        pieces = ["<pad>", "<|im_start|>", "<|im_end|>", "foo", "bar", "baz"]
        tok = RichFakeTokenizer(pieces=pieces)
        seen_jobs: list[RichFakeJob] = []

        def script(job):
            seen_jobs.append(job)
            return (
                [
                    {
                        "text": "foo",
                        "token_ids": [[3]],
                        "token_probs": [[0.7]],
                        "top_k_tokens": [[[3, 4]]],
                        "top_k_probs": [[[0.7, 0.3]]],
                    },
                    {
                        "text": "bar",
                        "token_ids": [[4]],
                        "token_probs": [[0.9]],
                        "top_k_tokens": [[[4, 5]]],
                        "top_k_probs": [[[0.9, 0.1]]],
                    },
                ],
                {"new_tokens": 2, "cached_tokens": 1},
            )

        _, engine, server, thread = self._make_rich_server(script, tokenizer=tok)
        try:
            port = server.server_port
            # Validation errors -> 400
            for bad in (
                {"prompt": ""},
                {"prompt": ["a", "b"]},
                {"prompt": "hi", "logprobs": 6},
                {"prompt": "hi", "logprobs": -1},
                {"prompt": "hi", "echo": "yes"},
            ):
                st, _ = self._call(port, "/v1/completions", bad)
                self.assertEqual(st, 400, msg=f"expected 400 for {bad!r}")

            # 1. Non-streaming with single-element list prompt, echo=True, logprobs=2, sampling controls
            st1, body1 = self._call(
                port,
                "/v1/completions",
                {
                    "prompt": ["Once: "],
                    "max_tokens": 16,
                    "temperature": 0.5,
                    "top_p": 0.95,
                    "top_k": 20,
                    "min_p": 0.02,
                    "presence_penalty": 0.2,
                    "frequency_penalty": 0.1,
                    "seed": 77,
                    "echo": True,
                    "logprobs": 2,
                },
            )
            self.assertEqual(st1, 200)
            resp1 = json.loads(body1)
            self.assertEqual(resp1["object"], "text_completion")
            c1 = resp1["choices"][0]
            self.assertEqual(c1["text"], "Once: foobar")
            self.assertEqual(c1["finish_reason"], "stop")
            self.assertEqual(c1["logprobs"]["tokens"], ["foo", "bar"])
            self.assertEqual(c1["logprobs"]["text_offset"], [6, 9])
            self.assertAlmostEqual(c1["logprobs"]["token_logprobs"][0], math.log(0.7))
            self.assertEqual(len(c1["logprobs"]["top_logprobs"]), 2)
            self.assertIn("foo", c1["logprobs"]["top_logprobs"][0])
            self.assertIn("bar", c1["logprobs"]["top_logprobs"][0])
            # Prompt rendered raw (no <|im_start|> chat template token 1)
            self.assertNotIn(1, seen_jobs[-1].input_ids)
            self.assertEqual(seen_jobs[-1].seed, 77)
            self.assertEqual(seen_jobs[-1].sampler.top_k, 20)

            # 2. Streaming with echo=True, logprobs=1, include_usage=True
            st2, sbody2 = self._call(
                port,
                "/v1/completions",
                {
                    "prompt": "Hi ",
                    "max_tokens": 8,
                    "stream": True,
                    "echo": True,
                    "logprobs": 1,
                    "stream_options": {"include_usage": True},
                },
            )
            self.assertEqual(st2, 200)
            events = [line[6:] for line in sbody2.splitlines() if line.startswith("data: ")]
            self.assertEqual(events.pop(), "[DONE]")
            parsed = [json.loads(e) for e in events]
            self.assertEqual(parsed[0]["object"], "text_completion")
            self.assertEqual(parsed[0]["choices"][0]["text"], "Hi ")
            self.assertEqual(parsed[1]["choices"][0]["text"], "foo")
            self.assertEqual(parsed[1]["choices"][0]["logprobs"]["text_offset"], [3])
            self.assertEqual(parsed[2]["choices"][0]["text"], "bar")
            self.assertEqual(parsed[2]["choices"][0]["logprobs"]["text_offset"], [6])
            self.assertEqual(parsed[3]["choices"][0]["finish_reason"], "stop")
            self.assertEqual(parsed[4]["choices"], [])
            self.assertEqual(parsed[4]["usage"]["prompt_tokens_details"]["cached_tokens"], 1)

            # 3. n=2 non-streaming /v1/completions
            st3, body3 = self._call(
                port,
                "/v1/completions",
                {"prompt": "Test", "max_tokens": 8, "n": 2},
            )
            self.assertEqual(st3, 200)
            resp3 = json.loads(body3)
            self.assertEqual([c["index"] for c in resp3["choices"]], [0, 1])
            self.assertEqual([c["text"] for c in resp3["choices"]], ["foobar", "foobar"])

            # Direct legacy_completion_request check
            lreq = legacy_completion_request({"prompt": "abc"})
            self.assertEqual(lreq["prompt"], "abc")
        finally:
            server.shutdown()
            thread.join()
            server.server_close()
            engine.close()

    def test_openwebui_compat_null_params_cors_and_model_lookup(self):
        import http.client

        _, engine, server, thread = self._make_rich_server(
            lambda _job: (["ok"], {"new_tokens": 1})
        )
        try:
            port = server.server_port
            # 1. Loopback CORS OPTIONS preflight from Open WebUI on another localhost port
            conn = http.client.HTTPConnection("127.0.0.1", port, timeout=5)
            conn.request(
                "OPTIONS",
                "/v1/chat/completions",
                headers={
                    "Host": f"127.0.0.1:{port}",
                    "Origin": "http://localhost:3000",
                },
            )
            r_opt = conn.getresponse()
            r_opt.read()
            self.assertEqual(r_opt.status, 204)
            self.assertEqual(r_opt.getheader("Access-Control-Allow-Origin"), "http://localhost:3000")
            conn.close()

            # RFC 6761 *.localhost loopback subdomain CORS & Host header allowed
            conn = http.client.HTTPConnection("127.0.0.1", port, timeout=5)
            conn.request(
                "OPTIONS",
                "/v1/chat/completions",
                headers={
                    "Host": f"openwebui.localhost:{port}",
                    "Origin": "http://openwebui.localhost:3000",
                },
            )
            r_sub = conn.getresponse()
            r_sub.read()
            self.assertEqual(r_sub.status, 204)
            self.assertEqual(r_sub.getheader("Access-Control-Allow-Origin"), "http://openwebui.localhost:3000")
            conn.close()

            # Non-loopback and malformed .localhost origins must be rejected with 403
            for bad_host, bad_origin in (
                (f"127.0.0.1:{port}", "https://evil.example"),
                (f"127.0.0.1:{port}", "http://.localhost:3000"),
                (f"127.0.0.1:{port}", "http://notlocalhost:3000"),
                (f"evil.example:{port}", "http://localhost:3000"),
            ):
                conn = http.client.HTTPConnection("127.0.0.1", port, timeout=5)
                conn.request(
                    "OPTIONS",
                    "/v1/chat/completions",
                    headers={"Host": bad_host, "Origin": bad_origin},
                )
                r_bad = conn.getresponse()
                r_bad.read()
                self.assertEqual(r_bad.status, 403, msg=f"expected 403 for {(bad_host, bad_origin)!r}")
                conn.close()

            # 2. GET /v1/models/<id> and unknown model 404
            st_m, body_m = self._call(
                port,
                f"/v1/models/{MODEL_ID}",
                headers={"Origin": "http://localhost:3000"},
            )
            self.assertEqual(st_m, 200)
            self.assertEqual(json.loads(body_m)["id"], MODEL_ID)
            st_404, _ = self._call(port, "/v1/models/no-such-model")
            self.assertEqual(st_404, 404)

            # 3. Open WebUI style null optional fields + extra metadata fields
            st_ok, body_ok = self._call(
                port,
                "/v1/chat/completions",
                {
                    "model": MODEL_ID,
                    "messages": [{"role": "user", "content": "hi"}],
                    "max_tokens": None,
                    "temperature": None,
                    "top_p": None,
                    "n": None,
                    "stop": [],
                    "user": "openwebui-user-1",
                    "metadata": {"chat_id": "abc"},
                    "parallel_tool_calls": True,
                    "stream": False,
                },
                headers={
                    "Origin": "http://localhost:3000",
                    "Authorization": "Bearer sk-local-openwebui",
                },
            )
            self.assertEqual(st_ok, 200, body_ok)
            self.assertEqual(json.loads(body_ok)["choices"][0]["message"]["content"], "ok")
        finally:
            server.shutdown()
            thread.join()
            server.server_close()
            engine.close()


class AgentSlotHTTPTests(unittest.TestCase):
    def _make_test_server(
        self,
        script_fn,
        *,
        max_batch=4,
        max_agent_slots=None,
        agent_idle_ttl_s=180.0,
        enforce_agent_slots=False,
        agent_clock=None,
    ):
        gen = FakeGenerator(script_fn)
        engine = ContinuousBatchEngine(
            generator=gen,
            tokenizer=FakeTokenizer(),
            ctx=4096,
            max_batch_size=max_batch,
            stop_ids=[2],
            mtp=4,
            job_cls=FakeJob,
            sampler_cls=FakeSampler,
            argmax_sampler_cls=FakeArgmaxSampler,
            free_vram_fn=lambda: 1234,
            max_agent_slots=max_agent_slots,
            agent_idle_ttl_s=agent_idle_ttl_s,
            enforce_agent_slots=enforce_agent_slots,
            agent_clock=agent_clock,
        )
        server = make_server(0, engine, activate=True)
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        return gen, engine, server, thread

    def _call(self, port, path, payload=None, headers=None):
        st, body, _ = self._request(port, "GET" if payload is None else "POST", path, payload, headers)
        return st, body

    def _request(self, port, method, path, payload=None, headers=None):
        conn = http.client.HTTPConnection("127.0.0.1", port, timeout=4)
        hdrs = dict(headers or {})
        body_bytes = None
        try:
            if payload is not None:
                hdrs["Content-Type"] = "application/json"
                body_bytes = json.dumps(payload).encode("utf-8")
                hdrs["Content-Length"] = str(len(body_bytes))
            elif method in ("POST", "PUT"):
                hdrs.setdefault("Content-Length", "0")
            conn.request(method, path, body_bytes, hdrs)
            res = conn.getresponse()
            return res.status, res.read().decode(), dict(res.getheaders())
        finally:
            conn.close()

    def test_agent_slots_reporting_across_warm_pauses(self):
        now = [100.0]
        call_idx = [0]

        def script(_job):
            call_idx[0] += 1
            meta = {"new_tokens": 2, "cached_tokens": 0}
            if call_idx[0] == 2:
                meta = {"new_tokens": 2, "cached_tokens": 12, "ram_pages_restored": 4}
            return ["ok", "!"], meta

        _, engine, server, thread = self._make_test_server(
            script,
            max_batch=4,
            max_agent_slots=12,
            agent_idle_ttl_s=60.0,
            enforce_agent_slots=False,
            agent_clock=lambda: now[0],
        )
        try:
            port = server.server_port
            sys_msg = {"role": "system", "content": "Shared agent instructions"}

            st1, _, h1 = self._request(
                port,
                "POST",
                "/v1/chat/completions",
                {"model": MODEL_ID, "messages": [sys_msg, {"role": "user", "content": "task a"}], "stream": False},
                headers={"X-Agent-Id": "worker-a"},
            )
            self.assertEqual(st1, 200)
            self.assertEqual(h1.get("X-Agent-Id"), "worker-a")

            st2, _, h2 = self._request(
                port,
                "POST",
                "/v1/chat/completions",
                {"model": MODEL_ID, "messages": [sys_msg, {"role": "user", "content": "task b"}], "stream": False},
                headers={"X-Agent-Id": "worker-b"},
            )
            self.assertEqual(st2, 200)
            self.assertEqual(h2.get("X-Agent-Id"), "worker-b")

            st3, _, h3 = self._request(
                port,
                "POST",
                "/v1/chat/completions",
                {"model": MODEL_ID, "messages": [sys_msg, {"role": "user", "content": "task c"}], "stream": False},
            )
            self.assertEqual(st3, 200)
            self.assertTrue((h3.get("X-Agent-Id") or "").startswith("auto-"))

            # All requests finished: GPU slots_processing is 0, yet 3/12 agent slots remain warm & occupied!
            st_h, body_h = self._call(port, "/health")
            self.assertEqual(st_h, 200)
            health = json.loads(body_h)
            self.assertEqual(health["slots_processing"], 0)
            self.assertEqual(health["slots_idle"], 4)
            self.assertEqual(health["agent_slots_total"], 12)
            self.assertEqual(health["agent_slots_occupied"], 3)
            self.assertEqual(health["agent_slots_processing"], 0)
            self.assertEqual(health["agent_slots_warm"], 3)
            self.assertEqual(health["agent_slots_available"], 9)
            self.assertEqual(health["agent_slots"]["occupied"], 3)
            self.assertFalse(health["agent_slots"]["is_full"])

            st_p, body_p = self._call(port, "/props")
            self.assertEqual(st_p, 200)
            props = json.loads(body_p)
            self.assertEqual(props["total_slots"], 4)
            self.assertEqual(props["max_agent_slots"], 12)
            self.assertEqual(props["agent_idle_ttl_s"], 60.0)
            self.assertFalse(props["enforce_agent_slots"])

            st_a, body_a = self._call(port, "/v1/agents")
            self.assertEqual(st_a, 200)
            agents_snap = json.loads(body_a)
            self.assertEqual(agents_snap["agent_slots"]["occupied"], 3)
            by_id = {a["agent_id"]: a for a in agents_snap["agents"]}
            self.assertEqual(by_id["worker-b"]["cache_tier"], "ram")
            self.assertEqual(by_id["worker-b"]["ram_restores"], 1)
            self.assertEqual(by_id["worker-b"]["state"], "warm")

            st_t, body_t = self._call(port, "/v1/exl3/telemetry")
            self.assertEqual(st_t, 200)
            tel = json.loads(body_t)
            self.assertEqual(tel["agent_slots"]["occupied"], 3)
            self.assertEqual(tel["agent_slots"]["warm"], 3)

            st_m, body_m = self._call(port, "/metrics")
            self.assertEqual(st_m, 200)
            self.assertIn("exl3:agent_slots_total 12", body_m)
            self.assertIn("exl3:agent_slots_occupied 3", body_m)
            self.assertIn("exl3:agent_slots_warm 3", body_m)
            self.assertIn("exl3:agent_slots_available 9", body_m)

            # Advance past idle TTL -> all warm agents expire cleanly
            now[0] += 61.0
            _, body_h2 = self._call(port, "/health")
            health2 = json.loads(body_h2)
            self.assertEqual(health2["agent_slots_occupied"], 0)
            self.assertEqual(health2["agent_slots_available"], 12)
        finally:
            server.shutdown()
            thread.join()
            server.server_close()
            engine.close()

    def test_agent_slots_implicit_prefix_lineage_and_streaming_header(self):
        _, engine, server, thread = self._make_test_server(
            lambda _job: (["done"], {"new_tokens": 1}),
            max_batch=4,
            max_agent_slots=12,
        )
        try:
            port = server.server_port
            sys_msg = {"role": "system", "content": "You are a coding subagent."}
            m1_t1 = [sys_msg, {"role": "user", "content": "Inspect server.py"}]
            m2_t1 = [sys_msg, {"role": "user", "content": "Inspect cli.py"}]

            st1, _, h1 = self._request(
                port,
                "POST",
                "/v1/chat/completions",
                {"model": MODEL_ID, "messages": m1_t1, "stream": False},
            )
            self.assertEqual(st1, 200)
            aid1 = h1.get("X-Agent-Id")
            self.assertTrue(aid1 and aid1.startswith("auto-"))

            st2, _, h2 = self._request(
                port,
                "POST",
                "/v1/chat/completions",
                {"model": MODEL_ID, "messages": m2_t1, "stream": True},
            )
            self.assertEqual(st2, 200)
            aid2 = h2.get("X-Agent-Id")
            self.assertTrue(aid2 and aid2.startswith("auto-"))
            self.assertNotEqual(aid1, aid2)

            # Turn 2 of subagent 1 appends assistant + tool result -> reuses aid1
            m1_t2 = m1_t1 + [
                {"role": "assistant", "content": "reading"},
                {"role": "tool", "content": "file contents"},
            ]
            st3, _, h3 = self._request(
                port,
                "POST",
                "/v1/chat/completions",
                {"model": MODEL_ID, "messages": m1_t2, "stream": False},
            )
            self.assertEqual(st3, 200)
            self.assertEqual(h3.get("X-Agent-Id"), aid1)

            _, body_a = self._call(port, "/v1/agents")
            snap = json.loads(body_a)
            self.assertEqual(snap["agent_slots"]["occupied"], 2)
            by_id = {a["agent_id"]: a for a in snap["agents"]}
            self.assertEqual(by_id[aid1]["turns"], 2)
            self.assertEqual(by_id[aid2]["turns"], 1)
        finally:
            server.shutdown()
            thread.join()
            server.server_close()
            engine.close()

    def test_agent_slots_explicit_lease_acquire_release_and_header(self):
        _, engine, server, thread = self._make_test_server(
            lambda _job: (["ok"], {"new_tokens": 1}),
            max_batch=4,
            max_agent_slots=12,
        )
        try:
            port = server.server_port
            # Acquire explicit lease with custom ID
            st_acq, body_acq, hdr_acq = self._request(
                port,
                "POST",
                "/v1/agents",
                {"agent_id": "subagent-7", "ttl_s": 300, "metadata": {"role": "scout"}},
            )
            self.assertEqual(st_acq, 200, body_acq)
            acq = json.loads(body_acq)
            self.assertTrue(acq["created"])
            self.assertEqual(acq["agent_id"], "subagent-7")
            self.assertEqual(hdr_acq.get("X-Agent-Id"), "subagent-7")
            self.assertEqual(acq["agent_slots"]["occupied"], 1)

            # Acquire with empty body generates an agent ID
            st_auto, body_auto, _ = self._request(port, "POST", "/v1/agents")
            self.assertEqual(st_auto, 200, body_auto)
            auto_id = json.loads(body_auto)["agent_id"]
            self.assertTrue(auto_id.startswith("agent-"))

            # Delete both leases
            st_del, body_del, _ = self._request(port, "DELETE", "/v1/agents/subagent-7")
            self.assertEqual(st_del, 200, body_del)
            self.assertTrue(json.loads(body_del)["released"])
            self.assertFalse(json.loads(body_del)["deferred"])

            # Deleting again returns 404
            st_del2, _, _ = self._request(port, "DELETE", "/v1/agents/subagent-7")
            self.assertEqual(st_del2, 404)

            st_del3, _, _ = self._request(port, "DELETE", f"/v1/agents/{auto_id}")
            self.assertEqual(st_del3, 200)

            # X-Agent-Release: true releases immediately upon turn completion
            st_rel, _, _ = self._request(
                port,
                "POST",
                "/v1/chat/completions",
                {"model": MODEL_ID, "messages": [{"role": "user", "content": "final turn"}], "stream": False},
                headers={"X-Agent-Id": "oneshot", "X-Agent-Release": "true"},
            )
            self.assertEqual(st_rel, 200)
            _, body_h = self._call(port, "/health")
            self.assertEqual(json.loads(body_h)["agent_slots_occupied"], 0)
        finally:
            server.shutdown()
            thread.join()
            server.server_close()
            engine.close()

    def test_agent_slots_enforced_429_allows_existing_warm_agents(self):
        _, engine, server, thread = self._make_test_server(
            lambda _job: (["ok"], {"new_tokens": 1}),
            max_batch=4,
            max_agent_slots=2,
            agent_idle_ttl_s=60.0,
            enforce_agent_slots=True,
        )
        try:
            port = server.server_port
            sys_msg = {"role": "system", "content": "Shared sys"}
            imp_t1 = [sys_msg, {"role": "user", "content": "Implicit agent"}]

            # Fill both agent slots and let them finish (both warm, 0 processing)
            st1, _, _ = self._request(
                port,
                "POST",
                "/v1/chat/completions",
                {"model": MODEL_ID, "messages": [sys_msg, {"role": "user", "content": "Explicit"}], "stream": False},
                headers={"X-Agent-Id": "exp-1"},
            )
            self.assertEqual(st1, 200)

            st2, _, h2 = self._request(
                port,
                "POST",
                "/v1/chat/completions",
                {"model": MODEL_ID, "messages": imp_t1, "stream": False},
            )
            self.assertEqual(st2, 200)
            imp_id = h2.get("X-Agent-Id")

            # New 3rd agent is rejected with 429 + Retry-After
            st3, body3, h3 = self._request(
                port,
                "POST",
                "/v1/chat/completions",
                {"model": MODEL_ID, "messages": [sys_msg, {"role": "user", "content": "Brand new"}], "stream": False},
                headers={"X-Agent-Id": "exp-new"},
            )
            self.assertEqual(st3, 429, body3)
            self.assertIn("Retry-After", h3)
            err = json.loads(body3)["error"]
            self.assertEqual(err["code"], "agent_slots_full")
            self.assertEqual(err["agent_slots"]["occupied"], 2)

            # POST /v1/agents also returns 429 when full
            st_acq, body_acq, _ = self._request(port, "POST", "/v1/agents", {"agent_id": "exp-new-2"})
            self.assertEqual(st_acq, 429, body_acq)

            # Existing explicit agent can still continue
            st_cont1, _, _ = self._request(
                port,
                "POST",
                "/v1/chat/completions",
                {"model": MODEL_ID, "messages": [sys_msg, {"role": "user", "content": "Turn 2"}], "stream": False},
                headers={"X-Agent-Id": "exp-1"},
            )
            self.assertEqual(st_cont1, 200)

            # Existing warm implicit agent can still continue via prefix lineage
            imp_t2 = imp_t1 + [{"role": "assistant", "content": "ok"}, {"role": "user", "content": "next"}]
            st_cont2, _, h_cont2 = self._request(
                port,
                "POST",
                "/v1/chat/completions",
                {"model": MODEL_ID, "messages": imp_t2, "stream": False},
            )
            self.assertEqual(st_cont2, 200)
            self.assertEqual(h_cont2.get("X-Agent-Id"), imp_id)
        finally:
            server.shutdown()
            thread.join()
            server.server_close()
            engine.close()

    def test_agent_slots_report_only_oversubscription_and_submit_error_cleanup(self):
        _, engine, server, thread = self._make_test_server(
            lambda _job: (["ok"], {"new_tokens": 1}),
            max_batch=4,
            max_agent_slots=2,
            enforce_agent_slots=False,
        )
        try:
            port = server.server_port
            for i in range(3):
                st, _, _ = self._request(
                    port,
                    "POST",
                    "/v1/chat/completions",
                    {"model": MODEL_ID, "messages": [{"role": "user", "content": f"hello {i}"}], "stream": False},
                    headers={"X-Agent-Id": f"over-{i}"},
                )
                self.assertEqual(st, 200)

            _, body_h = self._call(port, "/health")
            health = json.loads(body_h)
            self.assertEqual(health["agent_slots"]["total"], 2)
            self.assertEqual(health["agent_slots"]["occupied"], 3)
            self.assertEqual(health["agent_slots"]["available"], 0)
            self.assertEqual(health["agent_slots"]["oversubscribed"], 1)
            self.assertTrue(health["agent_slots"]["is_full"])

            # Overflow max_tokens triggers 400 before submit succeeds; must NOT leak in_flight processing count
            st_err, _, _ = self._request(
                port,
                "POST",
                "/v1/chat/completions",
                {
                    "model": MODEL_ID,
                    "messages": [{"role": "user", "content": "overflow"}],
                    "max_tokens": 5000,
                    "stream": False,
                },
                headers={"X-Agent-Id": "over-0"},
            )
            self.assertEqual(st_err, 400)
            _, body_h2 = self._call(port, "/health")
            health2 = json.loads(body_h2)
            self.assertEqual(health2["agent_slots"]["processing"], 0)
            self.assertEqual(health2["agent_slots"]["occupied"], 3)
        finally:
            server.shutdown()
            thread.join()
            server.server_close()
            engine.close()


class _ControlledStepGenerator:
    """Deterministic step-gated generator for testing admission scheduling."""

    def __init__(self, prefill_steps_by_job_len: dict[int, int] | None = None):
        self.prefill_steps_by_job_len = prefill_steps_by_job_len or {}
        self.lock = threading.Lock()
        self.jobs: list[dict] = []
        self.enqueued_order: list[int] = []
        self.max_concurrent_prefills_seen = 0
        self.step_gate = threading.Event()
        self.step_gate.set()

    def enqueue(self, job):
        with self.lock:
            plen = len(job.input_ids)
            psteps = self.prefill_steps_by_job_len.get(plen, 0)
            self.jobs.append({"job": job, "plen": plen, "psteps_left": psteps, "decode_left": 2})
            self.enqueued_order.append(plen)
            active_prefills = sum(1 for j in self.jobs if j["psteps_left"] > 0)
            if active_prefills > self.max_concurrent_prefills_seen:
                self.max_concurrent_prefills_seen = active_prefills

    def cancel(self, job):
        with self.lock:
            self.jobs = [j for j in self.jobs if j["job"] is not job]

    def num_remaining_jobs(self):
        with self.lock:
            return len(self.jobs)

    def iterate(self):
        self.step_gate.wait(timeout=2.0)
        time.sleep(0.005)
        events = []
        with self.lock:
            done_ids = set()
            for entry in list(self.jobs):
                job = entry["job"]
                if entry["psteps_left"] > 0:
                    entry["psteps_left"] -= 1
                    events.append(
                        {
                            "job": job,
                            "stage": "prefill",
                            "prefill_tokens": entry["plen"] - entry["psteps_left"] * 10,
                            "eos": False,
                        }
                    )
                else:
                    entry["decode_left"] -= 1
                    is_eos = entry["decode_left"] <= 0
                    events.append(
                        {
                            "job": job,
                            "stage": "streaming",
                            "text": "ok",
                            "eos": is_eos,
                            "new_tokens": 2 - entry["decode_left"],
                            "cached_tokens": 0,
                        }
                    )
                    if is_eos:
                        done_ids.add(id(job))
            self.jobs = [j for j in self.jobs if id(j["job"]) not in done_ids]
        return events


class SchedulerAdmissionTests(unittest.TestCase):
    def test_heavy_prefill_cap_and_warm_bypass(self):
        """Only 1 heavy cold prefill runs at a time while warm agents bypass immediately."""
        gen = _ControlledStepGenerator(prefill_steps_by_job_len={200: 12, 210: 12, 205: 0})
        engine = ContinuousBatchEngine(
            generator=gen,
            tokenizer=FakeTokenizer(),
            ctx=4096,
            max_batch_size=4,
            stop_ids=[2],
            mtp=0,
            job_cls=FakeJob,
            sampler_cls=FakeSampler,
            argmax_sampler_cls=FakeArgmaxSampler,
            free_vram_fn=lambda: 1234,
            max_agent_slots=12,
            max_concurrent_prefills=1,
            heavy_prefill_tokens=100,
        )
        try:
            # Pre-seed warm agent 'warm-a' with 200 context tokens so a 205-token prompt has est_uncached=5 (<100)
            aid_warm = engine.agent_slots.begin_request(explicit_id="warm-a")
            engine.agent_slots.finish_request(aid_warm, prompt_tokens=190, decoded_tokens=10)

            gen.step_gate.clear()
            aid_c1 = engine.agent_slots.begin_request(explicit_id="cold-1")
            h_c1 = engine.submit([1] * 200, max_tokens=2, agent_id=aid_c1)
            time.sleep(0.02)

            aid_c2 = engine.agent_slots.begin_request(explicit_id="cold-2")
            h_c2 = engine.submit([1] * 210, max_tokens=2, agent_id=aid_c2)
            time.sleep(0.02)

            # cold-2 waits in queue because max_concurrent_prefills=1 and cold-1 is still prefilling
            self.assertEqual(engine.slots_processing, 1)
            self.assertEqual(engine.queued_requests, 1)
            self.assertEqual(engine.active_heavy_prefills, 1)

            # Warm agent arrives (est_uncached = 5 < 100) -> bypasses cold-2 into a reserved GPU slot!
            aid_w2 = engine.agent_slots.begin_request(explicit_id="warm-a")
            h_warm = engine.submit([1] * 205, max_tokens=2, agent_id=aid_w2)
            gen.step_gate.set()

            for h in (h_c1, h_c2, h_warm):
                while h.queue.get() is not None:
                    pass
                self.assertIsNone(h.state.error)

            self.assertEqual(gen.enqueued_order, [200, 205, 210])
            self.assertEqual(gen.max_concurrent_prefills_seen, 1)
            sched = engine.scheduler_telemetry()
            self.assertGreaterEqual(sched["warm_bypasses_total"], 1)
            self.assertEqual(sched["warm_admissions_total"], 1)
            self.assertEqual(sched["heavy_admissions_total"], 2)
        finally:
            gen.step_gate.set()
            engine.close()

    def test_cancel_while_queued_releases_agent_slot(self):
        """Cancelling a heavy prefill waiting in the scheduler queue cleans up agent in_flight."""
        gen = _ControlledStepGenerator(prefill_steps_by_job_len={200: 10, 210: 10})
        engine = ContinuousBatchEngine(
            generator=gen,
            tokenizer=FakeTokenizer(),
            ctx=4096,
            max_batch_size=4,
            stop_ids=[2],
            mtp=0,
            job_cls=FakeJob,
            sampler_cls=FakeSampler,
            argmax_sampler_cls=FakeArgmaxSampler,
            free_vram_fn=lambda: 1234,
            max_agent_slots=12,
            max_concurrent_prefills=1,
            heavy_prefill_tokens=100,
        )
        try:
            gen.step_gate.clear()
            aid1 = engine.agent_slots.begin_request(explicit_id="c1")
            h1 = engine.submit([1] * 200, max_tokens=2, agent_id=aid1)
            time.sleep(0.02)

            aid2 = engine.agent_slots.begin_request(explicit_id="c2")
            h2 = engine.submit([1] * 210, max_tokens=2, agent_id=aid2)
            time.sleep(0.02)
            self.assertEqual(engine.queued_requests, 1)

            engine.cancel(h2)
            gen.step_gate.set()

            while h1.queue.get() is not None:
                pass
            while h2.queue.get() is not None:
                pass

            self.assertEqual(gen.enqueued_order, [200])
            summary = engine.agent_slots_summary()
            self.assertEqual(summary["processing"], 0)
            self.assertEqual(summary["warm"], 2)
        finally:
            gen.step_gate.set()
            engine.close()

    def test_shared_prefix_promotion_admits_concurrently_with_gdn_checkpoint(self):
        """Queued agents sharing a cached prefix + GDN checkpoint flip to warm and admit concurrently."""
        from types import SimpleNamespace

        class _PrefixPageTable:
            def __init__(self):
                self.referenced_pages = {}
                self.unreferenced_pages = {}
                self.cpu_tier = set()

        class _FakeRecurrentCache:
            def __init__(self):
                self._hashes = set()

            def add(self, h: bytes) -> None:
                self._hashes.add(h)

            def has(self, h: bytes) -> bool:
                return h in self._hashes

        class _PrefixJob(FakeJob):
            def __init__(self, input_ids, **kwargs):
                super().__init__(input_ids, **kwargs)
                # Each token encodes its page hash bytes directly for deterministic test wiring
                num_pages = max(0, (len(input_ids) - 1) // 256)
                page_hashes = [
                    f"p:{input_ids[i * 256]}:{input_ids[i * 256 + 1]}".encode("ascii")
                    for i in range(num_pages)
                ]
                self.sequences = [SimpleNamespace(page_hashes=page_hashes)]

        page_size = 256
        shared_pages = 60  # 15,360 tokens
        suffix_pages = 4   # 1,024 tokens
        shared_prefix = [tok for p in range(shared_pages) for tok in ([0, p] + [7] * (page_size - 2))]
        prompt_a0 = shared_prefix + [tok for p in range(suffix_pages) for tok in ([10, p] + [7] * (page_size - 2))]
        prompt_a1 = shared_prefix + [tok for p in range(suffix_pages) for tok in ([20, p] + [7] * (page_size - 2))]
        prompt_a2 = shared_prefix + [tok for p in range(suffix_pages) for tok in ([30, p] + [7] * (page_size - 2))]
        shared_hashes = [f"p:0:{p}".encode("ascii") for p in range(shared_pages)]

        gen = _ControlledStepGenerator(prefill_steps_by_job_len={len(prompt_a0): 20, len(prompt_a1): 2, len(prompt_a2): 2})
        gen.pagetable = _PrefixPageTable()
        gen.recurrent_cache = _FakeRecurrentCache()

        engine = ContinuousBatchEngine(
            generator=gen,
            tokenizer=FakeTokenizer(),
            ctx=65536,
            max_batch_size=4,
            stop_ids=[2],
            mtp=0,
            job_cls=_PrefixJob,
            sampler_cls=FakeSampler,
            argmax_sampler_cls=FakeArgmaxSampler,
            free_vram_fn=lambda: 1234,
            max_agent_slots=12,
            max_concurrent_prefills=1,
            heavy_prefill_tokens=4096,
        )
        try:
            gen.step_gate.clear()
            aid0 = engine.agent_slots.begin_request(explicit_id="agent-0")
            h0 = engine.submit(prompt_a0, max_tokens=2, agent_id=aid0)
            time.sleep(0.03)

            # Agent 1 and Agent 2 arrive while prefix is NOT yet cached -> queued as heavy
            aid1 = engine.agent_slots.begin_request(explicit_id="agent-1")
            h1 = engine.submit(prompt_a1, max_tokens=2, agent_id=aid1)
            aid2 = engine.agent_slots.begin_request(explicit_id="agent-2")
            h2 = engine.submit(prompt_a2, max_tokens=2, agent_id=aid2)
            time.sleep(0.03)

            self.assertTrue(h0.is_heavy_prefill)
            self.assertTrue(h1.is_heavy_prefill)
            self.assertTrue(h2.is_heavy_prefill)
            self.assertEqual(engine.slots_processing, 1)
            self.assertEqual(engine.queued_requests, 2)
            self.assertEqual(engine.active_heavy_prefills, 1)
            self.assertEqual(engine.scheduler_telemetry()["queued_heavy_prefills"], 2)

            # Simulate Agent 0 caching the 60 shared prefix pages (VRAM + RAM tier) + GDN checkpoint at page 59
            for idx, ph in enumerate(shared_hashes):
                if idx < 40:
                    gen.pagetable.referenced_pages[ph] = SimpleNamespace(kv_position=256)
                else:
                    gen.pagetable.cpu_tier.add(ph)
            gen.recurrent_cache.add(shared_hashes[-1])

            # Advance one generator step while Agent 0 is still actively prefilling its suffix
            gen.step_gate.set()
            deadline = time.monotonic() + 2.0
            while engine.scheduler_telemetry()["shared_prefix_promotions_total"] < 2 and time.monotonic() < deadline:
                time.sleep(0.005)

            sched = engine.scheduler_telemetry()
            self.assertEqual(sched["shared_prefix_promotions_total"], 2)
            self.assertFalse(h1.is_heavy_prefill)
            self.assertFalse(h2.is_heavy_prefill)
            self.assertEqual(h1.estimated_uncached_tokens, suffix_pages * page_size)
            self.assertEqual(h2.estimated_uncached_tokens, suffix_pages * page_size)

            # Also exposed in /v1/exl3/telemetry under scheduler
            tel = engine.exl3_telemetry()
            self.assertEqual(tel["scheduler"]["shared_prefix_promotions_total"], 2)

            for h in (h0, h1, h2):
                while h.queue.get() is not None:
                    pass
                self.assertIsNone(h.state.error)

            # Agent 0 started alone; Agents 1 & 2 ran concurrently with Agent 0 (max concurrent prefills == 3)
            self.assertEqual(gen.max_concurrent_prefills_seen, 3)
            self.assertEqual(sched["warm_admissions_total"], 2)
            self.assertEqual(sched["heavy_admissions_total"], 1)
        finally:
            gen.step_gate.set()
            engine.close()

    def test_shared_prefix_kv_only_without_gdn_checkpoint_not_promoted(self):
        """Hybrid model with recurrent_cache must NOT promote KV-only prefix hits without a GDN checkpoint."""
        from types import SimpleNamespace

        class _PrefixPageTable:
            def __init__(self):
                self.referenced_pages = {}
                self.unreferenced_pages = {}
                self.cpu_tier = None

        class _EmptyRecurrentCache:
            def has(self, _h: bytes) -> bool:
                return False

        class _PrefixJob(FakeJob):
            def __init__(self, input_ids, **kwargs):
                super().__init__(input_ids, **kwargs)
                num_pages = max(0, (len(input_ids) - 1) // 256)
                page_hashes = [
                    f"p:{input_ids[i * 256]}:{input_ids[i * 256 + 1]}".encode("ascii")
                    for i in range(num_pages)
                ]
                self.sequences = [SimpleNamespace(page_hashes=page_hashes)]

        page_size = 256
        shared_pages = 60
        suffix_pages = 4
        shared_prefix = [tok for p in range(shared_pages) for tok in ([0, p] + [7] * (page_size - 2))]
        prompt_a0 = shared_prefix + [tok for p in range(suffix_pages) for tok in ([10, p] + [7] * (page_size - 2))]
        prompt_a1 = shared_prefix + [tok for p in range(suffix_pages) for tok in ([20, p] + [7] * (page_size - 2))]
        shared_hashes = [f"p:0:{p}".encode("ascii") for p in range(shared_pages)]

        gen = _ControlledStepGenerator(prefill_steps_by_job_len={len(prompt_a0): 12, len(prompt_a1): 12})
        gen.pagetable = _PrefixPageTable()
        gen.recurrent_cache = _EmptyRecurrentCache()
        # Populate KV pages ONLY — no GDN checkpoint in recurrent_cache!
        for ph in shared_hashes:
            gen.pagetable.referenced_pages[ph] = SimpleNamespace(kv_position=256)

        engine = ContinuousBatchEngine(
            generator=gen,
            tokenizer=FakeTokenizer(),
            ctx=65536,
            max_batch_size=4,
            stop_ids=[2],
            mtp=0,
            job_cls=_PrefixJob,
            sampler_cls=FakeSampler,
            argmax_sampler_cls=FakeArgmaxSampler,
            free_vram_fn=lambda: 1234,
            max_agent_slots=12,
            max_concurrent_prefills=1,
            heavy_prefill_tokens=4096,
        )
        try:
            gen.step_gate.clear()
            aid0 = engine.agent_slots.begin_request(explicit_id="kvonly-0")
            h0 = engine.submit(prompt_a0, max_tokens=2, agent_id=aid0)
            time.sleep(0.02)

            aid1 = engine.agent_slots.begin_request(explicit_id="kvonly-1")
            h1 = engine.submit(prompt_a1, max_tokens=2, agent_id=aid1)
            time.sleep(0.02)

            # Without a GDN checkpoint, estimated cached prefix must be 0 -> serialized behind Agent 0
            self.assertEqual(engine._estimate_cached_prefix_tokens(h1.job), 0)
            self.assertTrue(h1.is_heavy_prefill)
            self.assertEqual(engine.slots_processing, 1)
            self.assertEqual(engine.queued_requests, 1)
            self.assertEqual(engine.scheduler_telemetry()["shared_prefix_promotions_total"], 0)

            gen.step_gate.set()
            for h in (h0, h1):
                while h.queue.get() is not None:
                    pass
                self.assertIsNone(h.state.error)

            # Strictly serialized: max_concurrent_prefills_seen stays 1
            self.assertEqual(gen.max_concurrent_prefills_seen, 1)
            sched = engine.scheduler_telemetry()
            self.assertEqual(sched["shared_prefix_promotions_total"], 0)
            self.assertEqual(sched["heavy_admissions_total"], 2)
        finally:
            gen.step_gate.set()
            engine.close()

    def test_estimate_cached_prefix_tokens_edge_cases(self):
        """Verify pure-attention KV hit, partial GDN checkpoint, partial page stop, and max_cached_pages."""
        from types import SimpleNamespace

        class _PageTable:
            def __init__(self):
                self.referenced_pages = {}
                self.unreferenced_pages = {}
                self.cpu_tier = set()

        gen = FakeGenerator(lambda _job: (["ok"], {"new_tokens": 1}))
        gen.pagetable = _PageTable()
        gen.recurrent_cache = None  # pure attention

        engine = ContinuousBatchEngine(
            generator=gen,
            tokenizer=FakeTokenizer(),
            ctx=65536,
            max_batch_size=4,
            stop_ids=[2],
            mtp=0,
            job_cls=FakeJob,
            sampler_cls=FakeSampler,
            argmax_sampler_cls=FakeArgmaxSampler,
            free_vram_fn=lambda: 1234,
        )
        try:
            hashes = [f"h{i}".encode("ascii") for i in range(10)]
            for i in range(4):
                gen.pagetable.referenced_pages[hashes[i]] = SimpleNamespace(kv_position=256)
            for i in range(4, 6):
                gen.pagetable.unreferenced_pages[hashes[i]] = SimpleNamespace(kv_position=256)
            gen.pagetable.cpu_tier.add(hashes[6])
            # Page 7 is partial (kv_position=128 < 256) -> contiguous hit must stop at 7 pages
            gen.pagetable.referenced_pages[hashes[7]] = SimpleNamespace(kv_position=128)
            gen.pagetable.referenced_pages[hashes[8]] = SimpleNamespace(kv_position=256)

            job = SimpleNamespace(sequences=[SimpleNamespace(page_hashes=hashes)])
            self.assertEqual(engine._estimate_cached_prefix_tokens(job), 7 * 256)

            # max_cached_pages caps inspection
            job_capped = SimpleNamespace(sequences=[SimpleNamespace(page_hashes=hashes, max_cached_pages=5)])
            self.assertEqual(engine._estimate_cached_prefix_tokens(job_capped), 5 * 256)

            # Hybrid recurrent_cache with checkpoint only at page 2 (3rd page) -> 3 * 256
            gen.recurrent_cache = {hashes[2]: True}
            self.assertEqual(engine._estimate_cached_prefix_tokens(job), 3 * 256)

            # Missing/mocked pagetable degrades safely to 0
            gen.pagetable = None
            self.assertEqual(engine._estimate_cached_prefix_tokens(job), 0)
        finally:
            engine.close()


class ValidateModelTests(unittest.TestCase):
    def _populate_valid_model(self, root: Path) -> None:
        (root / "config.json").write_text(
            json.dumps({"architectures": ["Qwen4MoeForConditionalGeneration"], "quantization_config": {"quant_method": "exl3"}}),
            encoding="utf-8",
        )
        (root / "tokenizer.json").write_text("{}", encoding="utf-8")
        (root / "tokenizer_config.json").write_text("{}", encoding="utf-8")
        (root / "model.safetensors.index.json").write_text(
            json.dumps({"weight_map": {"w1": "model-00001-of-00002.safetensors", "w2": "model-00002-of-00002.safetensors"}}),
            encoding="utf-8",
        )
        (root / "model-00001-of-00002.safetensors").write_bytes(b"shard1")
        (root / "model-00002-of-00002.safetensors").write_bytes(b"shard2")

    def test_validate_model_accepts_extra_hf_files_and_rejects_missing_or_symlinks(self) -> None:
        import os
        import tempfile
        from pathlib import Path
        from exl3_rdna4.server import validate_model

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            self._populate_valid_model(root)
            (root / "README.md").write_text("# Model Card\n", encoding="utf-8")
            (root / "LICENSE").write_text("Apache-2.0\n", encoding="utf-8")
            (root / "assets").mkdir()
            (root / "assets" / "logo.png").write_bytes(b"png")

            # Extra Hugging Face files & directories must be accepted
            validate_model(root)

            # Missing shard must be rejected
            (root / "model-00002-of-00002.safetensors").unlink()
            with self.assertRaises(ValueError):
                validate_model(root)

            # Symlinked required file must be rejected
            if hasattr(os, "symlink"):
                target = root / "external.safetensors"
                target.write_bytes(b"ext")
                try:
                    os.symlink(target, root / "model-00002-of-00002.safetensors")
                except OSError:
                    pass
                else:
                    with self.assertRaises(ValueError):
                        validate_model(root)

    def test_suppress_windows_console_popups_sets_create_no_window(self) -> None:
        import subprocess
        from unittest.mock import patch
        from exl3_rdna4.server import _suppress_windows_console_popups

        recorded: list[int] = []

        def fake_init(self, *args, **kwargs):
            recorded.append(int(kwargs.get("creationflags", 0)))

        orig_init = subprocess.Popen.__init__
        try:
            subprocess.Popen.__init__ = fake_init  # type: ignore[method-assign]
            with patch("exl3_rdna4.server.os.name", "nt"):
                _suppress_windows_console_popups()
                _suppress_windows_console_popups()  # idempotent
                subprocess.Popen(["cmd"])
                subprocess.Popen(["cmd"], creationflags=0x00000010)  # CREATE_NEW_CONSOLE preserved
        finally:
            subprocess.Popen.__init__ = orig_init  # type: ignore[method-assign]

        self.assertEqual(recorded, [0x08000000, 0x00000010])


class AdaptiveCapacityHTTPTests(unittest.TestCase):
    def _make_geometry(self) -> CacheGeometry:
        return CacheGeometry(
            vram_kv_pool_tokens=32768,
            vram_kv_bytes_per_token=16384.0,
            host_kv_bytes_per_token=16384.0,
            gdn_state_bytes_per_agent=128.0 * 1024 * 1024,
            model_weight_vram_mib=18000.0,
            inference_workspace_mib=512.0,
            host_kv_cache_mib=8192.0,
            host_state_cache_mib=4096.0,
            has_recurrent_state=True,
        )

    def _request(self, port, method, path, payload=None, headers=None):
        conn = http.client.HTTPConnection("127.0.0.1", port, timeout=4)
        hdrs = dict(headers or {})
        body_bytes = None
        try:
            if payload is not None:
                hdrs["Content-Type"] = "application/json"
                body_bytes = json.dumps(payload).encode("utf-8")
                hdrs["Content-Length"] = str(len(body_bytes))
            elif method in ("POST", "PUT"):
                hdrs.setdefault("Content-Length", "0")
            conn.request(method, path, body_bytes, hdrs)
            res = conn.getresponse()
            return res.status, res.read().decode(), dict(res.getheaders())
        finally:
            conn.close()

    def test_capacity_endpoints_and_prometheus_metrics(self):
        hw = HardwareSnapshot(
            backend="rocm",
            vram_total_mib=24576.0,
            vram_used_mib=20000.0,
            vram_free_mib=4576.0,
            ram_total_mib=65536.0,
            ram_available_mib=40960.0,
        )
        gen = FakeGenerator(lambda _job: (["ok"], {"new_tokens": 1}))
        engine = ContinuousBatchEngine(
            generator=gen,
            tokenizer=FakeTokenizer(),
            ctx=32768,
            max_batch_size=4,
            stop_ids=[2],
            mtp=0,
            job_cls=FakeJob,
            sampler_cls=FakeSampler,
            argmax_sampler_cls=FakeArgmaxSampler,
            free_vram_fn=lambda: 4576,
            max_agent_slots=None,
            adaptive_capacity=True,
            cache_geometry=self._make_geometry(),
            capacity_hardware_probe=lambda: hw,
        )
        server = make_server(0, engine)
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        try:
            port = server.server_port

            st_h, body_h, _ = self._request(port, "GET", "/health")
            self.assertEqual(st_h, 200)
            health = json.loads(body_h)
            cap = health["capacity"]
            self.assertEqual(cap["mode"], "adaptive")
            self.assertGreater(cap["available_agent_slots"], 0)
            self.assertEqual(health["agent_slots_total"], cap["effective_agent_slots"])
            self.assertEqual(health["agent_slots_available"], cap["available_agent_slots"])

            st_a, body_a, _ = self._request(port, "GET", "/v1/agents")
            self.assertEqual(st_a, 200)
            agents_payload = json.loads(body_a)
            self.assertIn("capacity", agents_payload)
            self.assertEqual(agents_payload["capacity"]["mode"], "adaptive")

            st_t, body_t, _ = self._request(port, "GET", "/v1/exl3/telemetry")
            self.assertEqual(st_t, 200)
            tel = json.loads(body_t)
            self.assertIn("capacity", tel)
            self.assertEqual(tel["capacity"]["pressure_level"], "nominal")

            st_m, body_m, _ = self._request(port, "GET", "/metrics")
            self.assertEqual(st_m, 200)
            for metric in (
                "exl3:capacity_recommended_agent_slots",
                "exl3:capacity_available_agent_slots",
                "exl3:capacity_projected_context_mib",
                "exl3:capacity_ram_available_mib",
                "exl3:capacity_pressure_level",
                "exl3:capacity_deferrals_total",
                "exl3:capacity_evictions_detected_total",
            ):
                self.assertIn(metric, body_m)
        finally:
            server.shutdown()
            thread.join()
            server.server_close()
            engine.close()

    def test_adaptive_enforce_defers_new_agent_under_ram_pressure_allows_warm(self):
        clock_now = [100.0]
        hw_state = [
            HardwareSnapshot(
                backend="rocm",
                vram_total_mib=24576.0,
                vram_used_mib=20000.0,
                vram_free_mib=4576.0,
                ram_total_mib=65536.0,
                ram_available_mib=40960.0,
            )
        ]
        gen = FakeGenerator(lambda _job: (["ok"], {"new_tokens": 1}))
        engine = ContinuousBatchEngine(
            generator=gen,
            tokenizer=FakeTokenizer(),
            ctx=32768,
            max_batch_size=4,
            stop_ids=[2],
            mtp=0,
            job_cls=FakeJob,
            sampler_cls=FakeSampler,
            argmax_sampler_cls=FakeArgmaxSampler,
            free_vram_fn=lambda: 4576,
            max_agent_slots=None,
            adaptive_capacity=True,
            enforce_agent_slots=True,
            cache_geometry=self._make_geometry(),
            capacity_hardware_probe=lambda: hw_state[0],
            capacity_clock=lambda: clock_now[0],
        )
        server = make_server(0, engine)
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        try:
            port = server.server_port

            # Healthy RAM: warm agent admitted cleanly.
            st1, _, _ = self._request(
                port,
                "POST",
                "/v1/chat/completions",
                {"model": MODEL_ID, "messages": [{"role": "user", "content": "hi"}], "stream": False},
                headers={"X-Agent-Id": "warm-1"},
            )
            self.assertEqual(st1, 200)

            # Simulate severe external RAM pressure and advance past probe interval.
            hw_state[0] = HardwareSnapshot(
                backend="rocm",
                vram_total_mib=24576.0,
                vram_used_mib=20000.0,
                vram_free_mib=4576.0,
                ram_total_mib=65536.0,
                ram_available_mib=1500.0,
            )
            clock_now[0] += 1.0

            # New agent on chat completions is deferred with 429 + agent_capacity_deferred.
            st_new, body_new, hdr_new = self._request(
                port,
                "POST",
                "/v1/chat/completions",
                {"model": MODEL_ID, "messages": [{"role": "user", "content": "new"}], "stream": False},
                headers={"X-Agent-Id": "new-blocked"},
            )
            self.assertEqual(st_new, 429, body_new)
            self.assertIn("Retry-After", hdr_new)
            err = json.loads(body_new)["error"]
            self.assertEqual(err["code"], "agent_capacity_deferred")
            self.assertEqual(err["limiting_resource"], "system_ram")
            self.assertTrue(err["reason"])

            # New agent lease on /v1/agents is also deferred with 429.
            st_acq, body_acq, _ = self._request(port, "POST", "/v1/agents", {"agent_id": "acq-blocked"})
            self.assertEqual(st_acq, 429, body_acq)
            self.assertEqual(json.loads(body_acq)["error"]["code"], "agent_capacity_deferred")

            # Existing warm agent still proceeds with 200.
            st_warm, _, _ = self._request(
                port,
                "POST",
                "/v1/chat/completions",
                {"model": MODEL_ID, "messages": [{"role": "user", "content": "turn 2"}], "stream": False},
                headers={"X-Agent-Id": "warm-1"},
            )
            self.assertEqual(st_warm, 200)

            # Recover RAM and release warm-1 -> capacity opens back up.
            hw_state[0] = HardwareSnapshot(
                backend="rocm",
                vram_total_mib=24576.0,
                vram_used_mib=20000.0,
                vram_free_mib=4576.0,
                ram_total_mib=65536.0,
                ram_available_mib=40960.0,
            )
            clock_now[0] += 20.0
            st_del, _, _ = self._request(port, "DELETE", "/v1/agents/warm-1")
            self.assertEqual(st_del, 200)

            _, body_h, _ = self._request(port, "GET", "/health")
            health = json.loads(body_h)
            self.assertGreater(health["capacity"]["available_agent_slots"], 0)
            self.assertGreater(health["agent_slots_available"], 0)
        finally:
            server.shutdown()
            thread.join()
            server.server_close()
            engine.close()

    def test_adaptive_report_only_sets_advisory_header_and_recovers(self):
        clock_now = [100.0]
        hw_state = [
            HardwareSnapshot(
                backend="rocm",
                vram_total_mib=24576.0,
                vram_used_mib=20000.0,
                vram_free_mib=4576.0,
                ram_total_mib=65536.0,
                ram_available_mib=1500.0,
            )
        ]
        gen = FakeGenerator(lambda _job: (["ok"], {"new_tokens": 1}))
        engine = ContinuousBatchEngine(
            generator=gen,
            tokenizer=FakeTokenizer(),
            ctx=32768,
            max_batch_size=4,
            stop_ids=[2],
            mtp=0,
            job_cls=FakeJob,
            sampler_cls=FakeSampler,
            argmax_sampler_cls=FakeArgmaxSampler,
            free_vram_fn=lambda: 4576,
            max_agent_slots=None,
            adaptive_capacity=True,
            enforce_agent_slots=False,
            cache_geometry=self._make_geometry(),
            capacity_hardware_probe=lambda: hw_state[0],
            capacity_clock=lambda: clock_now[0],
        )
        server = make_server(0, engine)
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        try:
            port = server.server_port

            st, _, hdrs = self._request(
                port,
                "POST",
                "/v1/chat/completions",
                {"model": MODEL_ID, "messages": [{"role": "user", "content": "hi"}], "stream": False},
                headers={"X-Agent-Id": "adv-1"},
            )
            self.assertEqual(st, 200)
            advisory = hdrs.get("X-Capacity-Advisory", "")
            self.assertIn("defer;", advisory)
            self.assertIn("limiting=system_ram", advisory)

            _, body_h, _ = self._request(port, "GET", "/health")
            health = json.loads(body_h)
            self.assertEqual(health["capacity"]["available_agent_slots"], 0)
            self.assertEqual(health["agent_slots_available"], 0)
            self.assertTrue(health["capacity"]["deferral_reason"])

            # Recover RAM and release agent -> available_agent_slots > 0 again.
            hw_state[0] = HardwareSnapshot(
                backend="rocm",
                vram_total_mib=24576.0,
                vram_used_mib=20000.0,
                vram_free_mib=4576.0,
                ram_total_mib=65536.0,
                ram_available_mib=40960.0,
            )
            clock_now[0] += 20.0
            st_del, _, _ = self._request(port, "DELETE", "/v1/agents/adv-1")
            self.assertEqual(st_del, 200)

            _, body_h2, _ = self._request(port, "GET", "/health")
            health2 = json.loads(body_h2)
            self.assertGreater(health2["capacity"]["available_agent_slots"], 0)
            self.assertGreater(health2["agent_slots_available"], 0)
        finally:
            server.shutdown()
            thread.join()
            server.server_close()
            engine.close()

    def test_openwebui_helper_tasks_auto_release_and_bulk_delete(self):
        gen = FakeGenerator(lambda _job: (["ok"], {"new_tokens": 1}))
        engine = ContinuousBatchEngine(
            generator=gen,
            tokenizer=FakeTokenizer(),
            ctx=32768,
            max_batch_size=4,
            stop_ids=[2],
            mtp=0,
            job_cls=FakeJob,
            sampler_cls=FakeSampler,
            argmax_sampler_cls=FakeArgmaxSampler,
            free_vram_fn=lambda: 4576,
            max_agent_slots=6,
            adaptive_capacity=False,
        )
        server = make_server(0, engine)
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        try:
            port = server.server_port

            # 1 real Open WebUI chat message -> keeps 1 warm slot
            st_chat, _, hdr_chat = self._request(
                port,
                "POST",
                "/v1/chat/completions",
                {
                    "model": MODEL_ID,
                    "messages": [{"role": "user", "content": "Hello, explain RDNA4."}],
                    "stream": False,
                },
            )
            self.assertEqual(st_chat, 200)
            chat_agent_id = hdr_chat.get("X-Agent-Id", "")
            self.assertTrue(chat_agent_id.startswith("auto-"))

            # 3 Open WebUI background helper calls (title, tags, follow-ups) -> auto-release immediately
            for prompt in (
                "### Task:\nGenerate a concise, 3-5 word title.\n<chat_history>\nUSER: hi\n</chat_history>",
                "### Task:\nGenerate 1-3 broad tags.\n### Output:\nJSON format",
                "### Task:\nSuggest 3-5 relevant follow-up questions.\n<chat_history>\nUSER: hi\n</chat_history>",
            ):
                st_h, _, hdr_h = self._request(
                    port,
                    "POST",
                    "/v1/chat/completions",
                    {
                        "model": MODEL_ID,
                        "messages": [{"role": "user", "content": prompt}],
                        "stream": False,
                    },
                )
                self.assertEqual(st_h, 200)
                self.assertTrue(hdr_h.get("X-Agent-Id", "").startswith("ephemeral-"))

            # Only the 1 real chat remains warm (not 4!)
            _, body_agents, _ = self._request(port, "GET", "/v1/agents")
            snap = json.loads(body_agents)
            self.assertEqual(snap["agent_slots"]["occupied"], 1)
            self.assertEqual(snap["agent_slots"]["warm"], 1)
            self.assertEqual(snap["agent_slots"]["ephemeral_auto_released_total"], 3)
            self.assertEqual(snap["agents"][0]["agent_id"], chat_agent_id)

            # Bulk DELETE /v1/agents frees all warm slots in one call
            st_del, body_del, _ = self._request(port, "DELETE", "/v1/agents")
            self.assertEqual(st_del, 200)
            del_data = json.loads(body_del)
            self.assertEqual(del_data["released_count"], 1)
            self.assertEqual(del_data["agent_slots"]["occupied"], 0)
        finally:
            server.shutdown()
            thread.join()
            server.server_close()
            engine.close()


class AdaptiveSchedulerHTTPTests(unittest.TestCase):
    def _request(self, port: int, method: str, path: str, body: dict | None = None, headers: dict | None = None):
        conn = http.client.HTTPConnection("127.0.0.1", port, timeout=5)
        try:
            hdrs = dict(headers or {})
            payload = None
            if body is not None:
                payload = json.dumps(body).encode("utf-8")
                hdrs["Content-Type"] = "application/json"
                hdrs["Content-Length"] = str(len(payload))
            conn.request(method, path, body=payload, headers=hdrs)
            resp = conn.getresponse()
            return resp.status, resp.read().decode("utf-8"), dict(resp.getheaders())
        finally:
            conn.close()

    def test_disabled_by_default_and_telemetry_schema_present(self) -> None:
        gen = FakeGenerator(lambda _job: (["ok"], {"new_tokens": 1, "time_prefill": 0.01, "time_generate": 0.01}))
        engine = ContinuousBatchEngine(
            generator=gen,
            tokenizer=FakeTokenizer(),
            ctx=8192,
            max_batch_size=4,
            stop_ids=[2],
            mtp=0,
            job_cls=FakeJob,
            sampler_cls=FakeSampler,
            argmax_sampler_cls=FakeArgmaxSampler,
            free_vram_fn=lambda: 2048,
        )
        try:
            tel = engine.exl3_telemetry()
            self.assertIn("adaptive_scheduler", tel)
            self.assertEqual(tel["adaptive_scheduler"]["schema_version"], "1.0")
            self.assertFalse(tel["adaptive_scheduler"]["enabled"])
            self.assertFalse(tel["scheduler"]["adaptive_scheduler_enabled"])
        finally:
            engine.close()

    def test_enabled_http_metadata_chunk_policy_and_versioned_telemetry(self) -> None:
        from types import SimpleNamespace

        gen = FakeGenerator(
            lambda _job: (
                ["hello", " world"],
                {"new_tokens": 2, "time_prefill": 0.05, "time_generate": 0.02},
            )
        )
        gen.max_chunk_size = 2048
        gen.scheduler = SimpleNamespace(shared_chunk_size=1024, prefill_cooldown=1)

        engine = ContinuousBatchEngine(
            generator=gen,
            tokenizer=FakeTokenizer(),
            ctx=16384,
            max_batch_size=4,
            stop_ids=[2],
            mtp=0,
            job_cls=FakeJob,
            sampler_cls=FakeSampler,
            argmax_sampler_cls=FakeArgmaxSampler,
            free_vram_fn=lambda: 2048,
            adaptive_scheduler=True,
        )
        server = make_server(0, engine)
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        try:
            port = server.server_port

            # 1. Standard OpenAI client with zero scheduling metadata works automatically
            st1, body1, _ = self._request(
                port,
                "POST",
                "/v1/chat/completions",
                {
                    "model": MODEL_ID,
                    "messages": [{"role": "user", "content": "standard openai client call"}],
                    "stream": False,
                },
            )
            self.assertEqual(st1, 200)
            self.assertEqual(json.loads(body1)["choices"][0]["message"]["content"], "hello world")

            # 2. Request with optional scheduling metadata (body + headers)
            st2, body2, _ = self._request(
                port,
                "POST",
                "/v1/chat/completions",
                {
                    "model": MODEL_ID,
                    "messages": [{"role": "user", "content": "urgent interactive coding query"}],
                    "stream": False,
                    "agent_id": "coder-1",
                    "priority": "high",
                    "expected_output_tokens": 64,
                    "latency_sensitive": True,
                    "preemptible": False,
                    "blocking_dependencies": [],
                },
            )
            self.assertEqual(st2, 200)
            self.assertIn("hello world", json.loads(body2)["choices"][0]["message"]["content"])

            # 3. Verify complete versioned telemetry schema on /v1/exl3/telemetry
            st_t, body_t, _ = self._request(port, "GET", "/v1/exl3/telemetry")
            self.assertEqual(st_t, 200)
            tel = json.loads(body_t)
            self.assertTrue(tel["scheduler"]["adaptive_scheduler_enabled"])
            asched = tel["adaptive_scheduler"]
            self.assertEqual(asched["schema_version"], "1.0")
            self.assertTrue(asched["enabled"])
            for required_key in (
                "agents",
                "active_requests",
                "cost_estimator",
                "queue_delays_ms",
                "ttft_ms",
                "decisions",
                "chunked_prefill",
                "cache_affinity",
                "switching_costs",
                "starvation_prevention",
                "priority_distribution",
                "capacity",
            ):
                self.assertIn(required_key, asched, f"missing adaptive_scheduler.{required_key}")
            self.assertGreaterEqual(asched["decisions"]["total"], 2)
            self.assertEqual(asched["cost_estimator"]["predicted_vs_actual"]["samples"], 2)
            self.assertGreaterEqual(asched["chunked_prefill"]["decisions_total"], 2)
            self.assertEqual(asched["priority_distribution"]["high"], 1)
            self.assertEqual(asched["priority_distribution"]["normal"], 1)
        finally:
            server.shutdown()
            thread.join()
            server.server_close()
            engine.close()


if __name__ == "__main__":
    unittest.main()
