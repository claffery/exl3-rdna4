"""CPU unit tests for exl3_rdna4.cli and exl3_rdna4.gui."""
from __future__ import annotations

import io
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import os
from pathlib import Path
import tempfile
import threading
import unittest
from unittest.mock import MagicMock, patch
from urllib.error import HTTPError
from urllib.request import Request, urlopen

from exl3_rdna4 import cli, gui
from exl3_rdna4.adaptive_spec import PROFILES


class CliProfileAndCommandTests(unittest.TestCase):
    def test_select_profile_named_and_unknown(self):
        self.assertIs(cli.select_profile("swarm6"), PROFILES["swarm6"])
        self.assertIs(cli.select_profile("rtx4070ti-12g"), PROFILES["rtx4070ti-12g"])
        with self.assertRaises(KeyError):
            cli.select_profile("does-not-exist")

    def test_select_profile_auto_by_vram(self):
        self.assertIs(
            cli.select_profile("auto", vram_total_mib=12288.0),
            PROFILES["rtx4070ti-12g"],
        )
        self.assertIs(
            cli.select_profile("auto", vram_total_mib=13500.0),
            PROFILES["rtx4070ti-12g"],
        )
        self.assertIs(
            cli.select_profile("auto", vram_total_mib=16304.0),
            PROFILES["balanced"],
        )
        with patch("exl3_rdna4.cli.read_gpu_memory_mib", return_value={}):
            self.assertIs(cli.select_profile("auto"), PROFILES["balanced"])

    def test_get_state_dir_respects_env_var(self):
        with tempfile.TemporaryDirectory() as tmp:
            with patch.dict(os.environ, {"EXL3_STATE_DIR": tmp}):
                self.assertEqual(cli.get_state_dir(), Path(tmp))

    def test_build_serve_command_targets_server_with_profile_expansion(self):
        prof = PROFILES["swarm6"]
        cmd = cli.build_serve_command(
            "/models/qwen",
            profile="swarm6",
            swarm_size=6,
            ctx=65536,
            kv_bits=2,
            moe_policy="hybrid_pin_lru",
            moe_budget_gib=6.75,
            host="127.0.0.1",
            port=8090,
            backend="rocm",
            model_name="qwen-test",
        )
        self.assertIn("exl3_rdna4.server", cmd)
        self.assertNotIn("exl3_rdna4.serve", cmd)
        self.assertNotIn("--profile", cmd)
        self.assertNotIn("--swarm-size", cmd)
        self.assertNotIn("--kv-bits", cmd)
        self.assertNotIn("--host", cmd)
        self.assertNotIn("--backend", cmd)
        self.assertEqual(cmd[cmd.index("--model-dir") + 1], "/models/qwen")
        self.assertEqual(cmd[cmd.index("--port") + 1], "8090")
        self.assertEqual(cmd[cmd.index("--ctx") + 1], "65536")
        self.assertEqual(cmd[cmd.index("--kv") + 1], "2")
        self.assertEqual(cmd[cmd.index("--mtp") + 1], str(prof.mtp_depth))
        self.assertEqual(cmd[cmd.index("--sparse-head") + 1], str(prof.sparse_head))
        self.assertEqual(cmd[cmd.index("--draft-max-rows") + 1], "16")
        self.assertEqual(cmd[cmd.index("--max-batch") + 1], "6")
        self.assertEqual(cmd[cmd.index("--chunk") + 1], str(prof.chunk_size))
        self.assertEqual(cmd[cmd.index("--shared-chunk") + 1], str(prof.shared_chunk_size))
        self.assertEqual(cmd[cmd.index("--prefill-cooldown") + 1], str(prof.prefill_cooldown))
        self.assertEqual(cmd[cmd.index("--cpu-cache-mib") + 1], str(prof.cpu_cache_mib))
        self.assertEqual(cmd[cmd.index("--state-mib") + 1], str(prof.state_cache_mib))
        self.assertEqual(cmd[cmd.index("--checkpoint-interval") + 1], str(prof.checkpoint_interval))
        self.assertEqual(cmd[cmd.index("--moe-offload-policy") + 1], "hybrid_pin_lru")
        self.assertEqual(cmd[cmd.index("--moe-offload-budget-gib") + 1], "6.75")
        self.assertEqual(
            cmd[cmd.index("--moe-offload-per-layer-reserved") + 1],
            str(prof.moe_offload_per_layer_reserved),
        )
        self.assertEqual(
            cmd[cmd.index("--spec-disable-at-batch") + 1],
            str(prof.spec_disable_at_batch),
        )
        self.assertIn("--gdn-single-fence", cmd)
        self.assertEqual(
            cmd[cmd.index("--moe-offload-pool-slots") + 1],
            str(prof.moe_offload_pool_slots),
        )
        self.assertEqual(cmd[cmd.index("--model-alias") + 1], "qwen-test")

    def test_build_serve_command_clamps_max_batch_and_omits_optional_pool_slots(self):
        cmd_hi = cli.build_serve_command("/models/qwen", profile="balanced", swarm_size=32)
        self.assertEqual(cmd_hi[cmd_hi.index("--max-batch") + 1], "8")
        self.assertEqual(cmd_hi[cmd_hi.index("--port") + 1], "8081")
        self.assertNotIn("--moe-offload-pool-slots", cmd_hi)

        cmd_lo = cli.build_serve_command("/models/qwen", profile="balanced", swarm_size=0)
        self.assertEqual(cmd_lo[cmd_lo.index("--max-batch") + 1], "1")


class CliLifecycleTests(unittest.TestCase):
    def test_profiles_list_and_cli_json(self):
        items = cli.list_profiles_data()
        names = {item["name"] for item in items}
        self.assertTrue({"balanced", "swarm6", "rtx4070ti-12g"}.issubset(names))

        buf = io.StringIO()
        with patch("sys.stdout", buf):
            rc = cli.main(["profiles", "--json"])
        self.assertEqual(rc, 0)
        parsed = json.loads(buf.getvalue())
        self.assertIsInstance(parsed, list)
        self.assertGreaterEqual(len(parsed), 3)

    def test_status_stopped_and_summary(self):
        with tempfile.TemporaryDirectory() as tmp:
            with patch.dict(os.environ, {"EXL3_STATE_DIR": tmp}):
                with patch("exl3_rdna4.cli.read_gpu_memory_mib", return_value={}):
                    info = cli.get_status()
                self.assertFalse(info["running"])
                self.assertEqual(info["state"], "STOPPED")
                self.assertEqual(info["url"], "http://127.0.0.1:8081/v1")

                summary = cli.format_status_summary(info)
                self.assertIn("STOPPED", summary)
                self.assertIn("http://127.0.0.1:8081/v1", summary)

                buf = io.StringIO()
                with patch.dict(os.environ, {"EXL3_STATE_DIR": tmp}):
                    with patch("exl3_rdna4.cli.read_gpu_memory_mib", return_value={}):
                        with patch("sys.stdout", buf):
                            rc = cli.main(["status", "--json"])
                self.assertEqual(rc, 0)
                parsed = json.loads(buf.getvalue())
                self.assertEqual(parsed["state"], "STOPPED")
                self.assertEqual(parsed["port"], 8081)

    def test_status_mocked_running_with_health(self):
        with tempfile.TemporaryDirectory() as tmp:
            state = {
                "pid": 4242,
                "host": "127.0.0.1",
                "port": 8081,
                "model_dir": "/models/qwen",
                "profile": "balanced",
                "swarm_size": 4,
            }
            Path(tmp, "server.json").write_text(json.dumps(state), encoding="utf-8")
            health = {"status": "ok"}
            vram = {"vram_used_mib": 10240.0, "vram_total_mib": 16304.0}
            with patch.dict(os.environ, {"EXL3_STATE_DIR": tmp}):
                with patch("exl3_rdna4.cli.is_pid_running", return_value=True):
                    with patch("exl3_rdna4.cli._probe_health", return_value=health):
                        with patch("exl3_rdna4.cli.read_gpu_memory_mib", return_value=vram):
                            info = cli.get_status()

            self.assertTrue(info["running"])
            self.assertTrue(info["healthy"])
            self.assertEqual(info["state"], "RUNNING")
            self.assertEqual(info["model"], "qwen")
            self.assertEqual(info["swarm_size"], 4)
            summary = cli.format_status_summary(info)
            self.assertIn("RUNNING", summary)
            self.assertIn("10240 / 16304 MiB", summary)

    def test_start_and_stop_mocked_subprocess(self):
        with tempfile.TemporaryDirectory() as tmp:
            fake_proc = MagicMock()
            fake_proc.pid = 9876
            fake_proc.poll.return_value = None
            health = {"status": "ok"}

            with patch.dict(os.environ, {"EXL3_STATE_DIR": tmp}):
                with patch("exl3_rdna4.cli.subprocess.Popen", return_value=fake_proc) as mock_popen:
                    with patch("exl3_rdna4.cli.is_pid_running", return_value=True):
                        with patch("exl3_rdna4.cli._probe_health", return_value=health):
                            with patch("exl3_rdna4.cli.read_gpu_memory_mib", return_value={}):
                                res = cli.start_server(
                                    "/models/my-model",
                                    profile="swarm6",
                                    swarm_size=6,
                                    port=8085,
                                    backend="rocm",
                                    wait=True,
                                    wait_timeout=2.0,
                                )

                self.assertTrue(res["ok"])
                self.assertTrue(res["ready"])
                self.assertEqual(res["pid"], 9876)
                launched_cmd = mock_popen.call_args.args[0]
                self.assertIn("exl3_rdna4.server", launched_cmd)
                self.assertEqual(launched_cmd[launched_cmd.index("--max-batch") + 1], "6")
                launched_env = mock_popen.call_args.kwargs["env"]
                self.assertEqual(launched_env["EXL3_MOE_OFFLOAD"], "1")
                self.assertEqual(launched_env["EXL3_ROCM_DECODE_MAX_BSZ"], "16")
                self.assertTrue(Path(tmp, "server.json").is_file())

                with patch("exl3_rdna4.cli.is_pid_running", side_effect=[True, False]):
                    with patch("exl3_rdna4.cli.terminate_pid", return_value=True) as mock_term:
                        with patch("exl3_rdna4.cli.read_gpu_memory_mib", return_value={}):
                            stop_res = cli.stop_server(force=False)
                self.assertTrue(stop_res["ok"])
                self.assertTrue(stop_res["stopped"])
                mock_term.assert_called_once_with(9876, force=False)
                self.assertFalse(Path(tmp, "server.json").exists())

    def test_start_refuses_when_already_running(self):
        with tempfile.TemporaryDirectory() as tmp:
            Path(tmp, "server.json").write_text(
                json.dumps({"pid": 1111, "host": "127.0.0.1", "port": 8081}),
                encoding="utf-8",
            )
            with patch.dict(os.environ, {"EXL3_STATE_DIR": tmp}):
                with patch("exl3_rdna4.cli.is_pid_running", return_value=True):
                    with patch("exl3_rdna4.cli._probe_health", return_value=None):
                        with patch("exl3_rdna4.cli.read_gpu_memory_mib", return_value={}):
                            res = cli.start_server("/models/x", wait=False)
            self.assertFalse(res["ok"])
            self.assertIn("already running", res["error"])

    def test_start_env_disables_moe_offload_when_policy_none(self):
        env = cli._build_serve_env(profile="swarm6", swarm_size=4, moe_policy="none", backend="cuda")
        self.assertEqual(env["EXL3_MOE_OFFLOAD"], "0")
        self.assertNotIn("EXL3_ROCM_DECODE_MAX_BSZ", env)


class GuiServerTests(unittest.TestCase):
    def test_gui_endpoints_on_ephemeral_port(self):
        server = gui.create_server(host="127.0.0.1", port=0)
        port = server.server_address[1]
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        base = f"http://127.0.0.1:{port}"
        try:
            with tempfile.TemporaryDirectory() as tmp:
                with patch.dict(os.environ, {"EXL3_STATE_DIR": tmp}):
                    with patch("exl3_rdna4.cli.read_gpu_memory_mib", return_value={}):
                        with urlopen(f"{base}/", timeout=3) as resp:
                            self.assertEqual(resp.status, 200)
                            body = resp.read().decode("utf-8")
                            self.assertIn("exl3-rdna4 Server Control", body)
                            self.assertIn('value="8081"', body)

                        with urlopen(f"{base}/api/status", timeout=3) as resp:
                            self.assertEqual(resp.status, 200)
                            status = json.loads(resp.read().decode("utf-8"))
                            self.assertEqual(status["state"], "STOPPED")
                            self.assertEqual(status["port"], 8081)

                        with urlopen(f"{base}/api/profiles", timeout=3) as resp:
                            self.assertEqual(resp.status, 200)
                            profiles = json.loads(resp.read().decode("utf-8"))
                            self.assertIsInstance(profiles, list)
                            self.assertTrue(any(p["name"] == "swarm6" for p in profiles))

                        req = Request(
                            f"{base}/api/start",
                            data=json.dumps({"model_dir": ""}).encode("utf-8"),
                            headers={"Content-Type": "application/json"},
                            method="POST",
                        )
                        with self.assertRaises(HTTPError) as ctx:
                            urlopen(req, timeout=3)
                        self.assertEqual(ctx.exception.code, 400)
        finally:
            server.shutdown()
            server.server_close()
            thread.join(timeout=2)


class _FakeOpenAIHandler(BaseHTTPRequestHandler):
    def log_message(self, format, *args):  # noqa: A002
        return

    def do_GET(self):  # noqa: N802
        if self.path == "/v1/models":
            raw = json.dumps({"data": [{"id": "fake-qwen"}]}).encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(raw)))
            self.end_headers()
            self.wfile.write(raw)
            return
        self.send_response(404)
        self.end_headers()

    def do_POST(self):  # noqa: N802
        if self.path != "/v1/chat/completions":
            self.send_response(404)
            self.end_headers()
            return
        length = int(self.headers.get("Content-Length", "0"))
        body = json.loads(self.rfile.read(length).decode("utf-8"))
        if body.get("stream"):
            events = [
                {"choices": [{"delta": {"reasoning_content": "Let me "}}]},
                {"choices": [{"delta": {"reasoning_content": "think."}}]},
                {"choices": [{"delta": {"content": "Hello "}}]},
                {"choices": [{"delta": {"content": "world!"}}]},
            ]
            chunks = "".join(f"data: {json.dumps(ev)}\n\n" for ev in events) + "data: [DONE]\n\n"
            raw = chunks.encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "text/event-stream")
            self.send_header("Content-Length", str(len(raw)))
            self.end_headers()
            self.wfile.write(raw)
            return
        payload = {
            "model": body.get("model") or "fake-qwen",
            "choices": [
                {
                    "message": {
                        "role": "assistant",
                        "reasoning_content": "Brief thought.",
                        "content": "Hi from fake server!",
                    }
                }
            ],
            "usage": {"prompt_tokens": 5, "completion_tokens": 6, "total_tokens": 11},
        }
        raw = json.dumps(payload).encode("utf-8")
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(raw)))
        self.end_headers()
        self.wfile.write(raw)


class ChatAndProxyTests(unittest.TestCase):
    def setUp(self):
        self.fake = ThreadingHTTPServer(("127.0.0.1", 0), _FakeOpenAIHandler)
        self.fake_port = self.fake.server_address[1]
        self.fake_thread = threading.Thread(target=self.fake.serve_forever, daemon=True)
        self.fake_thread.start()

    def tearDown(self):
        self.fake.shutdown()
        self.fake.server_close()
        self.fake_thread.join(timeout=2)

    def test_stream_chat_events_sse(self):
        events = list(
            cli.stream_chat_events(
                [{"role": "user", "content": "hi"}],
                host="127.0.0.1",
                port=self.fake_port,
                stream=True,
            )
        )
        self.assertEqual(
            events,
            [
                ("reasoning", "Let me "),
                ("reasoning", "think."),
                ("content", "Hello "),
                ("content", "world!"),
            ],
        )

    def test_chat_completion_streaming_and_non_streaming(self):
        streamed = cli.chat_completion(
            [{"role": "user", "content": "hi"}],
            port=self.fake_port,
            stream=True,
        )
        self.assertEqual(streamed["model"], "fake-qwen")
        self.assertEqual(streamed["reasoning_content"], "Let me think.")
        self.assertEqual(streamed["content"], "Hello world!")

        plain = cli.chat_completion(
            [{"role": "user", "content": "hi"}],
            port=self.fake_port,
            stream=False,
        )
        self.assertEqual(plain["model"], "fake-qwen")
        self.assertEqual(plain["reasoning_content"], "Brief thought.")
        self.assertEqual(plain["content"], "Hi from fake server!")
        self.assertEqual(plain["usage"]["total_tokens"], 11)

    def test_gui_chat_proxy_endpoint(self):
        server = gui.create_server(host="127.0.0.1", port=0)
        port = server.server_address[1]
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        base = f"http://127.0.0.1:{port}"
        try:
            with tempfile.TemporaryDirectory() as tmp:
                Path(tmp, "server.json").write_text(
                    json.dumps({"host": "127.0.0.1", "port": self.fake_port}),
                    encoding="utf-8",
                )
                with patch.dict(os.environ, {"EXL3_STATE_DIR": tmp}):
                    with urlopen(f"{base}/", timeout=3) as resp:
                        html = resp.read().decode("utf-8")
                        self.assertIn("chat-input", html)
                        self.assertIn("btn-chat-send", html)

                    req = Request(
                        f"{base}/api/chat",
                        data=json.dumps(
                            {
                                "messages": [{"role": "user", "content": "hello"}],
                                "temperature": 0.5,
                                "max_tokens": 128,
                            }
                        ).encode("utf-8"),
                        headers={"Content-Type": "application/json"},
                        method="POST",
                    )
                    with urlopen(req, timeout=3) as resp:
                        self.assertEqual(resp.status, 200)
                        data = json.loads(resp.read().decode("utf-8"))
                        self.assertEqual(data["content"], "Hi from fake server!")
                        self.assertEqual(data["reasoning_content"], "Brief thought.")
                        self.assertEqual(data["model"], "fake-qwen")
                        self.assertEqual(data["usage"]["total_tokens"], 11)
        finally:
            server.shutdown()
            server.server_close()
            thread.join(timeout=2)


class AgentSlotsTests(unittest.TestCase):
    def test_build_serve_command_with_agent_slots(self):
        # Test adaptive capacity default (--max-agent-slots 0)
        cmd = cli.build_serve_command("/models/qwen", profile="swarm6")
        prof = PROFILES["swarm6"]
        self.assertIn("--max-agent-slots", cmd)
        self.assertEqual(cmd[cmd.index("--max-agent-slots") + 1], "0")
        self.assertNotIn("--no-adaptive-capacity", cmd)
        self.assertNotIn("--agent-idle-ttl", cmd)
        self.assertNotIn("--enforce-agent-slots", cmd)

        # Test --no-adaptive-capacity falls back to profile max_agent_slots
        cmd_no_adapt = cli.build_serve_command("/models/qwen", profile="swarm6", adaptive_capacity=False)
        self.assertEqual(cmd_no_adapt[cmd_no_adapt.index("--max-agent-slots") + 1], str(prof.max_agent_slots))
        self.assertIn("--no-adaptive-capacity", cmd_no_adapt)

        # Test explicit max_agent_slots and host cache overrides
        cmd = cli.build_serve_command(
            "/models/qwen",
            profile="swarm6",
            max_agent_slots=16,
            cpu_cache_mib=0,
            state_cache_mib=0,
        )
        self.assertEqual(cmd[cmd.index("--max-agent-slots") + 1], "16")
        self.assertEqual(cmd[cmd.index("--cpu-cache-mib") + 1], "0")
        self.assertEqual(cmd[cmd.index("--state-mib") + 1], "0")

        # Test agent_idle_ttl
        cmd = cli.build_serve_command("/models/qwen", profile="swarm6", agent_idle_ttl=300.0)
        self.assertIn("--agent-idle-ttl", cmd)
        self.assertEqual(cmd[cmd.index("--agent-idle-ttl") + 1], "300.0")

        # Test enforce_agent_slots
        cmd = cli.build_serve_command("/models/qwen", profile="swarm6", enforce_agent_slots=True)
        self.assertIn("--enforce-agent-slots", cmd)

    def test_format_status_summary_with_agent_slots(self):
        # Test normal status
        info = {
            "state": "RUNNING",
            "url": "http://127.0.0.1:8081/v1",
            "pid": 1234,
            "uptime_s": 100.0,
            "model": "test-model",
            "profile": "swarm6",
            "swarm_size": 6,
            "ctx": 65536,
            "kv_bits": 4,
            "moe_offload": True,
            "moe_policy": "hybrid_pin_lru",
            "moe_budget_gib": 6.0,
            "vram": {"vram_used_mib": 8000, "vram_total_mib": 16000},
            "log_file": "/tmp/test.log",
            "agent_slots": {
                "total": 12,
                "occupied": 9,
                "processing": 2,
                "warm": 7,
                "available": 3,
                "is_full": False,
                "oversubscribed": 0
            },
            "slots_processing": 4,
            "max_batch": 6
        }
        summary = cli.format_status_summary(info)
        self.assertIn("Agent slots: 9/12 occupied (2 processing, 7 warm, 3 free)", summary)
        self.assertNotIn("[FULL]", summary)
        self.assertNotIn("[OVERSUBSCRIBED", summary)
        self.assertIn("GPU batch:   4/6 processing", summary)

        # Test full status
        info["agent_slots"]["is_full"] = True
        summary = cli.format_status_summary(info)
        self.assertIn("Agent slots: 9/12 occupied (2 processing, 7 warm, 3 free) [FULL]", summary)

        # Test oversubscribed status
        info["agent_slots"]["is_full"] = False
        info["agent_slots"]["oversubscribed"] = 2
        summary = cli.format_status_summary(info)
        self.assertIn("Agent slots: 9/12 occupied (2 processing, 7 warm, 3 free) [OVERSUBSCRIBED +2]", summary)

    def test_format_status_summary_with_capacity_and_deferral(self):
        info = {
            "state": "RUNNING",
            "url": "http://127.0.0.1:8081/v1",
            "pid": 1234,
            "uptime_s": 50.0,
            "model": "test-model",
            "profile": "swarm6",
            "vram": {"vram_used_mib": 15000, "vram_total_mib": 16304},
            "log_file": "/tmp/test.log",
            "queued_requests": 2,
            "capacity": {
                "mode": "adaptive",
                "recommended_agent_slots": 14,
                "available_agent_slots": 3,
                "limiting_resource": "host_kv_cache",
                "pressure_level": "elevated",
                "current_context_tokens": 380000,
                "current_context_mib": 5120.0,
                "projected_context_tokens": 475000,
                "projected_context_mib": 6400.0,
                "ram_resident_agents": 4,
                "queued_requests": 2,
                "deferral_reason": "host_kv_cache_exhausted",
            },
        }
        summary = cli.format_status_summary(info)
        self.assertIn(
            "Capacity:   adaptive | recommended=14, available=3, limiting=host_kv_cache, pressure=elevated",
            summary,
        )
        self.assertIn(
            "Contexts:   380,000 tok (5120 MiB) -> projected 475,000 tok (6400 MiB) | RAM-resident=4, queued=2",
            summary,
        )
        self.assertIn("Deferral:   host_kv_cache_exhausted", summary)

    def test_gui_endpoints_with_agent_slots(self):
        server = gui.create_server(host="127.0.0.1", port=0)
        port = server.server_address[1]
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        base = f"http://127.0.0.1:{port}"
        try:
            with tempfile.TemporaryDirectory() as tmp:
                # Mock get_status to return agent_slots
                mock_status = {
                    "state": "RUNNING",
                    "running": True,
                    "healthy": True,
                    "pid": 1234,
                    "host": "127.0.0.1",
                    "port": 8081,
                    "url": "http://127.0.0.1:8081/v1",
                    "model": "test-model",
                    "profile": "swarm6",
                    "swarm_size": 6,
                    "ctx": 65536,
                    "kv_bits": 4,
                    "moe_offload": True,
                    "moe_policy": "hybrid_pin_lru",
                    "moe_budget_gib": 6.0,
                    "backend": "rocm",
                    "agent_slots": {
                        "total": 12,
                        "occupied": 9,
                        "processing": 2,
                        "warm": 7,
                        "available": 3,
                        "is_full": False,
                        "oversubscribed": 0
                    },
                    "slots_processing": 4,
                    "max_batch": 6,
                    "max_agent_slots": 12,
                    "uptime_s": 100.0,
                    "started_at": 1000.0,
                    "vram": {"vram_used_mib": 8000, "vram_total_mib": 16000},
                    "log_file": "/tmp/test.log",
                    "health": {},
                    "saved": {}
                }

                with patch("exl3_rdna4.cli.get_status", return_value=mock_status):
                    # Test GET /api/status
                    with urlopen(f"{base}/api/status", timeout=3) as resp:
                        self.assertEqual(resp.status, 200)
                        data = json.loads(resp.read().decode("utf-8"))
                        self.assertEqual(data["agent_slots"]["total"], 12)
                        self.assertEqual(data["agent_slots"]["occupied"], 9)

                    # Test GET / (index page)
                    with urlopen(f"{base}/", timeout=3) as resp:
                        html = resp.read().decode("utf-8")
                        self.assertIn("agent-slots-bar", html)

                # Mock start_server to check forwarding
                with patch("exl3_rdna4.cli.start_server", return_value={"ok": True}) as mock_start:
                    req = Request(
                        f"{base}/api/start",
                        data=json.dumps({
                            "model_dir": "/models/qwen",
                            "profile": "swarm6",
                            "max_agent_slots": 15,
                            "agent_idle_ttl": 600.0,
                            "enforce_agent_slots": True
                        }).encode("utf-8"),
                        headers={"Content-Type": "application/json"},
                        method="POST",
                    )
                    with urlopen(req, timeout=3) as resp:
                        self.assertEqual(resp.status, 200)
                        data = json.loads(resp.read().decode("utf-8"))
                        self.assertTrue(data["ok"])

                    # Verify forwarding
                    mock_start.assert_called_once()
                    call_args = mock_start.call_args
                    self.assertEqual(call_args[1]["max_agent_slots"], 15)
                    self.assertEqual(call_args[1]["agent_idle_ttl"], 600.0)
                    self.assertTrue(call_args[1]["enforce_agent_slots"])

        finally:
            server.shutdown()
            server.server_close()
            thread.join(timeout=2)

    def test_start_server_resolves_auto_backend_to_cuda(self) -> None:
        fake_torch = unittest.mock.MagicMock()
        fake_torch.version.cuda = "12.8"
        fake_torch.version.hip = None

        with patch.dict("sys.modules", {"torch": fake_torch}), \
             patch("exl3_rdna4.cli.get_status", return_value={"running": False}), \
             patch("exl3_rdna4.cli.subprocess.run") as mock_run:
            mock_run.return_value = unittest.mock.MagicMock(returncode=0)
            res = cli.start_server("/models/qwen", profile="balanced", backend="auto", foreground=True)

        self.assertTrue(res["ok"])
        env = mock_run.call_args.kwargs["env"]
        self.assertEqual(env["EXL3_ROCM_GDN_FUSE_OP3"], "1")
        self.assertNotIn("EXL3_ROCM_FUSED_SHGATE", env)

    def test_get_status_reconciles_vram_from_health_free_vram(self) -> None:
        saved = {"pid": 12345, "host": "127.0.0.1", "port": 8081, "profile": "balanced"}
        health = {"status": "ok", "free_vram_mib": 582}
        with patch("exl3_rdna4.cli._load_state", return_value=saved), \
             patch("exl3_rdna4.cli.is_pid_running", return_value=True), \
             patch("exl3_rdna4.cli._probe_health", return_value=health), \
             patch(
                 "exl3_rdna4.cli.read_gpu_memory_mib",
                 return_value={"vram_total_mib": 16376.0, "vram_used_mib": 2248.0, "vram_free_mib": 14128.0},
             ):
            st = cli.get_status()

        self.assertEqual(st["vram"]["vram_free_mib"], 582.0)
        self.assertEqual(st["vram"]["vram_used_mib"], 15794.0)

    def test_build_serve_command_forwards_gpu_batch_oversubscription(self) -> None:
        cmd = cli.build_serve_command(
            "/models/qwen",
            profile="swarm6",
            gpu_batch_oversubscription=6,
        )
        idx = cmd.index("--gpu-batch-oversubscription")
        self.assertEqual(cmd[idx + 1], "6")

    def test_cli_start_and_restart_preserve_gpu_batch_oversubscription(self) -> None:
        parser = cli.build_parser()
        args = parser.parse_args(
            ["start", "--model-dir", "/models/qwen", "--gpu-batch-oversubscription", "8"]
        )
        self.assertEqual(args.gpu_batch_oversubscription, 8)
        with patch("exl3_rdna4.cli._load_state", return_value={"model_dir": "/models/qwen", "gpu_batch_oversubscription": 8}), \
             patch("exl3_rdna4.cli.stop_server", return_value={"ok": True}), \
             patch("exl3_rdna4.cli.start_server", return_value={"ok": True, "state": "RUNNING"}) as mock_start:
            rc = cli.main(["restart", "--json"])
        self.assertEqual(rc, 0)
        self.assertEqual(mock_start.call_args.kwargs["gpu_batch_oversubscription"], 8)

    def test_gui_capacity_status_and_start_payload(self) -> None:
        server = gui.create_server(host="127.0.0.1", port=0)
        port = server.server_address[1]
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        base = f"http://127.0.0.1:{port}"
        try:
            mock_status = {
                "state": "RUNNING",
                "running": True,
                "healthy": True,
                "pid": 4321,
                "host": "127.0.0.1",
                "port": 8081,
                "url": "http://127.0.0.1:8081/v1",
                "queued_requests": 1,
                "capacity": {
                    "mode": "adaptive",
                    "recommended_agent_slots": 14,
                    "available_agent_slots": 3,
                    "limiting_resource": "host_kv_cache",
                    "pressure_level": "nominal",
                    "deferral_reason": None,
                },
            }
            with patch("exl3_rdna4.cli.get_status", return_value=mock_status):
                with urlopen(f"{base}/api/status", timeout=3) as resp:
                    self.assertEqual(resp.status, 200)
                    data = json.loads(resp.read().decode("utf-8"))
                    self.assertEqual(data["capacity"]["limiting_resource"], "host_kv_cache")
                    self.assertEqual(data["queued_requests"], 1)

                with urlopen(f"{base}/", timeout=3) as resp:
                    html = resp.read().decode("utf-8")
                    self.assertIn("cap-limiting", html)
                    self.assertIn("cap-deferral", html)
                    self.assertIn("f-cpu-cache", html)
                    self.assertIn("f-state-cache", html)

            with patch("exl3_rdna4.cli.start_server", return_value={"ok": True, "state": "RUNNING"}) as mock_start:
                req = Request(
                    f"{base}/api/start",
                    data=json.dumps(
                        {
                            "model_dir": "/models/qwen",
                            "cpu_cache_mib": 0,
                            "state_cache_mib": 2048,
                        }
                    ).encode("utf-8"),
                    headers={"Content-Type": "application/json"},
                    method="POST",
                )
                with urlopen(req, timeout=3) as resp:
                    self.assertEqual(resp.status, 200)
                self.assertEqual(mock_start.call_args.kwargs["cpu_cache_mib"], 0)
                self.assertEqual(mock_start.call_args.kwargs["state_cache_mib"], 2048)
        finally:
            server.shutdown()
            server.server_close()
            thread.join(timeout=2)


if __name__ == "__main__":
    unittest.main()
