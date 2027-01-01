"""CPU unit tests for exl3_rdna4.cli, exl3_rdna4.gui, and serve.py swarm-size hooks."""
from __future__ import annotations

import io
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
from exl3_rdna4.serve import EngineRuntime, parse_args


class CliStateAndHelpersTests(unittest.TestCase):
    def test_get_state_dir_respects_env_var(self):
        with tempfile.TemporaryDirectory() as tmp:
            with patch.dict(os.environ, {"EXL3_STATE_DIR": tmp}):
                self.assertEqual(cli.get_state_dir(), Path(tmp))

    def test_build_serve_command_forwards_swarm_size_and_overrides(self):
        cmd = cli.build_serve_command(
            "/models/qwen",
            profile="swarm6",
            swarm_size=6,
            ctx=65536,
            kv_bits=2,
            moe_policy="hybrid_pin_lru",
            moe_budget_gib=6.75,
            host="127.0.0.1",
            port=5123,
            backend="rocm",
            model_name="qwen-test",
        )
        self.assertIn("exl3_rdna4.serve", cmd)
        self.assertEqual(cmd[cmd.index("--model-dir") + 1], "/models/qwen")
        self.assertEqual(cmd[cmd.index("--profile") + 1], "swarm6")
        self.assertEqual(cmd[cmd.index("--swarm-size") + 1], "6")
        self.assertEqual(cmd[cmd.index("--ctx") + 1], "65536")
        self.assertEqual(cmd[cmd.index("--kv-bits") + 1], "2")
        self.assertEqual(cmd[cmd.index("--moe-policy") + 1], "hybrid_pin_lru")
        self.assertEqual(cmd[cmd.index("--moe-budget-gib") + 1], "6.75")
        self.assertEqual(cmd[cmd.index("--port") + 1], "5123")
        self.assertEqual(cmd[cmd.index("--model-name") + 1], "qwen-test")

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
                self.assertEqual(info["url"], "http://127.0.0.1:5000/v1")

                summary = cli.format_status_summary(info)
                self.assertIn("STOPPED", summary)
                self.assertIn("http://127.0.0.1:5000/v1", summary)

                buf = io.StringIO()
                with patch.dict(os.environ, {"EXL3_STATE_DIR": tmp}):
                    with patch("exl3_rdna4.cli.read_gpu_memory_mib", return_value={}):
                        with patch("sys.stdout", buf):
                            rc = cli.main(["status", "--json"])
                self.assertEqual(rc, 0)
                parsed = json.loads(buf.getvalue())
                self.assertEqual(parsed["state"], "STOPPED")

    def test_status_mocked_running_with_health(self):
        with tempfile.TemporaryDirectory() as tmp:
            state = {
                "pid": 4242,
                "host": "127.0.0.1",
                "port": 5001,
                "model_dir": "/models/qwen",
                "profile": "balanced",
                "swarm_size": 4,
            }
            Path(tmp, "server.json").write_text(json.dumps(state), encoding="utf-8")
            health = {
                "status": "ok",
                "model": "qwen-live",
                "profile": "balanced",
                "swarm_size": 4,
                "ctx": 49152,
                "kv_bits": 4,
                "moe_offload": True,
                "moe_policy": "hybrid_pin_lru",
                "moe_budget_gib": 6.5,
                "uptime_s": 123.4,
                "vram": {"vram_used_mib": 10240.0, "vram_total_mib": 16304.0},
            }
            with patch.dict(os.environ, {"EXL3_STATE_DIR": tmp}):
                with patch("exl3_rdna4.cli.is_pid_running", return_value=True):
                    with patch("exl3_rdna4.cli._probe_health", return_value=health):
                        info = cli.get_status()

            self.assertTrue(info["running"])
            self.assertTrue(info["healthy"])
            self.assertEqual(info["state"], "RUNNING")
            self.assertEqual(info["model"], "qwen-live")
            self.assertEqual(info["swarm_size"], 4)
            self.assertEqual(info["uptime_s"], 123.4)
            summary = cli.format_status_summary(info)
            self.assertIn("RUNNING", summary)
            self.assertIn("10240 / 16304 MiB", summary)
            self.assertIn("hybrid_pin_lru", summary)

    def test_start_and_stop_mocked_subprocess(self):
        with tempfile.TemporaryDirectory() as tmp:
            fake_proc = MagicMock()
            fake_proc.pid = 9876
            fake_proc.poll.return_value = None
            health = {
                "status": "ok",
                "model": "my-model",
                "profile": "swarm6",
                "swarm_size": 6,
                "ctx": 458752,
                "kv_bits": 2,
                "moe_offload": True,
                "moe_policy": "hybrid_pin_lru",
                "moe_budget_gib": 6.75,
                "uptime_s": 1.2,
                "vram": {},
            }

            with patch.dict(os.environ, {"EXL3_STATE_DIR": tmp}):
                with patch("exl3_rdna4.cli.subprocess.Popen", return_value=fake_proc) as mock_popen:
                    with patch("exl3_rdna4.cli.is_pid_running", return_value=True):
                        with patch("exl3_rdna4.cli._probe_health", return_value=health):
                            res = cli.start_server(
                                "/models/my-model",
                                profile="swarm6",
                                swarm_size=6,
                                port=5055,
                                wait=True,
                                wait_timeout=2.0,
                            )

                self.assertTrue(res["ok"])
                self.assertTrue(res["ready"])
                self.assertEqual(res["pid"], 9876)
                launched_cmd = mock_popen.call_args.args[0]
                self.assertIn("--swarm-size", launched_cmd)
                self.assertEqual(launched_cmd[launched_cmd.index("--swarm-size") + 1], "6")
                self.assertTrue(Path(tmp, "server.json").is_file())

                with patch("exl3_rdna4.cli.is_pid_running", side_effect=[True, False]):
                    with patch("exl3_rdna4.cli.terminate_pid", return_value=True) as mock_term:
                        stop_res = cli.stop_server(force=False)
                self.assertTrue(stop_res["ok"])
                self.assertTrue(stop_res["stopped"])
                mock_term.assert_called_once_with(9876, force=False)
                self.assertFalse(Path(tmp, "server.json").exists())

    def test_start_refuses_when_already_running(self):
        with tempfile.TemporaryDirectory() as tmp:
            Path(tmp, "server.json").write_text(
                json.dumps({"pid": 1111, "host": "127.0.0.1", "port": 5000}),
                encoding="utf-8",
            )
            with patch.dict(os.environ, {"EXL3_STATE_DIR": tmp}):
                with patch("exl3_rdna4.cli.is_pid_running", return_value=True):
                    with patch("exl3_rdna4.cli._probe_health", return_value=None):
                        with patch("exl3_rdna4.cli.read_gpu_memory_mib", return_value={}):
                            res = cli.start_server("/models/x", wait=False)
            self.assertFalse(res["ok"])
            self.assertIn("already running", res["error"])

    def test_serve_parse_args_and_runtime_swarm_size(self):
        args = parse_args(["--model-dir", "/models/qwen", "--swarm-size", "6"])
        self.assertEqual(args.swarm_size, 6)
        args_alias = parse_args(["--model-dir", "/models/qwen", "--max-batch", "4"])
        self.assertEqual(args_alias.swarm_size, 4)

        rt = EngineRuntime("/models/qwen", PROFILES["long"], swarm_size=4)
        self.assertEqual(rt.max_batch, 4)
        self.assertEqual(rt.draft_max_rows, 16)
        self.assertIsInstance(rt.started_at, float)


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

                        with urlopen(f"{base}/api/status", timeout=3) as resp:
                            self.assertEqual(resp.status, 200)
                            status = json.loads(resp.read().decode("utf-8"))
                            self.assertEqual(status["state"], "STOPPED")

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


if __name__ == "__main__":
    unittest.main()
