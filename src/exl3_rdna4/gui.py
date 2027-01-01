"""Optional lightweight stdlib web GUI for `exl3-ctl gui`.

Zero extra dependencies (uses Python stdlib `http.server.ThreadingHTTPServer`).
Binds to `127.0.0.1` by default and delegates all lifecycle actions to `cli.py`.
"""
from __future__ import annotations

from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
from typing import Any
from urllib.error import HTTPError, URLError
from urllib.parse import parse_qs, urlparse
import webbrowser

from . import cli

_MAX_BODY_BYTES = 1024 * 1024

_INDEX_HTML = """<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>exl3-ctl</title>
<style>
  :root {
    --bg: #0f1115;
    --panel: #161a22;
    --border: #262c38;
    --text: #e6e9ef;
    --muted: #8b94a7;
    --accent: #4c8dff;
    --ok: #2ecc71;
    --off: #e74c3c;
    --warn: #f1c40f;
  }
  * { box-sizing: border-box; }
  body {
    margin: 0;
    padding: 20px;
    background: var(--bg);
    color: var(--text);
    font: 14px/1.45 system-ui, -apple-system, Segoe UI, Roboto, sans-serif;
  }
  .wrap { max-width: 960px; margin: 0 auto; display: grid; gap: 16px; }
  .card {
    background: var(--panel);
    border: 1px solid var(--border);
    border-radius: 10px;
    padding: 16px;
  }
  .row { display: flex; align-items: center; justify-content: space-between; gap: 12px; flex-wrap: wrap; }
  h1 { font-size: 18px; margin: 0; }
  h2 { font-size: 14px; margin: 0 0 12px 0; color: var(--muted); text-transform: uppercase; letter-spacing: .04em; }
  .badge {
    display: inline-block; padding: 3px 10px; border-radius: 999px;
    font-size: 12px; font-weight: 600; background: #2b313e; color: var(--muted);
  }
  .badge.on { background: rgba(46,204,113,.15); color: var(--ok); }
  .badge.off { background: rgba(231,76,60,.15); color: var(--off); }
  .grid { display: grid; grid-template-columns: repeat(auto-fit, minmax(170px, 1fr)); gap: 10px; }
  .kv { background: #11141a; border: 1px solid var(--border); border-radius: 8px; padding: 10px; }
  .kv .k { font-size: 11px; color: var(--muted); text-transform: uppercase; }
  .kv .v { font-size: 14px; margin-top: 2px; word-break: break-all; }
  .bar { height: 8px; background: #232834; border-radius: 999px; overflow: hidden; margin-top: 8px; }
  .bar > div { height: 100%; background: var(--accent); width: 0%; transition: width .25s ease; }
  .bar-warning > div { background: var(--warn); }
  .bar-danger > div { background: var(--off); }
  .form-grid { display: grid; grid-template-columns: repeat(auto-fit, minmax(190px, 1fr)); gap: 10px; }
  label { display: flex; flex-direction: column; gap: 4px; font-size: 12px; color: var(--muted); }
  input, select {
    background: #0d1015; color: var(--text); border: 1px solid var(--border);
    border-radius: 6px; padding: 7px 9px; font: inherit;
  }
  button {
    background: var(--accent); color: #fff; border: 0; border-radius: 6px;
    padding: 8px 14px; font: inherit; font-weight: 600; cursor: pointer;
  }
  button.secondary { background: #262c38; color: var(--text); }
  button.danger { background: #c0392b; }
  button:disabled { opacity: .5; cursor: not-allowed; }
  pre {
    margin: 0; padding: 12px; background: #0b0d11; border: 1px solid var(--border);
    border-radius: 8px; max-height: 240px; overflow: auto; font: 12px/1.4 ui-monospace, SFMono-Regular, Menlo, monospace;
    color: #c6d0e0; white-space: pre-wrap;
  }
  .msg { font-size: 12px; color: var(--warn); min-height: 16px; }
  .chat-log {
    background: #0b0d11; border: 1px solid var(--border); border-radius: 8px;
    padding: 12px; min-height: 200px; max-height: 360px; overflow-y: auto;
    display: flex; flex-direction: column; gap: 10px;
  }
  .chat-empty { color: var(--muted); font-size: 12px; }
  .chat-msg { padding: 8px 11px; border-radius: 8px; white-space: pre-wrap; word-break: break-word; }
  .chat-msg.user { background: #1e2a3f; align-self: flex-end; max-width: 85%; }
  .chat-msg.assistant { background: #141923; border: 1px solid var(--border); align-self: flex-start; max-width: 92%; }
  .chat-msg.error { background: rgba(231,76,60,.12); border: 1px solid rgba(231,76,60,.4); color: #ff9c92; }
  .chat-role { font-size: 10px; text-transform: uppercase; letter-spacing: .04em; color: var(--muted); margin-bottom: 4px; }
  .chat-think { margin-bottom: 6px; font-size: 12px; color: var(--muted); }
  .chat-think summary { cursor: pointer; user-select: none; }
  .chat-think pre { margin-top: 4px; max-height: 160px; font-size: 11px; }
  textarea {
    width: 100%; min-height: 58px; resize: vertical;
    background: #0d1015; color: var(--text); border: 1px solid var(--border);
    border-radius: 6px; padding: 8px 10px; font: inherit;
  }
  .chat-controls { display: flex; align-items: center; justify-content: space-between; gap: 10px; flex-wrap: wrap; margin-top: 8px; }
  .chat-params { display: flex; gap: 8px; align-items: center; flex-wrap: wrap; }
  .chat-params label { flex-direction: row; align-items: center; gap: 5px; }
  .chat-params input { width: 78px; padding: 4px 6px; font-size: 12px; }
</style>
</head>
<body>
<div class="wrap">
  <div class="card">
    <div class="row" style="margin-bottom:12px">
      <h1>exl3-rdna4 Server Control</h1>
      <span id="state-badge" class="badge off">STOPPED</span>
    </div>
    <div class="grid">
      <div class="kv"><div class="k">OpenAI Endpoint</div><div class="v"><span id="url">-</span> <button class="secondary" style="padding:2px 6px;font-size:11px;margin-left:6px" onclick="copyUrl()">Copy</button></div></div>
      <div class="kv"><div class="k">Model</div><div class="v" id="model">-</div></div>
      <div class="kv"><div class="k">Profile</div><div class="v" id="profile">-</div></div>
      <div class="kv"><div class="k">PID / Uptime</div><div class="v" id="pid-uptime">-</div></div>
      <div class="kv"><div class="k">Swarm / Context / KV</div><div class="v" id="geom">-</div></div>
      <div class="kv"><div class="k">MoE Offload</div><div class="v" id="moe">-</div></div>
    </div>
    <div style="margin-top:12px">
      <div class="row" style="font-size:12px;color:var(--muted)">
        <span>VRAM Usage</span>
        <span id="vram-text">-</span>
      </div>
      <div class="bar"><div id="vram-bar"></div></div>
    </div>
    <div style="margin-top:12px">
      <div class="row" style="font-size:12px;color:var(--muted)">
        <span>Agent Slots &amp; Capacity <span id="cap-mode" class="badge" style="margin-left:6px">-</span> <span id="cap-limiting" class="badge" style="margin-left:4px">-</span></span>
        <span id="agent-slots-text">-</span>
      </div>
      <div class="bar" id="agent-slots-bar-wrap"><div id="agent-slots-bar"></div></div>
      <div class="row" style="font-size:11px;color:var(--muted);margin-top:6px">
        <span id="cap-context-text">-</span>
        <span id="cap-ram-text">-</span>
      </div>
      <div id="cap-deferral" style="display:none;margin-top:6px;padding:6px 8px;border-radius:6px;background:rgba(245,158,11,0.15);color:#fbbf24;font-size:12px"></div>
    </div>
  </div>

  <div class="card">
    <h2>Controls</h2>
    <div class="form-grid">
      <label style="grid-column: span 2">Model Directory<input id="f-model" placeholder="/path/to/exl3-model"></label>
      <label>Profile<select id="f-profile"><option value="auto">auto</option></select></label>
      <label>Server Port<input id="f-port" type="number" value="8081" min="1" max="65535"></label>
      <label>Swarm Size<input id="f-swarm" type="number" placeholder="profile default" min="1"></label>
      <label>Context Tokens<input id="f-ctx" type="number" placeholder="profile default" min="1024"></label>
      <label>KV Bits<select id="f-kv"><option value="">default</option><option value="2">Q2</option><option value="3">Q3</option><option value="4">Q4</option><option value="8">Q8</option><option value="16">FP16</option></select></label>
      <label>MoE Policy<input id="f-moe-policy" placeholder="none / hybrid_pin_lru"></label>
      <label>MoE VRAM Budget (GiB)<input id="f-moe-budget" type="number" step="0.25" placeholder="default" min="0"></label>
      <label>Max Agent Slots<input id="f-agent-slots" type="number" placeholder="auto (adaptive)" min="0"></label>
      <label>Agent Idle TTL (s)<input id="f-agent-ttl" type="number" placeholder="180" min="1"></label>
      <label>Enforce Agent Cap<select id="f-enforce-agents"><option value="false">report-only</option><option value="true">enforce (429)</option></select></label>
      <label>Host KV Cache (MiB)<input id="f-cpu-cache" type="number" placeholder="profile / 0=auto" min="0"></label>
      <label>Host State Cache (MiB)<input id="f-state-cache" type="number" placeholder="profile / 0=auto" min="0"></label>
    </div>
    <div class="row" style="margin-top:12px">
      <div style="display:flex;gap:8px;flex-wrap:wrap">
        <button id="btn-start" onclick="startServer()">Start</button>
        <button id="btn-restart" class="secondary" onclick="restartServer()">Restart</button>
        <button id="btn-stop" class="danger" onclick="stopServer()">Stop</button>
      </div>
      <div id="action-msg" class="msg"></div>
    </div>
  </div>

  <div class="card">
    <div class="row" style="margin-bottom:8px">
      <h2 style="margin:0">Chat</h2>
      <span id="chat-status" class="msg"></span>
    </div>
    <div id="chat-log" class="chat-log">
      <div class="chat-empty">Send a message to chat with the running local server.</div>
    </div>
    <div style="margin-top:10px">
      <textarea id="chat-input" placeholder="Type a message... (Enter to send, Shift+Enter for newline)"></textarea>
      <div class="chat-controls">
        <div class="chat-params">
          <label>Temp<input id="chat-temp" type="number" step="0.1" min="0" max="2" value="0.7"></label>
          <label>Max tokens<input id="chat-max-tokens" type="number" step="64" min="1" max="32768" value="1024"></label>
        </div>
        <div style="display:flex;gap:8px">
          <button id="btn-chat-clear" class="secondary" onclick="clearChat()">Clear</button>
          <button id="btn-chat-send" onclick="sendChat()">Send</button>
        </div>
      </div>
    </div>
  </div>

  <div class="card">
    <div class="row" style="margin-bottom:8px">
      <h2 style="margin:0">Server Logs (tail)</h2>
      <button class="secondary" style="padding:4px 8px;font-size:12px" onclick="refreshLogs()">Refresh</button>
    </div>
    <pre id="logs">(no logs yet)</pre>
  </div>
</div>
<script>
const $ = (id) => document.getElementById(id);

function payloadFromForm() {
  const num = (v) => v === "" ? null : Number(v);
  return {
    model_dir: $("f-model").value.trim(),
    profile: $("f-profile").value || "auto",
    port: num($("f-port").value) || 8081,
    swarm_size: num($("f-swarm").value),
    ctx: num($("f-ctx").value),
    kv_bits: num($("f-kv").value),
    moe_policy: $("f-moe-policy").value.trim() || null,
    moe_budget_gib: num($("f-moe-budget").value),
    max_agent_slots: num($("f-agent-slots").value),
    agent_idle_ttl: num($("f-agent-ttl").value),
    enforce_agent_slots: $("f-enforce-agents").value === "true",
    cpu_cache_mib: num($("f-cpu-cache").value),
    state_cache_mib: num($("f-state-cache").value),
  };
}

function fmtUptime(s) {
  if (s == null) return "-";
  s = Math.round(s);
  const h = Math.floor(s / 3600), m = Math.floor((s % 3600) / 60), sec = s % 60;
  if (h) return `${h}h ${m}m ${sec}s`;
  if (m) return `${m}m ${sec}s`;
  return `${sec}s`;
}

async function copyUrl() {
  const txt = $("url").textContent;
  if (!txt || txt === "-") return;
  try { await navigator.clipboard.writeText(txt); $("action-msg").textContent = "Copied URL."; }
  catch (_) { $("action-msg").textContent = "Copy failed."; }
}

async function loadProfiles() {
  const r = await fetch("/api/profiles");
  if (!r.ok) return;
  const list = await r.json();
  const sel = $("f-profile");
  sel.innerHTML = '<option value="auto">auto</option>';
  for (const p of list) {
    const opt = document.createElement("option");
    opt.value = p.name;
    opt.textContent = `${p.name} (${p.max_batch}x, Q${p.kv_bits}, ${p.ctx})`;
    sel.appendChild(opt);
  }
}

async function refreshStatus() {
  const r = await fetch("/api/status");
  if (!r.ok) return;
  const s = await r.json();
  const badge = $("state-badge");
  badge.textContent = s.state || (s.running ? "RUNNING" : "STOPPED");
  badge.className = "badge " + (s.running ? "on" : "off");
  $("url").textContent = s.url || "-";
  $("model").textContent = s.model || "-";
  $("profile").textContent = s.profile || "-";
  $("pid-uptime").textContent = `${s.pid ?? "-"} / ${fmtUptime(s.uptime_s)}`;
  $("geom").textContent = `${s.swarm_size ?? "-"} / ${s.ctx ?? "-"} / ${s.kv_bits ? "Q" + s.kv_bits : "-"}`;
  $("moe").textContent = s.moe_offload === true
    ? `on (${s.moe_policy || "hybrid"}${s.moe_budget_gib ? ", " + s.moe_budget_gib + " GiB" : ""})`
    : (s.moe_offload === false ? "off" : (s.moe_policy || "-"));

  const v = s.vram || {};
  if (v.vram_used_mib != null && v.vram_total_mib) {
    const pct = Math.min(100, Math.max(0, (v.vram_used_mib / v.vram_total_mib) * 100));
    $("vram-text").textContent = `${v.vram_used_mib.toFixed(0)} / ${v.vram_total_mib.toFixed(0)} MiB (${pct.toFixed(0)}%)`;
    $("vram-bar").style.width = `${pct}%`;
  } else {
    $("vram-text").textContent = "-";
    $("vram-bar").style.width = "0%";
  }

  const a = s.agent_slots;
  const cap = s.capacity;
  if (a && a.total) {
    const pct = Math.min(100, Math.max(0, (a.occupied / a.total) * 100));
    let status = `${a.occupied} / ${a.total} occupied (${a.processing} processing, ${a.warm} warm, ${a.available} free)`;
    if (cap && cap.recommended_agent_slots != null) {
      status += ` | rec=${cap.recommended_agent_slots}`;
    }
    if (a.oversubscribed > 0) status += ` [OVERSUBSCRIBED +${a.oversubscribed}]`;
    else if (a.is_full) status += ` [FULL]`;
    $("agent-slots-text").textContent = status;
    $("agent-slots-bar").style.width = `${pct}%`;
    $("agent-slots-bar-wrap").className = a.oversubscribed > 0 ? "bar bar-danger" : (a.is_full ? "bar bar-warning" : "bar");
  } else {
    $("agent-slots-text").textContent = "-";
    $("agent-slots-bar").style.width = "0%";
    $("agent-slots-bar-wrap").className = "bar";
  }

  if (cap) {
    $("cap-mode").textContent = cap.mode || "adaptive";
    $("cap-mode").className = "badge " + (cap.mode === "adaptive" ? "on" : "off");
    $("cap-limiting").textContent = cap.limiting_resource ? `limit: ${cap.limiting_resource}` : "-";
    const curMib = cap.current_context_mib != null ? cap.current_context_mib.toFixed(0) : "-";
    const projMib = cap.projected_context_mib != null ? cap.projected_context_mib.toFixed(0) : "-";
    const ramRes = cap.ram_resident_agents ?? 0;
    const queued = cap.queued_requests ?? s.queued_requests ?? 0;
    $("cap-context-text").textContent = `Context: ${curMib} -> ${projMib} MiB | RAM-resident: ${ramRes}, queued: ${queued}`;
    const hw = cap.hardware || {};
    if (hw.ram_available_mib != null && hw.ram_total_mib != null) {
      $("cap-ram-text").textContent = `System RAM free: ${hw.ram_available_mib.toFixed(0)} / ${hw.ram_total_mib.toFixed(0)} MiB`;
    } else {
      $("cap-ram-text").textContent = "";
    }
    const defEl = $("cap-deferral");
    if (cap.deferral_reason || (cap.pressure_level && cap.pressure_level !== "nominal")) {
      const parts = [];
      if (cap.pressure_level && cap.pressure_level !== "nominal") parts.push(`Pressure: ${cap.pressure_level}`);
      if (cap.deferral_reason) parts.push(`Deferral: ${cap.deferral_reason}`);
      defEl.textContent = parts.join(" | ");
      defEl.style.display = "block";
    } else {
      defEl.style.display = "none";
      defEl.textContent = "";
    }
  } else {
    $("cap-mode").textContent = "-";
    $("cap-mode").className = "badge";
    $("cap-limiting").textContent = "-";
    $("cap-context-text").textContent = "-";
    $("cap-ram-text").textContent = "";
    $("cap-deferral").style.display = "none";
    $("cap-deferral").textContent = "";
  }

  if (!$("f-model").value && s.model_dir) $("f-model").value = s.model_dir;
}

async function refreshLogs() {
  const r = await fetch("/api/logs?tail=80");
  if (!r.ok) return;
  const data = await r.json();
  $("logs").textContent = data.logs || "(no logs yet)";
}

async function startServer() {
  $("action-msg").textContent = "Starting...";
  const r = await fetch("/api/start", {
    method: "POST",
    headers: {"Content-Type": "application/json"},
    body: JSON.stringify(payloadFromForm()),
  });
  const data = await r.json();
  $("action-msg").textContent = data.error || (data.ok ? "Started." : "Failed to start.");
  await refreshStatus();
  await refreshLogs();
}

async function stopServer() {
  $("action-msg").textContent = "Stopping...";
  const r = await fetch("/api/stop", {
    method: "POST",
    headers: {"Content-Type": "application/json"},
    body: JSON.stringify({}),
  });
  const data = await r.json();
  $("action-msg").textContent = data.message || (data.ok ? "Stopped." : "Failed to stop.");
  await refreshStatus();
}

async function restartServer() {
  $("action-msg").textContent = "Restarting...";
  await fetch("/api/stop", {method: "POST", headers: {"Content-Type": "application/json"}, body: "{}"});
  await startServer();
}

const chatHistory = [];
let chatBusy = false;

function appendChatBubble(role, text, reasoning) {
  const log = $("chat-log");
  const empty = log.querySelector(".chat-empty");
  if (empty) empty.remove();
  const wrap = document.createElement("div");
  wrap.className = "chat-msg " + role;
  const label = document.createElement("div");
  label.className = "chat-role";
  label.textContent = role === "user" ? "You" : (role === "assistant" ? "Assistant" : "Error");
  wrap.appendChild(label);
  if (reasoning) {
    const det = document.createElement("details");
    det.className = "chat-think";
    const sum = document.createElement("summary");
    sum.textContent = "Reasoning";
    const pre = document.createElement("pre");
    pre.textContent = reasoning;
    det.appendChild(sum);
    det.appendChild(pre);
    wrap.appendChild(det);
  }
  const body = document.createElement("div");
  body.textContent = text;
  wrap.appendChild(body);
  log.appendChild(wrap);
  log.scrollTop = log.scrollHeight;
}

function clearChat() {
  chatHistory.length = 0;
  const log = $("chat-log");
  log.innerHTML = "";
  const empty = document.createElement("div");
  empty.className = "chat-empty";
  empty.textContent = "Send a message to chat with the running local server.";
  log.appendChild(empty);
  $("chat-status").textContent = "";
}

async function sendChat() {
  if (chatBusy) return;
  const input = $("chat-input");
  const text = input.value.trim();
  if (!text) return;
  const temp = Number($("chat-temp").value);
  const maxTokens = Number($("chat-max-tokens").value);
  chatHistory.push({role: "user", content: text});
  appendChatBubble("user", text, "");
  input.value = "";
  chatBusy = true;
  $("btn-chat-send").disabled = true;
  $("chat-status").textContent = "Generating...";
  try {
    const r = await fetch("/api/chat", {
      method: "POST",
      headers: {"Content-Type": "application/json"},
      body: JSON.stringify({
        messages: chatHistory,
        temperature: Number.isFinite(temp) ? temp : 0.7,
        max_tokens: Number.isFinite(maxTokens) && maxTokens > 0 ? Math.round(maxTokens) : 1024,
      }),
    });
    const data = await r.json();
    if (!r.ok || data.error) {
      chatHistory.pop();
      appendChatBubble("error", data.error || ("HTTP " + r.status), "");
      $("chat-status").textContent = "Error";
    } else {
      const reply = data.content || "";
      const reasoning = data.reasoning_content || "";
      chatHistory.push({role: "assistant", content: reply || reasoning});
      appendChatBubble("assistant", reply, reasoning);
      $("chat-status").textContent = data.model ? `Model: ${data.model}` : "";
    }
  } catch (err) {
    chatHistory.pop();
    appendChatBubble("error", String(err), "");
    $("chat-status").textContent = "Request failed";
  } finally {
    chatBusy = false;
    $("btn-chat-send").disabled = false;
    input.focus();
  }
}

$("chat-input").addEventListener("keydown", (ev) => {
  if (ev.key === "Enter" && !ev.shiftKey) {
    ev.preventDefault();
    sendChat();
  }
});

loadProfiles().then(() => {
  refreshStatus();
  refreshLogs();
  setInterval(refreshStatus, 2500);
  setInterval(refreshLogs, 5000);
});
</script>
</body>
</html>
"""


def _opt_int(value: Any, name: str) -> int | None:
    if value is None or value == "":
        return None
    if isinstance(value, bool):
        raise ValueError(f"{name} must be an integer")
    try:
        return int(value)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{name} must be an integer") from exc


def _opt_float(value: Any, name: str) -> float | None:
    if value is None or value == "":
        return None
    if isinstance(value, bool):
        raise ValueError(f"{name} must be a number")
    try:
        return float(value)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{name} must be a number") from exc


def _opt_str(value: Any, name: str) -> str | None:
    if value is None:
        return None
    if not isinstance(value, str):
        raise ValueError(f"{name} must be a string")
    stripped = value.strip()
    return stripped or None


class GuiHandler(BaseHTTPRequestHandler):
    """Minimal stdlib HTTP request handler for the optional local web GUI."""

    def log_message(self, format: str, *args: Any) -> None:  # noqa: A002
        return

    def _send_json(self, payload: Any, status: int = 200) -> None:
        raw = json.dumps(payload).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(raw)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(raw)

    def _send_html(self, html: str) -> None:
        raw = html.encode("utf-8")
        self.send_response(HTTPStatus.OK)
        self.send_header("Content-Type", "text/html; charset=utf-8")
        self.send_header("Content-Length", str(len(raw)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(raw)

    def _read_json_body(self) -> dict[str, Any]:
        length_header = self.headers.get("Content-Length", "0")
        try:
            length = int(length_header)
        except ValueError as exc:
            raise ValueError("Invalid Content-Length header") from exc
        if length < 0 or length > _MAX_BODY_BYTES:
            raise ValueError("Request body size out of bounds")
        if length == 0:
            return {}
        raw = self.rfile.read(length)
        data = json.loads(raw.decode("utf-8"))
        if not isinstance(data, dict):
            raise ValueError("JSON body must be an object")
        return data

    def do_GET(self) -> None:  # noqa: N802
        parsed = urlparse(self.path)
        path = parsed.path

        if path == "/" or path == "/index.html":
            self._send_html(_INDEX_HTML)
            return
        if path == "/api/status":
            self._send_json(cli.get_status())
            return
        if path == "/api/profiles":
            self._send_json(cli.list_profiles_data())
            return
        if path == "/api/logs":
            qs = parse_qs(parsed.query)
            try:
                tail = int(qs.get("tail", ["80"])[0])
            except ValueError:
                tail = 80
            tail = max(1, min(2000, tail))
            self._send_json({"logs": cli.read_logs(tail=tail)})
            return

        self._send_json({"error": "Not found"}, status=HTTPStatus.NOT_FOUND)

    def do_POST(self) -> None:  # noqa: N802
        path = urlparse(self.path).path
        try:
            body = self._read_json_body()
        except (ValueError, UnicodeDecodeError, json.JSONDecodeError) as exc:
            self._send_json({"ok": False, "error": str(exc)}, status=HTTPStatus.BAD_REQUEST)
            return

        if path == "/api/start":
            try:
                model_dir = _opt_str(body.get("model_dir"), "model_dir")
                if not model_dir:
                    raise ValueError("model_dir is required")
                profile = _opt_str(body.get("profile"), "profile") or "auto"
                host = _opt_str(body.get("host"), "host") or "127.0.0.1"
                port = _opt_int(body.get("port"), "port")
                if port is None:
                    port = 8081
                if not (1 <= port <= 65535):
                    raise ValueError("port must be between 1 and 65535")
                swarm_size = _opt_int(body.get("swarm_size"), "swarm_size")
                ctx = _opt_int(body.get("ctx"), "ctx")
                kv_bits = _opt_int(body.get("kv_bits"), "kv_bits")
                if kv_bits is not None and kv_bits not in (2, 3, 4, 8, 16):
                    raise ValueError("kv_bits must be one of 2, 3, 4, 8, 16")
                moe_policy = _opt_str(body.get("moe_policy"), "moe_policy")
                moe_budget_gib = _opt_float(body.get("moe_budget_gib"), "moe_budget_gib")
                backend = _opt_str(body.get("backend"), "backend") or "auto"
                model_name = _opt_str(body.get("model_name"), "model_name")
                max_agent_slots = _opt_int(body.get("max_agent_slots"), "max_agent_slots")
                agent_idle_ttl = _opt_float(body.get("agent_idle_ttl"), "agent_idle_ttl")
                enforce_agent_slots = bool(body.get("enforce_agent_slots", False))
                cpu_cache_mib = _opt_int(body.get("cpu_cache_mib"), "cpu_cache_mib")
                state_cache_mib = _opt_int(body.get("state_cache_mib"), "state_cache_mib")
            except ValueError as exc:
                self._send_json({"ok": False, "error": str(exc)}, status=HTTPStatus.BAD_REQUEST)
                return

            result = cli.start_server(
                model_dir,
                profile=profile,
                swarm_size=swarm_size,
                ctx=ctx,
                kv_bits=kv_bits,
                moe_policy=moe_policy,
                moe_budget_gib=moe_budget_gib,
                host=host,
                port=port,
                backend=backend,
                model_name=model_name,
                max_agent_slots=max_agent_slots,
                agent_idle_ttl=agent_idle_ttl,
                enforce_agent_slots=enforce_agent_slots,
                cpu_cache_mib=cpu_cache_mib,
                state_cache_mib=state_cache_mib,
                foreground=False,
                wait=False,
            )
            code = HTTPStatus.OK if result.get("ok") else HTTPStatus.CONFLICT
            self._send_json(result, status=code)
            return

        if path == "/api/stop":
            force = bool(body.get("force", False))
            result = cli.stop_server(force=force)
            self._send_json(result, status=HTTPStatus.OK if result.get("ok") else HTTPStatus.INTERNAL_SERVER_ERROR)
            return

        if path == "/api/chat":
            try:
                messages = body.get("messages")
                if not isinstance(messages, list) or not messages:
                    raise ValueError("messages must be a non-empty list")
                for idx, msg in enumerate(messages):
                    if not isinstance(msg, dict) or not isinstance(msg.get("role"), str):
                        raise ValueError(f"messages[{idx}] must be an object with a string role")
                model = _opt_str(body.get("model"), "model")
                temperature = _opt_float(body.get("temperature"), "temperature")
                if temperature is None:
                    temperature = 0.7
                max_tokens = _opt_int(body.get("max_tokens"), "max_tokens")
                if max_tokens is None:
                    max_tokens = 1024
                if max_tokens < 1:
                    raise ValueError("max_tokens must be >= 1")
            except ValueError as exc:
                self._send_json({"error": str(exc)}, status=HTTPStatus.BAD_REQUEST)
                return

            port = cli._resolve_chat_port(None)
            try:
                result = cli.chat_completion(
                    messages,
                    host="127.0.0.1",
                    port=port,
                    model=model,
                    temperature=temperature,
                    max_tokens=max_tokens,
                    stream=False,
                    timeout=300.0,
                )
            except HTTPError as exc:
                detail = ""
                try:
                    detail = exc.read().decode("utf-8", errors="replace").strip()
                except OSError:
                    pass
                self._send_json(
                    {"error": detail or f"Upstream server returned HTTP {exc.code}"},
                    status=HTTPStatus.BAD_GATEWAY,
                )
                return
            except (URLError, OSError, TimeoutError):
                self._send_json(
                    {"error": f"Server is not running or unreachable at http://127.0.0.1:{port}/v1"},
                    status=HTTPStatus.SERVICE_UNAVAILABLE,
                )
                return
            except (ValueError, json.JSONDecodeError) as exc:
                self._send_json(
                    {"error": f"Invalid response from server: {exc}"},
                    status=HTTPStatus.BAD_GATEWAY,
                )
                return

            self._send_json(result, status=HTTPStatus.OK)
            return

        self._send_json({"error": "Not found"}, status=HTTPStatus.NOT_FOUND)


def create_server(host: str = "127.0.0.1", port: int = 5050) -> ThreadingHTTPServer:
    """Create the local ThreadingHTTPServer instance without starting the loop."""
    return ThreadingHTTPServer((host, int(port)), GuiHandler)


def run_gui(host: str = "127.0.0.1", port: int = 5050, open_browser: bool = False) -> int:
    """Start the optional local web GUI until interrupted."""
    server = create_server(host=host, port=port)
    bind_host, bind_port = server.server_address[:2]
    display_host = "127.0.0.1" if bind_host in ("0.0.0.0", "::", "") else bind_host
    url = f"http://{display_host}:{bind_port}/"
    print(f"exl3-ctl GUI listening on {url}")
    if open_browser:
        webbrowser.open(url)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()
    return 0
