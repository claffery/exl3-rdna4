# Windows 11 Release Candidate Guide

`exl3-rdna4` provides an experimental Windows 11 Release Candidate installer and GitHub Actions wheel builds for both:

- **AMD Radeon RX 9070 XT** (`gfx1201`, 16 GiB VRAM) — ROCm `10.0.0` / PyTorch `2.13.0+rocm10.0.0`
- **NVIDIA GeForce RTX 4070 Ti / RTX 4070 Ti SUPER** (`sm_89`, 12–16 GiB VRAM) — CUDA `12.8` / PyTorch `2.11.0+cu128`

> **⚠️ EXPERIMENTAL PREVIEW:** Windows 11 support is an early preview:
> - **NVIDIA RTX 4070 Ti SUPER (`sm_89`, 16 GiB):** Smoke-tested on physical Windows 11 hardware (driver 595.79, `Qwen4-35B-A3B-EXL3-v3-16GB` loaded in 22s, `/health` OK, live `/v1/chat/completions` verified).
> - **AMD Radeon RX 9070 XT (`gfx1201`, 16 GiB) on Windows 11:** Built on headless `windows-2022` CI runners and **not yet validated on physical Windows GPUs**. All measured benchmark numbers in this repository are from Linux 7.4 on RX 9070 XT.

---

## Prerequisites

- **OS:** Windows 11 (x64)
- **Python:** **Python 3.12 (64-bit x64)** with `py -3.12` or `python` on `PATH`
- **Path requirement:** Clone the repository and place your virtual environment in paths **without spaces** (for example, `C:\src\exl3-rdna4`). Ninja and HIPCC/CUDA toolchains on Windows do not handle spaces reliably.
- **GPU Drivers:**
  - **RX 9070 XT:** AMD Software: Adrenalin Edition **26.2.2+**
  - **RTX 4070 Ti:** NVIDIA Game Ready / Studio driver supporting **CUDA 12.8+**
- **Source builds only:** Visual Studio 2022 Build Tools with the **Desktop development with C++** workload (not required if a matching prebuilt wheel exists in the release).

---

## One-Command Install (PowerShell)

Open PowerShell inside your checkout (no spaces in path) and run:

```powershell
powershell -ExecutionPolicy Bypass -File scripts\install_windows.ps1
```

The installer will automatically:

1. Reject paths containing spaces and verify Python 3.12 x64.
2. Auto-detect your GPU via `Win32_VideoController` (`RX 9070` / `Radeon RX 90` → `9070xt`, `RTX 4070` / `NVIDIA` → `4070ti`).
3. Create `.venv` and upgrade `pip`, `wheel`, `setuptools`, and `ninja`.
4. Install the matching PyTorch build **and all ExLlamaV3 `v1.7.1` Python runtime dependencies** automatically:
   - `tokenizers>=0.21.1`, `numpy>=2.1.0`, `rich`, `typing_extensions`, `safetensors>=0.3.2`, `ninja`, `pillow`, `pyyaml`, `marisa_trie`, `pydantic`, `llguidance>=1.7.0`
   - Note: the built-in `exl3-rdna4-server` uses Python stdlib HTTP (`http.server.ThreadingHTTPServer`) and needs no FastAPI/Uvicorn dependency.
   - On **RTX 4070 Ti (`cu128`)**: also installs `triton-windows`.
   - On **RX 9070 XT (`rocm10.0.0`)**: installs from AMD's `whl-next` index (`torch[device-gfx1201]==2.13.0+rocm10.0.0`, `rocm[libraries,devel,device-gfx1201]==10.0.0`), runs `python -m rocm_sdk init`, and intentionally **skips** CUDA-only PyPI `triton-windows` to avoid conflicts with ROCm.
5. Download and install the matching prebuilt patched `exllamav3` wheel from the release tag (`--no-deps`, so it never overwrites your PyTorch/Triton stack). If no matching wheel is published or you pass `-BuildFromSource`, it falls back to building from source.
6. Install `exl3-rdna4` in editable mode (`--no-build-isolation --no-deps -e .`) and run `scripts/verify_install.py --check-gpu`.

### Common Installer Flags

```powershell
# Explicitly select GPU
powershell -ExecutionPolicy Bypass -File scripts\install_windows.ps1 -Gpu 9070xt
powershell -ExecutionPolicy Bypass -File scripts\install_windows.ps1 -Gpu 4070ti

# Use a custom venv path (must not contain spaces)
powershell -ExecutionPolicy Bypass -File scripts\install_windows.ps1 -VenvDir C:\venvs\exl3-rdna4

# Force building patched ExLlamaV3 from source
powershell -ExecutionPolicy Bypass -File scripts\install_windows.ps1 -BuildFromSource

# Skip GPU verification check
powershell -ExecutionPolicy Bypass -File scripts\install_windows.ps1 -SkipVerify
```

## Built-in OpenAI-Compatible Server (`exl3-rdna4-server` & `exl3-ctl`)

`exl3-rdna4-server` (`python -m exl3_rdna4.server`, zero extra dependencies) is a full production-grade, OpenAI/Open WebUI-compatible continuous-batching server using Python stdlib HTTP. It supports Qwen4 tool calling, reasoning, `--vision-pinned`, JSON schema grammar, and `streaming_load`, and natively integrates `MoEExpertResidencyManager` (required for 35B MoE offloading on 12 GiB RTX 4070 Ti or 320K–512K / 448K `swarm6` on 16 GiB RX 9070 XT), async `gdn_restore`, and `AdaptiveSpeculativeController`. It exposes `/v1/chat/completions`, `/v1/completions`, `/v1/models`, `/health`, `/slots`, `/props`, `/metrics`, and `/v1/exl3/telemetry`.

The easiest way to run the server is via the `exl3-ctl` workflow CLI, which wraps `python -m exl3_rdna4.server` with process management, logging, and profile awareness. It defaults to CLI-only mode (no GUI unless you explicitly opt in with `--gui`):

```powershell
# Start the server with a named profile
exl3-ctl start --profile auto --swarm-size 6 --ctx 320000

# Interactive streaming chat REPL (no extra tools required)
exl3-ctl chat

# Check server status
exl3-ctl status

# View server logs
exl3-ctl logs

# Restart the server
exl3-ctl restart

# Stop the server
exl3-ctl stop

# List available profiles
exl3-ctl profiles

# Opt-in web GUI with built-in browser chat box (no Open WebUI required)
exl3-ctl gui --profile swarm6
```

**Workflow scripting flags** for `exl3-ctl start`:

| Flag | Purpose |
|---|---|
| `--swarm-size N` | Number of swarm streams (e.g., `6` for 448K Q2 on 16 GiB) |
| `--ctx TOKENS` | Context window size in tokens |
| `--kv-bits N` | KV cache quantization bits (`4`, `8`, or `16`) |
| `--moe-policy POLICY` | MoE expert residency policy (e.g., `offload`, `resident`) |
| `--moe-budget-gib GIB` | MoE residency budget in GiB |
| `--json` | Emit machine-readable JSON status output for scripting |

You can also invoke the server directly:

```powershell
exl3-rdna4-server --model-dir C:\models\YourModel --port 8081 --ctx 32768 --kv 4 --max-batch 4
# or:
python -m exl3_rdna4.server --model-dir C:\models\YourModel --port 8081
```

---

## Building from Source (Fallback)

If no prebuilt wheel exists for your target release tag or you want to compile locally:

1. Install **Visual Studio 2022 Build Tools** (17.x) with the **C++ desktop workload** (avoid VS 2026 / `_MSC_VER >= 1950` for CUDA 12.8 compatibility).
2. On NVIDIA, ensure CUDA 12.8 toolkit is installed (`CUDA_PATH` set).
3. Run the installer with `-BuildFromSource`, which automatically enters the VS 2022 x64 DevShell via `vswhere.exe`, applies patches `0001..0014` to pinned ExLlamaV3 `v1.7.1`, and calls:

```powershell
python scripts/apply_patches.py --dest third_party/exllamav3
python scripts/build_engine.py --src third_party/exllamav3 --backend cuda --arch 8.9 --install
# or for RX 9070 XT:
python scripts/build_engine.py --src third_party/exllamav3 --backend rocm --arch gfx1201 --install
```

---

## Recommended Profiles

| GPU | VRAM | Recommended Profile | Notes |
|---|---|---|---|
| **RTX 4070 Ti** (`sm_89`) | 12 GiB | `rtx4070ti-12g` | Tuned for 12 GiB VRAM headroom with CUDA 12.8. |
| **RTX 4070 Ti SUPER** (`sm_89`) | 16 GiB | `balanced` (or `swarm6`) | Smoke-tested on Windows 11 (`Qwen4-35B-A3B-EXL3-v3-16GB`, 49K Q4 resident). |
| **RX 9070 XT** (`gfx1201`) | 16 GiB | `balanced` (or `swarm6`) | `swarm6` targets 6-stream 448K Q2 context workloads. |

---

## Release Candidate CI Builds

Windows wheels are built on GitHub Actions `windows-2022` via [`.github/workflows/windows-rc.yml`](../.github/workflows/windows-rc.yml):

- `exllamav3-win-cu128-sm89-cp312` (`+cu128.sm89.exl3rdna4`)
- `exllamav3-win-rocm10-gfx1201-cp312` (`+rocm10.0.gfx1201.exl3rdna4`)
- `exl3-rdna4-py3-none-any`

Each job validates that the built `exllamav3` wheel contains a `.pyd` extension and runs the repository unit test suite (`python -B -m unittest discover -s tests -p "test_*.py" -v`).

---

## Known Caveats

- **PowerShell `ExecutionPolicy`:** Default Windows PowerShell policies block `.venv\Scripts\Activate.ps1`. You can invoke `.\.venv\Scripts\exl3-ctl.exe` directly without activating, or allow local scripts once via `Set-ExecutionPolicy -Scope CurrentUser RemoteSigned`.
- **Windows `pagefile.sys` & Commit Charge:** `PinnedArena` (`mmap.mmap(-1, size)`) commits against the Windows OS commit limit (RAM + pagefile). On systems with a small fixed `pagefile.sys`, `exl3-rdna4-server` automatically clamps `cpu_cache_mib` and `state_mib` when free commit charge is low instead of failing with `WinError 1450`. Set `pagefile.sys` to **System managed** if you want the full CPU page cache and recurrent state cache active for multi-turn / long-context workloads.
- **Hardware validation status:** All verified throughput/latency benchmark numbers in the main [README](../README.md) are from Linux 7.4 / RX 9070 XT. Windows 11 CUDA `sm_89` has been smoke-tested on an RTX 4070 Ti SUPER; Windows 11 ROCm `gfx1201` has not yet been validated on physical Windows GPUs.
- **Windows ROCm Triton:** Do not install PyPI `triton-windows` inside an AMD ROCm environment. Some Triton-based fast paths may behave differently or fall back on Windows ROCm; keep an eye on the release notes as upstream ROCm Windows support matures.
- **MSVC version:** Stick to VS 2022 (`17.x`) when building CUDA 12.8 extensions from source to avoid compiler incompatibility errors.
