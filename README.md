# exl3-rdna4

**RDNA 4 (`gfx1201`) ROCm/HIP kernel optimizations, QSA compact KV caching, and adaptive MoE expert residency for ExLlamaV3.**

`exl3-rdna4` is a standalone, MIT-licensed set of verified ROCm/HIP patches (pinned to upstream [ExLlamaV3 `v1.7.1`](https://github.com/turboderp-org/exllamav3), commit `0ae901ba08387d3b5d4237af0bd2d798ad75d22c`) and portable Python engine modules targeting **AMD Radeon RX 9070 XT (16 GiB VRAM, `gfx1201`)**.

It contains **only** reusable inference engine improvements, build/patch tooling, benchmarks, and unit tests.

---

## Key Capabilities

- **RDNA 4 Decode & Prefill HIP Kernels (`patches/0001..0004, 0008`):**
  - Fused `shared_gate` merge, `GatedResidual` decode folding, fused routed + shared-expert MLP decode up to `R=16` rows, fused GatedDeltaNet `op3 + conv1d` decode (removing 30 launches and 30 global round-trips per step), and half-rate `H2` MoE prefill occupancy probing (`C=4 -> 8`, `+12–20%` prefill).
- **8× QSA `raw_k` Ring Compaction & Kernel Sharing (`patches/0005, 0007`):**
  - Compacts QSA `raw_k` from `(num_pages, 256, D)` to a 32-row intra-page ring (`800 -> 100 MiB` at 320K, `1,280 -> 160 MiB` at 512K) with bit-exact pooled keys, and cuts cold single-request MTP Triton compile stalls (`2,999 -> 1,266 ms`).
- **Zero-Sync GPU-Autonomous MoE Expert Residency & Split Hit/Miss Overlap (`patches/0006, 0009, 0011, 0012` + `src/exl3_rdna4/moe_residency.py`):**
  - Zero-pruning dynamic expert offloading (`EXL3_MOE_OFFLOAD=0` default kill-switch) with compacted per-layer pinned GPU slabs (reclaiming `+1.49 to +2.77 GiB` real VRAM), **per-layer cache reservations**, **prefill transient-slot isolation (`EXL3_MOE_PREFILL_ISOLATE=1`)**, **pure GPU-autonomous C++/HIP clock-LRU + multi-WGP `int4` zero-copy PCIe fills (`12.5–14.34 GB/s`, completely eliminating `selected_experts.cpu()`)**, and **bit-exact split hit/miss compute–copy overlap** (`zc_copy_stream` overlapped with Full Shared MLP + Hit-Only Routed Gate|Up+Act, followed by unmasked Down GEMV).
- **RAM-First Context Caching, Async Event-Fenced GDN Restore & 7-Phase Telemetry (`patches/0010` + `src/exl3_rdna4/`):**
  - Fine-grained 7-phase cache restoration telemetry (`prefix_lookup`, `kv_ram_restore`, `kv_ssd_restore`, `gdn_unstash`), non-blocking 2-slot pinned staging ring + `torch.cuda.Event` GDN unstash (`gdn_restore.py`, `EXL3_GDN_ASYNC_FENCE=1`), budgeted checkpoint-only disk persistence (`cache_persistence.py`), strictly observational shadow-mode MoE predictor (`moe_shadow.py`), and batch-adaptive `draft_max_rows` controller (`adaptive_spec.py`).

---

## Verified RX 9070 XT (16 GiB) Highlights

Tested on **Qwen4-35B-A3B EXL3 (`2.5 bpw` H2 MoE, MTP4)**, Linux 7.4, PyTorch `2.13.0+rocm10.0.0`, ROCm `10.0.0` (see [docs/benchmarking.md](docs/benchmarking.md) and [benchmarks/results/rx9070xt_verified.json](benchmarks/results/rx9070xt_verified.json) for full conditions):

| Benchmark | Conditions | Result |
|---|---|---|
| Single-stream decode (MTP0 / MTP4) | 4K / 16K, Q4 KV, resident | **89.4 tok/s** (4K; stock 16K `60.2`) / **201.3 tok/s** (4K; 16K **200.3**, `+41.6%` vs stock 16K `141.4`; **272.2** coding) |
| Prefill throughput | 4K / 16K, Q8 KV, MTP0 (`C=8`) | **4,734.1 / 4,466.4 tok/s** (**4,406.2 / 4,226.5** with MTP4) |
| Multi-stream resident (49K Q4, MTP4) | 2 / 4 / 8 streams (4,096 tok sustained) | **243.9** / **311.2** (`350.3` @ 280) / **377.3 tok/s** (`417.9` @ 280) |
| 320K Q4 & 512K Q2 single-stream unlock | `hybrid_pin_lru` (`7.0G` / `7.5G`), QSA compact | **327,424 pop** (`971 MiB` free, `106.2 tok/s`) & **524,032 pop** (`336 MiB` free, `65.7 tok/s`), 90% needle **PASS** |
| **6-stream 448K Q2 (`swarm6`)** | 6 slots, `hybrid_pin_lru @ 6.75G`, `pool=1536, res=34`, MTP4 (`0011..0012`) | **300.9–303.6 tok/s** sustained (**`50.2–50.6`/agent**, `320.4–336.2` 4s, Jain `1.0000`, P95 `41.4 ms`, 0 GTT spillover) |
| **6 × 64K independent populated contexts** | `393,216` live tokens across 6 slots, Q2 KV (`0011`) | **259.9 tok/s** (`44.2`/agent, P95 `38.7 ms`, `98.30%` dec hit), **6/6** deep needles PASS, **0** leaks |
| **8 × 64K RAM-tier overflow (`524K > 458.7K`)** | `2,048 MiB` `CPUPageCache`, `ckpt=32768`, `EXL3_GDN_ASYNC_FENCE=1` | **0.299–0.348 s TTFT** (`196.5–204.9 ms` RAM restore, `512` RAM pages, `0.107 s` VRAM, **0** SSD bytes) (measured vs uncached 64K prefill baseline; see docs/benchmarking.md) |
| Zero-sync + split-overlap greedy parity | 10/10 arms (`MTP=0,4`, `8.0G & 7.0G`) | **100% bit-exact SHA-256** (`8.0G` = **197.2 tok/s**, `92.9%` of resident!) |

---

## Quick Start

```bash
# 1. Install exl3-rdna4 Python engine modules (inside your ROCm PyTorch venv)
pip install --no-build-isolation --no-deps -e .

# 2. Checkout pinned ExLlamaV3 v1.7.1 (0ae901ba) and apply patches 0001..0014
python3 scripts/apply_patches.py --dest ./third_party/exllamav3

# 3. Build & install patched ExLlamaV3 for RDNA 4 (gfx1201)
python3 scripts/build_rocm.py --src ./third_party/exllamav3 --arch gfx1201 --install

# 4. Verify install & run CPU unit tests
python3 scripts/verify_install.py --check-gpu
python3 -B -m unittest discover -s tests -p 'test_*.py' -v
```

Full environment details are in [docs/installation.md](docs/installation.md), and 16 GiB VRAM / multi-agent profile recipes are in [docs/tuning.md](docs/tuning.md).

## OpenAI / Open WebUI-Compatible Server

`exl3-rdna4` includes a loopback-only continuous-batching HTTP server (`exl3-rdna4-server`, `src/exl3_rdna4/server.py`) with Qwen4 native tool calling and reasoning controls (`src/exl3_rdna4/tool_parser.py`), structured JSON outputs (`response_format` via `llguidance`), `logprobs`/`top_logprobs`, base64 data-URI vision (`--vision-pinned`, SSRF-guarded), legacy `/v1/completions`, `streaming_load` MoE offloading, RFC 6761 loopback CORS (`localhost`, `127.0.0.1`, `::1`, `*.localhost`), and telemetry endpoints (`/health`, `/slots`, `/props`, `/metrics`, `/v1/exl3/telemetry`):

```bash
# Install optional runtime deps (including pillow and llguidance)
pip install --no-build-isolation --no-deps -e ".[runtime]"

# Start the server on loopback (default port 8081)
exl3-rdna4-server \
  --model-dir /path/to/qwen4-35b-a3b-exl3 \
  --port 8081 \
  --ctx 49152 \
  --kv 4 \
  --mtp 4 \
  --max-batch 4
```

Point Open WebUI (or any OpenAI-compatible client) at:

- **Base URL:** `http://127.0.0.1:8081/v1`
- **API Key:** any non-empty placeholder string (e.g. `sk-local`; server binds strictly to `127.0.0.1`)
- **Models:** `qwen4-35b-a3b-exl3` (thinking off), `qwen4-35b-a3b-exl3-low`, `qwen4-35b-a3b-exl3-think` (or custom `--model-alias` values)

`GET /` returns a JSON status document listing available endpoints; no custom HTML dashboard is served by `exl3-rdna4-server`.

### Windows 11 Experimental Preview (Untested on Physical Windows GPUs)

> **⚠️ Experimental Preview — Untested on Hardware:** Windows 11 support (for **AMD Radeon RX 9070 XT `gfx1201`** and **NVIDIA GeForce RTX 4070 Ti `sm_89`**) is an **early preview built on headless `windows-2022` CI runners and has NOT yet been tested on physical Windows GPUs**. All verified benchmark numbers above are from Linux 7.4 on RX 9070 XT.

A one-command PowerShell installer (installing PyTorch, all ExLlamaV3 `v1.7.1` dependencies, patched `exllamav3`, and the built-in `exl3-ctl` CLI + `exl3-rdna4-server` OpenAI server) is available on the `windows-rc` preview branch:

```powershell
powershell -ExecutionPolicy Bypass -File scripts\install_windows.ps1
```

See [docs/windows.md](docs/windows.md) and [scripts/install_windows.ps1](scripts/install_windows.ps1) for prerequisites, flags, source-build fallback, and experimental caveats.

---

## Environment Switches (Upstream Fallbacks)

Every behavior-changing patch preserves the original upstream ExLlamaV3 path behind an explicit environment variable (see [patches/README.md](patches/README.md)):

| Variable | Default | Effect |
|---|---|---|
| `EXL3_ROCM_FUSED_SHGATE` | `1` | Fused shared-gate merge HIP kernel (`0` = upstream ATen path) |
| `EXL3_ROCM_GR_FOLD` | `1` | ROCm `GatedResidual` decode + `hc_apply` folding |
| `EXL3_ROCM_FUSED_SHMLP` | `1` | Fused routed + shared-expert RDNA 4 decode |
| `EXL3_ROCM_DECODE_MAX_BSZ` | `8` | Set `16` to enable `R=16` fast decode for 4–8 stream MTP batching |
| `EXL3_ROCM_MOE_CONC_PROBE` | `1` | Probe actual half-rate `H2` occupancy (`C=8` on `gfx1201`) |
| `EXL3_ROCM_GDN_FUSE_OP3` | `1` | Fused GatedDeltaNet `op3 + conv1d` decode kernel |
| `EXL3_QSA_COMPACT_RAW_K` | `0` | Set `1` for 8× smaller QSA `raw_k` intra-page ring |
| `EXL3_QSA_SHARED_SINGLE_SEQ` | `0` | Set `1` to share single-request QSA Triton kernels across `q_len` |
| `EXL3_MOE_OFFLOAD` | `0` | Set `1` to enable dynamic MoE expert residency hooks (`0` = 100% resident) |
| `EXL3_MOE_CPP_RESIDENCY` | `1` | Pure GPU-autonomous C++/HIP MoE residency + zero-copy fills (`0` = Python fallback) |
| `EXL3_MOE_PREFILL_ISOLATE` | `1` | Isolate prefill expert loads to transient pool slots protecting decode reservations |
| `EXL3_MOE_SPLIT_OVERLAP` | `1` | Bit-exact split hit/miss overlap on `zc_copy_stream` (`0` = sequential Path 3B) |
| `EXL3_MOE_ZC_BLOCKS` | `16` | GPU block count for `zc_copy_stream` zero-copy miss fills (`1..128`) |
| `EXL3_MOE_SPLIT_MIN_BSZ` | `2` | Minimum batch size for split overlap (`bsz=1` uses sequential Path 3B) |
| `EXL3_GDN_ASYNC_FENCE` | `1` | Event-fenced 2-slot pinned staging ring for GDN unstash (`0` = blocking sync) |

---

## Repository Structure

```text
exl3-rdna4/
├── README.md
├── LICENSE
├── THIRD_PARTY_NOTICES.md
├── CHANGELOG.md
├── pyproject.toml
├── patches/          # Verified patches 0001..0014 + UPSTREAM_PIN (v1.7.1 / 0ae901ba)
├── src/exl3_rdna4/   # Continuous-batching server, tool parser, MoE residency, shadow predictor, cache persistence, GDN restore, adaptive spec
├── scripts/          # apply_patches.py, build_rocm.py, verify_install.py
├── benchmarks/       # Reproducible GPU benchmarks + verified RX 9070 XT JSON summary
├── tests/            # CPU unit tests for engine modules & patch integrity
└── docs/             # architecture.md, installation.md, tuning.md, benchmarking.md, limitations.md, windows.md
```

---

## Attribution, License & Disclosure

- **License:** MIT License ([LICENSE](LICENSE)).
- **Upstream ExLlamaV3:** Patches modify [ExLlamaV3](https://github.com/turboderp-org/exllamav3) `v1.7.1` (`0ae901ba08387d3b5d4237af0bd2d798ad75d22c`), MIT License, Copyright (c) 2025 Turboderp. See [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md).
- **Experimental preview:** `v0.1.0` is an experimental preview release; performance, correctness, and API stability are not guaranteed.
