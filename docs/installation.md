# Installation & Build Guide

`exl3-rdna4` is designed to be cloned and built independently on Linux with an AMD RDNA 4 GPU (`gfx1201`, e.g., Radeon RX 9070 / RX 9070 XT).

## Verified Reference Environment

All published numbers and parity checks in this repository were verified on:

| Component | Verified Version |
|---|---|
| GPU | AMD Radeon RX 9070 XT (`gfx1201`, 16 GiB VRAM) |
| Host RAM | 32 GiB DDR5 |
| OS / Kernel | Linux 7.4 (CachyOS x86_64, glibc 2.44) |
| Python | 3.14.10 (also compatible with Python `>=3.10.11`) |
| PyTorch | `2.13.0+rocm10.0.0` (`amd-torch-device-gfx1201`) |
| ROCm SDK | `rocm==10.0.0`, `rocm-sdk-core==10.0.0`, `rocm-sdk-devel==10.0.0`, `rocm-sdk-libraries==10.0.0` (HIP `7.15.26333`) |
| Triton | `3.8.0+rocm10.0.0` |
| Upstream ExLlamaV3 | `v1.7.1` (`0ae901ba08387d3b5d4237af0bd2d798ad75d22c`) |

## 1. Create a Virtual Environment with ROCm PyTorch

Install your ROCm PyTorch + `rocm-sdk-devel` wheel stack for `gfx1201` (for example from AMD's nightly/release ROCm wheel index) along with `ninja`, `numpy`, `safetensors`, `tokenizers`, `rich`, `pydantic`, `PyYAML`, `marisa-trie`, `pillow`, and `llguidance`:

```bash
python3 -m venv .venv
source .venv/bin/activate
# Install ROCm PyTorch + rocm-sdk-devel for gfx1201 according to AMD's ROCm Python index,
# plus ExLlamaV3 dependencies (ninja, safetensors, tokenizers, numpy, etc.).
```

## 2. Clone `exl3-rdna4` and Install the Engine Package

```bash
git clone https://github.com/claffery/exl3-rdna4.git
cd exl3-rdna4
pip install --no-build-isolation --no-deps -e .
```

## 3. Checkout Pinned ExLlamaV3 `v1.7.1` and Apply Patches `0001..0012`

```bash
python3 scripts/apply_patches.py --dest ./third_party/exllamav3
```

To dry-run patch verification without modifying a checkout:

```bash
python3 scripts/apply_patches.py --dest ./third_party/exllamav3 --check-only
```

If you already have a local mirror of upstream ExLlamaV3, pass `--upstream-repo /path/to/exllamav3`.

## 4. Build and Install Patched ExLlamaV3 for `gfx1201`

```bash
python3 scripts/build_rocm.py --src ./third_party/exllamav3 --arch gfx1201 --install
```

Notes:
- By default, `scripts/build_rocm.py` clears ambient `ROCM_HOME`/`ROCM_PATH` so pip-installed `rocm-sdk-devel` headers are resolved cleanly; pass `--keep-rocm-env` if you compile against a system `/opt/rocm` toolchain instead.
- Set `--jobs <N>` to limit parallel HIP compilation RAM usage if needed.

## 5. Verify Installation & Run CPU Unit Tests

```bash
python3 scripts/verify_install.py --check-gpu
python3 -B -m unittest discover -s tests -p 'test_*.py' -v
```

## 6. Model Weights (Not Included)

Model weights are not included in this repository. Point benchmarks or your own inference script at any compatible EXL3 model directory via `--model-dir` or `EXL3_MODEL_DIR`:

```bash
export EXL3_MODEL_DIR=/path/to/Qwen4-35B-A3B-EXL3
```
