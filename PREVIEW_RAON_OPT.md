# Experimental Preview Branch: `exp/raon-gaming-opt`

> [!WARNING]
> **EXPERIMENTAL PREVIEW:** This branch (`exp/raon-gaming-opt`) extends `exp/raon-1-nano` (`cce4502`) with opt-in Raon-1-nano gaming efficiency optimizations in [patches/0016-raon-gaming-efficiency-opt.patch](patches/0016-raon-gaming-efficiency-opt.patch). It is published for preview and testing with `NPC-Brain` (`exp/large-batch-scaling` / `exp/win-nvidia-portability`) and has **not** been merged into `main`.

## Included Preview Optimizations (All Opt-In, Baseline Fallback Preserved)

| Feature Flag | Default | Effect (RX 9070 XT `gfx1201`, Raon-1-nano EXL3 `3.0bpw`) |
|---|---|---|
| `EXL3_RAON_MHC_FUSED=1` | `0` | Fused Triton 4-stream Helmert `RaonMHC` + folded RMSNorm (`12.8×` across 48 sites; `B=1` `37.0 ms → 14.9 ms`; dialogue `24.9 → 60.6 tok/s`, `78.7 tok/s` MTP1) |
| `EXL3_GDN_SINGLE_BUFFER=1` | `0` | Single-buffered `GDNLayerState` when `max_history == 0` (`−9.4 MiB/slot`; `B=64` in `1.64 GiB`, `B=96` in `1.96 GiB`, `B=128` in `2.25 GiB`); automatically stays double-buffered when `max_history > 0` (MTP/rollback) |
| `EXL3_AUTO_RECONSTRUCT_THRESHOLD=48` | `144` | Runtime-configurable reconstruct/INT8 crossover threshold (`B=64/96/128`: `2,659 / 3,562 / 3,998 dec/s`, `72.1 / 60.4 / 54.5 mJ/dec`) |
| `EXL3_INT8_PREFILL=1` / `0` | engine default | Runtime-selectable INT8 WMMA (`1`) vs FP16 reconstruct HGEMM (`0`) without recompiling |

## Validation Status

- **Linux + AMD RX 9070 XT (`gfx1201`, ROCm)**: GPU-validated (`20/20` multi-genre decision parity, `64/64` batched parity, `96/96` sequence isolation, bit-identical `B=1` dialogue, Adaptive MTP1 + cancellation).
- **Windows + NVIDIA CUDA**: Not yet hardware-validated on this branch; see `NPC-Brain` branch `exp/win-nvidia-portability` (`PORTABILITY_AUDIT.md`, `WINDOWS_ROADMAP.md`) for the rebase plan onto upstream ExLlamaV3 `v1.7.1`.
