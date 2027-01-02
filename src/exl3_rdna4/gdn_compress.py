"""GDN recurrent checkpoint compression (CPU/NumPy + optional PyTorch GPU/CPU).

Supports lossless bypass (``off``) and lossy 2x--4x compression modes controlled
by ``EXL3_GDN_CKPT_COMPRESS``:

- ``off`` (default): no compression, zero runtime overhead.
- ``int8_per_head``: symmetric per-head int8 quantization with fp16 scales.
- ``int8_per_channel``: symmetric per-row (last dim) int8 quantization with fp16 scales.
- ``fp8_e4m3``: IEEE-style E4M3FN quantization with per-head fp16 scales
  (native ``torch.float8_e4m3fn`` when available, vectorized NumPy software
  codec otherwise).

Stashed GDN checkpoint dicts preserve ``conv_state`` and all metadata keys
(such as ``position``) verbatim while compressing only the large recurrent
state matrix.
"""
from __future__ import annotations

from dataclasses import dataclass
import math
import os
import threading
from typing import Any

import numpy as np

VALID_COMPRESS_MODES: tuple[str, ...] = (
    "off",
    "int8_per_head",
    "int8_per_channel",
    "fp8_e4m3",
)

_FP8_E4M3FN_MAX = 448.0
_DEFAULT_HEAD_ELEMS = 128 * 128
_DEFAULT_CHANNEL_WIDTH = 128
_STATS_LOCK = threading.Lock()


def normalize_compress_mode(mode: str | None) -> str:
    """Normalize and validate a GDN checkpoint compression mode string."""
    if mode is None:
        return "off"
    norm = str(mode).strip().lower()
    if not norm or norm in ("0", "false", "none", "no"):
        return "off"
    if norm not in VALID_COMPRESS_MODES:
        valid = ", ".join(VALID_COMPRESS_MODES)
        raise ValueError(f"Unsupported GDN checkpoint compression mode {mode!r}; expected one of: {valid}")
    return norm


def get_gdn_compress_mode(mode: str | None = None) -> str:
    """Resolve effective compression mode from explicit arg or EXL3_GDN_CKPT_COMPRESS."""
    if mode is not None:
        return normalize_compress_mode(mode)
    return normalize_compress_mode(os.environ.get("EXL3_GDN_CKPT_COMPRESS", "off"))


def compressed_gdn_bytes_multiplier(
    mode: str | None = None,
    *,
    base_bytes_per_elem: int = 2,
) -> float:
    """Return estimated checkpoint byte multiplier relative to uncompressed dtype.

    Defaults to ``base_bytes_per_elem=2`` (bf16/fp16). For fp32 states, pass
    ``base_bytes_per_elem=4`` (~0.25x for 8-bit modes).
    """
    eff_mode = get_gdn_compress_mode(mode)
    base = max(1, int(base_bytes_per_elem))
    if eff_mode == "off":
        return 1.0
    if eff_mode == "int8_per_channel":
        # 1 byte payload + 2 bytes fp16 scale per row of width ~128.
        return (1.0 + 2.0 / _DEFAULT_CHANNEL_WIDTH) / base
    if eff_mode in ("int8_per_head", "fp8_e4m3"):
        # 1 byte payload + 2 bytes fp16 scale per head matrix (~128x128).
        return (1.0 + 2.0 / _DEFAULT_HEAD_ELEMS) / base
    return 1.0


def _is_torch_tensor(obj: Any) -> bool:
    return (
        hasattr(obj, "detach")
        and hasattr(obj, "numel")
        and hasattr(obj, "element_size")
        and not isinstance(obj, np.ndarray)
    )


def _array_nbytes(obj: Any) -> int:
    if obj is None:
        return 0
    if isinstance(obj, np.ndarray):
        return int(obj.nbytes)
    if _is_torch_tensor(obj):
        return int(obj.numel()) * int(obj.element_size())
    nbytes = getattr(obj, "nbytes", None)
    return int(nbytes) if nbytes is not None else 0


@dataclass
class CompressedGDNTensor:
    """Container for a compressed GDN recurrent state tensor."""

    data: Any
    scales: Any
    shape: tuple[int, ...]
    dtype: Any
    orig_itemsize: int
    mode: str
    backend: str
    axis: int | None = None

    @property
    def nbytes(self) -> int:
        return _array_nbytes(self.data) + _array_nbytes(self.scales)

    @property
    def orig_nbytes(self) -> int:
        return math.prod(self.shape) * self.orig_itemsize

    @property
    def storage_fraction(self) -> float:
        orig = self.orig_nbytes
        if orig <= 0:
            return 1.0
        return float(self.nbytes) / float(orig)

    @property
    def compression_ratio(self) -> float:
        packed = self.nbytes
        if packed <= 0:
            return 1.0
        return float(self.orig_nbytes) / float(packed)

    @property
    def device(self) -> Any:
        return getattr(self.data, "device", "cpu")

    def to_summary(self) -> dict[str, Any]:
        return {
            "mode": self.mode,
            "backend": self.backend,
            "shape": list(self.shape),
            "dtype": str(self.dtype),
            "orig_bytes": self.orig_nbytes,
            "compressed_bytes": self.nbytes,
            "compression_ratio": round(self.compression_ratio, 4),
            "storage_fraction": round(self.storage_fraction, 4),
        }


class _CompressionStats:
    """Thread-safe aggregate counters for GDN checkpoint compression telemetry."""

    def __init__(self) -> None:
        self.compress_calls: int = 0
        self.decompress_calls: int = 0
        self.orig_bytes: int = 0
        self.compressed_bytes: int = 0

    def record_compress(self, orig_bytes: int, compressed_bytes: int) -> None:
        with _STATS_LOCK:
            self.compress_calls += 1
            self.orig_bytes += int(orig_bytes)
            self.compressed_bytes += int(compressed_bytes)

    def record_decompress(self) -> None:
        with _STATS_LOCK:
            self.decompress_calls += 1

    def reset(self) -> None:
        with _STATS_LOCK:
            self.compress_calls = 0
            self.decompress_calls = 0
            self.orig_bytes = 0
            self.compressed_bytes = 0

    def snapshot(self, mode: str | None = None) -> dict[str, Any]:
        eff_mode = get_gdn_compress_mode(mode)
        with _STATS_LOCK:
            orig = self.orig_bytes
            comp = self.compressed_bytes
            calls_c = self.compress_calls
            calls_d = self.decompress_calls
        ratio = (float(orig) / float(comp)) if comp > 0 else 1.0
        return {
            "mode": eff_mode,
            "enabled": eff_mode != "off",
            "compress_calls": calls_c,
            "decompress_calls": calls_d,
            "orig_bytes": orig,
            "compressed_bytes": comp,
            "compression_ratio": round(ratio, 4),
            "bytes_multiplier_vs_bf16": round(compressed_gdn_bytes_multiplier(eff_mode, base_bytes_per_elem=2), 4),
            "bytes_multiplier_vs_fp32": round(compressed_gdn_bytes_multiplier(eff_mode, base_bytes_per_elem=4), 4),
        }


_GLOBAL_STATS = _CompressionStats()


def get_compression_stats(mode: str | None = None) -> dict[str, Any]:
    """Return a snapshot of global GDN checkpoint compression telemetry."""
    return _GLOBAL_STATS.snapshot(mode=mode)


def reset_compression_stats() -> None:
    """Reset global GDN checkpoint compression telemetry counters."""
    _GLOBAL_STATS.reset()


def _select_head_axis(ndim: int) -> int | None:
    if ndim >= 4:
        return 1
    if ndim in (2, 3):
        return 0
    return None


def _reduce_axes_except(ndim: int, keep_axis: int | None) -> tuple[int, ...] | None:
    if keep_axis is None:
        return None
    norm = keep_axis if keep_axis >= 0 else ndim + keep_axis
    return tuple(i for i in range(ndim) if i != norm)


def _fp32_to_fp8_e4m3fn_numpy(x: np.ndarray) -> np.ndarray:
    """Encode float32 array to IEEE-style FP8 E4M3FN packed in uint8.

    E4M3FN layout: 1 sign bit, 4 exponent bits (bias=7), 3 mantissa bits.
    No infinities; max finite magnitude is 448.0 (0x7E / 0xFE); NaN is 0x7F / 0xFF.
    """
    arr = np.asarray(x, dtype=np.float32)
    bits = arr.view(np.uint32)
    sign = ((bits >> 24) & np.uint32(0x80)).astype(np.uint8)
    abs_f32 = np.abs(arr)

    out = np.zeros(arr.shape, dtype=np.uint8)
    is_nan = np.isnan(abs_f32)
    if np.any(is_nan):
        out[is_nan] = sign[is_nan] | np.uint8(0x7F)

    finite = ~is_nan
    if not np.any(finite):
        return out

    mag = np.clip(abs_f32, 0.0, _FP8_E4M3FN_MAX)

    # Normal range: 2^-6 <= mag <= 448.0
    min_normal = np.float32(2.0 ** -6)
    is_subnormal = finite & (mag < min_normal)
    is_normal = finite & ~is_subnormal

    if np.any(is_subnormal):
        # Subnormal value = mant * 2^-9, where mant in [0, 7].
        sub_scaled = np.rint(mag[is_subnormal] * np.float32(512.0)).astype(np.int32)
        # If rounding pushes subnormal to 8 (== min_normal), encode as exp=1, mant=0.
        enc_sub = np.where(sub_scaled >= 8, np.uint8(0x08), np.clip(sub_scaled, 0, 7).astype(np.uint8))
        out[is_subnormal] = sign[is_subnormal] | enc_sub

    if np.any(is_normal):
        mag_n = mag[is_normal]
        n_bits = mag_n.view(np.uint32)
        exp_f32 = ((n_bits >> 23) & np.uint32(0xFF)).astype(np.int32) - 127
        mant_f32 = n_bits & np.uint32(0x7FFFFF)

        # Round-to-nearest-even from 23 mantissa bits down to 3.
        round_bit = np.uint32(1 << 19)
        sticky_mask = np.uint32((1 << 19) - 1)
        lsb = (mant_f32 >> 20) & np.uint32(1)
        round_up = ((mant_f32 & round_bit) != 0) & (((mant_f32 & sticky_mask) != 0) | (lsb != 0))
        mant_3 = (mant_f32 >> 20).astype(np.int32) + round_up.astype(np.int32)

        exp_e4 = exp_f32 + 7
        carry = mant_3 >= 8
        mant_3 = np.where(carry, 0, mant_3)
        exp_e4 = np.where(carry, exp_e4 + 1, exp_e4)

        # Clamp overflow (exp=15, mant=7 is NaN in E4M3FN) to max finite 448.0 (exp=15, mant=6).
        overflow = (exp_e4 > 15) | ((exp_e4 == 15) & (mant_3 >= 7))
        exp_e4 = np.where(overflow, 15, np.clip(exp_e4, 1, 15))
        mant_3 = np.where(overflow, 6, np.clip(mant_3, 0, 7))

        out[is_normal] = sign[is_normal] | ((exp_e4.astype(np.uint8) << 3) | mant_3.astype(np.uint8))

    return out


def _fp8_e4m3fn_to_fp32_numpy(packed: np.ndarray) -> np.ndarray:
    """Decode uint8 IEEE-style FP8 E4M3FN array back to float32."""
    u = np.asarray(packed, dtype=np.uint8)
    sign = np.where((u & np.uint8(0x80)) != 0, np.float32(-1.0), np.float32(1.0))
    exp = ((u >> 3) & np.uint8(0x0F)).astype(np.int32)
    mant = (u & np.uint8(0x07)).astype(np.float32)

    out = np.zeros(u.shape, dtype=np.float32)
    is_nan = (exp == 15) & (mant == 7)
    is_sub = (exp == 0) & (mant != 0)
    is_norm = (exp > 0) & ~is_nan

    if np.any(is_sub):
        out[is_sub] = sign[is_sub] * (mant[is_sub] * np.float32(2.0 ** -9))
    if np.any(is_norm):
        out[is_norm] = sign[is_norm] * np.ldexp(np.float32(1.0) + mant[is_norm] * np.float32(0.125), exp[is_norm] - 7)
    if np.any(is_nan):
        out[is_nan] = np.nan
    return out


def _sanitize_numpy_f32(arr: np.ndarray) -> np.ndarray:
    return np.nan_to_num(arr.astype(np.float32, copy=False), nan=0.0, posinf=0.0, neginf=0.0)


def _compress_numpy(arr: np.ndarray, mode: str) -> CompressedGDNTensor:
    shape = tuple(arr.shape)
    orig_dtype = arr.dtype
    orig_itemsize = int(orig_dtype.itemsize)
    x = _sanitize_numpy_f32(arr)

    if mode == "int8_per_head":
        axis = _select_head_axis(x.ndim)
        reduce_axes = _reduce_axes_except(x.ndim, axis)
        amax = np.max(np.abs(x), axis=reduce_axes, keepdims=True)
        scales_f32 = np.where(amax > 0.0, amax / np.float32(127.0), np.float32(1.0))
        scales_f16 = np.maximum(scales_f32, np.float32(1e-7)).astype(np.float16)
        # Recompute denominator from stored fp16 scale to match dequantization exactly.
        denom = scales_f16.astype(np.float32)
        denom = np.where(denom > 0.0, denom, np.float32(1.0))
        q = np.clip(np.rint(x / denom), -127.0, 127.0).astype(np.int8)
        return CompressedGDNTensor(
            data=q,
            scales=scales_f16,
            shape=shape,
            dtype=orig_dtype,
            orig_itemsize=orig_itemsize,
            mode=mode,
            backend="numpy",
            axis=axis,
        )

    if mode == "int8_per_channel":
        axis = x.ndim - 1 if x.ndim >= 1 else None
        amax = np.max(np.abs(x), axis=-1, keepdims=True) if x.ndim >= 1 else np.max(np.abs(x), keepdims=True)
        scales_f32 = np.where(amax > 0.0, amax / np.float32(127.0), np.float32(1.0))
        scales_f16 = np.maximum(scales_f32, np.float32(1e-7)).astype(np.float16)
        denom = scales_f16.astype(np.float32)
        denom = np.where(denom > 0.0, denom, np.float32(1.0))
        q = np.clip(np.rint(x / denom), -127.0, 127.0).astype(np.int8)
        return CompressedGDNTensor(
            data=q,
            scales=scales_f16,
            shape=shape,
            dtype=orig_dtype,
            orig_itemsize=orig_itemsize,
            mode=mode,
            backend="numpy",
            axis=axis,
        )

    if mode == "fp8_e4m3":
        axis = _select_head_axis(x.ndim)
        reduce_axes = _reduce_axes_except(x.ndim, axis)
        amax = np.max(np.abs(x), axis=reduce_axes, keepdims=True)
        scales_f32 = np.where(amax > 0.0, amax / np.float32(_FP8_E4M3FN_MAX), np.float32(1.0))
        scales_f16 = np.maximum(scales_f32, np.float32(1e-7)).astype(np.float16)
        denom = scales_f16.astype(np.float32)
        denom = np.where(denom > 0.0, denom, np.float32(1.0))
        q = _fp32_to_fp8_e4m3fn_numpy(x / denom)
        return CompressedGDNTensor(
            data=q,
            scales=scales_f16,
            shape=shape,
            dtype=orig_dtype,
            orig_itemsize=orig_itemsize,
            mode=mode,
            backend="numpy",
            axis=axis,
        )

    raise ValueError(f"Unsupported compression mode: {mode!r}")


def _decompress_numpy(packed: CompressedGDNTensor, out_dtype: Any = None) -> np.ndarray:
    target_dtype = packed.dtype if out_dtype is None else out_dtype
    scales = np.asarray(packed.scales, dtype=np.float32) if packed.scales is not None else np.float32(1.0)
    if packed.mode in ("int8_per_head", "int8_per_channel"):
        recon = np.asarray(packed.data, dtype=np.float32) * scales
    elif packed.mode == "fp8_e4m3":
        recon = _fp8_e4m3fn_to_fp32_numpy(packed.data) * scales
    else:
        raise ValueError(f"Unsupported compression mode: {packed.mode!r}")
    return recon.reshape(packed.shape).astype(target_dtype, copy=False)


def _compress_torch(tensor: Any, mode: str) -> CompressedGDNTensor:
    import torch

    shape = tuple(tensor.shape)
    orig_dtype = tensor.dtype
    orig_itemsize = int(tensor.element_size())
    x = torch.nan_to_num(tensor.detach().to(torch.float32), nan=0.0, posinf=0.0, neginf=0.0)

    if mode == "int8_per_head":
        axis = _select_head_axis(x.ndim)
        reduce_axes = _reduce_axes_except(x.ndim, axis)
        if reduce_axes is None:
            amax = x.abs().amax().reshape((1,) * x.ndim)
        else:
            amax = x.abs().amax(dim=reduce_axes, keepdim=True)
        scales_f32 = torch.where(amax > 0.0, amax / 127.0, torch.ones_like(amax))
        scales_f16 = torch.clamp(scales_f32, min=1e-7).to(torch.float16)
        denom = scales_f16.to(torch.float32)
        denom = torch.where(denom > 0.0, denom, torch.ones_like(denom))
        q = torch.clamp(torch.round(x / denom), -127.0, 127.0).to(torch.int8)
        return CompressedGDNTensor(
            data=q,
            scales=scales_f16,
            shape=shape,
            dtype=orig_dtype,
            orig_itemsize=orig_itemsize,
            mode=mode,
            backend="torch",
            axis=axis,
        )

    if mode == "int8_per_channel":
        axis = x.ndim - 1 if x.ndim >= 1 else None
        amax = x.abs().amax(dim=-1, keepdim=True) if x.ndim >= 1 else x.abs().amax().reshape(())
        scales_f32 = torch.where(amax > 0.0, amax / 127.0, torch.ones_like(amax))
        scales_f16 = torch.clamp(scales_f32, min=1e-7).to(torch.float16)
        denom = scales_f16.to(torch.float32)
        denom = torch.where(denom > 0.0, denom, torch.ones_like(denom))
        q = torch.clamp(torch.round(x / denom), -127.0, 127.0).to(torch.int8)
        return CompressedGDNTensor(
            data=q,
            scales=scales_f16,
            shape=shape,
            dtype=orig_dtype,
            orig_itemsize=orig_itemsize,
            mode=mode,
            backend="torch",
            axis=axis,
        )

    if mode == "fp8_e4m3":
        axis = _select_head_axis(x.ndim)
        reduce_axes = _reduce_axes_except(x.ndim, axis)
        if reduce_axes is None:
            amax = x.abs().amax().reshape((1,) * x.ndim)
        else:
            amax = x.abs().amax(dim=reduce_axes, keepdim=True)
        scales_f32 = torch.where(amax > 0.0, amax / _FP8_E4M3FN_MAX, torch.ones_like(amax))
        scales_f16 = torch.clamp(scales_f32, min=1e-7).to(torch.float16)
        denom = scales_f16.to(torch.float32)
        denom = torch.where(denom > 0.0, denom, torch.ones_like(denom))
        scaled = torch.clamp(x / denom, -_FP8_E4M3FN_MAX, _FP8_E4M3FN_MAX)
        fp8_dtype = getattr(torch, "float8_e4m3fn", None)
        if fp8_dtype is not None:
            q = scaled.to(fp8_dtype)
        else:
            q = torch.from_numpy(_fp32_to_fp8_e4m3fn_numpy(scaled.cpu().numpy())).to(x.device)
        return CompressedGDNTensor(
            data=q,
            scales=scales_f16,
            shape=shape,
            dtype=orig_dtype,
            orig_itemsize=orig_itemsize,
            mode=mode,
            backend="torch",
            axis=axis,
        )

    raise ValueError(f"Unsupported compression mode: {mode!r}")


def _decompress_torch(packed: CompressedGDNTensor, out_dtype: Any = None) -> Any:
    import torch

    target_dtype = packed.dtype if out_dtype is None else out_dtype
    scales = packed.scales.to(torch.float32) if packed.scales is not None else 1.0
    if packed.mode in ("int8_per_head", "int8_per_channel"):
        recon = packed.data.to(torch.float32) * scales
    elif packed.mode == "fp8_e4m3":
        if packed.data.dtype == torch.uint8:
            arr = _fp8_e4m3fn_to_fp32_numpy(packed.data.cpu().numpy())
            recon = torch.from_numpy(arr).to(device=packed.data.device, dtype=torch.float32) * scales
        else:
            recon = packed.data.to(torch.float32) * scales
    else:
        raise ValueError(f"Unsupported compression mode: {packed.mode!r}")
    return recon.reshape(packed.shape).to(target_dtype)


def compress_recurrent_state(tensor: Any, mode: str | None = None) -> Any:
    """Compress a GDN recurrent state tensor according to ``mode``.

    Returns ``tensor`` untouched when ``mode`` resolves to ``"off"`` or when
    ``tensor`` is already a :class:`CompressedGDNTensor`.
    """
    eff_mode = get_gdn_compress_mode(mode)
    if eff_mode == "off" or isinstance(tensor, CompressedGDNTensor):
        return tensor

    if _is_torch_tensor(tensor):
        packed = _compress_torch(tensor, eff_mode)
    elif isinstance(tensor, np.ndarray):
        packed = _compress_numpy(tensor, eff_mode)
    else:
        packed = _compress_numpy(np.asarray(tensor), eff_mode)

    _GLOBAL_STATS.record_compress(packed.orig_nbytes, packed.nbytes)
    return packed


def decompress_recurrent_state(packed: Any, out_dtype: Any = None) -> Any:
    """Decompress a :class:`CompressedGDNTensor`, returning uncompressed inputs verbatim."""
    if not isinstance(packed, CompressedGDNTensor):
        return packed

    _GLOBAL_STATS.record_decompress()
    if packed.backend == "torch":
        return _decompress_torch(packed, out_dtype=out_dtype)
    return _decompress_numpy(packed, out_dtype=out_dtype)


def compress_stashed_checkpoint(stashed_dict: dict[Any, Any], mode: str | None = None) -> dict[Any, Any]:
    """Compress recurrent state tensors inside a stashed GDN checkpoint dict.

    Keeps small ``conv_state`` tensors, ``position``, and any extra metadata
    keys untouched. Returns ``stashed_dict`` unchanged when mode is ``"off"``.
    """
    eff_mode = get_gdn_compress_mode(mode)
    if eff_mode == "off":
        return stashed_dict
    out: dict[Any, Any] = {}
    for key, val in stashed_dict.items():
        if isinstance(val, tuple) and len(val) == 2:
            rec_state, conv_state = val
            out[key] = (compress_recurrent_state(rec_state, mode=eff_mode), conv_state)
        else:
            out[key] = val
    return out


def decompress_stashed_checkpoint(stashed_dict: dict[Any, Any], out_dtype: Any = None) -> dict[Any, Any]:
    """Decompress any :class:`CompressedGDNTensor` entries inside a stashed checkpoint dict."""
    out: dict[Any, Any] = {}
    for key, val in stashed_dict.items():
        if isinstance(val, tuple) and len(val) == 2:
            rec_state, conv_state = val
            if isinstance(rec_state, CompressedGDNTensor):
                out[key] = (decompress_recurrent_state(rec_state, out_dtype=out_dtype), conv_state)
            else:
                out[key] = val
        else:
            out[key] = val
    return out


def measure_reconstruction_quality(orig: Any, recon: Any) -> dict[str, float]:
    """Compute reconstruction fidelity metrics between original and decompressed tensors."""
    if _is_torch_tensor(orig):
        orig_np = orig.detach().float().cpu().numpy()
    else:
        orig_np = np.asarray(orig, dtype=np.float64)

    if _is_torch_tensor(recon):
        recon_np = recon.detach().float().cpu().numpy()
    else:
        recon_np = np.asarray(recon, dtype=np.float64)

    a = orig_np.astype(np.float64, copy=False).ravel()
    b = recon_np.astype(np.float64, copy=False).ravel()
    diff = a - b

    max_abs_err = float(np.max(np.abs(diff))) if diff.size else 0.0
    mse = float(np.mean(diff * diff)) if diff.size else 0.0
    rmse = math.sqrt(mse)

    norm_a = float(np.linalg.norm(a))
    norm_b = float(np.linalg.norm(b))
    if norm_a == 0.0 and norm_b == 0.0:
        cosine_sim = 1.0
    elif norm_a == 0.0 or norm_b == 0.0:
        cosine_sim = 0.0
    else:
        cosine_sim = float(np.dot(a, b) / (norm_a * norm_b))
        cosine_sim = max(-1.0, min(1.0, cosine_sim))

    sig_power = float(np.mean(a * a)) if a.size else 0.0
    if mse == 0.0:
        snr_db = float("inf") if sig_power > 0.0 else float("inf")
    elif sig_power == 0.0:
        snr_db = float("-inf")
    else:
        snr_db = float(10.0 * math.log10(sig_power / mse))

    return {
        "max_abs_err": max_abs_err,
        "rmse": rmse,
        "cosine_sim": cosine_sim,
        "snr_db": snr_db,
    }


__all__ = [
    "VALID_COMPRESS_MODES",
    "CompressedGDNTensor",
    "normalize_compress_mode",
    "get_gdn_compress_mode",
    "compressed_gdn_bytes_multiplier",
    "get_compression_stats",
    "reset_compression_stats",
    "compress_recurrent_state",
    "decompress_recurrent_state",
    "compress_stashed_checkpoint",
    "decompress_stashed_checkpoint",
    "measure_reconstruction_quality",
]
