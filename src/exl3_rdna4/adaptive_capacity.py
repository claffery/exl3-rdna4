"""Hardware-agnostic adaptive agent capacity management.

Discovers GPU VRAM, host RAM/swap, and KV/recurrent-state cache geometry at
runtime without assuming any fixed GPU or host memory size, then dynamically
evaluates safe agent concurrency ceilings and per-request admission decisions.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass
import math
import os
from pathlib import Path
import sys
import threading
import time
from typing import Any, Callable

from .adaptive_spec import read_amd_gpu_memory_mib, read_nvidia_smi_memory_mib
from .gdn_compress import compressed_gdn_bytes_multiplier

_MIB = float(1 << 20)
_KIB_TO_MIB = 1.0 / 1024.0
_CACHE_ALIGN_MIB = 256
_AUTO_MIN_CACHE_MIB = 512
_AUTO_RAM_RESERVE_FLOOR_MIB = 2048.0
_AUTO_RAM_RESERVE_FRACTION = 0.18
_AUTO_RAM_BUDGET_FRACTION = 0.65
_RUNTIME_RAM_RESERVE_FLOOR_MIB = 2048.0
_RUNTIME_RAM_RESERVE_FRACTION = 0.12
_PROBE_INTERVAL_S = 0.5
_EWMA_ALPHA = 0.2
_SWAP_DELTA_LOW_RAM_PAGES = 4096   # 16 MiB system-wide paging when RAM is near reserve
_SWAP_DELTA_SEVERE_PAGES = 16384   # 64 MiB system-wide paging burst regardless of RAM
_PROC_SWAP_DELTA_MIB_THRESHOLD = 16.0
_EVICTION_MIN_PROMPT_TOKENS = 2048
_HIGH_WARM_TTFT_S = 10.0
_HIGH_RESTORE_MS = 300.0
_LOW_DECODE_TPS = 10.0
_MIN_CALIBRATED_BPT = 64.0
_MAX_CALIBRATED_BPT = 16.0 * _MIB


@dataclass
class HardwareSnapshot:
    """Point-in-time snapshot of GPU and host memory telemetry."""

    backend: str = "unknown"
    vram_total_mib: float = 0.0
    vram_used_mib: float = 0.0
    vram_free_mib: float = 0.0
    gtt_total_mib: float | None = None
    gtt_used_mib: float | None = None
    ram_total_mib: float = 0.0
    ram_available_mib: float = 0.0
    gpu_reclaim_mib: float = 0.0
    swap_total_mib: float = 0.0
    swap_used_mib: float = 0.0
    process_rss_mib: float = 0.0
    process_swap_mib: float = 0.0
    vmstat_pswpin: int = 0
    vmstat_pswpout: int = 0

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class CacheGeometry:
    """Measured or estimated memory geometry of the inference cache pools."""

    vram_kv_pool_tokens: int
    vram_kv_bytes_per_token: float
    host_kv_bytes_per_token: float
    gdn_state_bytes_per_agent: float
    model_weight_vram_mib: float
    inference_workspace_mib: float
    host_kv_cache_mib: float
    host_state_cache_mib: float
    has_recurrent_state: bool
    host_kv_precommitted: bool = False
    host_kv_exact_tokens: int | None = None
    vision_vram_mib: float = 0.0

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class AdmissionDecision:
    """Result of checking whether a request/agent may be admitted right now."""

    allowed: bool
    action: str
    reason: str
    limiting_resource: str
    retry_after_s: float
    projected_context_mib: float
    estimated_new_agent_tokens: int
    capacity_snapshot: dict[str, Any]

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def _safe_int(value: Any) -> int | None:
    """Return an int if value is a real int/float (excluding bool/mocks), else None."""
    if isinstance(value, bool):
        return None
    if isinstance(value, int):
        return value
    if isinstance(value, float) and math.isfinite(value):
        return int(value)
    return None


def _safe_float(value: Any) -> float | None:
    """Return a float if value is a real int/float (excluding bool/mocks), else None."""
    if isinstance(value, bool):
        return None
    if isinstance(value, (int, float)) and math.isfinite(float(value)):
        return float(value)
    return None


def _parse_proc_kb_file(path: Path) -> dict[str, int]:
    """Parse key: <value> kB lines from Linux /proc files."""
    out: dict[str, int] = {}
    try:
        text = path.read_text(encoding="ascii", errors="ignore")
    except OSError:
        return out
    for line in text.splitlines():
        if ":" not in line:
            continue
        key, rest = line.split(":", 1)
        parts = rest.strip().split()
        if not parts:
            continue
        try:
            out[key.strip()] = int(parts[0])
        except ValueError:
            continue
    return out


def _read_linux_host_memory() -> dict[str, Any]:
    """Read host RAM, swap, process RSS/swap, and vmstat paging counters on Linux."""
    info: dict[str, Any] = {}
    meminfo = _parse_proc_kb_file(Path("/proc/meminfo"))
    if meminfo:
        mem_total_kb = meminfo.get("MemTotal", 0)
        if "MemAvailable" in meminfo:
            mem_avail_kb = meminfo["MemAvailable"]
        else:
            mem_avail_kb = (
                meminfo.get("MemFree", 0)
                + meminfo.get("Buffers", 0)
                + meminfo.get("Cached", 0)
            )
        swap_total_kb = meminfo.get("SwapTotal", 0)
        swap_free_kb = meminfo.get("SwapFree", 0)
        swap_used_kb = max(0, swap_total_kb - swap_free_kb)
        info["ram_total_mib"] = round(mem_total_kb * _KIB_TO_MIB, 1)
        info["ram_available_mib"] = round(mem_avail_kb * _KIB_TO_MIB, 1)
        info["gpu_reclaim_mib"] = round(meminfo.get("GPUReclaim", 0) * _KIB_TO_MIB, 1)
        info["swap_total_mib"] = round(swap_total_kb * _KIB_TO_MIB, 1)
        info["swap_used_mib"] = round(swap_used_kb * _KIB_TO_MIB, 1)

    status = _parse_proc_kb_file(Path("/proc/self/status"))
    if status:
        if "VmRSS" in status:
            info["process_rss_mib"] = round(status["VmRSS"] * _KIB_TO_MIB, 1)
        if "VmSwap" in status:
            info["process_swap_mib"] = round(status["VmSwap"] * _KIB_TO_MIB, 1)

    try:
        vmstat_text = Path("/proc/vmstat").read_text(encoding="ascii", errors="ignore")
        for line in vmstat_text.splitlines():
            parts = line.split()
            if len(parts) != 2:
                continue
            if parts[0] == "pswpin":
                info["vmstat_pswpin"] = int(parts[1])
            elif parts[0] == "pswpout":
                info["vmstat_pswpout"] = int(parts[1])
    except (OSError, ValueError):
        pass

    return info


def _read_windows_host_memory() -> dict[str, Any]:
    """Read host RAM and pagefile usage on Windows via GlobalMemoryStatusEx."""
    try:
        import ctypes
        from ctypes import wintypes

        class MEMORYSTATUSEX(ctypes.Structure):
            _fields_ = [
                ("dwLength", wintypes.DWORD),
                ("dwMemoryLoad", wintypes.DWORD),
                ("ullTotalPhys", ctypes.c_uint64),
                ("ullAvailPhys", ctypes.c_uint64),
                ("ullTotalPageFile", ctypes.c_uint64),
                ("ullAvailPageFile", ctypes.c_uint64),
                ("ullTotalVirtual", ctypes.c_uint64),
                ("ullAvailVirtual", ctypes.c_uint64),
                ("ullAvailExtendedVirtual", ctypes.c_uint64),
            ]

        stat = MEMORYSTATUSEX()
        stat.dwLength = ctypes.sizeof(MEMORYSTATUSEX)
        if not ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(stat)):
            return {}
        ram_total = stat.ullTotalPhys / _MIB
        ram_avail = stat.ullAvailPhys / _MIB
        swap_total = max(0.0, (stat.ullTotalPageFile - stat.ullTotalPhys) / _MIB)
        commit_used = max(0.0, (stat.ullTotalPageFile - stat.ullAvailPageFile) / _MIB)
        ram_used = max(0.0, ram_total - ram_avail)
        swap_used = max(0.0, min(swap_total, commit_used - ram_used))
        return {
            "ram_total_mib": round(ram_total, 1),
            "ram_available_mib": round(ram_avail, 1),
            "swap_total_mib": round(swap_total, 1),
            "swap_used_mib": round(swap_used, 1),
        }
    except Exception:
        return {}


def discover_hardware(sysfs_device: Path | str | None = None) -> HardwareSnapshot:
    """Discover GPU VRAM/GTT and host RAM/swap metrics on the current machine."""
    backend = "cpu"
    vram_total_mib = 0.0
    vram_used_mib = 0.0
    vram_free_mib = 0.0
    gtt_total_mib: float | None = None
    gtt_used_mib: float | None = None

    if os.name != "nt":
        amd_stats = read_amd_gpu_memory_mib(sysfs_device)
        if amd_stats:
            backend = "rocm"
            vram_total_mib = float(amd_stats.get("vram_total_mib", 0.0))
            vram_used_mib = float(amd_stats.get("vram_used_mib", 0.0))
            vram_free_mib = float(amd_stats.get("vram_free_mib", 0.0))
            if "gtt_total_mib" in amd_stats:
                gtt_total_mib = float(amd_stats["gtt_total_mib"])
            if "gtt_used_mib" in amd_stats:
                gtt_used_mib = float(amd_stats["gtt_used_mib"])

    if backend == "cpu":
        # Avoid importing torch (and creating a CUDA context) in lightweight
        # CLI/GUI/diagnostic callers when nvidia-smi can answer directly.
        if "torch" not in sys.modules:
            nv_stats = read_nvidia_smi_memory_mib()
            if nv_stats:
                backend = "cuda"
                vram_total_mib = float(nv_stats.get("vram_total_mib", 0.0))
                vram_used_mib = float(nv_stats.get("vram_used_mib", 0.0))
                vram_free_mib = float(nv_stats.get("vram_free_mib", 0.0))

    if backend == "cpu":
        try:
            import torch  # type: ignore[import-not-found]

            if torch.cuda.is_available():
                free_bytes, total_bytes = torch.cuda.mem_get_info()
                used_bytes = max(0, total_bytes - free_bytes)
                is_hip = bool(getattr(getattr(torch, "version", None), "hip", None))
                backend = "rocm" if is_hip else "cuda"
                vram_total_mib = round(total_bytes / _MIB, 1)
                vram_used_mib = round(used_bytes / _MIB, 1)
                vram_free_mib = round(free_bytes / _MIB, 1)
        except Exception:
            pass

    host = _read_windows_host_memory() if os.name == "nt" else _read_linux_host_memory()

    return HardwareSnapshot(
        backend=backend,
        vram_total_mib=vram_total_mib,
        vram_used_mib=vram_used_mib,
        vram_free_mib=vram_free_mib,
        gtt_total_mib=gtt_total_mib,
        gtt_used_mib=gtt_used_mib,
        ram_total_mib=float(host.get("ram_total_mib", 0.0)),
        ram_available_mib=float(host.get("ram_available_mib", 0.0)),
        gpu_reclaim_mib=float(host.get("gpu_reclaim_mib", 0.0)),
        swap_total_mib=float(host.get("swap_total_mib", 0.0)),
        swap_used_mib=float(host.get("swap_used_mib", 0.0)),
        process_rss_mib=float(host.get("process_rss_mib", 0.0)),
        process_swap_mib=float(host.get("process_swap_mib", 0.0)),
        vmstat_pswpin=int(host.get("vmstat_pswpin", 0)),
        vmstat_pswpout=int(host.get("vmstat_pswpout", 0)),
    )


def _tensor_nbytes(obj: Any) -> int | None:
    """Safely return tensor byte count without failing on mock or non-tensor objects."""
    if obj is None:
        return None
    try:
        nbytes = _safe_int(getattr(obj, "nbytes", None))
        if nbytes is not None and nbytes >= 0:
            return nbytes
        numel_fn = getattr(obj, "numel", None)
        esize_fn = getattr(obj, "element_size", None)
        if callable(numel_fn) and callable(esize_fn):
            numel = _safe_int(numel_fn())
            esize = _safe_int(esize_fn())
            if numel is not None and esize is not None and numel >= 0 and esize >= 0:
                return numel * esize
    except Exception:
        return None
    return None


def _iter_layer_values(container: Any) -> list[Any]:
    if isinstance(container, dict):
        return list(container.values())
    if isinstance(container, (list, tuple)):
        return list(container)
    return []


def _sum_object_tensor_bytes(obj: Any) -> int:
    """Sum unique tensor bytes attached to a cache layer object (dict or list/tuple attrs)."""
    if obj is None:
        return 0
    total = 0
    seen: set[int] = set()
    preferred = ("k", "v", "key_cache", "value_cache", "keys", "values", "storage", "kc", "vc", "ks", "vs", "k_scales", "v_scales", "raw_k", "raw_v")
    attrs_to_check: list[Any] = [getattr(obj, name, None) for name in preferred]
    try:
        attrs_to_check.extend(vars(obj).values())
    except TypeError:
        pass
    for val in attrs_to_check:
        if val is None:
            continue
        items = val if isinstance(val, (list, tuple)) else (val,)
        for item in items:
            if item is None:
                continue
            oid = id(item)
            if oid in seen:
                continue
            nb = _tensor_nbytes(item)
            if nb is not None and nb > 0:
                seen.add(oid)
                total += nb
    return total


def _inspect_layer_kv_bytes(cache: Any, max_tokens: int) -> float | None:
    """Sum K/V tensor bytes across cache layers (list or dict) and normalize per token."""
    if cache is None or max_tokens <= 0:
        return None
    try:
        layer_list = _iter_layer_values(getattr(cache, "layers", None))
        if not layer_list:
            return None
        total_bytes = sum(_sum_object_tensor_bytes(layer) for layer in layer_list)
        if total_bytes > 0:
            return float(total_bytes) / float(max_tokens)
    except Exception:
        return None
    return None


def _inspect_recurrent_layer_bytes(
    cache: Any,
    *,
    max_batch_size: int | None = None,
    max_history: int = 0,
) -> float | None:
    """Sum recurrent/GDN layer state bytes per active slot from cache.recurrent_layers."""
    if cache is None:
        return None
    try:
        rec_layers = _iter_layer_values(getattr(cache, "recurrent_layers", None))
        if not rec_layers:
            return None
        total_bytes = sum(_sum_object_tensor_bytes(layer) for layer in rec_layers)
        if total_bytes <= 0:
            return None
        max_bsz = _safe_int(max_batch_size) or _safe_int(getattr(cache, "max_batch_size", None))
        if not max_bsz or max_bsz <= 0:
            # Infer batch dimension from first recurrent tensor shape[0] if available.
            for layer in rec_layers:
                try:
                    layer_vals = vars(layer).values()
                except TypeError:
                    continue
                for val in layer_vals:
                    shape = getattr(val, "shape", None)
                    if isinstance(shape, (list, tuple)) and len(shape) >= 2:
                        dim0 = _safe_int(shape[0])
                        if dim0 and 1 <= dim0 <= 64:
                            max_bsz = dim0
                            break
                if max_bsz:
                    break
        hist = _safe_int(max_history) or _safe_int(getattr(cache, "max_history", None)) or 0
        # Rollback history stores extra per-slot snapshots (e.g. MTP4 max_history=4)
        # in addition to the active working slot; a stashed checkpoint stores 1 snapshot.
        per_slot_divisor = max(1, max_bsz or 1) * max(1, 1 + max(0, hist))
        return float(total_bytes) / float(per_slot_divisor)
    except Exception:
        return None


def _inspect_pool_bytes_mib(obj: Any, attrs: tuple[str, ...]) -> float | None:
    """Inspect a cache object's configured byte budget and convert to MiB."""
    if obj is None:
        return None
    for attr in attrs:
        val = _safe_float(getattr(obj, attr, None))
        if val is not None and val > 0:
            return val / _MIB
    return None


def _estimate_from_model_config(
    config: Any,
    kv_bits: int,
) -> tuple[float | None, float | None, bool | None]:
    """Estimate (kv_bytes_per_token, gdn_state_bytes_per_agent, has_recurrent_state) from config."""
    if config is None:
        return None, None, None

    num_layers = _safe_int(
        getattr(config, "num_hidden_layers", None) or getattr(config, "num_layers", None)
    )
    num_attn_heads = _safe_int(getattr(config, "num_attention_heads", None))
    num_kv_heads = _safe_int(
        getattr(config, "num_key_value_heads", None)
        or getattr(config, "num_kv_heads", None)
        or num_attn_heads
    )
    head_dim = _safe_int(getattr(config, "head_dim", None))
    if head_dim is None and num_attn_heads and num_attn_heads > 0:
        hidden_size = _safe_int(getattr(config, "hidden_size", None))
        if hidden_size and hidden_size > 0:
            head_dim = hidden_size // num_attn_heads

    has_recurrent: bool | None = None
    num_full_layers = num_layers
    num_rec_layers = 0

    layer_types = getattr(config, "layer_types", None)
    if isinstance(layer_types, (list, tuple)) and layer_types:
        full_count = 0
        rec_count = 0
        for lt in layer_types:
            if not isinstance(lt, str):
                continue
            low = lt.lower()
            if any(tok in low for tok in ("linear", "recurrent", "gdn", "mamba", "gated_delta")):
                rec_count += 1
            elif "attention" in low or "full" in low or "sliding" in low:
                full_count += 1
        if full_count > 0 or rec_count > 0:
            num_full_layers = full_count
            num_rec_layers = rec_count
            has_recurrent = rec_count > 0

    kv_bpt: float | None = None
    if num_full_layers and num_full_layers > 0 and num_kv_heads and num_kv_heads > 0 and head_dim and head_dim > 0:
        bits = max(1, int(kv_bits))
        scale_overhead = 1.08 if bits < 16 else 1.0
        kv_bpt = float(2 * num_full_layers * num_kv_heads * head_dim) * (bits / 8.0) * scale_overhead

    state_bytes: float | None = None
    if num_rec_layers > 0:
        v_heads = _safe_int(getattr(config, "linear_num_value_heads", None)) or _safe_int(
            getattr(config, "num_value_heads", None)
        )
        k_dim = _safe_int(getattr(config, "linear_key_head_dim", None)) or _safe_int(
            getattr(config, "key_head_dim", None)
        )
        v_dim = _safe_int(getattr(config, "linear_value_head_dim", None)) or _safe_int(
            getattr(config, "value_head_dim", None)
        )
        conv_k = _safe_int(getattr(config, "linear_conv_kernel_dim", None)) or 4
        if v_heads and k_dim and v_dim and v_heads > 0 and k_dim > 0 and v_dim > 0:
            # Recurrent matrix state in fp16/bf16 (2 bytes) plus small conv buffer.
            k_heads = _safe_int(getattr(config, "linear_num_key_heads", None)) or v_heads
            mat_bytes = v_heads * k_dim * v_dim * 2
            conv_bytes = (2 * k_heads * k_dim + v_heads * v_dim) * conv_k * 2
            state_bytes = float(num_rec_layers * (mat_bytes + conv_bytes))

    return kv_bpt, state_bytes, has_recurrent


def discover_cache_geometry(
    model: Any = None,
    cache: Any = None,
    generator: Any = None,
    *,
    draft_cache: Any = None,
    ctx: int = 32768,
    kv_bits: int = 4,
    cpu_cache_mib: float = 0.0,
    state_cache_mib: float = 0.0,
    max_batch_size: int | None = None,
    max_history: int = 0,
    vram_used_before_mib: float | None = None,
    vram_used_after_mib: float | None = None,
    gdn_compress_mode: str | None = None,
    vision_vram_mib: float = 0.0,
) -> CacheGeometry:
    """Inspect live model/cache/generator objects to derive cache memory geometry.

    Falls back cleanly to analytical estimates when optional attributes are
    absent or mocked.
    """
    if cache is None and generator is not None:
        cache = getattr(generator, "cache", None)
    if draft_cache is None and generator is not None:
        draft_cache = getattr(generator, "draft_cache", None)
    if model is None and generator is not None:
        model = getattr(generator, "model", None)

    vram_kv_pool_tokens = max(0, int(ctx))
    if cache is not None:
        for attr in ("max_num_tokens", "max_seq_len", "num_tokens"):
            val = _safe_int(getattr(cache, attr, None))
            if val is not None and val > 0:
                vram_kv_pool_tokens = val
                break
        else:
            num_pages = _safe_int(getattr(cache, "num_pages", None))
            page_size = _safe_int(getattr(cache, "page_size", None))
            if num_pages and page_size and num_pages > 0 and page_size > 0:
                vram_kv_pool_tokens = num_pages * page_size

    config = getattr(model, "config", None) if model is not None else None
    if config is None and model is not None:
        config = model
    cfg_kv_bpt, cfg_state_bytes, cfg_has_recurrent = _estimate_from_model_config(config, kv_bits)

    layer_kv_bpt = _inspect_layer_kv_bytes(cache, vram_kv_pool_tokens)
    draft_kv_bpt: float | None = None
    if draft_cache is not None and draft_cache is not cache:
        draft_pool_tokens = _safe_int(getattr(draft_cache, "max_num_tokens", None))
        if draft_pool_tokens is None or draft_pool_tokens <= 0:
            draft_pool_tokens = vram_kv_pool_tokens
        draft_kv_bpt = _inspect_layer_kv_bytes(draft_cache, draft_pool_tokens)
    extra_draft_bpt = draft_kv_bpt if (draft_kv_bpt is not None and draft_kv_bpt > 0) else 0.0
    if layer_kv_bpt is not None and layer_kv_bpt > 0:
        vram_kv_bytes_per_token = layer_kv_bpt + extra_draft_bpt
    elif cfg_kv_bpt is not None and cfg_kv_bpt > 0:
        vram_kv_bytes_per_token = cfg_kv_bpt + extra_draft_bpt
    else:
        # Generic analytical estimate scaled linearly with kv_bits.
        bits = max(1, int(kv_bits))
        scale_overhead = 1.08 if bits < 16 else 1.0
        vram_kv_bytes_per_token = 16384.0 * (bits / 4.0) * scale_overhead + extra_draft_bpt

    host_kv_bytes_per_token = vram_kv_bytes_per_token

    resolved_cpu_cache_mib = max(0.0, float(cpu_cache_mib))
    cpu_tier_obj = None
    for owner in (generator, cache):
        if owner is None:
            continue
        for sub_name in ("cpu_page_cache", "cpu_cache", "tier_cache"):
            sub = getattr(owner, sub_name, None)
            if sub is not None:
                cpu_tier_obj = sub
                if resolved_cpu_cache_mib <= 0.0:
                    found_mib = _inspect_pool_bytes_mib(
                        sub, ("max_bytes", "size_bytes", "cpu_cache_size", "tier_bytes", "capacity_bytes")
                    )
                    if found_mib is not None:
                        resolved_cpu_cache_mib = found_mib
                break
        if cpu_tier_obj is not None:
            break
    if resolved_cpu_cache_mib <= 0.0 and cache is not None:
        found_mib = _inspect_pool_bytes_mib(
            cache, ("cpu_cache_size", "host_kv_cache_bytes", "tier_max_bytes")
        )
        if found_mib is not None:
            resolved_cpu_cache_mib = found_mib

    # If host CPU tier exposes exact page byte geometry (e.g. ExLlamaV3 CPUPageCache), use it.
    host_kv_precommitted = False
    host_kv_exact_tokens: int | None = None
    if cpu_tier_obj is not None:
        tier_page_size = _safe_int(
            getattr(cpu_tier_obj, "page_size", None)
            or getattr(cache, "page_size", None)
        ) or 256
        tier_slot_size = _safe_float(
            getattr(cpu_tier_obj, "slot_size", None)
            or getattr(cpu_tier_obj, "page_bytes", None)
            or getattr(cpu_tier_obj, "bytes_per_page", None)
        )
        tier_max_slots = _safe_int(getattr(cpu_tier_obj, "max_slots", None))
        if tier_slot_size is not None and tier_slot_size > 0 and tier_page_size > 0:
            host_kv_bytes_per_token = tier_slot_size / float(tier_page_size)
            if tier_max_slots is not None and tier_max_slots > 0:
                host_kv_exact_tokens = tier_max_slots * tier_page_size
                host_kv_precommitted = True
                if resolved_cpu_cache_mib <= 0.0:
                    resolved_cpu_cache_mib = (tier_max_slots * tier_slot_size) / _MIB

    rec_cache = (
        getattr(generator, "recurrent_cache", None) if generator is not None else None
    ) or (getattr(cache, "recurrent_cache", None) if cache is not None else None)
    resolved_state_cache_mib = max(0.0, float(state_cache_mib))
    if resolved_state_cache_mib <= 0.0 and rec_cache is not None:
        found_mib = _inspect_pool_bytes_mib(
            rec_cache, ("max_size", "max_bytes", "cache_size", "state_size", "recurrent_cache_size", "capacity_bytes")
        )
        if found_mib is not None:
            resolved_state_cache_mib = found_mib
    if resolved_state_cache_mib <= 0.0 and cache is not None:
        found_mib = _inspect_pool_bytes_mib(
            cache, ("recurrent_cache_size", "state_cache_size")
        )
        if found_mib is not None:
            resolved_state_cache_mib = found_mib

    rec_layer_bytes = _inspect_recurrent_layer_bytes(
        cache, max_batch_size=max_batch_size, max_history=max_history
    )
    if cfg_has_recurrent is not None:
        has_recurrent_state = cfg_has_recurrent
    elif rec_layer_bytes is not None or rec_cache is not None or resolved_state_cache_mib > 0.0:
        has_recurrent_state = True
    else:
        has_recurrent_state = False

    gdn_state_bytes_per_agent = 0.0
    if has_recurrent_state:
        inspected_state_bytes: float | None = None
        if rec_cache is not None:
            for attr in ("slot_bytes", "state_bytes_per_slot", "entry_bytes", "state_bytes_per_agent"):
                val = _safe_float(getattr(rec_cache, attr, None))
                if val is not None and val > 0:
                    inspected_state_bytes = val
                    break
            if inspected_state_bytes is None:
                try:
                    rc_cur = _safe_float(getattr(rec_cache, "current_size", None))
                    rc_len = len(rec_cache) if hasattr(rec_cache, "__len__") else 0
                    if rc_cur and rc_cur > 0 and rc_len > 0:
                        inspected_state_bytes = rc_cur / float(rc_len)
                except Exception:
                    pass
        if inspected_state_bytes is None and cfg_state_bytes is not None and cfg_state_bytes > 0:
            inspected_state_bytes = cfg_state_bytes
        if inspected_state_bytes is None and rec_layer_bytes is not None and rec_layer_bytes > 0:
            inspected_state_bytes = rec_layer_bytes
        if inspected_state_bytes is not None:
            gdn_state_bytes_per_agent = inspected_state_bytes
        else:
            # Generic fallback when a recurrent cache exists without explicit per-slot dimensions.
            gdn_state_bytes_per_agent = 64.0 * _MIB
        gdn_state_bytes_per_agent *= compressed_gdn_bytes_multiplier(gdn_compress_mode, base_bytes_per_elem=2)

    model_weight_vram_mib = 0.0
    if vram_used_before_mib is not None and vram_used_after_mib is not None:
        model_weight_vram_mib = max(0.0, float(vram_used_after_mib) - float(vram_used_before_mib))

    inference_workspace_mib = 0.0
    if generator is not None:
        ws = _safe_float(getattr(generator, "workspace_mib", None))
        if ws is not None and ws >= 0.0:
            inference_workspace_mib = ws

    return CacheGeometry(
        vram_kv_pool_tokens=vram_kv_pool_tokens,
        vram_kv_bytes_per_token=float(vram_kv_bytes_per_token),
        host_kv_bytes_per_token=float(host_kv_bytes_per_token),
        gdn_state_bytes_per_agent=float(gdn_state_bytes_per_agent),
        model_weight_vram_mib=round(model_weight_vram_mib, 1),
        inference_workspace_mib=round(inference_workspace_mib, 1),
        host_kv_cache_mib=round(resolved_cpu_cache_mib, 1),
        host_state_cache_mib=round(resolved_state_cache_mib, 1),
        has_recurrent_state=has_recurrent_state,
        host_kv_precommitted=host_kv_precommitted,
        host_kv_exact_tokens=host_kv_exact_tokens,
        vision_vram_mib=round(max(0.0, float(vision_vram_mib)), 1),
    )


def _round_down_align(value_mib: float, align_mib: int = _CACHE_ALIGN_MIB) -> int:
    if value_mib <= 0.0:
        return 0
    return int(value_mib // align_mib) * align_mib


def auto_size_host_caches(
    hw: HardwareSnapshot,
    *,
    vram_kv_pool_tokens: int,
    host_kv_bytes_per_token: float,
    gdn_state_bytes_per_agent: float,
    has_recurrent_state: bool = True,
    requested_cpu_cache_mib: int = 0,
    requested_state_mib: int = 0,
) -> tuple[int, int]:
    """Compute safe (cpu_cache_mib, state_cache_mib) from live host RAM telemetry.

    Manual positive overrides are always honored verbatim. Values of 0 are
    auto-sized against the available host RAM minus a proportional OS reserve,
    capped at 65% of safe headroom and aligned to 256 MiB boundaries.
    """
    manual_kv = requested_cpu_cache_mib > 0
    manual_state = requested_state_mib > 0
    if manual_kv and manual_state:
        return int(requested_cpu_cache_mib), int(requested_state_mib)

    reserve_mib = max(_AUTO_RAM_RESERVE_FLOOR_MIB, _AUTO_RAM_RESERVE_FRACTION * hw.ram_total_mib)
    safe_budget_mib = max(0.0, hw.ram_available_mib - reserve_mib)
    total_auto_budget = safe_budget_mib * _AUTO_RAM_BUDGET_FRACTION

    kv_mib = int(requested_cpu_cache_mib) if manual_kv else 0
    state_mib = int(requested_state_mib) if manual_state else 0

    if not manual_kv and not manual_state:
        if total_auto_budget < _AUTO_MIN_CACHE_MIB:
            return 0, 0
        if has_recurrent_state:
            # Derive the KV vs GDN-state split from measured per-agent byte geometry
            # (targeting 1 compacted checkpoint per ~30K-token agent) rather than a
            # rigid 62/38 split, so long-context Q2 KV swarms get proportional RAM KV
            # headroom while scaling GDN checkpoints independently.
            if host_kv_bytes_per_token > 0.0 and gdn_state_bytes_per_agent > 0.0:
                ref_kv_bytes = 30000.0 * float(host_kv_bytes_per_token)
                raw_state_share = float(gdn_state_bytes_per_agent) / (
                    float(gdn_state_bytes_per_agent) + ref_kv_bytes
                )
                state_share = max(0.16, min(0.38, raw_state_share))
            else:
                state_share = 0.38
            kv_raw = total_auto_budget * (1.0 - state_share)
            state_raw = total_auto_budget * state_share
            kv_mib = _round_down_align(kv_raw)
            state_mib = _round_down_align(state_raw)
            if total_auto_budget >= _AUTO_MIN_CACHE_MIB * 2:
                if kv_mib < _AUTO_MIN_CACHE_MIB:
                    kv_mib = _AUTO_MIN_CACHE_MIB
                    state_mib = _round_down_align(max(0.0, total_auto_budget - kv_mib))
                if state_mib < _AUTO_MIN_CACHE_MIB and (total_auto_budget - kv_mib) >= _AUTO_MIN_CACHE_MIB:
                    state_mib = _AUTO_MIN_CACHE_MIB
            else:
                if kv_mib < _AUTO_MIN_CACHE_MIB:
                    kv_mib = _AUTO_MIN_CACHE_MIB
                state_mib = _round_down_align(max(0.0, total_auto_budget - kv_mib))
        else:
            kv_mib = _round_down_align(total_auto_budget)
            state_mib = 0
        return kv_mib, state_mib

    # One side manually specified, the other auto-sized from remaining budget.
    if not manual_kv:
        remaining = max(0.0, total_auto_budget - state_mib)
        kv_mib = _round_down_align(remaining) if remaining >= _AUTO_MIN_CACHE_MIB else 0
    if not manual_state:
        if has_recurrent_state:
            remaining = max(0.0, total_auto_budget - kv_mib)
            state_mib = _round_down_align(remaining) if remaining >= _AUTO_MIN_CACHE_MIB else 0
        else:
            state_mib = 0

    return kv_mib, state_mib


def _ewma(current: float | None, sample: float, alpha: float = _EWMA_ALPHA) -> float:
    if current is None:
        return sample
    return (1.0 - alpha) * current + alpha * sample


class AdaptiveCapacityManager:
    """Thread-safe dynamic concurrency controller and admission gate."""

    def __init__(
        self,
        *,
        geometry: CacheGeometry,
        max_gpu_batch: int = 4,
        gpu_batch_oversubscription: int = 4,
        manual_max_agent_slots: int | None = None,
        max_adaptive_agents: int | None = None,
        enforce: bool = False,
        growth_factor: float = 0.25,
        min_growth_tokens: int = 2048,
        default_agent_tokens: int = 16384,
        kv_utilization_target: float = 0.90,
        vram_min_free_mib: float = 64.0,
        cooldown_up_s: float = 15.0,
        cooldown_down_s: float = 5.0,
        hardware_probe: Callable[[], HardwareSnapshot] | None = None,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        self._lock = threading.RLock()
        self._geometry = geometry
        self._max_gpu_batch = max(1, int(max_gpu_batch))
        self._gpu_batch_oversubscription = max(1, int(gpu_batch_oversubscription))
        self._manual_max_agent_slots = (
            int(manual_max_agent_slots)
            if manual_max_agent_slots is not None and int(manual_max_agent_slots) > 0
            else None
        )
        self._max_adaptive_agents = (
            int(max_adaptive_agents)
            if max_adaptive_agents is not None and int(max_adaptive_agents) > 0
            else None
        )
        self._mode = "manual" if self._manual_max_agent_slots is not None else "adaptive"
        self.enforce = bool(enforce)
        self._growth_factor = max(0.0, float(growth_factor))
        self._min_growth_tokens = max(0, int(min_growth_tokens))
        self._default_agent_tokens = max(1, int(default_agent_tokens))
        self._kv_utilization_target = max(0.1, min(1.0, float(kv_utilization_target)))
        self._vram_min_free_mib = max(0.0, float(vram_min_free_mib))
        self._cooldown_up_s = max(0.0, float(cooldown_up_s))
        self._cooldown_down_s = max(0.0, float(cooldown_down_s))
        self._hardware_probe = hardware_probe or discover_hardware
        self._clock = clock

        self._host_kv_bytes_per_token = max(1.0, float(geometry.host_kv_bytes_per_token))

        # Cached hardware probe & swap baseline
        self._last_hw: HardwareSnapshot | None = None
        self._last_probe_at: float | None = None
        self._prev_pswpin: int | None = None
        self._prev_pswpout: int | None = None
        self._prev_process_swap_mib: float | None = None
        self._last_swap_pressure_at: float | None = None

        # Runtime telemetry EWMAs & counters
        self._turns_observed = 0
        self._restore_ms_ewma: float | None = None
        self._warm_ttft_s_ewma: float | None = None
        self._decode_tps_ewma: float | None = None
        self._queue_wait_s_ewma: float | None = None
        self._evictions_detected_total = 0
        self._last_eviction_at: float | None = None
        self._deferrals_total = 0
        self._last_deferral_reason = ""

        # Hysteresis / ramp state
        self._recommended_slots: int | None = None
        self._last_scale_up_at: float | None = None
        self._last_scale_down_at: float | None = None

    @property
    def mode(self) -> str:
        return self._mode

    @property
    def geometry(self) -> CacheGeometry:
        return self._geometry

    def reset_observations(self) -> None:
        """Reset startup warmup telemetry so conservative initial sizing applies to real load."""
        with self._lock:
            self._turns_observed = 0
            self._restore_ms_ewma = None
            self._warm_ttft_s_ewma = None
            self._decode_tps_ewma = None
            self._queue_wait_s_ewma = None
            self._recommended_slots = None
            self._last_scale_up_at = None
            self._last_scale_down_at = None
            self._evictions_detected_total = 0
            self._last_eviction_at = None
            self._deferrals_total = 0
            self._last_deferral_reason = ""

    def _project_tokens(self, current_tokens: int) -> int:
        cur = max(0, int(current_tokens))
        growth = max(self._min_growth_tokens, int(cur * self._growth_factor))
        return cur + growth

    def _host_kv_pool_tokens_locked(self) -> int:
        if self._geometry.host_kv_exact_tokens is not None and self._geometry.host_kv_exact_tokens > 0:
            return int(self._geometry.host_kv_exact_tokens)
        if self._geometry.host_kv_cache_mib <= 0.0:
            return 0
        return int((self._geometry.host_kv_cache_mib * _MIB) // self._host_kv_bytes_per_token)

    def _probe_hardware_locked(self, now: float, *, force: bool = False) -> HardwareSnapshot:
        should_probe = (
            force
            or self._last_hw is None
            or self._last_probe_at is None
            or (now - self._last_probe_at) >= _PROBE_INTERVAL_S
        )
        if not should_probe and self._last_hw is not None:
            return self._last_hw

        hw = self._hardware_probe()
        self._last_hw = hw
        self._last_probe_at = now

        if self._prev_pswpin is not None and self._prev_pswpout is not None:
            swap_delta = max(0, hw.vmstat_pswpin - self._prev_pswpin) + max(
                0, hw.vmstat_pswpout - self._prev_pswpout
            )
            proc_swap_delta = max(0.0, hw.process_swap_mib - (self._prev_process_swap_mib or 0.0))
            ram_tight = (
                hw.ram_total_mib > 0.0
                and hw.ram_available_mib < self._ram_reserve_mib(hw) * 1.5
            )
            if (
                proc_swap_delta > _PROC_SWAP_DELTA_MIB_THRESHOLD
                or (hw.process_swap_mib > 0.0 and swap_delta >= _SWAP_DELTA_SEVERE_PAGES)
                or (ram_tight and swap_delta >= _SWAP_DELTA_LOW_RAM_PAGES)
            ):
                self._last_swap_pressure_at = now

        self._prev_pswpin = hw.vmstat_pswpin
        self._prev_pswpout = hw.vmstat_pswpout
        self._prev_process_swap_mib = hw.process_swap_mib
        return hw

    def _swap_pressure_active_locked(self, now: float) -> bool:
        if self._last_swap_pressure_at is None:
            return False
        return (now - self._last_swap_pressure_at) < self._cooldown_up_s

    def _eviction_pressure_active_locked(self, now: float) -> bool:
        if self._last_eviction_at is None:
            return False
        return (now - self._last_eviction_at) < self._cooldown_up_s

    def _latency_pressure_flags_locked(self) -> list[str]:
        flags: list[str] = []
        if self._warm_ttft_s_ewma is not None and self._warm_ttft_s_ewma > _HIGH_WARM_TTFT_S:
            flags.append("warm_ttft")
        if self._restore_ms_ewma is not None and self._restore_ms_ewma > _HIGH_RESTORE_MS:
            flags.append("restore_ms")
        if (
            self._decode_tps_ewma is not None
            and self._decode_tps_ewma > 0.0
            and self._decode_tps_ewma < _LOW_DECODE_TPS
        ):
            flags.append("decode_tps")
        return flags

    def _ram_reserve_mib(self, hw: HardwareSnapshot) -> float:
        return max(_RUNTIME_RAM_RESERVE_FLOOR_MIB, _RUNTIME_RAM_RESERVE_FRACTION * hw.ram_total_mib)

    def observe_turn(
        self,
        *,
        prompt_tokens: int,
        decoded_tokens: int,
        cached_tokens: int,
        is_returning_agent: bool,
        restore_ms: float = 0.0,
        ttft_s: float = 0.0,
        decode_tps: float = 0.0,
        queue_wait_s: float = 0.0,
        tier_cached_tokens: int = 0,
        alloc_tier_bytes: int = 0,
        recurrent_state_bytes_per_entry: float = 0.0,
        recurrent_live_evictions: int = 0,
    ) -> None:
        """Record O(1) per-turn runtime telemetry and calibrate KV/state density."""
        del decoded_tokens  # Reserved for future decode-growth calibration.
        with self._lock:
            now = self._clock()
            self._turns_observed += 1

            if (
                is_returning_agent
                and cached_tokens == 0
                and prompt_tokens >= _EVICTION_MIN_PROMPT_TOKENS
            ):
                self._evictions_detected_total += 1
                self._last_eviction_at = now
            elif recurrent_live_evictions > 0:
                self._evictions_detected_total += int(recurrent_live_evictions)
                self._last_eviction_at = now

            if restore_ms > 0.0:
                self._restore_ms_ewma = _ewma(self._restore_ms_ewma, float(restore_ms))
            if is_returning_agent and ttft_s > 0.0:
                self._warm_ttft_s_ewma = _ewma(self._warm_ttft_s_ewma, float(ttft_s))
            if decode_tps > 0.0:
                self._decode_tps_ewma = _ewma(self._decode_tps_ewma, float(decode_tps))
            if queue_wait_s > 0.0:
                self._queue_wait_s_ewma = _ewma(self._queue_wait_s_ewma, float(queue_wait_s))

            if tier_cached_tokens > 0 and alloc_tier_bytes > 0:
                measured_bpt = float(alloc_tier_bytes) / float(tier_cached_tokens)
                if _MIN_CALIBRATED_BPT <= measured_bpt <= _MAX_CALIBRATED_BPT:
                    self._host_kv_bytes_per_token = _ewma(
                        self._host_kv_bytes_per_token, measured_bpt
                    )
            if recurrent_state_bytes_per_entry > 0.0 and self._geometry.has_recurrent_state:
                self._geometry.gdn_state_bytes_per_agent = _ewma(
                    self._geometry.gdn_state_bytes_per_agent or recurrent_state_bytes_per_entry,
                    float(recurrent_state_bytes_per_entry),
                )

    def _compute_state_locked(
        self,
        agent_records: list[dict[str, Any]],
        *,
        active_gpu_slots: int = 0,
        queued_requests: int = 0,
        force_probe: bool = False,
    ) -> dict[str, Any]:
        now = self._clock()
        hw = self._probe_hardware_locked(now, force=force_probe)

        occupied = len(agent_records)
        cur_tokens = 0
        proj_tokens = 0
        ram_resident_agents = 0
        for rec in agent_records:
            c = max(0, int(rec.get("context_tokens", 0) or 0))
            cur_tokens += c
            proj_tokens += self._project_tokens(c)
            tier = str(rec.get("cache_tier", "")).lower()
            if tier in ("ram", "host", "cpu"):
                ram_resident_agents += 1

        vram_kv_pool_tokens = max(0, int(self._geometry.vram_kv_pool_tokens))
        host_kv_pool_tokens = self._host_kv_pool_tokens_locked()
        total_kv_tokens = vram_kv_pool_tokens + host_kv_pool_tokens
        usable_kv_tokens = int(total_kv_tokens * self._kv_utilization_target)

        state_bytes_per_agent = (
            float(self._geometry.gdn_state_bytes_per_agent)
            if self._geometry.has_recurrent_state
            else 0.0
        )
        cur_context_mib = (
            cur_tokens * self._host_kv_bytes_per_token + occupied * state_bytes_per_agent
        ) / _MIB
        proj_context_mib = (
            proj_tokens * self._host_kv_bytes_per_token + occupied * state_bytes_per_agent
        ) / _MIB

        default_proj = self._project_tokens(self._default_agent_tokens)
        per_new_agent_mib = (
            default_proj * self._host_kv_bytes_per_token + state_bytes_per_agent
        ) / _MIB

        # 1. KV ceiling (token-aware across unequal contexts).
        remaining_kv = usable_kv_tokens - proj_tokens
        kv_oversubscribed = total_kv_tokens > 0 and remaining_kv < 0
        if usable_kv_tokens <= 0:
            cap_by_kv = 1
        elif remaining_kv >= 0:
            cap_by_kv = max(1, occupied + int(remaining_kv // max(1, default_proj)))
        else:
            deficit_slots = max(1, int(math.ceil(abs(remaining_kv) / float(max(1, default_proj)))))
            cap_by_kv = max(1, occupied - deficit_slots)
        kv_resource_name = (
            "host_kv_cache"
            if host_kv_pool_tokens > 0
            and (proj_tokens + default_proj > vram_kv_pool_tokens or vram_kv_pool_tokens == 0)
            else "kv_pool"
        )

        # 2. Recurrent state cache ceiling.
        cap_by_state: int | None = None
        if self._geometry.has_recurrent_state and state_bytes_per_agent > 0.0:
            if self._geometry.host_state_cache_mib > 0.0:
                state_budget_bytes = self._geometry.host_state_cache_mib * _MIB
                cap_by_state = max(1, int(state_budget_bytes // state_bytes_per_agent))
            else:
                cap_by_state = max(1, self._max_gpu_batch)

        # 3. Host RAM ceiling.
        # When host_kv_precommitted is True (e.g. ExLlamaV3 CPUPageCache PinnedArena),
        # host KV RAM is already committed up front in process RSS; only dynamic
        # recurrent state checkpoints consume additional unallocated host RAM.
        cap_by_ram: int | None = None
        ram_reserve_mib = self._ram_reserve_mib(hw)
        ram_headroom_mib: float | None = None
        ram_critical = False
        incremental_ram_per_agent_mib = (
            (state_bytes_per_agent / _MIB)
            if self._geometry.host_kv_precommitted
            else per_new_agent_mib
        )
        if hw.ram_total_mib > 0.0:
            ram_headroom_mib = hw.ram_available_mib - ram_reserve_mib
            if ram_headroom_mib <= 0.0:
                ram_critical = True
                cap_by_ram = max(1, occupied)
            elif incremental_ram_per_agent_mib > 0.0:
                additional_ram = int(ram_headroom_mib // max(1.0, incremental_ram_per_agent_mib))
                cap_by_ram = max(1, occupied + additional_ram)
            else:
                cap_by_ram = None

        # 4. GPU VRAM ceiling.
        # Note: EXL3 pre-allocates model weights, VRAM KV pool, and workspace
        # at startup, so ~160-300 MiB driver-free VRAM is normal steady state
        # and RAM-switched agents do not allocate additional VRAM. Only drop
        # capacity when free VRAM falls below the critical floor (e.g., external
        # GPU memory pressure), and pause upward scaling in the narrow buffer
        # band just above the floor without collapsing idle slot estimates.
        cap_by_vram: int | None = None
        vram_critical = False
        vram_elevated = False
        if hw.vram_total_mib > 0.0:
            if hw.vram_free_mib < self._vram_min_free_mib:
                vram_critical = True
                cap_by_vram = max(1, occupied)
            elif hw.vram_free_mib < self._vram_min_free_mib * 1.25:
                vram_elevated = True

        # 5. Productive GPU concurrency ceiling (prevents unbounded queue contention
        # even when host RAM can store far more dormant contexts than the GPU can serve).
        cap_by_gpu_concurrency = max(1, self._max_gpu_batch * self._gpu_batch_oversubscription)

        # 6. Pressure ceiling (swap, eviction, latency).
        swap_active = self._swap_pressure_active_locked(now)
        eviction_active = self._eviction_pressure_active_locked(now)
        latency_flags = self._latency_pressure_flags_locked()
        latency_active = len(latency_flags) > 0
        cap_by_pressure: int | None = None
        if swap_active or eviction_active or latency_active:
            cap_by_pressure = max(1, occupied)

        # Determine raw cap & primary limiting resource.
        candidates: list[tuple[str, int]] = [
            (kv_resource_name, cap_by_kv),
            ("gpu_batch_concurrency", cap_by_gpu_concurrency),
        ]
        if self._max_adaptive_agents is not None:
            candidates.append(("adaptive_cap", self._max_adaptive_agents))
        if cap_by_state is not None:
            candidates.append(("host_state_cache", cap_by_state))
        if cap_by_ram is not None:
            candidates.append(("system_ram", cap_by_ram))
        if cap_by_vram is not None:
            candidates.append(("gpu_vram", cap_by_vram))
        if cap_by_pressure is not None:
            p_name = (
                "eviction_pressure"
                if eviction_active
                else "swap_pressure"
                if swap_active
                else "latency_pressure"
            )
            candidates.append((p_name, cap_by_pressure))

        raw_cap = max(1, min(val for _, val in candidates))

        if eviction_active:
            limiting_resource = "eviction_pressure"
        elif swap_active:
            limiting_resource = "swap_pressure"
        elif vram_critical:
            limiting_resource = "gpu_vram"
        elif ram_critical:
            limiting_resource = "system_ram"
        else:
            limiting_resource = "none"
            for name, val in candidates:
                if val == raw_cap:
                    limiting_resource = name
                    break

        # Determine pressure level.
        if ram_critical or vram_critical or swap_active or eviction_active or kv_oversubscribed:
            pressure_level = "critical"
        elif (
            occupied > raw_cap
            or (total_kv_tokens > 0 and proj_tokens >= 0.85 * total_kv_tokens)
            or len(latency_flags) >= 2
            or (ram_headroom_mib is not None and ram_headroom_mib < per_new_agent_mib)
        ):
            pressure_level = "high"
        elif (
            vram_elevated
            or latency_active
            or (total_kv_tokens > 0 and proj_tokens >= 0.70 * total_kv_tokens)
            or (
                cap_by_state is not None
                and self._geometry.host_state_cache_mib > 0.0
                and occupied >= 0.85 * cap_by_state
            )
        ):
            pressure_level = "elevated"
        else:
            pressure_level = "nominal"

        # Conservative initial cap + progressive ramp + cooldown/hysteresis.
        # Hard memory/context bounds (KV, state, RAM) and critical pressure shrink
        # immediately so unequal contexts and external spikes never oversubscribe.
        # Transient non-critical pressure waits for cooldown_down_s.
        hard_candidates = [cap_by_kv, cap_by_gpu_concurrency]
        if self._max_adaptive_agents is not None:
            hard_candidates.append(self._max_adaptive_agents)
        if cap_by_state is not None:
            hard_candidates.append(cap_by_state)
        if cap_by_ram is not None:
            hard_candidates.append(cap_by_ram)
        hard_cap = max(1, min(hard_candidates))

        if self._recommended_slots is None:
            if raw_cap > self._max_gpu_batch * 2 and self._turns_observed < 2:
                recommended = max(1, min(raw_cap, self._max_gpu_batch * 2))
            else:
                recommended = raw_cap
            self._recommended_slots = recommended
            self._last_scale_up_at = now
            self._last_scale_down_at = now
        else:
            cur_rec = self._recommended_slots
            if raw_cap < cur_rec:
                if pressure_level == "critical" or hard_cap < cur_rec:
                    recommended = raw_cap if pressure_level == "critical" else min(raw_cap, hard_cap)
                    self._recommended_slots = max(1, recommended)
                    self._last_scale_down_at = now
                elif (now - (self._last_scale_down_at or 0.0)) >= self._cooldown_down_s:
                    self._recommended_slots = max(1, raw_cap)
                    self._last_scale_down_at = now
                else:
                    recommended = cur_rec
            elif raw_cap > cur_rec:
                if pressure_level == "nominal" and (now - (self._last_scale_up_at or 0.0)) >= self._cooldown_up_s:
                    step = min(2, raw_cap - cur_rec)
                    self._recommended_slots = cur_rec + step
                    self._last_scale_up_at = now
            recommended = self._recommended_slots

        if self._mode == "manual" and self._manual_max_agent_slots is not None:
            effective = self._manual_max_agent_slots
            if limiting_resource == "none" or (
                pressure_level == "nominal" and self._manual_max_agent_slots < raw_cap
            ):
                limiting_resource = "manual_cap"
        else:
            effective = recommended

        if ram_critical or vram_critical or swap_active or eviction_active:
            available = 0
        else:
            available = max(0, effective - occupied)
        oversubscribed = max(0, occupied - recommended)

        # Gentle GPU batch adjustment only under severe VRAM or decode-latency pressure.
        rec_gpu_batch = self._max_gpu_batch
        if vram_critical:
            rec_gpu_batch = max(1, self._max_gpu_batch // 2)
        elif (
            self._decode_tps_ewma is not None
            and self._decode_tps_ewma > 0.0
            and self._decode_tps_ewma < _LOW_DECODE_TPS
        ):
            rec_gpu_batch = max(1, self._max_gpu_batch - 1)

        snapshot: dict[str, Any] = {
            "mode": self._mode,
            "enforce": self.enforce,
            "recommended_agent_slots": int(recommended),
            "effective_agent_slots": int(effective),
            "occupied_agent_slots": int(occupied),
            "available_agent_slots": int(available),
            "oversubscribed": int(oversubscribed),
            "max_gpu_batch": int(self._max_gpu_batch),
            "recommended_gpu_batch": int(rec_gpu_batch),
            "active_gpu_slots": int(active_gpu_slots),
            "queued_requests": int(queued_requests),
            "ram_resident_agents": int(ram_resident_agents),
            "vram_kv_pool_tokens": int(vram_kv_pool_tokens),
            "host_kv_cache_mib": round(float(self._geometry.host_kv_cache_mib), 1),
            "host_kv_pool_tokens": int(host_kv_pool_tokens),
            "host_state_cache_mib": round(float(self._geometry.host_state_cache_mib), 1),
            "current_context_tokens": int(cur_tokens),
            "projected_context_tokens": int(proj_tokens),
            "current_context_mib": round(cur_context_mib, 2),
            "projected_context_mib": round(proj_context_mib, 2),
            "limiting_resource": limiting_resource,
            "pressure_level": pressure_level,
            "deferral_reason": self._last_deferral_reason,
            "deferrals_total": int(self._deferrals_total),
            "evictions_detected_total": int(self._evictions_detected_total),
            "ceilings": {
                "kv": int(cap_by_kv),
                "state": int(cap_by_state) if cap_by_state is not None else None,
                "ram": int(cap_by_ram) if cap_by_ram is not None else None,
                "vram": int(cap_by_vram) if cap_by_vram is not None else None,
                "gpu_concurrency": int(cap_by_gpu_concurrency),
                "adaptive_cap": self._max_adaptive_agents,
                "pressure": int(cap_by_pressure) if cap_by_pressure is not None else None,
                "manual": self._manual_max_agent_slots,
            },
            "hardware": {
                **hw.to_dict(),
                "ram_reserve_mib": round(ram_reserve_mib, 1),
                "vram_kv_bytes_per_token": round(self._geometry.vram_kv_bytes_per_token, 2),
                "host_kv_bytes_per_token": round(self._host_kv_bytes_per_token, 2),
                "gdn_state_bytes_per_agent": round(state_bytes_per_agent, 1),
                "has_recurrent_state": bool(self._geometry.has_recurrent_state),
                "model_weight_vram_mib": round(self._geometry.model_weight_vram_mib, 1),
                "inference_workspace_mib": round(self._geometry.inference_workspace_mib, 1),
                "vision_vram_mib": round(float(self._geometry.vision_vram_mib), 1),
            },
            "performance": {
                "restore_ms_ewma": round(self._restore_ms_ewma, 2)
                if self._restore_ms_ewma is not None
                else None,
                "warm_ttft_s_ewma": round(self._warm_ttft_s_ewma, 3)
                if self._warm_ttft_s_ewma is not None
                else None,
                "decode_tps_ewma": round(self._decode_tps_ewma, 2)
                if self._decode_tps_ewma is not None
                else None,
                "queue_wait_s_ewma": round(self._queue_wait_s_ewma, 3)
                if self._queue_wait_s_ewma is not None
                else None,
                "turns_observed": int(self._turns_observed),
            },
        }

        return {
            "snapshot": snapshot,
            "now": now,
            "hw": hw,
            "usable_kv_tokens": usable_kv_tokens,
            "kv_resource_name": kv_resource_name,
            "cap_by_state": cap_by_state,
            "ram_reserve_mib": ram_reserve_mib,
            "swap_active": swap_active,
            "eviction_active": eviction_active,
            "vram_critical": vram_critical,
            "state_bytes_per_agent": state_bytes_per_agent,
        }

    def evaluate(
        self,
        agent_records: list[dict[str, Any]],
        *,
        active_gpu_slots: int = 0,
        queued_requests: int = 0,
        force_probe: bool = False,
    ) -> dict[str, Any]:
        """Evaluate current memory headroom, pressure level, and safe agent capacity."""
        with self._lock:
            state = self._compute_state_locked(
                agent_records,
                active_gpu_slots=active_gpu_slots,
                queued_requests=queued_requests,
                force_probe=force_probe,
            )
            return state["snapshot"]

    def check_admission(
        self,
        agent_records: list[dict[str, Any]],
        *,
        is_existing_agent: bool,
        estimated_prompt_tokens: int = 0,
        active_gpu_slots: int = 0,
        queued_requests: int = 0,
    ) -> AdmissionDecision:
        """Decide whether to admit or defer an incoming agent request.

        Existing agents are always admitted so active contexts are never
        abruptly evicted or starved.
        """
        with self._lock:
            state = self._compute_state_locked(
                agent_records,
                active_gpu_slots=active_gpu_slots,
                queued_requests=queued_requests,
            )
            snap = state["snapshot"]
            if is_existing_agent:
                return AdmissionDecision(
                    allowed=True,
                    action="admit",
                    reason="existing_agent",
                    limiting_resource="none",
                    retry_after_s=0.0,
                    projected_context_mib=snap["projected_context_mib"],
                    estimated_new_agent_tokens=max(0, int(estimated_prompt_tokens)),
                    capacity_snapshot=snap,
                )

            now: float = state["now"]
            hw: HardwareSnapshot = state["hw"]
            usable_kv_tokens: int = state["usable_kv_tokens"]
            kv_resource_name: str = state["kv_resource_name"]
            cap_by_state: int | None = state["cap_by_state"]
            ram_reserve_mib: float = state["ram_reserve_mib"]
            swap_active: bool = state["swap_active"]
            eviction_active: bool = state["eviction_active"]
            vram_critical: bool = state["vram_critical"]
            state_bytes_per_agent: float = state["state_bytes_per_agent"]

            occupied = snap["occupied_agent_slots"]
            effective = snap["effective_agent_slots"]
            base_est = max(int(estimated_prompt_tokens), self._default_agent_tokens)
            est_new_tokens = self._project_tokens(base_est)
            est_new_mib = (
                est_new_tokens * self._host_kv_bytes_per_token + state_bytes_per_agent
            ) / _MIB
            projected_with_new_mib = round(snap["projected_context_mib"] + est_new_mib, 2)
            projected_with_new_tokens = snap["projected_context_tokens"] + est_new_tokens

            defer_reason = ""
            limiting = snap["limiting_resource"]
            retry_after_s = 0.0

            if eviction_active:
                defer_reason = "eviction_pressure_active"
                limiting = "eviction_pressure"
                elapsed = now - (self._last_eviction_at or now)
                retry_after_s = max(1.0, round(self._cooldown_up_s - elapsed, 1))
            elif swap_active:
                defer_reason = "swap_pressure_active"
                limiting = "swap_pressure"
                elapsed = now - (self._last_swap_pressure_at or now)
                retry_after_s = max(1.0, round(self._cooldown_up_s - elapsed, 1))
            elif vram_critical:
                defer_reason = (
                    f"gpu_vram_free_below_floor ({hw.vram_free_mib:.0f} MiB < "
                    f"{self._vram_min_free_mib:.0f} MiB)"
                )
                limiting = "gpu_vram"
                retry_after_s = max(1.0, round(self._cooldown_down_s, 1))
            elif (
                hw.ram_total_mib > 0.0
                and (hw.ram_available_mib - ram_reserve_mib)
                < ((state_bytes_per_agent / _MIB) if self._geometry.host_kv_precommitted else est_new_mib)
            ):
                needed_ram_mib = (
                    (state_bytes_per_agent / _MIB)
                    if self._geometry.host_kv_precommitted
                    else est_new_mib
                )
                defer_reason = (
                    f"insufficient_system_ram_headroom "
                    f"({max(0.0, hw.ram_available_mib - ram_reserve_mib):.0f} MiB < "
                    f"{needed_ram_mib:.0f} MiB)"
                )
                limiting = "system_ram"
                retry_after_s = max(1.0, round(self._cooldown_down_s, 1))
            elif usable_kv_tokens > 0 and projected_with_new_tokens > usable_kv_tokens:
                defer_reason = (
                    f"kv_pool_eviction_risk ({projected_with_new_tokens} > {usable_kv_tokens} tokens)"
                )
                limiting = kv_resource_name
                retry_after_s = max(1.0, round(self._cooldown_down_s, 1))
            elif (
                cap_by_state is not None
                and self._geometry.has_recurrent_state
                and self._geometry.host_state_cache_mib > 0.0
                and (occupied + 1) > cap_by_state
            ):
                defer_reason = f"host_state_cache_full ({occupied}/{cap_by_state} agents)"
                limiting = "host_state_cache"
                retry_after_s = max(1.0, round(self._cooldown_down_s, 1))
            elif occupied >= effective:
                if self._mode == "manual":
                    defer_reason = f"manual_cap_reached ({occupied}/{effective} agents)"
                    limiting = "manual_cap"
                else:
                    defer_reason = f"{limiting}_capacity_reached ({occupied}/{effective} agents)"
                retry_after_s = max(1.0, round(self._cooldown_down_s, 1))

            if defer_reason:
                self._deferrals_total += 1
                self._last_deferral_reason = defer_reason
                snap["deferrals_total"] = int(self._deferrals_total)
                snap["deferral_reason"] = defer_reason
                snap["limiting_resource"] = limiting
                return AdmissionDecision(
                    allowed=False,
                    action="defer",
                    reason=defer_reason,
                    limiting_resource=limiting,
                    retry_after_s=retry_after_s,
                    projected_context_mib=projected_with_new_mib,
                    estimated_new_agent_tokens=int(est_new_tokens),
                    capacity_snapshot=snap,
                )

            return AdmissionDecision(
                allowed=True,
                action="admit",
                reason="ok",
                limiting_resource=snap["limiting_resource"],
                retry_after_s=0.0,
                projected_context_mib=projected_with_new_mib,
                estimated_new_agent_tokens=int(est_new_tokens),
                capacity_snapshot=snap,
            )
