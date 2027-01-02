"""RDNA 4 (gfx1201) QSA sparse attention auto-tuner and context-adaptive split-K planner.

Pure-Python analytical hardware model, LDS/occupancy estimator, persistent JSON
autotune cache, and opt-in runtime hook for ExLlamaV3 ``BCAttn`` QSA Triton kernels.

No ``torch`` or ``triton`` import is required for the planner, cache, or unit tests.
Runtime hooking activates only when ``EXL3_QSA_GFX1201_TUNE=1`` (default ``0``) or
``force=True`` is passed to :func:`enable_gfx1201_qsa_tuning`.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass
import json
import math
import os
from pathlib import Path
import tempfile
import threading
from typing import Any, Callable, Mapping

DEFAULT_CACHE_PATH = Path.home() / ".cache" / "exl3-rdna4" / "qsa_gfx1201_tune.json"
DEFAULT_BSZ_BUCKETS = (1, 2, 4, 6, 8)
DEFAULT_KV_BUCKETS = (4096, 16384, 42000, 131072, 327680, 524288)
_LDS_ALIGN_BYTES = 256


def qsa_tuning_enabled() -> bool:
    """Return True when ``EXL3_QSA_GFX1201_TUNE`` is enabled (default ``0``)."""
    return os.environ.get("EXL3_QSA_GFX1201_TUNE", "0").strip().lower() in (
        "1",
        "true",
        "yes",
        "on",
    )


def _ceil_pow2(n: int) -> int:
    n = max(1, int(n))
    return 1 << (n - 1).bit_length()


def _nearest_power_of_two(n: int, lo: int = 1, hi: int = 32) -> int:
    p = _ceil_pow2(max(lo, int(n)))
    return max(lo, min(hi, p))


def _align_up(n: int, align: int) -> int:
    return ((n + align - 1) // align) * align


def bsz_bucket(bsz: int) -> int:
    """Map a batch size to a canonical autotune bucket."""
    b = max(1, int(bsz))
    for bucket in DEFAULT_BSZ_BUCKETS:
        if b <= bucket:
            return bucket
    return _ceil_pow2(b)


def kv_len_bucket(kv_len: int) -> int:
    """Map a KV sequence length to a canonical autotune bucket."""
    k = max(1, int(kv_len))
    for bucket in DEFAULT_KV_BUCKETS:
        if k <= bucket:
            return bucket
    return _ceil_pow2(k)


def make_tune_key(
    arch: str,
    phase: str,
    kv_bits: int,
    head_dim: int,
    bsz: int,
    kv_len: int,
) -> str:
    """Build a canonical JSON-safe cache key."""
    return (
        f"{arch}|{phase}|kv{int(kv_bits)}|d{int(head_dim)}"
        f"|b{bsz_bucket(bsz)}|k{kv_len_bucket(kv_len)}"
    )


@dataclass(frozen=True)
class RDNAArchSpec:
    """Architectural parameters for an RDNA GPU SKU."""

    name: str
    num_wgps: int
    num_cus: int
    wave_size: int = 32
    lds_bytes_per_wgp: int = 65536
    vgprs_per_lane: int = 256
    max_waves_per_wgp: int = 32
    max_warps_per_block: int = 16
    default_pointer_range_32: bool = True

    @property
    def max_threads_per_wgp(self) -> int:
        return self.max_waves_per_wgp * self.wave_size

    @property
    def lds_bytes_per_cu(self) -> int:
        ratio = max(1, self.num_cus // max(1, self.num_wgps))
        return self.lds_bytes_per_wgp // ratio


@dataclass(frozen=True)
class GFX1201Spec(RDNAArchSpec):
    """AMD RDNA 4 (gfx1201 / RX 9070 XT) hardware specification."""

    name: str = "gfx1201"
    num_wgps: int = 32
    num_cus: int = 64
    wave_size: int = 32
    lds_bytes_per_wgp: int = 65536
    vgprs_per_lane: int = 256
    max_waves_per_wgp: int = 32
    max_warps_per_block: int = 16
    default_pointer_range_32: bool = True


@dataclass(frozen=True)
class QSALaunchConfig:
    """Resolved Triton launch configuration for ExLlamaV3 QSA sparse attention."""

    block_h: int
    block_n: int
    num_warps: int
    num_stages: int
    split_k: int
    waves_per_eu: int
    pointer_range_32: bool
    estimated_lds_bytes: int
    estimated_wgp_occupancy: float

    def blocks_per_wgp(self, arch: RDNAArchSpec = GFX1201Spec()) -> int:
        return estimate_blocks_per_wgp(self.estimated_lds_bytes, self.num_warps, arch)

    def to_triton_kwargs(self) -> dict[str, Any]:
        return {
            "BLOCK_H": self.block_h,
            "BLOCK_N": self.block_n,
            "num_warps": self.num_warps,
            "num_stages": self.num_stages,
            "waves_per_eu": self.waves_per_eu,
            "pointer_range_32": self.pointer_range_32,
        }

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> "QSALaunchConfig":
        return cls(
            block_h=int(data["block_h"]),
            block_n=int(data["block_n"]),
            num_warps=int(data["num_warps"]),
            num_stages=int(data["num_stages"]),
            split_k=int(data["split_k"]),
            waves_per_eu=int(data.get("waves_per_eu", 2)),
            pointer_range_32=bool(data.get("pointer_range_32", True)),
            estimated_lds_bytes=int(data.get("estimated_lds_bytes", 0)),
            estimated_wgp_occupancy=float(data.get("estimated_wgp_occupancy", 0.0)),
        )


def estimate_qsa_lds_bytes(
    block_h: int,
    block_n: int,
    head_dim: int,
    num_stages: int = 2,
    kv_bits: int = 2,
) -> int:
    """Estimate LDS (shared memory) usage in bytes per workgroup for QSA split-K.

    Models:
      - FP16 Q tile: ``block_h * head_dim * 2``
      - Dequantized FP16 K/V pipeline staging: ``2 * num_stages * block_n * head_dim * 2``
      - Packed quantized K/V staging (when ``kv_bits < 16``):
        ``2 * num_stages * ceil(block_n * head_dim * kv_bits / 8)``
      - FP32 softmax score scratch: ``block_h * block_n * 4``
    Rounded up to 256-byte RDNA LDS allocation granularity.
    """
    bh = max(1, int(block_h))
    bn = max(1, int(block_n))
    d = max(1, int(head_dim))
    stages = max(1, int(num_stages))
    bits = max(1, int(kv_bits))

    q_bytes = bh * d * 2
    kv_deq_bytes = 2 * stages * bn * d * 2
    kv_packed_bytes = (
        2 * stages * math.ceil(bn * d * bits / 8) if bits < 16 else 0
    )
    scores_bytes = bh * bn * 4
    return _align_up(q_bytes + kv_deq_bytes + kv_packed_bytes + scores_bytes, _LDS_ALIGN_BYTES)


def estimate_blocks_per_wgp(
    lds_bytes: int,
    num_warps: int,
    arch: RDNAArchSpec = GFX1201Spec(),
) -> int:
    """Return estimated resident blocks (workgroups) per WGP under LDS and wave limits."""
    if lds_bytes > arch.lds_bytes_per_wgp:
        return 0
    if num_warps <= 0 or num_warps > arch.max_warps_per_block:
        return 0
    lds_limit = (arch.lds_bytes_per_wgp // lds_bytes) if lds_bytes > 0 else arch.max_waves_per_wgp
    wave_limit = arch.max_waves_per_wgp // num_warps
    return max(0, min(lds_limit, wave_limit))


def estimate_wgp_occupancy(
    lds_bytes: int,
    num_warps: int,
    arch: RDNAArchSpec = GFX1201Spec(),
) -> float:
    """Return estimated active wave occupancy fraction in ``[0.0, 1.0]`` per WGP."""
    blocks = estimate_blocks_per_wgp(lds_bytes, num_warps, arch)
    if blocks <= 0:
        return 0.0
    return min(1.0, (blocks * num_warps) / max(1, arch.max_waves_per_wgp))


class QSATuneCache:
    """Persistent JSON autotune cache for measured QSA gfx1201 launch winners."""

    def __init__(self, path: str | Path | None = None, *, auto_load: bool = True):
        self.path = Path(path) if path is not None else DEFAULT_CACHE_PATH
        self._lock = threading.Lock()
        self._entries: dict[str, dict[str, Any]] = {}
        if auto_load:
            self.load()

    def __len__(self) -> int:
        with self._lock:
            return len(self._entries)

    def get(
        self,
        arch: str,
        phase: str,
        kv_bits: int,
        head_dim: int,
        bsz: int,
        kv_len: int,
    ) -> QSALaunchConfig | None:
        key = make_tune_key(arch, phase, kv_bits, head_dim, bsz, kv_len)
        with self._lock:
            entry = self._entries.get(key)
            if entry is None:
                return None
            cfg_data = entry.get("config")
            if not isinstance(cfg_data, Mapping):
                return None
            return QSALaunchConfig.from_dict(cfg_data)

    def put(
        self,
        arch: str,
        phase: str,
        kv_bits: int,
        head_dim: int,
        bsz: int,
        kv_len: int,
        config: QSALaunchConfig,
        metrics: Mapping[str, Any] | None = None,
    ) -> str:
        key = make_tune_key(arch, phase, kv_bits, head_dim, bsz, kv_len)
        entry: dict[str, Any] = {"config": config.to_dict()}
        if metrics:
            entry["metrics"] = dict(metrics)
        with self._lock:
            self._entries[key] = entry
        return key

    def clear(self) -> None:
        with self._lock:
            self._entries.clear()

    def load(self) -> int:
        if not self.path.exists():
            return 0
        try:
            raw = json.loads(self.path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError, ValueError):
            return 0
        entries = raw.get("entries") if isinstance(raw, Mapping) else None
        if not isinstance(entries, Mapping):
            return 0
        loaded: dict[str, dict[str, Any]] = {}
        for k, v in entries.items():
            if isinstance(k, str) and isinstance(v, Mapping) and isinstance(v.get("config"), Mapping):
                loaded[k] = dict(v)
        with self._lock:
            self._entries = loaded
            return len(self._entries)

    def save(self) -> Path:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with self._lock:
            payload = {
                "version": 1,
                "entries": self._entries,
            }
            data = json.dumps(payload, indent=2, sort_keys=True)
        fd, tmp_name = tempfile.mkstemp(
            dir=str(self.path.parent),
            prefix=f".{self.path.name}.",
            suffix=".tmp",
        )
        try:
            with os.fdopen(fd, "w", encoding="utf-8") as f:
                f.write(data)
            os.replace(tmp_name, self.path)
        except Exception:
            try:
                os.unlink(tmp_name)
            except OSError:
                pass
            raise
        return self.path

    def summary(self) -> dict[str, Any]:
        with self._lock:
            return {
                "path": str(self.path),
                "entries": len(self._entries),
                "keys": sorted(self._entries.keys()),
            }


def _candidate_tiles(
    phase: str,
    gqa_ratio: int,
    head_dim: int,
    kv_bits: int,
    arch: RDNAArchSpec,
) -> list[tuple[int, int, int, int, int, int, float]]:
    """Generate LDS-compliant ``(block_h, block_n, num_warps, num_stages, waves_per_eu, lds, occ)``."""
    base_h = max(16, _ceil_pow2(max(1, gqa_ratio)))
    if phase == "decode":
        # Memory/latency bound: keep block_h tight to GQA group and try wider block_n when LDS allows.
        raw_candidates = [
            (min(base_h, 16), 32, 4, 1, 2),
            (min(base_h, 16), 16, 4, 2, 2),
            (min(base_h, 16), 32, 4, 2, 2),
            (min(base_h, 16), 32, 8, 1, 2),
            (min(base_h, 16), 16, 2, 2, 2),
            (min(base_h, 16), 64, 8, 1, 2),
        ]
    else:
        # Prefill: compute/LDS bound, prefer num_stages=2 and >= 2 blocks/WGP on Wave32.
        h_prefill = max(16, min(base_h, 32))
        raw_candidates = [
            (h_prefill, 16, 4, 2, 2),
            (h_prefill, 16, 8, 2, 2),
            (h_prefill, 32, 4, 2, 2),
            (h_prefill, 32, 8, 2, 2),
            (h_prefill, 32, 4, 1, 2),
            (h_prefill, 16, 4, 1, 2),
        ]

    valid: list[tuple[int, int, int, int, int, int, float]] = []
    seen: set[tuple[int, int, int, int, int]] = set()
    for bh, bn, nw, ns, wpe in raw_candidates:
        key = (bh, bn, nw, ns, wpe)
        if key in seen:
            continue
        seen.add(key)
        lds = estimate_qsa_lds_bytes(bh, bn, head_dim, num_stages=ns, kv_bits=kv_bits)
        blocks = estimate_blocks_per_wgp(lds, nw, arch)
        if blocks <= 0:
            continue
        occ = estimate_wgp_occupancy(lds, nw, arch)
        valid.append((bh, bn, nw, ns, wpe, lds, occ))
    return valid


def _plan_split_k(
    *,
    bsz: int,
    q_len: int,
    kv_len: int,
    n_kv_heads: int,
    h_tiles: int,
    block_n: int,
    compress_ratio: int,
    page_size: int,
    phase: str,
    arch: RDNAArchSpec,
) -> int:
    """Compute context-adaptive ``split_k`` to saturate all WGPs without over-splitting."""
    base_wgs = max(1, bsz * max(1, n_kv_heads) * max(1, h_tiles))
    max_chunks = max(1, kv_len // max(page_size, block_n * max(1, compress_ratio)))

    if phase == "decode":
        # Scale desired workgroup count with context length so long contexts hide HBM latency
        # while short contexts and large batches avoid excessive combine-kernel overhead.
        if kv_len <= 4096:
            target_wgs = arch.num_wgps
        elif kv_len <= 16384:
            target_wgs = arch.num_wgps * 2
        elif kv_len <= 49152:
            target_wgs = arch.num_wgps * 3
        elif kv_len <= 131072:
            target_wgs = arch.num_wgps * 4
        else:
            target_wgs = arch.num_wgps * 8
        raw_split = math.ceil(target_wgs / base_wgs)
        # Ensure we don't emit more splits than meaningful KV chunks.
        cap = min(32, max_chunks)
        return _nearest_power_of_two(min(raw_split, cap), lo=1, hi=cap)

    # Prefill already parallelizes across query tiles.
    q_tiles = max(1, math.ceil(q_len / 16))
    prefill_wgs = base_wgs * q_tiles
    target_wgs = arch.num_wgps * 2
    if prefill_wgs >= target_wgs:
        return 1
    raw_split = math.ceil(target_wgs / prefill_wgs)
    cap = min(8, max_chunks)
    return _nearest_power_of_two(min(raw_split, cap), lo=1, hi=cap)


def plan_gfx1201_qsa_config(
    bsz: int,
    q_len: int,
    kv_len: int,
    n_q_heads: int = 32,
    n_kv_heads: int = 8,
    head_dim: int = 128,
    kv_bits: int = 2,
    phase: str | None = None,
    arch: RDNAArchSpec = GFX1201Spec(),
    cache: QSATuneCache | None = None,
    compress_ratio: int = 4,
    block_topk: int = 128,
    page_size: int = 256,
) -> QSALaunchConfig:
    """Plan an LDS-safe, WGP-saturating QSA launch config for ``arch`` (default gfx1201)."""
    bsz_i = max(1, int(bsz))
    q_len_i = max(1, int(q_len))
    kv_len_i = max(1, int(kv_len))
    resolved_phase = phase if phase is not None else ("decode" if q_len_i <= 16 else "prefill")
    if resolved_phase not in ("decode", "prefill"):
        raise ValueError(f"Unsupported QSA phase {resolved_phase!r}; expected 'decode' or 'prefill'")

    if cache is not None:
        cached = cache.get(arch.name, resolved_phase, kv_bits, head_dim, bsz_i, kv_len_i)
        if cached is not None:
            return cached

    gqa_ratio = max(1, int(n_q_heads) // max(1, int(n_kv_heads)))
    candidates = _candidate_tiles(resolved_phase, gqa_ratio, head_dim, kv_bits, arch)
    if not candidates:
        # Ultra-conservative fallback if head_dim is unusually large.
        lds = estimate_qsa_lds_bytes(16, 16, head_dim, num_stages=1, kv_bits=kv_bits)
        occ = estimate_wgp_occupancy(lds, 4, arch)
        block_h, block_n, num_warps, num_stages, waves_per_eu = 16, 16, 4, 1, 1
    else:
        if resolved_phase == "decode":
            # For decode: maximize occupancy & block_n (reduces loop overhead at long KV),
            # preferring 2-stage pipeline only when it still fits comfortably.
            def _score_decode(c):
                bh, bn, nw, ns, wpe, lds, occ = c
                bpw = estimate_blocks_per_wgp(lds, nw, arch)
                return (1 if bpw >= 2 else 0, occ, bn, ns, -nw)

            block_h, block_n, num_warps, num_stages, waves_per_eu, lds, occ = max(
                candidates, key=_score_decode
            )
        else:
            # For prefill: strictly favor num_stages=2 on Wave32 and >= 2 blocks/WGP.
            def _score_prefill(c):
                bh, bn, nw, ns, wpe, lds, occ = c
                bpw = estimate_blocks_per_wgp(lds, nw, arch)
                return (1 if ns == 2 else 0, 1 if bpw >= 2 else 0, occ, bn, bh)

            block_h, block_n, num_warps, num_stages, waves_per_eu, lds, occ = max(
                candidates, key=_score_prefill
            )

    h_tiles = max(1, math.ceil(gqa_ratio / block_h))
    split_k = _plan_split_k(
        bsz=bsz_i,
        q_len=q_len_i,
        kv_len=kv_len_i,
        n_kv_heads=n_kv_heads,
        h_tiles=h_tiles,
        block_n=block_n,
        compress_ratio=compress_ratio,
        page_size=page_size,
        phase=resolved_phase,
        arch=arch,
    )

    return QSALaunchConfig(
        block_h=block_h,
        block_n=block_n,
        num_warps=num_warps,
        num_stages=num_stages,
        split_k=split_k,
        waves_per_eu=waves_per_eu,
        pointer_range_32=arch.default_pointer_range_32,
        estimated_lds_bytes=lds,
        estimated_wgp_occupancy=round(occ, 4),
    )


def enumerate_sweep_candidates(
    phase: str,
    head_dim: int = 128,
    kv_bits: int = 2,
    gqa_ratio: int = 4,
    arch: RDNAArchSpec = GFX1201Spec(),
    split_k_options: tuple[int, ...] = (1, 2, 4, 8, 16, 32),
) -> list[QSALaunchConfig]:
    """Return all LDS-valid candidate launch configs for GPU sweeping."""
    tiles = _candidate_tiles(phase, gqa_ratio, head_dim, kv_bits, arch)
    out: list[QSALaunchConfig] = []
    for bh, bn, nw, ns, wpe, lds, occ in tiles:
        for sk in split_k_options:
            out.append(
                QSALaunchConfig(
                    block_h=bh,
                    block_n=bn,
                    num_warps=nw,
                    num_stages=ns,
                    split_k=sk,
                    waves_per_eu=wpe,
                    pointer_range_32=arch.default_pointer_range_32,
                    estimated_lds_bytes=lds,
                    estimated_wgp_occupancy=round(occ, 4),
                )
            )
    return out


# ---------------------------------------------------------------------------
# Runtime hook state & telemetry
# ---------------------------------------------------------------------------

_STATE_LOCK = threading.Lock()
_HOOKED_CLS: type | None = None
_ORIG_METHOD_NAME: str | None = None
_ORIG_METHOD: Callable[..., Any] | None = None
_ACTIVE_CACHE: QSATuneCache | None = None
_ACTIVE_ARCH: RDNAArchSpec = GFX1201Spec()
_TELEMETRY: dict[str, Any] = {
    "tuned_launches": 0,
    "cache_hits": 0,
    "fallback_launches": 0,
    "active_configs": {},
}

_HOOK_METHOD_CANDIDATES = (
    "_resolve_qsa_launch_config",
    "_plan_qsa_launch",
    "resolve_qsa_launch",
)


def reset_qsa_tuner_telemetry() -> None:
    """Reset runtime tuner counters (primarily for unit tests)."""
    with _STATE_LOCK:
        _TELEMETRY["tuned_launches"] = 0
        _TELEMETRY["cache_hits"] = 0
        _TELEMETRY["fallback_launches"] = 0
        _TELEMETRY["active_configs"] = {}


def resolve_launch_config(
    *,
    bsz: int,
    q_len: int,
    kv_len: int,
    n_q_heads: int = 32,
    n_kv_heads: int = 8,
    head_dim: int = 128,
    kv_bits: int = 2,
    phase: str | None = None,
) -> QSALaunchConfig:
    """Resolve a launch config using the active tuner state and record telemetry."""
    with _STATE_LOCK:
        cache = _ACTIVE_CACHE
        arch = _ACTIVE_ARCH

    resolved_phase = phase if phase is not None else ("decode" if q_len <= 16 else "prefill")
    key = make_tune_key(arch.name, resolved_phase, kv_bits, head_dim, bsz, kv_len)
    cache_hit = False
    if cache is not None:
        cached = cache.get(arch.name, resolved_phase, kv_bits, head_dim, bsz, kv_len)
        if cached is not None:
            cfg = cached
            cache_hit = True
        else:
            cfg = plan_gfx1201_qsa_config(
                bsz,
                q_len,
                kv_len,
                n_q_heads=n_q_heads,
                n_kv_heads=n_kv_heads,
                head_dim=head_dim,
                kv_bits=kv_bits,
                phase=resolved_phase,
                arch=arch,
            )
    else:
        cfg = plan_gfx1201_qsa_config(
            bsz,
            q_len,
            kv_len,
            n_q_heads=n_q_heads,
            n_kv_heads=n_kv_heads,
            head_dim=head_dim,
            kv_bits=kv_bits,
            phase=resolved_phase,
            arch=arch,
        )

    with _STATE_LOCK:
        _TELEMETRY["tuned_launches"] += 1
        if cache_hit:
            _TELEMETRY["cache_hits"] += 1
        _TELEMETRY["active_configs"][key] = cfg.to_dict()
    return cfg


def enable_gfx1201_qsa_tuning(
    cache_path: str | Path | None = None,
    *,
    arch: RDNAArchSpec | None = None,
    bc_attn_cls: type | None = None,
    force: bool = False,
) -> bool:
    """Opt-in runtime hook wrapping ExLlamaV3 ``BCAttn`` QSA launch resolution.

    Gated by ``EXL3_QSA_GFX1201_TUNE=1`` unless ``force=True``.
    Idempotent: repeated calls update cache/arch without double-wrapping.
    """
    global _HOOKED_CLS, _ORIG_METHOD_NAME, _ORIG_METHOD, _ACTIVE_CACHE, _ACTIVE_ARCH

    if not force and not qsa_tuning_enabled():
        return False

    chosen_arch = arch if arch is not None else GFX1201Spec()
    chosen_cache = QSATuneCache(cache_path)

    with _STATE_LOCK:
        _ACTIVE_ARCH = chosen_arch
        _ACTIVE_CACHE = chosen_cache

        if _HOOKED_CLS is not None and (bc_attn_cls is None or bc_attn_cls is _HOOKED_CLS):
            return True

    target_cls = bc_attn_cls
    if target_cls is None:
        try:
            from exllamav3.modules.attention_fn.bc_attn import BCAttn  # type: ignore
            target_cls = BCAttn
        except Exception:
            with _STATE_LOCK:
                _TELEMETRY["fallback_launches"] += 1
            return False

    method_name = None
    for candidate in _HOOK_METHOD_CANDIDATES:
        if hasattr(target_cls, candidate) and callable(getattr(target_cls, candidate)):
            method_name = candidate
            break

    if method_name is None:
        # Attach a non-invasive marker + fallback resolver so BCAttn remains intact.
        with _STATE_LOCK:
            _HOOKED_CLS = target_cls
            _ORIG_METHOD_NAME = None
            _ORIG_METHOD = None
            setattr(target_cls, "_exl3_qsa_tuner", resolve_launch_config)
        return True

    orig = getattr(target_cls, method_name)

    def _wrapped(self, *args, **kwargs):
        try:
            bsz = int(kwargs.get("bsz", args[0] if len(args) > 0 else 1))
            q_len = int(kwargs.get("q_len", args[1] if len(args) > 1 else 1))
            kv_len = int(kwargs.get("kv_len", args[2] if len(args) > 2 else 4096))
            n_q_heads = int(kwargs.get("n_q_heads", getattr(self, "num_q_heads", 32)))
            n_kv_heads = int(kwargs.get("n_kv_heads", getattr(self, "num_kv_heads", 8)))
            head_dim = int(kwargs.get("head_dim", getattr(self, "head_dim", 128)))
            kv_bits = int(kwargs.get("kv_bits", getattr(self, "k_bits", 2)))
            phase = kwargs.get("phase")
            return resolve_launch_config(
                bsz=bsz,
                q_len=q_len,
                kv_len=kv_len,
                n_q_heads=n_q_heads,
                n_kv_heads=n_kv_heads,
                head_dim=head_dim,
                kv_bits=kv_bits,
                phase=phase,
            )
        except Exception:
            with _STATE_LOCK:
                _TELEMETRY["fallback_launches"] += 1
            return orig(self, *args, **kwargs)

    with _STATE_LOCK:
        _HOOKED_CLS = target_cls
        _ORIG_METHOD_NAME = method_name
        _ORIG_METHOD = orig
        setattr(target_cls, method_name, _wrapped)
        setattr(target_cls, "_exl3_qsa_tuner", resolve_launch_config)
    return True


def disable_gfx1201_qsa_tuning() -> bool:
    """Restore any hooked ``BCAttn`` method cleanly. Idempotent."""
    global _HOOKED_CLS, _ORIG_METHOD_NAME, _ORIG_METHOD

    with _STATE_LOCK:
        cls = _HOOKED_CLS
        name = _ORIG_METHOD_NAME
        orig = _ORIG_METHOD
        _HOOKED_CLS = None
        _ORIG_METHOD_NAME = None
        _ORIG_METHOD = None

    if cls is None:
        return False

    if name is not None and orig is not None:
        setattr(cls, name, orig)
    if hasattr(cls, "_exl3_qsa_tuner"):
        try:
            delattr(cls, "_exl3_qsa_tuner")
        except AttributeError:
            pass
    return True


def get_qsa_tuner_telemetry() -> dict[str, Any]:
    """Return a JSON-serializable snapshot of QSA tuner state and counters."""
    with _STATE_LOCK:
        cache = _ACTIVE_CACHE
        return {
            "enabled": qsa_tuning_enabled() or _HOOKED_CLS is not None,
            "hooked": _HOOKED_CLS is not None,
            "arch": _ACTIVE_ARCH.name,
            "cache_path": str(cache.path) if cache is not None else str(DEFAULT_CACHE_PATH),
            "cache_entries": len(cache) if cache is not None else 0,
            "tuned_launches": _TELEMETRY["tuned_launches"],
            "cache_hits": _TELEMETRY["cache_hits"],
            "fallback_launches": _TELEMETRY["fallback_launches"],
            "active_configs": dict(_TELEMETRY["active_configs"]),
        }


__all__ = [
    "DEFAULT_CACHE_PATH",
    "RDNAArchSpec",
    "GFX1201Spec",
    "QSALaunchConfig",
    "QSATuneCache",
    "bsz_bucket",
    "kv_len_bucket",
    "make_tune_key",
    "estimate_qsa_lds_bytes",
    "estimate_blocks_per_wgp",
    "estimate_wgp_occupancy",
    "plan_gfx1201_qsa_config",
    "enumerate_sweep_candidates",
    "qsa_tuning_enabled",
    "resolve_launch_config",
    "enable_gfx1201_qsa_tuning",
    "disable_gfx1201_qsa_tuning",
    "get_qsa_tuner_telemetry",
    "reset_qsa_tuner_telemetry",
]
