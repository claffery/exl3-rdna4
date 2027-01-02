#!/usr/bin/env python3
"""Opt-in Adaptive MoE Expert Residency & Offload Manager for ExLlamaV3 (RDNA 4 / ROCm).

Design guarantees:
- OPT-IN KILL-SWITCH: disabled by default (EXL3_MOE_OFFLOAD=0 -> 100% resident).
- NEVER prunes experts or modifies router selections/weights -> 100% bit-exact parity.
- Two-phase zero-OOM attach: copies offloaded experts to 256B-aligned packed pinned host
  RAM and releases both Python and C++ (BC_BlockSparseMLP) GPU tensor refs + empty_cache()
  BEFORE allocating the shared global VRAM slot pool.
- O(1) global pool lookup and LRU eviction (dict + OrderedDict), with strict active-set
  protection so a dispatch's required experts are NEVER evicted mid-layer.
- Two-way GPU event handshake (slot_use_events / slot_ready_events) between compute_stream
  and prefetch_stream -> zero CPU syncs, zero race conditions.
"""
from __future__ import annotations

from collections import OrderedDict
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import dataclass
import gc
import gzip
import json
import os
from pathlib import Path
import time
from typing import Any, Sequence

import numpy as np
import torch

ALIGN_BYTES = 256
NUM_RAW_TENSORS_PER_EXPERT = 9  # (gate, up, down) x (trellis, suh, svh)
VALID_POLICIES = ("static_pin", "lru", "hybrid_pin_lru", "adaptive_predictive")
DEFAULT_SHADOW_STATE_PATH = Path.home() / ".local/state/exl3-rdna4/moe-shadow-state.json.gz"


def moe_offload_enabled() -> bool:
    """Return True only when EXL3_MOE_OFFLOAD is explicitly enabled."""
    val = os.environ.get("EXL3_MOE_OFFLOAD", "0").strip().lower()
    return val not in ("", "0", "false", "no", "off")


def moe_prefill_isolate_enabled() -> bool:
    """Return True unless EXL3_MOE_PREFILL_ISOLATE is explicitly disabled."""
    val = os.environ.get("EXL3_MOE_PREFILL_ISOLATE", "1").strip().lower()
    return val not in ("0", "false", "no", "off")


def moe_cpp_residency_enabled() -> bool:
    """Return True unless EXL3_MOE_CPP_RESIDENCY is explicitly disabled."""
    val = os.environ.get("EXL3_MOE_CPP_RESIDENCY", "1").strip().lower()
    return val not in ("0", "false", "no", "off")


def moe_prefill_prefetch_enabled() -> bool:
    """Return True unless EXL3_MOE_PREFILL_PREFETCH is explicitly disabled."""
    val = os.environ.get("EXL3_MOE_PREFILL_PREFETCH", "1").strip().lower()
    return val not in ("0", "false", "no", "off")


def moe_prefill_sdma_enabled() -> bool:
    """Return True unless EXL3_MOE_PREFILL_SDMA is explicitly disabled."""
    val = os.environ.get("EXL3_MOE_PREFILL_SDMA", "1").strip().lower()
    return val not in ("0", "false", "no", "off")


def moe_decode_spec_prefetch_enabled() -> bool:
    """Return True only when EXL3_MOE_DECODE_SPEC_PREFETCH is explicitly enabled."""
    val = os.environ.get("EXL3_MOE_DECODE_SPEC_PREFETCH", "0").strip().lower()
    return val not in ("", "0", "false", "no", "off")


def moe_online_freq_enabled() -> bool:
    """Return True unless EXL3_MOE_ONLINE_FREQ is explicitly disabled."""
    val = os.environ.get("EXL3_MOE_ONLINE_FREQ", "1").strip().lower()
    return val not in ("0", "false", "no", "off")


def align_up(n: int, align: int = ALIGN_BYTES) -> int:
    if align <= 1:
        return int(n)
    return ((int(n) + align - 1) // align) * align


def compute_expert_pack_layout(
    sizes: Sequence[int],
    align: int = ALIGN_BYTES,
) -> tuple[tuple[int, ...], int]:
    """Compute aligned byte offsets for an expert's 9 tensors and total packed byte size."""
    offsets: list[int] = []
    cursor = 0
    for sz in sizes:
        cursor = align_up(cursor, align)
        offsets.append(cursor)
        cursor += int(sz)
    total = align_up(cursor, align)
    return tuple(offsets), total


def load_shadow_priors(
    state_path: str | Path | None,
    layer_names: Sequence[str],
    num_experts: int = 256,
) -> dict[str, Any]:
    """Load passive MoE shadow telemetry (.json or .json.gz) into per-layer priors."""
    n_layers = len(layer_names)
    freq = [[0] * num_experts for _ in range(n_layers)]
    ewma = [[0.0] * num_experts for _ in range(n_layers)]
    trans: list[list[dict[int, float]]] = [
        [{} for _ in range(num_experts)] for _ in range(n_layers)
    ]
    empty = {
        "freq": freq,
        "ewma": ewma,
        "trans": trans,
        "loaded": False,
        "total_dispatches": 0,
    }
    if state_path is None:
        return empty

    path = Path(state_path).expanduser()
    if not path.is_file():
        return empty

    try:
        raw = path.read_bytes()
        if path.name.endswith(".gz") or raw[:2] == b"\x1f\x8b":
            raw = gzip.decompress(raw)
        data = json.loads(raw.decode("utf-8"))
    except Exception:
        return empty

    if not isinstance(data, dict) or data.get("version") not in (1, None):
        return empty

    name_to_idx = {name: i for i, name in enumerate(layer_names)}
    matched = 0
    for layer_obj in data.get("layers", []):
        if not isinstance(layer_obj, dict):
            continue
        lname = layer_obj.get("name")
        if lname not in name_to_idx:
            continue
        l_idx = name_to_idx[lname]
        matched += 1

        raw_freq = layer_obj.get("freq", {})
        if isinstance(raw_freq, dict):
            for e_str, cnt in raw_freq.items():
                e = int(e_str)
                if 0 <= e < num_experts:
                    freq[l_idx][e] = int(cnt)
        elif isinstance(raw_freq, list):
            for e, cnt in enumerate(raw_freq[:num_experts]):
                freq[l_idx][e] = int(cnt)

        raw_ewma = layer_obj.get("ewma", {})
        if isinstance(raw_ewma, dict):
            for e_str, val in raw_ewma.items():
                e = int(e_str)
                if 0 <= e < num_experts:
                    ewma[l_idx][e] = float(val)
        elif isinstance(raw_ewma, list):
            for e, val in enumerate(raw_ewma[:num_experts]):
                ewma[l_idx][e] = float(val)

        raw_trans = layer_obj.get("trans", {})
        if isinstance(raw_trans, dict):
            for e_str, tbl in raw_trans.items():
                e = int(e_str)
                if 0 <= e < num_experts and isinstance(tbl, dict):
                    trans[l_idx][e] = {
                        int(k): float(v)
                        for k, v in tbl.items()
                        if 0 <= int(k) < num_experts and float(v) > 0.0
                    }

    return {
        "freq": freq,
        "ewma": ewma,
        "trans": trans,
        "loaded": matched > 0,
        "total_dispatches": int(data.get("total_dispatches", 0)),
    }


@dataclass
class ResidencyConfig:
    policy: str = "hybrid_pin_lru"
    vram_budget_gib: float = 8.0
    pool_slots: int | None = None
    min_pool_slots: int = 256
    pinned_per_layer: int | None = None
    shadow_state_path: str | Path | None = None
    prefetch_top_k: int = 2
    prefetch_min_score: float = 0.15
    pin_memory: bool = True
    prefill_bsz_threshold: int = 17
    online_trans_alpha: float = 0.0
    compact_pinned: bool = True
    per_layer_reserved: int = 0
    prefill_isolate: bool | None = None
    decode_spec_prefetch: bool = False
    online_repin_interval: int = 0

    def __post_init__(self) -> None:
        if self.policy not in VALID_POLICIES:
            raise ValueError(f"Invalid policy {self.policy!r}; expected one of {VALID_POLICIES}")
        if self.vram_budget_gib <= 0.0:
            raise ValueError(f"vram_budget_gib must be > 0, got {self.vram_budget_gib}")
        if self.min_pool_slots < 1:
            raise ValueError(f"min_pool_slots must be >= 1, got {self.min_pool_slots}")
        if self.prefetch_top_k < 0:
            raise ValueError(f"prefetch_top_k must be >= 0, got {self.prefetch_top_k}")
        if self.per_layer_reserved < 0:
            raise ValueError(f"per_layer_reserved must be >= 0, got {self.per_layer_reserved}")
        if self.online_repin_interval < 0:
            raise ValueError(f"online_repin_interval must be >= 0, got {self.online_repin_interval}")


def _is_moe_layer(mod: Any, pre_load: bool = False) -> bool:
    has_experts = (
        getattr(mod, "num_experts", None) is not None
        and getattr(mod, "ups", None) is not None
        and getattr(mod, "downs", None) is not None
        and len(getattr(mod, "ups", ())) > 0
    )
    if pre_load:
        return has_experts
    return (
        has_experts
        and getattr(mod, "bc", None) is not None
        and getattr(mod, "multi_up", None) is not None
    )


def _discover_moe_layers(model: Any, pre_load: bool = False) -> list[Any]:
    """Recursively find all BlockSparseMLP-like modules in deterministic layer order."""
    found: list[Any] = []
    seen: set[int] = set()

    def walk(obj: Any) -> None:
        if obj is None or id(obj) in seen:
            return
        seen.add(id(obj))
        if _is_moe_layer(obj, pre_load=pre_load):
            found.append(obj)
            return
        children = getattr(obj, "modules", None)
        if children is None:
            return
        if callable(children):
            return
        items = children.values() if isinstance(children, dict) else children
        for child in items:
            walk(child)

    walk(model)
    return found


def _expert_tensors_9(layer: Any, e: int) -> list[torch.Tensor]:
    """Return the 9 raw tensors [gt, gs, gv, ut, us, uv, dt, ds, dv] for expert e."""
    gated = bool(getattr(layer, "gated", True)) and len(getattr(layer, "gates", ())) > e
    u = layer.ups[e].inner
    d = layer.downs[e].inner
    g = layer.gates[e].inner if gated else u
    return [
        g.trellis, g.suh, g.svh,
        u.trellis, u.suh, u.svh,
        d.trellis, d.suh, d.svh,
    ]


class MoEExpertResidencyManager:
    """Manages pinned vs host-offloaded MoE experts with a shared global VRAM slot pool."""

    def __init__(self, config: ResidencyConfig | None = None) -> None:
        self.config = config or ResidencyConfig()
        self._prefill_isolate: bool = (
            moe_prefill_isolate_enabled()
            if self.config.prefill_isolate is None
            else bool(self.config.prefill_isolate)
        )
        self.attached = False
        self.device: torch.device = torch.device("cpu")
        self.is_cuda = False

        self.layers: list[Any] = []
        self.layer_names: list[str] = []
        self.num_layers = 0
        self.num_experts = 0

        self.offsets9: tuple[int, ...] = ()
        self.tensor_nbytes9: tuple[int, ...] = ()
        self.packed_bytes: int = 0

        # Per-layer residency bitmaps (True = permanently pinned in original VRAM)
        self.is_pinned: list[list[bool]] = []
        self._offloaded_sets: list[set[int]] = []
        self.offloaded_per_layer: list[int] = []
        self._layer_reserved: list[int] = []
        self._layer_slot_count: list[int] = []
        self.pinned_total = 0
        self.offloaded_total = 0

        # Packed host backing store: (l_idx, e) -> 1D uint8 CPU tensor [packed_bytes]
        self.host_packed: dict[tuple[int, int], torch.Tensor] = {}
        self._host_slab: torch.Tensor | None = None
        self._cpp_mgr: Any = None
        # Compacted per-layer pinned GPU slabs (eliminates caching-allocator segment fragmentation!)
        self.pinned_slabs: list[torch.Tensor | None] = []

        # Global dynamic VRAM slot pool: [pool_slots, packed_bytes] uint8
        self.pool_slots = 0
        self.pool: torch.Tensor | None = None
        self._slot_ptrs9_np: np.ndarray | None = None
        self._slot_ptrs9_cpu: torch.Tensor | None = None

        # O(1) pool state:
        #   key_to_slot[(l_idx, e)] = slot
        #   slot_lru: OrderedDict[slot, (l_idx, e)] (front = LRU victim, back = MRU)
        #   free_slots: list[int]
        self._key_to_slot: dict[tuple[int, int], int] = {}
        self._slot_lru: OrderedDict[int, tuple[int, int]] = OrderedDict()
        self._free_slots: list[int] = []
        self._slot_is_prefetch: list[bool] = []
        self._slot_is_prefill: list[bool] = []
        # Track last patched slot per (l_idx, e) so pointer patching is skipped if unchanged!
        self._layer_patched_slot: list[list[int]] = []

        # Streams & two-way GPU event handshake
        self._prefetch_stream: Any = None
        self._slot_ready_events: list[Any] = []
        self._slot_ready_pending: list[bool] = []
        self._slot_use_events: list[Any] = []
        self._slot_use_recorded: list[bool] = []

        # Active dispatch protection & cross-layer state
        self._last_active_slots: dict[int, set[int]] = {}
        self._last_active_experts: dict[int, list[int]] = {}
        self._sel_pin_buf: torch.Tensor | None = None

        # Shadow priors for pinning & Layer L -> L+1 prefetching
        self._freq: list[list[int]] = []
        self._ewma: list[list[float]] = []
        self._trans: list[list[dict[int, float]]] = []
        self._trans_table_np: np.ndarray | None = None
        self._repin_planner: Any = None
        self._priors_loaded = False

        # Attach VRAM accounting
        self.vram_before_mib = 0.0
        self.vram_after_offload_mib = 0.0
        self.vram_after_mib = 0.0
        self.vram_reclaimed_mib = 0.0
        self.pinned_ram_mib = 0.0

        self.attach_info: dict[str, Any] | None = None
        self.streaming_attach_info: dict[str, Any] | None = None
        self._reset_streaming_state()

        self._stats: dict[str, Any] = {}
        self.reset_stats()

    def _reset_streaming_state(self) -> None:
        self._stream_active = False
        self._stream_initialized = False
        self._stream_layers: list[Any] = []
        self._stream_processed: set[int] = set()
        self._stream_use_cpp = False
        self._stream_cpp_cls: Any = None
        self._stream_use_pin = False
        self._stream_total_host_bytes = 0
        self._stream_host_row = 0
        self._stream_expert_slot_init: torch.Tensor | None = None
        self._stream_expert_host_idx: torch.Tensor | None = None

    def _discover_moe_layers(self, model: Any, pre_load: bool = False) -> list[Any]:
        return _discover_moe_layers(model, pre_load=pre_load)

    def _free_vram_mib(self) -> float:
        if not self.is_cuda:
            return 0.0
        try:
            free, _total = torch.cuda.mem_get_info(self.device)
            return float(free / (1024 ** 2))
        except RuntimeError:
            return 0.0

    def _used_vram_mib(self) -> float:
        if not self.is_cuda:
            return 0.0
        try:
            free, total = torch.cuda.mem_get_info(self.device)
            return float((total - free) / (1024 ** 2))
        except RuntimeError:
            return 0.0

    def _init_residency_plan(self, layers: list[Any], sample_layer: Any) -> None:
        """Compute pack layout, pinned/offloaded split, and host slab allocation."""
        self.layers = layers
        self.num_layers = len(layers)
        self.layer_names = [
            str(getattr(layer, "key", f"model.layers.{i}.mlp"))
            for i, layer in enumerate(layers)
        ]
        self.num_experts = int(getattr(sample_layer, "num_experts", len(sample_layer.ups)))

        sample_tensors = _expert_tensors_9(sample_layer, 0)
        self.device = sample_tensors[0].device
        self.is_cuda = self.device.type == "cuda"
        self.tensor_nbytes9 = tuple(int(t.numel() * t.element_size()) for t in sample_tensors)
        self.offsets9, self.packed_bytes = compute_expert_pack_layout(self.tensor_nbytes9, ALIGN_BYTES)

        # Load priors from shadow state (if available)
        priors = load_shadow_priors(
            self.config.shadow_state_path,
            self.layer_names,
            num_experts=self.num_experts,
        )
        self._freq = priors["freq"]
        self._ewma = priors["ewma"]
        self._trans = priors["trans"]
        self._priors_loaded = bool(priors["loaded"])

        # Plan pinned vs offloaded experts + dynamic pool slots
        total_experts = self.num_layers * self.num_experts
        budget_slots = max(1, int((self.config.vram_budget_gib * (1024 ** 3)) // self.packed_bytes))
        total_vram_slots = min(total_experts, budget_slots)

        policy = self.config.policy
        if self.config.pinned_per_layer is not None:
            ppl = max(0, min(self.num_experts, int(self.config.pinned_per_layer)))
            max_off_per_layer = self.num_experts - ppl
            if self.config.pool_slots is not None:
                pool_slots = max(max_off_per_layer, int(self.config.pool_slots))
            elif policy == "lru" and ppl == 0:
                pool_slots = max(max_off_per_layer, min(total_experts, total_vram_slots))
            else:
                pool_slots = max(max_off_per_layer, min(self.config.min_pool_slots, total_experts))
            pinned_mask = self._select_pinned_per_layer(ppl)
        else:
            if policy == "lru":
                pool_slots = (
                    int(self.config.pool_slots)
                    if self.config.pool_slots is not None
                    else max(self.num_experts, total_vram_slots)
                )
                pool_slots = min(total_experts, max(self.num_experts, pool_slots))
                pinned_mask = [[False] * self.num_experts for _ in range(self.num_layers)]
            elif policy == "static_pin":
                # Keep minimal staging pool (<= num_experts) and pin maximum hot experts!
                pool_slots = (
                    int(self.config.pool_slots)
                    if self.config.pool_slots is not None
                    else min(self.config.min_pool_slots, self.num_experts)
                )
                pool_slots = max(1, min(total_experts, pool_slots))
                pinned_total = max(0, total_vram_slots - pool_slots)
                pinned_mask = self._select_pinned_global(pinned_total, max_offloaded_per_layer=pool_slots)
            else:
                # hybrid_pin_lru and adaptive_predictive: hot pinned core + 512-slot dynamic LRU pool
                default_pool = max(
                    min(self.config.min_pool_slots, self.num_experts),
                    min(512, int(0.10 * total_vram_slots)),
                )
                pool_slots = (
                    int(self.config.pool_slots)
                    if self.config.pool_slots is not None
                    else default_pool
                )
                pool_slots = max(1, min(total_experts, pool_slots))
                pinned_total = max(0, total_vram_slots - pool_slots)
                pinned_mask = self._select_pinned_global(pinned_total, max_offloaded_per_layer=pool_slots)

        self.is_pinned = pinned_mask
        self._offloaded_sets = [
            {e for e, p in enumerate(row) if not p} for row in self.is_pinned
        ]
        self.offloaded_per_layer = [len(s) for s in self._offloaded_sets]
        self.pinned_total = sum(sum(1 for p in row if p) for row in self.is_pinned)
        self.offloaded_total = total_experts - self.pinned_total

        # Enforce invariant: pool_slots >= max offloaded in any single layer (for full-layer prefill)
        max_off_layer = max(self.offloaded_per_layer) if self.offloaded_per_layer else 0
        if self.offloaded_total == 0:
            self.pool_slots = 0
        else:
            self.pool_slots = max(pool_slots, max_off_layer)

        # Per-layer guaranteed dynamic cache reservations inside the shared contiguous pool:
        # prevents later layers from evicting earlier layers' working sets during cyclic 40-layer sweeps.
        req_res = int(self.config.per_layer_reserved)
        if req_res > 0 and self.pool_slots > 0:
            raw_res = [min(req_res, off_n) for off_n in self.offloaded_per_layer]
            tot_res = sum(raw_res)
            cap_res = max(0, self.pool_slots - max(1, min(64, self.pool_slots // 8)))
            if tot_res > cap_res and tot_res > 0:
                scale = cap_res / float(tot_res)
                raw_res = [int(r * scale) for r in raw_res]
            self._layer_reserved = raw_res
        else:
            self._layer_reserved = [0] * self.num_layers
        self._layer_slot_count = [0] * self.num_layers

        use_cpp_candidate = (
            self.is_cuda
            and 0 < self.pool_slots <= 4096
            and self.offloaded_total > 0
            and self.config.policy != "adaptive_predictive"
            and moe_cpp_residency_enabled()
        )
        cpp_cls = None
        if use_cpp_candidate:
            try:
                from exllamav3.ext import exllamav3_ext as _ext
                cpp_cls = getattr(_ext, "BC_MoEResidencyManager", None)
                if cpp_cls is not None and hasattr(cpp_cls, "is_cpp_enabled") and not cpp_cls.is_cpp_enabled():
                    cpp_cls = None
            except Exception:
                cpp_cls = None
        use_cpp = cpp_cls is not None

        self._stream_use_cpp = use_cpp
        self._stream_cpp_cls = cpp_cls
        self._stream_use_pin = self.is_cuda and self.config.pin_memory and not use_cpp
        self._stream_total_host_bytes = 0
        self._stream_host_row = 0
        self.host_packed.clear()
        self.pinned_slabs = [None] * self.num_layers
        self._host_slab = None
        self._stream_expert_slot_init = torch.full(
            (self.num_layers, self.num_experts), -2, dtype=torch.int16
        )
        self._stream_expert_host_idx = torch.full(
            (self.num_layers, self.num_experts), -1, dtype=torch.int32
        )
        if use_cpp:
            self._host_slab = torch.empty((self.offloaded_total, self.packed_bytes), dtype=torch.uint8)

    def _process_layer_residency(
        self,
        l_idx: int,
        layer: Any,
        empty_cache_immediately: bool = False,
    ) -> None:
        """Offload cold experts, compact pinned experts, and release raw scattered tensors for one layer."""
        gated = bool(getattr(layer, "gated", True)) and len(getattr(layer, "gates", ())) == self.num_experts
        pinned_ids = [e for e in range(self.num_experts) if self.is_pinned[l_idx][e]]
        offloaded_ids = [e for e in range(self.num_experts) if not self.is_pinned[l_idx][e]]
        use_cpp = self._stream_use_cpp
        use_pin = self._stream_use_pin

        # 1) Copy offloaded experts to host RAM (contiguous slab for C++ mapped zero-copy, or pinned per-expert)
        for e in offloaded_ids:
            tensors = _expert_tensors_9(layer, e)
            if use_cpp and self._host_slab is not None:
                host_buf = self._host_slab[self._stream_host_row]
                if self._stream_expert_slot_init is not None:
                    self._stream_expert_slot_init[l_idx, e] = -1
                if self._stream_expert_host_idx is not None:
                    self._stream_expert_host_idx[l_idx, e] = self._stream_host_row
                self._stream_host_row += 1
            else:
                host_buf = torch.empty(
                    (self.packed_bytes,),
                    dtype=torch.uint8,
                    pin_memory=use_pin,
                )
            for j, t in enumerate(tensors):
                off = self.offsets9[j]
                nb = self.tensor_nbytes9[j]
                raw_u8 = t.detach().contiguous().view(torch.uint8).reshape(-1)
                if raw_u8.device.type == "cuda":
                    host_buf[off : off + nb].copy_(raw_u8.cpu())
                else:
                    host_buf[off : off + nb].copy_(raw_u8)
            self.host_packed[(l_idx, e)] = host_buf
            self._stream_total_host_bytes += self.packed_bytes

        # 2) Compact pinned experts into ONE contiguous GPU slab per layer and patch their ptrs
        bc = getattr(layer, "bc", None)
        if self.config.compact_pinned and pinned_ids:
            slab = torch.empty(
                (len(pinned_ids), self.packed_bytes),
                dtype=torch.uint8,
                device=self.device,
            )
            slab_base = int(slab.data_ptr())
            pin_ptrs9 = np.empty((len(pinned_ids), NUM_RAW_TENSORS_PER_EXPERT), dtype=np.int64)
            offsets_np = np.asarray(self.offsets9, dtype=np.int64)
            for idx_p, e in enumerate(pinned_ids):
                tensors = _expert_tensors_9(layer, e)
                row = slab[idx_p]
                for j, t in enumerate(tensors):
                    off = self.offsets9[j]
                    nb = self.tensor_nbytes9[j]
                    row[off : off + nb].copy_(t.detach().contiguous().view(torch.uint8).reshape(-1))
                pin_ptrs9[idx_p] = (slab_base + idx_p * self.packed_bytes) + offsets_np
            self.pinned_slabs[l_idx] = slab
            if bc is not None:
                bc.patch_expert_ptrs(
                    torch.tensor(pinned_ids, dtype=torch.int64),
                    torch.from_numpy(pin_ptrs9),
                )
            recon = getattr(layer, "batch_recon", None)
            if recon is not None and recon is not False:
                ids_arr = np.asarray(pinned_ids, dtype=np.int64)
                ptr_tables_h = getattr(recon, "ptr_tables_h", None)
                if isinstance(ptr_tables_h, tuple) and len(ptr_tables_h) == 3:
                    tg, tu, td = ptr_tables_h
                    if tg is not None:
                        tg[ids_arr] = pin_ptrs9[:, 0]
                    if tu is not None:
                        tu[ids_arr] = pin_ptrs9[:, 3]
                    if td is not None:
                        td[ids_arr] = pin_ptrs9[:, 6]
                scale_ptrs_h = getattr(recon, "scale_ptrs_h", None)
                if isinstance(scale_ptrs_h, dict):
                    if "g" in scale_ptrs_h:
                        scale_ptrs_h["g"][0][ids_arr] = pin_ptrs9[:, 1]
                        scale_ptrs_h["g"][1][ids_arr] = pin_ptrs9[:, 2]
                    if "u" in scale_ptrs_h:
                        scale_ptrs_h["u"][0][ids_arr] = pin_ptrs9[:, 4]
                        scale_ptrs_h["u"][1][ids_arr] = pin_ptrs9[:, 5]
                    if "d" in scale_ptrs_h:
                        scale_ptrs_h["d"][0][ids_arr] = pin_ptrs9[:, 7]
                        scale_ptrs_h["d"][1][ids_arr] = pin_ptrs9[:, 8]

        # 3) Release Python & C++ refs for offloaded experts (and ALL experts if compacted!)
        to_release = list(range(self.num_experts)) if self.config.compact_pinned else offloaded_ids
        for e in to_release:
            projs = (layer.gates[e], layer.ups[e], layer.downs[e]) if gated else (layer.ups[e], layer.downs[e])
            for lin in projs:
                inner = getattr(lin, "inner", None)
                if inner is not None:
                    inner.trellis = None
                    inner.suh = None
                    inner.svh = None
                    inner.bc = None

        if to_release and bc is not None and hasattr(bc, "release_expert_refs"):
            bc.release_expert_refs(to_release)

        # Periodically (or immediately during streaming load) flush freed segments so peak VRAM stays minimal
        if self.is_cuda and (empty_cache_immediately or (l_idx % 4 == 3)):
            gc.collect()
            torch.cuda.empty_cache()

    def _finalize_residency_attach(self) -> dict[str, Any]:
        """Allocate shared dynamic GPU pool, bind C++ residency manager if enabled, and attach hooks."""
        self.pinned_ram_mib = float(self._stream_total_host_bytes / (1024 ** 2))

        # Reclaim freed VRAM BEFORE allocating the dynamic pool slab (prevents load-time OOM!)
        gc.collect()
        if self.is_cuda:
            torch.cuda.synchronize(self.device)
            torch.cuda.empty_cache()
        self.vram_after_offload_mib = self._used_vram_mib()

        # PHASE B: Allocate single contiguous global VRAM slot pool
        self._key_to_slot.clear()
        self._slot_lru.clear()
        self._free_slots = list(range(self.pool_slots - 1, -1, -1))
        self._slot_is_prefetch = [False] * self.pool_slots
        self._slot_is_prefill = [False] * self.pool_slots
        self._layer_patched_slot = [[-1] * self.num_experts for _ in range(self.num_layers)]

        if self.pool_slots > 0:
            self.pool = torch.empty(
                (self.pool_slots, self.packed_bytes),
                dtype=torch.uint8,
                device=self.device,
            )
            base_ptr = int(self.pool.data_ptr())
            offsets_np = np.asarray(self.offsets9, dtype=np.int64)
            slot_bases = base_ptr + np.arange(self.pool_slots, dtype=np.int64) * self.packed_bytes
            self._slot_ptrs9_np = slot_bases[:, None] + offsets_np[None, :]
            self._slot_ptrs9_cpu = torch.from_numpy(self._slot_ptrs9_np)
        else:
            self.pool = None
            self._slot_ptrs9_np = None
            self._slot_ptrs9_cpu = None

        if self.is_cuda and self.pool_slots > 0:
            self._prefetch_stream = torch.cuda.Stream(device=self.device)
            self._slot_ready_events = [torch.cuda.Event() for _ in range(self.pool_slots)]
            self._slot_ready_pending = [False] * self.pool_slots
            self._slot_use_events = [torch.cuda.Event() for _ in range(self.pool_slots)]
            self._slot_use_recorded = [False] * self.pool_slots
            self._sel_pin_buf = torch.empty((256,), dtype=torch.int64, pin_memory=True)
            torch.cuda.synchronize(self.device)
        else:
            self._prefetch_stream = None
            self._slot_ready_events = []
            self._slot_ready_pending = [False] * self.pool_slots
            self._slot_use_events = []
            self._slot_use_recorded = [False] * self.pool_slots

        # Attach hooks onto every MoE layer (and optionally bind C++ zero-sync GPU residency engine)
        self._cpp_mgr = None
        if (
            self._stream_use_cpp
            and self._stream_cpp_cls is not None
            and self.pool is not None
            and self._host_slab is not None
            and self._stream_expert_slot_init is not None
            and self._stream_expert_host_idx is not None
        ):
            self._cpp_mgr = self._stream_cpp_cls(
                self.num_layers,
                self.num_experts,
                self.pool_slots,
                self.packed_bytes,
                list(self.offsets9),
                self.pool,
                self._stream_expert_slot_init,
                torch.tensor(self._layer_reserved, dtype=torch.int32),
                self._host_slab,
                self._stream_expert_host_idx,
                int(self.config.prefill_bsz_threshold),
                bool(self._prefill_isolate),
            )
            for l_idx, layer in enumerate(self.layers):
                self._cpp_mgr.register_layer(l_idx, layer.bc)

        for l_idx, layer in enumerate(self.layers):
            layer._residency_mgr = self
            layer._residency_layer_idx = l_idx

        self.attached = True
        self.vram_after_mib = self._used_vram_mib()
        self.vram_reclaimed_mib = self.vram_before_mib - self.vram_after_mib
        self.reset_stats()

        summary = {
            "policy": self.config.policy,
            "vram_budget_gib": self.config.vram_budget_gib,
            "num_layers": self.num_layers,
            "num_experts": self.num_experts,
            "packed_bytes": self.packed_bytes,
            "pinned_experts": self.pinned_total,
            "offloaded_experts": self.offloaded_total,
            "pool_slots": self.pool_slots,
            "per_layer_reserved_total": sum(self._layer_reserved),
            "pool_shared_overflow_slots": max(0, self.pool_slots - sum(self._layer_reserved)),
            "prefill_isolate": self._prefill_isolate,
            "prefill_prefetch_enabled": self._prefill_prefetch_enabled(),
            "prefill_sdma_enabled": self._prefill_sdma_enabled(),
            "prefill_prefetch_launches": 0,
            "prefill_prefetch_experts": 0,
            "prefill_prefetch_capped": 0,
            "prefill_prefetch_mib": 0.0,
            "cpp_zero_sync": self._cpp_mgr is not None,
            "pool_vram_mib": round((self.pool_slots * self.packed_bytes) / (1024 ** 2), 2),
            "pinned_ram_mib": round(self.pinned_ram_mib, 2),
            "vram_before_mib": round(self.vram_before_mib, 2),
            "vram_after_offload_mib": round(self.vram_after_offload_mib, 2),
            "vram_after_mib": round(self.vram_after_mib, 2),
            "vram_reclaimed_mib": round(self.vram_reclaimed_mib, 2),
            "priors_loaded": self._priors_loaded,
        }
        self.attach_info = summary
        return summary

    def attach(self, model: Any) -> dict[str, Any]:
        """Attach to all BlockSparseMLP layers, offload cold experts, and allocate pool."""
        if self.attached:
            raise RuntimeError("MoEExpertResidencyManager is already attached")

        layers = self._discover_moe_layers(model, pre_load=False)
        if not layers:
            raise RuntimeError("No BlockSparseMLP layers found to attach")

        sample_tensors = _expert_tensors_9(layers[0], 0)
        self.device = sample_tensors[0].device
        self.is_cuda = self.device.type == "cuda"
        if self.is_cuda:
            torch.cuda.synchronize(self.device)
        self.vram_before_mib = self._used_vram_mib()

        self._init_residency_plan(layers, layers[0])
        for l_idx, layer in enumerate(self.layers):
            self._process_layer_residency(l_idx, layer, empty_cache_immediately=False)

        return self._finalize_residency_attach()

    def _process_streamed_layer(self, l_idx: int, layer: Any) -> None:
        if l_idx in self._stream_processed:
            return
        if not self._stream_initialized:
            self._init_residency_plan(self._stream_layers, layer)
            self._stream_initialized = True
        self._process_layer_residency(l_idx, layer, empty_cache_immediately=True)
        self._stream_processed.add(l_idx)

    @contextmanager
    def streaming_load(self, model: Any, device: torch.device | str) -> Iterator[MoEExpertResidencyManager]:
        """Stream-offload each MoE layer during `model.load()` to avoid full-model peak VRAM."""
        if self.attached:
            raise RuntimeError("MoEExpertResidencyManager is already attached")
        if self._stream_active:
            raise RuntimeError("streaming_load is already active")

        layers = self._discover_moe_layers(model, pre_load=True)
        if not layers:
            raise RuntimeError("No BlockSparseMLP layers found to stream-load")

        self._reset_streaming_state()
        self._stream_active = True
        self._stream_layers = layers
        self.device = torch.device(device)
        self.is_cuda = self.device.type == "cuda"
        if self.is_cuda:
            torch.cuda.synchronize(self.device)
        self.vram_before_mib = self._used_vram_mib()

        cfg = getattr(model, "config", None)
        stc = getattr(cfg, "stc", None) if cfg is not None else None
        in_deferred = False
        pending_layers: list[int] = []

        def _is_deferred() -> bool:
            return bool(getattr(stc, "deferred_mode", False)) or in_deferred

        saved_attrs: list[tuple[Any, str, bool, Any]] = []

        def _save_and_set(obj: Any, attr: str, wrapper: Any) -> None:
            had_own = attr in getattr(obj, "__dict__", {})
            orig_val = obj.__dict__.get(attr) if had_own else None
            saved_attrs.append((obj, attr, had_own, orig_val))
            setattr(obj, attr, wrapper)

        if stc is not None and callable(getattr(stc, "begin_deferred_load", None)):
            orig_begin = stc.begin_deferred_load

            def _wrapped_begin(*args: Any, **kwargs: Any) -> Any:
                nonlocal in_deferred
                in_deferred = True
                return orig_begin(*args, **kwargs)

            _save_and_set(stc, "begin_deferred_load", _wrapped_begin)

        if stc is not None and callable(getattr(stc, "end_deferred_load", None)):
            orig_end = stc.end_deferred_load

            def _wrapped_end(*args: Any, **kwargs: Any) -> Any:
                nonlocal in_deferred
                res = orig_end(*args, **kwargs)
                in_deferred = False
                if pending_layers:
                    to_process = list(pending_layers)
                    pending_layers.clear()
                    for p_idx in to_process:
                        self._process_streamed_layer(p_idx, layers[p_idx])
                return res

            _save_and_set(stc, "end_deferred_load", _wrapped_end)

        for l_idx, layer in enumerate(layers):
            orig_load = layer.load

            def _make_load_wrapper(idx: int, lyr: Any, fn: Any) -> Any:
                def _wrapped_load(*args: Any, **kwargs: Any) -> Any:
                    res = fn(*args, **kwargs)
                    if _is_deferred():
                        if idx not in pending_layers:
                            pending_layers.append(idx)
                    else:
                        self._process_streamed_layer(idx, lyr)
                    return res

                return _wrapped_load

            _save_and_set(layer, "load", _make_load_wrapper(l_idx, layer, orig_load))

        exc_occurred = False
        try:
            yield self
        except BaseException:
            exc_occurred = True
            raise
        finally:
            for obj, attr, had_own, orig_val in reversed(saved_attrs):
                if had_own:
                    obj.__dict__[attr] = orig_val
                else:
                    obj.__dict__.pop(attr, None)
            if not exc_occurred:
                if pending_layers:
                    to_process = list(pending_layers)
                    pending_layers.clear()
                    for p_idx in to_process:
                        self._process_streamed_layer(p_idx, layers[p_idx])
                self.finalize_streaming_load(model)
            else:
                self._reset_streaming_state()

    def finalize_streaming_load(self, model: Any) -> dict[str, Any]:
        """Finalize streaming load by allocating the dynamic pool and attaching layer hooks."""
        if self.attached and self.streaming_attach_info is not None:
            return self.streaming_attach_info
        if not self._stream_initialized:
            raise RuntimeError("No streamed MoE layers were processed before finalize_streaming_load")
        summary = self._finalize_residency_attach()
        self.streaming_attach_info = summary
        self._stream_active = False
        return summary

    def attach_or_finalize(self, model: Any) -> dict[str, Any]:
        """Return existing attach summary if already finalized by streaming_load, else attach."""
        if self.attached and self.attach_info is not None:
            return self.attach_info
        if self._stream_initialized:
            return self.finalize_streaming_load(model)
        return self.attach(model)

    def _select_pinned_per_layer(self, ppl: int) -> list[list[bool]]:
        mask = [[False] * self.num_experts for _ in range(self.num_layers)]
        if ppl <= 0:
            return mask
        for l_idx in range(self.num_layers):
            order = sorted(
                range(self.num_experts),
                key=lambda e: (self._freq[l_idx][e], self._ewma[l_idx][e], -e),
                reverse=True,
            )
            for e in order[:ppl]:
                mask[l_idx][e] = True
        return mask

    def _select_pinned_global(
        self,
        pinned_total: int,
        max_offloaded_per_layer: int,
    ) -> list[list[bool]]:
        mask = [[False] * self.num_experts for _ in range(self.num_layers)]
        if pinned_total <= 0:
            return mask
        # First ensure every layer has at least min_pinned_per_layer so offloaded <= max_offloaded_per_layer
        min_ppl = max(0, self.num_experts - max_offloaded_per_layer)
        remaining = pinned_total
        if min_ppl > 0:
            for l_idx in range(self.num_layers):
                order = sorted(
                    range(self.num_experts),
                    key=lambda e: (self._freq[l_idx][e], self._ewma[l_idx][e], -e),
                    reverse=True,
                )
                for e in order[:min_ppl]:
                    mask[l_idx][e] = True
                    remaining -= 1
        if remaining <= 0:
            return mask

        # Rank all remaining unpinned experts globally by normalized per-layer share / freq
        candidates: list[tuple[float, float, int, int]] = []
        for l_idx in range(self.num_layers):
            ltot = float(sum(self._freq[l_idx]))
            for e in range(self.num_experts):
                if mask[l_idx][e]:
                    continue
                share = (self._freq[l_idx][e] / ltot) if ltot > 0.0 else 0.0
                candidates.append((share, self._ewma[l_idx][e], -l_idx, -e))
        candidates.sort(reverse=True)
        for _share, _ew, neg_l, neg_e in candidates[:remaining]:
            mask[-neg_l][-neg_e] = True
        return mask

    def prepare_layer(self, layer: Any, selected_experts: torch.Tensor, bsz: int) -> None:
        """Ensure every selected expert for `layer` is resident in VRAM and pointer-patched."""
        l_idx = getattr(layer, "_residency_layer_idx", -1)
        if l_idx < 0:
            return
        if self.offloaded_per_layer[l_idx] == 0:
            self._last_active_slots[l_idx] = set()
            self._last_active_experts[l_idx] = []
            return
        if self._cpp_mgr is not None and torch.is_tensor(selected_experts) and selected_experts.is_cuda:
            self._cpp_mgr.prepare_layer_gpu(l_idx, selected_experts, int(bsz))
            return

        t0 = time.perf_counter()
        is_prefill = bsz >= self.config.prefill_bsz_threshold
        prefix = "prefill" if is_prefill else "decode"

        # Extract unique selected expert IDs (never modifies selected_experts!)
        if torch.is_tensor(selected_experts):
            if is_prefill and selected_experts.numel() > 64:
                sel_u = torch.unique(selected_experts.detach())
                raw_vals = sel_u.cpu().tolist() if sel_u.device.type == "cuda" else sel_u.tolist()
                t_sync_end = time.perf_counter()
                self._stats["sync_ms_total"] += (t_sync_end - t0) * 1e3
                unique_set = set(raw_vals)
            else:
                flat_t = selected_experts.detach().reshape(-1)
                if flat_t.device.type == "cuda":
                    n_el = int(flat_t.numel())
                    if self._sel_pin_buf is not None and n_el <= int(self._sel_pin_buf.numel()):
                        dst = self._sel_pin_buf[:n_el]
                        dst.copy_(flat_t, non_blocking=False)
                        raw_vals = dst.tolist()
                    else:
                        raw_vals = flat_t.cpu().tolist()
                else:
                    raw_vals = flat_t.tolist()
                t_sync_end = time.perf_counter()
                self._stats["sync_ms_total"] += (t_sync_end - t0) * 1e3
                unique_set = set(raw_vals)
        else:
            t_sync_end = time.perf_counter()
            self._stats["sync_ms_total"] += (t_sync_end - t0) * 1e3
            unique_set = {int(x) for x in selected_experts}

        # Fast C-level set intersection against this layer's offloaded experts
        off_set = self._offloaded_sets[l_idx]
        needed_offloaded = list(off_set.intersection(unique_set))
        valid_total = len(unique_set)
        pinned_hits = valid_total - len(needed_offloaded)

        if self.config.policy == "adaptive_predictive":
            self._last_active_experts[l_idx] = list(unique_set)
        self._stats[f"{prefix}_dispatches"] += 1

        if pinned_hits > 0:
            self._stats[f"{prefix}_hits"] += pinned_hits
            self._stats[f"{prefix}_pinned_hits"] += pinned_hits

        if not needed_offloaded:
            self._last_active_slots[l_idx] = set()
            self._stats["prepare_ms_total"] += (time.perf_counter() - t0) * 1e3
            return

        compute_stream = torch.cuda.current_stream(self.device) if self.is_cuda else None
        active_slots: set[int] = set()
        misses: list[int] = []
        to_patch_e: list[int] = []
        to_patch_slots: list[int] = []
        patched_row = self._layer_patched_slot[l_idx]

        # Pass 1: Lock ALL already-resident needed experts FIRST so eviction cannot touch them!
        for e in needed_offloaded:
            key = (l_idx, e)
            slot = self._key_to_slot.get(key)
            if slot is not None:
                active_slots.add(slot)
                self._slot_lru.move_to_end(slot)
                self._stats[f"{prefix}_hits"] += 1
                self._stats[f"{prefix}_pool_hits"] += 1

                if not is_prefill:
                    self._slot_is_prefill[slot] = False
                if self._slot_is_prefetch[slot]:
                    self._slot_is_prefetch[slot] = False
                    self._stats["prefetch_hits"] += 1
                if self.is_cuda and self._slot_ready_pending[slot]:
                    compute_stream.wait_event(self._slot_ready_events[slot])
                    self._slot_ready_pending[slot] = False

                if patched_row[e] != slot:
                    to_patch_e.append(e)
                    to_patch_slots.append(slot)
            else:
                misses.append(e)

        # Pass 2: Demand-load every miss into free or non-active LRU victim slots
        if misses:
            t_h2d0 = time.perf_counter()
            assert self.pool is not None
            for e in misses:
                slot = self._alloc_slot(l_idx, e, protected=active_slots, is_prefill=is_prefill)
                active_slots.add(slot)
                if self.is_cuda and self._slot_ready_pending[slot]:
                    compute_stream.wait_event(self._slot_ready_events[slot])
                    self._slot_ready_pending[slot] = False

                src = self.host_packed[(l_idx, e)]
                self.pool[slot].copy_(src, non_blocking=self.is_cuda)

                self._stats[f"{prefix}_misses"] += 1
                self._stats["demand_miss_bytes"] += self.packed_bytes

                if patched_row[e] != slot:
                    to_patch_e.append(e)
                    to_patch_slots.append(slot)
            self._stats["h2d_ms_total"] += (time.perf_counter() - t_h2d0) * 1e3

        # Pass 3: Patch all changed pointers for this layer in ONE kernel launch
        if to_patch_e:
            t_p0 = time.perf_counter()
            self._patch_layer_ptrs(layer, l_idx, to_patch_e, to_patch_slots)
            for e, slot in zip(to_patch_e, to_patch_slots):
                patched_row[e] = slot
            self._stats["patch_calls"] += 1
            self._stats["patch_experts_total"] += len(to_patch_e)
            self._stats["patch_ms_total"] += (time.perf_counter() - t_p0) * 1e3

        self._last_active_slots[l_idx] = active_slots
        self._stats["prepare_ms_total"] += (time.perf_counter() - t0) * 1e3

    def _alloc_slot(
        self,
        l_idx: int,
        e: int,
        protected: set[int],
        is_prefill: bool = False,
    ) -> int:
        """Return a free slot or evict an LRU victim respecting per-layer reservations."""
        if self._free_slots:
            slot = self._free_slots.pop()
        else:
            victim_slot: int | None = None
            has_res = self.config.per_layer_reserved > 0
            if self._prefill_isolate:
                l_cnt = self._layer_slot_count
                l_res = self._layer_reserved
                self_at_cap = l_cnt[l_idx] >= l_res[l_idx]
                policy_victim: int | None = None
                fallback_slot: int | None = None
                for cand_slot, (v_l, _v_e) in self._slot_lru.items():
                    if cand_slot in protected:
                        continue
                    if fallback_slot is None:
                        fallback_slot = cand_slot
                    # Priority 1: Reclaim transient prefill slots before touching decode slots.
                    if self._slot_is_prefill[cand_slot]:
                        victim_slot = cand_slot
                        break
                    if policy_victim is None:
                        if not has_res:
                            policy_victim = cand_slot
                        elif is_prefill:
                            # Priority 2: Prefill only evicts slots strictly above reservation.
                            if l_cnt[v_l] > l_res[v_l]:
                                policy_victim = cand_slot
                        else:
                            # Priority 3: Decode keeps existing per-layer reservation rule.
                            if l_cnt[v_l] > l_res[v_l] or (self_at_cap and v_l == l_idx):
                                policy_victim = cand_slot
                if victim_slot is None:
                    if policy_victim is not None:
                        victim_slot = policy_victim
                    else:
                        victim_slot = fallback_slot
                        if has_res and victim_slot is not None:
                            self._stats["reservation_borrows"] += 1
            elif has_res:
                l_cnt = self._layer_slot_count
                l_res = self._layer_reserved
                self_at_cap = l_cnt[l_idx] >= l_res[l_idx]
                fallback_slot = None
                for cand_slot, (v_l, _v_e) in self._slot_lru.items():
                    if cand_slot in protected:
                        continue
                    if fallback_slot is None:
                        fallback_slot = cand_slot
                    if l_cnt[v_l] > l_res[v_l] or (self_at_cap and v_l == l_idx):
                        victim_slot = cand_slot
                        break
                if victim_slot is None:
                    victim_slot = fallback_slot
                    if victim_slot is not None:
                        self._stats["reservation_borrows"] += 1
            else:
                for cand_slot in self._slot_lru:
                    if cand_slot not in protected:
                        victim_slot = cand_slot
                        break
            if victim_slot is None:
                raise RuntimeError(
                    f"MoE pool exhausted ({self.pool_slots} slots, {len(protected)} active)"
                )
            old_key = self._slot_lru.pop(victim_slot)
            self._key_to_slot.pop(old_key, None)
            self._layer_slot_count[old_key[0]] -= 1
            self._stats["evictions"] += 1
            if is_prefill and self._slot_is_prefill[victim_slot]:
                self._stats["prefill_evictions_isolated"] += 1
            slot = victim_slot

        key = (l_idx, e)
        self._key_to_slot[key] = slot
        self._slot_lru[slot] = key
        self._layer_slot_count[l_idx] += 1
        self._slot_is_prefetch[slot] = False
        self._slot_is_prefill[slot] = bool(is_prefill and self._prefill_isolate)
        return slot

    def _patch_layer_ptrs(
        self,
        layer: Any,
        l_idx: int,
        expert_ids: list[int],
        slot_ids: list[int],
    ) -> None:
        assert self._slot_ptrs9_cpu is not None and self._slot_ptrs9_np is not None
        ids_t = torch.tensor(expert_ids, dtype=torch.int64)
        ptrs9_t = self._slot_ptrs9_cpu[slot_ids]
        layer.bc.patch_expert_ptrs(ids_t, ptrs9_t)

        # Keep BatchReconLayer host pointer mirrors in sync (for heavy >256-row prefill experts)
        recon = getattr(layer, "batch_recon", None)
        if recon is not None and recon is not False:
            ptrs_np = self._slot_ptrs9_np[slot_ids]
            ptr_tables_h = getattr(recon, "ptr_tables_h", None)
            if isinstance(ptr_tables_h, tuple) and len(ptr_tables_h) == 3:
                tg, tu, td = ptr_tables_h
                ids_arr = np.asarray(expert_ids, dtype=np.int64)
                if tg is not None:
                    tg[ids_arr] = ptrs_np[:, 0]
                if tu is not None:
                    tu[ids_arr] = ptrs_np[:, 3]
                if td is not None:
                    td[ids_arr] = ptrs_np[:, 6]
            scale_ptrs_h = getattr(recon, "scale_ptrs_h", None)
            if isinstance(scale_ptrs_h, dict):
                ids_arr = np.asarray(expert_ids, dtype=np.int64)
                if "g" in scale_ptrs_h:
                    scale_ptrs_h["g"][0][ids_arr] = ptrs_np[:, 1]
                    scale_ptrs_h["g"][1][ids_arr] = ptrs_np[:, 2]
                if "u" in scale_ptrs_h:
                    scale_ptrs_h["u"][0][ids_arr] = ptrs_np[:, 4]
                    scale_ptrs_h["u"][1][ids_arr] = ptrs_np[:, 5]
                if "d" in scale_ptrs_h:
                    scale_ptrs_h["d"][0][ids_arr] = ptrs_np[:, 7]
                    scale_ptrs_h["d"][1][ids_arr] = ptrs_np[:, 8]

    def post_layer(self, layer: Any, selected_experts: torch.Tensor, bsz: int) -> None:
        """Record compute completion events on active slots and issue async L->L+1 prefetches."""
        if self._cpp_mgr is not None:
            return
        l_idx = getattr(layer, "_residency_layer_idx", -1)
        if l_idx < 0:
            return

        active_slots = self._last_active_slots.get(l_idx)
        if self.is_cuda and active_slots:
            compute_stream = torch.cuda.current_stream(self.device)
            for slot in active_slots:
                self._slot_use_events[slot].record(compute_stream)
                self._slot_use_recorded[slot] = True

        if self.config.policy != "adaptive_predictive":
            return
        if bsz >= self.config.prefill_bsz_threshold:
            return
        if self.config.prefetch_top_k <= 0 or self.pool_slots <= 0:
            return

        next_idx = l_idx + 1
        if next_idx >= self.num_layers or self.offloaded_per_layer[next_idx] == 0:
            return

        active_e = self._last_active_experts.get(l_idx)
        if not active_e:
            return

        # Predict top-K cold experts for Layer L+1 via union probability across active experts:
        # P(e_next active | active_e) = 1 - prod_{e in active_e} (1 - P(e_next | e))
        miss_prob: dict[int, float] = {}
        trans_layer = self._trans[l_idx]
        next_pinned = self.is_pinned[next_idx]
        for e in active_e:
            tbl = trans_layer[e]
            if not tbl:
                continue
            row_sum = sum(tbl.values())
            if row_sum <= 0.0:
                continue
            inv = 1.0 / row_sum
            for e_next, w in tbl.items():
                if next_pinned[e_next]:
                    continue
                if (next_idx, e_next) in self._key_to_slot:
                    continue
                p = min(1.0, w * inv)
                miss_prob[e_next] = miss_prob.get(e_next, 1.0) * (1.0 - p)

        if not miss_prob:
            return

        ranked = [
            (1.0 - mp, e_next)
            for e_next, mp in miss_prob.items()
            if (1.0 - mp) >= self.config.prefetch_min_score
        ]
        if not ranked:
            return
        ranked.sort(key=lambda x: (-x[0], x[1]))
        targets = [e_next for _sc, e_next in ranked[: self.config.prefetch_top_k]]

        protected = set(active_slots) if active_slots else set()
        assert self.pool is not None
        for e_next in targets:
            if len(protected) >= self.pool_slots:
                break
            slot = self._alloc_slot(next_idx, e_next, protected=protected)
            protected.add(slot)
            self._slot_is_prefetch[slot] = True
            src = self.host_packed[(next_idx, e_next)]

            if self.is_cuda and self._prefetch_stream is not None:
                if self._slot_use_recorded[slot]:
                    self._prefetch_stream.wait_event(self._slot_use_events[slot])
                with torch.cuda.stream(self._prefetch_stream):
                    self.pool[slot].copy_(src, non_blocking=True)
                self._slot_ready_events[slot].record(self._prefetch_stream)
                self._slot_ready_pending[slot] = True
            else:
                self.pool[slot].copy_(src, non_blocking=False)

            self._stats["prefetch_issued"] += 1
            self._stats["prefetch_bytes"] += self.packed_bytes

    def detach(self) -> None:
        """Detach residency hooks from all layers and release dynamic pool."""
        if self._cpp_mgr is not None:
            try:
                self._cpp_mgr.detach()
            except Exception:
                pass
            self._cpp_mgr = None
        for layer in self.layers:
            if getattr(layer, "_residency_mgr", None) is self:
                layer._residency_mgr = None
        self.attached = False
        self.attach_info = None
        self.streaming_attach_info = None
        self._reset_streaming_state()
        self.pool = None
        self._host_slab = None
        self.pinned_slabs.clear()
        self._slot_ptrs9_cpu = None
        self._slot_ptrs9_np = None
        self._key_to_slot.clear()
        self._slot_lru.clear()
        self._free_slots.clear()
        self._last_active_slots.clear()
        self._last_active_experts.clear()
        self._prefetch_stream = None
        self._slot_ready_events.clear()
        self._slot_use_events.clear()

    def _prefill_prefetch_enabled(self) -> bool:
        if self._cpp_mgr is not None and hasattr(self._cpp_mgr, "is_prefill_prefetch_enabled"):
            return bool(self._cpp_mgr.is_prefill_prefetch_enabled())
        return moe_prefill_prefetch_enabled()

    def _prefill_sdma_enabled(self) -> bool:
        if self._cpp_mgr is not None and hasattr(self._cpp_mgr, "is_prefill_sdma_enabled"):
            return bool(self._cpp_mgr.is_prefill_sdma_enabled())
        return moe_prefill_sdma_enabled()

    def _decode_spec_prefetch_enabled(self) -> bool:
        if self._cpp_mgr is not None and hasattr(self._cpp_mgr, "is_decode_spec_prefetch_enabled"):
            return bool(self._cpp_mgr.is_decode_spec_prefetch_enabled())
        return bool(self.config.decode_spec_prefetch) or moe_decode_spec_prefetch_enabled()

    def upload_transition_table(self, table: Any) -> bool:
        """Upload a compact `[L, E, K]` int16 transition table for GPU speculative decode prefetch.

        Returns True when uploaded directly to the C++/HIP residency manager, False if
        stored only in the Python fallback state.
        """
        if torch.is_tensor(table):
            arr = table.detach().cpu().to(torch.int16).contiguous().numpy()
            tbl_t = table.detach().to(torch.int16).contiguous()
        else:
            arr = np.asarray(table, dtype=np.int16)
            tbl_t = torch.from_numpy(np.ascontiguousarray(arr))

        if arr.ndim != 3:
            raise ValueError(f"transition table must be 3D [L, E, K], got shape {arr.shape}")
        if arr.shape[0] != self.num_layers or arr.shape[1] != self.num_experts:
            raise ValueError(
                f"transition table shape {arr.shape} incompatible with "
                f"({self.num_layers}, {self.num_experts}, K)"
            )
        if not (1 <= arr.shape[2] <= 16):
            raise ValueError(f"transition table K must be in 1..16, got {arr.shape[2]}")

        self._trans_table_np = np.ascontiguousarray(arr, dtype=np.int16)

        # Keep Python fallback transition priors synchronized.
        trans_py: list[list[dict[int, float]]] = [
            [{} for _ in range(self.num_experts)] for _ in range(self.num_layers)
        ]
        k_dim = int(arr.shape[2])
        for l_idx in range(self.num_layers):
            for src_e in range(self.num_experts):
                row = arr[l_idx, src_e]
                tbl: dict[int, float] = {}
                for k_i in range(k_dim):
                    dst_e = int(row[k_i])
                    if 0 <= dst_e < self.num_experts and dst_e not in tbl:
                        tbl[dst_e] = float(k_dim - k_i)
                if tbl:
                    trans_py[l_idx][src_e] = tbl
        self._trans = trans_py

        if self._cpp_mgr is not None and hasattr(self._cpp_mgr, "set_decode_transition_table"):
            self._cpp_mgr.set_decode_transition_table(tbl_t)
            return True
        return False

    def repin_from_live_counters(
        self,
        counters: Any | None = None,
        *,
        planner: Any | None = None,
        decay: float = 0.5,
    ) -> list[tuple[int, int, int]]:
        """Plan and apply hysteresis-guarded dynamic re-pinning swaps from live hit counters."""
        if not self.is_pinned or self.num_layers <= 0 or self.num_experts <= 0:
            return []

        if counters is None:
            if self._cpp_mgr is not None and hasattr(self._cpp_mgr, "snapshot_and_decay_expert_hits"):
                snap = self._cpp_mgr.snapshot_and_decay_expert_hits(float(decay))
                counters_np = snap.detach().cpu().numpy() if torch.is_tensor(snap) else np.asarray(snap)
            else:
                return []
        elif torch.is_tensor(counters):
            counters_np = counters.detach().cpu().numpy()
        else:
            counters_np = np.asarray(counters, dtype=np.float64)

        if planner is None:
            if self._repin_planner is None:
                from exl3_rdna4.decode_prefetch import OnlineRepinPlanner

                self._repin_planner = OnlineRepinPlanner(self.num_layers, self.num_experts)
            planner = self._repin_planner

        pinned_arr = np.asarray(self.is_pinned, dtype=bool)
        swaps = planner.plan(counters_np, pinned_arr)
        if not swaps:
            return []

        for l_idx, evict_e, promote_e in swaps:
            self.is_pinned[l_idx][evict_e] = False
            self.is_pinned[l_idx][promote_e] = True
            self._offloaded_sets[l_idx].add(evict_e)
            self._offloaded_sets[l_idx].discard(promote_e)
            self.offloaded_per_layer[l_idx] = len(self._offloaded_sets[l_idx])

        self._stats["online_repin_swaps"] = int(self._stats.get("online_repin_swaps", 0)) + len(swaps)
        return swaps

    def reset_stats(self) -> None:
        if self._cpp_mgr is not None:
            self._cpp_mgr.reset_stats()
        self._stats = {
            "decode_dispatches": 0,
            "decode_hits": 0,
            "decode_pinned_hits": 0,
            "decode_pool_hits": 0,
            "decode_misses": 0,
            "prefill_dispatches": 0,
            "prefill_hits": 0,
            "prefill_pinned_hits": 0,
            "prefill_pool_hits": 0,
            "prefill_misses": 0,
            "evictions": 0,
            "prefill_evictions_isolated": 0,
            "reservation_borrows": 0,
            "demand_miss_bytes": 0,
            "prefetch_issued": 0,
            "prefetch_hits": 0,
            "prefetch_bytes": 0,
            "prefill_prefetch_launches": 0,
            "prefill_prefetch_experts": 0,
            "prefill_prefetch_capped": 0,
            "spec_prefetch_issued": 0,
            "spec_prefetch_hits": 0,
            "spec_prefetch_launches": 0,
            "spec_prefetch_skipped_no_slot": 0,
            "online_repin_swaps": 0,
            "patch_calls": 0,
            "patch_experts_total": 0,
            "prepare_ms_total": 0.0,
            "sync_ms_total": 0.0,
            "h2d_ms_total": 0.0,
            "patch_ms_total": 0.0,
        }

    def stats(self) -> dict[str, Any]:
        s = dict(self._stats)
        if self._cpp_mgr is not None:
            cs = self._cpp_mgr.stats_dict()
            for k in (
                "decode_dispatches",
                "decode_hits",
                "decode_pinned_hits",
                "decode_pool_hits",
                "decode_misses",
                "prefill_dispatches",
                "prefill_hits",
                "prefill_pinned_hits",
                "prefill_pool_hits",
                "prefill_misses",
                "evictions",
                "reservation_borrows",
                "prefill_evictions_isolated",
                "patch_calls",
                "patch_experts_total",
                "prefill_prefetch_launches",
                "prefill_prefetch_experts",
                "prefill_prefetch_capped",
                "spec_prefetch_issued",
                "spec_prefetch_hits",
                "spec_prefetch_launches",
                "spec_prefetch_skipped_no_slot",
            ):
                if k in cs:
                    s[k] = int(cs[k])
            s["demand_miss_bytes"] = int(cs.get("demand_miss_experts", 0)) * int(self.packed_bytes)
        dec_tot = s["decode_hits"] + s["decode_misses"]
        pre_tot = s["prefill_hits"] + s["prefill_misses"]
        all_hits = s["decode_hits"] + s["prefill_hits"]
        all_tot = dec_tot + pre_tot
        pf_iss = s["prefetch_issued"]
        return {
            **s,
            "policy": self.config.policy,
            "vram_budget_gib": self.config.vram_budget_gib,
            "pinned_experts": self.pinned_total,
            "offloaded_experts": self.offloaded_total,
            "pool_slots": self.pool_slots,
            "per_layer_reserved": self.config.per_layer_reserved,
            "per_layer_reserved_total": sum(self._layer_reserved),
            "prefill_isolate": self._prefill_isolate,
            "prefill_prefetch_enabled": self._prefill_prefetch_enabled(),
            "prefill_sdma_enabled": self._prefill_sdma_enabled(),
            "decode_spec_prefetch_enabled": self._decode_spec_prefetch_enabled(),
            "cpp_zero_sync": self._cpp_mgr is not None,
            "vram_before_mib": round(self.vram_before_mib, 2),
            "vram_after_mib": round(self.vram_after_mib, 2),
            "vram_reclaimed_mib": round(self.vram_reclaimed_mib, 2),
            "pinned_ram_mib": round(self.pinned_ram_mib, 2),
            "decode_hit_rate": round(s["decode_hits"] / dec_tot, 6) if dec_tot else None,
            "prefill_hit_rate": round(s["prefill_hits"] / pre_tot, 6) if pre_tot else None,
            "overall_hit_rate": round(all_hits / all_tot, 6) if all_tot else None,
            "demand_miss_mib": round(s["demand_miss_bytes"] / (1024 ** 2), 4),
            "prefetch_mib": round(s["prefetch_bytes"] / (1024 ** 2), 4),
            "prefill_prefetch_mib": round((s["prefill_prefetch_experts"] * int(self.packed_bytes)) / (1024 ** 2), 4),
            "prefetch_useful_rate": round(s["prefetch_hits"] / pf_iss, 6) if pf_iss else None,
            "spec_prefetch_hit_rate": (
                round(s["spec_prefetch_hits"] / s["spec_prefetch_issued"], 6)
                if s["spec_prefetch_issued"] > 0
                else None
            ),
            "prepare_ms_total": round(s["prepare_ms_total"], 4),
            "sync_ms_total": round(s["sync_ms_total"], 4),
            "h2d_ms_total": round(s["h2d_ms_total"], 4),
            "patch_ms_total": round(s["patch_ms_total"], 4),
        }


# Backwards-compatible alias
MoeResidencyManager = MoEExpertResidencyManager
