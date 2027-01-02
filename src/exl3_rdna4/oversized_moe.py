"""Oversized MoE (>16 GiB / 70B-235B+) planning, mixed-precision tiering, and vision VRAM budgeting.

Pure-Python analytical planner and manifest builder (no torch/GPU required).
Models exact VRAM reservations, dynamic expert pool sizing, striped sub-layer
SDMA staging when full-layer double-buffering exceeds VRAM pool slots, pinned
host RAM ceiling enforcement, GTT spillover risk, mixed-precision hot/cold
expert tiers, and vision encoder VRAM budgeting.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass, field
import json
import math
from pathlib import Path
import struct
from typing import Any, Mapping, Sequence

_MIB = float(1 << 20)
_GIB = float(1 << 30)
_DEFAULT_HOST_RAM_FRACTION = 0.70
_DEFAULT_HEADROOM_MIB = 512.0
_DEFAULT_PCIE_GBPS = 14.3
_DEFAULT_WORKSPACE_MIB = 512.0


@dataclass(frozen=True)
class MoEModelSpec:
    """Architectural and byte-level memory specification for a sparse MoE model."""

    total_layers: int
    num_experts: int
    top_k: int
    expert_bytes_hot: int
    expert_bytes_cold: int
    non_expert_weight_mib: float
    kv_bytes_per_token: float
    gdn_bytes_per_batch_slot: float = 0.0
    vision_encoder_mib: float = 0.0
    ple_ram_mib: float = 0.0
    name: str = ""

    @property
    def total_experts(self) -> int:
        return max(0, int(self.total_layers) * int(self.num_experts))

    @property
    def total_expert_mib_hot(self) -> float:
        return (self.total_experts * int(self.expert_bytes_hot)) / _MIB

    @property
    def total_expert_mib_cold(self) -> float:
        return (self.total_experts * int(self.expert_bytes_cold)) / _MIB

    @property
    def total_model_mib_hot(self) -> float:
        return float(self.non_expert_weight_mib) + float(self.vision_encoder_mib) + self.total_expert_mib_hot

    def to_dict(self) -> dict[str, Any]:
        data = asdict(self)
        data["total_experts"] = self.total_experts
        data["total_expert_mib_hot"] = round(self.total_expert_mib_hot, 1)
        data["total_expert_mib_cold"] = round(self.total_expert_mib_cold, 1)
        data["total_model_mib_hot"] = round(self.total_model_mib_hot, 1)
        return data


@dataclass
class OversizedPlan:
    """Computed VRAM residency, SDMA staging, RAM ceiling, and throughput plan."""

    model_name: str
    status: str  # "safe" | "tight" | "infeasible"
    remediation_hints: list[str] = field(default_factory=list)

    # VRAM breakdown (MiB)
    vram_total_mib: float = 0.0
    headroom_mib: float = 0.0
    non_expert_weight_mib: float = 0.0
    kv_vram_mib: float = 0.0
    gdn_vram_mib: float = 0.0
    vision_vram_mib: float = 0.0
    workspace_mib: float = 0.0
    fixed_vram_mib: float = 0.0
    expert_vram_budget_mib: float = 0.0

    # Expert residency & pool geometry
    total_experts: int = 0
    max_pinned_experts: int = 0
    pinned_fraction: float = 0.0
    offloaded_experts: int = 0
    max_off_per_layer: int = 0
    pool_slots: int = 0
    per_layer_reserved: int = 0

    # SDMA staging geometry
    sdma_double_buffered: bool = True
    sdma_stripes: int = 1
    staging_vram_mib: float = 0.0

    # Host RAM & GTT safety
    host_slab_mib: float = 0.0
    host_slab_limit_mib: float = 0.0
    host_ram_ok: bool = True
    gtt_spillover_risk: str = "none"  # "none" | "low" | "moderate" | "high"

    # Analytical throughput & mixed-precision metrics
    expert_hit_rate_est: float = 1.0
    pcie_bytes_per_decode_token: float = 0.0
    pcie_transfer_ms_per_token: float = 0.0
    estimated_prefill_tps: float = 0.0
    estimated_decode_tps: float = 0.0
    mixed_precision_savings_mib: float = 0.0
    effective_pcie_speedup: float = 1.0

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def _cfg_get(cfg: Any, key: str, default: Any = None) -> Any:
    if cfg is None:
        return default
    if isinstance(cfg, Mapping):
        return cfg.get(key, default)
    return getattr(cfg, key, default)


def estimate_vision_vram_mib(
    vision_config: Any = None,
    pinned: bool = False,
    image_tokens: int = 1024,
) -> float:
    """Estimate vision encoder VRAM usage (weights + activation workspace) in MiB.

    Returns 0.0 when ``pinned`` is False (vision tower kept on CPU or absent).
    When ``pinned`` is True, accepts either an explicit ``weights_mib``/``weight_mib``
    override in ``vision_config`` or estimates from standard ViT dimensions
    (hidden_size, intermediate_size, num_hidden_layers, dtype_bytes).
    Defaults to a SigLIP-400M / Qwen-VL-class vision tower when ``vision_config`` is None.
    """
    if not pinned:
        return 0.0

    explicit_weights = _cfg_get(vision_config, "weights_mib", None)
    if explicit_weights is None:
        explicit_weights = _cfg_get(vision_config, "weight_mib", None)

    dtype_bytes = max(1, int(_cfg_get(vision_config, "dtype_bytes", 2) or 2))
    hidden_size = max(1, int(_cfg_get(vision_config, "hidden_size", 1152) or 1152))

    if explicit_weights is not None:
        weights_mib = max(0.0, float(explicit_weights))
    else:
        num_layers = max(1, int(_cfg_get(vision_config, "num_hidden_layers", 27) or 27))
        intermediate_size = max(
            1, int(_cfg_get(vision_config, "intermediate_size", 4304) or 4304)
        )
        # Per ViT block: QKV + O projections (~4*H^2) + MLP (~3*H*I for SwiGLU or ~2*H*I for GELU)
        params_per_layer = (4 * hidden_size * hidden_size) + (2 * hidden_size * intermediate_size)
        # Patch embedding + projector + norms overhead (~24M params)
        total_params = (num_layers * params_per_layer) + 24_000_000
        weights_mib = (total_params * dtype_bytes) / _MIB

    tokens = max(0, int(image_tokens))
    if tokens > 0:
        # Flash-style attention + MLP activation scratch buffer for one image batch.
        act_mib = max(64.0, (tokens * hidden_size * dtype_bytes * 6.0) / _MIB)
    else:
        act_mib = 0.0

    return round(weights_mib + act_mib, 1)


def _compute_pool_slots(
    total_layers: int,
    num_experts: int,
    top_k: int,
    total_slots_fit: int,
    pool_slots_override: int | None,
) -> tuple[int, int, int]:
    """Compute (max_pinned_experts, pool_slots, max_off_per_layer)."""
    total_experts = max(0, total_layers * num_experts)
    if total_slots_fit >= total_experts:
        return total_experts, 0, 0
    if total_slots_fit <= 0:
        return 0, 0, num_experts

    if pool_slots_override is not None:
        pool_slots = max(0, min(int(pool_slots_override), total_slots_fit))
        max_pinned = max(0, total_slots_fit - pool_slots)
        offloaded = max(0, total_experts - max_pinned)
        max_off_per_layer = math.ceil(offloaded / max(1, total_layers))
        return max_pinned, pool_slots, max_off_per_layer

    # Initial estimate of offloaded experts per layer assuming a modest staging pool.
    min_staging = min(total_slots_fit, max(2 * max(1, top_k), num_experts // 8))
    rough_pinned = max(0, total_slots_fit - min_staging)
    rough_off_per_layer = math.ceil(max(0, total_experts - rough_pinned) / max(1, total_layers))

    # Ideal pool holds double-buffered full-layer misses (2 * max_off_per_layer).
    desired_pool = 2 * rough_off_per_layer
    # Never let the staging pool swallow more than 40% of a tight VRAM budget unless
    # needed to satisfy minimum active top_k staging.
    pool_cap = max(min_staging, int(total_slots_fit * 0.40))
    pool_slots = min(desired_pool, pool_cap)
    pool_slots = max(min(total_slots_fit, max(1, top_k)), pool_slots)

    max_pinned = max(0, total_slots_fit - pool_slots)
    offloaded = max(0, total_experts - max_pinned)
    max_off_per_layer = math.ceil(offloaded / max(1, total_layers))

    # Re-check once: if a small bump fits inside pool_cap and enables double-buffering, take it.
    needed_db = 2 * max_off_per_layer
    if pool_slots < needed_db <= pool_cap and (total_slots_fit - needed_db) >= 0:
        pool_slots = needed_db
        max_pinned = total_slots_fit - pool_slots
        offloaded = max(0, total_experts - max_pinned)
        max_off_per_layer = math.ceil(offloaded / max(1, total_layers))

    return max_pinned, pool_slots, max_off_per_layer


def plan_oversized_moe(
    model_spec: MoEModelSpec,
    vram_total_mib: float,
    ram_available_mib: float,
    target_ctx: int,
    max_batch: int,
    *,
    headroom_mib: float = _DEFAULT_HEADROOM_MIB,
    pcie_gbps: float = _DEFAULT_PCIE_GBPS,
    workspace_mib: float = _DEFAULT_WORKSPACE_MIB,
    vision_pinned: bool = False,
    vision_config: Any = None,
    vision_image_tokens: int = 1024,
    host_ram_fraction: float = _DEFAULT_HOST_RAM_FRACTION,
    pool_slots_override: int | None = None,
    pin_skew_alpha: float = 0.80,
    base_decode_tps: float = 60.0,
    base_prefill_tps: float = 1200.0,
    prefill_chunk_tokens: int = 512,
) -> OversizedPlan:
    """Compute an exact VRAM/RAM feasibility and SDMA staging plan for an MoE model."""
    total_layers = max(1, int(model_spec.total_layers))
    num_experts = max(1, int(model_spec.num_experts))
    top_k = max(1, min(int(model_spec.top_k), num_experts))
    total_experts = total_layers * num_experts

    expert_bytes_hot = max(1, int(model_spec.expert_bytes_hot))
    expert_bytes_cold = max(1, int(model_spec.expert_bytes_cold))
    expert_hot_mib = expert_bytes_hot / _MIB
    expert_cold_mib = expert_bytes_cold / _MIB

    non_expert_mib = max(0.0, float(model_spec.non_expert_weight_mib))
    kv_vram_mib = max(0.0, float(target_ctx) * float(model_spec.kv_bytes_per_token)) / _MIB
    gdn_vram_mib = max(0.0, float(max_batch) * float(model_spec.gdn_bytes_per_batch_slot)) / _MIB

    if model_spec.vision_encoder_mib > 0.0:
        vision_vram_mib = float(model_spec.vision_encoder_mib)
    elif vision_pinned:
        vision_vram_mib = estimate_vision_vram_mib(
            vision_config=vision_config,
            pinned=True,
            image_tokens=vision_image_tokens,
        )
    else:
        vision_vram_mib = 0.0

    fixed_vram_mib = (
        non_expert_mib
        + kv_vram_mib
        + gdn_vram_mib
        + vision_vram_mib
        + max(0.0, float(workspace_mib))
        + max(0.0, float(headroom_mib))
    )
    expert_vram_budget_mib = float(vram_total_mib) - fixed_vram_mib
    host_slab_limit_mib = max(0.0, float(ram_available_mib) * float(host_ram_fraction))

    remediation_hints: list[str] = []

    if expert_vram_budget_mib <= 0.0:
        remediation_hints.append(
            f"Fixed VRAM ({fixed_vram_mib:.0f} MiB) exceeds total VRAM ({vram_total_mib:.0f} MiB)."
        )
        if kv_vram_mib >= 1024.0:
            remediation_hints.append(
                f"Reduce target_ctx ({target_ctx}) or quantize KV cache to Q2 (currently {kv_vram_mib:.0f} MiB)."
            )
        if vision_vram_mib > 0.0:
            remediation_hints.append(
                f"Disable --vision-pinned to free {vision_vram_mib:.0f} MiB VRAM."
            )
        return OversizedPlan(
            model_name=model_spec.name or f"{total_layers}L-{num_experts}E-top{top_k}",
            status="infeasible",
            remediation_hints=remediation_hints,
            vram_total_mib=round(float(vram_total_mib), 1),
            headroom_mib=round(float(headroom_mib), 1),
            non_expert_weight_mib=round(non_expert_mib, 1),
            kv_vram_mib=round(kv_vram_mib, 1),
            gdn_vram_mib=round(gdn_vram_mib, 1),
            vision_vram_mib=round(vision_vram_mib, 1),
            workspace_mib=round(float(workspace_mib), 1),
            fixed_vram_mib=round(fixed_vram_mib, 1),
            expert_vram_budget_mib=round(expert_vram_budget_mib, 1),
            total_experts=total_experts,
            max_pinned_experts=0,
            pinned_fraction=0.0,
            offloaded_experts=total_experts,
            max_off_per_layer=num_experts,
            pool_slots=0,
            per_layer_reserved=0,
            sdma_double_buffered=False,
            sdma_stripes=max(2, num_experts),
            staging_vram_mib=0.0,
            host_slab_mib=round(total_experts * expert_cold_mib, 1),
            host_slab_limit_mib=round(host_slab_limit_mib, 1),
            host_ram_ok=(total_experts * expert_cold_mib) <= host_slab_limit_mib,
            gtt_spillover_risk="high",
            expert_hit_rate_est=0.0,
            pcie_bytes_per_decode_token=0.0,
            pcie_transfer_ms_per_token=0.0,
            estimated_prefill_tps=0.0,
            estimated_decode_tps=0.0,
            mixed_precision_savings_mib=round(
                max(0.0, total_experts * (expert_hot_mib - expert_cold_mib)), 1
            ),
            effective_pcie_speedup=round(expert_bytes_hot / expert_bytes_cold, 3),
        )

    total_slots_fit = min(total_experts, int(expert_vram_budget_mib // expert_hot_mib))
    max_pinned_experts, pool_slots, max_off_per_layer = _compute_pool_slots(
        total_layers=total_layers,
        num_experts=num_experts,
        top_k=top_k,
        total_slots_fit=total_slots_fit,
        pool_slots_override=pool_slots_override,
    )
    offloaded_experts = max(0, total_experts - max_pinned_experts)
    pinned_fraction = max_pinned_experts / float(total_experts) if total_experts > 0 else 1.0
    per_layer_reserved = max_pinned_experts // total_layers

    if offloaded_experts == 0:
        sdma_double_buffered = True
        sdma_stripes = 1
        staging_vram_mib = 0.0
    else:
        required_db_slots = 2 * max_off_per_layer
        if pool_slots >= required_db_slots:
            sdma_double_buffered = True
            sdma_stripes = 1
        else:
            sdma_double_buffered = False
            sdma_stripes = max(2, math.ceil(required_db_slots / max(1, pool_slots)))
        staging_vram_mib = pool_slots * expert_hot_mib

    # Host pinned slab stores offloaded experts at cold precision.
    host_slab_mib = offloaded_experts * expert_cold_mib
    host_ram_ok = host_slab_mib <= host_slab_limit_mib

    mixed_precision_savings_mib = max(
        0.0, offloaded_experts * (expert_hot_mib - expert_cold_mib)
    )
    effective_pcie_speedup = expert_bytes_hot / float(expert_bytes_cold)

    # Analytical hit rate & throughput estimates.
    if offloaded_experts == 0:
        hit_rate = 1.0
        pcie_bytes_per_decode_token = 0.0
        pcie_ms_per_token = 0.0
        est_decode_tps = float(base_decode_tps)
        est_prefill_tps = float(base_prefill_tps)
    else:
        alpha = max(0.1, float(pin_skew_alpha))
        hit_rate = min(1.0, max(0.0, pinned_fraction ** alpha))
        bw_bytes_per_s = max(1e6, float(pcie_gbps) * 1e9)
        expected_misses_per_layer = top_k * (1.0 - hit_rate)
        pcie_bytes_per_decode_token = (
            total_layers * expected_misses_per_layer * expert_bytes_cold
        )
        pcie_ms_per_token = (pcie_bytes_per_decode_token / bw_bytes_per_s) * 1000.0
        # Double-buffering hides part of SDMA latency; striped staging adds barrier overhead.
        stripe_penalty = 1.0 if sdma_double_buffered else (1.0 + 0.08 * (sdma_stripes - 1))
        base_decode_ms = 1000.0 / max(1e-6, float(base_decode_tps))
        est_decode_tps = 1000.0 / (base_decode_ms + (pcie_ms_per_token * stripe_penalty))

        # Prefill activates many distinct experts per chunk; transfer is amortized over chunk tokens.
        chunk = max(1, int(prefill_chunk_tokens))
        expected_unique_active = min(
            num_experts, int(round(num_experts * (1.0 - (1.0 - top_k / num_experts) ** min(chunk, 128))))
        )
        prefill_miss_per_layer = max(0.0, expected_unique_active * (1.0 - hit_rate))
        prefill_bytes_per_chunk = total_layers * prefill_miss_per_layer * expert_bytes_cold
        prefill_xfer_s = (prefill_bytes_per_chunk / bw_bytes_per_s) * stripe_penalty
        base_prefill_s = chunk / max(1e-6, float(base_prefill_tps))
        est_prefill_tps = chunk / (base_prefill_s + prefill_xfer_s)

    # GTT spillover risk classification.
    if offloaded_experts == 0 and expert_vram_budget_mib >= headroom_mib:
        gtt_spillover_risk = "none"
    elif not host_ram_ok or total_slots_fit < top_k:
        gtt_spillover_risk = "high"
    elif not sdma_double_buffered or host_slab_mib > host_slab_limit_mib * 0.85:
        gtt_spillover_risk = "moderate"
    else:
        gtt_spillover_risk = "low"

    # Overall status & concrete remediation hints.
    if not host_ram_ok:
        remediation_hints.append(
            f"Offloaded host slab ({host_slab_mib:.0f} MiB) exceeds {int(host_ram_fraction * 100)}% "
            f"available RAM limit ({host_slab_limit_mib:.0f} MiB)."
        )
        if expert_bytes_cold == expert_bytes_hot:
            remediation_hints.append(
                "Use mixed-precision cold experts (e.g. 2.0 bpw in RAM vs 3.5-4.0 bpw in VRAM) to shrink host slab."
            )
        remediation_hints.append(
            f"Increase available host RAM above {math.ceil(host_slab_mib / max(0.05, host_ram_fraction)):.0f} MiB."
        )

    if total_slots_fit < top_k:
        remediation_hints.append(
            f"Expert VRAM budget ({expert_vram_budget_mib:.0f} MiB) holds {total_slots_fit} experts, "
            f"fewer than top_k={top_k} required for a single forward step."
        )

    if not sdma_double_buffered and offloaded_experts > 0:
        remediation_hints.append(
            f"Full-layer double-buffering needs {2 * max_off_per_layer} pool slots but only "
            f"{pool_slots} fit; enabling striped sub-layer SDMA staging (sdma_stripes={sdma_stripes})."
        )

    if vision_vram_mib > 0.0 and offloaded_experts > 0:
        remediation_hints.append(
            f"Vision tower reserves {vision_vram_mib:.0f} MiB VRAM; unpinning frees ~"
            f"{int(vision_vram_mib // expert_hot_mib)} additional pinned experts."
        )

    if not host_ram_ok or total_slots_fit < top_k:
        status = "infeasible"
    elif (
        not sdma_double_buffered
        or host_slab_mib > host_slab_limit_mib * 0.85
        or expert_vram_budget_mib < headroom_mib * 2.0
    ):
        status = "tight"
    else:
        status = "safe"

    return OversizedPlan(
        model_name=model_spec.name or f"{total_layers}L-{num_experts}E-top{top_k}",
        status=status,
        remediation_hints=remediation_hints,
        vram_total_mib=round(float(vram_total_mib), 1),
        headroom_mib=round(float(headroom_mib), 1),
        non_expert_weight_mib=round(non_expert_mib, 1),
        kv_vram_mib=round(kv_vram_mib, 1),
        gdn_vram_mib=round(gdn_vram_mib, 1),
        vision_vram_mib=round(vision_vram_mib, 1),
        workspace_mib=round(float(workspace_mib), 1),
        fixed_vram_mib=round(fixed_vram_mib, 1),
        expert_vram_budget_mib=round(expert_vram_budget_mib, 1),
        total_experts=total_experts,
        max_pinned_experts=max_pinned_experts,
        pinned_fraction=round(pinned_fraction, 4),
        offloaded_experts=offloaded_experts,
        max_off_per_layer=max_off_per_layer,
        pool_slots=pool_slots,
        per_layer_reserved=per_layer_reserved,
        sdma_double_buffered=sdma_double_buffered,
        sdma_stripes=sdma_stripes,
        staging_vram_mib=round(staging_vram_mib, 1),
        host_slab_mib=round(host_slab_mib, 1),
        host_slab_limit_mib=round(host_slab_limit_mib, 1),
        host_ram_ok=host_ram_ok,
        gtt_spillover_risk=gtt_spillover_risk,
        expert_hit_rate_est=round(hit_rate, 4),
        pcie_bytes_per_decode_token=round(pcie_bytes_per_decode_token, 1),
        pcie_transfer_ms_per_token=round(pcie_ms_per_token, 3),
        estimated_prefill_tps=round(est_prefill_tps, 1),
        estimated_decode_tps=round(est_decode_tps, 1),
        mixed_precision_savings_mib=round(mixed_precision_savings_mib, 1),
        effective_pcie_speedup=round(effective_pcie_speedup, 3),
    )


class MixedPrecisionExpertTier:
    """Planner for mixed-precision hot (VRAM) / cold (host RAM) MoE expert storage.

    Stores frequently activated pinned experts at higher precision (e.g. 3.5-4.0 bpw)
    while cold offloaded experts live at lower precision (e.g. 2.0 bpw) in pinned host
    RAM, cutting both host RAM footprint and PCIe transfer latency.
    """

    def __init__(
        self,
        hot_bytes: int,
        cold_bytes: int,
        *,
        hot_bpw: float = 4.0,
        cold_bpw: float = 2.0,
    ) -> None:
        if hot_bytes <= 0 or cold_bytes <= 0:
            raise ValueError("hot_bytes and cold_bytes must be positive integers")
        self.hot_bytes = int(hot_bytes)
        self.cold_bytes = int(cold_bytes)
        self.hot_bpw = float(hot_bpw)
        self.cold_bpw = float(cold_bpw)

    @property
    def pcie_speedup(self) -> float:
        """Effective PCIe transfer speedup when streaming cold experts vs hot experts."""
        return self.hot_bytes / float(self.cold_bytes)

    @property
    def byte_savings_ratio(self) -> float:
        """Fraction of bytes saved per cold expert relative to hot precision."""
        return max(0.0, 1.0 - (self.cold_bytes / float(self.hot_bytes)))

    def compute_savings(self, total_experts: int, pinned_experts: int) -> dict[str, float | int]:
        """Compute exact memory savings for a given pinned/offloaded split."""
        total = max(0, int(total_experts))
        pinned = max(0, min(int(pinned_experts), total))
        offloaded = total - pinned

        hot_used = pinned * self.hot_bytes
        cold_used = offloaded * self.cold_bytes
        uniform_hot = total * self.hot_bytes
        bytes_saved = max(0, uniform_hot - (hot_used + cold_used))

        return {
            "total_experts": total,
            "pinned_experts": pinned,
            "offloaded_experts": offloaded,
            "hot_bytes_used": hot_used,
            "cold_bytes_used": cold_used,
            "total_bytes_used": hot_used + cold_used,
            "uniform_hot_bytes": uniform_hot,
            "bytes_saved": bytes_saved,
            "mib_saved": round(bytes_saved / _MIB, 2),
            "pcie_speedup": round(self.pcie_speedup, 3),
        }

    @staticmethod
    def build_mixed_precision_manifest(
        freq_table: Mapping[int, Sequence[float]] | Sequence[Sequence[float]],
        hot_budget_bytes: int,
        hot_bytes: int,
        cold_bytes: int,
    ) -> dict[str, Any]:
        """Build a per-layer pin/offload manifest maximizing hot-expert activation coverage.

        Args:
            freq_table: Per-layer expert activation frequencies/counts, either a mapping
                ``layer_idx -> [score_e0, score_e1, ...]`` or a sequence of per-layer lists.
            hot_budget_bytes: Maximum VRAM byte budget allocated to hot pinned experts.
            hot_bytes: Byte size of a single hot (high-precision) expert in VRAM.
            cold_bytes: Byte size of a single cold (low-precision) expert in host RAM.

        Returns:
            Dictionary containing ``pinned_by_layer``, ``offloaded_by_layer``, byte totals,
            ``mib_saved``, ``pcie_speedup``, and ``budget_utilization``.
        """
        if hot_bytes <= 0 or cold_bytes <= 0:
            raise ValueError("hot_bytes and cold_bytes must be positive integers")

        budget = max(0, int(hot_budget_bytes))
        items: list[tuple[float, int, int]] = []
        layer_ids: list[int] = []

        if isinstance(freq_table, Mapping):
            layer_pairs = sorted(freq_table.items(), key=lambda kv: int(kv[0]))
        else:
            layer_pairs = list(enumerate(freq_table))

        for layer_idx, scores in layer_pairs:
            lid = int(layer_idx)
            layer_ids.append(lid)
            for expert_idx, score in enumerate(scores):
                items.append((float(score), lid, int(expert_idx)))

        # Sort by descending frequency; deterministic ascending (layer, expert) tie-break.
        items.sort(key=lambda t: (-t[0], t[1], t[2]))

        pinned_by_layer: dict[int, list[int]] = {lid: [] for lid in layer_ids}
        offloaded_by_layer: dict[int, list[int]] = {lid: [] for lid in layer_ids}

        hot_used = 0
        cold_used = 0
        pinned_count = 0
        offloaded_count = 0
        total_freq = sum(max(0.0, t[0]) for t in items)
        pinned_freq = 0.0

        for score, lid, eid in items:
            if hot_used + hot_bytes <= budget:
                pinned_by_layer[lid].append(eid)
                hot_used += hot_bytes
                pinned_count += 1
                pinned_freq += max(0.0, score)
            else:
                offloaded_by_layer[lid].append(eid)
                cold_used += cold_bytes
                offloaded_count += 1

        for lid in layer_ids:
            pinned_by_layer[lid].sort()
            offloaded_by_layer[lid].sort()

        total_experts = pinned_count + offloaded_count
        uniform_hot_bytes = total_experts * hot_bytes
        bytes_saved = max(0, uniform_hot_bytes - (hot_used + cold_used))
        hot_coverage = (pinned_freq / total_freq) if total_freq > 0.0 else 0.0
        utilization = (hot_used / float(budget)) if budget > 0 else 0.0

        return {
            "pinned_by_layer": pinned_by_layer,
            "offloaded_by_layer": offloaded_by_layer,
            "pinned_count": pinned_count,
            "offloaded_count": offloaded_count,
            "hot_bytes_used": hot_used,
            "cold_bytes_used": cold_used,
            "uniform_hot_bytes": uniform_hot_bytes,
            "bytes_saved": bytes_saved,
            "mib_saved": round(bytes_saved / _MIB, 2),
            "pcie_speedup": round(hot_bytes / float(cold_bytes), 3),
            "hot_freq_coverage": round(hot_coverage, 4),
            "budget_utilization": round(utilization, 4),
        }


def inspect_safetensors_model_spec(
    model_dir: str | Path,
    *,
    top_k: int = 8,
    kv_bytes_per_token: float = 4576.0,
    gdn_bytes_per_batch_slot: float = 120.0 * _MIB,
    ple_cpu_offloaded: bool = True,
) -> MoEModelSpec:
    """Inspect ``*.safetensors`` headers to derive an accurate ``MoEModelSpec``.

    Separates routed MoE expert weights (``.experts.``), CPU-offloadable
    Per-Layer Embedding / N-gram tables (``.ple.`` / ``ngram_embedding``),
    vision encoder weights (``.visual.`` / ``vision_tower``), and GPU-resident
    non-expert weights so PLE-bearing checkpoints (e.g. Qwen4 24GB EXL3) are not
    misclassified as exceeding 16 GiB fixed VRAM.
    """
    root = Path(model_dir)
    files = sorted(root.glob("*.safetensors"))
    if not files:
        raise FileNotFoundError(f"No .safetensors files found in {root}")

    expert_bytes = 0
    ple_bytes = 0
    vision_bytes = 0
    non_expert_bytes = 0
    layer_ids: set[int] = set()
    layer_experts: dict[int, set[int]] = {}

    for sf in files:
        with sf.open("rb") as fh:
            raw_len = fh.read(8)
            if len(raw_len) < 8:
                continue
            hdr_len = struct.unpack("<Q", raw_len)[0]
            if hdr_len > 100 * 1024 * 1024:
                raise ValueError(f"Safetensors header too large ({hdr_len} bytes) in {sf.name}")
            hdr = json.loads(fh.read(hdr_len).decode("utf-8"))
        for key, meta in hdr.items():
            if key == "__metadata__" or not isinstance(meta, dict):
                continue
            offs = meta.get("data_offsets")
            if not offs or len(offs) != 2:
                continue
            sz = max(0, int(offs[1]) - int(offs[0]))
            low = key.lower()
            if ".ple." in low or "ngram_embedding" in low or "ple_embedding" in low:
                ple_bytes += sz
            elif ".visual." in low or "vision_tower" in low or "vision_model" in low:
                vision_bytes += sz
            elif ".experts." in low:
                expert_bytes += sz
                parts = key.split(".")
                lid: int | None = None
                eid: int | None = None
                for i, tok in enumerate(parts):
                    if tok == "layers" and i + 1 < len(parts) and parts[i + 1].isdigit():
                        lid = int(parts[i + 1])
                    elif tok == "experts" and i + 1 < len(parts) and parts[i + 1].isdigit():
                        eid = int(parts[i + 1])
                if lid is not None:
                    layer_ids.add(lid)
                    if eid is not None:
                        layer_experts.setdefault(lid, set()).add(eid)
            else:
                non_expert_bytes += sz

    if not ple_cpu_offloaded:
        non_expert_bytes += ple_bytes

    total_layers = max(1, len(layer_ids)) if layer_ids else 1
    if layer_experts:
        num_experts = max(len(s) for s in layer_experts.values())
    else:
        num_experts = 256 if expert_bytes > 0 else 1
    per_expert = (
        max(1, expert_bytes // max(1, total_layers * num_experts))
        if expert_bytes > 0
        else 1
    )

    return MoEModelSpec(
        name=root.name,
        total_layers=total_layers,
        num_experts=num_experts,
        top_k=int(top_k),
        expert_bytes_hot=per_expert,
        expert_bytes_cold=per_expert,
        non_expert_weight_mib=round(non_expert_bytes / _MIB, 2),
        kv_bytes_per_token=float(kv_bytes_per_token),
        gdn_bytes_per_batch_slot=float(gdn_bytes_per_batch_slot),
        vision_encoder_mib=round(vision_bytes / _MIB, 2),
        ple_ram_mib=round(ple_bytes / _MIB, 2),
    )
