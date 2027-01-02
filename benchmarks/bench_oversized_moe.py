#!/usr/bin/env python3
"""Feasibility & analytical throughput sweep for oversized MoE models on 16 GiB VRAM.

Pure-Python benchmark script (no torch or GPU required). Prints a markdown
comparison table across representative MoE models on RX 9070 XT (16 GiB VRAM)
with 32 GiB and 64 GiB host RAM configurations.

Usage:
    PYTHONPATH=src python3 benchmarks/bench_oversized_moe.py
"""
from __future__ import annotations

from dataclasses import dataclass
from exl3_rdna4.oversized_moe import (
    MixedPrecisionExpertTier,
    MoEModelSpec,
    plan_oversized_moe,
)

_MIB = 1 << 20
_RX9070XT_VRAM_MIB = 16304.0


@dataclass(frozen=True)
class SweepCase:
    spec: MoEModelSpec
    ram_label: str
    ram_available_mib: float
    target_ctx: int
    max_batch: int
    base_decode_tps: float
    base_prefill_tps: float


def _build_specs() -> dict[str, MoEModelSpec]:
    return {
        "qwen4_35b_2p5": MoEModelSpec(
            name="Qwen4-35B-2.5bpw",
            total_layers=40,
            num_experts=256,
            top_k=8,
            expert_bytes_hot=int(1.08 * _MIB),
            expert_bytes_cold=int(1.08 * _MIB),
            non_expert_weight_mib=2150.0,
            kv_bytes_per_token=6144.0,  # Q2 KV (hybrid GDN + full attn)
            gdn_bytes_per_batch_slot=192.0 * _MIB,
        ),
        "qwen4_35b_4p0": MoEModelSpec(
            name="Qwen4-35B-4.0bpw",
            total_layers=40,
            num_experts=256,
            top_k=8,
            expert_bytes_hot=int(1.73 * _MIB),
            expert_bytes_cold=int(1.73 * _MIB),
            non_expert_weight_mib=2450.0,
            kv_bytes_per_token=6144.0,
            gdn_bytes_per_batch_slot=192.0 * _MIB,
        ),
        "qwen4_35b_mixed": MoEModelSpec(
            name="Qwen4-35B-Mixed(4.0/2.0)",
            total_layers=40,
            num_experts=256,
            top_k=8,
            expert_bytes_hot=int(1.73 * _MIB),
            expert_bytes_cold=int(0.87 * _MIB),
            non_expert_weight_mib=2450.0,
            kv_bytes_per_token=6144.0,
            gdn_bytes_per_batch_slot=192.0 * _MIB,
        ),
        "moe_80b_2p5": MoEModelSpec(
            name="80B-A3B-2.5bpw",
            total_layers=48,
            num_experts=256,
            top_k=8,
            expert_bytes_hot=int(2.05 * _MIB),
            expert_bytes_cold=int(2.05 * _MIB),
            non_expert_weight_mib=3200.0,
            kv_bytes_per_token=10240.0,  # Q2 KV
            gdn_bytes_per_batch_slot=224.0 * _MIB,
        ),
        "moe_80b_mixed": MoEModelSpec(
            name="80B-A3B-Mixed(4.0/2.0)",
            total_layers=48,
            num_experts=256,
            top_k=8,
            expert_bytes_hot=int(3.28 * _MIB),
            expert_bytes_cold=int(1.64 * _MIB),
            non_expert_weight_mib=3500.0,
            kv_bytes_per_token=10240.0,
            gdn_bytes_per_batch_slot=224.0 * _MIB,
        ),
        "moe_120b_2p5": MoEModelSpec(
            name="120B-MoE-2.5bpw",
            total_layers=60,
            num_experts=256,
            top_k=8,
            expert_bytes_hot=int(2.45 * _MIB),
            expert_bytes_cold=int(2.45 * _MIB),
            non_expert_weight_mib=4100.0,
            kv_bytes_per_token=14336.0,
            gdn_bytes_per_batch_slot=256.0 * _MIB,
        ),
    }


def _build_cases() -> list[SweepCase]:
    s = _build_specs()
    ram_32 = 26000.0  # ~26 GiB available on 32 GiB host
    ram_64 = 54000.0  # ~54 GiB available on 64 GiB host
    return [
        SweepCase(s["qwen4_35b_2p5"], "32G", ram_32, 131072, 2, 65.0, 1400.0),
        SweepCase(s["qwen4_35b_4p0"], "32G", ram_32, 131072, 2, 55.0, 1200.0),
        SweepCase(s["qwen4_35b_mixed"], "32G", ram_32, 131072, 2, 55.0, 1200.0),
        SweepCase(s["moe_80b_2p5"], "32G", ram_32, 32768, 1, 42.0, 900.0),
        SweepCase(s["moe_80b_2p5"], "64G", ram_64, 32768, 1, 42.0, 900.0),
        SweepCase(s["moe_80b_mixed"], "64G", ram_64, 32768, 1, 38.0, 820.0),
        SweepCase(s["moe_120b_2p5"], "32G", ram_32, 32768, 1, 32.0, 700.0),
        SweepCase(s["moe_120b_2p5"], "64G", ram_64, 32768, 1, 32.0, 700.0),
    ]


def main() -> int:
    cases = _build_cases()
    print("# Oversized MoE Feasibility & Throughput Sweep (RX 9070 XT 16 GiB VRAM)")
    print()
    print(
        "| Model | RAM | Ctx | Status | Pinned % | Pool | Stripes | "
        "Host Slab (GiB) | GTT Risk | Hit Est | PCIe Speedup | Decode tok/s | Prefill tok/s |"
    )
    print(
        "|---|---:|---:|:---:|---:|---:|---:|---:|:---:|---:|---:|---:|---:|"
    )
    for case in cases:
        plan = plan_oversized_moe(
            case.spec,
            vram_total_mib=_RX9070XT_VRAM_MIB,
            ram_available_mib=case.ram_available_mib,
            target_ctx=case.target_ctx,
            max_batch=case.max_batch,
            headroom_mib=512.0,
            pcie_gbps=14.3,
            base_decode_tps=case.base_decode_tps,
            base_prefill_tps=case.base_prefill_tps,
        )
        print(
            f"| {plan.model_name} | {case.ram_label} | {case.target_ctx // 1024}K | "
            f"{plan.status} | {plan.pinned_fraction * 100:.1f}% | {plan.pool_slots} | "
            f"{plan.sdma_stripes} | {plan.host_slab_mib / 1024.0:.2f} | "
            f"{plan.gtt_spillover_risk} | {plan.expert_hit_rate_est * 100:.1f}% | "
            f"{plan.effective_pcie_speedup:.2f}x | {plan.estimated_decode_tps:.1f} | "
            f"{plan.estimated_prefill_tps:.1f} |"
        )

    print()
    tier = MixedPrecisionExpertTier(
        hot_bytes=int(1.73 * _MIB),
        cold_bytes=int(0.87 * _MIB),
        hot_bpw=4.0,
        cold_bpw=2.0,
    )
    savings = tier.compute_savings(total_experts=40 * 256, pinned_experts=4096)
    print(
        f"Mixed-precision Qwen4-35B (4096 hot @ 4.0bpw / 6144 cold @ 2.0bpw): "
        f"saves {savings['mib_saved']:.1f} MiB ({savings['pcie_speedup']:.2f}x faster cold PCIe streaming)."
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
