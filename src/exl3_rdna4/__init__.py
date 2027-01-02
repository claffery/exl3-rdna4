"""RDNA 4 (gfx1201) ROCm/HIP extensions and engine utilities for ExLlamaV3."""
from __future__ import annotations

import os

__version__ = "0.1.0"
UPSTREAM_EXLLAMAV3_VERSION = "1.7.1"
UPSTREAM_EXLLAMAV3_COMMIT = "0ae901ba08387d3b5d4237af0bd2d798ad75d22c"

from .adaptive_spec import (
    AdaptiveSpeculativeController,
    EngineProfile,
    PROFILES,
    read_amd_gpu_memory_mib,
    read_gpu_memory_mib,
)
from .cache_persistence import DailyBudget, Persistence, WriteWindow, budgeted_disk_type
from .gdn_restore import enable as enable_single_fence_gdn
from .hip_graphs import (
    GraphEligibility,
    HIPGraphDecodeManager,
    ModelForwardHIPGraphHook,
    attach_hip_graphs_to_model,
    check_decode_eligibility,
)
from .hybrid_spec import (
    HybridDraftArbiter,
    LiveHybridSpecHook,
    PerStreamSpecController,
    PromptLookupDrafter,
    attach_hybrid_spec_to_generator,
)
from .moe_shadow import MoEShadowPredictor
from .oversized_moe import (
    MixedPrecisionExpertTier,
    MoEModelSpec,
    OversizedPlan,
    estimate_vision_vram_mib,
    inspect_safetensors_model_spec,
    plan_oversized_moe,
)
from .qsa_tuner import (
    GFX1201Spec,
    QSALaunchConfig,
    QSATuneCache,
    enable_gfx1201_qsa_tuning,
    plan_gfx1201_qsa_config,
)
from .swarm_restore import (
    SwarmRestoreManager,
    attach_swarm_restore_to_generator,
)
from .workload_estimator import (
    CostEstimate,
    EstimatorConfig,
    RequestCostInput,
    WorkloadCostEstimator,
    infer_workload_bucket,
)
from .adaptive_scheduler import (
    ALLOWED_CHUNK_SIZES,
    AdaptiveWorkloadScheduler,
    ChunkDecision,
    CooperativeChunkController,
    RequestMetadata,
    ScheduledRequest,
    SchedulerConfig,
    SchedulingDecision,
    TELEMETRY_SCHEMA_VERSION,
    adaptive_scheduler_enabled,
    parse_request_metadata,
)


def moe_offload_enabled() -> bool:
    """Global kill-switch: default 0 (100% resident). Set EXL3_MOE_OFFLOAD=1 to opt in."""
    return os.environ.get("EXL3_MOE_OFFLOAD", "0").strip().lower() in ("1", "true", "yes", "on")


def __getattr__(name: str):
    if name in (
        "CompressedGDNTensor",
        "VALID_COMPRESS_MODES",
        "compress_recurrent_state",
        "compress_stashed_checkpoint",
        "compressed_gdn_bytes_multiplier",
        "decompress_recurrent_state",
        "decompress_stashed_checkpoint",
        "get_compression_stats",
        "get_gdn_compress_mode",
        "measure_reconstruction_quality",
        "normalize_compress_mode",
        "reset_compression_stats",
    ):
        from . import gdn_compress
        return getattr(gdn_compress, name)
    if name in ("MoEExpertResidencyManager", "ResidencyConfig"):
        from . import moe_residency
        return getattr(moe_residency, name)
    if name == "MoETrace":
        from .moe_trace import MoETrace
        return MoETrace
    if name in ("ContinuousBatchEngine", "make_server"):
        from . import server
        return getattr(server, name)
    if name == "QwenStreamParser":
        from .tool_parser import QwenStreamParser
        return QwenStreamParser
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


__all__ = [
    "__version__",
    "UPSTREAM_EXLLAMAV3_VERSION",
    "UPSTREAM_EXLLAMAV3_COMMIT",
    "AdaptiveSpeculativeController",
    "EngineProfile",
    "PROFILES",
    "read_amd_gpu_memory_mib",
    "read_gpu_memory_mib",
    "DailyBudget",
    "Persistence",
    "WriteWindow",
    "budgeted_disk_type",
    "enable_single_fence_gdn",
    "CompressedGDNTensor",
    "VALID_COMPRESS_MODES",
    "compress_recurrent_state",
    "compress_stashed_checkpoint",
    "compressed_gdn_bytes_multiplier",
    "decompress_recurrent_state",
    "decompress_stashed_checkpoint",
    "get_compression_stats",
    "get_gdn_compress_mode",
    "measure_reconstruction_quality",
    "normalize_compress_mode",
    "reset_compression_stats",
    "GraphEligibility",
    "HIPGraphDecodeManager",
    "ModelForwardHIPGraphHook",
    "attach_hip_graphs_to_model",
    "check_decode_eligibility",
    "HybridDraftArbiter",
    "LiveHybridSpecHook",
    "PerStreamSpecController",
    "PromptLookupDrafter",
    "attach_hybrid_spec_to_generator",
    "GFX1201Spec",
    "QSALaunchConfig",
    "QSATuneCache",
    "plan_gfx1201_qsa_config",
    "enable_gfx1201_qsa_tuning",
    "SwarmRestoreManager",
    "attach_swarm_restore_to_generator",
    "CostEstimate",
    "EstimatorConfig",
    "RequestCostInput",
    "WorkloadCostEstimator",
    "infer_workload_bucket",
    "ALLOWED_CHUNK_SIZES",
    "AdaptiveWorkloadScheduler",
    "ChunkDecision",
    "CooperativeChunkController",
    "RequestMetadata",
    "ScheduledRequest",
    "SchedulerConfig",
    "SchedulingDecision",
    "TELEMETRY_SCHEMA_VERSION",
    "adaptive_scheduler_enabled",
    "parse_request_metadata",
    "MoEExpertResidencyManager",
    "ResidencyConfig",
    "moe_offload_enabled",
    "MoEShadowPredictor",
    "MoETrace",
    "MixedPrecisionExpertTier",
    "MoEModelSpec",
    "OversizedPlan",
    "estimate_vision_vram_mib",
    "inspect_safetensors_model_spec",
    "plan_oversized_moe",
    "ContinuousBatchEngine",
    "make_server",
    "QwenStreamParser",
]
