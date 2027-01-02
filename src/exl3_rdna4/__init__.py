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
from .moe_shadow import MoEShadowPredictor
from .oversized_moe import (
    MixedPrecisionExpertTier,
    MoEModelSpec,
    OversizedPlan,
    estimate_vision_vram_mib,
    plan_oversized_moe,
)


def moe_offload_enabled() -> bool:
    """Global kill-switch: default 0 (100% resident). Set EXL3_MOE_OFFLOAD=1 to opt in."""
    return os.environ.get("EXL3_MOE_OFFLOAD", "0").strip().lower() in ("1", "true", "yes", "on")


def __getattr__(name: str):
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
    "MoEExpertResidencyManager",
    "ResidencyConfig",
    "moe_offload_enabled",
    "MoEShadowPredictor",
    "MoETrace",
    "MixedPrecisionExpertTier",
    "MoEModelSpec",
    "OversizedPlan",
    "estimate_vision_vram_mib",
    "plan_oversized_moe",
    "ContinuousBatchEngine",
    "make_server",
    "QwenStreamParser",
]
