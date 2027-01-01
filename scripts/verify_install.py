#!/usr/bin/env python3
"""Verify exl3-rdna4 package installation, patch stack metadata, and optional ROCm/GPU readiness."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "src"))


def main() -> int:
    ap = argparse.ArgumentParser(description="Verify exl3-rdna4 installation and optional ROCm runtime.")
    ap.add_argument("--check-gpu", action="store_true", help="Also probe torch ROCm/HIP device visibility")
    args = ap.parse_args()

    import exl3_rdna4

    pin_file = REPO_ROOT / "patches" / "UPSTREAM_PIN"
    patches = sorted((REPO_ROOT / "patches").glob("[0-9][0-9][0-9][0-9]-*.patch"))
    report = {
        "exl3_rdna4_version": exl3_rdna4.__version__,
        "upstream_version": exl3_rdna4.UPSTREAM_EXLLAMAV3_VERSION,
        "upstream_pin": exl3_rdna4.UPSTREAM_EXLLAMAV3_COMMIT,
        "pin_file_matches": pin_file.is_file() and pin_file.read_text(encoding="ascii").strip() == exl3_rdna4.UPSTREAM_EXLLAMAV3_COMMIT,
        "patch_count": len(patches),
        "profiles": sorted(exl3_rdna4.PROFILES.keys()),
        "moe_offload_default_enabled": exl3_rdna4.moe_offload_enabled(),
    }

    try:
        import exllamav3  # type: ignore[import-not-found]
        report["exllamav3_installed"] = True
        report["exllamav3_file"] = str(getattr(exllamav3, "__file__", ""))
    except Exception as exc:
        report["exllamav3_installed"] = False
        report["exllamav3_error"] = str(exc)

    if args.check_gpu:
        try:
            import torch
            report["torch_version"] = torch.__version__
            report["hip_version"] = getattr(torch.version, "hip", None)
            report["cuda_available"] = bool(torch.cuda.is_available())
            if torch.cuda.is_available():
                props = torch.cuda.get_device_properties(0)
                report["device_name"] = props.name
                report["gcn_arch"] = getattr(props, "gcnArchName", None)
                report["total_vram_mib"] = round(props.total_memory / (1 << 20), 1)
        except Exception as exc:
            report["gpu_error"] = str(exc)

    print(json.dumps(report, indent=2))
    if not report["pin_file_matches"] or report["patch_count"] != 12:
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
