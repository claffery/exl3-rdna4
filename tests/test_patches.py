"""Integrity tests for the patches/0001..0014 stack and upstream pin metadata."""
from __future__ import annotations

from pathlib import Path
import re
import unittest

import exl3_rdna4

REPO_ROOT = Path(__file__).resolve().parents[1]
PATCH_DIR = REPO_ROOT / "patches"


class PatchStackIntegrityTests(unittest.TestCase):
    def test_upstream_pin_matches_package_constant(self) -> None:
        pin = (PATCH_DIR / "UPSTREAM_PIN").read_text(encoding="ascii").strip()
        self.assertRegex(pin, r"^[0-9a-f]{40}$")
        self.assertEqual(pin, exl3_rdna4.UPSTREAM_EXLLAMAV3_COMMIT)

    def test_all_fourteen_patches_present_in_order(self) -> None:
        patches = sorted(PATCH_DIR.glob("[0-9][0-9][0-9][0-9]-*.patch"))
        self.assertEqual(len(patches), 14)
        prefixes = [p.name[:4] for p in patches]
        self.assertEqual(prefixes, [f"{i:04d}" for i in range(1, 15)])
        for patch in patches:
            text = patch.read_text(encoding="utf-8")
            self.assertIn("diff --git ", text, f"{patch.name} missing git diff header")
            self.assertNotIn("/home/", text, f"{patch.name} contains host home path")

    def test_license_and_third_party_attribution_present(self) -> None:
        lic = (REPO_ROOT / "LICENSE").read_text(encoding="utf-8")
        notices = (REPO_ROOT / "THIRD_PARTY_NOTICES.md").read_text(encoding="utf-8")
        self.assertIn("MIT License", lic)
        self.assertIn("Turboderp", notices)
        self.assertIn(exl3_rdna4.UPSTREAM_EXLLAMAV3_COMMIT, notices)


if __name__ == "__main__":
    unittest.main()
