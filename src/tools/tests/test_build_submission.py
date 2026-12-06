"""Submission packaging: the packaged ``agents`` package must beat a plain ``agents.py`` on sys.path."""

from __future__ import annotations

import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from build_submission import mark_packages

SHADOW = "raise ImportError('attempted relative import with no known parent package')\n"


class PackageMarkers(unittest.TestCase):
    """Validate the namespace-package shadowing fix found on Kaggle."""

    def run_import(self, home: Path, shadow: Path) -> subprocess.CompletedProcess[str]:
        """Import the packaged module in a fresh interpreter with a shadowing agents.py later on the path."""
        code = (
            f"import sys; sys.path[:0] = [{str(home)!r}]; sys.path.append({str(shadow)!r}); "
            "from agents.mega_lucario.transformer import numpy_model; print(numpy_model.VALUE)"
        )
        return subprocess.run([sys.executable, "-c", code], capture_output=True, text=True)

    def test_namespace_package_loses_to_a_plain_module_but_marked_package_wins(self) -> None:
        """Reproduce the Kaggle failure without markers, and show mark_packages fixes it."""
        with tempfile.TemporaryDirectory() as tmp:
            home, shadow = Path(tmp, "home"), Path(tmp, "kaggle_env")
            module = home / "agents/mega_lucario/transformer/numpy_model.py"
            module.parent.mkdir(parents=True)
            module.write_text("VALUE = 42\n")
            shadow.mkdir()
            (shadow / "agents.py").write_text(SHADOW)
            broken = self.run_import(home, shadow)
            self.assertNotEqual(broken.returncode, 0)
            self.assertIn("relative import", broken.stderr)
            mark_packages(home / "agents")
            fixed = self.run_import(home, shadow)
            self.assertEqual(fixed.returncode, 0, fixed.stderr)
            self.assertEqual(fixed.stdout.strip(), "42")

    def test_markers_cover_every_directory_and_keep_existing_files(self) -> None:
        """Every directory gets an __init__.py; an existing one is not overwritten."""
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp, "agents")
            (root / "a/b").mkdir(parents=True)
            (root / "a/__init__.py").write_text("KEEP = 1\n")
            mark_packages(root)
            self.assertTrue((root / "__init__.py").is_file())
            self.assertTrue((root / "a/b/__init__.py").is_file())
            self.assertEqual((root / "a/__init__.py").read_text(), "KEEP = 1\n")


if __name__ == "__main__":
    unittest.main()
