"""B0: the frozen reference pipeline every experiment compares against (docs/baseline.md).

`configs/baseline/b0.yaml` maps each frozen file (under `baselines/b0/`) to the run output it
was copied from; `configs/baseline/b0.lock.json` holds their sha256. Freeze once on Eden,
verify anywhere the files exist:

    PYTHONPATH=src .venv/bin/python -m ptcg_exp.baseline freeze   # copy + write lock (once)
    PYTHONPATH=src uv run python -m ptcg_exp.baseline verify      # hashes match the lock
"""

from __future__ import annotations

import argparse
import json
import shutil
import stat
from pathlib import Path

import yaml
from pydantic import BaseModel, ConfigDict

from ptcg_exp.tracking import ROOT, sha256

CONFIG = ROOT / "configs/baseline/b0.yaml"
LOCK = ROOT / "configs/baseline/b0.lock.json"


class Baseline(BaseModel):
    """Frozen file map: destination (relative to `root`) → source, with {seed} expanded."""

    model_config = ConfigDict(extra="forbid")

    name: str
    root: str
    seeds: list[int]
    files: dict[str, str]
    stages: dict[str, str]  # stage → one-line description of what B0 uses there

    def expand(self) -> dict[str, str]:
        """Destination → source for every seed (shared files appear once)."""
        out: dict[str, str] = {}
        for dest, src in self.files.items():
            for seed in self.seeds if "{seed}" in dest else [0]:
                out[dest.format(seed=seed)] = src.format(seed=seed)
        return out


def load(path: Path = CONFIG) -> Baseline:
    """Load and validate the B0 manifest."""
    return Baseline.model_validate(yaml.safe_load(path.read_text()))


def freeze(b: Baseline, root: Path = ROOT, lock: Path = LOCK) -> dict[str, str]:
    """Copy sources into the frozen tree (read-only) and write the hash lock."""
    hashes: dict[str, str] = {}
    for dest, src in sorted(b.expand().items()):
        s, d = root / src, root / b.root / dest
        if not s.is_file():
            raise FileNotFoundError(s)
        if d.exists():
            if sha256(d) != sha256(s):
                raise ValueError(f"{d} exists and differs from {s}; B0 is frozen")
        else:
            d.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(s, d)
            d.chmod(d.stat().st_mode & ~(stat.S_IWUSR | stat.S_IWGRP | stat.S_IWOTH))
        digest = sha256(d)
        assert digest is not None
        hashes[dest] = digest
    lock.write_text(json.dumps(dict(name=b.name, files=hashes), indent=2) + "\n")
    return hashes


def verify(b: Baseline, root: Path = ROOT, lock: Path = LOCK) -> list[str]:
    """Return problems (missing or changed files); empty when B0 is intact."""
    locked = json.loads(lock.read_text())["files"]
    problems = []
    if set(locked) != set(b.expand()):
        problems.append("lock and manifest list different files")
    for dest, digest in sorted(locked.items()):
        actual = sha256(root / b.root / dest)
        if actual is None:
            problems.append(f"missing: {dest}")
        elif actual != digest:
            problems.append(f"changed: {dest}")
    return problems


def main() -> None:
    """CLI: freeze or verify B0."""
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    p.add_argument("cmd", choices=("freeze", "verify"))
    a = p.parse_args()
    b = load()
    if a.cmd == "freeze":
        hashes = freeze(b)
        print(f"Froze {len(hashes)} files under {b.root}; lock → {LOCK.relative_to(ROOT)}")
        return
    problems = verify(b)
    print("\n".join(problems) or f"B0 intact ({len(b.expand())} files)")
    if problems:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
