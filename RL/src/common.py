"""Configuration, atomic files, and run provenance."""

from __future__ import annotations

import hashlib
import importlib.metadata
import json
import os
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
SIM_SOURCE = ROOT / "simulator" / "deeppace_sim"


def digest(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def write_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")
    os.replace(tmp, path)


def save_npz(path, **arrays):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    with tmp.open("wb") as f:
        np.savez_compressed(f, **arrays)
    os.replace(tmp, path)


def load_npz(path):
    with np.load(path, allow_pickle=False) as f:
        return {k: f[k] for k in f.files}


def config(path):
    c = json.loads(Path(path).read_text())
    seeds = [s for split in c["splits"].values() for s in split["seeds"]]
    if len(seeds) != len(set(seeds)):
        raise ValueError("world seeds must be disjoint across splits")
    if any(h not in (30, 60, 90) for h in c["horizons"]):
        raise ValueError("supported horizons are 30, 60, 90")
    if c["gamma"] != 1 or c["replicates"] < 1 or c["reward_scale"] <= 0:
        raise ValueError("invalid reward or collection settings")
    if max(c["online_checkpoint_passes"]) != c["replicates"]:
        raise ValueError("online checkpoints must end at the episode budget")
    if max(c["offline_checkpoints"]) != c["offline_updates"]:
        raise ValueError("offline checkpoints must end at the update budget")
    return c


def provenance(c):
    return {
        "config": c,
        "python": f"{sys.version_info.major}.{sys.version_info.minor}",
        "packages": {
            name: importlib.metadata.version(name)
            for name in ("numpy", "scipy", "torch", "pandas")
        },
        "sources": {
            str(p.relative_to(ROOT)): digest(p) for p in sorted((ROOT / "src").glob("*.py"))
        },
        "simulator": {p.name: digest(p) for p in sorted(SIM_SOURCE.glob("*.py"))},
    }


def ensure_run(run, c):
    run = Path(run)
    run.mkdir(parents=True, exist_ok=True)
    expected = provenance(c)
    path = run / "manifest.json"
    if path.exists():
        if json.loads(path.read_text()) != expected:
            raise ValueError(
                "settings, source, or package versions changed: choose a new RUN_NAME"
            )
    else:
        write_json(path, expected)
    return run
