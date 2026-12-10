"""A complete small CPU run, including resume and frozen-test export checks."""

import json

import numpy as np
import pandas as pd
import pytest

from RL.src.common import ROOT, config, digest
from RL.src.data import audit_shard, collect, collection_jobs, prepare, shard_path
from RL.src.evaluation import final_evaluate, selection
from RL.src.training import train


def test_all_stages(tmp_path):
    c = config(ROOT / "configs/smoke.json")
    c["workers"] = 2
    run = tmp_path / "run"
    prepare(run, c)
    reports = collect(run, c)
    assert sum(r["episodes"] for r in reports.values()) == 12
    assert sum(r["transitions"] for r in reports.values()) == 732
    train(run, c, "cql", "cpu")
    train(run, c, "dqn", "cpu")
    frozen_before = selection(run, c)
    report = final_evaluate(run, c, "cpu")
    assert set(report.policy) == {
        "cql",
        "dqn",
        "ordinary",
        "always_high",
        "always_low",
        "occupancy_rule",
    }
    assert len(report) == 18
    episodes = pd.read_csv(run / "evaluation/episodes.csv")
    assert len(episodes) == 36
    assert np.isfinite(episodes.final_net_revenue).all()
    # Finished stages reuse saved results; no extra online interaction or test selection.
    before = {str(p): digest(p) for p in (run / "models").rglob("*.pt")}
    train(run, c, "cql", "cpu")
    train(run, c, "dqn", "cpu")
    assert before == {str(p): digest(p) for p in (run / "models").rglob("*.pt")}
    assert frozen_before == selection(run, c)
    pd.testing.assert_frame_equal(report, final_evaluate(run, c, "cpu"))
    # Deliberate validation contamination must fail selection.
    p = next((run / "models").rglob("*.validation.json"))
    row = json.loads(p.read_text())
    row["rows"][0]["world_seed"] = c["splits"]["test"]["seeds"][0]
    p.write_text(json.dumps(row))
    with pytest.raises(ValueError, match="validation worlds"):
        selection(run, c)


def test_dataset_audit_detects_broken_history(tmp_path):
    from RL.src.common import load_npz, save_npz

    c = config(ROOT / "configs/smoke.json")
    prepare(tmp_path, c)
    collect(tmp_path, c)
    path = shard_path(collection_jobs(tmp_path, c, 30)[0])
    data = load_npz(path)
    data["s"][0, 1, 2] += 1
    save_npz(path, **data)
    with pytest.raises(AssertionError):
        audit_shard(path, 30)


def test_interrupted_fits_resume_exactly(tmp_path, monkeypatch):
    import torch

    from RL.src.models import Learner
    from RL.src.training import offline_fit, online_fit

    torch.set_num_threads(1)
    c = config(ROOT / "configs/smoke.json")
    c["horizons"] = [30]
    base, resumed = tmp_path / "base", tmp_path / "resumed"
    for run in (base, resumed):
        prepare(run, c)
        collect(run, c)
    offline_fit(base, c, 30, 0.1, 42, "cpu")
    online_fit(base, c, 30, 42, "cpu")
    original = Learner.update

    def interrupted(self, batch):
        cutoff = 3 if self.alpha else 31
        if self.updates == cutoff:
            raise RuntimeError("simulated disconnect")
        return original(self, batch)

    with monkeypatch.context() as m:
        m.setattr(Learner, "update", interrupted)
        with pytest.raises(RuntimeError, match="disconnect"):
            offline_fit(resumed, c, 30, 0.1, 42, "cpu")
        with pytest.raises(RuntimeError, match="disconnect"):
            online_fit(resumed, c, 30, 42, "cpu")
    offline_fit(resumed, c, 30, 0.1, 42, "cpu")
    online_fit(resumed, c, 30, 42, "cpu")
    for sub in ["cql/alpha-0.1/seed-42/step-6.pt", "dqn/default/seed-42/pass-2.pt"]:
        first = torch.load(base / "models/h30" / sub, weights_only=True)
        second = torch.load(resumed / "models/h30" / sub, weights_only=True)
        assert first["updates"] == second["updates"]
        for key in first["q"]:
            torch.testing.assert_close(
                first["q"][key], second["q"][key], rtol=0, atol=0
            )
