import numpy as np
import torch

from RL.src.common import ROOT, config
from RL.src.environment import FEATURES
from RL.src.models import Learner, Replay, cql_penalty, double_target, save_checkpoint


def test_double_target_uses_online_choice_and_target_value():
    y = double_target(
        torch.tensor([2.0, 2.0]),
        torch.tensor([False, True]),
        torch.tensor([[4.0, 1.0, 0.0], [0.0, 1.0, 4.0]]),
        torch.tensor([[3.0, 50.0, 0.0], [0.0, 1.0, 50.0]]),
    )
    torch.testing.assert_close(y, torch.tensor([5.0, 2.0]))


def test_cql_pushes_unlogged_actions_down():
    q = torch.zeros((1, 3), requires_grad=True)
    cql_penalty(q, torch.tensor([0])).backward()
    assert q.grad[0, 0] < 0
    assert (q.grad[0, 1:] > 0).all()


def test_checkpoint_and_replay_resume(tmp_path):
    torch.set_num_threads(1)
    c = config(ROOT / "configs/smoke.json")
    learner = Learner(c, 42, 0.1)
    rng = np.random.default_rng(2)
    batch = [
        rng.normal(size=(8, len(FEATURES))).astype(np.float32),
        rng.integers(3, size=8),
        rng.normal(size=8),
        rng.normal(size=(8, len(FEATURES))).astype(np.float32),
        np.zeros(8, bool),
    ]
    learner.update(batch)
    p = tmp_path / "checkpoint.pt"
    save_checkpoint(p, learner.state())
    loaded = Learner.load(p)
    learner.update(batch)
    loaded.update(batch)
    for a, b in zip(learner.q.parameters(), loaded.q.parameters(), strict=True):
        torch.testing.assert_close(a, b, rtol=0, atol=0)
    replay = Replay(10)
    replay.add(*batch)
    replay.add(*batch)
    copy = Replay(10)
    copy.restore(replay.state())
    for a, b in zip(
        replay.sample(np.random.default_rng(1), 8),
        copy.sample(np.random.default_rng(1), 8),
        strict=True,
    ):
        np.testing.assert_array_equal(a, b)
