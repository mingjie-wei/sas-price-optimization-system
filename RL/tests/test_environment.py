"""Accounting, timing, random pairing, and history checks on small worlds."""

import json

import numpy as np
import pytest

from RL.src.common import ROOT, config
from RL.src.data import build_world
from RL.src.environment import CONSTANTS, FEATURES, BatchEnv, uniforms


@pytest.fixture(scope="module")
def bank():
    c = config(ROOT / "configs/smoke.json")
    return build_world(c, "train", c["splits"]["train"]["seeds"][0])


@pytest.mark.parametrize("h", [30, 60, 90])
def test_history_terminal_and_revenue(bank, h):
    env = BatchEnv(bank, [0, 1], h, 2)
    initial = env.observe()
    assert initial.shape == (2, len(FEATURES))
    assert (initial[:, -7:] == 1).all()
    total = np.zeros(2)
    for day in range(h, -1, -1):
        before = env.observe()
        after, r, done, info = env.step(np.array([1, 2]))
        assert done == (day == 0)
        assert info["dta"] == day
        np.testing.assert_allclose(info["price"], before[:, 3] * [1.2, 0.8], rtol=1e-7)
        np.testing.assert_allclose(
            after[:, 2], before[:, 2] + info["accepted"] - info["cancelled"]
        )
        np.testing.assert_allclose(r, info["accepted"] * info["price"] - info["refund"])
        np.testing.assert_array_equal(after[:, 5:11], before[:, 6:12])
        np.testing.assert_array_equal(after[:, 12:18], before[:, 13:19])
        np.testing.assert_array_equal(after[:, 19:25], before[:, 20:26])
        np.testing.assert_allclose(after[:, -1], [1.2, 0.8])
        assert (after[:, 2] >= 0).all() and (after[:, 2] <= after[:, 1]).all()
        total += r
    np.testing.assert_allclose(env.opening_revenue + total, env.revenue, atol=1e-7)
    with pytest.raises(RuntimeError):
        env.step(np.zeros(2, int))


def test_batching_and_actions_do_not_move_other_random_streams(bank):
    both = BatchEnv(bank, [0, 1], 30, 3)
    single = BatchEnv(bank, [1], 30, 3)
    for _ in range(31):
        b, r, _, _ = both.step(np.array([2, 1]))
        s, r1, _, _ = single.step(np.array([1]))
        np.testing.assert_array_equal(b[1], s[0])
        assert r[1] == r1[0]
    a = uniforms(1, np.arange(10000), np.full(10000, 730000), 0, 101, 30)
    assert abs(a.mean() - 0.5) < 0.015
    assert len(np.unique(a)) == len(a)
    assert not np.array_equal(
        a, uniforms(1, np.arange(10000), np.full(10000, 730000), 1, 101, 30)
    )


@pytest.mark.parametrize("bad", [[0.0, 1.0], [True, False], [0, 3], [0]])
def test_invalid_actions_leave_state_unchanged(bank, bad):
    env = BatchEnv(bank, [0, 1], 30)
    before = env.observe()
    with pytest.raises(ValueError):
        env.step(np.asarray(bad))
    np.testing.assert_array_equal(before, env.observe())


def test_capacity_and_refunds_with_more_than_96_slots(bank):
    # Force a large admission; check no booking-slot cap or refund at a later price.
    from dataclasses import replace
    from unittest.mock import patch

    b = {k: v.copy() for k, v in bank.items()}
    b["capacity"][:] = 500
    b["h30_otb"][:] = 0
    b["h30_revenue"][:] = 0
    b["h30_pending"][:] = 0
    b["h30_refunds"][:] = 0
    b["nu"][:] = 1e7
    const = replace(
        CONSTANTS, cancel_base=1, cancel_amp=0, cancel_group_extra=0, cancel_cap=1
    )
    with patch("RL.src.environment.CONSTANTS", const):
        env = BatchEnv(b, [0], 30)
        _, _, _, info = env.step(np.array([1]))
        assert info["accepted"][0] == 500
        assert env.pending.sum() == 500
        price = info["price"][0]
        b["nu"][:] = 0
        refunds = 0
        while not env.done:
            _, _, _, info = env.step(np.array([2]))
            refunds += info["refund"][0]
        assert env.otb[0] == 0
        assert refunds == pytest.approx(500 * price)
        assert env.revenue[0] == pytest.approx(0, abs=1e-7)


def test_ordinary_rollout_continues_cached_warmup(bank):
    # With replicate zero, ordinary trajectories agree across all starting horizons.
    finals = []
    for h in (30, 60, 90):
        env = BatchEnv(bank, [0, 1], h, 0)
        while not env.done:
            env.step(np.zeros(2, int))
        finals.append(env.revenue)
    for revenue in finals[1:]:
        np.testing.assert_allclose(revenue, finals[0], rtol=0, atol=1e-7)


def test_config_rejects_world_overlap(tmp_path):
    c = json.loads((ROOT / "configs/smoke.json").read_text())
    c["splits"]["test"]["seeds"] = c["splits"]["train"]["seeds"]
    p = tmp_path / "bad.json"
    p.write_text(json.dumps(c))
    with pytest.raises(ValueError, match="disjoint"):
        config(p)


def test_world_inputs_match_shared_generator(bank):
    from deeppace_sim.config import SimConfig
    from deeppace_sim.generate import simulate_portfolio

    cfg = SimConfig(seed=int(bank["seed"]), n_props=1, constants=CONSTANTS)
    prop, results = next(simulate_portfolio(cfg))
    selected = {r.stay_date.toordinal(): r for r in results}
    assert prop.property_id == bank["pid"][0]
    for i, ordinal in enumerate(bank["ordinal"]):
        row = selected[int(ordinal)]
        np.testing.assert_array_equal(bank["nu"][i], row.nu_base)
        np.testing.assert_array_equal(bank["anchor"][i], row.pricing.own_anchor)
        np.testing.assert_array_equal(bank["competitor"][i], row.pricing.comp_price)
        np.testing.assert_array_equal(bank["m_comp"][i], row.pricing.m_comp)
        assert bank["group_weight"][i] == row.weights[0]
