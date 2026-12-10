"""Matched frozen-policy evaluation and validation-only model selection."""

from __future__ import annotations

import json
from datetime import date
from pathlib import Path

import numpy as np
import pandas as pd

from RL.src.common import digest, ensure_run, write_json
from RL.src.data import read_bank, verify_worlds, world_path
from RL.src.environment import ACTIONS, BatchEnv


def evaluate_policy(run, c, h, split, policy):
    rows = []
    for seed in c["splits"][split]["seeds"]:
        bank = read_bank(str(world_path(run, split, seed)))
        n = len(bank["pid"])
        for start in range(0, n, c["simulation_batch"]):
            idx = np.arange(start, min(start + c["simulation_batch"], n))
            env = BatchEnv(bank, idx, h, replicate=0)
            reward_sum, mult_sum = np.zeros(env.n), np.zeros(env.n)
            action_counts = np.zeros((env.n, 3), dtype=int)
            trace = []
            for k in range(h, -1, -1):
                obs = env.observe()
                action = np.asarray(policy(obs), dtype=np.int64)
                after, reward, done, info = env.step(action)
                if done != (k == 0):
                    raise AssertionError("terminal mismatch")
                reward_sum += reward
                mult_sum += ACTIONS[action]
                action_counts[np.arange(env.n), action] += 1
                if start == 0:
                    trace.append(
                        dict(
                            dta=k,
                            action=int(action[0]),
                            price=float(info["price"][0]),
                            anchor=float(obs[0, 3]),
                            booked_before=float(obs[0, 2]),
                            reward=float(reward[0]),
                            booked_after=float(after[0, 2]),
                        )
                    )
            np.testing.assert_allclose(
                env.opening_revenue + reward_sum, env.revenue, rtol=0, atol=1e-7
            )
            for j, ix in enumerate(idx):
                stay = date.fromordinal(int(env.ordinal[j])).isoformat()
                rows.append(
                    dict(
                        scenario=f"{seed}-{env.pid[j]}-{stay}",
                        world_seed=seed,
                        property_id=int(env.pid[j]),
                        stay_date=stay,
                        archetype=str(bank["archetype"][ix]),
                        capacity=int(env.cap[j]),
                        opening_on_books=int(env.opening_otb[j]),
                        opening_net_revenue=float(env.opening_revenue[j]),
                        episode_reward=float(reward_sum[j]),
                        final_net_revenue=float(env.revenue[j]),
                        final_rooms=int(env.otb[j]),
                        occupancy=float(env.otb[j] / env.cap[j]),
                        accepted=int(env.accepted[j]),
                        cancelled=int(env.cancelled[j]),
                        turned_away=int(env.turned[j]),
                        mean_multiplier=float(mult_sum[j] / (h + 1)),
                        action_counts=action_counts[j].tolist(),
                        trace=trace if j == 0 and start == 0 else [],
                    )
                )
    return rows


def choose(c, validations):
    """One candidate/budget per method and horizon, averaging all configured seeds."""
    chosen = {}
    for h in c["horizons"]:
        for method in ("cql", "dqn"):
            group = [
                x for x in validations if x["horizon"] == h and x["method"] == method
            ]
            candidates = c["cql_alphas"] if method == "cql" else [None]
            budgets = (
                c["offline_checkpoints"]
                if method == "cql"
                else c["online_checkpoint_passes"]
            )
            options = []
            reference_scenarios = None
            for alpha in candidates:
                candidate = f"alpha-{alpha:g}" if alpha is not None else "default"
                for budget in budgets:
                    records = [
                        x
                        for x in group
                        if x["candidate"] == candidate and x["budget"] == budget
                    ]
                    if len(records) != len(c["training_seeds"]) or {
                        x["seed"] for x in records
                    } != set(c["training_seeds"]):
                        raise ValueError(
                            "finish all validation runs before selecting models"
                        )
                    for record in records:
                        scenarios = {row["scenario"] for row in record["rows"]}
                        if len(scenarios) != len(record["rows"]):
                            raise ValueError("duplicate evaluation scenario")
                        reference_scenarios = (
                            scenarios
                            if reference_scenarios is None
                            else reference_scenarios
                        )
                        if scenarios != reference_scenarios:
                            raise ValueError("validation scenarios do not match")
                        if any(
                            row["world_seed"] not in c["splits"]["validation"]["seeds"]
                            for row in record["rows"]
                        ):
                            raise ValueError(
                                "selection must use validation worlds only"
                            )
                    score = float(
                        np.mean(
                            [
                                np.mean([r["final_net_revenue"] for r in x["rows"]])
                                for x in records
                            ]
                        )
                    )
                    options.append(
                        dict(
                            candidate=candidate,
                            budget=budget,
                            score=score,
                            checkpoints={
                                str(x["seed"]): {
                                    "path": x["checkpoint"],
                                    "sha256": x["checkpoint_sha256"],
                                }
                                for x in records
                            },
                        )
                    )
            best = sorted(
                options, key=lambda x: (-x["score"], x["budget"], x["candidate"])
            )[0]
            chosen[f"h{h}-{method}"] = best
    return chosen


def selection(run, c):
    records = []
    for h in c["horizons"]:
        for path in (Path(run) / "models" / f"h{h}").rglob("*.validation.json"):
            row = json.loads(path.read_text())
            if digest(Path(run) / row["checkpoint"]) != row["checkpoint_sha256"]:
                raise ValueError("checkpoint changed since validation")
            records.append(row | {"horizon": h})
    return choose(c, records)


def summarize(frame, c):
    output, per_seed = [], []
    for h, data in frame.groupby("horizon"):
        baseline = data[data.policy == "ordinary"].set_index("scenario")
        for policy, part in data.groupby("policy"):
            part = part.copy()
            for field in ("opening_net_revenue", "opening_on_books"):
                np.testing.assert_allclose(
                    part[field], part.scenario.map(baseline[field]), rtol=0, atol=1e-7
                )
            part["difference"] = part.final_net_revenue - part.scenario.map(
                baseline.final_net_revenue
            )
            for seed, fit in part.groupby("training_seed", dropna=False):
                per_seed.append(
                    dict(
                        horizon=int(h),
                        policy=policy,
                        training_seed=seed,
                        revenue_lift_pct=float(
                            100
                            * fit.difference.sum()
                            / fit.scenario.map(baseline.final_net_revenue).sum()
                        ),
                    )
                )
            # Average fits before uncertainty calculations; seeds are not new hotel/date scenarios.
            means = part.groupby("scenario").agg(
                final_net_revenue=("final_net_revenue", "mean"),
                difference=("difference", "mean"),
                occupancy=("occupancy", "mean"),
                mean_multiplier=("mean_multiplier", "mean"),
                world_seed=("world_seed", "first"),
                property_id=("property_id", "first"),
                stay_date=("stay_date", "first"),
            )
            means["baseline"] = baseline.final_net_revenue
            cluster = (
                means.world_seed.astype(str)
                + "-"
                + means.property_id.astype(str)
                + "-"
                + means.stay_date.str[:7]
            )
            grouped = (
                means.groupby(cluster)[["difference", "baseline"]].sum().to_numpy()
            )
            rng = np.random.default_rng(123)
            gains = []
            for _ in range(c["bootstrap_samples"]):
                totals = grouped[rng.integers(len(grouped), size=len(grouped))].sum(0)
                gains.append(100 * totals[0] / totals[1])
            lo, hi = np.quantile(gains, [0.025, 0.975])
            output.append(
                dict(
                    horizon=int(h),
                    policy=policy,
                    scenarios=len(means),
                    mean_final_revenue=float(means.final_net_revenue.mean()),
                    revenue_lift_pct=float(
                        100 * means.difference.sum() / means.baseline.sum()
                    ),
                    ci_low=float(lo),
                    ci_high=float(hi),
                    mean_occupancy=float(means.occupancy.mean()),
                    scenarios_won=int((means.difference > 0).sum()),
                )
            )
    return pd.DataFrame(output), pd.DataFrame(per_seed)


def final_evaluate(run, c, device="cuda"):
    from RL.src.models import Learner

    run = ensure_run(run, c)
    verify_worlds(run, c, ["validation", "test"])
    selected = selection(
        run, c
    )  # freezes all horizons before inspecting any test outcome
    frozen = run / "selection.json"
    if frozen.exists() and json.loads(frozen.read_text()) != selected:
        raise ValueError(
            "selection changed after test access: use a new evaluation plan"
        )
    write_json(frozen, selected)
    test_dir = run / "evaluation"
    test_dir.mkdir(exist_ok=True)
    frames = []
    for h in c["horizons"]:
        policies = {
            "ordinary": lambda s: np.zeros(len(s), dtype=int),
            "always_high": lambda s: np.ones(len(s), dtype=int),
            "always_low": lambda s: np.full(len(s), 2, dtype=int),
            "occupancy_rule": lambda s: (s[:, 2] / s[:, 1] >= 0.4).astype(int),
        }
        jobs = [(name, -1, policy, None) for name, policy in policies.items()]
        for method in ("cql", "dqn"):
            for seed, ck in selected[f"h{h}-{method}"]["checkpoints"].items():
                jobs.append((method, int(seed), None, ck))
        for name, seed, policy, ck in jobs:
            path = test_dir / f"h{h}-{name}-seed{seed}.json"
            if ck is not None and digest(run / ck["path"]) != ck["sha256"]:
                raise ValueError("frozen model changed")
            if path.exists():
                saved = json.loads(path.read_text())
                if saved["selection_sha256"] != digest(frozen):
                    raise ValueError("test export belongs to another selection")
                rows = saved["rows"]
            else:
                if ck is not None:
                    policy = Learner.load(run / ck["path"], device).policy
                rows = evaluate_policy(run, c, h, "test", policy)
                write_json(path, dict(selection_sha256=digest(frozen), rows=rows))
            frames.append(
                pd.DataFrame(rows).assign(horizon=h, policy=name, training_seed=seed)
            )
    frame = pd.concat(frames, ignore_index=True)
    frame.drop(columns=["trace", "action_counts"]).to_csv(
        test_dir / "episodes.csv", index=False
    )
    report, seeds = summarize(frame, c)
    report.to_csv(test_dir / "summary.csv", index=False)
    seeds.to_csv(test_dir / "by_seed.csv", index=False)
    write_json(
        test_dir / "manifest.json",
        dict(
            selection_sha256=digest(frozen),
            files={
                p.name: digest(p)
                for p in sorted(test_dir.glob("*"))
                if p.name != "manifest.json"
            },
        ),
    )
    return report
