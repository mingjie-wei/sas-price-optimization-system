"""Build independent worlds, cache warm-up, and collect uniform-action training logs."""

from __future__ import annotations

import json
from concurrent.futures import ProcessPoolExecutor
from datetime import date, timedelta
from functools import lru_cache
from pathlib import Path

import numpy as np
from deeppace_sim.calendars import build_event_calendar
from deeppace_sim.config import ARCHETYPES, GeneratorConstants, SimConfig
from deeppace_sim.demand import demand_intensity, mood_path
from deeppace_sim.generate import PropertyState, portfolio_streams, promo_calendar
from deeppace_sim.pace import (
    booking_calendar_factor,
    booking_intensity,
    mixture_weights,
    pace_shape,
    pace_shock,
)
from deeppace_sim.price import (
    competitor_paths,
    market_path,
    price_stay_date,
    sample_property_pricing,
)
from deeppace_sim.streams import DayStreams

from RL.src.common import digest, ensure_run, load_npz, save_npz, write_json
from RL.src.environment import FEATURES, BatchEnv, uniforms


def dates(start, end):
    first, last = date.fromisoformat(start), date.fromisoformat(end)
    return [first + timedelta(days=j) for j in range((last - first).days + 1)]


def world_path(run, split, seed):
    return Path(run) / "worlds" / split / f"{seed}.npz"


@lru_cache(maxsize=8)
def read_bank(path):
    return load_npz(path)


def build_world(c, split, seed):
    """Reconstruct the generator's property/calendar/demand preparation, calling its formulas.

    The full 2023-25 calendar is fixed for every split; only selected stay dates are saved.
    This avoids repeated simulate_portfolio calls and does not alter shared source files.
    """
    cfg = SimConfig(
        seed=seed,
        n_props=c["properties_per_world"],
        start=date(2023, 1, 1),
        end=date(2025, 12, 31),
        constants=GeneratorConstants(elasticity_enabled=True),
    )
    const = cfg.constants
    id_rng, _, property_rngs = portfolio_streams(cfg)
    ids = id_rng.permutation(np.arange(10000, 100000))[: cfg.n_props]
    promo, market = promo_calendar(cfg), market_path(cfg)
    grid = np.arange(366)
    n_days = (cfg.end - cfg.start).days + 1
    stay_dates = dates(c["splits"][split]["start"], c["splits"][split]["end"])
    columns = {
        key: []
        for key in [
            "pid",
            "ordinal",
            "archetype",
            "capacity",
            "group_weight",
            "nu",
            "anchor",
            "competitor",
            "threshold",
            "m_comp",
        ]
    }
    for j, (pid, rng) in enumerate(zip(ids, property_rngs, strict=True)):
        name = list(ARCHETYPES)[j % len(ARCHETYPES)]
        a = ARCHETYPES[name]
        capacity = int(rng.integers(a.cap[0], a.cap[1] + 1))
        prop = PropertyState(
            int(pid),
            name,
            capacity,
            float(rng.uniform(*a.adr)),
            a.base_demand,
            build_event_calendar(rng, a, cfg.start, cfg.end),
            mood_path(
                rng, n_days, const.mood_phi, const.mood_sigma, const.mood_burn_in
            ),
            sample_property_pricing(seed, int(pid), const),
        )
        comp = competitor_paths(cfg, int(pid), market)
        for stay in stay_dates:
            streams = DayStreams.keyed(seed, int(pid), stay)
            event = stay in prop.event_calendar
            lam = demand_intensity(
                a,
                capacity,
                stay,
                cfg.start,
                prop.mood,
                prop.event_calendar.get(stay, 1.0),
                streams.eps,
                const.noise_sigma,
            )
            occ = float(np.clip(lam * (1 - const.expected_wash) / capacity, 0, 1.3))
            weights = mixture_weights(stay, occ, event, respond=const.mixture_response)
            shape = pace_shape(
                grid,
                weights,
                occ,
                const.kappa,
                booking_calendar_factor(stay, grid, promo, const.book_dow),
            )
            shock = pace_shock(
                streams.shock, grid, const.shock_sigma, const.shock_corr_len
            )
            pr = price_stay_date(
                config=cfg,
                archetype_cfg=a,
                property_id=int(pid),
                capacity=capacity,
                base_adr=prop.base_adr,
                pricing=prop.pricing,
                d=stay,
                is_event=event,
                k_grid=grid,
                competitor=comp,
                policy=None,
            )
            values = dict(
                pid=pid,
                ordinal=stay.toordinal(),
                archetype=name,
                capacity=capacity,
                group_weight=weights[0],
                nu=booking_intensity(lam, shape, shock),
                anchor=pr.own_anchor,
                competitor=pr.comp_price,
                threshold=pr.threshold,
                m_comp=pr.m_comp,
            )
            for key, value in values.items():
                columns[key].append(value)
    bank = {k: np.asarray(v) for k, v in columns.items()}
    bank["seed"] = np.asarray(seed)
    n = len(bank["pid"])
    snapshots = {h: {} for h in c["horizons"]}
    for start in range(0, n, c["simulation_batch"]):
        idx = np.arange(start, min(start + c["simulation_batch"], n))
        env = BatchEnv(bank, idx, 365, warmup=True)
        while env.k > min(c["horizons"]):
            env.step(np.zeros(len(idx), dtype=int))
            if env.k in snapshots:
                for key, value in env.snapshot().items():
                    snapshots[env.k].setdefault(key, []).append(value)
    for h, values in snapshots.items():
        bank.update(
            {f"h{h}_{key}": np.concatenate(value) for key, value in values.items()}
        )
    return bank


def prepare_one(job):
    run, c, split, seed = job
    path = world_path(run, split, seed)
    if not path.exists():
        save_npz(path, **build_world(c, split, seed))
    bank = read_bank(str(path))
    return dict(
        split=split,
        seed=seed,
        scenarios=len(bank["pid"]),
        path=str(path.relative_to(run)),
        sha256=digest(path),
    )


def prepare(run, c):
    run = ensure_run(run, c)
    jobs = [
        (run, c, split, seed) for split, s in c["splits"].items() for seed in s["seeds"]
    ]
    if c["workers"] > 1:
        with ProcessPoolExecutor(max_workers=c["workers"]) as pool:
            rows = list(pool.map(prepare_one, jobs))
    else:
        rows = [prepare_one(job) for job in jobs]
    write_json(run / "worlds.json", rows)
    return rows


def collection_jobs(run, c, horizon):
    jobs = []
    for seed in c["splits"]["train"]["seeds"]:
        n = len(read_bank(str(world_path(run, "train", seed)))["pid"])
        for replicate in range(1, c["replicates"] + 1):
            for start in range(0, n, c["simulation_batch"]):
                jobs.append(
                    (
                        str(run),
                        seed,
                        horizon,
                        replicate,
                        start,
                        min(start + c["simulation_batch"], n),
                    )
                )
    return jobs


def shard_path(job):
    run, seed, h, rep, start, _ = job
    return Path(run) / "data" / f"h{h}" / f"{seed}-r{rep}-{start}.npz"


def collect_one(job):
    run, seed, h, rep, start, stop = job
    path = shard_path(job)
    if not path.exists():
        bank = read_bank(str(world_path(run, "train", seed)))
        idx = np.arange(start, stop)
        env = BatchEnv(bank, idx, h, rep)
        records = {key: [] for key in ("s", "a", "r", "s2", "done")}
        totals = np.zeros(len(idx))
        for k in range(h, -1, -1):
            obs = env.observe()
            u = uniforms(seed, env.pid, env.ordinal, rep, 201, k)
            actions = (u * 3).astype(np.int64)
            after, reward, done, _ = env.step(actions)
            totals += reward
            for key, value in dict(
                s=obs, a=actions, r=reward, s2=after, done=np.full(len(idx), done)
            ).items():
                records[key].append(value)
        if not np.allclose(
            env.opening_revenue + totals, env.revenue, rtol=0, atol=1e-7
        ):
            raise AssertionError("collection revenue mismatch")
        save_npz(
            path,
            **{k: np.stack(v, axis=1) for k, v in records.items()},
            pid=env.pid,
            ordinal=env.ordinal,
            opening=env.opening_revenue,
            final=env.revenue,
            final_rooms=env.otb,
            seed=np.asarray(seed),
            replicate=np.asarray(rep),
            behavior_probability=np.asarray(1 / 3),
        )
    return str(path)


def audit_shard(path, h):
    d = load_npz(path)
    n = len(d["s"])
    if d["s"].shape != (n, h + 1, len(FEATURES)):
        raise AssertionError("incorrect observation shape")
    assert np.isfinite(d["s"]).all() and np.isfinite(d["r"]).all()
    assert np.isin(d["a"], [0, 1, 2]).all()
    assert not d["done"][:, :-1].any() and d["done"][:, -1].all()
    np.testing.assert_array_equal(d["s"][:, 1:], d["s2"][:, :-1])
    np.testing.assert_array_equal(d["s"][0, :, 0], np.arange(h, -1, -1))
    np.testing.assert_allclose(d["r"].sum(1) + d["opening"], d["final"], atol=1e-7)
    np.testing.assert_allclose(
        d["s2"][:, :, -1], np.array([1, 1.2, 0.8])[d["a"]], atol=1e-7
    )
    assert ((d["s2"][:, :, 2] >= 0) & (d["s2"][:, :, 2] <= d["s2"][:, :, 1])).all()
    return n, np.bincount(d["a"].ravel(), minlength=3)


def collect(run, c):
    run = ensure_run(run, c)
    verify_worlds(run, c, ["train"])
    reports = {}
    for h in c["horizons"]:
        jobs = collection_jobs(run, c, h)
        if c["workers"] > 1:
            with ProcessPoolExecutor(max_workers=c["workers"]) as pool:
                for j, _ in enumerate(pool.map(collect_one, jobs)):
                    if j % 100 == 0:
                        print(
                            f"DTA {h}: completed {j + 1}/{len(jobs)} batches",
                            flush=True,
                        )
        else:
            for job in jobs:
                collect_one(job)
        episodes, counts, files = 0, np.zeros(3, dtype=int), []
        for job in jobs:
            path = shard_path(job)
            n, action_counts = audit_shard(path, h)
            episodes += n
            counts += action_counts
            files.append(
                dict(path=str(path.relative_to(run)), sha256=digest(path), episodes=n)
            )
        report = dict(
            episodes=episodes,
            transitions=episodes * (h + 1),
            action_counts=counts.tolist(),
            features=FEATURES,
            files=files,
            passed=True,
        )
        write_json(run / "data" / f"h{h}" / "manifest.json", report)
        reports[str(h)] = {k: v for k, v in report.items() if k != "files"}
    return reports


def verify_worlds(run, c, splits):
    records = json.loads((Path(run) / "worlds.json").read_text())
    expected = {
        (split, seed) for split in splits for seed in c["splits"][split]["seeds"]
    }
    found = set()
    for record in records:
        key = (record["split"], record["seed"])
        if key in expected:
            if key in found or digest(Path(run) / record["path"]) != record["sha256"]:
                raise ValueError("world export changed or duplicated")
            found.add(key)
    if found != expected:
        raise ValueError("prepare all scenario worlds first")
