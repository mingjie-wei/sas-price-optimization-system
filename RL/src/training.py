"""Resumable offline fits and online interaction. Validation never enters updates."""

from __future__ import annotations

import json
import os
import tempfile
from pathlib import Path

import numpy as np
import torch

from RL.src.common import digest, ensure_run, load_npz, write_json
from RL.src.data import read_bank, verify_worlds, world_path
from RL.src.environment import FEATURES, BatchEnv
from RL.src.models import Learner, Replay, save_checkpoint


def dataset_arrays(run, h):
    """Compile verified training shards into local disk-backed arrays, away from Drive I/O."""
    manifest_path = Path(run) / "data" / f"h{h}" / "manifest.json"
    manifest = json.loads(manifest_path.read_text())
    identity = digest(manifest_path)
    cache = (
        Path(os.environ.get("OFFLINE_CACHE", tempfile.gettempdir()))
        / f"pricing-{identity[:16]}"
    )
    cache.mkdir(parents=True, exist_ok=True)
    n = manifest["transitions"]
    specs = [
        ("s", (n, len(FEATURES)), "float32"),
        ("a", (n,), "int64"),
        ("r", (n,), "float32"),
        ("s2", (n, len(FEATURES)), "float32"),
        ("done", (n,), "bool"),
    ]
    if not (cache / "complete.json").exists():
        arrays = {
            k: np.lib.format.open_memmap(
                cache / f"{k}.npy", mode="w+", dtype=t, shape=shape
            )
            for k, shape, t in specs
        }
        cursor = 0
        for entry in manifest["files"]:
            path = Path(run) / entry["path"]
            if digest(path) != entry["sha256"]:
                raise ValueError(f"changed training shard: {path}")
            data = load_npz(path)
            count = data["a"].size
            for k, _, _ in specs:
                arrays[k][cursor : cursor + count] = data[k].reshape(
                    (-1, len(FEATURES)) if k in ("s", "s2") else (-1,)
                )
            cursor += count
        if cursor != n:
            raise ValueError("training manifest row count mismatch")
        for array in arrays.values():
            array.flush()
        write_json(cache / "complete.json", {"manifest_sha256": identity, "rows": n})
    return [np.load(cache / f"{k}.npy", mmap_mode="r") for k, _, _ in specs]


def validate_checkpoint(run, c, h, path, method, candidate, seed, budget, device):
    from RL.src.evaluation import evaluate_policy

    output = path.with_suffix(".validation.json")
    if output.exists():
        return
    learner = Learner.load(path, device)
    rows = evaluate_policy(run, c, h, "validation", learner.policy)
    write_json(
        output,
        dict(
            method=method,
            candidate=candidate,
            seed=seed,
            budget=budget,
            checkpoint=str(path.relative_to(run)),
            checkpoint_sha256=digest(path),
            mean_final_revenue=float(np.mean([r["final_net_revenue"] for r in rows])),
            rows=rows,
        ),
    )


def offline_fit(run, c, h, alpha, seed, device):
    candidate = f"alpha-{alpha:g}"
    directory = run / "models" / f"h{h}" / "cql" / candidate / f"seed-{seed}"
    directory.mkdir(parents=True, exist_ok=True)
    arrays = dataset_arrays(run, h)
    learner, rng = Learner(c, seed, alpha, device), np.random.default_rng(seed)
    last = directory / "resume.pt"
    history = []
    if last.exists():
        bundle = torch.load(last, map_location="cpu", weights_only=True)
        learner.restore(bundle)
        rng.bit_generator.state = bundle["sampling_rng"]
        history = bundle["history"]
    for step in range(learner.updates + 1, c["offline_updates"] + 1):
        ix = rng.integers(len(arrays[0]), size=c["batch_size"])
        metrics = learner.update([a[ix] for a in arrays])
        if step % 100 == 0 or step in c["offline_checkpoints"]:
            history.append(dict(step=step, **metrics))
        if step in c["offline_checkpoints"]:
            save_checkpoint(directory / f"step-{step}.pt", learner.state())
        if step % 1000 == 0 or step in c["offline_checkpoints"]:
            state = learner.state() | dict(
                sampling_rng=rng.bit_generator.state, history=history
            )
            save_checkpoint(last, state)
            write_json(directory / "history.json", history)
            if step % 5000 == 0 or step in c["offline_checkpoints"]:
                print(
                    f"CQL DTA {h}, alpha {alpha}, seed {seed}: {step} updates",
                    flush=True,
                )
    # Also completes missing evaluations after a disconnect.
    for step in c["offline_checkpoints"]:
        path = directory / f"step-{step}.pt"
        if not path.exists() and step == learner.updates:
            save_checkpoint(path, learner.state())
        validate_checkpoint(run, c, h, path, "cql", candidate, seed, step, device)
    print(f"CQL DTA {h}, {candidate}, seed {seed}: complete", flush=True)


def online_fit(run, c, h, seed, device):
    directory = run / "models" / f"h{h}" / "dqn" / "default" / f"seed-{seed}"
    directory.mkdir(parents=True, exist_ok=True)
    learner, replay, rng = (
        Learner(c, seed, 0, device),
        Replay(c["replay_capacity"]),
        np.random.default_rng(seed),
    )
    jobs = []
    for world in c["splits"]["train"]["seeds"]:
        n = len(read_bank(str(world_path(run, "train", world)))["pid"])
        for start in range(0, n, c["simulation_batch"]):
            jobs.append((world, start, min(start + c["simulation_batch"], n)))
    total_episodes = sum(stop - start for _, start, stop in jobs) * c["replicates"]
    completed, seen, history = 0, 0, []
    last = directory / "resume.pt"
    if last.exists():
        b = torch.load(last, map_location="cpu", weights_only=True)
        learner.restore(b)
        replay.restore(b["replay"])
        rng.bit_generator.state = b["sampling_rng"]
        completed, seen, history = b["completed_passes"], b["episodes"], b["history"]
    for rep in range(completed + 1, c["replicates"] + 1):
        metrics = []
        for j in rng.permutation(len(jobs)):
            world, start, stop = jobs[j]
            bank = read_bank(str(world_path(run, "train", world)))
            # Same seven exogenous rollouts as the offline log, while actions are adaptive.
            env = BatchEnv(bank, np.arange(start, stop), h, rep)
            obs = env.observe()
            for _ in range(h + 1):
                fraction = min(
                    1.0, seen / max(1, total_episodes * c["epsilon_decay_fraction"])
                )
                eps = c["epsilon_start"] + fraction * (
                    c["epsilon_end"] - c["epsilon_start"]
                )
                actions = learner.policy(obs)
                explore = rng.random(env.n) < eps
                actions[explore] = rng.integers(3, size=explore.sum())
                after, reward, done, _ = env.step(actions)
                replay.add(obs, actions, reward, after, np.full(env.n, done))
                obs = after
                if replay.size >= max(c["batch_size"], c["learning_starts"]):
                    for _ in range(c["updates_per_vector_step"]):
                        metrics.append(
                            learner.update(replay.sample(rng, c["batch_size"]))
                        )
            seen += env.n
            if seen % (100 * c["simulation_batch"]) < env.n:
                print(
                    f"DQN DTA {h}, seed {seed}: {seen}/{total_episodes} episodes",
                    flush=True,
                )
        history.append(
            dict(
                pass_number=rep,
                episodes=seen,
                updates=learner.updates,
                loss=float(np.mean([m["loss"] for m in metrics])) if metrics else 0.0,
            )
        )
        if rep in c["online_checkpoint_passes"]:
            save_checkpoint(directory / f"pass-{rep}.pt", learner.state())
        save_checkpoint(
            last,
            learner.state()
            | dict(
                replay=replay.state(),
                sampling_rng=rng.bit_generator.state,
                completed_passes=rep,
                episodes=seen,
                history=history,
            ),
        )
        write_json(directory / "history.json", history)
        print(f"DQN DTA {h}, seed {seed}: {seen}/{total_episodes} episodes", flush=True)
    for rep in c["online_checkpoint_passes"]:
        path = directory / f"pass-{rep}.pt"
        validate_checkpoint(run, c, h, path, "dqn", "default", seed, rep, device)


def train(run, c, method, device="cuda"):
    run = ensure_run(run, c)
    verify_worlds(run, c, ["train", "validation"])
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    for h in c["horizons"]:
        for seed in c["training_seeds"]:
            if method == "cql":
                for alpha in c["cql_alphas"]:
                    offline_fit(run, c, h, alpha, seed, device)
            elif method == "dqn":
                online_fit(run, c, h, seed, device)
            else:
                raise ValueError(method)
