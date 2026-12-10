"""Small tables and figures for the five stage notebooks."""

import json
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd


def validation_table(run, method):
    records = []
    for path in (Path(run) / "models").glob(f"h*/{method}/*/seed-*/*.validation.json"):
        row = json.loads(path.read_text())
        horizon = int(path.relative_to(Path(run) / "models").parts[0][1:])
        records.append(
            dict(
                horizon=horizon,
                candidate=row["candidate"],
                seed=row["seed"],
                budget=row["budget"],
                mean_revenue=row["mean_final_revenue"],
            )
        )
    return (
        pd.DataFrame(records)
        .groupby(["horizon", "candidate", "budget"])
        .agg(
            mean_validation_revenue=("mean_revenue", "mean"),
            training_seed_std=("mean_revenue", "std"),
            seeds=("seed", "nunique"),
        )
        .reset_index()
    )


def training_plot(run, method):
    records = []
    for path in (Path(run) / "models").glob(f"h*/{method}/*/seed-*/history.json"):
        data = pd.DataFrame(json.loads(path.read_text()))
        if data.empty:
            continue
        h, _, candidate, seed, _ = path.relative_to(Path(run) / "models").parts
        data["horizon"], data["candidate"] = int(h[1:]), candidate
        data["budget"] = data["step"] if method == "cql" else data["episodes"]
        records.append(data)
    frame = pd.concat(records)
    horizons = sorted(frame.horizon.unique())
    fig, axes = plt.subplots(
        1, len(horizons), figsize=(4 * len(horizons), 3.3), squeeze=False
    )
    for ax, horizon in zip(axes[0], horizons, strict=True):
        for candidate, group in frame[frame.horizon == horizon].groupby("candidate"):
            means = group.groupby("budget").loss.mean()
            ax.plot(means.index, means, label=candidate)
        ax.set(
            title=f"DTA {horizon}",
            ylabel="Mean fitting loss",
            xlabel="Gradient updates" if method == "cql" else "Training episodes",
        )
        ax.legend(fontsize=8)
    fig.tight_layout()
    return fig


def evaluation_plots(run):
    run = Path(run)
    frame = pd.read_csv(run / "evaluation/summary.csv")
    fig, axes = plt.subplots(1, 2, figsize=(11, 3.8))
    for policy in ("cql", "dqn", "occupancy_rule", "always_high", "always_low"):
        rows = frame[frame.policy == policy].sort_values("horizon")
        axes[0].plot(rows.horizon, rows.revenue_lift_pct, marker="o", label=policy)
        axes[1].plot(rows.horizon, rows.mean_occupancy, marker="o", label=policy)
    axes[0].axhline(0, color="black", linewidth=0.7)
    axes[0].set(ylabel="Final net revenue lift (%)", xlabel="Starting DTA")
    axes[1].set(ylabel="Final occupancy", xlabel="Starting DTA")
    axes[0].legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(run / "evaluation/comparison.png", dpi=150)
    return fig
