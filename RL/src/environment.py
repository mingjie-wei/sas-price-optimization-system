"""Batched daily pricing, with policy-independent random draws and accepted-only refunds."""

from __future__ import annotations

import numpy as np
from deeppace_sim.config import GeneratorConstants
from deeppace_sim.price import own_response
from scipy.special import betaincinv
from scipy.stats import nbinom, poisson

ACTIONS = np.array([1.0, 1.2, 0.8])
FEATURES = ["dta", "capacity", "on_books", "anchor", "competitor"] + [
    f"{name}_{lag}"
    for name in ("bookings", "cancellations", "multiplier")
    for lag in range(7, 0, -1)
]
CONSTANTS = GeneratorConstants(elasticity_enabled=True)
RANDOM_VERSION = "splitmix64-quantile-v1"


def uniforms(seed, pid, ordinal, replicate, purpose, k, slots=0):
    """Counter-based uniforms. Keys use a local namespace, never DeepPace's streams.

    Each booking slot has an independent counter; there is no slot cap or reuse.
    Identical keys give identical draws regardless of batching or chosen actions.
    """
    with np.errstate(over="ignore"):
        x = np.asarray(pid, dtype=np.uint64) * np.uint64(0x9E3779B97F4A7C15)
        x = x ^ (np.asarray(ordinal, dtype=np.uint64) * np.uint64(0xBF58476D1CE4E5B9))
        for value in (seed, replicate, purpose, k):
            x = mix(x ^ np.uint64(value))
        if np.ndim(slots):
            x = mix(
                x[:, None]
                ^ (
                    np.asarray(slots, dtype=np.uint64)[None, :]
                    * np.uint64(0x94D049BB133111EB)
                )
            )
        else:
            x = mix(x ^ np.uint64(slots))
        return np.clip(
            ((x >> np.uint64(11)).astype(np.float64) + 0.5) / 2**53,
            np.finfo(float).eps,
            np.nextafter(1.0, 0.0),
        )


def mix(x):
    x = x + np.uint64(0x9E3779B97F4A7C15)
    x = (x ^ (x >> np.uint64(30))) * np.uint64(0xBF58476D1CE4E5B9)
    x = (x ^ (x >> np.uint64(27))) * np.uint64(0x94D049BB133111EB)
    return x ^ (x >> np.uint64(31))


class BatchEnv:
    """Every row is an independent hotel/stay date, at the same DTA."""

    def __init__(self, bank, indices, horizon, replicate=0, warmup=False):
        self.bank, self.indices = bank, np.asarray(indices, dtype=int)
        self.horizon, self.replicate = int(horizon), int(replicate)
        self.seed = int(bank["seed"])
        self.pid, self.ordinal = (
            bank["pid"][self.indices],
            bank["ordinal"][self.indices],
        )
        self.cap = bank["capacity"][self.indices].astype(np.int64)
        self.n = len(self.indices)
        self.k = 365 if warmup else horizon
        self.done = False
        if warmup:
            self.otb = np.zeros(self.n, dtype=np.int64)
            self.revenue = np.zeros(self.n)
            self.pending = np.zeros((self.n, 366), dtype=np.int64)
            self.refunds = np.zeros((self.n, 366))
            self.history = np.zeros((self.n, 3, 7))
            self.history[:, 2] = 1
        else:
            for attr, suffix in [
                ("otb", "otb"),
                ("revenue", "revenue"),
                ("pending", "pending"),
                ("refunds", "refunds"),
                ("history", "history"),
            ]:
                setattr(self, attr, bank[f"h{horizon}_{suffix}"][self.indices].copy())
        self.opening_revenue = self.revenue.copy()
        self.opening_otb = self.otb.copy()
        self.accepted = np.zeros(self.n, dtype=np.int64)
        self.cancelled = np.zeros(self.n, dtype=np.int64)
        self.turned = np.zeros(self.n, dtype=np.int64)

    def observe(self):
        k = max(self.k, 0)
        return np.column_stack(
            [
                np.full(self.n, k),
                self.cap,
                self.otb,
                self.bank["anchor"][self.indices, k],
                self.bank["competitor"][self.indices, k],
                self.history.reshape(self.n, -1),
            ]
        ).astype(np.float32)

    def snapshot(self):
        return dict(
            otb=self.otb.copy(),
            revenue=self.revenue.copy(),
            pending=self.pending[:, : self.k + 1].copy(),
            refunds=self.refunds[:, : self.k + 1].copy(),
            history=self.history.copy(),
        )

    def step(self, actions):
        if self.done:
            raise RuntimeError("episode already ended")
        actions = np.asarray(actions)
        if (
            actions.shape != (self.n,)
            or actions.dtype.kind not in "iu"
            or np.any((actions < 0) | (actions > 2))
        ):
            raise ValueError("one integer action 0, 1, or 2 is required per scenario")
        k, i, c = self.k, self.indices, CONSTANTS
        anchor = self.bank["anchor"][i, k]
        price = anchor * ACTIONS[actions]
        mean = (
            self.bank["nu"][i, k]
            * self.bank["m_comp"][i, k]
            * own_response(
                price, anchor, self.bank["threshold"][i, k], c.purchase_shape
            )
        )
        u = uniforms(self.seed, self.pid, self.ordinal, self.replicate, 101, k)
        want = np.zeros(self.n, dtype=np.int64)
        live = mean > 0
        if c.increment_dispersion <= 1:
            want[live] = poisson.ppf(u[live], mean[live]).astype(np.int64)
        else:
            want[live] = nbinom.ppf(
                u[live],
                mean[live] / (c.increment_dispersion - 1),
                1 / c.increment_dispersion,
            ).astype(np.int64)
        take = np.minimum(want, self.cap - self.otb)
        self.otb += take
        if take.max(initial=0):
            slots = np.arange(take.max())
            uc = uniforms(
                self.seed, self.pid, self.ordinal, self.replicate, 102, k, slots
            )
            p = np.minimum(
                (c.cancel_base + c.cancel_amp * (1 - np.exp(-k / c.cancel_tau)))
                * (1 + c.cancel_group_extra * self.bank["group_weight"][i]),
                c.cancel_cap,
            )
            rr, jj = np.nonzero((slots[None, :] < take[:, None]) & (uc < p[:, None]))
            if len(rr):
                ut = uniforms(
                    self.seed, self.pid, self.ordinal, self.replicate, 103, k, slots
                )
                landing = np.floor(
                    k * betaincinv(*c.cancel_timing_beta, ut[rr, jj])
                ).astype(int)
                np.add.at(self.pending, (rr, landing), 1)
                np.add.at(self.refunds, (rr, landing), price[rr])
        leave, refund = self.pending[:, k].copy(), self.refunds[:, k].copy()
        self.otb -= leave
        reward = take * price - refund
        self.revenue += reward
        self.accepted += take
        self.cancelled += leave
        self.turned += want - take
        self.history = np.roll(self.history, -1, axis=2)
        self.history[:, :, -1] = np.column_stack([take, leave, ACTIONS[actions]])
        if np.any((self.otb < 0) | (self.otb > self.cap)):
            raise AssertionError("inventory outside capacity")
        self.k -= 1
        self.done = self.k < 0
        info = dict(
            dta=k,
            price=price,
            requested=want,
            accepted=take,
            cancelled=leave,
            refund=refund,
            net_revenue=self.revenue.copy(),
        )
        return self.observe(), reward, self.done, info
