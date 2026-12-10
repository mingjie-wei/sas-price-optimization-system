"""Discrete CQL and online Double DQN share one value-network implementation."""

from __future__ import annotations

import copy
import os
from pathlib import Path

import numpy as np
import torch
from torch import nn

from RL.src.environment import FEATURES

# Fixed unit changes, identical for both learners; no fitted validation/test statistics.
INPUT_SCALE = np.array(
    [90, 650, 650, 1000, 1000] + [650] * 14 + [1] * 7, dtype=np.float32
)


def double_target(reward, done, online_next, target_next, gamma=1.0):
    action = online_next.argmax(1, keepdim=True)
    return reward + gamma * (~done).float() * target_next.gather(1, action).squeeze(1)


def cql_penalty(q, action):
    return (torch.logsumexp(q, dim=1) - q.gather(1, action[:, None]).squeeze(1)).mean()


def save_checkpoint(path, payload):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    torch.save(payload, tmp)
    os.replace(tmp, path)


class Learner:
    def __init__(self, c, seed, alpha=0.0, device="cpu"):
        torch.manual_seed(seed)
        if device == "cuda" and not torch.cuda.is_available():
            raise RuntimeError(
                "Choose a GPU runtime in Colab, or request --device cpu."
            )
        self.device, self.c, self.alpha = device, c, float(alpha)
        h = c["hidden"]
        self.q = nn.Sequential(
            nn.Linear(len(FEATURES), h),
            nn.ReLU(),
            nn.Linear(h, h),
            nn.ReLU(),
            nn.Linear(h, 3),
        ).to(device)
        self.target = copy.deepcopy(self.q).requires_grad_(False)
        self.optimizer = torch.optim.Adam(self.q.parameters(), lr=c["learning_rate"])
        self.scale = torch.tensor(INPUT_SCALE, device=device)
        self.updates = 0

    def x(self, s):
        return torch.as_tensor(s, dtype=torch.float32, device=self.device) / self.scale

    @torch.inference_mode()
    def policy(self, s):
        # argmax chooses index 0 (ordinary price) on exact ties.
        return self.q(self.x(s)).argmax(1).cpu().numpy()

    def update(self, batch):
        s, a, r, s2, done = batch
        a = torch.as_tensor(a, dtype=torch.int64, device=self.device)
        r = (
            torch.as_tensor(r, dtype=torch.float32, device=self.device)
            / self.c["reward_scale"]
        )
        done = torch.as_tensor(done, dtype=torch.bool, device=self.device)
        x2 = self.x(s2)
        with torch.no_grad():
            y = double_target(r, done, self.q(x2), self.target(x2), self.c["gamma"])
        q = self.q(self.x(s))
        td = 0.5 * (q.gather(1, a[:, None]).squeeze(1) - y).square().mean()
        penalty = cql_penalty(q, a)
        loss = td + self.alpha * penalty
        if not torch.isfinite(loss):
            raise FloatingPointError("nonfinite loss")
        self.optimizer.zero_grad(set_to_none=True)
        loss.backward()
        nn.utils.clip_grad_norm_(self.q.parameters(), 10, error_if_nonfinite=True)
        self.optimizer.step()
        with torch.no_grad():
            for target, online in zip(
                self.target.parameters(), self.q.parameters(), strict=True
            ):
                target.lerp_(online, self.c["target_tau"])
        self.updates += 1
        return dict(loss=loss.item(), td_loss=td.item(), cql_penalty=penalty.item())

    def state(self):
        return dict(
            q=self.q.state_dict(),
            target=self.target.state_dict(),
            optimizer=self.optimizer.state_dict(),
            updates=self.updates,
            alpha=self.alpha,
            config=self.c,
            features=FEATURES,
            input_scale=INPUT_SCALE.tolist(),
            torch_rng=torch.get_rng_state(),
            cuda_rng=torch.cuda.get_rng_state_all()
            if torch.cuda.is_available()
            else [],
        )

    def restore(self, state):
        if (
            state["features"] != FEATURES
            or state["input_scale"] != INPUT_SCALE.tolist()
        ):
            raise ValueError("checkpoint schema mismatch")
        self.q.load_state_dict(state["q"])
        self.target.load_state_dict(state["target"])
        self.optimizer.load_state_dict(state["optimizer"])
        self.updates = state["updates"]
        torch.set_rng_state(state["torch_rng"].cpu())
        if state["cuda_rng"] and torch.cuda.is_available():
            torch.cuda.set_rng_state_all([x.cpu() for x in state["cuda_rng"]])

    @classmethod
    def load(cls, path, device="cpu"):
        bundle = torch.load(path, map_location="cpu", weights_only=True)
        m = cls(bundle["config"], 0, bundle["alpha"], device)
        m.restore(bundle)
        m.q.eval()
        return m


class Replay:
    def __init__(self, capacity):
        self.capacity, self.size, self.cursor = capacity, 0, 0
        d = len(FEATURES)
        self.arrays = [
            np.empty((capacity, d), np.float32),
            np.empty(capacity, np.int64),
            np.empty(capacity, np.float32),
            np.empty((capacity, d), np.float32),
            np.empty(capacity, bool),
        ]

    def add(self, *values):
        n = len(values[0])
        if n > self.capacity:
            values = [v[-self.capacity :] for v in values]
            n = self.capacity
        ix = (np.arange(n) + self.cursor) % self.capacity
        for array, value in zip(self.arrays, values, strict=True):
            array[ix] = value
        self.cursor = (self.cursor + n) % self.capacity
        self.size = min(self.capacity, self.size + n)

    def sample(self, rng, n):
        ix = rng.integers(self.size, size=n)
        return [x[ix] for x in self.arrays]

    def state(self):
        return dict(
            size=self.size,
            cursor=self.cursor,
            arrays=[torch.from_numpy(x[: self.size].copy()) for x in self.arrays],
        )

    def restore(self, state):
        self.size, self.cursor = state["size"], state["cursor"]
        for dst, src in zip(self.arrays, state["arrays"], strict=True):
            dst[: self.size] = src.numpy()
