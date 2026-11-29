"""The gradient half: a shared Double-DQN critic and CEM-RL actor improvement.

CEM-RL (Pourchot & Sigaud, 2019) samples actors from a CEM distribution and
lets half of them take policy-gradient steps against a shared critic before
they are evaluated.  The original uses TD3 on continuous actions; our actions
are discrete *options* (which order, which aisle), so:

* the critic is a Double DQN over option features, trained on the semi-Markov
  transitions every robot in every rollout produces;
* an actor is improved by raising the critic's expected value of its own
  softmax choice,  ``L = -E_s [ sum_a pi(a|s) A(s,a) ]``.

Every network is a function of a flat parameter vector with the same layout as
``policy.NetSpec``, so genomes move between NumPy rollouts and torch freely and
a whole batch of actors is improved in one vectorised pass.
"""

from __future__ import annotations

import numpy as np
import torch

from .policy import NetSpec
from .sim import FEATURES, ROUTE_FEATURES


def forward(theta: torch.Tensor, feats: torch.Tensor, head: torch.Tensor, spec: NetSpec) -> torch.Tensor:
    """Scores for options.  theta [D] -> [N, K];  theta [B, D] -> [B, N, K]."""
    batched = theta.dim() == 2
    outs, offset = [], 0
    for n_in, hidden in ((FEATURES, spec.task_hidden), (ROUTE_FEATURES, spec.route_hidden)):
        w1 = theta[..., offset:offset + n_in * hidden]
        offset += n_in * hidden
        b1 = theta[..., offset:offset + hidden]
        offset += hidden
        w2 = theta[..., offset:offset + hidden]
        offset += hidden
        b2 = theta[..., offset]
        offset += 1
        x = feats[..., :n_in]
        if batched:
            w1 = w1.reshape(-1, n_in, hidden)
            h = torch.tanh(torch.einsum("nkf,bfh->bnkh", x, w1) + b1[:, None, None, :])
            outs.append((h * w2[:, None, None, :]).sum(-1) + b2[:, None, None])
        else:
            h = torch.tanh(x @ w1.reshape(n_in, hidden) + b1)
            outs.append(h @ w2 + b2)
    is_task = (head == 0)[:, None]
    return torch.where(is_task, outs[0], outs[1])


class ReplayBuffer:
    def __init__(self, capacity: int, k_options: int) -> None:
        self.capacity, self.size, self.cursor = capacity, 0, 0
        shape = (capacity, k_options, FEATURES)
        self.data = dict(
            head=np.zeros(capacity, np.int8), feats=np.zeros(shape, np.float32),
            mask=np.zeros((capacity, k_options), bool), action=np.zeros(capacity, np.int64),
            reward=np.zeros(capacity, np.float32), disc=np.zeros(capacity, np.float32),
            next_head=np.zeros(capacity, np.int8), next_feats=np.zeros(shape, np.float32),
            next_mask=np.zeros((capacity, k_options), bool), done=np.zeros(capacity, np.float32),
        )

    def add(self, batch: dict) -> None:
        n = len(batch["head"])
        if n >= self.capacity:
            batch = {k: v[-self.capacity:] for k, v in batch.items()}
            n = self.capacity
        idx = (self.cursor + np.arange(n)) % self.capacity
        for key, store in self.data.items():
            store[idx] = batch[key]
        self.cursor = (self.cursor + n) % self.capacity
        self.size = min(self.capacity, self.size + n)

    def sample(self, n: int, rng: np.random.Generator) -> dict:
        idx = rng.integers(0, self.size, size=n)
        return {k: torch.from_numpy(v[idx]) for k, v in self.data.items()}


class Learner:
    def __init__(self, k_options: int, critic_spec: NetSpec, capacity: int = 120_000, lr: float = 1e-3,
                 tau: float = 0.01, seed: int = 0, threads: int = 4) -> None:
        torch.set_num_threads(threads)
        torch.manual_seed(seed)
        self.rng = np.random.default_rng([seed, 2718])
        self.spec = critic_spec
        init = self.rng.normal(size=critic_spec.size) * critic_spec.init_scale() * 0.5
        self.theta = torch.tensor(init, dtype=torch.float32, requires_grad=True)
        self.target = self.theta.detach().clone()
        self.opt = torch.optim.Adam([self.theta], lr=lr)
        self.tau = tau
        self.buffer = ReplayBuffer(capacity, k_options)

    def critic_genome(self) -> np.ndarray:
        return self.theta.detach().numpy().astype(np.float64)

    def train_critic(self, updates: int, batch_size: int = 256) -> float:
        if self.buffer.size < batch_size:
            return float("nan")
        total = 0.0
        for _ in range(updates):
            b = self.buffer.sample(batch_size, self.rng)
            head, next_head = b["head"].long(), b["next_head"].long()
            q = forward(self.theta, b["feats"], head, self.spec).gather(1, b["action"][:, None]).squeeze(1)
            with torch.no_grad():
                online = forward(self.theta, b["next_feats"], next_head, self.spec).masked_fill(~b["next_mask"], -1e9)
                best = online.argmax(dim=1, keepdim=True)
                q_next = forward(self.target, b["next_feats"], next_head, self.spec).gather(1, best).squeeze(1)
                target = b["reward"] + b["disc"] * (1.0 - b["done"]) * q_next
            loss = torch.nn.functional.smooth_l1_loss(q, target)
            self.opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_([self.theta], 10.0)
            self.opt.step()
            with torch.no_grad():
                self.target.mul_(1.0 - self.tau).add_(self.tau * self.theta)
            total += float(loss.detach())
        return total / updates

    def improve_actors(self, genomes: np.ndarray, actor_spec: NetSpec, steps: int = 15, lr: float = 3e-3,
                       batch_size: int = 256) -> np.ndarray:
        """Policy-gradient steps for a batch of actor genomes [B, D] against the critic."""
        if self.buffer.size < batch_size or steps <= 0:
            return genomes
        theta = torch.tensor(genomes, dtype=torch.float32, requires_grad=True)
        opt = torch.optim.Adam([theta], lr=lr)
        for _ in range(steps):
            b = self.buffer.sample(batch_size, self.rng)
            head, mask = b["head"].long(), b["mask"]
            with torch.no_grad():
                q = forward(self.theta, b["feats"], head, self.spec)
                count = mask.sum(dim=1, keepdim=True).clamp(min=1)
                adv = (q - (q * mask).sum(dim=1, keepdim=True) / count) * mask
                adv = adv / (adv.pow(2).sum() / mask.sum()).sqrt().clamp(min=1e-6)
            scores = forward(theta, b["feats"], head, actor_spec).masked_fill(~mask, -1e9)
            loss = -(torch.softmax(scores, dim=-1) * adv).sum(-1).mean(-1).sum()
            opt.zero_grad()
            loss.backward()
            opt.step()
        return theta.detach().numpy().astype(np.float64)
