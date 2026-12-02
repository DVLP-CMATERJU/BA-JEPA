"""Dynamic masking: a small PPO actor-critic picks the per-epoch mask ratio.

State (t/T, tanh(previous loss), tanh(previous gradient norm)); reward = the
drop in mean SSL loss. Used for the 22M student only; the FM adapter follows
the cosine schedule.
"""
from __future__ import annotations

from typing import List, Optional, Sequence

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from ..config import cfg


class _ActorCritic(nn.Module):
    def __init__(self, state_dim: int, n_actions: int, hidden: int = 64) -> None:
        super().__init__()
        self.body = nn.Sequential(nn.Linear(state_dim, hidden), nn.Tanh(),
                                  nn.Linear(hidden, hidden), nn.Tanh())
        self.pi = nn.Linear(hidden, n_actions)
        self.v = nn.Linear(hidden, 1)

    def forward(self, x: torch.Tensor):
        h = self.body(x)
        return self.pi(h), self.v(h).squeeze(-1)


class PPOMaskScheduler:
    def __init__(self, actions: Optional[Sequence[float]] = None, state_dim: int = 3,
                 lr: Optional[float] = None, gamma: float = 0.95, clip: float = 0.2,
                 update_every: int = 8, update_epochs: int = 4) -> None:
        self.actions = list(actions or cfg.ppo_actions)
        self.net = _ActorCritic(state_dim, len(self.actions))
        self.opt = torch.optim.Adam(self.net.parameters(), lr=lr or cfg.ppo_lr)
        self.gamma, self.clip = gamma, clip
        self.update_every, self.update_epochs = update_every, update_epochs
        self.buf_s: List[np.ndarray] = []
        self.buf_a: List[int] = []
        self.buf_logp: List[float] = []
        self.buf_v: List[float] = []
        self.buf_r: List[float] = []
        self._pending = None
        self.total_updates = 0

    def act(self, state) -> float:
        s = torch.as_tensor(np.asarray(state, np.float32))
        with torch.no_grad():
            logits, value = self.net(s.unsqueeze(0))
            dist = torch.distributions.Categorical(logits=logits)
            a = dist.sample()
        self._pending = (np.asarray(state, np.float32), int(a.item()),
                         float(dist.log_prob(a).item()), float(value.item()))
        return float(self.actions[int(a.item())])

    def observe(self, reward: float) -> None:
        if self._pending is None:
            return
        s, a, logp, v = self._pending
        self.buf_s.append(s)
        self.buf_a.append(a)
        self.buf_logp.append(logp)
        self.buf_v.append(v)
        self.buf_r.append(float(reward))
        self._pending = None
        if len(self.buf_r) >= self.update_every:
            self._update()

    def _update(self) -> None:
        s = torch.as_tensor(np.stack(self.buf_s))
        a = torch.as_tensor(self.buf_a, dtype=torch.long)
        old_logp = torch.as_tensor(self.buf_logp)
        ret, acc = [], 0.0
        for r in reversed(self.buf_r):
            acc = r + self.gamma * acc
            ret.append(acc)
        ret = torch.as_tensor(list(reversed(ret)), dtype=torch.float32)
        adv = ret - torch.as_tensor(self.buf_v)
        if adv.numel() > 1:
            adv = (adv - adv.mean()) / (adv.std() + 1e-8)
        for _ in range(self.update_epochs):
            logits, value = self.net(s)
            dist = torch.distributions.Categorical(logits=logits)
            ratio = torch.exp(dist.log_prob(a) - old_logp)
            pi_loss = -torch.min(ratio * adv,
                                 torch.clamp(ratio, 1 - self.clip, 1 + self.clip) * adv).mean()
            loss = pi_loss + 0.5 * F.mse_loss(value, ret) - 0.01 * dist.entropy().mean()
            self.opt.zero_grad()
            loss.backward()
            self.opt.step()
        self.total_updates += 1
        for buf in (self.buf_s, self.buf_a, self.buf_logp, self.buf_v, self.buf_r):
            buf.clear()

    def state_dict(self) -> dict:
        return {"net": self.net.state_dict(), "opt": self.opt.state_dict(),
                "buf": (self.buf_s, self.buf_a, self.buf_logp, self.buf_v, self.buf_r),
                "total_updates": self.total_updates}

    def load_state_dict(self, sd: Optional[dict]) -> None:
        if not sd:
            return
        self.net.load_state_dict(sd["net"])
        self.opt.load_state_dict(sd["opt"])
        self.buf_s, self.buf_a, self.buf_logp, self.buf_v, self.buf_r = \
            [list(x) for x in sd["buf"]]
        self.total_updates = sd.get("total_updates", 0)
