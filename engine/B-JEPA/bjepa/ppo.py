"""Dynamic-Mask-JEPA — PPO-scheduled mask ratio (Architecture 7.4).

A tiny actor-critic chooses the per-epoch aggregate mask ratio from a discrete
action set.  State s_t = (t/T_max, mean_SSL_loss_{t-1}, grad_norm_{t-1}); reward
= SSL-loss improvement (or proxy linear-probe Dice improvement).  Runs on CPU
(negligible cost, +0 GPU-h) and is fully checkpointed (state in the SSL ckpt).
"""
from __future__ import annotations

from typing import List

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from .config import cfg


class _ActorCritic(nn.Module):
    def __init__(self, state_dim: int, n_actions: int, hidden: int = 64):
        super().__init__()
        self.body = nn.Sequential(nn.Linear(state_dim, hidden), nn.Tanh(),
                                  nn.Linear(hidden, hidden), nn.Tanh())
        self.pi = nn.Linear(hidden, n_actions)
        self.v = nn.Linear(hidden, 1)

    def forward(self, x):
        h = self.body(x)
        return self.pi(h), self.v(h).squeeze(-1)


class PPOMaskScheduler:
    def __init__(self, actions=None, state_dim: int = 3, lr: float = None,
                 gamma: float = 0.95, clip: float = 0.2, update_every: int = 8,
                 update_epochs: int = 4, device: str = "cpu"):
        self.actions = list(actions or cfg.ppo_actions)
        self.device = torch.device(device)
        self.net = _ActorCritic(state_dim, len(self.actions)).to(self.device)
        self.opt = torch.optim.Adam(self.net.parameters(), lr=lr or cfg.ppo_lr)
        self.gamma = gamma
        self.clip = clip
        self.update_every = update_every
        self.update_epochs = update_epochs
        # rollout buffer
        self.buf_s: List[np.ndarray] = []
        self.buf_a: List[int] = []
        self.buf_logp: List[float] = []
        self.buf_v: List[float] = []
        self.buf_r: List[float] = []
        self._pending = None
        self._cur_ratio = self.actions[len(self.actions) // 2]  # start mid
        self.total_updates = 0

    @property
    def current_ratio(self) -> float:
        return float(self._cur_ratio)

    def act(self, state) -> float:
        """Pick a mask ratio for the upcoming epoch given the latest state."""
        s = torch.as_tensor(np.asarray(state, dtype=np.float32), device=self.device)
        with torch.no_grad():
            logits, value = self.net(s.unsqueeze(0))
            dist = torch.distributions.Categorical(logits=logits)
            a = dist.sample()
            logp = dist.log_prob(a)
        a_idx = int(a.item())
        self._pending = (np.asarray(state, dtype=np.float32), a_idx,
                         float(logp.item()), float(value.item()))
        self._cur_ratio = self.actions[a_idx]
        return self._cur_ratio

    def observe(self, reward: float):
        """Record the reward for the action chosen by the last ``act`` call."""
        if self._pending is None:
            return
        s, a, logp, v = self._pending
        self.buf_s.append(s); self.buf_a.append(a)
        self.buf_logp.append(logp); self.buf_v.append(v)
        self.buf_r.append(float(reward))
        self._pending = None
        if len(self.buf_r) >= self.update_every:
            self._update()

    def _update(self):
        s = torch.as_tensor(np.stack(self.buf_s), device=self.device)
        a = torch.as_tensor(self.buf_a, device=self.device, dtype=torch.long)
        old_logp = torch.as_tensor(self.buf_logp, device=self.device)
        r = self.buf_r
        # discounted returns
        ret, acc = [], 0.0
        for x in reversed(r):
            acc = x + self.gamma * acc
            ret.append(acc)
        ret = torch.as_tensor(list(reversed(ret)), device=self.device, dtype=torch.float32)
        v = torch.as_tensor(self.buf_v, device=self.device)
        adv = ret - v
        if adv.numel() > 1:
            adv = (adv - adv.mean()) / (adv.std() + 1e-8)
        for _ in range(self.update_epochs):
            logits, value = self.net(s)
            dist = torch.distributions.Categorical(logits=logits)
            logp = dist.log_prob(a)
            ratio = torch.exp(logp - old_logp)
            s1 = ratio * adv
            s2 = torch.clamp(ratio, 1 - self.clip, 1 + self.clip) * adv
            pi_loss = -torch.min(s1, s2).mean()
            v_loss = F.mse_loss(value, ret)
            ent = dist.entropy().mean()
            loss = pi_loss + 0.5 * v_loss - 0.01 * ent
            self.opt.zero_grad()
            loss.backward()
            self.opt.step()
        self.total_updates += 1
        self.buf_s.clear(); self.buf_a.clear(); self.buf_logp.clear()
        self.buf_v.clear(); self.buf_r.clear()

    # -- checkpointing ----------------------------------------------------- #
    def state_dict(self):
        return {
            "net": self.net.state_dict(),
            "opt": self.opt.state_dict(),
            "buf": (self.buf_s, self.buf_a, self.buf_logp, self.buf_v, self.buf_r),
            "cur_ratio": self._cur_ratio,
            "total_updates": self.total_updates,
        }

    def load_state_dict(self, sd):
        if sd is None:
            return
        self.net.load_state_dict(sd["net"])
        self.opt.load_state_dict(sd["opt"])
        self.buf_s, self.buf_a, self.buf_logp, self.buf_v, self.buf_r = \
            [list(x) for x in sd["buf"]]
        self._cur_ratio = sd.get("cur_ratio", self._cur_ratio)
        self.total_updates = sd.get("total_updates", 0)
