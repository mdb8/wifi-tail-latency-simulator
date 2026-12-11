"""Double DQN for contention-window selection (drlCW-style baseline).

Differences from drlCW (state them in the paper):
* The LSTM is replaced by an MLP over a stacked history of the last 10
  observations (same information, simpler model).
* One network is shared by all learning stations (parameter sharing, as in
  FC-MAPPO); each station still acts only on its own observations.
* Replay memory is larger than drlCW's 500 because experiences from several
  stations are pooled.
Other hyperparameters follow drlCW Table I: gamma 0.9, lr 5e-4, batch 32,
epsilon 1 -> 0.01 with decay 0.99 per step, soft update tau 0.004.
"""
import random
from collections import deque

import numpy as np
import torch
import torch.nn as nn

N_ACTIONS = 7


class QNet(nn.Module):
    def __init__(self, obs_dim: int, hidden: int = 64):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(obs_dim, hidden), nn.ReLU(),
            nn.Linear(hidden, hidden), nn.ReLU(),
            nn.Linear(hidden, N_ACTIONS),
        )

    def forward(self, x):
        return self.net(x)


class DoubleDQN:
    def __init__(self, obs_dim: int, gamma=0.9, lr=5e-4, batch=32, memory=5000,
                 eps_start=1.0, eps_end=0.01, eps_decay=0.99, tau=0.004,
                 constrained=False, eta=5.0, lam_max=50.0, target=0.5, dual_down=0.02, seed=0):
        torch.manual_seed(seed)
        random.seed(seed)
        self.q = QNet(obs_dim)
        self.q_target = QNet(obs_dim)
        self.q_target.load_state_dict(self.q.state_dict())
        self.opt = torch.optim.Adam(self.q.parameters(), lr=lr)
        self.gamma, self.batch, self.tau = gamma, batch, tau
        self.mem = deque(maxlen=memory)
        self.eps, self.eps_end, self.eps_decay = eps_start, eps_end, eps_decay
        self.constrained = constrained
        self.eta, self.lam_max, self.target, self.dual_down = eta, lam_max, target, dual_down
        self.lam = 0.0
        self.training = True
        self.obs_dim = obs_dim

    # ----------------------------------------------------------------- acting
    def act(self, obs) -> int:
        if self.training and random.random() < self.eps:
            return random.randrange(N_ACTIONS)
        with torch.no_grad():
            q = self.q(torch.as_tensor(obs, dtype=torch.float32).unsqueeze(0))
        return int(q.argmax(1).item())

    def reward(self, base: float, bo_ratio: float) -> float:
        return base - self.lam * max(0.0, self.target - bo_ratio)

    def dual_update(self, mean_bo_ratio: float) -> None:
        """One shared lambda for all stations, updated once per env step, with the
        same asymmetric step as the bandit (see agents/bandit.py)."""
        if self.constrained:
            step = float(np.clip(self.target - mean_bo_ratio, -self.dual_down, 0.5))
            self.lam = float(np.clip(self.lam + self.eta * step, 0.0, self.lam_max))

    # --------------------------------------------------------------- learning
    def remember(self, s, a, r, s2):
        self.mem.append((s, a, r, s2))

    def end_step(self):
        """Call once per environment step: decay epsilon."""
        self.eps = max(self.eps_end, self.eps * self.eps_decay)

    def learn(self):
        if len(self.mem) < self.batch:
            return None
        batch = random.sample(self.mem, self.batch)
        s, a, r, s2 = zip(*batch)
        s = torch.as_tensor(np.stack(s), dtype=torch.float32)
        s2 = torch.as_tensor(np.stack(s2), dtype=torch.float32)
        a = torch.as_tensor(a, dtype=torch.int64).unsqueeze(1)
        r = torch.as_tensor(r, dtype=torch.float32)
        q = self.q(s).gather(1, a).squeeze(1)
        with torch.no_grad():
            a2 = self.q(s2).argmax(1, keepdim=True)            # policy net picks
            q2 = self.q_target(s2).gather(1, a2).squeeze(1)    # target net evaluates
            y = r + self.gamma * q2
        loss = nn.functional.mse_loss(q, y)
        self.opt.zero_grad()
        loss.backward()
        self.opt.step()
        with torch.no_grad():
            for p, pt in zip(self.q.parameters(), self.q_target.parameters()):
                pt.mul_(1 - self.tau).add_(self.tau * p)
        return float(loss.item())

    # -------------------------------------------------------------- save/load
    def save(self, path):
        torch.save({"q": self.q.state_dict(), "obs_dim": self.obs_dim,
                    "lam": self.lam, "constrained": self.constrained}, path)

    @classmethod
    def load(cls, path):
        ck = torch.load(path, map_location="cpu", weights_only=False)
        agent = cls(ck["obs_dim"], constrained=ck["constrained"])
        agent.q.load_state_dict(ck["q"])
        agent.lam = ck["lam"]
        agent.training = False
        return agent

    def n_params(self) -> int:
        return sum(p.numel() for p in self.q.parameters())
