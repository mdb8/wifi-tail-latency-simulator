"""Discounted UCB bandit with a Lagrangian fairness constraint (schemes S3, S4).

Arms: the 7 CW exponents b = 0..6 (CW = 15 ... 1023), as in drlCW.

Lagrangian value of a play:  base - lambda * max(0, 0.5 - bo_ratio)
Past plays are re-scored with the CURRENT lambda at every decision, so a
rising penalty applies to the whole history immediately.

Dual update after each play (asymmetric):
    lambda <- clip(lambda + eta * clip(0.5 - bo_ratio, -dual_down, 0.5), 0, lam_max)
A small dual_down means polite intervals lower lambda only slowly, so an
agent cannot "bank" politeness from a few large-CW intervals and spend it on
aggressive ones. With a symmetric step the average constraint was met while
legacy stations were still harmed.

Default hyperparameters (c = 0.1, gamma = 0.98, eta = 5, dual_down = 0.02)
were chosen on held-out seeds 101-104, not on the test seeds 1-10.

Discounting (gamma) instead of a hard sliding window lets the agent track
load changes without being forced to replay every arm, which matters for
tail latency: each forced play of CW = 1023 costs many milliseconds of delay.

With constrained=False, lambda stays 0 (scheme S3). No neural network, no
training phase, no information exchanged with other stations.
"""
import math

import numpy as np

N_ARMS = 7


class ConstrainedUCB:
    def __init__(self, constrained: bool = True, gamma: float = 0.98, c: float = 0.1,
                 eta: float = 5.0, lam_max: float = 50.0, target: float = 0.5,
                 dual_down: float = 0.02, seed: int = 0):
        self.constrained = constrained
        self.gamma = gamma
        self.c = c
        self.eta = eta
        self.lam_max = lam_max
        self.target = target
        self.dual_down = dual_down
        self.lam = 0.0
        self.n = np.zeros(N_ARMS)       # discounted play counts
        self.s_base = np.zeros(N_ARMS)  # discounted sum of base rewards
        self.s_viol = np.zeros(N_ARMS)  # discounted sum of violations
        self.rng = np.random.default_rng(seed)
        self.lam_log = []

    def act(self, obs=None) -> int:
        unplayed = np.flatnonzero(self.n == 0)
        if unplayed.size:                       # play every arm once at the start
            return int(self.rng.choice(unplayed))
        value = (self.s_base - self.lam * self.s_viol) / self.n
        bonus = self.c * np.sqrt(math.log(max(self.n.sum(), 2.0)) / self.n)
        return int(np.argmax(value + bonus))

    def update(self, arm: int, base: float, bo_ratio: float) -> float:
        viol = max(0.0, self.target - bo_ratio)
        self.n *= self.gamma
        self.s_base *= self.gamma
        self.s_viol *= self.gamma
        self.n[arm] += 1.0
        self.s_base[arm] += base
        self.s_viol[arm] += viol
        if self.constrained:
            step = float(np.clip(self.target - bo_ratio, -self.dual_down, 0.5))
            self.lam = float(np.clip(self.lam + self.eta * step, 0.0, self.lam_max))
        self.lam_log.append(self.lam)
        return base - self.lam * viol

    def n_params(self) -> int:
        return 3 * N_ARMS + 1    # discounted count, base sum, violation sum per arm + lambda
