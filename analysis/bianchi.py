"""Bianchi's analytical model of saturated 802.11 DCF, with a retry limit.

For n saturated stations, each attempts in a generic slot with probability
tau, and an attempt collides with probability p = 1 - (1 - tau)^(n - 1).
tau follows from a renewal argument over backoff stages j = 0..R:

    tau = sum_j p^j  /  sum_j p^j * (1 + (W_j - 1) / 2),
    W_j = min(2^j * W, 2^m * W),  W = CWmin + 1

The fixed point (p, tau) is solved numerically. Saturation throughput uses
the same Ts / Tc durations as the simulator, so the two are comparable.
"""
import numpy as np
from scipy.optimize import brentq

from sim.phy import SLOT, Timing
from sim.station import CW_MIN, CW_MAX, RETRY_LIMIT


def tau_of_p(p, W=CW_MIN + 1, m=None, R=RETRY_LIMIT):
    if m is None:
        m = int(np.log2((CW_MAX + 1) / W))
    j = np.arange(R + 1)
    Wj = np.minimum(W * 2.0 ** j, W * 2.0 ** m)
    pj = p ** j
    return pj.sum() / (pj * (1 + (Wj - 1) / 2)).sum()


def solve(n: int):
    """Return (tau, p) for n saturated stations."""
    if n == 1:
        return tau_of_p(0.0), 0.0
    f = lambda p: p - (1 - (1 - tau_of_p(p)) ** (n - 1))
    p = brentq(f, 1e-9, 1 - 1e-9)
    return tau_of_p(p), p


def throughput_mbps(n: int, timing: Timing | None = None):
    T = timing or Timing()
    tau, p = solve(n)
    p_tr = 1 - (1 - tau) ** n
    p_s = n * tau * (1 - tau) ** (n - 1) / p_tr
    L = T.payload_bytes * 8
    slot_mean = (1 - p_tr) * SLOT + p_tr * p_s * T.t_success + p_tr * (1 - p_s) * T.t_collision
    return p_s * p_tr * L / slot_mean      # bits per us == Mbps


def table(ns, timing: Timing | None = None):
    rows = []
    for n in ns:
        tau, p = solve(n)
        rows.append({"n": n, "bianchi_collision": p, "bianchi_thp_mbps": throughput_mbps(n, timing)})
    return rows
