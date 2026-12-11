"""Multi-agent, Gymnasium-style wrapper around the simulator.

One environment step = one decision interval (500 ms by default). Every
learning station is an agent. Agents only see their own measurements: no
information is exchanged between stations.

reset() runs the reference interval, during which learning stations behave
exactly like BEB stations. That interval's throughput and 95th-percentile
delay become each station's own reference values, so the reward needs no
separately pre-simulated CSMA/CA run (drlCW needed one).

step(actions) returns, per agent:
    obs        observation history (vector of length OBS_DIM * history)
    base       thp/thp_ref - alpha * d95/d_ref - kappa * loss_or_miss
    bo_ratio   backoff ratio sum(B) / sum(CW_BEB) over the interval (0.5 = BEB)
The agent forms its own reward  r = base - lambda * max(0, 0.5 - bo_ratio).
"""
from collections import deque

import numpy as np

from sim.engine import Engine
from sim.scenario import Scenario, build_stations
from sim.metrics import station_delays, station_drops, station_bo_ratio, _window

OBS_FEATURES = ["cw_idx", "collision", "thp_ratio", "d95_ratio", "loss_miss", "bo_ratio", "is_ts"]
OBS_DIM = len(OBS_FEATURES)
N_ACTIONS = 7


class WifiEnv:
    def __init__(self, scenario: Scenario, seed: int, interval_s: float = 0.5,
                 run_s: float = 60.0, alpha: float = 1.0, kappa: float = 1.0,
                 history: int = 10):
        self.sc = scenario
        self.seed = seed
        self.interval = interval_s * 1e6
        self.t_end = run_s * 1e6
        self.alpha = alpha
        self.kappa = kappa
        self.history = history

    # ------------------------------------------------------------------ helpers
    def _interval_stats(self, s, t0, t1):
        d = station_delays(s, t0, t1)
        drops = station_drops(s, t0, t1)
        dur_s = (t1 - t0) * 1e-6
        thp = len(d) * self.sc.payload_bytes * 8 / dur_s / 1e6
        d95 = float(np.percentile(d, 95)) if len(d) else (t1 - t0)
        if s.traffic.is_ts:
            missed = int((d > s.traffic.deadline).sum()) + drops
        else:
            missed = drops
        total = len(d) + drops
        loss_miss = missed / total if total else 0.0
        c = _window(s.att_t, s.att_coll, t0, t1)
        coll = float(np.mean(c)) if len(c) else 0.0
        bo = station_bo_ratio(s, t0, t1)
        bo = 0.5 if bo != bo else bo
        return thp, d95, loss_miss, coll, bo

    def _obs(self, sid):
        h = list(self.hist[sid])
        while len(h) < self.history:
            h.insert(0, np.zeros(OBS_DIM, dtype=np.float32))
        return np.concatenate(h).astype(np.float32)

    # --------------------------------------------------------------------- API
    @property
    def agent_ids(self):
        return [s.sid for s in self.learners]

    def reset(self):
        self.stations = build_stations(self.sc, self.seed)
        self.learners = [s for s in self.stations if s.kind == "learning"]
        self.engine = Engine(self.stations)
        self.hist = {s.sid: deque(maxlen=self.history) for s in self.learners}
        self.ref = {}
        t1 = self.interval
        self.engine.run_until(t1)
        for s in self.learners:
            thp, d95, lm, coll, bo = self._interval_stats(s, 0.0, t1)
            self.ref[s.sid] = (max(thp, 0.1), max(d95, 1000.0))   # floors: 0.1 Mbps, 1 ms
            self.hist[s.sid].append(np.array([0.0, coll, 1 / 3, 1 / 5, lm, min(bo, 2.0) / 2, float(s.traffic.is_ts)],
                                             dtype=np.float32))
        self.t = t1
        return {sid: self._obs(sid) for sid in self.agent_ids}

    def step(self, actions: dict):
        for s in self.learners:
            if s.sid in actions:
                s.set_action(actions[s.sid])
        t0, t1 = self.t, self.t + self.interval
        self.engine.run_until(t1)
        self.t = t1
        obs, info = {}, {}
        for s in self.learners:
            thp, d95, lm, coll, bo = self._interval_stats(s, t0, t1)
            thp_ref, d_ref = self.ref[s.sid]
            thp_r = min(thp / thp_ref, 3.0)
            d95_r = min(d95 / d_ref, 5.0)
            base = thp_r - self.alpha * d95_r - self.kappa * lm
            self.hist[s.sid].append(np.array(
                [(np.log2(s.current_cw() + 1) - 4) / 6, coll, thp_r / 3, d95_r / 5, lm, min(bo, 2.0) / 2, float(s.traffic.is_ts)],
                dtype=np.float32))
            obs[s.sid] = self._obs(s.sid)
            info[s.sid] = {"base": base, "bo_ratio": bo, "thp": thp, "d95_ms": d95 / 1000,
                           "loss_miss": lm, "collision": coll}
        done = self.t >= self.t_end
        return obs, info, done
