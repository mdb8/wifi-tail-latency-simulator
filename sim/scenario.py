"""Build the set of stations for one simulation run."""
from dataclasses import dataclass, field

import numpy as np

from .station import BEBStation, LearningStation
from .traffic import BE, ts


@dataclass
class Scenario:
    n_stations: int = 10
    n_learning: int = 0
    traffic: str = "saturated"     # "saturated" (all BE) or "mixed"
    ts_period_ms: float = 10.0
    ts_deadline_ms: float = 10.0
    payload_bytes: int = 1500
    # Stations listed here start transmitting late (E6): {station index: start_s}
    late_start: dict = field(default_factory=dict)


def build_stations(sc: Scenario, seed: int):
    """Learning stations get the lowest indices. In "mixed" traffic, every
    second station of each type (legacy, learning) carries TS traffic."""
    rng = np.random.default_rng(seed)
    ts_spec = ts(sc.ts_period_ms, sc.ts_deadline_ms)
    stations = []
    for i in range(sc.n_stations):
        learning = i < sc.n_learning
        idx_in_type = i if learning else i - sc.n_learning
        traffic = ts_spec if (sc.traffic == "mixed" and idx_in_type % 2 == 0) else BE
        start = sc.late_start.get(i, 0.0) * 1e6
        cls = LearningStation if learning else BEBStation
        # each station gets its own independent random stream
        stations.append(cls(i, traffic, np.random.default_rng(rng.integers(2**63)), start))
    return stations
