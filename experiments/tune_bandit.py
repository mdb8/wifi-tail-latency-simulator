"""Choose the bandit's hyperparameters on held-out seeds (101-104).

    python -m experiments.tune_bandit

The test seeds used by every experiment are 1-10, so tuning here does not
leak into the reported results. Writes results/tuning.csv.
"""
import itertools
from concurrent.futures import ProcessPoolExecutor
import os

import pandas as pd

from sim.scenario import Scenario
from experiments.core import run_episode

TUNE_SEEDS = [101, 102, 103, 104]
GRID = dict(c=[0.1, 0.3], eta=[2.0, 5.0], dual_down=[0.02, 0.5])


def _job(args):
    kw, seed = args
    sc = Scenario(n_stations=10, n_learning=5, traffic="mixed")
    scheme = "S0" if kw is None else "S4"
    r = run_episode(sc, scheme, seed, run_s=60, warmup_s=5, agent_kwargs=kw)["summary"]
    kw = kw or {k: "BEB" for k in GRID}
    return {**kw, "seed": seed,
            "learning_p95": r["learning.delay_p95_ms"], "learning_p99": r["learning.delay_p99_ms"],
            "legacy_p95": r["legacy.delay_p95_ms"], "legacy_p99": r["legacy.delay_p99_ms"],
            "backoff_ratio": r["learning.backoff_ratio"]}


if __name__ == "__main__":
    combos = [dict(zip(GRID, v)) for v in itertools.product(*GRID.values())]
    jobs = [(kw, s) for kw in combos + [None] for s in TUNE_SEEDS]
    with ProcessPoolExecutor(max(1, (os.cpu_count() or 2) - 1)) as ex:
        df = pd.DataFrame(list(ex.map(_job, jobs)))
    out = df.drop(columns="seed").groupby(list(GRID)).mean().round(3)
    # Selection rule used: lowest learning p99 among configs whose legacy p95 and
    # p99 are no worse than the all-BEB row (c=BEB).
    print(out.sort_values("legacy_p99").to_string())
    out.to_csv("results/tuning.csv")
    print("wrote results/tuning.csv")
