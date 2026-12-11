"""Run the project's experiments.

    python -m experiments.run all            # everything, full settings (10 seeds, 60 s runs)
    python -m experiments.run all --quick    # same pipeline, 3 seeds, 20 s runs (~a few minutes)
    python -m experiments.run e3             # one experiment
    python -m experiments.run report         # rebuild results/summary.md and figures from CSVs

Experiments
    e1      validate BEB against Bianchi's model (collision rate, throughput vs N)
    train   train the Double DQN baselines (S1 saturated, S1 mixed, S2 mixed)
    e2      reproduce drlCW's trend: all stations learning, saturated traffic
    e3      main result: mixed traffic, half the stations learning, schemes S0-S4
    e4      coexistence sweep: number of learning stations 0..10
    e5      fairness: backoff ratio per scheme + stricter targets for the proposed scheme
    e6      load change: 4 legacy stations join at t = 30 s
    e7      cost table: parameters, decision time, training time
    e8      anchor-paper configurations: N = 2..10 saturated, all / half / one station learning
    e9      backoff ratio by retry stage for S0, S2, S4 (E3 setup)
"""
import argparse
import json
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

from sim.scenario import Scenario
from experiments.core import run_episode, train_dqn, SCHEMES

ROOT = Path(__file__).resolve().parent.parent
RESULTS = ROOT / "results"
MODELS = ROOT / "models"

CONFIGS = {
    "full":  dict(seeds=10, run_s=60.0, warmup_s=5.0, train_episodes=60, train_run_s=30.0),
    "quick": dict(seeds=3,  run_s=20.0, warmup_s=3.0, train_episodes=15, train_run_s=20.0),
}

N_MAIN = 10          # stations in E2-E6
N_LEARN_MAIN = 5     # learning stations in E3, E5, E6
CDF_Q = np.unique(np.concatenate([np.linspace(0, 0.99, 991), np.linspace(0.99, 1.0, 1001)]))


def scenario_sat(n_learn=N_MAIN):
    return Scenario(n_stations=N_MAIN, n_learning=n_learn, traffic="saturated")


def scenario_mixed(n_learn=N_LEARN_MAIN, late=None):
    return Scenario(n_stations=N_MAIN, n_learning=n_learn, traffic="mixed", late_start=late or {})


# --------------------------------------------------------------------- helpers
def log(msg):
    print(msg, flush=True)


def _job(kw):
    extra = kw.pop("_extra", {})
    res = run_episode(**kw)
    res["summary"].update(extra)
    return res


def run_jobs(jobs, workers, label):
    t0 = time.time()
    log(f"[{label}] {len(jobs)} runs on {workers} worker(s)...")
    out = []
    with ProcessPoolExecutor(max_workers=workers) as ex:
        for i, r in enumerate(ex.map(_job, jobs), 1):
            out.append(r)
            if i % max(1, len(jobs) // 10) == 0 or i == len(jobs):
                log(f"[{label}]   {i}/{len(jobs)} done ({time.time() - t0:.0f} s)")
    return out


def save(df, name):
    RESULTS.mkdir(exist_ok=True)
    p = RESULTS / name
    df.to_csv(p, index=False)
    log(f"  wrote {p.relative_to(ROOT)}")


def jobs_for(scenario, schemes, cfg, tag="mixed", extra=None, **kw):
    return [dict(scenario=scenario, scheme=s, seed=seed, run_s=cfg["run_s"], warmup_s=cfg["warmup_s"],
                 model_dir=str(MODELS), model_tag=tag, _extra=dict(extra or {}), **kw)
            for s in schemes for seed in range(1, cfg["seeds"] + 1)]


# ----------------------------------------------------------------- experiments
def e1(cfg, workers):
    from analysis.bianchi import table
    ns = [2, 4, 6, 8, 10, 15, 20]
    jobs = []
    for n in ns:
        sc = Scenario(n_stations=n, n_learning=0, traffic="saturated")
        jobs += jobs_for(sc, ["S0"], cfg, extra={"n": n})
    df = pd.DataFrame([r["summary"] for r in run_jobs(jobs, workers, "E1")])
    df = df.merge(pd.DataFrame(table(ns)), on="n")
    save(df, "e1.csv")


def train(cfg, workers):
    tasks = [(scenario_sat(), "S1", "sat"), (scenario_mixed(), "S1", "mixed"), (scenario_mixed(), "S2", "mixed")]
    log(f"[train] {len(tasks)} DQN models, {cfg['train_episodes']} episodes x {cfg['train_run_s']:.0f} s each")
    with ProcessPoolExecutor(max_workers=min(workers, len(tasks))) as ex:
        futs = [ex.submit(train_dqn, sc, sch, tag, cfg["train_episodes"], cfg["train_run_s"], 0, str(MODELS))
                for sc, sch, tag in tasks]
        for (sc, sch, tag), f in zip(tasks, futs):
            log(f"[train]   {sch}_{tag} trained in {f.result():.0f} s")


def e2(cfg, workers):
    jobs = jobs_for(scenario_sat(), ["S0", "S1", "S3", "S4"], cfg, tag="sat")
    df = pd.DataFrame([r["summary"] for r in run_jobs(jobs, workers, "E2")])
    save(df, "e2.csv")


def e3(cfg, workers):
    jobs = jobs_for(scenario_mixed(), SCHEMES, cfg, keep_delays=True)
    res = run_jobs(jobs, workers, "E3")
    save(pd.DataFrame([r["summary"] for r in res]), "e3.csv")
    rows = []
    for s in SCHEMES:
        runs = [r for r in res if r["summary"]["scheme"] == s]
        for g in ("legacy", "learning"):
            d = np.concatenate([r["delays"][f"{g}_BE"] for r in runs] + [r["delays"][f"{g}_TS"] for r in runs])
            if d.size:
                for q, v in zip(CDF_Q, np.quantile(d, CDF_Q)):
                    rows.append({"scheme": s, "group": g, "q": q, "delay_ms": v})
    save(pd.DataFrame(rows), "e3_cdf.csv")


def e4(cfg, workers):
    jobs = []
    for k in [0, 2, 4, 6, 8, 10]:
        jobs += jobs_for(scenario_mixed(n_learn=k), ["S0", "S1", "S3", "S4"], cfg,
                         extra={"n_learning": k, "rho": k / N_MAIN})
    df = pd.DataFrame([r["summary"] for r in run_jobs(jobs, workers, "E4")])
    save(df, "e4.csv")


def e5(cfg, workers):
    jobs = jobs_for(scenario_mixed(), ["S4@0.6", "S4@0.7"], cfg)
    df = pd.DataFrame([r["summary"] for r in run_jobs(jobs, workers, "E5")])
    save(df, "e5.csv")


def e6(cfg, workers):
    t_join = cfg["run_s"] / 2
    late = {i: t_join for i in range(6, 10)}          # 4 legacy stations join halfway
    jobs = jobs_for(scenario_mixed(late=late), ["S0", "S2", "S4"], cfg, timeseries=True)
    res = run_jobs(jobs, workers, "E6")
    rows = []
    for r in res:
        for row in r["timeseries"]:
            rows.append({"scheme": r["summary"]["scheme"], "seed": r["summary"]["seed"], **row})
    df = pd.DataFrame(rows)
    df["t_join_s"] = t_join
    save(df, "e6_timeseries.csv")


def e7(cfg, workers):
    e3p = RESULTS / "e3.csv"
    if not e3p.exists():
        log("[E7] needs e3.csv - run e3 first"); return
    df = pd.read_csv(e3p)
    rows = []
    for s in SCHEMES[1:]:
        d = df[df.scheme == s]
        row = {"scheme": s, "parameters": int(d["n_params"].iloc[0]),
               "decision_us_mean": d["decision_us"].mean(), "info_exchanged_bytes": 0,
               "training_s": 0.0, "needs_training": s in ("S1", "S2")}
        tj = MODELS / f"{s}_mixed_train.json"
        if row["needs_training"] and tj.exists():
            row["training_s"] = json.load(open(tj))["train_seconds"]
        rows.append(row)
    save(pd.DataFrame(rows), "e7.csv")


def e8(cfg, workers):
    """Anchor-paper configurations: saturated single network, N = 2..10, with all,
    half or one station learning (FC-MAPPO Fig. 6 axis; N = 3, 4 match drlCW Table III)."""
    jobs = []
    for n in range(2, 11):
        jobs += jobs_for(Scenario(n_stations=n, n_learning=n // 2, traffic="saturated"), ["S0"], cfg,
                         extra={"n": n, "mode": "baseline"})
        for mode, k in [("all", n), ("half", n // 2), ("single", 1)]:
            jobs += jobs_for(Scenario(n_stations=n, n_learning=k, traffic="saturated"), ["S4"], cfg,
                             extra={"n": n, "mode": mode})
    df = pd.DataFrame([r["summary"] for r in run_jobs(jobs, workers, "E8")])
    save(df, "e8.csv")


def _e9_job(kw):
    """One E3-setup run that logs every backoff draw with its BEB retry stage."""
    from experiments.core import make_agents
    from env.wifi_env import WifiEnv
    sc, scheme, seed, cfg = kw["scenario"], kw["scheme"], kw["seed"], kw["cfg"]
    try:
        import torch
        torch.set_num_threads(1)
    except ImportError:
        pass
    env = WifiEnv(sc, seed, run_s=cfg["run_s"])
    obs = env.reset()
    kind, ag = make_agents(scheme, env, seed, str(MODELS), "mixed")
    actions_log, done = [], False
    while not done:
        if kind == "none":
            a = {}
        elif kind == "bandit":
            a = {s: ag[s].act(obs[s]) for s in env.agent_ids}
        else:
            a = {s: ag.act(obs[s]) for s in env.agent_ids}
        obs, info, done = env.step(a)
        if kind == "bandit":
            for s, x in a.items():
                ag[s].update(x, info[s]["base"], info[s]["bo_ratio"])
        actions_log += list(a.values())
    rows = []
    t0 = cfg["warmup_s"] * 1e6
    for s in env.stations:
        B, R, T = np.array(s.bo_draw), np.array(s.bo_ref), np.array(s.bo_t)
        m = T >= t0
        stage = np.rint(np.log2((R[m] + 1) / 16)).astype(int)
        for k in np.unique(stage):
            sel = stage == k
            rows.append({"scheme": scheme, "seed": seed, "sid": s.sid, "group": s.kind,
                         "traffic": "TS" if s.traffic.is_ts else "BE", "retry_stage": int(k),
                         "n_draws": int(sel.sum()), "sum_backoff": float(B[m][sel].sum()),
                         "sum_cw_beb": float(R[m][sel].sum())})
    acts = np.bincount(actions_log, minlength=7) if actions_log else np.zeros(7, int)
    return rows, {"scheme": scheme, "seed": seed, **{f"actions_b{b}": int(c) for b, c in enumerate(acts)}}


def e9(cfg, workers):
    """Backoff ratio broken down by retry stage (E3 setup: mixed, 5 of 10 learning),
    for S0, S2 and S4. Explains why S2 meets the average target yet harms legacy p99."""
    jobs = [dict(scenario=scenario_mixed(), scheme=s, seed=seed, cfg=cfg)
            for s in ["S0", "S2", "S4"] for seed in range(1, cfg["seeds"] + 1)]
    log(f"[E9] {len(jobs)} runs on {workers} worker(s)...")
    with ProcessPoolExecutor(max_workers=workers) as ex:
        res = list(ex.map(_e9_job, jobs))
    save(pd.DataFrame([r for rows, _ in res for r in rows]), "e9_retry_stage.csv")
    save(pd.DataFrame([a for _, a in res]), "e9_actions.csv")


def report(cfg, workers):
    from analysis import plots, summary
    plots.make_all(RESULTS)
    summary.write(RESULTS)


STEPS = {"e1": e1, "train": train, "e2": e2, "e3": e3, "e4": e4, "e5": e5, "e6": e6, "e7": e7, "e8": e8,
         "e9": e9, "report": report}
ORDER = ["e1", "train", "e2", "e3", "e4", "e5", "e6", "e7", "e8", "e9", "report"]


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("steps", nargs="+", choices=list(STEPS) + ["all"])
    ap.add_argument("--quick", action="store_true", help="3 seeds, 20 s runs, short training")
    ap.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 2) - 1))
    args = ap.parse_args(argv)
    cfg = CONFIGS["quick" if args.quick else "full"]
    steps = ORDER if "all" in args.steps else args.steps
    log(f"mode: {'quick' if args.quick else 'full'} {cfg}")
    t0 = time.time()
    for s in steps:
        STEPS[s](cfg, args.workers)
    log(f"done in {(time.time() - t0) / 60:.1f} min")


if __name__ == "__main__":
    main()
