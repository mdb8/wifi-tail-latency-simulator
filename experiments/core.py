"""Run one simulation episode under a scheme, and train the DQN baselines.

Schemes
  S0  all BEB (learning stations never receive an action, so they stay BEB)
  S1  Double DQN, unconstrained (drlCW-style)      - needs a trained model
  S2  Double DQN + fairness penalty                - needs a trained model
  S3  sliding-window UCB bandit, unconstrained
  S4  sliding-window UCB bandit + fairness constraint (proposed)
"""
import json
import time
from pathlib import Path

import numpy as np

from env.wifi_env import WifiEnv, OBS_DIM
from sim.metrics import run_summary, collect_delays, station_delays

SCHEMES = ["S0", "S1", "S2", "S3", "S4"]
SCHEME_LABELS = {
    "S0": "S0 BEB",
    "S1": "S1 DQN",
    "S2": "S2 DQN+fair",
    "S3": "S3 Bandit",
    "S4": "S4 Bandit+fair (proposed)",
}


def model_path(model_dir, scheme, tag):
    return Path(model_dir) / f"{scheme}_{tag}.pt"


def parse_scheme(scheme):
    """'S4@0.6' -> ('S4', 0.6): proposed scheme with a stricter backoff-ratio target."""
    if "@" in scheme:
        base, target = scheme.split("@")
        return base, float(target)
    return scheme, 0.5


def make_agents(scheme, env, seed, model_dir=None, model_tag=None, agent_kwargs=None):
    """Return (kind, agents). Bandits: one per station. DQN: one shared network."""
    scheme, target = parse_scheme(scheme)
    if scheme == "S0":
        return "none", None
    if scheme in ("S3", "S4"):
        from agents.bandit import ConstrainedUCB
        return "bandit", {sid: ConstrainedUCB(constrained=(scheme == "S4"), target=target,
                                                seed=seed * 100 + sid, **(agent_kwargs or {}))
                          for sid in env.agent_ids}
    if scheme in ("S1", "S2"):
        from agents.dqn import DoubleDQN
        p = model_path(model_dir, scheme, model_tag)
        if not p.exists():
            raise FileNotFoundError(f"{p} not found - run `python -m experiments.run train` first")
        return "dqn", DoubleDQN.load(p)
    raise ValueError(scheme)


def run_episode(scenario, scheme, seed, run_s=60.0, warmup_s=5.0, model_dir="models",
                model_tag="mixed", keep_delays=False, timeseries=False, agent_kwargs=None):
    try:
        import torch
        torch.set_num_threads(1)
    except ImportError:
        pass
    env = WifiEnv(scenario, seed, run_s=run_s)
    obs = env.reset()
    kind, agents = make_agents(scheme, env, seed, model_dir, model_tag, agent_kwargs)
    decide_us, actions_log = [], []
    done = False
    while not done:
        t0 = time.perf_counter()
        if kind == "none":
            actions = {}
        elif kind == "bandit":
            actions = {sid: agents[sid].act(obs[sid]) for sid in env.agent_ids}
        else:
            actions = {sid: agents.act(obs[sid]) for sid in env.agent_ids}
        dt = time.perf_counter() - t0
        obs, info, done = env.step(actions)
        t1 = time.perf_counter()
        if kind == "bandit":
            for sid, a in actions.items():
                agents[sid].update(a, info[sid]["base"], info[sid]["bo_ratio"])
        dt += time.perf_counter() - t1
        if actions:
            decide_us.append(dt * 1e6 / len(actions))
            actions_log.extend(actions.values())

    t0, t1 = warmup_s * 1e6, run_s * 1e6
    out = {"scheme": scheme, "seed": seed, **run_summary(env.stations, t0, t1, scenario.payload_bytes)}
    out["decision_us"] = float(np.mean(decide_us)) if decide_us else float("nan")
    if kind == "bandit" and agents:
        a0 = next(iter(agents.values()))
        out["n_params"] = a0.n_params()
        out["lambda_final"] = float(np.mean([a.lam for a in agents.values()]))
    elif kind == "dqn":
        out["n_params"] = agents.n_params()
        out["lambda_final"] = agents.lam
    if actions_log:
        cw_hist = np.bincount(actions_log, minlength=7) / len(actions_log)
        for b, f in enumerate(cw_hist):
            out[f"action_frac_b{b}"] = float(f)
    res = {"summary": out}
    if keep_delays:
        res["delays"] = collect_delays(env.stations, t0, t1)
    if timeseries:
        res["timeseries"] = interval_timeseries(env.stations, run_s, env.interval)
    return res


def interval_timeseries(stations, run_s, interval_us):
    """95th-percentile delay per decision interval, for legacy and learning stations."""
    rows = []
    edges = np.arange(0, run_s * 1e6 + 1, interval_us)
    for a, b in zip(edges[:-1], edges[1:]):
        row = {"t_s": b / 1e6}
        for kind in ("legacy", "learning"):
            d = [station_delays(s, a, b) for s in stations if s.kind == kind]
            d = np.concatenate(d) / 1000 if d else np.array([])
            row[f"{kind}_p95_ms"] = float(np.percentile(d, 95)) if d.size else float("nan")
        rows.append(row)
    return rows


def train_dqn(scenario, scheme, tag, episodes=40, run_s=30.0, seed=0, model_dir="models", log=print):
    """Train the shared Double DQN for S1 (unconstrained) or S2 (constrained)."""
    import torch
    from agents.dqn import DoubleDQN
    torch.set_num_threads(1)
    agent = DoubleDQN(OBS_DIM * 10, constrained=(scheme == "S2"), seed=seed)
    history = []
    t_start = time.perf_counter()
    for ep in range(episodes):
        env = WifiEnv(scenario, seed=10_000 + seed * 1000 + ep, run_s=run_s)
        obs = env.reset()
        done, ep_r, ep_bo = False, [], []
        while not done:
            actions = {sid: agent.act(obs[sid]) for sid in env.agent_ids}
            obs2, info, done = env.step(actions)
            for sid, a in actions.items():
                r = agent.reward(info[sid]["base"], info[sid]["bo_ratio"])
                agent.remember(obs[sid], a, r, obs2[sid])
                agent.learn()
                ep_r.append(r)
                ep_bo.append(info[sid]["bo_ratio"])
            agent.dual_update(float(np.mean([info[s]["bo_ratio"] for s in actions])))
            agent.end_step()
            obs = obs2
        history.append({"episode": ep, "mean_reward": float(np.mean(ep_r)),
                        "mean_bo_ratio": float(np.mean(ep_bo)), "lambda": agent.lam, "eps": agent.eps})
        log(f"  [{scheme}/{tag}] episode {ep + 1}/{episodes}: reward {history[-1]['mean_reward']:+.3f} "
            f"backoff ratio {history[-1]['mean_bo_ratio']:.3f} lambda {agent.lam:.2f} eps {agent.eps:.3f}")
    train_s = time.perf_counter() - t_start
    Path(model_dir).mkdir(parents=True, exist_ok=True)
    agent.save(model_path(model_dir, scheme, tag))
    with open(Path(model_dir) / f"{scheme}_{tag}_train.json", "w") as f:
        json.dump({"train_seconds": train_s, "episodes": episodes, "run_s": run_s,
                   "history": history}, f, indent=1)
    return train_s
