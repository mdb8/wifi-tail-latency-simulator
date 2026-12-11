"""Write results/summary.md: every number the paper and slides need.

Values are mean +/- 95% confidence interval over seeds. "Change vs. S0" is the
relative change of the mean against the all-BEB baseline in the same setup.
"""
from pathlib import Path

import numpy as np
import pandas as pd

from analysis.plots import mean_ci, LABELS


def fmt(x, ci=None, d=2):
    if x is None or (isinstance(x, float) and np.isnan(x)):
        return "-"
    return f"{x:.{d}f}" if ci is None or np.isnan(ci) else f"{x:.{d}f} ± {ci:.{d}f}"


def mc(df, col, d=2):
    m, ci = mean_ci(df[col]) if col in df else (np.nan, np.nan)
    return fmt(m, ci, d), m


def pct(new, old):
    if old is None or np.isnan(old) or np.isnan(new) or old == 0:
        return "-"
    return f"{100 * (new / old - 1):+.0f}%"


def table(header, rows):
    out = ["| " + " | ".join(header) + " |", "|" + "---|" * len(header)]
    out += ["| " + " | ".join(str(c) for c in r) + " |" for r in rows]
    return "\n".join(out)


def write(results):
    r = Path(results)
    read = lambda n: pd.read_csv(r / n) if (r / n).exists() else None
    md = ["# Results summary", "",
          "Mean ± 95% confidence interval over seeds. Delays in ms, throughput in Mbps. "
          "Change vs. S0 = relative change of the mean against all-BEB in the same setup.", ""]
    hyp = []

    if (e1 := read("e1.csv")) is not None:
        rows = []
        for n, g in e1.groupby("n"):
            p, pm = mc(g, "all.collision_rate", 3)
            t, tm = mc(g, "all.thp_total_mbps", 2)
            bp, bt = g.bianchi_collision.iloc[0], g.bianchi_thp_mbps.iloc[0]
            rows.append([n, p, f"{bp:.3f}", f"{100 * (pm - bp) / bp:+.1f}%", t, f"{bt:.2f}",
                         f"{100 * (tm - bt) / bt:+.1f}%"])
        md += ["## E1 - BEB validation against Bianchi (Fig. 3)", "",
               table(["N", "Sim collision", "Bianchi", "Error", "Sim thp", "Bianchi thp", "Error"], rows), ""]

    if (e2 := read("e2.csv")) is not None:
        base = e2[e2.scheme == "S0"]
        rows = []
        for s, g in e2.groupby("scheme", sort=False):
            p95, m95 = mc(g, "all.delay_p95_ms")
            p99, _ = mc(g, "all.delay_p99_ms")
            thp, mt = mc(g, "all.thp_total_mbps")
            col, _ = mc(g, "all.collision_rate", 3)
            rows.append([LABELS[s], p95, pct(m95, base["all.delay_p95_ms"].mean()), p99, thp,
                         pct(mt, base["all.thp_total_mbps"].mean()), col])
        md += ["## E2 - drlCW-style reproduction: saturated, all 10 stations learning (Fig. A)", "",
               table(["Scheme", "p95", "p95 vs S0", "p99", "Total thp", "thp vs S0", "Collision rate"], rows), ""]

    e3 = read("e3.csv")
    if e3 is not None:
        base = e3[e3.scheme == "S0"]
        rows = []
        for s, g in e3.groupby("scheme", sort=False):
            for grp in ("legacy", "learning"):
                p95, m95 = mc(g, f"{grp}.delay_p95_ms")
                p99, m99 = mc(g, f"{grp}.delay_p99_ms")
                p999, _ = mc(g, f"{grp}.delay_p999_ms")
                miss, _ = mc(g, f"{grp}_TS.deadline_miss_rate", 3)
                thp, _ = mc(g, f"{grp}.thp_per_sta_mbps")
                bo, _ = mc(g, f"{grp}.backoff_ratio", 3)
                rows.append([LABELS[s], grp, p95, pct(m95, base[f"{grp}.delay_p95_ms"].mean()), p99,
                             pct(m99, base[f"{grp}.delay_p99_ms"].mean()), p999, miss, thp, bo])
        md += ["## E3 - Main result: mixed traffic, 5 of 10 stations learning (Fig. 4)", "",
               table(["Scheme", "Group", "p95", "p95 vs S0", "p99", "p99 vs S0", "p99.9", "TS deadline miss",
                      "Thp/station", "Backoff ratio"], rows), ""]
        rows = []
        for s, g in e3.groupby("scheme", sort=False):
            j, _ = mc(g, "jain_BE", 3)
            t, _ = mc(g, "all.thp_total_mbps")
            c, _ = mc(g, "all.collision_rate", 3)
            rows.append([LABELS[s], t, c, j])
        md += ["Network-wide:", "", table(["Scheme", "Total thp", "Collision rate", "Jain's index (BE)"], rows), ""]

        def m(s, col):
            return e3[e3.scheme == s][col].mean()
        if {"S1", "S4"} <= set(e3.scheme):
            hyp += [
                f"- **H1** (unconstrained agents harm legacy stations): S1 changes learning p95 by "
                f"{pct(m('S1', 'learning.delay_p95_ms'), m('S0', 'learning.delay_p95_ms'))} and legacy p95 by "
                f"{pct(m('S1', 'legacy.delay_p95_ms'), m('S0', 'legacy.delay_p95_ms'))}; backoff ratio "
                f"{m('S1', 'learning.backoff_ratio'):.2f} (BEB = 0.50). S3 (unconstrained bandit): learning "
                f"{pct(m('S3', 'learning.delay_p95_ms'), m('S0', 'learning.delay_p95_ms'))}, legacy "
                f"{pct(m('S3', 'legacy.delay_p95_ms'), m('S0', 'legacy.delay_p95_ms'))}.",
                f"- **H2** (constrained bandit stays fair and still helps): S4 backoff ratio "
                f"{m('S4', 'learning.backoff_ratio'):.2f}; learning p95 "
                f"{pct(m('S4', 'learning.delay_p95_ms'), m('S0', 'learning.delay_p95_ms'))}, learning p99 "
                f"{pct(m('S4', 'learning.delay_p99_ms'), m('S0', 'learning.delay_p99_ms'))}; legacy p95 "
                f"{pct(m('S4', 'legacy.delay_p95_ms'), m('S0', 'legacy.delay_p95_ms'))}, legacy p99 "
                f"{pct(m('S4', 'legacy.delay_p99_ms'), m('S0', 'legacy.delay_p99_ms'))}.",
            ]
            if "S2" in set(e3.scheme):
                hyp.append(
                    f"- **H3** (bandit vs. DQN with the same fairness term): learning p95 S4 "
                    f"{pct(m('S4', 'learning.delay_p95_ms'), m('S0', 'learning.delay_p95_ms'))} vs. S2 "
                    f"{pct(m('S2', 'learning.delay_p95_ms'), m('S0', 'learning.delay_p95_ms'))}; learning p99 S4 "
                    f"{pct(m('S4', 'learning.delay_p99_ms'), m('S0', 'learning.delay_p99_ms'))} vs. S2 "
                    f"{pct(m('S2', 'learning.delay_p99_ms'), m('S0', 'learning.delay_p99_ms'))}; legacy p99 S4 "
                    f"{pct(m('S4', 'legacy.delay_p99_ms'), m('S0', 'legacy.delay_p99_ms'))} vs. S2 "
                    f"{pct(m('S2', 'legacy.delay_p99_ms'), m('S0', 'legacy.delay_p99_ms'))}. Cost: see E7.")

    if (e4 := read("e4.csv")) is not None:
        rows = []
        for (rho, s), g in e4.groupby(["rho", "scheme"], sort=False):
            l99, _ = mc(g, "legacy.delay_p99_ms")
            n99, _ = mc(g, "learning.delay_p99_ms")
            lm, _ = mc(g, "legacy_TS.deadline_miss_rate", 3)
            rows.append([f"{rho:.1f}", LABELS[s], l99, n99, lm])
        md += ["## E4 - Coexistence sweep (Fig. 5)", "",
               table(["ρ", "Scheme", "Legacy p99", "Learning p99", "Legacy TS miss"], rows), ""]

    e5 = read("e5.csv")
    if e3 is not None and e5 is not None:
        df = pd.concat([e3, e5])
        base = df[df.scheme == "S0"]
        rows = []
        for s in ["S4", "S4@0.6", "S4@0.7"]:
            g = df[df.scheme == s]
            if g.empty:
                continue
            bo, _ = mc(g, "learning.backoff_ratio", 3)
            rows.append([LABELS[s], bo,
                         pct(g["learning.delay_p95_ms"].mean(), base["learning.delay_p95_ms"].mean()),
                         pct(g["learning.delay_p99_ms"].mean(), base["learning.delay_p99_ms"].mean()),
                         pct(g["legacy.delay_p95_ms"].mean(), base["legacy.delay_p95_ms"].mean()),
                         pct(g["legacy.delay_p99_ms"].mean(), base["legacy.delay_p99_ms"].mean())])
        md += ["## E5 - Fairness target sweep for the proposed scheme (Fig. 6)", "",
               table(["Scheme", "Backoff ratio", "Learning p95", "Learning p99", "Legacy p95", "Legacy p99"],
                     rows), ""]

    if (ts := read("e6_timeseries.csv")) is not None:
        tj = ts.t_join_s.iloc[0]
        rows = []
        for s, g in ts.groupby("scheme", sort=False):
            pre = g[(g.t_s > 5) & (g.t_s <= tj)]
            post = g[g.t_s > tj + 5]
            rows.append([LABELS[s], fmt(pre.legacy_p95_ms.mean()), fmt(post.legacy_p95_ms.mean()),
                         fmt(pre.learning_p95_ms.mean()), fmt(post.learning_p95_ms.mean())])
        md += [f"## E6 - Load change: 4 legacy stations join at t = {tj:.0f} s (Fig. 7)", "",
               "Mean of the per-interval 95th-percentile delay, before the join and from 5 s after it.", "",
               table(["Scheme", "Legacy before", "Legacy after", "Learning before", "Learning after"], rows), ""]

    if (e7 := read("e7.csv")) is not None:
        rows = [[LABELS[x.scheme], x.parameters, f"{x.decision_us_mean:.0f}", "yes" if x.needs_training else "no",
                 f"{x.training_s:.0f}", x.info_exchanged_bytes] for x in e7.itertuples()]
        md += ["## E7 - Cost (Table 3)", "",
               table(["Scheme", "Parameters", "Decision time (µs/station)", "Training needed", "Training time (s)",
                      "Bytes exchanged between stations"], rows), ""]

    if hyp:
        md += ["## Hypotheses", ""] + hyp + [""]
    (r / "summary.md").write_text("\n".join(md), encoding="utf-8")
    print("  wrote results/summary.md")
