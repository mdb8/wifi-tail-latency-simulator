"""Figures for the IEEE paper (one-column width, vector PDF).

    python -m analysis.paper_figures            # writes results/paper_figs/*.pdf

Every value is read from results/*.csv (this project's runs) or from
analysis/anchor_values.csv (numbers taken from the two anchor papers).
Error bars are 95 % t confidence intervals over seeds.
"""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import stats

ROOT = Path(__file__).resolve().parent.parent
RES = ROOT / "results"
OUT = RES / "paper_figs"
ANCHOR = ROOT / "analysis" / "anchor_values.csv"

W = 3.1                                   # IEEE column width with 1-inch margins (in)
OURS, DRL, FCM, BEB = "#9E1B32", "#1F5FBF", "#9A6B00", "#8A8F98"
S1C, S2C, S3C = "#E0752D", "#13A08A", "#C9A7AE"
COL = {"S0": BEB, "S1": S1C, "S2": S2C, "S3": S3C, "S4": OURS}
LAB = {"S0": "BEB", "S1": "S1 DQN", "S2": "S2 DQN+fair", "S3": "S3 bandit", "S4": "S4 (ours)"}

plt.rcParams.update({
    "font.size": 8, "axes.labelsize": 8, "axes.titlesize": 8, "legend.fontsize": 7,
    "xtick.labelsize": 7, "ytick.labelsize": 7, "axes.spines.top": False,
    "axes.spines.right": False, "legend.frameon": False, "pdf.fonttype": 42,
    "savefig.bbox": "tight", "savefig.pad_inches": 0.02, "lines.linewidth": 1.2,
})


def ci95(x):
    """Half-width of the 95 % t confidence interval of the mean."""
    x = np.asarray(x, float)
    x = x[~np.isnan(x)]
    return float(stats.t.ppf(0.975, len(x) - 1) * x.std(ddof=1) / np.sqrt(len(x))) if len(x) > 1 else 0.0


def pct_change(x, ref_mean):
    """Per-seed values as % change against the baseline's mean."""
    return 100.0 * (np.asarray(x, float) / ref_mean - 1.0)


def letter(ax, s, dx=-0.3, dy=1.05):
    ax.text(dx, dy, s, transform=ax.transAxes, fontweight="bold", fontsize=9, va="bottom")


# ----------------------------------------------------------------------- Fig. 3
def fig_validation():
    """E1: simulated BEB vs. Bianchi's model with a 7-retry limit (analysis/bianchi.py)."""
    from analysis.bianchi import table
    d = pd.read_csv(RES / "e1.csv")
    g = d.groupby("n")
    ns = np.arange(2, 21)
    b = pd.DataFrame(table(ns))
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(W, 1.8))
    a1.plot(b.n, b.bianchi_collision, color=BEB, label="Bianchi model")
    a1.errorbar(g.size().index, g["all.collision_rate"].mean(), yerr=g["all.collision_rate"].agg(ci95),
                fmt="o", ms=3.5, color=OURS, label="Simulator")
    a1.set(xlabel="Stations N", ylabel="Collision prob.", ylim=(0, 0.75), xticks=[2, 10, 20])
    a1.legend(loc="upper left", handlelength=1.2, borderaxespad=0.1)
    a2.plot(b.n, b.bianchi_thp_mbps, color=BEB)
    a2.errorbar(g.size().index, g["all.thp_total_mbps"].mean(), yerr=g["all.thp_total_mbps"].agg(ci95),
                fmt="o", ms=3.5, color=OURS)
    a2.set(xlabel="Stations N", ylabel="Throughput (Mb/s)", ylim=(30, 45), xticks=[2, 10, 20])
    fig.tight_layout(w_pad=1.0)
    letter(a1, "a"); letter(a2, "b")
    return fig


# ----------------------------------------------------------------------- Fig. 4
def fig_tail():
    """Tail latency vs. N with all stations learning: drlCW (Table III) and S4 (E8)."""
    e8 = pd.read_csv(RES / "e8.csv")
    an = pd.read_csv(ANCHOR)
    base = e8[e8["mode"] == "baseline"].groupby("n")
    ours = e8[e8["mode"] == "all"]
    fig, ax = plt.subplots(figsize=(W, 2.2))
    ax.axhline(0, color=BEB, ls="--", lw=1, label="BEB")
    for q, ls, mk, lab in [("p95", "-", "o", "S4 (ours), p95"), ("p99", ":", "s", "S4 (ours), p99")]:
        col = f"all.delay_{q}_ms"
        ns, m, e = [], [], []
        for n, grp in ours.groupby("n"):
            ch = pct_change(grp[col], base.get_group(n)[col].mean())
            ns.append(n); m.append(ch.mean()); e.append(ci95(ch))
        ax.errorbar(ns, m, yerr=e, color=OURS, ls=ls, marker=mk, ms=3.5, capsize=2, label=lab)
    dr = an[(an.paper == "drlCW") & (an.metric == "delay_p95_s")].pivot(index="n_stations", columns="series", values="value")
    ch = 100 * (dr["drlCW"] / dr["CSMA/CA"] - 1)
    ax.plot(ch.index, ch.values, "D", color=DRL, ms=5, label="drlCW, p95 [6]")
    ax.text(0.98, 0.04, "FC-MAPPO: delay not reported", transform=ax.transAxes, ha="right",
            va="bottom", fontsize=7, color=FCM)
    ax.set(xlabel="Stations N (all learning)", ylabel="Delay change vs. BEB (%)", xticks=range(2, 11),
           ylim=(-75, 20))
    ax.legend(loc="upper right", ncol=2, handlelength=1.6, columnspacing=0.8)
    return fig


# ----------------------------------------------------------------------- Fig. 5
def fig_fairness():
    """(a) Legacy collision rate with half the stations learning: FC-MAPPO Fig. 6 vs. S4 (E8).
    (b) Network throughput with all 10 stations learning (E2)."""
    e8 = pd.read_csv(RES / "e8.csv")
    an = pd.read_csv(ANCHOR)
    fig, (a1, a2) = plt.subplots(2, 1, figsize=(W, 3.6))
    b = e8[e8["mode"] == "baseline"].groupby("n")["legacy.collision_rate"]
    h = e8[e8["mode"] == "half"].groupby("n")["legacy.collision_rate"]
    a1.plot(b.mean().index, 100 * b.mean(), "--", color=BEB, marker="o", ms=3, label="BEB, this work")
    a1.errorbar(h.mean().index, 100 * h.mean(), yerr=100 * h.agg(ci95), color=OURS, marker="o", ms=3.5,
                capsize=2, label="Legacy, S4 (ours)")
    f = an[(an.paper == "FC-MAPPO") & (an.metric == "collision_rate_pct")]
    fl = f[f.series == "Legacy BEB stations (half RL)"]
    fb = f[f.series == "BEB (all 802.11ax)"]
    a1.plot(fb.n_stations, fb.value, ":", color=FCM, marker="^", ms=3, label="BEB, FC-MAPPO paper")
    a1.plot(fl.n_stations, fl.value, "-", color=FCM, marker="^", ms=3.5, label="Legacy, FC-MAPPO*")
    a1.set(xlabel="Stations N (half learning)", ylabel="Legacy collision rate (%)", xticks=range(2, 11),
           ylim=(0, 45))
    a1.legend(loc="lower left", bbox_to_anchor=(-0.02, 1.0), ncol=2, handlelength=1.5, columnspacing=0.8,
              borderaxespad=0.0)
    a1.text(0.98, 0.04, "drlCW: no legacy stations", transform=a1.transAxes, ha="right", va="bottom",
            fontsize=7, color=DRL)

    e2 = pd.read_csv(RES / "e2.csv")
    sch = ["S0", "S1", "S3", "S4"]
    g = e2.groupby("scheme")["all.thp_total_mbps"]
    m, e = g.mean().reindex(sch), g.agg(ci95).reindex(sch)
    a2.bar(range(4), m, 0.6, yerr=e, capsize=2, color=[COL[s] for s in sch])
    for i, v in enumerate(m):
        a2.text(i, v + 1.0, f"{v:.1f}", ha="center", va="bottom", fontsize=7)
    a2.set(xticks=range(4), xticklabels=[LAB[s] for s in sch], ylabel="Throughput (Mb/s)", ylim=(0, 45))
    a2.set_xlabel("All 10 stations learning, saturated")
    fig.tight_layout(h_pad=0.8)
    letter(a1, "a", dx=-0.25, dy=1.2); letter(a2, "b", dx=-0.25, dy=1.0)
    return fig


# ----------------------------------------------------------------------- Fig. 6
def fig_both():
    """E3: legacy vs. learning p99 change against all-BEB, per scheme (mean, 95 % CI)."""
    e3 = pd.read_csv(RES / "e3.csv")
    s0 = e3[e3.scheme == "S0"]
    fig, ax = plt.subplots(figsize=(W, 2.6))
    ax.fill_between([-90, 0], -60, 0, color=OURS, alpha=0.08, lw=0)
    ax.axhline(0, color="black", lw=0.6); ax.axvline(0, color="black", lw=0.6)
    off = {"S1": (5, -5, "top"), "S2": (5, 4, "bottom"), "S3": (5, 4, "bottom"), "S4": (-4, 6, "bottom")}
    for s in ["S1", "S2", "S3", "S4"]:
        d = e3[e3.scheme == s]
        x = pct_change(d["learning.delay_p99_ms"], s0["learning.delay_p99_ms"].mean())
        y = pct_change(d["legacy.delay_p99_ms"], s0["legacy.delay_p99_ms"].mean())
        ax.errorbar(x.mean(), y.mean(), xerr=ci95(x), yerr=ci95(y), fmt="o", color=COL[s], capsize=2,
                    ms=6 if s == "S4" else 5, mec="black" if s == "S4" else COL[s], mew=0.6)
        dx, dy, va = off[s]
        ax.annotate(f"{LAB[s]} ({x.mean():+.0f}, {y.mean():+.0f})", (x.mean(), y.mean()),
                    xytext=(dx, dy), textcoords="offset points", fontsize=7, va=va,
                    ha="right" if dx < 0 else "left")
    ax.text(-88, -55, "both groups improve", fontsize=7, color=OURS, va="bottom")
    ax.set(xlim=(-90, 10), ylim=(-60, 380), xlabel="Learning-station p99 change (%)",
           ylabel="Legacy-station p99 change (%)")
    return fig


# ----------------------------------------------------------------------- Fig. 7
def fig_adoption():
    """E4: legacy p99 delay vs. learning fraction rho (mean, 95 % CI, log scale)."""
    e4 = pd.read_csv(RES / "e4.csv")
    e4 = e4[(e4.rho > 0) & (e4.rho < 1)]
    fig, ax = plt.subplots(figsize=(W, 2.2))
    lab_y = {}
    for s in ["S0", "S1", "S3", "S4"]:
        g = e4[e4.scheme == s].groupby("rho")["legacy.delay_p99_ms"]
        ax.errorbar(g.mean().index, g.mean(), yerr=g.agg(ci95), color=COL[s], marker="o", ms=3,
                    capsize=2, ls="--" if s == "S0" else "-", lw=1.6 if s == "S4" else 1.1)
        lab_y[s] = g.mean().iloc[-1]
    lab_y["S0"] *= 1.15; lab_y["S4"] *= 0.87
    for s, y in lab_y.items():
        ax.text(0.83, y, LAB[s], color=COL[s], fontsize=7, va="center")
    ax.set_yscale("log")
    ax.set_yticks([20, 50, 100, 200, 400]); ax.set_yticklabels(["20", "50", "100", "200", "400"])
    ax.minorticks_off()
    ax.set(xticks=[0.2, 0.4, 0.6, 0.8], xlim=(0.15, 1.0), ylim=(13, 500),
           xlabel="Fraction of stations learning, ρ", ylabel="Legacy p99 delay (ms)")
    return fig


FIGS = {"fig3_validation": fig_validation, "fig4_tail": fig_tail, "fig5_fairness": fig_fairness,
        "fig6_both": fig_both, "fig7_adoption": fig_adoption}


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    for name, f in FIGS.items():
        fig = f()
        fig.savefig(OUT / f"{name}.pdf")
        plt.close(fig)
        print("wrote", (OUT / f"{name}.pdf").relative_to(ROOT))


if __name__ == "__main__":
    main()
