"""Figures for the paper, sized for one IEEE column (3.5 in wide).

Every figure is written as PNG (300 dpi, for slides) and PDF (vector, for LaTeX)
to results/figures/. Each scheme keeps the same colour, line style and marker
in every figure, so identity never relies on colour alone.
"""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import stats

from experiments.core import SCHEME_LABELS

COL_W = 3.5    # IEEE single column, inches
INK, INK2, GRID = "#191919", "#666666", "#e5e5e5"
STYLE = {   # colour (fixed per scheme), line style, marker
    "S0": ("#666666", (0, (1, 1.5)), "o"),
    "S1": ("#f47230", (0, (4, 1.5)), "s"),
    "S2": ("#00b894", (0, (6, 1.5, 1, 1.5)), "^"),
    "S3": ("#f2a600", (0, (2, 1.5)), "D"),
    "S4": ("#257de0", "-", "v"),
    "S4@0.6": ("#1757ac", "-", "v"),
    "S4@0.7": ("#0e3d7e", "-", "v"),
}
LABELS = {**SCHEME_LABELS, "S4@0.6": "S4, target 0.6", "S4@0.7": "S4, target 0.7"}


def _style():
    plt.rcParams.update({
        "font.size": 7.5, "axes.titlesize": 7.5, "axes.labelsize": 7.5, "legend.fontsize": 6.5,
        "xtick.labelsize": 6.5, "ytick.labelsize": 6.5, "axes.edgecolor": INK2, "axes.labelcolor": INK,
        "xtick.color": INK2, "ytick.color": INK2, "axes.grid": True, "grid.color": GRID,
        "grid.linewidth": 0.5, "axes.spines.top": False, "axes.spines.right": False,
        "lines.linewidth": 1.2, "lines.markersize": 3.5, "legend.frameon": False,
        "savefig.bbox": "tight", "savefig.pad_inches": 0.02, "font.family": "DejaVu Sans",
    })


def _save(fig, out, name):
    d = Path(out) / "figures"
    d.mkdir(parents=True, exist_ok=True)
    fig.savefig(d / f"{name}.png", dpi=300)
    fig.savefig(d / f"{name}.pdf")
    plt.close(fig)
    print(f"  wrote results/figures/{name}.png/.pdf")


def _fig_legend(fig, ax, ncol):
    h, l = ax.get_legend_handles_labels()
    fig.legend(h, l, loc="upper center", bbox_to_anchor=(0.5, 0.0), ncol=ncol, handlelength=2.6,
               columnspacing=1.2)


def mean_ci(x):
    x = np.asarray(x, dtype=float)
    x = x[~np.isnan(x)]
    if x.size == 0:
        return np.nan, np.nan
    if x.size == 1:
        return x[0], 0.0
    return x.mean(), stats.t.ppf(0.975, x.size - 1) * x.std(ddof=1) / np.sqrt(x.size)


def agg(df, by, col):
    rows = []
    for key, g in df.groupby(by, sort=False):
        m, ci = mean_ci(g[col])
        rows.append((key, m, ci))
    return rows


# ------------------------------------------------------------------------- E1
def plot_e1(df, out):
    fig, axes = plt.subplots(1, 2, figsize=(COL_W, 1.6))
    g = df.groupby("n")
    for ax, col, bcol, ylab in [
        (axes[0], "all.collision_rate", "bianchi_collision", "Collision probability"),
        (axes[1], "all.thp_total_mbps", "bianchi_thp_mbps", "Throughput (Mbps)")]:
        n = np.array(sorted(df.n.unique()))
        m = np.array([mean_ci(g.get_group(k)[col])[0] for k in n])
        ci = np.array([mean_ci(g.get_group(k)[col])[1] for k in n])
        b = np.array([g.get_group(k)[bcol].iloc[0] for k in n])
        ax.plot(n, b, color=INK2, lw=1.0, label="Bianchi model")
        ax.errorbar(n, m, yerr=ci, fmt="o", color=STYLE["S4"][0], ms=3.5, capsize=1.5, lw=0.8,
                    label="Simulation (95% CI)")
        ax.set_xlabel("Stations N")
        ax.set_ylabel(ylab)
    fig.tight_layout(w_pad=1.0)
    _fig_legend(fig, axes[0], 2)
    _save(fig, out, "fig3_e1_validation")


# ------------------------------------------------------------------------- E2
def plot_e2(df, out):
    metrics = [("all.delay_p95_ms", "95th pct. delay (ms)"), ("all.thp_total_mbps", "Throughput (Mbps)"),
               ("all.collision_rate", "Collision rate")]
    schemes = [s for s in ["S0", "S1", "S3", "S4"] if s in set(df.scheme)]
    fig, axes = plt.subplots(1, 3, figsize=(COL_W, 1.55))
    for ax, (col, lab) in zip(axes, metrics):
        for i, s in enumerate(schemes):
            m, ci = mean_ci(df[df.scheme == s][col])
            ax.bar(i, m, yerr=ci, width=0.7, color=STYLE[s][0], edgecolor="white", linewidth=0.6,
                   error_kw=dict(lw=0.7, capsize=1.5, ecolor=INK))
        ax.set_xticks(range(len(schemes)), schemes)
        ax.set_title(lab)
        ax.grid(axis="x", visible=False)
    fig.tight_layout(w_pad=0.6)
    _save(fig, out, "figA_e2_reproduction")


# ------------------------------------------------------------------------- E3
def plot_e3(cdf, out):
    fig, axes = plt.subplots(1, 2, figsize=(COL_W, 1.9), sharey=True)
    for ax, grp, title in [(axes[0], "legacy", "(a) Legacy stations"), (axes[1], "learning", "(b) Learning stations")]:
        for s in ["S0", "S1", "S2", "S3", "S4"]:
            d = cdf[(cdf.scheme == s) & (cdf.group == grp)]
            if d.empty:
                continue
            ccdf = 1 - d.q.values
            keep = ccdf > 0
            c, ls, _ = STYLE[s]
            ax.plot(d.delay_ms.values[keep], ccdf[keep], color=c, ls=ls, lw=1.6 if s == "S4" else 1.1,
                    label=s)
        ax.set_xscale("log")
        ax.set_yscale("log")
        ax.set_ylim(1e-3, 1.05)
        ax.axhline(0.05, color=INK2, lw=0.5, ls=":")
        ax.axhline(0.01, color=INK2, lw=0.5, ls=":")
        ax.set_title(title)
        ax.set_xlabel("Delay (ms)")
    axes[0].set_ylabel("P(delay > x)")
    axes[0].text(axes[0].get_xlim()[0] * 1.1, 0.055, "p95", fontsize=5.5, color=INK2)
    axes[0].text(axes[0].get_xlim()[0] * 1.1, 0.011, "p99", fontsize=5.5, color=INK2)
    axes[1].legend(loc="lower left", ncol=1)
    fig.tight_layout(w_pad=0.5)
    _save(fig, out, "fig4_e3_delay_ccdf")


# ------------------------------------------------------------------------- E4
def plot_e4(df, out):
    fig, axes = plt.subplots(1, 2, figsize=(COL_W, 1.8))
    for ax, grp, title in [(axes[0], "legacy", "(a) Legacy stations"), (axes[1], "learning", "(b) Learning stations")]:
        col = f"{grp}.delay_p99_ms"
        for s in ["S0", "S1", "S3", "S4"]:
            d = df[df.scheme == s]
            rows = [(k, *mean_ci(g[col])) for k, g in d.groupby("rho")]
            rows = [r for r in rows if not np.isnan(r[1])]
            if not rows:
                continue
            x, m, ci = map(np.array, zip(*rows))
            c, ls, mk = STYLE[s]
            ax.errorbar(x, m, yerr=ci, color=c, ls=ls, marker=mk, capsize=1.5, lw=1.6 if s == "S4" else 1.1,
                        elinewidth=0.6, label=s)
        ax.set_title(title)
        ax.set_xlabel("Learning fraction ρ")
        ax.set_ylim(bottom=0)
    axes[0].set_ylabel("99th pct. delay (ms)")
    fig.tight_layout(w_pad=0.8)
    _fig_legend(fig, axes[0], 4)
    _save(fig, out, "fig5_e4_coexistence")


# ------------------------------------------------------------------------- E5
def plot_e5(e3, e5, out):
    df = pd.concat([e3, e5]) if e5 is not None else e3
    fig, axes = plt.subplots(1, 2, figsize=(COL_W, 1.9), gridspec_kw=dict(width_ratios=[1, 1.25]))
    ax = axes[0]
    order = [s for s in ["S0", "S1", "S2", "S3", "S4", "S4@0.6", "S4@0.7"] if s in set(df.scheme)]
    for i, s in enumerate(order):
        m, ci = mean_ci(df[df.scheme == s]["learning.backoff_ratio"])
        ax.bar(i, m, yerr=ci, width=0.7, color=STYLE[s][0], edgecolor="white", linewidth=0.6,
               error_kw=dict(lw=0.7, capsize=1.5, ecolor=INK))
    ax.axhline(0.5, color=INK, lw=0.7, ls="--")
    ax.text(1, 0.53, "BEB = 0.5", ha="center", va="bottom", fontsize=5.5, color=INK)
    ax.set_xticks(range(len(order)), [s.replace("S4@", "S4/") for s in order], rotation=45, ha="right")
    ax.set_ylabel("Backoff ratio (learning)")
    ax.set_title("(a) Fairness metric")
    ax.grid(axis="x", visible=False)

    ax = axes[1]
    base = df[df.scheme == "S0"]
    b_leg = base["legacy.delay_p95_ms"].mean()
    b_lrn = base["learning.delay_p95_ms"].mean()
    for s in order[1:]:
        d = df[df.scheme == s]
        x = 100 * (d["legacy.delay_p95_ms"].mean() / b_leg - 1)
        y = 100 * (d["learning.delay_p95_ms"].mean() / b_lrn - 1)
        c, _, mk = STYLE[s]
        ax.scatter(x, y, color=c, marker=mk, s=22, zorder=3, edgecolor="white", linewidth=0.5)
        ax.annotate(s.replace("S4@", "S4/"), (x, y), xytext=(3, 3), textcoords="offset points", fontsize=5.5,
                    color=INK)
    ax.axhline(0, color=INK2, lw=0.6)
    ax.axvline(0, color=INK2, lw=0.6)
    ax.set_xlabel("Legacy p95 change vs. S0 (%)")
    ax.set_ylabel("Learning p95 change vs. S0 (%)")
    ax.set_title("(b) Gain vs. harm")
    fig.tight_layout(w_pad=0.8)
    _save(fig, out, "fig6_e5_fairness")


# ------------------------------------------------------------------------- E6
def plot_e6(ts, out):
    fig, axes = plt.subplots(1, 2, figsize=(COL_W, 1.8), sharey=True)
    t_join = ts["t_join_s"].iloc[0]
    for ax, grp, title in [(axes[0], "legacy", "(a) Legacy stations"), (axes[1], "learning", "(b) Learning stations")]:
        col = f"{grp}_p95_ms"
        for s in ["S0", "S2", "S4"]:
            d = ts[ts.scheme == s].groupby("t_s")[col].mean().rolling(4, min_periods=1).mean()
            c, ls, _ = STYLE[s]
            ax.plot(d.index, d.values, color=c, ls=ls, lw=1.6 if s == "S4" else 1.1, label=s)
        ax.axvline(t_join, color=INK, lw=0.6, ls="--")
        ax.text(t_join, 0.98, " 4 stations join", transform=ax.get_xaxis_transform(),
                fontsize=5.5, va="top", color=INK)
        ax.set_title(title)
        ax.set_xlabel("Time (s)")
    axes[0].set_ylabel("95th pct. delay (ms), 2 s avg.")
    fig.tight_layout(w_pad=0.5)
    _fig_legend(fig, axes[0], 3)
    _save(fig, out, "fig7_e6_load_change")


def make_all(results):
    _style()
    r = Path(results)
    read = lambda n: pd.read_csv(r / n) if (r / n).exists() else None
    if (d := read("e1.csv")) is not None:
        plot_e1(d, r)
    if (d := read("e2.csv")) is not None:
        plot_e2(d, r)
    if (d := read("e3_cdf.csv")) is not None:
        plot_e3(d, r)
    if (d := read("e4.csv")) is not None:
        plot_e4(d, r)
    if (d := read("e3.csv")) is not None:
        plot_e5(d, read("e5.csv"), r)
    if (d := read("e6_timeseries.csv")) is not None:
        plot_e6(d, r)
