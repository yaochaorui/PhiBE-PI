"""LQR gain errors with one sample SD for the total error."""

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D

COLORS = {"phibe": "#0072B2", "be": "#D55E00"}
MARKERS = {"phibe": "o", "be": "s"}
plt.rcParams.update(
    {
        "font.family": "DejaVu Sans",
        "font.size": 9,
        "axes.labelsize": 9,
        "axes.titlesize": 9,
        "xtick.labelsize": 8,
        "ytick.labelsize": 8,
        "legend.fontsize": 8.5,
        "axes.linewidth": 0.6,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "grid.color": "#e4e7eb",
        "grid.linewidth": 0.5,
        "lines.linewidth": 1.4,
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
        "savefig.pad_inches": 0.025,
    }
)


def base(ax):
    ax.set_axisbelow(True)
    ax.grid(axis="y", which="major")
    ax.tick_params(width=0.6, length=3, pad=2)


def legend(fig, components=False):
    handles = [
        Line2D([], [], color=COLORS[m], marker=MARKERS[m], markersize=3.5, label=n)
        for m, n in [("phibe", "PhiBE-PI"), ("be", "BE-PI")]
    ]
    if components:
        handles += [
            Line2D([], [], color="#444444", ls=ls, label=n)
            for ls, n in [("-", "Total"), ("--", "Statistical"), ("-.", "Discretization")]
        ]
    fig.legend(
        handles=handles,
        loc="upper center",
        bbox_to_anchor=(0.53, 1),
        ncol=len(handles),
        frameon=False,
        columnspacing=1.25,
        handlelength=2.3,
    )


def save(fig, name, out):
    fig.savefig(out / (name + ".pdf"), bbox_inches="tight")
    fig.savefig(out / (name + ".png"), bbox_inches="tight", dpi=300)
    plt.close(fig)


def plot(data, out):
    assert data["run_profile"]["pi_trials"] == 200 and data["run_profile"]["pi_n"] == 2000000
    fig, axs = plt.subplots(1, 2, figsize=(6.5, 2.65))
    fig.subplots_adjust(left=0.10, right=0.985, bottom=0.18, top=0.77, wspace=0.34)
    legend(fig, True)
    for ax, key, xkey, title, label in zip(
        axs,
        ["beta_sweep", "dt_sweep"],
        ["beta", "dt"],
        [r"(a) Discount sweep ($\Delta t=1$)", r"(b) Step-size sweep ($\beta=0.5$)"],
        [r"$\beta$", r"$\Delta t$"],
    ):
        rows = data["policy_iteration"][key]
        base(ax)
        for method, source in [("phibe", "phibe"), ("be", "bellman")]:
            for component, ls in [("total", "-"), ("statistical", "--"), ("floor", "-.")]:
                x = [r[xkey] for r in rows]
                y = [
                    r["methods"][source][component]
                    if component == "floor"
                    else r["methods"][source][component]["mean"]
                    for r in rows
                ]
                if component == "total":
                    summaries = [r["methods"][source][component] for r in rows]
                    assert all(r["count"] == 200 for r in summaries)
                    # Recover trial-to-trial sample SD from the saved standard error.
                    sd = np.array([r["se"] * np.sqrt(r["count"]) for r in summaries])
                    lower = np.asarray(y) - sd
                    upper = np.asarray(y) + sd
                    assert np.isfinite(sd).all() and (sd >= 0).all() and (lower > 0).all()
                    ax.fill_between(
                        x, lower, upper, color=COLORS[method], alpha=0.16, linewidth=0, zorder=1
                    )
                ax.loglog(
                    x,
                    y,
                    color=COLORS[method],
                    ls=ls,
                    marker=MARKERS[method] if component == "total" else None,
                    markersize=3,
                )
        ax.set(title=title, xlabel=label, ylabel="Mean gain error")
    save(fig, "lqr_pi_scaling", out)
