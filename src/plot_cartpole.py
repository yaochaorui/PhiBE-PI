"""CartPole outcomes by deployment frequency and absolute-angle occupancy."""

import math

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import to_rgb
from matplotlib.lines import Line2D

RATIOS = (1, 10, 20, 50, 100)
METHODS = ("BE", "PhiBE")
LIMIT = math.pi / 15
COLORS = {"PhiBE": "#0072B2", "BE": "#D55E00"}
LABELS = {"PhiBE": "PhiBE-PI", "BE": "BE-PI"}


def method_handles():
    return [
        Line2D(
            [],
            [],
            color=COLORS[m],
            linewidth=1.3,
            marker="s" if m == "BE" else "o",
            markersize=3,
            markerfacecolor="white",
            markeredgewidth=0.7,
            label=LABELS[m],
        )
        for m in METHODS
    ]


def apply_style():
    plt.rcParams.update(
        {
            "font.family": "serif",
            "font.serif": ["STIXGeneral"],
            "mathtext.fontset": "stix",
            "font.size": 9,
            "axes.labelsize": 9,
            "xtick.labelsize": 8,
            "ytick.labelsize": 8,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.linewidth": 0.6,
            "pdf.fonttype": 42,
            "savefig.facecolor": "white",
        }
    )


def ratio_handles():
    return [
        Line2D([], [], color=color, linestyle=ls, linewidth=1.3, label=label)
        for color, ls, label in [("#aaaaaa", "--", r"$\rho=1$"), ("#555555", "-", r"$\rho=100$")]
    ]


def draw(ax, kind, data):
    ax.tick_params(length=2.5, width=0.6, pad=2)
    if kind == "occupancy":
        for curve in data["occupancy"]:
            color = np.array(to_rgb(COLORS[curve["method"]]))
            if curve["ratio"] == 1:
                color = 0.50 * color + 0.50
            ax.plot(
                curve["grid_rad"],
                curve["density"],
                color=color,
                linestyle="--" if curve["ratio"] == 1 else "-",
                linewidth=1.3,
            )
        ax.set_xlim(0, LIMIT)
        ax.set_ylim(bottom=0)
        ax.set_xticks([0, LIMIT / 2, LIMIT], ["0", r"$\pi/30$", r"$\pi/15$"])
        ax.set_xlabel(r"$|\theta|$ (rad)", labelpad=3)
        ax.set_ylabel("Occupancy density", labelpad=3)
    else:
        label = {
            "mean_reward_per_step": "Pre-failure mean reward",
            "mean_abs_angle": r"Mean $|\theta|$ (rad)",
            "mean_survival_time": "Mean survival time (s)",
        }[kind]
        lower, upper = [], []
        for method in METHODS:
            groups = [r for r in data["aggregate"] if r["method"] == method]
            x = [r["ratio"] for r in groups]
            y = np.array([r[kind] for r in groups])
            sd = np.array([r[kind + "_seed_sd"] for r in groups])
            ax.fill_between(x, y - sd, y + sd, color=COLORS[method], alpha=0.22, linewidth=0)
            ax.plot(
                x,
                y,
                color=COLORS[method],
                marker="s" if method == "BE" else "o",
                markersize=2.8,
                markerfacecolor="white",
                markeredgewidth=0.7,
                linewidth=1.3,
            )
            lower.extend(y - sd)
            upper.extend(y + sd)
        ax.set_xscale("log")
        ax.set_xticks(RATIOS, ["1", "10", "20", "50", "100"])
        ax.minorticks_off()
        ax.set_xlim(0.85, 117)
        ax.set_xlabel(r"Frequency ratio $\rho$", labelpad=3)
        ax.set_ylabel(label, labelpad=3)
        ymin = min(0, min(lower))
        ymax = max(upper)
        span = max(ymax - ymin, 0.01)
        ax.set_ylim(ymin - 0.025 * span if ymin < 0 else 0, ymax + 0.07 * span)
        ax.grid(axis="y", alpha=0.22, linewidth=0.5)


def plot(data, folder):
    apply_style()
    fig = plt.figure(figsize=(8.8, 2.4))
    for i, kind in enumerate(
        ("mean_reward_per_step", "mean_abs_angle", "mean_survival_time", "occupancy")
    ):
        ax = fig.add_axes([0.061 + i * 0.248, 0.22, 0.179, 0.56])
        draw(ax, kind, data)
        ax.text(-0.24, 1.10, f"({chr(97 + i)})", transform=ax.transAxes, fontsize=10)
    fig.legend(
        handles=method_handles(),
        loc="upper center",
        bbox_to_anchor=(0.39, 1.01),
        ncol=2,
        frameon=False,
        fontsize=9,
        handlelength=1.6,
        columnspacing=1.6,
    )
    fig.legend(
        handles=ratio_handles(),
        loc="upper center",
        bbox_to_anchor=(0.895, 1.01),
        ncol=2,
        frameon=False,
        fontsize=8.5,
        handlelength=1.4,
        columnspacing=0.8,
    )
    fig.savefig(folder / "cartpole-smooth-frequency-row.pdf", dpi=400)
    fig.savefig(folder / "cartpole-smooth-frequency-row.png", dpi=300)
    plt.close(fig)
