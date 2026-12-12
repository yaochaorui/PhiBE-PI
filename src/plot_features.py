"""Feature misspecification. Keep nonconverged policies as hollow markers."""

import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

COLORS = {"PhiBE": "#0072B2", "BE": "#D55E00"}
MARKERS = {"PhiBE": "o", "BE": "s"}
LABELS = {"PhiBE": "PhiBE-PI", "BE": "BE-PI"}
DASH = (0, (3.2, 1.8))
plt.rcParams.update(
    {
        "font.family": "DejaVu Sans",
        "font.size": 9,
        "axes.labelsize": 9,
        "axes.titlesize": 9.5,
        "xtick.labelsize": 8.5,
        "ytick.labelsize": 8.5,
        "legend.fontsize": 9,
        "axes.linewidth": 0.6,
        "grid.color": "#e4e7eb",
        "grid.linewidth": 0.5,
        "pdf.fonttype": 42,
    }
)
COARSE = 8
CASES = (
    (("action", COARSE, None), "Coarse $g$", "feature error in action part only"),
    (("state", COARSE, None), "Coarse $c$", "feature error in state part only"),
    (("mixed", COARSE, 45.0), "Shared", "features shared by both parts"),
)
ROWS = (
    ("Critic: relative\nerror of $g$ at $\\pi^*$", (1e-4, 4)),
    ("Policy error\nafter policy iteration", (1e-3, 1.5)),
)


def plot(data, folder):
    rows = data["rows"]
    index = {(r["kind"], r["coarse"], r["angle"], r["dt"], r["method"]): r for r in rows}
    dts = sorted({r["dt"] for r in rows}, reverse=True)
    fig, axes = plt.subplots(2, 3, figsize=(6.5, 3.55), sharex="col", sharey="row")
    for col, (case, title, subtitle) in enumerate(CASES):
        for row, (label, limits) in enumerate(ROWS):
            ax = axes[row, col]
            ax.set_xscale("log")
            ax.set_yscale("log")
            ax.set_ylim(*limits)
            ax.grid(True, which="major")
            ax.set_axisbelow(True)
            ax.tick_params(length=2.5, width=0.6)
            for method in ("PhiBE", "BE"):
                got = [index[(*case, dt, method)] for dt in dts]
                style = dict(color=COLORS[method], zorder=3 if method == "PhiBE" else 4)
                if row == 0:
                    ax.plot(
                        dts,
                        [r["best_action_l2"] / r["q_action_l2"] for r in got],
                        linewidth=1.3,
                        linestyle=DASH,
                        **style,
                    )
                    xs, ys = dts, [r["galerkin_action_l2"] / r["q_action_l2"] for r in got]
                else:
                    xs = dts
                    ys = [
                        r["pi_action_error_vs_native"]
                        if r.get("pi_converged", False)
                        else float("nan")
                        for r in got
                    ]
                ax.plot(
                    xs,
                    ys,
                    linewidth=1.7,
                    marker=MARKERS[method],
                    markersize=4.2,
                    markeredgecolor="white",
                    markeredgewidth=0.6,
                    **style,
                )
                if row == 1:
                    for r in got:
                        if not r.get("pi_converged", False):
                            print(
                                "Retained the reported nonconverged PI point",
                                case,
                                r["dt"],
                                method,
                                "policy error",
                                r["pi_action_error_vs_native"],
                            )
                            ax.plot(
                                r["dt"],
                                r["pi_action_error_vs_native"],
                                linestyle="none",
                                marker=MARKERS[method],
                                markersize=5,
                                markerfacecolor="white",
                                markeredgecolor=COLORS[method],
                                markeredgewidth=1.2,
                                zorder=style["zorder"] + 1,
                            )
            if col == 0:
                ax.set_ylabel(label)
                ax.text(
                    0.05,
                    0.92,
                    "curves coincide",
                    transform=ax.transAxes,
                    fontsize=8,
                    color="#444444",
                    va="top",
                )
            if row == 0 and col == 1:
                ax.text(
                    0.05,
                    0.92,
                    "dashed curves coincide",
                    transform=ax.transAxes,
                    fontsize=8,
                    color="#444444",
                    va="top",
                )
            if row == 0:
                ax.set_title(f"{title}\n", pad=1)
                ax.text(
                    0.5,
                    1.035,
                    subtitle,
                    transform=ax.transAxes,
                    fontsize=7.6,
                    color="#444444",
                    ha="center",
                )
            else:
                ax.set_xlabel("Time step $\\Delta t$")
    handles = [
        Line2D(
            [],
            [],
            color=COLORS[m],
            marker=MARKERS[m],
            markersize=4.2,
            markeredgecolor="white",
            markeredgewidth=0.6,
            linewidth=1.7,
            label=LABELS[m],
        )
        for m in ("PhiBE", "BE")
    ]
    handles += [
        Line2D([], [], color="#333333", linewidth=1.7, label="Galerkin solution"),
        Line2D([], [], color="#333333", linewidth=1.3, linestyle=DASH, label="Best approximation"),
    ]
    fig.legend(
        handles=handles,
        loc="upper center",
        ncol=4,
        frameon=False,
        handlelength=2.6,
        columnspacing=1.8,
        bbox_to_anchor=(0.54, 1.005),
    )
    fig.subplots_adjust(left=0.125, right=0.99, bottom=0.13, top=0.80, wspace=0.09, hspace=0.13)
    fig.savefig(folder / "feature-misspecification.pdf")
    fig.savefig(folder / "feature-misspecification.png", dpi=300)
    plt.close(fig)
