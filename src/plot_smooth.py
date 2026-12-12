"""Smooth-control policies, value gaps and iteration paths."""

import matplotlib.pyplot as plt
import numpy as np


def plot(out, folder):
    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "font.size": 9,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.titlesize": 9,
            "legend.fontsize": 7.5,
        }
    )
    fig, axes = plt.subplots(1, 3, figsize=(7.2, 2.65), constrained_layout=True)
    x = np.linspace(-np.pi, np.pi, 500)
    beta, q = out["beta"], 2 + np.sin(x)
    myopic = np.column_stack((beta * q * np.cos(x) - np.cos(x), beta * q * np.sin(x)))
    myopic /= np.linalg.norm(myopic, axis=1)[:, None]
    ax = axes[0]
    policies = out["learned_policy"]["trials"]
    assert len(policies) == out["trials"] == 100
    directions = np.asarray([r["direction"] for r in policies])
    assert np.allclose(np.linalg.norm(directions, axis=1), 1, atol=1e-12)
    learned = directions[:, 0, None] * np.cos(x) - directions[:, 1, None] * np.sin(x)
    mean_action, sd_action = learned.mean(axis=0), learned.std(axis=0, ddof=1)
    (target,) = [
        r
        for r in out["sampling"]
        if r["n"] == out["learned_policy"]["n"] and r["dt"] == out["learned_policy"]["dt"]
    ]
    assert np.isclose(np.mean([r["mean_gap"] for r in policies]), target["mean_gap"])
    ax.fill_between(
        x,
        mean_action - sd_action,
        mean_action + sd_action,
        color="#0072B2",
        alpha=0.20,
        linewidth=0,
    )
    ax.plot(
        x,
        mean_action,
        color="#0072B2",
        marker="o",
        markevery=45,
        markersize=3,
        markerfacecolor="white",
        label="PhiBE-PI (mean)",
    )
    ax.plot(x, np.cos(x), "--", color="black", linewidth=1.1, label="Analytic optimum")
    ax.plot(x, myopic[:, 0], ":", color=".5", linewidth=1.2, label="Myopic")
    ax.set(xlabel="State $x$", ylabel="First action $a_1$", title="(a) Learned policy")
    ax.set_xticks([-3, 0, 3])
    ax.set_yticks([-1, 0, 1])
    ax.legend(
        loc="lower center", handlelength=1.3, handletextpad=0.4, borderpad=0.3, framealpha=0.95
    )
    ax = axes[1]
    for n in out["ns"]:
        rows = [r for r in out["sampling"] if r["n"] == n]
        xx = np.array([r["dt"] for r in rows])
        yy = np.array([r["mean_gap"] for r in rows])
        se = np.array([r["gap_se"] for r in rows])
        (line,) = ax.loglog(xx, yy, "o-", markersize=3, label=f"$n={n:,}$")
        ax.fill_between(
            xx,
            np.maximum(yy - 1.96 * se, 1e-12),
            yy + 1.96 * se,
            color=line.get_color(),
            alpha=0.12,
        )
    ax.axhline(out["baselines"]["myopic"]["mean_gap"], color=".35", linestyle="--", label="Myopic")
    pops = out["population"][1:]
    ax.loglog(
        [r["dt"] for r in pops],
        [r["mean_gap"] for r in pops],
        ":",
        color="black",
        label="Population PI",
    )
    ax.set(
        xlabel=r"Interval $\Delta t$",
        ylabel="Mean value gap",
        title="(b) Sampling interval",
        ylim=(1e-8, 2),
    )
    ax.set_xticks([1e-4, 1e-2, 1])
    ax.set_yticks([1e-8, 1e-6, 1e-4, 1e-2, 1])
    ax.legend(loc="lower left")
    ax = axes[2]
    ax.semilogy(out["iteration_mean_gaps"], "o-", markersize=3, label="PhiBE-PI")
    ax.semilogy(
        np.maximum(out["population_iteration_gaps_dt0"], 1e-14), "--", label="Exact-generator PI"
    )
    ax.axhline(out["baselines"]["myopic"]["mean_gap"], color=".35", linestyle="--", label="Myopic")
    ax.set(
        xlabel="PI iteration",
        ylabel="Mean value gap",
        title="(c) Policy iteration",
        ylim=(1e-9, 3),
        xlim=(0, 12),
    )
    ax.set_xticks([0, 4, 8, 12])
    ax.set_yticks([1e-8, 1e-6, 1e-4, 1e-2, 1])
    ax.legend(loc="lower right")
    fig.savefig(folder / "smooth_control_performance.pdf")
    fig.savefig(folder / "smooth_control_performance.png", dpi=300)
    plt.close(fig)
