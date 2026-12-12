"""Analytic action densities for the coverage illustration."""

import matplotlib.pyplot as plt
import numpy as np


def plot(out):
    plt.rcParams.update(
        {
            "font.family": "serif",
            "font.serif": ["STIXGeneral"],
            "mathtext.fontset": "stix",
            "font.size": 10,
            "axes.labelsize": 10,
            "xtick.labelsize": 9,
            "ytick.labelsize": 9,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "pdf.fonttype": 42,
        }
    )
    a = np.linspace(0, 1, 601)
    curves = [
        (np.ones_like(a), "#2463aa", "-", "$1$ (uniform)\n" + r"$(c_{\rm ac},q_{\rm ac})=(1,1)$"),
        (1.6 - 1.2 * a, "#d98a23", "--", "$1.6-1.2a$\n" + r"$(c_{\rm ac},q_{\rm ac})=(0.4,1)$"),
        (2 * (1 - a), "#279379", "-.", "$2(1-a)$\n" + r"$(c_{\rm ac},q_{\rm ac})=(1,2)$"),
        (3 * (1 - a) ** 2, "#9a5a9c", ":", "$3(1-a)^2$\n" + r"$(c_{\rm ac},q_{\rm ac})=(1,3)$"),
    ]
    fig, ax = plt.subplots(figsize=(3, 2.8), layout="constrained")
    handles = []
    for density, color, style, label in curves:
        (line,) = ax.plot(a, density, color=color, linestyle=style, linewidth=1.6, label=label)
        handles.append(line)
    ax.set(
        xlim=(0, 1), ylim=(0, 3.1), xlabel=r"Action $a$", ylabel=r"Conditional density $p(a\mid s)$"
    )
    ax.set_xticks([0, 0.5, 1], ["0", "0.5", "1"])
    ax.set_yticks([0, 1, 2, 3])
    ax.grid(alpha=0.14)
    ax.legend(
        handles=[handles[i] for i in [0, 2, 1, 3]],
        loc="lower center",
        bbox_to_anchor=(0.5, 1.03),
        ncol=2,
        frameon=False,
        fontsize=9.3,
        handlelength=1.5,
        handletextpad=0.45,
        columnspacing=0.8,
        labelspacing=0.5,
        borderaxespad=0,
    )
    fig.savefig(out / "action-coverage.pdf")
    fig.savefig(out / "action-coverage.png", dpi=300)
    plt.close(fig)
