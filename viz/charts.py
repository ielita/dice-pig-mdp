"""Grafik hasil eksperimen Pig: win-rate, konvergensi VI, learning curve Q.

Membaca CSV dari experiments/results/ dan menghasilkan plot matplotlib.

Usage:
    python -m viz.charts              # tampilkan interaktif
    python -m viz.charts --save       # simpan PNG ke figures/
"""

import argparse
import os
import sys

import matplotlib
import numpy as np
import pandas as pd

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

RESULTS_DIR = os.path.join(os.path.dirname(__file__), "..", "experiments", "results")
FIGURES_DIR = os.path.join(os.path.dirname(__file__), "..", "figures")


def plot_winrate_bar(ax):
    """Bar chart win-rate keseluruhan dari round-robin tournament."""
    path = os.path.join(RESULTS_DIR, "tournament_winrate.csv")
    df = pd.read_csv(path).dropna()

    colors = ["#3b82f6", "#10b981", "#f59e0b", "#ef4444"]
    bars = ax.bar(df["policy"].values, df["win_rate"].values, color=colors[:len(df)])

    # label persentase di atas bar
    for bar, wr in zip(bars, df["win_rate"]):
        ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.01,
                "{:.1f}%".format(wr * 100), ha="center", va="bottom", fontsize=9)

    ax.set_ylabel("Win-rate")
    ax.set_title("Round-Robin Win-Rate")
    ax.set_ylim(0, 1.0)
    ax.tick_params(axis="x", rotation=15)


def plot_h2h_heatmap(ax):
    """Heatmap head-to-head win-rate matrix."""
    path = os.path.join(RESULTS_DIR, "tournament_h2h.csv")
    df = pd.read_csv(path, index_col=0)

    # isi NaN diagonal dengan 0.5
    data = df.fillna(0.5).values
    names = list(df.index)

    im = ax.imshow(data, cmap="RdYlGn", vmin=0, vmax=1)

    ax.set_xticks(range(len(names)))
    ax.set_yticks(range(len(names)))
    ax.set_xticklabels(names, fontsize=7, rotation=30, ha="right")
    ax.set_yticklabels(names, fontsize=7)
    ax.set_title("Head-to-Head (baris vs kolom)")

    # anotasi sel
    for r in range(len(names)):
        for c in range(len(names)):
            v = data[r, c]
            color = "white" if abs(v - 0.5) > 0.25 else "black"
            ax.text(c, r, "{:.0f}%".format(v * 100), ha="center", va="center",
                    fontsize=8, color=color)

    return im


def plot_vi_convergence(ax):
    """Kurva konvergensi Value Iteration (max delta vs iterasi)."""
    path = os.path.join(RESULTS_DIR, "vi_convergence.csv")
    df = pd.read_csv(path).dropna()

    ax.semilogy(df["iteration"].values, df["max_delta"].values, linewidth=1.5, color="#3b82f6")
    ax.set_xlabel("Iterasi")
    ax.set_ylabel("Max |delta|")
    ax.set_title("Konvergensi Value Iteration")
    ax.axhline(1e-9, color="red", linestyle="--", linewidth=0.8, label="epsilon=1e-9")
    ax.legend(fontsize=8)
    ax.grid(True, alpha=0.3)


def plot_q_learning_curve(ax):
    """Learning curve Q-Learning: agreement dan win-rate vs episode."""
    path = os.path.join(RESULTS_DIR, "q_learning_curve.csv")
    df = pd.read_csv(path).dropna()

    # dual y-axis: agreement (kiri) dan win-rate vs optimal (kanan)
    color1, color2 = "#3b82f6", "#ef4444"

    ax.set_xlabel("Episode training")
    ax.set_xscale("log")

    ln1 = ax.plot(df["episodes"].values, df["agreement_pct"].values,
                  "o-", color=color1, label="Agreement (%)", markersize=4)
    ax.set_ylabel("Agreement dengan optimal (%)", color=color1)
    ax.tick_params(axis="y", labelcolor=color1)

    ax2 = ax.twinx()
    ln2 = ax2.plot(df["episodes"].values, df["win_rate_vs_optimal"].values,
                   "s-", color=color2, label="Win-rate vs optimal (%)", markersize=4)
    ax2.set_ylabel("Win-rate vs optimal (%)", color=color2)
    ax2.tick_params(axis="y", labelcolor=color2)

    # gabungkan legend
    lns = ln1 + ln2
    labs = [l.get_label() for l in lns]
    ax.legend(lns, labs, fontsize=7, loc="lower right")
    ax.set_title("Q-Learning Learning Curve")
    ax.grid(True, alpha=0.3)


def make_all(save=False):
    """Buat semua chart."""
    import matplotlib.pyplot as plt

    if save:
        matplotlib.use("Agg")
    os.makedirs(FIGURES_DIR, exist_ok=True)

    # --- Figure 1: win-rate bar + h2h heatmap ---
    fig1, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 5))
    plot_winrate_bar(ax1)
    plot_h2h_heatmap(ax2)
    fig1.tight_layout()
    if save:
        p = os.path.join(FIGURES_DIR, "tournament_results.png")
        fig1.savefig(p, dpi=150)
        print("  -> {}".format(p))
        plt.close(fig1)

    # --- Figure 2: VI convergence ---
    fig2, ax3 = plt.subplots(figsize=(8, 4))
    plot_vi_convergence(ax3)
    fig2.tight_layout()
    if save:
        p = os.path.join(FIGURES_DIR, "vi_convergence.png")
        fig2.savefig(p, dpi=150)
        print("  -> {}".format(p))
        plt.close(fig2)

    # --- Figure 3: Q-learning curve ---
    fig3, ax4 = plt.subplots(figsize=(8, 4))
    plot_q_learning_curve(ax4)
    fig3.tight_layout()
    if save:
        p = os.path.join(FIGURES_DIR, "q_learning_curve.png")
        fig3.savefig(p, dpi=150)
        print("  -> {}".format(p))
        plt.close(fig3)

    if not save:
        plt.show()


def main():
    parser = argparse.ArgumentParser(description="Charts eksperimen Pig")
    parser.add_argument("--save", action="store_true",
                        help="simpan PNG ke figures/")
    args = parser.parse_args()
    make_all(save=args.save)


if __name__ == "__main__":
    main()
