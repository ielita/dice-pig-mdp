"""Heatmap kebijakan optimal (roll vs hold) untuk permainan Pig.

Sumbu x = skor permanen saya (i), sumbu y = turn total (k).
Warna: biru = roll, oranye = hold.
Satu heatmap per nilai skor lawan (j).

Dua mode:
  1. Interaktif: slider matplotlib untuk mengubah j secara live.
  2. Batch: simpan beberapa slice j sebagai PNG ke figures/.

Usage:
    python -m viz.policy_heatmap                  # interaktif
    python -m viz.policy_heatmap --save            # simpan PNG
    python -m viz.policy_heatmap --save --q        # juga Q-learning
"""

import argparse
import os
import sys

import matplotlib
import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))


def load_policies():
    """Load tabel policy optimal (VI) dan Q-learning."""
    from src.policies.value_iteration import OptimalPolicy
    from src.policies.q_learning import QPolicy, HOLD, ROLL

    vi_path = OptimalPolicy.default_path()
    vi_pol = np.load(vi_path)["policy"]  # (100,100,100) int8, 1=hold

    q_path = QPolicy.default_path()
    if os.path.exists(q_path):
        Q = np.load(q_path)["Q"]
        q_pol = (Q[:, :, :, HOLD] >= Q[:, :, :, ROLL]).astype(np.int8)
        q_pol[:, :, 0] = 0  # force roll at k=0
    else:
        q_pol = None

    return vi_pol, q_pol


def plot_heatmap(ax, policy, j, title=""):
    """Teken heatmap satu slice j pada axes yang diberikan."""
    G = policy.shape[0]
    # slice: policy[i, j, k] untuk semua i dan k
    # transpos agar x=i, y=k (imshow baris=y dari atas)
    img = policy[:, j, :].T  # shape (100, 100), baris=k, kolom=i

    # potong ke area yang relevan (k hanya sampai ~goal-i)
    # tapi tampilkan penuh, biarkan terminal state terlihat
    from matplotlib.colors import ListedColormap
    cmap = ListedColormap(["#3b82f6", "#f97316"])  # biru=roll(0), oranye=hold(1)

    ax.clear()
    ax.imshow(img, origin="lower", aspect="auto", cmap=cmap,
              vmin=0, vmax=1, extent=[0, G, 0, G])
    ax.set_xlabel("Skor saya (i)")
    ax.set_ylabel("Turn total (k)")
    ax.set_title("{} (j={})".format(title, j))

    # garis batas i+k=100 (zona terminal)
    xs = np.arange(0, G + 1)
    ax.plot(xs, G - xs, "w--", linewidth=1, alpha=0.7, label="i+k=100")
    ax.set_xlim(0, G)
    ax.set_ylim(0, 50)  # k jarang di atas 50


def interactive(vi_pol, q_pol=None):
    """Tampilkan heatmap interaktif dengan slider j."""
    import matplotlib.pyplot as plt
    from matplotlib.widgets import Slider

    ncols = 2 if q_pol is not None else 1
    fig, axes = plt.subplots(1, ncols, figsize=(7 * ncols, 5))
    if ncols == 1:
        axes = [axes]
    plt.subplots_adjust(bottom=0.18)

    # slider j
    ax_slider = plt.axes([0.15, 0.05, 0.7, 0.03])
    slider = Slider(ax_slider, "Skor lawan (j)", 0, 99, valinit=0, valstep=1)

    def update(val):
        j = int(slider.val)
        plot_heatmap(axes[0], vi_pol, j, title="Optimal (VI)")
        if q_pol is not None:
            plot_heatmap(axes[1], q_pol, j, title="Q-Learning")
        fig.canvas.draw_idle()

    slider.on_changed(update)
    update(0)
    plt.show()


def save_slices(vi_pol, q_pol=None, out_dir="figures", j_values=None):
    """Simpan heatmap untuk beberapa nilai j sebagai PNG."""
    import matplotlib.pyplot as plt

    matplotlib.use("Agg")  # backend non-interaktif
    os.makedirs(out_dir, exist_ok=True)

    if j_values is None:
        j_values = [0, 20, 40, 60, 80]

    for j in j_values:
        ncols = 2 if q_pol is not None else 1
        fig, axes = plt.subplots(1, ncols, figsize=(7 * ncols, 5))
        if ncols == 1:
            axes = [axes]

        plot_heatmap(axes[0], vi_pol, j, title="Optimal (VI)")
        if q_pol is not None:
            plot_heatmap(axes[1], q_pol, j, title="Q-Learning")

        plt.tight_layout()
        path = os.path.join(out_dir, "heatmap_j{:02d}.png".format(j))
        fig.savefig(path, dpi=150)
        plt.close(fig)
        print("  -> {}".format(path))


def main():
    parser = argparse.ArgumentParser(description="Policy heatmap Pig")
    parser.add_argument("--save", action="store_true",
                        help="simpan PNG ke figures/ (non-interaktif)")
    parser.add_argument("--q", action="store_true",
                        help="tampilkan juga Q-learning policy")
    parser.add_argument("--j", type=int, nargs="*", default=None,
                        help="nilai j untuk slice (default: 0 20 40 60 80)")
    args = parser.parse_args()

    vi_pol, q_pol = load_policies()
    if not args.q:
        q_pol = None

    if args.save:
        matplotlib.use("Agg")
        save_slices(vi_pol, q_pol, j_values=args.j)
    else:
        interactive(vi_pol, q_pol)


if __name__ == "__main__":
    main()
