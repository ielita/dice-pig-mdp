"""Animasi satu pertandingan Pig step-by-step.

Menampilkan skor kedua pemain dan turn total bertambah/hangus
per lemparan dadu. Output: GIF, MP4, atau rangkaian frame PNG.

Usage:
    python -m viz.match_animation                # tampilkan interaktif
    python -m viz.match_animation --save         # simpan ke figures/
    python -m viz.match_animation --save --fmt gif
"""

import argparse
import os
import sys

import matplotlib
import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

FIGURES_DIR = os.path.join(os.path.dirname(__file__), "..", "figures")


def record_match(policy_a, policy_b, rng, goal=100):
    """Mainkan satu match dan catat setiap langkah.

    Returns:
        list of dict, setiap entry adalah satu event:
          step, player (0/1), action ("roll"/"hold"/"bust"),
          die (1-6 atau None), turn_total, scores (list 2)
    """
    from src.policies.base import Policy

    scores = [0, 0]
    policies = [policy_a, policy_b]
    current = 0
    events = []
    step = 0

    while max(scores) < goal:
        i = scores[current]
        j = scores[1 - current]
        k = 0
        policy = policies[current]

        # awal giliran
        events.append({
            "step": step, "player": current,
            "action": "start_turn", "die": None,
            "turn_total": 0,
            "scores": list(scores),
        })
        step += 1

        while True:
            die = int(rng.integers(1, 7))

            if die == 1:
                # bust
                events.append({
                    "step": step, "player": current,
                    "action": "bust", "die": die,
                    "turn_total": 0,
                    "scores": list(scores),
                })
                step += 1
                break

            k += die

            if i + k >= goal:
                # menang via roll
                scores[current] = i + k
                events.append({
                    "step": step, "player": current,
                    "action": "win", "die": die,
                    "turn_total": k,
                    "scores": list(scores),
                })
                step += 1
                break

            decision = policy.action(i, j, k)

            if decision == "hold":
                scores[current] = i + k
                events.append({
                    "step": step, "player": current,
                    "action": "hold", "die": die,
                    "turn_total": k,
                    "scores": list(scores),
                })
                step += 1
                break

            # roll dan lanjut
            events.append({
                "step": step, "player": current,
                "action": "roll", "die": die,
                "turn_total": k,
                "scores": list(scores),
            })
            step += 1

        current = 1 - current

    return events


def animate_match(events, policy_names, save=False, fmt="png", out_dir=None):
    """Buat animasi dari event list.

    fmt: "png" (frame terpisah), "gif", atau "mp4"
    """
    import matplotlib.pyplot as plt
    from matplotlib.patches import FancyBboxPatch

    if save:
        matplotlib.use("Agg")

    if out_dir is None:
        out_dir = FIGURES_DIR
    os.makedirs(out_dir, exist_ok=True)

    goal = 100
    n_frames = len(events)

    fig, axes = plt.subplots(2, 1, figsize=(10, 5), gridspec_kw={"height_ratios": [3, 1]})
    fig.subplots_adjust(hspace=0.35)

    def draw_frame(idx):
        """Gambar satu frame berdasarkan event ke-idx."""
        ev = events[idx]
        ax_main, ax_info = axes

        ax_main.clear()
        ax_info.clear()

        s0, s1 = ev["scores"]
        player = ev["player"]
        action = ev["action"]
        die = ev["die"]
        k = ev["turn_total"]

        # --- bar skor ---
        colors = ["#3b82f6", "#ef4444"]
        ax_main.barh([1, 0], [s0, s1], color=colors, height=0.5, alpha=0.8)

        # label skor di dalam bar
        for idx_p, (score, y) in enumerate([(s0, 1), (s1, 0)]):
            ax_main.text(max(score, 3), y,
                         "  {} ({})".format(score, policy_names[idx_p]),
                         va="center", fontsize=11, fontweight="bold")

        # turn total (pending points) sebagai bar transparan
        if action in ("roll", "hold", "win") and k > 0:
            base = ev["scores"][player]
            # base bisa sudah include k untuk hold/win, mundurkan
            if action in ("hold", "win"):
                base = base - k
            y_pos = 1 - player  # player 0 di y=1, player 1 di y=0
            ax_main.barh([y_pos], [k], left=[base], color=colors[player],
                         height=0.5, alpha=0.3, hatch="//")

        ax_main.set_xlim(0, goal + 10)
        ax_main.set_yticks([0, 1])
        ax_main.set_yticklabels(["P1 ({})".format(policy_names[1]),
                                  "P0 ({})".format(policy_names[0])])
        ax_main.axvline(goal, color="green", linestyle="--", linewidth=1.5, alpha=0.7)
        ax_main.set_xlabel("Skor")
        ax_main.set_title("Pig Match Animation  (step {}/{})".format(idx + 1, n_frames))

        # --- info panel ---
        ax_info.axis("off")
        player_label = "P{}".format(player)

        if action == "start_turn":
            txt = "{} memulai giliran".format(player_label)
            emoji = ""
        elif action == "roll":
            txt = "{} roll -> dadu {} | turn total = {}".format(player_label, die, k)
            emoji = "  [lanjut]"
        elif action == "bust":
            txt = "{} roll -> dadu 1 | BUST! Hilang semua poin giliran".format(player_label)
            emoji = "  [hangus]"
        elif action == "hold":
            txt = "{} roll -> dadu {} | hold di k={} | skor jadi {}".format(
                player_label, die, k, ev["scores"][player])
            emoji = "  [simpan]"
        elif action == "win":
            txt = "{} roll -> dadu {} | MENANG! skor = {}".format(
                player_label, die, ev["scores"][player])
            emoji = "  [selesai]"
        else:
            txt = str(action)
            emoji = ""

        ax_info.text(0.5, 0.5, txt + emoji, transform=ax_info.transAxes,
                     ha="center", va="center", fontsize=12,
                     bbox=dict(boxstyle="round,pad=0.3", facecolor="#f0f0f0"))

    if save and fmt in ("gif", "mp4"):
        # animasi via FuncAnimation
        from matplotlib.animation import FuncAnimation

        def init():
            pass

        def update(frame):
            draw_frame(frame)

        anim = FuncAnimation(fig, update, frames=n_frames,
                             init_func=init, repeat=False)

        if fmt == "gif":
            path = os.path.join(out_dir, "match_animation.gif")
            try:
                anim.save(path, writer="pillow", fps=2)
                print("  -> {}".format(path))
            except Exception as e:
                print("  GIF gagal ({}), fallback ke PNG frames".format(e))
                fmt = "png"
        elif fmt == "mp4":
            path = os.path.join(out_dir, "match_animation.mp4")
            try:
                anim.save(path, writer="ffmpeg", fps=2)
                print("  -> {}".format(path))
            except Exception as e:
                print("  MP4 gagal ({}), fallback ke PNG frames".format(e))
                fmt = "png"

        plt.close(fig)

    if save and fmt == "png":
        # simpan tiap frame sebagai PNG
        frames_dir = os.path.join(out_dir, "match_frames")
        os.makedirs(frames_dir, exist_ok=True)
        for i in range(n_frames):
            draw_frame(i)
            path = os.path.join(frames_dir, "frame_{:03d}.png".format(i))
            fig.savefig(path, dpi=100, bbox_inches="tight")
        plt.close(fig)
        print("  -> {} ({} frames)".format(frames_dir, n_frames))

    if not save:
        # mode interaktif: tampilkan frame per frame dengan pause
        import matplotlib.pyplot as plt
        for i in range(n_frames):
            draw_frame(i)
            plt.pause(0.5)
        plt.show()


def main():
    parser = argparse.ArgumentParser(description="Animasi match Pig")
    parser.add_argument("--save", action="store_true",
                        help="simpan ke figures/")
    parser.add_argument("--fmt", choices=["png", "gif", "mp4"], default="gif",
                        help="format output (default: gif)")
    parser.add_argument("--seed", type=int, default=42,
                        help="random seed (default: 42)")
    args = parser.parse_args()

    from src.policies.greedy import HoldAtK
    from src.policies.value_iteration import OptimalPolicy

    rng = np.random.default_rng(args.seed)
    h20 = HoldAtK(20)
    opt, _ = OptimalPolicy.load_or_solve()

    policy_names = [opt.name, h20.name]
    events = record_match(opt, h20, rng)
    print("Recorded {} events".format(len(events)))

    animate_match(events, policy_names, save=args.save, fmt=args.fmt)


if __name__ == "__main__":
    main()
