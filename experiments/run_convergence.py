"""Kurva konvergensi Value Iteration dan learning curve Q-Learning.

Output:
  results/vi_convergence.csv    — iterasi, max_delta
  results/q_learning_curve.csv  — episodes, win_rate_vs_optimal, agreement_pct

Usage:
    python -m experiments.run_convergence [--q-max-episodes N] [--q-checkpoints K]
                                          [--eval-matches M] [--seed S]
"""

import argparse
import os
import sys
import time

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from src.game import play_match
from src.policies.value_iteration import solve_pig, OptimalPolicy
from src.policies.q_learning import (
    train_q_learning, QPolicy, _C_LIB, _train_python, GOAL, ROLL, HOLD
)
from src.policies.greedy import HoldAtK


def vi_convergence(out_dir):
    """Jalankan VI dengan record_deltas dan simpan ke CSV."""
    print("=== Value Iteration convergence ===")
    t0 = time.time()
    P, policy, iters, deltas = solve_pig(record_deltas=True)
    elapsed = time.time() - t0
    print("  {} iterasi dalam {:.1f}s".format(iters, elapsed))
    print("  P(0,0,0) = {:.6f}".format(P[0, 0, 0]))

    df = pd.DataFrame({
        "iteration": list(range(1, iters + 1)),
        "max_delta": deltas,
    })
    path = os.path.join(out_dir, "vi_convergence.csv")
    df.to_csv(path, index=False)
    print("  -> {}".format(path))
    return policy


def evaluate_q(Q, opt_policy, rng, n_eval):
    """Hitung win-rate dan agreement Q vs optimal."""
    qpol = QPolicy(Q=Q)

    # agreement
    q_pol = (Q[:, :, :, HOLD] >= Q[:, :, :, ROLL]).astype(np.int8)
    q_pol[:, :, 0] = 0  # force roll at k=0

    agree_n = total = 0
    for i in range(GOAL):
        nk = GOAL - i
        if nk < 1:
            continue
        agree_n += int(np.sum(q_pol[i, :, :nk] == opt_policy[i, :, :nk]))
        total += 100 * nk
    agreement = agree_n / total * 100

    # win-rate vs optimal
    opt = OptimalPolicy(policy_table=opt_policy)
    wins = 0
    for _ in range(n_eval):
        r = play_match(qpol, opt, rng)
        if r["winner"] == 0:
            wins += 1
    wr = wins / n_eval * 100

    return wr, agreement


def q_learning_curve(opt_policy, out_dir, max_episodes, n_checkpoints,
                     n_eval, seed):
    """Train Q-learning secara incremental, evaluasi di checkpoint."""
    print("\n=== Q-Learning learning curve ===")
    backend = "C" if _C_LIB is not None else "Python"
    print("  Backend: {}".format(backend))
    print("  Max episodes: {:,}".format(max_episodes))
    print("  Checkpoints: {}".format(n_checkpoints))

    # buat daftar checkpoint (log-spaced agar awal lebih rapat)
    checkpoints = list(np.unique(np.geomspace(
        1000, max_episodes, num=n_checkpoints
    ).astype(int)))
    # pastikan max_episodes ada di akhir
    if checkpoints[-1] != max_episodes:
        checkpoints = np.append(checkpoints, max_episodes)
    print("  Episodes di checkpoint: {}".format(list(checkpoints)))

    rng_eval = np.random.default_rng(seed + 1000)
    rows = []

    for ep in checkpoints:
        t0 = time.time()
        Q = train_q_learning(episodes=int(ep), seed=seed)
        train_time = time.time() - t0

        wr, agree = evaluate_q(Q, opt_policy, rng_eval, n_eval)
        print("  {:>10,} ep | train {:.1f}s | agree {:.1f}% | vs-optimal {:.1f}%".format(
            int(ep), train_time, agree, wr))

        rows.append({
            "episodes": int(ep),
            "train_time_s": round(train_time, 2),
            "agreement_pct": round(agree, 2),
            "win_rate_vs_optimal": round(wr, 2),
        })

    df = pd.DataFrame(rows)
    path = os.path.join(out_dir, "q_learning_curve.csv")
    df.to_csv(path, index=False)
    print("  -> {}".format(path))
    return df


def main():
    parser = argparse.ArgumentParser(
        description="Convergence experiments for VI and Q-Learning")
    parser.add_argument("--q-max-episodes", type=int, default=None,
                        help="max Q-learning episodes (default: 2M C / 200K Python)")
    parser.add_argument("--q-checkpoints", type=int, default=8,
                        help="jumlah checkpoint learning curve (default: 8)")
    parser.add_argument("--eval-matches", type=int, default=500,
                        help="match per evaluasi Q vs optimal (default: 500)")
    parser.add_argument("--seed", type=int, default=42,
                        help="random seed (default: 42)")
    args = parser.parse_args()

    if args.q_max_episodes is None:
        args.q_max_episodes = 2_000_000 if _C_LIB else 200_000

    out_dir = os.path.join(os.path.dirname(__file__), "results")
    os.makedirs(out_dir, exist_ok=True)

    # 1) VI convergence
    opt_policy = vi_convergence(out_dir)

    # 2) Q-Learning learning curve
    q_learning_curve(
        opt_policy, out_dir,
        max_episodes=args.q_max_episodes,
        n_checkpoints=args.q_checkpoints,
        n_eval=args.eval_matches,
        seed=args.seed,
    )

    print("\nDone.")


if __name__ == "__main__":
    main()
