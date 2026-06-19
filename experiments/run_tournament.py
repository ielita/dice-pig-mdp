"""Round-robin tournament antara semua policy Pig.

Membangun 4 policy (hold-at-20, score-aware-greedy, optimal-vi, q-learning),
lalu menjalankan round-robin dan menyimpan hasilnya ke CSV.

Usage:
    python -m experiments.run_tournament [--matches N] [--seed S]
"""

import argparse
import os
import sys
import time

import numpy as np
import pandas as pd
try:
    from tqdm import tqdm
except ImportError:
    def tqdm(it, **kw):
        return it

# pastikan root project di sys.path
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from src.game import play_match
from src.policies.greedy import HoldAtK, ScoreAwareGreedy
from src.policies.value_iteration import OptimalPolicy
from src.policies.q_learning import QPolicy
from src.tournament import run_series
from src.metrics import win_rate, avg_turns, head_to_head_table


def run_series_tqdm(policy_a, policy_b, n_matches, rng, swap_first=True):
    """run_series dengan progress bar per match."""
    records = []
    for mid in tqdm(range(n_matches),
                    desc="{} vs {}".format(policy_a.name, policy_b.name),
                    leave=False):
        if swap_first and mid >= n_matches // 2:
            pa, pb = policy_b, policy_a
            swapped = True
        else:
            pa, pb = policy_a, policy_b
            swapped = False

        result = play_match(pa, pb, rng)

        if not swapped:
            winner_name = policy_a.name if result["winner"] == 0 else policy_b.name
            sa, sb = result["scores"]
            ta, tb = result["turns"]
        else:
            winner_name = policy_b.name if result["winner"] == 0 else policy_a.name
            sb, sa = result["scores"]
            tb, ta = result["turns"]

        records.append({
            "match_id": mid,
            "first": pa.name,
            "winner": winner_name,
            "score_a": sa,
            "score_b": sb,
            "turns_a": ta,
            "turns_b": tb,
            "total_turns": ta + tb,
        })
    return pd.DataFrame(records)


def main():
    parser = argparse.ArgumentParser(description="Round-robin tournament Pig")
    parser.add_argument("--matches", type=int, default=10000,
                        help="jumlah match per pasangan (default: 10000)")
    parser.add_argument("--seed", type=int, default=42,
                        help="random seed (default: 42)")
    args = parser.parse_args()

    out_dir = os.path.join(os.path.dirname(__file__), "results")
    os.makedirs(out_dir, exist_ok=True)
    rng = np.random.default_rng(args.seed)

    # --- bangun semua policy ---
    print("Membangun policy ...")
    h20 = HoldAtK(20)
    sag = ScoreAwareGreedy()
    opt, _ = OptimalPolicy.load_or_solve()
    qpol = QPolicy.load_or_train()

    policies = [h20, sag, opt, qpol]
    print("Policy: {}".format([p.name for p in policies]))
    print("Match per pasangan: {:,}".format(args.matches))
    print()

    # --- round-robin dengan tqdm ---
    all_dfs = []
    t0 = time.time()
    for i, pa in enumerate(policies):
        for j, pb in enumerate(policies):
            if j <= i:
                continue
            df = run_series_tqdm(pa, pb, args.matches, rng)
            df["policy_a"] = pa.name
            df["policy_b"] = pb.name
            all_dfs.append(df)

    rr = pd.concat(all_dfs, ignore_index=True)
    elapsed = time.time() - t0
    print("\nSelesai dalam {:.1f} detik ({:,} total match)".format(
        elapsed, len(rr)))

    # --- simpan raw results ---
    raw_path = os.path.join(out_dir, "tournament_raw.csv")
    rr.to_csv(raw_path, index=False)
    print("Raw results -> {}".format(raw_path))

    # --- win-rate overall ---
    wr = win_rate(rr)
    wr_path = os.path.join(out_dir, "tournament_winrate.csv")
    wr.to_csv(wr_path, index=False)
    print("Win-rates   -> {}".format(wr_path))
    print()
    print(wr.to_string(index=False))

    # --- head-to-head matrix ---
    h2h = head_to_head_table(rr)
    h2h_path = os.path.join(out_dir, "tournament_h2h.csv")
    h2h.to_csv(h2h_path)
    print()
    print("Head-to-head matrix (win-rate baris):")
    print(h2h.to_string())
    print("-> {}".format(h2h_path))

    # --- rata-rata giliran per pasangan ---
    turns_rows = []
    for (pa, pb), grp in rr.groupby(["policy_a", "policy_b"]):
        turns_rows.append({
            "policy_a": pa,
            "policy_b": pb,
            "avg_turns": avg_turns(grp),
            "std_turns": float(grp["total_turns"].std()),
        })
    turns_df = pd.DataFrame(turns_rows)
    turns_path = os.path.join(out_dir, "tournament_turns.csv")
    turns_df.to_csv(turns_path, index=False)
    print()
    print("Avg turns per pasangan:")
    print(turns_df.to_string(index=False))
    print("-> {}".format(turns_path))


if __name__ == "__main__":
    main()
