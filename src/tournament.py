"""Modul turnamen: jalankan seri match antar-policy secara adil."""

import numpy as np
import pandas as pd
from src.game import play_match
from src.policies.base import Policy


def run_series(
    policy_a: Policy,
    policy_b: Policy,
    n_matches: int,
    rng: np.random.Generator,
    swap_first: bool = True,
) -> pd.DataFrame:
    """Mainkan n_matches antara dua policy dan kumpulkan hasilnya.

    Jika swap_first=True (default), separuh pertama match policy_a
    mulai duluan, separuh kedua policy_b mulai duluan. Ini menetralisir
    keunggulan pemain pertama (~53%).

    Args:
        policy_a: strategi pemain A
        policy_b: strategi pemain B
        n_matches: jumlah total match
        rng: numpy Generator
        swap_first: tukar urutan mulai di paruh kedua

    Returns:
        DataFrame dengan kolom:
          match_id, first (nama policy yg mulai), winner (nama policy),
          score_a, score_b, turns_a, turns_b, total_turns
    """
    records = []

    for mid in range(n_matches):
        # tentukan urutan: paruh pertama A duluan, paruh kedua B duluan
        if swap_first and mid >= n_matches // 2:
            pa, pb = policy_b, policy_a
            swapped = True
        else:
            pa, pb = policy_a, policy_b
            swapped = False

        result = play_match(pa, pb, rng)

        # map winner index kembali ke nama policy asli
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


def round_robin(
    policies,
    n_matches: int,
    rng: np.random.Generator,
    swap_first: bool = True,
) -> pd.DataFrame:
    """Round-robin: setiap pasangan policy bertanding n_matches.

    Returns:
        DataFrame gabungan dari semua seri, dengan kolom tambahan
        policy_a dan policy_b untuk identifikasi pasangan.
    """
    all_records = []

    for i, pa in enumerate(policies):
        for j, pb in enumerate(policies):
            if j <= i:
                continue  # hindari duplikat dan self-play
            df = run_series(pa, pb, n_matches, rng, swap_first)
            df["policy_a"] = pa.name
            df["policy_b"] = pb.name
            all_records.append(df)

    return pd.concat(all_records, ignore_index=True)
