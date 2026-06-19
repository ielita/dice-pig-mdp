"""Fungsi agregasi metrik untuk hasil turnamen Pig."""

import numpy as np
import pandas as pd


def win_rate(df: pd.DataFrame) -> pd.DataFrame:
    """Hitung win-rate setiap policy dari hasil turnamen.

    Args:
        df: DataFrame dari run_series / round_robin

    Returns:
        DataFrame: policy, wins, matches, win_rate
    """
    # kumpulkan semua nama policy yang pernah muncul
    all_policies = set()
    if "policy_a" in df.columns:
        all_policies.update(df["policy_a"].unique())
        all_policies.update(df["policy_b"].unique())
    else:
        # single series: ambil dari kolom winner + first
        all_policies.update(df["winner"].unique())
        # tambahkan yang mungkin tidak pernah menang
        all_policies.update(df["first"].unique())

    rows = []
    for name in sorted(all_policies):
        # match di mana policy ini bermain
        if "policy_a" in df.columns:
            mask = (df["policy_a"] == name) | (df["policy_b"] == name)
        else:
            mask = pd.Series(True, index=df.index)
        total = int(mask.sum())
        wins = int(((df["winner"] == name) & mask).sum())
        rows.append({
            "policy": name,
            "wins": wins,
            "matches": total,
            "win_rate": wins / total if total > 0 else 0.0,
        })

    return pd.DataFrame(rows).sort_values("win_rate", ascending=False, ignore_index=True)


def avg_turns(df: pd.DataFrame) -> float:
    """Rata-rata total giliran per game."""
    return float(df["total_turns"].mean())


def turns_summary(df: pd.DataFrame) -> pd.Series:
    """Ringkasan statistik giliran: mean, std, min, max."""
    return df["total_turns"].describe()


def policy_diff(
    policy_a_table: np.ndarray,
    policy_b_table: np.ndarray,
    goal: int = 100,
) -> dict:
    """Bandingkan dua tabel policy (int8 arrays, 1=hold 0=roll).

    Hanya membandingkan state non-terminal di mana i+k < goal.

    Returns:
        dict: total_states, agree, disagree, agreement_pct
    """
    agree_n = total = 0
    G = goal

    for i in range(G):
        nk = G - i
        if nk < 1:
            continue
        s_a = policy_a_table[i, :, :nk]  # shape (G, nk)
        s_b = policy_b_table[i, :, :nk]
        agree_n += int(np.sum(s_a == s_b))
        total += s_a.size

    return {
        "total_states": total,
        "agree": agree_n,
        "disagree": total - agree_n,
        "agreement_pct": agree_n / total * 100 if total > 0 else 0.0,
    }


def head_to_head_table(df: pd.DataFrame) -> pd.DataFrame:
    """Buat tabel head-to-head win-rate dari round_robin DataFrame.

    Returns:
        DataFrame pivot: baris = policy_a, kolom = policy_b, value = win_rate A.
    """
    rows = []
    for (pa, pb), group in df.groupby(["policy_a", "policy_b"]):
        total = len(group)
        wins_a = int((group["winner"] == pa).sum())
        rows.append({"policy_a": pa, "policy_b": pb,
                      "wr_a": wins_a / total, "matches": total})
        # tambahkan arah sebaliknya
        rows.append({"policy_a": pb, "policy_b": pa,
                      "wr_a": (total - wins_a) / total, "matches": total})

    ht = pd.DataFrame(rows)
    return ht.pivot_table(index="policy_a", columns="policy_b",
                          values="wr_a", aggfunc="first")
