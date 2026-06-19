"""Strategi greedy (heuristik) untuk permainan Pig."""

import numpy as np
from src.policies.base import Policy

GOAL = 100


class HoldAtK(Policy):
    """Hold begitu turn total mencapai threshold tetap.

    Strategi paling sederhana: kumpulkan minimal `threshold` poin
    per giliran, lalu bank-kan. Literatur Pig menunjukkan threshold
    sekitar 20 mendekati optimal untuk satu pemain.
    """

    def __init__(self, threshold: int = 20):
        self.threshold = threshold
        self.name = f"hold-at-{threshold}"

    def action(self, i: int, j: int, k: int) -> str:
        # sudah cukup untuk menang -> langsung hold
        if i + k >= GOAL:
            return "hold"
        # sudah mengumpulkan cukup poin giliran ini
        if k >= self.threshold:
            return "hold"
        return "roll"


class ScoreAwareGreedy(Policy):
    """Greedy yang menyesuaikan agresivitas berdasarkan selisih skor.

    Heuristik:
      - base threshold = 20 (mendekati optimal statis)
      - gap = j - i  (positif berarti kita tertinggal)
      - adjustment = gap // 10  (setiap tertinggal 10 poin,
        naikkan threshold 1 -> lebih agresif, ambil risiko lebih)
      - clamp threshold ke rentang [10, 35] agar tidak terlalu
        konservatif maupun terlalu nekad
      - saat sudah di atas 80, turunkan threshold ke 15 agar
        segera mengamankan kemenangan (endgame caution)

    Contoh:
      skor 30 vs 70 (gap=40) -> threshold = 20 + 4 = 24
      skor 70 vs 30 (gap=-40) -> threshold = 20 - 4 = 16
      skor 85 vs lawan apapun -> threshold = 15 (endgame)
    """

    name = "score-aware-greedy"

    def __init__(self, base: int = 20):
        self.base = base

    def action(self, i: int, j: int, k: int) -> str:
        if i + k >= GOAL:
            return "hold"

        # endgame: saat sudah dekat goal, lebih konservatif
        if i >= 80:
            threshold = 15
        else:
            gap = j - i  # positif = tertinggal
            adjustment = gap // 10
            threshold = self.base + adjustment
            threshold = max(10, min(35, threshold))  # clamp

        if k >= threshold:
            return "hold"
        return "roll"


# ── sanity check ─────────────────────────────────────────────
if __name__ == "__main__":
    from src.game import play_match

    rng = np.random.default_rng(seed=42)
    n_matches = 1000

    policies = [
        (HoldAtK(20), HoldAtK(15)),
        (HoldAtK(20), ScoreAwareGreedy()),
    ]

    for pa, pb in policies:
        wins_a = 0
        for _ in range(n_matches):
            result = play_match(pa, pb, rng)
            if result["winner"] == 0:
                wins_a += 1
        wr = wins_a / n_matches * 100
        print(f"{pa.name} vs {pb.name}: {wr:.1f}% - {100-wr:.1f}%  ({n_matches} matches)")
