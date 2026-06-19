"""Engine permainan Pig (two-player, single-die)."""

import numpy as np
from src.policies.base import Policy

GOAL = 100  # skor target untuk menang


def play_turn(policy: Policy, i: int, j: int, rng: np.random.Generator) -> int:
    """Simulasikan satu giliran penuh untuk pemain aktif.

    Pemain terus melempar dadu selama policy memilih "roll".
    - Dadu 1  -> giliran hangus, return 0.
    - Dadu 2-6 -> tambah ke turn total k.
    - Jika i+k >= GOAL, otomatis berhenti (sudah menang).
    - Jika policy memilih "hold", bank-kan k.

    Args:
        policy: strategi yang menentukan roll/hold
        i: skor permanen pemain aktif
        j: skor permanen lawan
        rng: numpy Generator untuk reproducibility

    Returns:
        poin yang berhasil di-bank giliran ini (0 jika bust)
    """
    k = 0  # turn total dimulai dari 0

    while True:
        die = int(rng.integers(1, 7))  # lempar dadu 1-6

        if die == 1:
            # bust: seluruh turn total hilang
            return 0

        k += die

        # cek apakah sudah mencapai/melewati goal
        if i + k >= GOAL:
            return k

        # tanya strategi: lanjut lempar atau simpan?
        decision = policy.action(i, j, k)
        if decision == "hold":
            return k


def play_match(
    policy_a: Policy,
    policy_b: Policy,
    rng: np.random.Generator,
    goal: int = GOAL,
) -> dict:
    """Mainkan satu match penuh antara dua pemain.

    Pemain 0 (policy_a) mulai duluan. Bergantian sampai
    salah satu mencapai goal.

    Args:
        policy_a: strategi pemain 0
        policy_b: strategi pemain 1
        rng: numpy Generator
        goal: skor target (default 100)

    Returns:
        dict dengan kunci:
          - winner: 0 atau 1
          - scores: [skor_akhir_p0, skor_akhir_p1]
          - turns: [jumlah_giliran_p0, jumlah_giliran_p1]
    """
    scores = [0, 0]
    turns = [0, 0]
    policies = [policy_a, policy_b]

    current = 0  # pemain 0 mulai

    while True:
        my_score = scores[current]
        opp_score = scores[1 - current]
        policy = policies[current]

        gained = play_turn(policy, my_score, opp_score, rng)
        scores[current] += gained
        turns[current] += 1

        # cek kemenangan
        if scores[current] >= goal:
            return {
                "winner": current,
                "scores": scores,
                "turns": turns,
            }

        # giliran beralih ke lawan
        current = 1 - current


# ── sanity check ─────────────────────────────────────────────
if __name__ == "__main__":
    from src.policies.base import Policy

    class Hold20(Policy):
        """Policy sederhana: hold jika turn total >= 20."""
        name = "Hold20"

        def action(self, i, j, k):
            return "hold" if k >= 20 else "roll"

    # seed tetap agar reproducible
    rng = np.random.default_rng(seed=42)

    # jalankan 5 match sebagai demo
    for game_id in range(1, 6):
        result = play_match(Hold20(), Hold20(), rng)
        w = result["winner"]
        s = result["scores"]
        t = result["turns"]
        print(
            f"Match {game_id}: winner=P{w}  "
            f"scores={s[0]}-{s[1]}  "
            f"turns={t[0]},{t[1]}"
        )
