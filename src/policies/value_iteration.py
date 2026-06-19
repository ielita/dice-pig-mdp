"""Value Iteration (DP eksak) untuk permainan Pig.

Persamaan Bellman — P(i,j,k) = peluang menang pemain aktif:

  hold:  H = 1                          jika i+k >= goal
         H = 1 - P(j, i+k, 0)          selainnya

  roll:  R = (1/6)(1 - P(j, i, 0))     dadu=1: bust, giliran lawan
           + (1/6) Σ_{r=2}^{6} P(i,j,k+r)   dadu=2-6: lanjut
           (jika i+k+r >= goal, suku itu = 1)

  P(i,j,k) = max(H, R)

Dependensi siklik diselesaikan lewat iterasi sampai konvergen.
Loop Python hanya atas i (100x); dimensi (j,k) di-vektorisasi numpy.
"""

import os
import time
import numpy as np
from src.policies.base import Policy

GOAL = 100


def solve_pig(goal: int = GOAL, epsilon: float = 1e-9, record_deltas: bool = False):
    """Selesaikan Pig secara eksak via value iteration.

    Array P di-pad di dimensi k agar slicing k+r aman tanpa
    bounds check. Loop hanya atas i; update (j,k) sekaligus.

    Args:
        record_deltas: jika True, catat max-delta tiap iterasi

    Returns:
        P:      array float64 (goal, goal, goal) -- peluang menang
        policy: array int8    (goal, goal, goal) -- 0=roll, 1=hold
        iters:  jumlah iterasi
        deltas: list of float (hanya jika record_deltas=True)
    """
    G = goal

    # P[i, j, k] di-pad di k sampai G+6 untuk slicing aman.
    # Terminal (i+k >= G) diisi 1.0.
    P = np.zeros((G, G, G + 6), dtype=np.float64)
    for i in range(G):
        P[i, :, G - i:] = 1.0

    deltas_list = [] if record_deltas else None
    iteration = 0
    while True:
        iteration += 1
        delta = 0.0

        for i in range(G):
            nk = G - i  # k non-terminal: 0 .. nk-1

            # hold: H[j,k] = 1 - P[j, i+k, 0]
            H = 1.0 - P[:, i:i + nk, 0]  # shape (G, nk)

            # roll bust: (1/6)(1 - P[j, i, 0])
            bust = (1.0 / 6.0) * (1.0 - P[:, i, 0])  # shape (G,)
            R = np.broadcast_to(bust[:, np.newaxis], (G, nk)).copy()

            # roll continue: dadu 2-6
            for r in range(2, 7):
                R += (1.0 / 6.0) * P[i, :, r:nk + r]  # shape (G, nk)

            new_vals = np.maximum(H, R)
            old_vals = P[i, :, :nk]
            delta = max(delta, float(np.max(np.abs(new_vals - old_vals))))
            P[i, :, :nk] = new_vals

        if record_deltas:
            deltas_list.append(delta)
        if delta < epsilon:
            break

    # potong padding
    P_out = P[:, :, :G].copy()

    # bangun policy
    policy = np.ones((G, G, G), dtype=np.int8)
    for i in range(G):
        nk = G - i
        H = 1.0 - P_out[:, i:i + nk, 0]
        bust = (1.0 / 6.0) * (1.0 - P_out[:, i, 0])
        R = np.broadcast_to(bust[:, np.newaxis], (G, nk)).copy()
        for r in range(2, 7):
            R += (1.0 / 6.0) * P[i, :, r:nk + r]
        policy[i, :, :nk] = np.where(H >= R, 1, 0).astype(np.int8)

    # hapus padded array untuk hemat memori
    del P

    if record_deltas:
        return P_out, policy, iteration, deltas_list
    return P_out, policy, iteration


class OptimalPolicy(Policy):
    """Wrapper yang membaca tabel policy hasil value iteration."""

    name = "optimal-vi"

    def __init__(self, policy_table: np.ndarray = None, path: str = None):
        if policy_table is not None:
            self._policy = policy_table
        elif path and os.path.exists(path):
            data = np.load(path)
            self._policy = data["policy"]
        else:
            raise FileNotFoundError(
                "Tidak ada tabel policy. Jalankan solve_pig() dulu "
                "atau berikan path file .npz yang valid."
            )

    def action(self, i: int, j: int, k: int) -> str:
        if i + k >= self._policy.shape[0]:
            return "hold"
        return "hold" if self._policy[i, j, k] == 1 else "roll"

    @staticmethod
    def default_path() -> str:
        here = os.path.dirname(os.path.abspath(__file__))
        return os.path.join(here, "..", "..", "data", "vi_solution.npz")

    @classmethod
    def load_or_solve(cls, goal: int = GOAL, epsilon: float = 1e-9):
        """Load dari cache .npz jika ada, kalau tidak solve lalu simpan."""
        path = cls.default_path()
        if os.path.exists(path):
            print("Loading tabel dari " + path)
            data = np.load(path)
            return cls(policy_table=data["policy"]), data["P"]

        print("Solving Pig via value iteration ...")
        t0 = time.time()
        P, policy, iters = solve_pig(goal, epsilon)
        elapsed = time.time() - t0
        print("  Konvergen dalam {} iterasi, {:.1f} detik".format(iters, elapsed))

        os.makedirs(os.path.dirname(path), exist_ok=True)
        np.savez_compressed(path, P=P, policy=policy)
        print("  Disimpan ke " + path)

        return cls(policy_table=policy), P


if __name__ == "__main__":
    from src.game import play_match
    from src.policies.greedy import HoldAtK

    opt, P = OptimalPolicy.load_or_solve()

    print("\nP(0,0,0) = {:.6f}  (first-player advantage)".format(P[0, 0, 0]))

    print("\nAmbang hold optimal (k min untuk hold), j=0:")
    for i in [0, 20, 40, 60, 80, 90, 95]:
        for k in range(100 - i):
            if opt._policy[i, 0, k] == 1:
                print("  i={:2d}, j= 0 -> hold at k={}".format(i, k))
                break

    print("\nAmbang hold optimal, i=0:")
    for j in [0, 20, 40, 60, 80, 90]:
        for k in range(100):
            if opt._policy[0, j, k] == 1:
                print("  i= 0, j={:2d} -> hold at k={}".format(j, k))
                break

    rng = np.random.default_rng(seed=42)
    n = 500
    wins = sum(
        1 for _ in range(n)
        if play_match(opt, HoldAtK(20), rng)["winner"] == 0
    )
    print("\nOptimal vs Hold-at-20: {:.1f}% - {:.1f}%  ({} matches)".format(
        wins / n * 100, (n - wins) / n * 100, n))
