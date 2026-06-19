"""Tabular Q-Learning untuk permainan Pig via self-play.

State dan aksi identik dengan formulasi MDP:
  state  = (i, j, k)   i=skor saya, j=skor lawan, k=turn total
  action = 0 (roll) | 1 (hold)
  reward = +1 jika menang, 0 selainnya, gamma = 1

Agen belajar murni dari pengalaman (model-free). Satu Q-table
dipakai oleh kedua pemain (game simetris).

Konvensi: saat k=0, agen wajib roll (hold 0 poin tidak berguna).
Ini konsisten dengan game engine (play_turn selalu lempar dulu).

Dua backend tersedia:
  - C (_q_train.c via ctypes): ~2 detik untuk 20M episode
  - Pure Python fallback: ~2.5 menit untuk 500K episode
Backend dipilih otomatis saat runtime.
"""

import ctypes
import os
import platform
import sys
import time
import numpy as np
from src.policies.base import Policy

GOAL = 100
ROLL, HOLD = 0, 1

# ── C backend ────────────────────────────────────────────────

def _try_load_c_lib():
    """Coba load shared library. Return None jika gagal."""
    here = os.path.dirname(os.path.abspath(__file__))
    src_dir = os.path.dirname(here)

    # tentukan nama file sesuai OS
    if platform.system() == "Windows":
        so_name = "_q_train.dll"
    else:
        so_name = "_q_train.so"

    so_path = os.path.join(src_dir, so_name)
    c_path = os.path.join(src_dir, "_q_train.c")

    # kompilasi otomatis jika .so/.dll belum ada tapi .c ada
    if not os.path.exists(so_path) and os.path.exists(c_path):
        try:
            import subprocess
            if platform.system() == "Windows":
                # coba MinGW dulu, lalu MSVC
                try:
                    subprocess.check_call(
                        ["gcc", "-O2", "-shared", "-o", so_path, c_path],
                        stderr=subprocess.DEVNULL,
                    )
                except FileNotFoundError:
                    subprocess.check_call(
                        ["cl", "/O2", "/LD", "/Fe" + so_path, c_path],
                        stderr=subprocess.DEVNULL,
                    )
            else:
                subprocess.check_call(
                    ["gcc", "-O2", "-shared", "-fPIC", "-o", so_path, c_path]
                )
        except Exception:
            return None

    if not os.path.exists(so_path):
        return None

    try:
        lib = ctypes.CDLL(so_path)
        lib.train.restype = None
        lib.train.argtypes = [
            ctypes.c_void_p, ctypes.c_int,
            ctypes.c_double, ctypes.c_double,
            ctypes.c_double, ctypes.c_double,
            ctypes.c_ulonglong,
        ]
        return lib
    except OSError:
        return None


_C_LIB = _try_load_c_lib()  # coba sekali saat import


def _train_c(episodes, alpha_start, alpha_end, eps_start, eps_end, seed):
    """Training via C backend."""
    Q = np.zeros((GOAL, GOAL, GOAL, 2), dtype=np.float64)
    _C_LIB.train(
        Q.ctypes.data, episodes,
        alpha_start, alpha_end, eps_start, eps_end, seed,
    )
    return Q


# ── Pure Python backend ──────────────────────────────────────

def _train_python(episodes, alpha_start, alpha_end, eps_start, eps_end, seed):
    """Training pure Python -- lambat tapi portable.

    Q disimpan sebagai flat list untuk meminimalkan overhead
    akses per elemen. Random numbers di-batch untuk mengurangi
    overhead numpy.
    """
    rng = np.random.default_rng(seed)
    G = GOAL
    Q = [0.0] * (G * G * G * 2)

    # pre-generate random numbers dalam batch besar
    BATCH = 500_000
    dice_buf = rng.integers(1, 7, size=BATCH)
    rand_buf = rng.random(size=BATCH)
    act_buf = rng.integers(0, 2, size=BATCH)
    bi = 0

    def refill():
        nonlocal dice_buf, rand_buf, act_buf, bi
        dice_buf = rng.integers(1, 7, size=BATCH)
        rand_buf = rng.random(size=BATCH)
        act_buf = rng.integers(0, 2, size=BATCH)
        bi = 0

    em1 = max(episodes - 1, 1)

    for ep in range(episodes):
        frac = ep / em1
        alpha = alpha_start + (alpha_end - alpha_start) * frac
        eps = eps_start + (eps_end - eps_start) * frac

        s0 = 0; s1 = 0; cur = 0; game_over = False

        while not game_over:
            i = s0 if cur == 0 else s1
            j = s1 if cur == 0 else s0
            k = 0

            while True:
                if bi >= BATCH:
                    refill()

                # epsilon-greedy (wajib roll saat k=0)
                if k == 0:
                    action = ROLL
                elif rand_buf[bi] < eps:
                    action = int(act_buf[bi])
                else:
                    ix_r = ((i * G + j) * G + k) * 2
                    action = HOLD if Q[ix_r + 1] >= Q[ix_r] else ROLL
                bi += 1

                if action == HOLD:
                    ni = i + k
                    ix = ((i * G + j) * G + k) * 2 + 1  # hold index

                    if ni >= G:
                        Q[ix] += alpha * (1.0 - Q[ix])
                        if cur == 0: s0 = ni
                        else: s1 = ni
                        game_over = True
                    else:
                        ox = ((j * G + ni) * G) * 2  # opponent (j, ni, 0)
                        nv = Q[ox] if Q[ox] > Q[ox + 1] else Q[ox + 1]
                        Q[ix] += alpha * ((1.0 - nv) - Q[ix])
                        if cur == 0: s0 = ni
                        else: s1 = ni
                    break

                # ROLL
                if bi >= BATCH:
                    refill()
                die = int(dice_buf[bi]); bi += 1
                ix = ((i * G + j) * G + k) * 2  # roll index

                if die == 1:
                    ox = ((j * G + i) * G) * 2  # opponent (j, i, 0)
                    nv = Q[ox] if Q[ox] > Q[ox + 1] else Q[ox + 1]
                    Q[ix] += alpha * ((1.0 - nv) - Q[ix])
                    break

                kn = k + die
                if i + kn >= G:
                    Q[ix] += alpha * (1.0 - Q[ix])
                    if cur == 0: s0 = i + kn
                    else: s1 = i + kn
                    game_over = True
                    break

                # lanjut giliran
                nx = ((i * G + j) * G + kn) * 2
                nv = Q[nx] if Q[nx] > Q[nx + 1] else Q[nx + 1]
                Q[ix] += alpha * (nv - Q[ix])
                k = kn

            if not game_over:
                cur = 1 - cur

    # konversi ke numpy 4D
    return np.array(Q, dtype=np.float64).reshape((G, G, G, 2))


# ── Public API ────────────────────────────────────────────────

def train_q_learning(
    episodes=None,
    alpha_start=0.10,
    alpha_end=0.02,
    epsilon_start=0.40,
    epsilon_end=0.02,
    seed=42,
):
    """Latih Q-table via self-play.

    Otomatis pilih backend C (cepat) atau Python (portable).
    Default episodes: 20M jika C tersedia, 500K jika Python.

    Returns:
        Q: array float64 (100, 100, 100, 2)
    """
    use_c = _C_LIB is not None

    if episodes is None:
        episodes = 20_000_000 if use_c else 500_000

    if use_c:
        return _train_c(episodes, alpha_start, alpha_end,
                         epsilon_start, epsilon_end, seed)
    else:
        return _train_python(episodes, alpha_start, alpha_end,
                              epsilon_start, epsilon_end, seed)


class QPolicy(Policy):
    """Policy greedy terhadap Q-table hasil training."""

    name = "q-learning"

    def __init__(self, Q=None, path=None):
        if Q is not None:
            self._Q = Q
        elif path and os.path.exists(path):
            data = np.load(path)
            self._Q = data["Q"]
        else:
            raise FileNotFoundError("Tidak ada Q-table.")

    def action(self, i, j, k):
        if i + k >= self._Q.shape[0]:
            return "hold"
        # k=0: wajib roll (konsisten dengan training dan game engine)
        if k == 0:
            return "roll"
        if self._Q[i, j, k, HOLD] >= self._Q[i, j, k, ROLL]:
            return "hold"
        return "roll"

    @staticmethod
    def default_path():
        here = os.path.dirname(os.path.abspath(__file__))
        return os.path.join(here, "..", "..", "data", "q_table.npz")

    @classmethod
    def load_or_train(cls, episodes=None, seed=42):
        """Load dari cache jika ada, kalau tidak train lalu simpan."""
        path = cls.default_path()
        if os.path.exists(path):
            print("Loading Q-table dari " + path)
            return cls(path=path)

        backend = "C" if _C_LIB is not None else "Python"
        if episodes is None:
            episodes = 20_000_000 if _C_LIB else 500_000
        print("Training Q-learning ({:,} episodes, backend={}) ...".format(episodes, backend))
        t0 = time.time()
        Q = train_q_learning(episodes=episodes, seed=seed)
        elapsed = time.time() - t0
        print("  Selesai dalam {:.1f} detik".format(elapsed))

        os.makedirs(os.path.dirname(path), exist_ok=True)
        np.savez_compressed(path, Q=Q)
        print("  Disimpan ke " + path)
        return cls(Q=Q)


# ── sanity check ─────────────────────────────────────────────
if __name__ == "__main__":
    from src.game import play_match
    from src.policies.greedy import HoldAtK
    from src.policies.value_iteration import OptimalPolicy

    print("Backend C: {}".format("tersedia" if _C_LIB else "tidak ada, pakai Python"))

    # train (atau load dari cache jika sudah ada)
    qpol = QPolicy.load_or_train(seed=42)
    opt, _ = OptimalPolicy.load_or_solve()

    # policy agreement (vectorized)
    opt_pol = np.load(OptimalPolicy.default_path())["policy"]
    q_pol = (qpol._Q[:, :, :, HOLD] >= qpol._Q[:, :, :, ROLL]).astype(np.int8)
    q_pol[:, :, 0] = 0  # force roll at k=0

    agree_n = total = 0
    for i in range(GOAL):
        nk = GOAL - i
        if nk < 1:
            continue
        agree_n += int(np.sum(q_pol[i, :, :nk] == opt_pol[i, :, :nk]))
        total += 100 * nk
    print("\nPolicy agreement: {}/{} = {:.1f}%".format(agree_n, total, agree_n / total * 100))

    # win-rates
    rng = np.random.default_rng(seed=123)
    n = 500
    w_q = sum(1 for _ in range(n) if play_match(qpol, HoldAtK(20), rng)["winner"] == 0)
    w_o = sum(1 for _ in range(n) if play_match(opt, HoldAtK(20), rng)["winner"] == 0)
    print("Q-learning vs Hold-at-20: {:.1f}% - {:.1f}%".format(w_q / n * 100, (n - w_q) / n * 100))
    print("Optimal   vs Hold-at-20: {:.1f}% - {:.1f}%".format(w_o / n * 100, (n - w_o) / n * 100))
