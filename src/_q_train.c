/*  Q-learning training loop untuk Pig, dipanggil dari Python via ctypes.

    Kompilasi:
      Linux/Mac: gcc -O2 -shared -fPIC -o _q_train.so _q_train.c
      Windows (MinGW): gcc -O2 -shared -o _q_train.dll _q_train.c
      Windows (MSVC):  cl /O2 /LD /Fe_q_train.dll _q_train.c

    Konvensi: saat k=0, agen WAJIB roll (hold 0 poin tidak berguna
    dan menyebabkan infinite loop). Ini konsisten dengan aturan Pig
    standar "harus lempar minimal sekali per giliran".
*/
#include <stdlib.h>
#include <string.h>

#define GOAL 100
#define ROLL 0
#define HOLD 1

/* LCG sederhana - cukup untuk training RL, reproducible via seed */
static unsigned long long rng_state;
static void rng_seed(unsigned long long s) { rng_state = s; }
static unsigned int rng_next(void) {
    rng_state = rng_state * 6364136223846793005ULL + 1442695040888963407ULL;
    return (unsigned int)(rng_state >> 32);
}
static int roll_die(void) { return (int)(rng_next() % 6) + 1; }
static double rng_float(void) { return (double)(rng_next()) / 4294967296.0; }
static int rng_bit(void) { return (int)(rng_next() & 1); }

static inline int idx(int i, int j, int k, int a) {
    return ((i * GOAL + j) * GOAL + k) * 2 + a;
}

static inline double maxQ(double *Q, int i, int j, int k) {
    double r = Q[idx(i,j,k,ROLL)];
    double h = Q[idx(i,j,k,HOLD)];
    return r > h ? r : h;
}

#ifdef _WIN32
__declspec(dllexport)
#endif
void train(double *Q, int episodes, double alpha_start, double alpha_end,
           double eps_start, double eps_end, unsigned long long seed)
{
    rng_seed(seed);
    memset(Q, 0, GOAL * GOAL * GOAL * 2 * sizeof(double));

    for (int ep = 0; ep < episodes; ep++) {
        double frac = (double)ep / (episodes > 1 ? episodes - 1 : 1);
        double alpha = alpha_start + (alpha_end - alpha_start) * frac;
        double eps   = eps_start   + (eps_end   - eps_start)   * frac;

        int scores[2] = {0, 0};
        int cur = 0;
        int game_over = 0;

        while (!game_over) {
            int i = scores[cur];
            int j = scores[1 - cur];
            int k = 0;

            /* satu giliran */
            while (1) {
                int action;

                if (k == 0) {
                    /* wajib roll di awal giliran */
                    action = ROLL;
                } else {
                    /* epsilon-greedy */
                    if (rng_float() < eps)
                        action = rng_bit();
                    else
                        action = (Q[idx(i,j,k,HOLD)] >= Q[idx(i,j,k,ROLL)])
                                 ? HOLD : ROLL;
                }

                if (action == HOLD) {
                    int ni = i + k;
                    if (ni >= GOAL) {
                        Q[idx(i,j,k,HOLD)] += alpha * (1.0 - Q[idx(i,j,k,HOLD)]);
                        scores[cur] = ni;
                        game_over = 1;
                    } else {
                        double nv = maxQ(Q, j, ni, 0);
                        Q[idx(i,j,k,HOLD)] += alpha * ((1.0 - nv) - Q[idx(i,j,k,HOLD)]);
                        scores[cur] = ni;
                    }
                    break;
                }

                /* ROLL */
                {
                    int die = roll_die();
                    if (die == 1) {
                        double nv = maxQ(Q, j, i, 0);
                        Q[idx(i,j,k,ROLL)] += alpha * ((1.0 - nv) - Q[idx(i,j,k,ROLL)]);
                        break;
                    }
                    {
                        int kn = k + die;
                        if (i + kn >= GOAL) {
                            Q[idx(i,j,k,ROLL)] += alpha * (1.0 - Q[idx(i,j,k,ROLL)]);
                            scores[cur] = i + kn;
                            game_over = 1;
                            break;
                        }
                        {
                            double nv = maxQ(Q, i, j, kn);
                            Q[idx(i,j,k,ROLL)] += alpha * (nv - Q[idx(i,j,k,ROLL)]);
                            k = kn;
                        }
                    }
                }
            }

            if (!game_over) cur = 1 - cur;
        }
    }
}
