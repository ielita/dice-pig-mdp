# III. MODELING AND IMPLEMENTATION

## III.A. MDP Formulation for Pig

The Pig game is modeled as an MDP from the perspective of the player
whose turn is currently active. Because the game is symmetric, one
value function is sufficient for both players; the roles are
distinguished by the order of the arguments.

**State.** Each state is a triple $s = (i, j, k)$ where:
- $i$: the permanent score of the current player ($0 \le i \le 99$)
- $j$: the permanent score of the opponent ($0 \le j \le 99$)
- $k$: the current turn total ($k \ge 0$)

**Actions.** $\mathcal{A} = \{\text{roll}, \text{hold}\}$.

**Transitions.** The die is fair and six-sided, with outcome
$r \in \{1, \dots, 6\}$ occurring with probability $\frac{1}{6}$:
- *Hold*: if $i + k \ge 100$, the player wins (terminal state);
  otherwise, the turn passes to state $(j, i+k, 0)$.
- *Roll, $r = 1$*: the turn total is lost, and the turn passes to
  $(j, i, 0)$.
- *Roll, $r \in \{2,\dots,6\}$*: the player continues at
  $(i, j, k+r)$.

**Reward.** A reward of $+1$ is given only at a winning terminal state;
all other steps receive reward $0$. With $\gamma = 1$ (episodic), the
optimal value function $P(i,j,k)$ is equal to the **probability of
winning**. This property unifies the DP and RL analyses.

**State-space size.** Since $k$ is effectively bounded by
$0 \le k < 100 - i$, the number of non-terminal states is approximately
505,000, which is lightweight for a typical CPU.

## III.B. Bellman Equation

Let $P(i,j,k)$ denote the probability that the active player wins from
state $(i,j,k)$ when both players play optimally.

**Hold value:**
$$
H(i,j,k) =
\begin{cases}
1 & \text{if } i + k \ge 100 \\[4pt]
1 - P(j,\; i+k,\; 0) & \text{otherwise}
\end{cases}
$$

Interpretation: if the player has not yet won, the turn passes to the
opponent at state $(j, i+k, 0)$; therefore, the current player's
probability of winning is 1 minus the opponent's probability of
winning.

**Roll value:**
$$
R(i,j,k) = \tfrac{1}{6}\,\big[\,1 - P(j,\,i,\,0)\,\big]
         + \tfrac{1}{6}\sum_{r=2}^{6} P(i,\,j,\,k+r)
$$

The first term represents rolling a 1 (bust), after which the opponent
gets the turn at $(j,i,0)$. The remaining five terms represent rolling
2-6, which continues the current turn.

**Optimality equation:**
$$
P(i,j,k) = \max\big\{\,H(i,j,k),\; R(i,j,k)\,\big\}
$$

**Cyclic dependency.** $P(i,j,k)$ depends on $P(j,i,0)$ through the
roll-and-bust case. The states $(i,j,\cdot)$ and $(j,i,\cdot)$ therefore
depend on each other in both directions, so they cannot be ordered
topologically. This requires an iterative approach such as Value
Iteration.

## III.C. Value Iteration Implementation

```
ALGORITHM: Solve-Pig-VI
Input:  G = 100 (goal), epsilon = 1e-9
Output: P[i,j,k] (win probability), policy[i,j,k] (0=roll, 1=hold)

  P <- 3D array, initialized to 0
  FOR i = 0 TO G-1:
    P[i, :, G-i:] <- 1.0          // terminal states: i+k >= G

  REPEAT
    delta <- 0
    FOR i = 0 TO G-1:
      nk <- G - i                  // number of non-terminal k values
      H[j,k] <- 1 - P[j, i+k, 0]   // hold value, vectorized
      R[j,k] <- (1/6)(1 - P[j, i, 0])
                + (1/6) SUM_{r=2}^{6} P[i, j, k+r]
      P_new <- max(H, R)
      delta <- max(delta, max|P_new - P_old|)
      P[i, :, :nk] <- P_new
  UNTIL delta < epsilon

  policy <- 1 WHERE H >= R, ELSE 0
```

Implementation optimizations:
- The $k$ dimension is padded up to $G+6$ so that slicing $k+r$ is safe
  without per-element boundary checks.
- The Python loop only iterates over $i$ (100 iterations); the $(j,k)$
  dimensions are vectorized with NumPy.
- Convergence is reached in $\sim$343 iterations ($\sim$3 seconds).
- The first player's winning probability is
  $P(0,0,0) \approx 0.5306$.

## III.D. Q-Learning Implementation

```
ALGORITHM: Train-Pig-QLearning
Input:  episodes, alpha_range, epsilon_range, seed
Output: Q[i,j,k,a] (action value)

  Q <- 4D array, initialized to 0
  FOR ep = 1 TO episodes:
    alpha <- linear_decay(alpha_start, alpha_end, ep/episodes)
    eps   <- linear_decay(eps_start, eps_end, ep/episodes)
    scores <- [0, 0];  turn <- 0

    WHILE game is not finished:
      (i, j) <- current player's scores;  k <- 0

      // One turn
      LOOP:
        IF k = 0: action <- roll          // roll is MANDATORY
        ELSE:     action <- eps_greedy(Q[i,j,k,:], eps)

        IF action = hold:
          IF i+k >= G:
            Q[i,j,k,hold] += alpha * (1 - Q[i,j,k,hold])
          ELSE:
            target <- 1 - max(Q[j, i+k, 0, :])
            Q[i,j,k,hold] += alpha * (target - Q[i,j,k,hold])
          scores[turn] <- i + k; BREAK

        // Roll
        die <- random(1..6)
        IF die = 1:
          target <- 1 - max(Q[j, i, 0, :])
          Q[i,j,k,roll] += alpha * (target - Q[i,j,k,roll])
          BREAK
        IF i + k + die >= G:
          Q[i,j,k,roll] += alpha * (1 - Q[i,j,k,roll])
          scores[turn] <- i + k + die; BREAK
        target <- max(Q[i, j, k+die, :])
        Q[i,j,k,roll] += alpha * (target - Q[i,j,k,roll])
        k <- k + die

      Switch turns
```

Implementation details:
- **$k=0$ convention:** The agent must roll when $k=0$ (holding 0 points
  is a no-op that causes an infinite loop). This is consistent with the
  game engine, which always rolls once before asking the policy.
- **Symmetric self-play:** A single Q-table is used by both players
  because the game is symmetric; the state is rotated according to
  whose turn it is.
- **Hold target:** $1 - \max_{a'} Q(j, i+k, 0, a')$ - after holding,
  the turn passes to the opponent; the current player's winning
  probability is 1 minus the opponent's winning probability.
- **Dual backend:** A C implementation (via ctypes) is available when a
  compatible compiler/runtime is present, with a pure Python fallback for
  portability.
- **Hyperparameters:** $\alpha$: 0.10 -> 0.02; $\varepsilon$: 0.40 ->
  0.02 (linear decay).

## III.E. Tournament and Evaluation

To compare the four strategies fairly:

- **Swap-first:** Each match series is split in two; strategy A starts
  the first half, and strategy B starts the second half. This neutralizes
  the first-player advantage ($\sim$53%).
- **Round-robin:** Each pair of strategies plays $N$ matches
  (default 10,000). Total: 6 pairs x 10,000 = 60,000 matches.
- **Metrics:** Overall win-rate, head-to-head matrix, average turns per
  game, and Q-vs-VI policy agreement.
