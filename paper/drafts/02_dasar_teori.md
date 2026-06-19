# II. THEORETICAL BACKGROUND

## II.A. The Pig Dice Game

Pig is a two-player dice game. On each turn, a player repeatedly rolls
a single six-sided die. If the outcome is 2-6, that value is added to
the *turn total*. The player may choose either **roll** (roll again) or
**hold** (bank the turn total into the permanent score). However, if the
outcome is 1, the entire turn total is lost and the turn passes to the
opponent. The first player to reach a permanent score of 100 wins the
game.

The game has several important properties for modeling: perfect
information (both players observe the full state), stochasticity (die
outcomes are random), and episodic structure (the game eventually ends
within a finite number of turns).

## II.B. Markov Decision Process (MDP)

An MDP is a mathematical framework for sequential decision-making under
uncertainty. Formally, an MDP is defined as the tuple
$(S, A, T, R, \gamma)$:

- $S$: the set of states
- $A$: the set of available actions
- $T(s' \mid s, a)$: the transition probability to state $s'$ from
  state $s$ after taking action $a$
- $R(s, a)$: the reward function
- $\gamma$: the discount factor ($0 \le \gamma \le 1$)

The agent's objective is to find a **policy** $\pi: S \to A$ that
maximizes the expected total reward. For episodic games such as Pig,
$\gamma = 1$.

## II.C. Greedy Strategy (Heuristic)

A greedy strategy determines actions using simple rules without
computing the optimal solution. Two variants are used:

**Hold-at-$N$.** The most basic strategy: hold if the turn total
$k \ge N$. The literature shows that $N = 20$ is near-optimal for a
single player [1].

```
ALGORITHM: Hold-at-N
Input: state (i, j, k), threshold N
  IF i + k >= 100 THEN RETURN hold
  IF k >= N       THEN RETURN hold
  RETURN roll
```

**Score-Aware Greedy.** This variant adjusts aggressiveness based on
the score gap. If the player is far behind (large gap = j - i), the
threshold is increased to encourage more aggressive play; if the player
is ahead, the threshold is reduced. In the endgame (i >= 80), the
threshold is lowered to secure the win.

## II.D. Dynamic Programming - Value Iteration

Value Iteration is a DP algorithm that computes the optimal value
function iteratively. It starts by initializing $V(s) = 0$ for all
non-terminal states, then repeatedly applies the Bellman equation:

$$V(s) \leftarrow \max_{a \in A} \sum_{s'} T(s'|s,a)\, [R(s,a) + \gamma\, V(s')]$$

The iteration stops when the maximum change
$\max_s |V_{\text{new}}(s) - V_{\text{old}}(s)| < \varepsilon$ for a
small convergence threshold $\varepsilon$ (for example, $10^{-9}$). The
final result is the optimal value function and the optimal policy
extracted greedily from it.

```
ALGORITHM: Value Iteration
Input:  state space S, actions A, transition T, epsilon
Output: V*, pi*

  V(s) <- 0 for all non-terminal states s
  REPEAT
    delta <- 0
    FOR each state s:
      v_old <- V(s)
      V(s) <- max_a SUM_s' T(s'|s,a) * [R + gamma * V(s')]
      delta <- max(delta, |V(s) - v_old|)
  UNTIL delta < epsilon

  pi*(s) <- argmax_a SUM_s' T(s'|s,a) * [R + gamma * V(s')]
```

Advantage: it produces an **exact** solution up to numerical precision.
Disadvantage: it requires the complete transition model to be known.

## II.E. Q-Learning (Reinforcement Learning)

Q-Learning is a model-free RL algorithm that learns the action-value
function $Q(s,a)$ directly from experience without knowing the
transition model. The update is performed whenever the agent takes
action $a$ in state $s$, observes reward $r$, and reaches the next state
$s'$:

$$Q(s,a) \leftarrow Q(s,a) + \alpha\, \big[\, r + \gamma \max_{a'} Q(s',a') - Q(s,a)\, \big]$$

where $\alpha$ is the learning rate and $\gamma$ is the discount factor.
During training, the agent uses an *epsilon-greedy* policy: with
probability $\varepsilon$ it chooses a random action (exploration), and
otherwise it chooses the action with the highest Q value (exploitation).
The values of $\alpha$ and $\varepsilon$ are decreased linearly during
training to support convergence.

```
ALGORITHM: Q-Learning (Self-Play for Pig)
Input:  episodes, alpha_start, alpha_end, eps_start, eps_end
Output: Q-table

  Q(s,a) <- 0 for all (s,a)
  FOR episode = 1 TO episodes:
    s0, s1 <- 0;  turn <- 0
    WHILE game is not finished:
      i, j <- scores of the current player
      k <- 0   // beginning of turn, roll is mandatory
      LOOP:
        IF k = 0: action <- roll              // mandatory roll
        ELSE:     action <- eps-greedy(Q, s)
        IF action = hold:
          reward <- 1 if i+k >= 100, else 0
          Q(s,hold) <- Q(s,hold) + alpha * [target - Q(s,hold)]
          // target = reward if the player wins,
          //        = 1 - max_a' Q(opponent_state, a') otherwise
          BREAK
        ELSE: // roll
          die <- random(1..6)
          IF die = 1:
            Q(s,roll) <- ... update with opponent state
            BREAK
          k <- k + die
          IF i+k >= 100: update Q, BREAK
          Q(s,roll) <- ... update with next state
    Switch turns
```

Advantage: it does not require a transition model and can learn purely
from experience. Disadvantage: convergence is slow for large state
spaces, and the result depends on the number of episodes and the chosen
hyperparameters.

## References for This Section

[1] T. W. Neller and C. G. M. Presser, "Optimal Play of the Dice Game
    Pig," *The UMAP Journal*, vol. 25, no. 1, pp. 25-47, 2004.
