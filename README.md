# Modeling the Dice Game Pig as a Markov Decision Process

This repository contains an implementation and experimental study of the dice
game Pig as a Markov Decision Process (MDP). The project compares three
decision-making approaches:

- greedy heuristic policies,
- Dynamic Programming through Value Iteration,
- tabular Q-Learning through self-play.

The goal is to evaluate how closely simple heuristics and model-free learning
can approach the policy obtained by solving the Bellman optimality equation.

## Project Structure

```text
src/
  game.py                      Pig game engine
  tournament.py                Round-robin tournament runner
  metrics.py                   Result aggregation utilities
  policies/
    greedy.py                  Hold-at-N and score-aware greedy policies
    value_iteration.py         Value Iteration solver
    q_learning.py              Tabular Q-Learning implementation

experiments/
  run_tournament.py            Strategy comparison experiment
  run_convergence.py           VI convergence and Q-Learning learning curve
  results/                     Generated CSV outputs

viz/
  charts.py                    Tournament and convergence plots
  policy_heatmap.py            Policy heatmap visualization

paper/
  drafts/                      Paper section drafts
  tables/                      Tables used in the paper

figures/                       Generated figures for analysis
data/                          Cached VI and Q-Learning tables
doc/                           Paper template and working document
```

## Installation

Use Python 3.8 or newer.

```bash
pip install -r requirements.txt
```

The project depends on NumPy, pandas, matplotlib, and tqdm.

## Running the Experiments

Train or load the Value Iteration and Q-Learning policies, then run the
round-robin tournament:

```bash
python -m experiments.run_tournament --matches 10000 --seed 42
```

Run the convergence experiments:

```bash
python -m experiments.run_convergence --q-max-episodes 500000 --q-checkpoints 8 --eval-matches 500 --seed 42
```

Regenerate figures:

```bash
python -m viz.charts --save
python -m viz.policy_heatmap --save --q
```

## Latest Experimental Results

The current tournament uses 10,000 matches per pair, swap-first evaluation, and
seed 42. The Q-Learning policy was trained for 500,000 episodes.

| Strategy | Wins | Matches | Win-rate |
|---|---:|---:|---:|
| Optimal (VI) | 20,464 | 30,000 | 68.2% |
| Hold-at-20 | 19,063 | 30,000 | 63.5% |
| Score-Aware Greedy | 18,800 | 30,000 | 62.7% |
| Q-Learning | 1,673 | 30,000 | 5.6% |

Value Iteration converged in 343 iterations with
`P(0,0,0) ≈ 0.5306`, indicating a small first-player advantage under optimal
play. The Q-Learning policy reached 49.51% agreement with the Value Iteration
policy after 500,000 episodes, but it was not yet competitive in tournament
play.

## Notes

Generated CSV results and figures are included because they are used directly in
the paper draft. Python cache files, local editor files, and compiled binaries
are ignored.
