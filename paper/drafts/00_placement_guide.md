# Figure and Table Placement Guide

## Paper Structure (IEEE Template)

| Section | Title | Status |
|---------|-------|--------|
| I       | Introduction | Drafted in the working paper |
| II      | Theoretical Background | Draft available (`paper/drafts/02_dasar_teori.md`) |
| III     | Modeling and Implementation | Draft available (`paper/drafts/03_pemodelan.md`) |
| IV      | Results and Analysis | Draft available (`paper/drafts/04_results_analysis.md`) |
| V       | Conclusion | To be finalized |
|         | Abstract | Drafted in the working paper |
|         | Keywords | Drafted in the working paper |

---

## Figure List

| File | Description | Placement |
|------|-------------|-----------|
| `figures/heatmap_j00.png` | VI vs Q-Learning policy heatmap, j=0 | **III.B** or **IV** - optimal roll/hold regions |
| `figures/heatmap_j20.png` | Same, j=20 | **IV** - compare boundary shifts |
| `figures/heatmap_j40.png` | Same, j=40 | **IV** or appendix |
| `figures/heatmap_j60.png` | Same, j=60 | **IV** or appendix |
| `figures/heatmap_j80.png` | Same, j=80 | **IV** - far-behind case |
| `figures/tournament_results.png` | Win-rate bar chart + h2h heatmap | **IV.A** - round-robin results |
| `figures/vi_convergence.png` | VI convergence curve (log delta vs iteration) | **IV.B** - convergence analysis |
| `figures/q_learning_curve.png` | Q learning curve (agreement + win-rate vs episode) | **IV.C** - Q-learning analysis |
| `figures/match_animation.gif` | Single-match animation (GIF) | Not for the printed paper; digital appendix |

**Suggestion:** Select 2-3 heatmaps (j=0, j=40, j=80) to avoid overcrowding.
For a two-column IEEE paper, use `\begin{figure*}` for full-width figures.

---

## Table List

| File | Description | Placement |
|------|-------------|-----------|
| `paper/tables/winrate_overall.{md,tex}` | Table I: Overall win-rate | **IV.A** |
| `paper/tables/h2h_matrix.{md,tex}` | Table II: Head-to-head matrix | **IV.A** |
| `paper/tables/convergence_summary.tex` | Table III: Convergence summary | **IV.B** or **III.C** |

---

## Remaining Writing Tasks

1. **V. Conclusion** - summarize findings and answer the problem statement
2. **References** - check final IEEE formatting
3. **Final proofreading** - ensure equation numbering, figure numbering, and table numbering are consistent

## Data Regeneration Notes

The current CSV data in `experiments/results/` uses Q-Learning trained
for 500K episodes with seed 42. To regenerate the same experiment set:

```bash
# 1. Delete the old Q cache
del data\q_table.npz

# 2. Retrain Q-Learning for 500K episodes
python -c "import numpy as np; from src.policies.q_learning import train_q_learning, QPolicy; Q=train_q_learning(episodes=500000, seed=42); np.savez_compressed(QPolicy.default_path(), Q=Q)"

# 3. Rerun experiments
python -m experiments.run_tournament --matches 10000 --seed 42
python -m experiments.run_convergence --q-max-episodes 500000 --q-checkpoints 8 --eval-matches 500 --seed 42

# 4. Regenerate figures
python -m viz.charts --save
python -m viz.policy_heatmap --save --q
```
