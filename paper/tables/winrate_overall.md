<!-- Tabel I: Win-Rate Keseluruhan Round-Robin (10.000 match per pasangan) -->
<!-- Data diperbarui setelah Q-Learning dilatih 500K episode, seed = 42. -->

| Strategi           | Menang | Total Match | Win-Rate |
|--------------------|-------:|------------:|---------:|
| Optimal (VI)       | 20.464 |      30.000 |   68,2%  |
| Hold-at-20         | 19.063 |      30.000 |   63,5%  |
| Score-Aware Greedy | 18.800 |      30.000 |   62,7%  |
| Q-Learning         |  1.673 |      30.000 |    5,6%  |

*Seed = 42, swap\_first = True. Q-Learning dilatih 500K episode.*
