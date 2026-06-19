<!-- Tabel II: Matriks Head-to-Head Win-Rate (baris vs kolom) -->
<!-- Data diperbarui setelah Q-Learning dilatih 500K episode, seed = 42. -->

|                    | Hold-at-20 | Score-Aware | Optimal (VI) | Q-Learning |
|--------------------|:----------:|:-----------:|:------------:|:----------:|
| **Hold-at-20**     |     —      |    50,8%    |    45,9%     |   93,9%    |
| **Score-Aware**    |   49,3%    |      —      |    44,9%     |   93,8%    |
| **Optimal (VI)**   |   54,1%    |    55,1%    |      —       |   95,5%    |
| **Q-Learning**     |    6,1%    |     6,2%    |     4,5%     |     —      |

*10.000 match per pasangan, swap\_first = True, seed = 42.*
