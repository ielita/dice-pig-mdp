# Formulasi MDP — Game Dadu Pig

Dokumen ini adalah spesifikasi acuan untuk implementasi. Semua kode (engine,
Value Iteration, Q-Learning) harus konsisten dengan definisi di sini.

## 0. Aturan permainan (ringkas)

Dua pemain bergiliran; pemain pertama yang mencapai skor tersimpan 100 menang.
Pada gilirannya, seorang pemain melempar satu dadu berulang kali:

- Dadu 2–6: nilainya ditambahkan ke "skor giliran"; pemain boleh melempar lagi
  atau berhenti (`hold`).
- Dadu 1: skor giliran hangus dan giliran berakhir.
- `hold`: skor giliran ditambahkan ke skor tersimpan, giliran berakhir.

Skor target G = 100.

## 1. Komponen MDP

Permainan dimodelkan sebagai MDP (S, A, P, R, γ) dari sudut pandang **pemain yang
sedang giliran**. Karena permainan simetris, satu fungsi nilai cukup untuk kedua
pemain — peran dibedakan lewat urutan argumen.

**State.** Setiap state adalah tripel:

$$s = (i, j, k)$$

dengan $i$ = skor tersimpan pemain yang giliran ($0 \le i \le 99$), $j$ = skor
tersimpan lawan ($0 \le j \le 99$), dan $k$ = skor giliran berjalan ($k \ge 0$).

**Aksi.** $\mathcal{A} = \{\text{roll}, \text{hold}\}$.

**Transisi.** Dadu adil, hasil $r \in \{1,\dots,6\}$ masing-masing berpeluang
$\tfrac{1}{6}$.

Untuk aksi `hold`:
- Jika $i + k \ge G$: state terminal, pemain menang.
- Selain itu: giliran beralih ke lawan, state menjadi $(j,\; i+k,\; 0)$.

Untuk aksi `roll`:
- $r = 1$: skor giliran hangus, giliran beralih ke lawan, state menjadi
  $(j,\; i,\; 0)$.
- $r \in \{2,\dots,6\}$: pemain sama melanjutkan di state $(i,\; j,\; k+r)$.

**Reward & horizon.** Imbalan $+1$ hanya di state terminal kemenangan (dari sudut
pandang pemain yang mencapai 100), dan $0$ di langkah lain. Permainan episodik dan
pasti berakhir, sehingga $\gamma = 1$. Dengan definisi ini, **fungsi nilai optimal
sama dengan peluang menang** — inilah yang menyatukan DP dan RL.

## 2. Persamaan Bellman (peluang menang)

Misalkan $P(i,j,k)$ = peluang pemain yang sedang giliran akhirnya memenangkan
permainan, dengan kedua pemain bermain optimal.

Nilai aksi `hold`:

$$
H(i,j,k) =
\begin{cases}
1 & \text{jika } i + k \ge G \\
1 - P(j,\; i+k,\; 0) & \text{selainnya}
\end{cases}
$$

(Kalau berhenti belum menang, kini lawan yang giliran; peluangmu menang = peluang
lawan **tidak** menang.)

Nilai aksi `roll`:

$$
R(i,j,k) = \tfrac{1}{6}\big[\,1 - P(j,\,i,\,0)\,\big]
         + \tfrac{1}{6}\sum_{r=2}^{6} P(i,\,j,\,k+r)
$$

(Suku pertama: peluang dapat 1, giliran beralih. Suku kedua: lima hasil aman yang
menaikkan skor giliran.)

Persamaan optimalitas Bellman:

$$
P(i,j,k) = \max\big\{\,H(i,j,k),\; R(i,j,k)\,\big\}
$$

Kebijakan optimal diekstraksi secara greedy terhadap nilai ini:

$$
\pi^{*}(i,j,k) = \arg\max_{a \in \{\text{roll},\text{hold}\}} \{H, R\}
$$

## 3. Mengapa butuh Value Iteration (dependensi siklik)

$P(i,j,k)$ bergantung pada $P(j,i,0)$ (lewat hasil dadu 1) dan $P(i,j,k+r)$. Aksi
`hold` memetakan ke state dengan total skor lebih tinggi ($i+j+k$), tetapi aksi
`roll`-dadu-1 memetakan ke $(j,i,0)$ yang **total skornya sama** ($i+j$). Akibatnya,
state-state dengan $i+j$ tetap saling bergantung dua arah antara $(i,j,\cdot)$ dan
$(j,i,\cdot)$ — sebuah siklus yang membuat state **tidak bisa** sekadar diurutkan
secara topologis.

Solusinya adalah **Value Iteration**: inisialisasi $P \leftarrow 0$ untuk semua
state non-terminal, lalu terapkan persamaan Bellman berulang sampai perubahan
maksimum antar-iterasi di bawah ambang $\varepsilon$ (mis. $10^{-9}$). Iterasi ini
konvergen dan merupakan inti penerapan Dynamic Programming.

## 4. Ukuran ruang state

Karena $k$ efektif dibatasi $0 \le k \le G - i$, jumlah state non-terminal di bawah
$\sim 10^{6}$ dan dalam praktik hanya ratusan ribu — ringan untuk CPU biasa, tanpa
GPU.

## 5. Pemetaan ke baseline Greedy dan ke RL

Ketiga strategi berdiri di atas kerangka MDP yang **sama**:

- **Greedy (heuristik).** Kebijakan tetap yang mengabaikan sebagian state, mis.
  *hold-at-20*: $\pi(i,j,k) = \text{hold}$ jika $k \ge 20$, selain itu `roll`. Tidak
  menyelesaikan persamaan Bellman — hanya aturan tangan. Varian sadar-skor: `hold`
  bila $i+k \ge G$, lebih agresif bila tertinggal jauh.
- **Dynamic Programming.** Value Iteration di atas; butuh model dadu yang diketahui,
  menghasilkan $\pi^{*}$ eksak.
- **Q-Learning (RL).** State, aksi, dan reward identik, tetapi model dadu tidak
  dipakai eksplisit. Agen belajar lewat self-play dengan pembaruan

  $$
  Q(s,a) \leftarrow Q(s,a) + \alpha\big[\,r + \max_{a'} Q(s',a') - Q(s,a)\,\big],
  \qquad \gamma = 1.
  $$

  Karena reward terminal $=1$ untuk menang, $Q$ konvergen ke peluang menang yang sama
  yang dihitung DP.

## Referensi

Neller, T. W., & Presser, C. G. M. (2004). Optimal Play of the Dice Game Pig.
*The UMAP Journal*, 25(1), 25–47.