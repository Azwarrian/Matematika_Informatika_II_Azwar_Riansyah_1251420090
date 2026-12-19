# =====================================================================
#  21. ALGORITMA STRASSEN & PANDANGAN TENSOR (ALPHATENSOR)
#  Jurnal : Fawzi, A., dkk. (2022). Discovering faster matrix multiplication
#           algorithms with reinforcement learning. Nature, 610, 47-53.
#           https://pmc.ncbi.nlm.nih.gov/articles/PMC9534758/
#  Kasus  : perkalian matriks n x n dengan 7 perkalian blok (Strassen) dibanding
#           8 perkalian blok (cara biasa); Strassen = dekomposisi tensor rank 7
#  Library: Python murni (random, time, itertools) + matplotlib. TANPA NumPy.
# =====================================================================
import os
import random
import time
from itertools import product

import matplotlib.pyplot as plt


# ---------------------------------------------------------------------
# BAGIAN 1 (baris 21-40): Operasi dasar matriks: tambah, kurang, perkalian biasa, pecah & gabung blok
# ---------------------------------------------------------------------
def tambah(A, B):
    return [[a + b for a, b in zip(ra, rb)] for ra, rb in zip(A, B)]


def kurang(A, B):
    return [[a - b for a, b in zip(ra, rb)] for ra, rb in zip(A, B)]


def kali_biasa(A, B):
    """C[i][j] = SUM_k A[i][k] B[k][j]  -> n^3 perkalian skalar."""
    return [[sum(a * b for a, b in zip(baris, kolom)) for kolom in zip(*B)] for baris in A]


def pecah(M):
    h = len(M) // 2
    return [r[:h] for r in M[:h]], [r[h:] for r in M[:h]], [r[:h] for r in M[h:]], [r[h:] for r in M[h:]]


def gabung(C11, C12, C21, C22):
    return [a + b for a, b in zip(C11, C12)] + [a + b for a, b in zip(C21, C22)]


# ---------------------------------------------------------------------
# BAGIAN 2 (baris 46-62): Algoritma Strassen rekursif: 7 perkalian blok M1..M7 (bukan 8)
# ---------------------------------------------------------------------
def strassen(A, B, batas=32):
    if len(A) <= batas:                             # matriks kecil: cara biasa lebih cepat
        return kali_biasa(A, B)
    A11, A12, A21, A22 = pecah(A)
    B11, B12, B21, B22 = pecah(B)
    M1 = strassen(tambah(A11, A22), tambah(B11, B22), batas)
    M2 = strassen(tambah(A21, A22), B11, batas)
    M3 = strassen(A11, kurang(B12, B22), batas)
    M4 = strassen(A22, kurang(B21, B11), batas)
    M5 = strassen(tambah(A11, A12), B22, batas)
    M6 = strassen(kurang(A21, A11), tambah(B11, B12), batas)
    M7 = strassen(kurang(A12, A22), tambah(B21, B22), batas)
    C11 = tambah(kurang(tambah(M1, M4), M5), M7)    # C11 = M1 + M4 - M5 + M7
    C12 = tambah(M3, M5)                            # C12 = M3 + M5
    C21 = tambah(M2, M4)                            # C21 = M2 + M4
    C22 = tambah(kurang(M1, M2), tambah(M3, M6))    # C22 = M1 - M2 + M3 + M6
    return gabung(C11, C12, C21, C22)


# ---------------------------------------------------------------------
# BAGIAN 3 (baris 68-77): Pandangan jurnal: Strassen = 7 suku u_r x v_r x w_r dari tensor perkalian 2x2
# ---------------------------------------------------------------------
# urutan koefisien: (A11, A12, A21, A22), (B11, B12, B21, B22), (C11, C12, C21, C22)
U = [[1, 0, 0, 1], [0, 0, 1, 1], [1, 0, 0, 0], [0, 0, 0, 1], [1, 1, 0, 0], [-1, 0, 1, 0], [0, 1, 0, -1]]
V = [[1, 0, 0, 1], [1, 0, 0, 0], [0, 1, 0, -1], [-1, 0, 1, 0], [0, 0, 0, 1], [1, 1, 0, 0], [0, 0, 1, 1]]
Wc = [[1, 0, 0, 1], [0, 0, 1, -1], [0, 1, 0, 1], [1, 0, 1, 0], [-1, 1, 0, 0], [0, 0, 0, 1], [1, 0, 0, 0]]
# tensor perkalian T[a][b][c] = 1 jika A_ik x B_kj ikut menyusun C_ij (cara biasa: 8 angka 1)
T = {(2 * i + k, 2 * k + j, 2 * i + j) for i, j, k in product(range(2), repeat=3)}
cocok = all(sum(U[r][a] * V[r][b] * Wc[r][c] for r in range(7)) == ((a, b, c) in T)
            for a, b, c in product(range(4), repeat=3))
print(f"Tensor perkalian 2x2 berukuran 4x4x4 berisi {len(T)} angka 1 (= 8 perkalian cara biasa)")
print(f"Jumlah 7 suku u_r x v_r x w_r Strassen sama dengan tensor tersebut: {cocok}  (rank 7)")

# ---------------------------------------------------------------------
# BAGIAN 4 (baris 82-96): Uji kebenaran, hitung banyak perkalian, dan ukur waktu
# ---------------------------------------------------------------------
random.seed(21)
for n in (64, 128, 256):
    A = [[random.uniform(-1, 1) for _ in range(n)] for _ in range(n)]
    B = [[random.uniform(-1, 1) for _ in range(n)] for _ in range(n)]
    t0 = time.perf_counter(); C1 = kali_biasa(A, B); t_biasa = time.perf_counter() - t0
    t0 = time.perf_counter(); C2 = strassen(A, B); t_str = time.perf_counter() - t0
    beda = max(abs(a - b) for r1, r2 in zip(C1, C2) for a, b in zip(r1, r2))
    print(f"n = {n:3d}: selisih maks Strassen vs biasa = {beda:.1e} | waktu biasa {t_biasa * 1000:6.1f} ms, "
          f"Strassen {t_str * 1000:6.1f} ms")
ukuran = [2 ** k for k in range(1, 13)]
biasa = [n ** 3 for n in ukuran]                      # 8^k = n^3
penuh = [7 ** k for k in range(1, 13)]                # 7^k = n^log2(7) = n^2.807
for n, b, s in zip(ukuran, biasa, penuh):
    if n in (2, 64, 1024, 4096):
        print(f"  n = {n:4d}: perkalian biasa {b:>15,} | Strassen {s:>15,} | hemat {(1 - s / b) * 100:5.1f}%")

# ---------------------------------------------------------------------
# BAGIAN 5 (baris 101-115): Grafik banyak perkalian skalar vs ukuran matriks: O(n^3) vs O(n^2.807)
# ---------------------------------------------------------------------
fig, ax = plt.subplots(figsize=(8.5, 4.8))
ax.loglog(ukuran, biasa, marker="o", color="gray", lw=2, base=2, label="perkalian biasa: n^3 (8 blok)")
ax.loglog(ukuran, penuh, marker="o", color="#257de0", lw=2, base=2, label="Strassen: n^2.807 (7 blok)")
for n, b, s in zip(ukuran, biasa, penuh):
    if n in (16, 256, 4096):
        ax.annotate(f"hemat {(1 - s / b) * 100:.0f}%", (n, s), textcoords="offset points", xytext=(0, -18),
                    ha="center", fontsize=9, color="#257de0")
ax.set_xlabel("Ukuran matriks n (skala log2)")
ax.set_ylabel("Banyak perkalian skalar (skala log)")
ax.set_title("Strassen: 7 perkalian blok -> makin besar n, makin banyak penghematan", fontweight="bold")
ax.legend()
ax.grid(alpha=0.3)
plt.savefig(os.path.join(os.path.dirname(os.path.abspath(__file__)), "grafik_jumlah_perkalian.png"),
            dpi=130, bbox_inches="tight")
plt.show()
