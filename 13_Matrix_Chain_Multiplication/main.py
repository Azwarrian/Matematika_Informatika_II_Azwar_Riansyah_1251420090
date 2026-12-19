# =====================================================================
#  13. MATRIX CHAIN MULTIPLICATION (PEMROGRAMAN DINAMIS)
#  Jurnal : Thota, S., Bikku, T., & Rakshitha T. (2025). Hybrid optimization
#           technique for matrix chain multiplication using Strassen's
#           algorithm. F1000Research, 14:341.
#           https://f1000research.com/articles/14-341
#  Kasus  : rantai A1 A2 A3 A4 dengan ukuran p = [10, 30, 5, 60, 20]
#           (A1 = 10x30, A2 = 30x5, A3 = 5x60, A4 = 60x20), contoh pada jurnal
#  Library: Python murni (math, random, time) + matplotlib. TANPA NumPy.
# =====================================================================
import math
import os
import random
import time

import matplotlib.pyplot as plt

P = [10, 30, 5, 60, 20]
n = len(P) - 1


# ---------------------------------------------------------------------
# BAGIAN 1 (baris 25-51): Pemrograman dinamis: m[i][j] = biaya minimum, s[i][j] = posisi kurung
# ---------------------------------------------------------------------
def mcm(p):
    """m[i][j] = min_{i<=k<j} ( m[i][k] + m[k+1][j] + p[i-1] p[k] p[j] ),  m[i][i] = 0."""
    n = len(p) - 1
    m = [[0] * (n + 1) for _ in range(n + 1)]
    s = [[0] * (n + 1) for _ in range(n + 1)]
    for panjang in range(2, n + 1):                   # isi tabel dari rantai pendek ke panjang
        for i in range(1, n - panjang + 2):
            j = i + panjang - 1
            m[i][j] = math.inf
            for k in range(i, j):                      # coba semua tempat pemisah kurung
                biaya = m[i][k] + m[k + 1][j] + p[i - 1] * p[k] * p[j]
                if biaya < m[i][j]:
                    m[i][j], s[i][j] = biaya, k
    return m, s


def kurung(s, i, j):
    """Tulis urutan kurung optimal dari tabel s secara rekursif."""
    return f"A{i}" if i == j else f"({kurung(s, i, s[i][j])} x {kurung(s, s[i][j] + 1, j)})"


m, s = mcm(P)
print(f"p = {P}")
print("Tabel m[i][j] (biaya minimum mengalikan Ai..Aj):")
for i in range(1, n + 1):
    print("   " + " ".join(f"{m[i][j]:7d}" if j >= i else "      -" for j in range(1, n + 1)))
print(f"Urutan optimal: {kurung(s, 1, n)} dengan {m[1][n]:,} perkalian skalar")


# ---------------------------------------------------------------------
# BAGIAN 2 (baris 57-66): Pembanding: daftar SEMUA urutan kurung beserta biayanya (bilangan Catalan)
# ---------------------------------------------------------------------
def semua_urutan(i, j):
    """Hasil: daftar (teks, biaya, pohon). Pohon = nomor matriks atau pasangan (kiri, kanan)."""
    if i == j:
        return [(f"A{i}", 0, i)]
    hasil = []
    for k in range(i, j):
        for tk, bk, pk in semua_urutan(i, k):
            for tn, bn, pn in semua_urutan(k + 1, j):
                hasil.append((f"({tk} x {tn})", bk + bn + P[i - 1] * P[k] * P[j], (pk, pn)))
    return hasil


# ---------------------------------------------------------------------
# BAGIAN 3 (baris 72-97): Kalikan matriks sungguhan dengan tiap urutan: hasil sama, waktu berbeda
# ---------------------------------------------------------------------
random.seed(13)
MATRIKS = {i: [[random.random() for _ in range(P[i])] for _ in range(P[i - 1])] for i in range(1, n + 1)}


def kali(A, B):
    """Perkalian matriks biasa: C[i][j] = SUM_k A[i][k] B[k][j]."""
    return [[sum(a * b for a, b in zip(baris, kolom)) for kolom in zip(*B)] for baris in A]


def hitung(pohon):
    return MATRIKS[pohon] if isinstance(pohon, int) else kali(hitung(pohon[0]), hitung(pohon[1]))


urutan = semua_urutan(1, n)
waktu, hasil_kali = [], []
for teks, biaya, pohon in urutan:
    t0 = time.perf_counter()
    for _ in range(20):                                # diulang 20x agar waktu lebih stabil
        C = hitung(pohon)
    waktu.append((time.perf_counter() - t0) / 20 * 1000)
    hasil_kali.append(C)
    print(f"  {teks:28s} biaya {biaya:7,d} perkalian | waktu {waktu[-1]:6.2f} ms")
beda = max(abs(a - b) for C in hasil_kali for ra, rb in zip(C, hasil_kali[0]) for a, b in zip(ra, rb))
print(f"Jumlah urutan kurung = {len(urutan)} (Catalan C(3)); selisih maks hasil kali = {beda:.1e} (hasil sama)")
print("Kesimpulan: urutan kurung tidak mengubah hasil, tetapi sangat mengubah jumlah perkalian dan")
print("waktu komputasi. Pemrograman dinamis menemukan urutan termurah dalam O(n^3).")

# ---------------------------------------------------------------------
# BAGIAN 4 (baris 102-115): Grafik biaya (perkalian skalar) tiap urutan kurung, urutan optimal disorot
# ---------------------------------------------------------------------
fig, ax = plt.subplots(figsize=(9.5, 4.8))
label = [t[0][1:-1] for t in urutan]                       # buang kurung terluar agar ringkas
warna = ["#00b894" if t[1] == m[1][n] else "#c2c2c2" for t in urutan]
batang = ax.barh(label, [t[1] for t in urutan], color=warna)
for b, t, w in zip(batang, urutan, waktu):
    ax.text(b.get_width() + 500, b.get_y() + b.get_height() / 2, f"{t[1]:,} kali  ({w:.2f} ms)", va="center")
ax.set_xlabel("Jumlah perkalian skalar")
ax.set_xlim(0, max(t[1] for t in urutan) * 1.35)
ax.invert_yaxis()
ax.set_title(f"Matrix chain p = {P}: urutan optimal DP (hijau) {m[1][n]:,} perkalian", fontweight="bold")
ax.grid(axis="x", alpha=0.3)
plt.savefig(os.path.join(os.path.dirname(os.path.abspath(__file__)), "grafik_biaya_urutan_kurung.png"),
            dpi=130, bbox_inches="tight")
plt.show()
