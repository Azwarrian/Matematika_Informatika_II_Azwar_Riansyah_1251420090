# =====================================================================
#  20. NILAI & VEKTOR EIGEN - ANALYTICAL HIERARCHY PROCESS (AHP)
#  Jurnal : Iflakhah, N., & Hafiyusholeh, M. (2021). Analytical Hierarchy Process
#           (AHP) dalam Menentukan Penerima Beasiswa Bidikmisi. AXIOM, 10(1), 82-93.
#           https://jurnal.uinsu.ac.id/index.php/axiom/article/view/8837
#  Kasus  : bobot 4 kriteria beasiswa dari matriks perbandingan berpasangan jurnal,
#           lalu dipakai untuk memeringkat 39 pendaftar (nilai pendaftar SIMULASI)
#  Library: Python murni (random) + matplotlib untuk grafik. TANPA NumPy.
# =====================================================================
import os
import random

import matplotlib.pyplot as plt

# ---------------------------------------------------------------------
# BAGIAN 1 (baris 18-24): Matriks perbandingan berpasangan A dari jurnal (a_ji = 1 / a_ij)
# ---------------------------------------------------------------------
KRITERIA = ["Pekerjaan orang tua", "Rumah tinggal", "Ekonomi", "Pendidikan"]
A = [[1, 0.3684, 0.2370, 0.5507],
     [2.7144, 1, 0.5, 1.8171],
     [4.2172, 2, 1, 1.9574],
     [1.8171, 0.5501, 0.5107, 1]]
n = len(A)
RI = {3: 0.58, 4: 0.90, 5: 1.12}                 # indeks acak (Random Index) Saaty

# ---------------------------------------------------------------------
# BAGIAN 2 (baris 29-31): Cara manual jurnal: normalisasi kolom, lalu rata-rata tiap baris = bobot w
# ---------------------------------------------------------------------
jumlah_kolom = [sum(A[i][j] for i in range(n)) for j in range(n)]
normal = [[A[i][j] / jumlah_kolom[j] for j in range(n)] for i in range(n)]
w_manual = [sum(baris) / n for baris in normal]


# ---------------------------------------------------------------------
# BAGIAN 3 (baris 37-53): Vektor eigen utama dengan metode pangkat: w(k+1) = A w(k) / jumlah(A w(k))
# ---------------------------------------------------------------------
def kali(A, w):
    return [sum(a * b for a, b in zip(baris, w)) for baris in A]


w = [1 / n] * n
for _ in range(100):
    Aw = kali(A, w)
    w = [v / sum(Aw) for v in Aw]
# nilai eigen maksimum: A w = lambda_max w  ->  lambda_max = rata-rata (A w)_i / w_i
lam_max = sum(a / b for a, b in zip(kali(A, w), w)) / n
CI = (lam_max - n) / (n - 1)                     # Consistency Index
CR = CI / RI[n]                                  # Consistency Ratio (konsisten jika CR <= 0,1)
print(f"{'Kriteria':22s} {'normalisasi':>11} {'vektor eigen':>12} {'jurnal':>7}")
for nama, a, b, j in zip(KRITERIA, w_manual, w, [0.1014, 0.2743, 0.4389, 0.1854]):
    print(f"{nama:22s} {a:11.4f} {b:12.4f} {j:7.4f}")
print(f"lambda_max = {lam_max:.4f} (jurnal 4,0323), CI = {CI:.4f}, CR = {CR:.4f} "
      f"-> {'konsisten' if CR <= 0.1 else 'TIDAK konsisten'}")

# ---------------------------------------------------------------------
# BAGIAN 4 (baris 58-63): Pakai bobot untuk memeringkat 39 pendaftar (skor = SUM bobot x nilai kriteria)
# ---------------------------------------------------------------------
random.seed(20)
pendaftar = {f"M{i + 1:02d}": [random.uniform(0.2, 1.0) for _ in KRITERIA] for i in range(39)}
skor = {nama: sum(b * v for b, v in zip(w, nilai)) for nama, nilai in pendaftar.items()}
peringkat = sorted(skor, key=skor.get, reverse=True)
print(f"12 penerima beasiswa (kuota): {peringkat[:12]}")
print(f"Skor tertinggi {skor[peringkat[0]]:.4f}, batas lolos {skor[peringkat[11]]:.4f}")

# ---------------------------------------------------------------------
# BAGIAN 5 (baris 68-81): Grafik bobot kriteria (vektor eigen utama) beserta uji konsistensi
# ---------------------------------------------------------------------
urut = sorted(range(n), key=lambda i: w[i])
fig, ax = plt.subplots(figsize=(8.5, 4.2))
batang = ax.barh([KRITERIA[i] for i in urut], [w[i] * 100 for i in urut],
                 color=["#c2c2c2", "#c2c2c2", "#c2c2c2", "#257de0"])
for b, i in zip(batang, urut):
    ax.text(b.get_width() + 0.8, b.get_y() + b.get_height() / 2, f"{w[i] * 100:.2f}%", va="center")
ax.set_xlim(0, 55)
ax.set_xlabel("Bobot kriteria (%) = vektor eigen utama matriks perbandingan")
ax.set_title(f"AHP beasiswa: lambda_max = {lam_max:.4f}, CI = {CI:.4f}, CR = {CR:.4f} (<= 0,1 konsisten)",
             fontweight="bold", fontsize=10)
ax.grid(axis="x", alpha=0.3)
plt.savefig(os.path.join(os.path.dirname(os.path.abspath(__file__)), "grafik_bobot_kriteria_ahp.png"),
            dpi=130, bbox_inches="tight")
plt.show()
