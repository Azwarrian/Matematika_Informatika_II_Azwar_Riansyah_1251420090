# =====================================================================
#  04. FUZZY C-MEANS (FCM)
#  Jurnal : Dani, U., Oktavianto, H., & Al Faruq, H. A. (2022). Implementasi Algoritma
#           Fuzzy C-Means untuk Pengelompokan Kabupaten atau Kota di Jawa Timur
#           Berdasarkan Tingkat Kesejahteraan. JASIE, 4(2), 78-84.
#           https://jurnal.unmuhjember.ac.id/index.php/JASIE/article/view/18822
#  Kasus  : mengelompokkan 38 kabupaten/kota (W01-W38) berdasarkan 5 indikator
#           kesejahteraan (data SIMULASI, bukan angka BPS)
#  Library: Python murni (math, random) + matplotlib untuk grafik. TANPA NumPy.
# =====================================================================
import math
import os
import random

import matplotlib.pyplot as plt

# ---------------------------------------------------------------------
# BAGIAN 1 (baris 20-33): Data simulasi 38 wilayah x 5 indikator, lalu standarisasi z-score
# ---------------------------------------------------------------------
INDIKATOR = ["Penduduk miskin (%)", "IPM", "Pengangguran (%)", "Lama sekolah (th)", "Pengeluaran (jt)"]
KELOMPOK = [  # (banyak wilayah, rata-rata indikator)
    (9, [6.0, 81.0, 5.7, 10.0, 14.6]),       # wilayah sejahtera tinggi (kota)
    (16, [11.2, 72.0, 4.8, 8.0, 11.1]),      # sejahtera sedang
    (13, [15.5, 64.6, 3.3, 6.8, 9.5]),       # sejahtera rendah
]
SEBAR = [1.8, 2.8, 0.8, 0.7, 1.1]            # simpangan baku tiap indikator di dalam kelompok
random.seed(4)
data = [[random.gauss(m, s) for m, s in zip(rata, SEBAR)] for n, rata in KELOMPOK for _ in range(n)]
nama = [f"W{i + 1:02d}" for i in range(len(data))]
n, p = len(data), len(INDIKATOR)
mean = [sum(x[j] for x in data) / n for j in range(p)]
sd = [math.sqrt(sum((x[j] - mean[j]) ** 2 for x in data) / (n - 1)) for j in range(p)]
X = [[(x[j] - mean[j]) / sd[j] for j in range(p)] for x in data]      # z = (x - rata) / sd


# ---------------------------------------------------------------------
# BAGIAN 2 (baris 39-61): Algoritma FCM (pembobot m = 2) dan indeks validitas PCI
# ---------------------------------------------------------------------
def fcm(X, c, m=2, maks_iter=100, xi=1e-6):
    random.seed(1)
    U = [[random.random() for _ in range(c)] for _ in X]               # keanggotaan awal acak
    U = [[u / sum(baris) for u in baris] for baris in U]                # tiap baris berjumlah 1
    P_lama = 0.0
    for t in range(1, maks_iter + 1):
        # pusat klaster V_kj = SUM_i u_ik^m x_ij / SUM_i u_ik^m
        V = [[sum(U[i][k] ** m * X[i][j] for i in range(len(X))) / sum(U[i][k] ** m for i in range(len(X)))
              for j in range(len(X[0]))] for k in range(c)]
        # jarak kuadrat d_ik^2 = ||x_i - V_k||^2 dan fungsi objektif P_t = SUM SUM d_ik^2 u_ik^m
        D2 = [[sum((a - b) ** 2 for a, b in zip(x, v)) + 1e-12 for v in V] for x in X]
        P = sum(D2[i][k] * U[i][k] ** m for i in range(len(X)) for k in range(c))
        # keanggotaan baru u_ik = (d_ik^2)^(-1/(m-1)) / SUM_j (d_ij^2)^(-1/(m-1))
        U = [[d ** (-1 / (m - 1)) / sum(e ** (-1 / (m - 1)) for e in baris) for d in baris] for baris in D2]
        if abs(P - P_lama) < xi:                                        # berhenti jika |P_t - P_(t-1)| < xi
            break
        P_lama = P
    return U, V, t


def pci(U):
    """Partition Coefficient Index = (1/n) SUM_i SUM_k u_ik^2 (makin besar makin baik)."""
    return sum(u * u for baris in U for u in baris) / len(U)


# ---------------------------------------------------------------------
# BAGIAN 3 (baris 67-83): Pilih c dengan PCI terbesar, lalu tampilkan profil tiap klaster
# ---------------------------------------------------------------------
skor = {c: pci(fcm(X, c)[0]) for c in range(3, 9)}
for c, s in skor.items():
    print(f"  c = {c}: PCI = {s:.4f}")
c = max(skor, key=skor.get)
print(f"-> c terbaik (PCI terbesar) = {c}   (jurnal: c = 3)")

U, V, iterasi = fcm(X, c)
label = [max(range(c), key=u.__getitem__) for u in U]
urut = sorted(range(c), key=lambda k: -V[k][1])                  # urutkan klaster dari IPM tertinggi
NAMA_K = ["Sejahtera tinggi", "Sejahtera sedang", "Sejahtera rendah"] + [f"Klaster {i}" for i in range(4, 9)]
print(f"FCM konvergen pada iterasi ke-{iterasi}")
for i, k in enumerate(urut):
    pusat = [V[k][j] * sd[j] + mean[j] for j in range(p)]       # pusat dikembalikan ke satuan asli
    print(f"  {NAMA_K[i]:16s}: {label.count(k):2d} wilayah | " +
          ", ".join(f"{ind.split(' (')[0]} {v:.1f}" for ind, v in zip(INDIKATOR, pusat)))
batas = [nama[i] for i in range(n) if max(U[i]) < 0.6]
print(f"  Wilayah 'perbatasan' (keanggotaan maks < 0,6): {batas}")

# ---------------------------------------------------------------------
# BAGIAN 4 (baris 88-104): Grafik derajat keanggotaan fuzzy tiap wilayah (batang bertumpuk)
# ---------------------------------------------------------------------
posisi = {k: i for i, k in enumerate(urut)}
urutan_w = sorted(range(n), key=lambda i: (posisi[label[i]], -max(U[i])))
warna = ["#00b894", "#f2a600", "#ec4647", "#257de0", "#6a4ce2", "#ee7fac", "#666666", "#008a17"]
fig, ax = plt.subplots(figsize=(13, 4.8))
bawah = [0.0] * n
for i, k in enumerate(urut):
    tinggi = [U[w][k] for w in urutan_w]
    ax.bar(range(n), tinggi, bottom=bawah, color=warna[i], label=NAMA_K[i])
    bawah = [b + t for b, t in zip(bawah, tinggi)]
ax.set_xticks(range(n), [nama[w] for w in urutan_w], rotation=90, fontsize=8)
ax.set_ylabel("Derajat keanggotaan u (total = 1)")
ax.set_title("FCM: tiap wilayah punya derajat keanggotaan di setiap klaster", fontweight="bold")
ax.legend(ncol=c, loc="upper center", bbox_to_anchor=(0.5, -0.18))
ax.set_ylim(0, 1)
plt.savefig(os.path.join(os.path.dirname(os.path.abspath(__file__)), "grafik_keanggotaan_fcm.png"),
            dpi=130, bbox_inches="tight")
plt.show()
