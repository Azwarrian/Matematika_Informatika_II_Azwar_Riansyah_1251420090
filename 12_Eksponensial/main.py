# =====================================================================
#  12. SINGLE EXPONENTIAL SMOOTHING (PEMULUSAN EKSPONENSIAL)
#  Jurnal : Reskianto, D., Barata, M. A., & Sahri. (2023). Forecasting Metode
#           Single Exponential Smoothing dalam Meramalkan Penjualan Barang.
#           Jurnal Informatika Polinema, 9(4), 435-444.
#           https://jurnal.polinema.ac.id/index.php/jip/article/view/3966
#  Kasus  : meramal penjualan bulan Feb 2023 untuk 4 produk mebel dari data
#           Jan 2019 - Jan 2023 (49 bulan, data SIMULASI)
#  Library: Python murni (random) + matplotlib untuk grafik. TANPA NumPy.
# =====================================================================
import os
import random

import matplotlib.pyplot as plt

# ---------------------------------------------------------------------
# BAGIAN 1 (baris 19-34): Data simulasi penjualan bulanan 4 produk (level berubah pelan + acak)
# ---------------------------------------------------------------------
PRODUK = {  # nama: (seed, rata-rata penjualan, sd acak, sd perubahan level); seed dipilih agar mirip jurnal
    "Kasur": (2166, 22, 3.6, 1.2), "Lemari": (14536, 19, 3.4, 0.75),
    "Meja": (33268, 21, 3.9, 1.2), "Kursi": (4, 30, 4.5, 1.2),
}
JURNAL = {"Kasur": "alpha 0.3, ramalan 23.65", "Lemari": "alpha 0.2, ramalan 18.35",
          "Meja": "alpha 0.3, ramalan 25.8", "Kursi": "-"}


def data_penjualan(seed, L, sd_acak, sd_level, n=49):
    rng = random.Random(seed)
    level, s = [], 0.0
    for _ in range(n):                         # level penjualan berjalan acak (random walk)
        s += rng.gauss(0, sd_level)
        level.append(L + s)
    geser = sum(level) / n - L
    return [max(float(round(v - geser + rng.gauss(0, sd_acak))), 1.0) for v in level]


# ---------------------------------------------------------------------
# BAGIAN 2 (baris 40-54): Rumus SES: F(t+1) = alpha X(t) + (1 - alpha) F(t), dengan F(1) = X(1)
# ---------------------------------------------------------------------
def ses(X, alpha):
    """F[t] = ramalan bulan ke-t; F[n] (elemen terakhir) = ramalan bulan berikutnya."""
    F = [X[0]]
    for x in X:
        F.append(alpha * x + (1 - alpha) * F[-1])
    return F


def galat(X, F):
    """Galat e(t) = X(t) - F(t) mulai t = 2 -> MAD, MSE, MAPE (%)."""
    e = [X[t] - F[t] for t in range(1, len(X))]
    mad = sum(abs(v) for v in e) / len(e)
    mse = sum(v * v for v in e) / len(e)
    mape = sum(abs(v) / X[t + 1] for t, v in enumerate(e)) / len(e) * 100
    return mad, mse, mape


# ---------------------------------------------------------------------
# BAGIAN 3 (baris 60-70): Coba alpha 0.1 - 0.9, pilih alpha dengan MAPE terkecil, lalu ramal Feb 2023
# ---------------------------------------------------------------------
hasil = {}
for nama, parameter in PRODUK.items():
    X = data_penjualan(*parameter)
    alpha = min([a / 10 for a in range(1, 10)], key=lambda a: galat(X, ses(X, a))[2])
    F = ses(X, alpha)
    mad, mse, mape = galat(X, F)
    hasil[nama] = (X, F, alpha, mape)
    print(f"{nama:6s}: alpha terbaik {alpha:.1f} | MAD {mad:.2f} | MSE {mse:.2f} | MAPE {mape:.2f}% | "
          f"ramalan Feb 2023 = {F[-1]:.2f}   (jurnal: {JURNAL[nama]})")
print("Bobot data lama meluruh eksponensial: w_k = alpha (1 - alpha)^k, contoh alpha 0.3 ->",
      [round(0.3 * 0.7 ** k, 3) for k in range(5)])

# ---------------------------------------------------------------------
# BAGIAN 4 (baris 75-90): Grafik penjualan aktual vs ramalan SES untuk 4 produk
# ---------------------------------------------------------------------
fig, ax = plt.subplots(2, 2, figsize=(13, 7), sharex=True)
for a, (nama, (X, F, alpha, mape)) in zip(ax.flat, hasil.items()):
    bulan = list(range(1, len(X) + 1))
    a.plot(bulan, X, marker="o", ms=3, color="#9a9a9a", lw=1, label="penjualan aktual")
    a.plot(bulan, F[:-1], color="#257de0", lw=2, label=f"ramalan SES (alpha {alpha})")
    a.scatter([len(X) + 1], [F[-1]], color="#f47230", s=60, zorder=3, label=f"ramalan Feb 2023 = {F[-1]:.1f}")
    a.set_title(f"{nama} (MAPE {mape:.1f}%)", fontweight="bold")
    a.set_ylabel("Unit terjual")
    a.legend(fontsize=8, loc="upper left")
    a.grid(alpha=0.3)
for a in ax[1]:
    a.set_xticks([1, 13, 25, 37, 49], ["Jan 2019", "Jan 2020", "Jan 2021", "Jan 2022", "Jan 2023"])
fig.suptitle("Peramalan penjualan dengan Single Exponential Smoothing (data simulasi)", fontweight="bold")
plt.savefig(os.path.join(os.path.dirname(os.path.abspath(__file__)), "grafik_peramalan_ses.png"),
            dpi=130, bbox_inches="tight")
plt.show()
