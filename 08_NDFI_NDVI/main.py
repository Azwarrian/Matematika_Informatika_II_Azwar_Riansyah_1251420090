# =====================================================================
#  08. NORMALIZED DIFFERENCE VEGETATION INDEX (NDVI)
#  Jurnal : Denih, A., Anggraeni, I., & Runanto. (2024). Analisis Perubahan Luas
#           Lahan Hijau di Kota Bogor dengan Citra Landsat 8 Menggunakan NDVI.
#           JTIIK, 11(6). https://doi.org/10.25126/jtiik.1168771
#  Kasus  : perubahan luas lahan hijau tahun 2015 vs 2020 dari citra Landsat 8
#           100x100 piksel (1 piksel = 30 m x 30 m), citra SIMULASI
#  Library: Python murni (math, random) + matplotlib untuk grafik. TANPA NumPy.
# =====================================================================
import math
import os
import random

import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap

# ---------------------------------------------------------------------
# BAGIAN 1 (baris 20-45): Membuat citra simulasi band Red (Band 4) & NIR (Band 5) tahun 2015 & 2020
# ---------------------------------------------------------------------
N = 100
random.seed(8)
HUTAN = [(random.uniform(0, N), random.uniform(0, N), random.uniform(6, 15), random.uniform(0.5, 1.0))
         for _ in range(14)]                                    # (x, y, jari-jari, kerapatan) area hijau
TAMAN_BARU = [(30, 45, 7, 0.9), (70, 20, 6, 0.8), (80, 80, 8, 0.8)]  # penghijauan 2015 -> 2020


def citra(area_hijau, terang):
    """Hasilkan (Red, NIR) tiap piksel. Daun menyerap Red dan memantulkan NIR dengan kuat."""
    red, nir = [], []
    for y in range(N):
        for x in range(N):
            d = min(1.0, sum(h * math.exp(-((x - cx) ** 2 + (y - cy) ** 2) / (2 * r * r))
                             for cx, cy, r, h in area_hijau))         # kerapatan vegetasi 0..1
            if (x - 50) ** 2 + (y - 40) ** 2 < 15 ** 2:                # pusat kota: banyak bangunan
                d *= 0.2
            if abs(y - (0.3 * x + 62)) < 2.5:                          # sungai (air)
                r_, n_ = 0.06, 0.03
            else:
                r_, n_ = 0.15 - 0.10 * d, 0.18 + 0.32 * d
            red.append(terang * (r_ + random.gauss(0, 0.012)))
            nir.append(terang * (n_ + random.gauss(0, 0.012)))
    return red, nir


tahun = {2015: citra(HUTAN, terang=1.0), 2020: citra(HUTAN + TAMAN_BARU, terang=1.15)}

# ---------------------------------------------------------------------
# BAGIAN 2 (baris 50-58): Hitung NDVI = (NIR - Red) / (NIR + Red), lalu klasifikasi dengan ambang
# ---------------------------------------------------------------------
KELAS = ["Air / awan", "Non-vegetasi", "Vegetasi jarang", "Vegetasi rapat"]


def kelas_ndvi(v):
    return 0 if v < 0 else (1 if v < 0.2 else (2 if v < 0.4 else 3))


ndvi = {t: [(n - r) / (n + r) for r, n in zip(*rn)] for t, rn in tahun.items()}
kelas = {t: [kelas_ndvi(v) for v in nd] for t, nd in ndvi.items()}

# ---------------------------------------------------------------------
# BAGIAN 3 (baris 63-74): Hitung luas tiap kelas (piksel x 900 m2) dan persentase perubahan lahan hijau
# ---------------------------------------------------------------------
KM2 = 30 * 30 / 1e6                                      # 1 piksel Landsat = 900 m2 = 0,0009 km2
luas_hijau = {}
print(f"Citra {N}x{N} piksel = {N * N * KM2:.2f} km2")
for t in tahun:
    luas = [kelas[t].count(k) * KM2 for k in range(4)]
    luas_hijau[t] = luas[2] + luas[3]
    print(f"  Tahun {t}: " + ", ".join(f"{k} {l:.2f} km2" for k, l in zip(KELAS, luas)))
perubahan = luas_hijau[2020] - luas_hijau[2015]
print(f"Luas lahan hijau 2015 = {luas_hijau[2015]:.2f} km2, 2020 = {luas_hijau[2020]:.2f} km2")
print(f"Perubahan = {perubahan:+.2f} km2 = {perubahan / luas_hijau[2015] * 100:+.2f}%"
      "   (jurnal: Kota Bogor +4,46 km2)")
print("Catatan: citra 2020 dibuat 15% lebih terang, tetapi NDVI (rasio) tidak terpengaruh.")

# ---------------------------------------------------------------------
# BAGIAN 4 (baris 79-99): Grafik peta kelas NDVI 2015 & 2020 + peta perubahan lahan hijau
# ---------------------------------------------------------------------
peta = lambda data: [data[y * N:(y + 1) * N] for y in range(N)]
hijau = {t: [k >= 2 for k in kelas[t]] for t in tahun}
ubah = [0 if a == b else (1 if b else -1) for a, b in zip(hijau[2015], hijau[2020])]
cmap_kelas = ListedColormap(["#257de0", "#d9c3a0", "#9ad06a", "#1a7f2e"])
fig, ax = plt.subplots(1, 3, figsize=(15, 5))
for a, t in zip(ax, tahun):
    a.imshow(peta(kelas[t]), cmap=cmap_kelas, vmin=0, vmax=3)
    a.set_title(f"Kelas NDVI tahun {t}\nlahan hijau {luas_hijau[t]:.2f} km2")
ax[2].imshow(peta(ubah), cmap=ListedColormap(["#ec4647", "#eeeeee", "#00b894"]), vmin=-1, vmax=1)
ax[2].set_title(f"Perubahan 2015 -> 2020\n{perubahan:+.2f} km2 "
                f"({perubahan / luas_hijau[2015] * 100:+.1f}%)")
for a in ax:
    a.axis("off")
label = KELAS + ["Hijau hilang", "Hijau bertambah"]
warna = ["#257de0", "#d9c3a0", "#9ad06a", "#1a7f2e", "#ec4647", "#00b894"]
fig.legend(handles=[plt.Rectangle((0, 0), 1, 1, color=w) for w in warna], labels=label,
           loc="lower center", ncol=6)
fig.suptitle("Perubahan lahan hijau dengan NDVI Landsat 8 (citra simulasi)", fontweight="bold")
plt.savefig(os.path.join(os.path.dirname(os.path.abspath(__file__)), "grafik_peta_ndvi.png"),
            dpi=130, bbox_inches="tight")
plt.show()
