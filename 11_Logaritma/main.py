# =====================================================================
#  11. TRANSFORMASI LOGARITMA UNTUK CITRA GELAP
#  Jurnal : Adhinata, F. D., Wardhana, A. C., Rakhmadani, D. P., & Jayadi, A.
#           (2020). Peningkatan Kualitas Citra pada Citra Digital Gelap.
#           Jurnal E-Komtek, 4(2), 136-144.
#           https://jurnal.politeknik-kebumen.ac.id/E-KOMTEK/article/view/373
#  Kasus  : mencerahkan citra grayscale gelap 96x128 piksel (citra SIMULASI)
#  Library: Python murni (math, random) + matplotlib untuk grafik. TANPA NumPy.
# =====================================================================
import math
import os
import random

import matplotlib.pyplot as plt

# ---------------------------------------------------------------------
# BAGIAN 1 (baris 19-38): Membuat citra pemandangan sederhana lalu digelapkan (mirip foto kurang cahaya)
# ---------------------------------------------------------------------
H, W = 96, 128
random.seed(11)


def terang_asli(x, y):
    """Kecerahan pemandangan 0..1: langit bergradasi, matahari, gunung, rumah, jendela."""
    v = 0.55 + 0.35 * y / H                                       # langit
    if (x - 100) ** 2 + (y - 20) ** 2 < 100:
        v = 0.95                                                  # matahari
    if y > 60 - 25 * math.sin(x / 20):
        v = 0.35 + 0.1 * math.sin(x / 3)                          # gunung bertekstur
    if 30 < x < 70 and 50 < y < 85:
        v = 0.7                                                   # dinding rumah
        if 40 < x < 50 and 60 < y < 70:
            v = 0.15                                              # jendela
    return v


gelap = [[min(255, max(0, round(70 * terang_asli(x, y) ** 1.8 + random.gauss(0, 2))))
          for x in range(W)] for y in range(H)]                   # nilai piksel hanya 0..~70

# ---------------------------------------------------------------------
# BAGIAN 2 (baris 43-45): Transformasi log: s = c log(1 + r), dengan c = 255 / log(1 + 255)
# ---------------------------------------------------------------------
c = 255 / math.log10(1 + 255)                 # agar r = 255 tetap menjadi s = 255
tabel = [round(c * math.log10(1 + r)) for r in range(256)]        # hitung sekali untuk r = 0..255
hasil = [[tabel[r] for r in baris] for baris in gelap]


# ---------------------------------------------------------------------
# BAGIAN 3 (baris 51-68): Ukur kualitas: rata-rata, kontras (simpangan baku), % piksel gelap, entropi
# ---------------------------------------------------------------------
def statistik(citra):
    p = [v for baris in citra for v in baris]
    n = len(p)
    rata = sum(p) / n
    sd = math.sqrt(sum((v - rata) ** 2 for v in p) / n)
    frek = [p.count(i) for i in range(256)]
    entropi = -sum(f / n * math.log2(f / n) for f in frek if f)
    return rata, sd, sum(v < 50 for v in p) / n * 100, entropi, frek


st_gelap, st_log = statistik(gelap), statistik(hasil)
print(f"c = 255 / log10(256) = {c:.4f};  contoh: r = 10 -> s = {tabel[10]}, r = 50 -> s = {tabel[50]}, "
      f"r = 200 -> s = {tabel[200]}")
print(f"{'Citra':18s} {'rata-rata':>9} {'kontras(sd)':>11} {'%piksel<50':>10} {'entropi':>8}")
for nama, st in (("Citra gelap", st_gelap), ("Transformasi log", st_log)):
    print(f"{nama:18s} {st[0]:9.2f} {st[1]:11.2f} {st[2]:10.1f} {st[3]:8.3f}")
print("Kesimpulan: kurva log curam untuk r kecil, sehingga perbedaan antar piksel gelap")
print("diregangkan dan detail citra gelap kembali terlihat.")

# ---------------------------------------------------------------------
# BAGIAN 4 (baris 73-89): Grafik citra sebelum & sesudah, serta histogram keduanya
# ---------------------------------------------------------------------
fig, ax = plt.subplots(1, 3, figsize=(15, 4.2), gridspec_kw={"width_ratios": [1, 1, 1.2]})
ax[0].imshow(gelap, cmap="gray", vmin=0, vmax=255)
ax[0].set_title(f"Citra gelap (rata-rata {st_gelap[0]:.0f})")
ax[1].imshow(hasil, cmap="gray", vmin=0, vmax=255)
ax[1].set_title(f"Setelah s = c log(1 + r) (rata-rata {st_log[0]:.0f})")
for a in ax[:2]:
    a.axis("off")
ax[2].bar(range(256), st_gelap[4], width=1, color="#257de0", alpha=0.7, label="sebelum (menumpuk di gelap)")
ax[2].bar(range(256), st_log[4], width=1, color="#f47230", alpha=0.7, label="sesudah transformasi log")
ax[2].set_xlabel("Intensitas piksel (0 = hitam, 255 = putih)")
ax[2].set_ylabel("Banyak piksel")
ax[2].set_title("Histogram: piksel gelap digeser & diregangkan")
ax[2].legend()
fig.suptitle("Perbaikan citra digital gelap dengan transformasi logaritma", fontweight="bold")
plt.savefig(os.path.join(os.path.dirname(os.path.abspath(__file__)), "grafik_transformasi_log.png"),
            dpi=130, bbox_inches="tight")
plt.show()
