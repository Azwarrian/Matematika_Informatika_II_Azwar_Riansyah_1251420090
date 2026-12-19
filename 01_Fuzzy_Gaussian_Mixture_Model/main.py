# =====================================================================
#  01. FUZZY GAUSSIAN MIXTURE MODEL (FGMM) + PRIOR SPASIAL HMRF
#  Jurnal : Xu dkk. (2019). Multispectral Image Segmentation Based on a Fuzzy
#           Clustering Algorithm Combined with Tsallis Entropy and a Gaussian
#           Mixture Model. Remote Sensing, 11(23), 2772.
#           https://www.mdpi.com/2072-4292/11/23/2772
#  Kasus  : segmentasi citra multispektral 3 band (Hijau, Merah, NIR) menjadi
#           3 kelas lahan: Air, Vegetasi, Lahan terbangun (citra SIMULASI)
#  Library: Python murni (math, random) + matplotlib untuk grafik. TANPA NumPy.
# =====================================================================
import math
import os
import random
from itertools import permutations

import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap

# ---------------------------------------------------------------------
# BAGIAN 1 (baris 22-40): Membuat citra simulasi 60x60 piksel, tiap piksel = [Hijau, Merah, NIR]
# ---------------------------------------------------------------------
H = W = 60
KELAS = ["Air", "Vegetasi", "Lahan terbangun"]
RATA = [[30, 22, 12], [38, 30, 72], [62, 66, 55]]   # rata-rata nilai band tiap kelas
SD = [[5, 5, 4], [7, 7, 13], [10, 10, 8]]           # simpangan baku band tiap kelas
random.seed(7)


def kelas_asli(x, y):
    """Peta kelas sebenarnya (ground truth): sungai & danau, 2 area hijau, sisanya bangunan."""
    if abs(y - (0.45 * x + 20)) < 4 or (x - 45) ** 2 + (y - 12) ** 2 < 81:
        return 0
    if (x - 17) ** 2 / 200 + (y - 42) ** 2 / 110 < 1 or (36 < x < 56 and 34 < y < 56):
        return 1
    return 2


gt = [kelas_asli(i % W, i // W) for i in range(H * W)]
# nilai piksel = rata-rata kelas + variasi kelas + noise sensor (sd 12)
X = [[random.gauss(RATA[k][b], SD[k][b]) + random.gauss(0, 12) for b in range(3)] for k in gt]


# ---------------------------------------------------------------------
# BAGIAN 2 (baris 46-55): Prior spasial HMRF -> piksel cenderung sekelas dengan 8 tetangganya
# ---------------------------------------------------------------------
def prior_hmrf(label, beta):
    """w_ij = exp(-beta * U_ij) / SUM_k exp(-beta * U_ik), U_ij = banyak tetangga berlabel bukan j."""
    w = []
    for i in range(H * W):
        y, x = divmod(i, W)
        tetangga = [label[yy * W + xx] for yy in (y - 1, y, y + 1) for xx in (x - 1, x, x + 1)
                    if 0 <= yy < H and 0 <= xx < W and (yy, xx) != (y, x)]
        e = [math.exp(-beta * sum(t != j for t in tetangga)) for j in range(3)]
        w.append([ej / sum(e) for ej in e])
    return w


# ---------------------------------------------------------------------
# BAGIAN 3 (baris 61-93): Algoritma FGMM (rumus jurnal), langkah (a)-(d) diulang 30 iterasi
# ---------------------------------------------------------------------
def fgmm(X, q=1.1, beta=None, iterasi=30):
    """q = parameter Tsallis (fuzzifier). Agar ringkas, Sigma_j dibuat diagonal (varians per band)."""
    K, n = 3, len(X)
    urut = sorted(range(n), key=lambda i: X[i][2])                 # pusat awal: piksel dengan NIR
    v = [X[urut[int(p * (n - 1))]][:] for p in (0.1, 0.5, 0.9)]    # rendah, sedang, dan tinggi
    var = [[150.0] * 3 for _ in range(K)]                          # varians awal tiap band
    w = [[1 / K] * K for _ in range(n)]                            # prior awal sama rata
    for _ in range(iterasi):
        # (a) ketidakmiripan d_ij = -ln( w_ij * N(x_i | v_j, Sigma_j) )
        # (b) keanggotaan fuzzy u_ij = [1+(q-1)d_ij]^(-1/(q-1)) / SUM_k [1+(q-1)d_ik]^(-1/(q-1))
        U = []
        for xi, wi in zip(X, w):
            a = []
            for j in range(K):
                ln_n = sum(-0.5 * math.log(2 * math.pi * var[j][b])
                           - (xi[b] - v[j][b]) ** 2 / (2 * var[j][b]) for b in range(3))
                d = -(math.log(wi[j]) + ln_n)
                a.append((1 + (q - 1) * d) ** (-1 / (q - 1)))
            U.append([aj / sum(a) for aj in a])
        # (c) pusat v_j dan varians Sigma_j baru, dibobot u_ij^q
        for j in range(K):
            uq = [u[j] ** q for u in U]
            t = sum(uq)
            v[j] = [sum(c * xi[b] for c, xi in zip(uq, X)) / t for b in range(3)]
            var[j] = [sum(c * (xi[b] - v[j][b]) ** 2 for c, xi in zip(uq, X)) / t + 1e-3
                      for b in range(3)]
        # (d) prior w: tanpa info spasial = rata-rata u; dengan HMRF = dari label tetangga
        label = [max(range(K), key=u.__getitem__) for u in U]
        if beta is None:
            w = [[sum(u[j] for u in U) / n for j in range(K)]] * n
        else:
            w = prior_hmrf(label, beta)
    return label


# ---------------------------------------------------------------------
# BAGIAN 4 (baris 99-112): Jalankan FGMM tanpa & dengan HMRF, hitung akurasi terhadap ground truth
# ---------------------------------------------------------------------
def cocokkan(pred):
    """Nomor klaster bebas urutannya -> pilih pemetaan klaster->kelas dengan akurasi terbaik."""
    akurasi, peta = max((sum(p[a] == b for a, b in zip(pred, gt)) / len(gt), p)
                        for p in permutations(range(3)))
    return akurasi, [peta[a] for a in pred]


hasil = {"FGMM tanpa prior spasial": cocokkan(fgmm(X)),
         "FGMM + HMRF (metode jurnal)": cocokkan(fgmm(X, beta=0.6))}
print(f"Citra simulasi {H}x{W} piksel, 3 band, 3 kelas: {KELAS}")
for nama, (akurasi, _) in hasil.items():
    print(f"  Akurasi {nama:28s}: {akurasi * 100:6.2f} %")
print("Kesimpulan: prior HMRF membuat label piksel konsisten dengan tetangganya,")
print("sehingga segmentasi citra yang ber-noise menjadi jauh lebih rapi dan akurat.")

# ---------------------------------------------------------------------
# BAGIAN 5 (baris 117-136): Grafik peta segmentasi (citra, ground truth, hasil FGMM)
# ---------------------------------------------------------------------
cmap = ListedColormap(["#257de0", "#008a17", "#f47230"])          # biru, hijau, oranye
semua = [nilai for p in X for nilai in p]
lo, hi = min(semua), max(semua)
komposit = [[[min(max((X[y * W + x][b] - lo) / (hi - lo), 0), 1) for b in (2, 1, 0)]
             for x in range(W)] for y in range(H)]                 # false color NIR-Merah-Hijau
panel = [("Citra (false color NIR-R-G)", komposit), ("Ground truth", gt)]
panel += [(f"{nama}\nakurasi {a * 100:.1f}%", peta) for nama, (a, peta) in hasil.items()]

fig, ax = plt.subplots(1, 4, figsize=(15, 4.4))
for a, (judul, data) in zip(ax, panel):
    gambar = data if judul.startswith("Citra") else [data[y * W:(y + 1) * W] for y in range(H)]
    a.imshow(gambar, cmap=None if judul.startswith("Citra") else cmap, vmin=0, vmax=2)
    a.set_title(judul, fontsize=10)
    a.axis("off")
fig.legend(handles=[plt.Rectangle((0, 0), 1, 1, color=cmap(i)) for i in range(3)], labels=KELAS,
           loc="lower center", ncol=3)
fig.suptitle("Segmentasi citra multispektral dengan FGMM (data simulasi)", fontweight="bold")
plt.savefig(os.path.join(os.path.dirname(os.path.abspath(__file__)), "grafik_segmentasi_fgmm.png"),
            dpi=130, bbox_inches="tight")
plt.show()
