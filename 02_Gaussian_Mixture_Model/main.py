# =====================================================================
#  02. GAUSSIAN MIXTURE MODEL (GMM) + ALGORITMA EM
#  Jurnal : Raditya, M. H., Indwiarti, & Rohmawati, A. A. (2022). House Prices
#           Segmentation Using Gaussian Mixture Model-Based Clustering.
#           Jurnal RESTI, 6(5), 866-871.
#           https://jurnal.iaii.or.id/index.php/RESTI/article/view/4459
#  Kasus  : segmentasi 550 rumah berdasarkan luas bangunan & harga (data SIMULASI)
#  Library: Python murni (math, random) + matplotlib untuk grafik. TANPA NumPy.
# =====================================================================
import math
import os
import random

import matplotlib.pyplot as plt
from matplotlib.patches import Ellipse

# ---------------------------------------------------------------------
# BAGIAN 1 (baris 20-38): Data simulasi rumah: x = [luas bangunan (m2), log10 harga (juta Rp)]
# ---------------------------------------------------------------------
random.seed(3)
SEGMEN = [  # (banyak rumah, rata-rata, kovarians)
    (260, [75, 3.05], [[260, 1.10], [1.10, 0.020]]),     # profil rendah   ~ Rp 1,1 M
    (190, [150, 3.50], [[900, 2.40], [2.40, 0.025]]),    # profil menengah ~ Rp 3,2 M
    (100, [330, 4.00], [[3600, 4.0], [4.0, 0.030]]),     # profil tinggi   ~ Rp 10 M
]
X = []
for n, m, S in SEGMEN:
    for _ in range(n):                         # sampel normal 2D: x = m + L z (L = Cholesky S)
        z0, z1 = random.gauss(0, 1), random.gauss(0, 1)
        l00 = math.sqrt(S[0][0])
        l10 = S[0][1] / l00
        l11 = math.sqrt(S[1][1] - l10 ** 2)
        X.append([m[0] + l00 * z0, m[1] + l10 * z0 + l11 * z1])
# standarisasi (z-score) agar luas (ratusan) dan log harga (~3) punya skala setara
N = len(X)
rata = [sum(x[j] for x in X) / N for j in range(2)]
sd = [math.sqrt(sum((x[j] - rata[j]) ** 2 for x in X) / N) for j in range(2)]
Z = [[(x[j] - rata[j]) / sd[j] for j in range(2)] for x in X]


# ---------------------------------------------------------------------
# BAGIAN 2 (baris 44-89): Algoritma EM untuk GMM (E-step & M-step diulang sampai log-likelihood stabil)
# ---------------------------------------------------------------------
def log_normal_2d(x, m, S):
    """ln N(x | m, S) untuk data 2 dimensi (invers & determinan 2x2 ditulis langsung)."""
    a, b, c = S[0][0], S[0][1], S[1][1]
    det = a * c - b * b
    d0, d1 = x[0] - m[0], x[1] - m[1]
    return -math.log(2 * math.pi) - 0.5 * math.log(det) - 0.5 * (c * d0 * d0 - 2 * b * d0 * d1 + a * d1 * d1) / det


def gmm_em(Z, K, iterasi=300):
    urut = sorted(Z, key=lambda z: z[1])
    mu = [urut[int((k + 0.5) * len(Z) / K)][:] for k in range(K)]   # pusat awal dari kuantil harga
    S = [[[1.0, 0.0], [0.0, 1.0]] for _ in range(K)]
    pi = [1 / K] * K
    LL_lama = -math.inf
    for _ in range(iterasi):
        # E-step: gamma_ik = pi_k N(x_i|mu_k,S_k) / SUM_j pi_j N(x_i|mu_j,S_j)
        gamma, LL = [], 0.0
        for z in Z:
            p = [pi[k] * math.exp(log_normal_2d(z, mu[k], S[k])) for k in range(K)]
            LL += math.log(sum(p))                                # ln L = SUM ln SUM pi N
            gamma.append([pk / sum(p) for pk in p])
        # M-step: N_k, mu_k, Sigma_k, pi_k baru (rata-rata berbobot gamma)
        for k in range(K):
            g = [gm[k] for gm in gamma]
            Nk = sum(g)
            mu[k] = [sum(gi * z[j] for gi, z in zip(g, Z)) / Nk for j in range(2)]
            S[k] = [[sum(gi * (z[a] - mu[k][a]) * (z[b] - mu[k][b]) for gi, z in zip(g, Z)) / Nk
                     + (1e-6 if a == b else 0) for b in range(2)] for a in range(2)]
            pi[k] = Nk / len(Z)
        if abs(LL - LL_lama) < 1e-6:
            break
        LL_lama = LL
    return mu, S, pi, gamma, LL


def silhouette(Z, label):
    """Rata-rata s_i = (b_i - a_i) / max(a_i, b_i), ukuran evaluasi yang dipakai jurnal."""
    total = 0.0
    for zi, li in zip(Z, label):
        jarak = {}
        for zj, lj in zip(Z, label):
            jarak.setdefault(lj, []).append(math.dist(zi, zj))
        a = sum(jarak[li]) / (len(jarak[li]) - 1)
        b = min(sum(d) / len(d) for k, d in jarak.items() if k != li)
        total += (b - a) / max(a, b)
    return total / len(Z)


# ---------------------------------------------------------------------
# BAGIAN 3 (baris 95-110): Pilih jumlah klaster dengan BIC, lalu tampilkan profil tiap segmen
# ---------------------------------------------------------------------
bic = {K: -2 * gmm_em(Z, K)[4] + (6 * K - 1) * math.log(N) for K in range(1, 6)}
K = min(bic, key=bic.get)
print("BIC per K: " + ", ".join(f"K={k}: {b:.1f}" for k, b in bic.items()) + f"  -> K terbaik = {K}")

mu, S, pi, gamma, LL = gmm_em(Z, K)
label = [max(range(K), key=g.__getitem__) for g in gamma]
urutan = sorted(range(K), key=lambda k: mu[k][1])            # urutkan segmen dari harga terendah
nama = ["Profil rendah", "Profil menengah", "Profil tinggi", "Profil 4", "Profil 5"]
mu_asli = [[mu[k][j] * sd[j] + rata[j] for j in range(2)] for k in range(K)]
S_asli = [[[S[k][a][b] * sd[a] * sd[b] for b in range(2)] for a in range(2)] for k in range(K)]
for i, k in enumerate(urutan):
    print(f"  {nama[i]:15s}: {label.count(k):3d} rumah | luas ~ {mu_asli[k][0]:5.0f} m2 | "
          f"harga ~ Rp {10 ** mu_asli[k][1] / 1000:5.2f} M | bobot pi = {pi[k]:.3f}")
print(f"  Silhouette = {silhouette(Z, label):.4f} (jurnal: 0,60866 pada data asli)")
ragu = sum(max(g) < 0.8 for g in gamma)
print(f"  {ragu} rumah punya peluang keanggotaan < 0,8 (berada di perbatasan segmen)")

# ---------------------------------------------------------------------
# BAGIAN 4 (baris 115-134): Grafik sebaran rumah per segmen + elips Gaussian (1 & 2 simpangan baku)
# ---------------------------------------------------------------------
warna = ["#257de0", "#f47230", "#00b894", "#f2a600", "#6a4ce2"]
fig, ax = plt.subplots(figsize=(8, 5.2))
for i, k in enumerate(urutan):
    titik = [x for x, l in zip(X, label) if l == k]
    ax.scatter([t[0] for t in titik], [t[1] for t in titik], s=14, color=warna[i], alpha=0.7, label=nama[i])
    a, b, c = S_asli[k][0][0], S_asli[k][0][1], S_asli[k][1][1]
    akar = math.sqrt(((a - c) / 2) ** 2 + b * b)                   # nilai eigen kovarians 2x2
    lam1, lam2 = (a + c) / 2 + akar, (a + c) / 2 - akar
    sudut = math.degrees(0.5 * math.atan2(2 * b, a - c))
    for n_sd in (1, 2):
        ax.add_patch(Ellipse(mu_asli[k], 2 * n_sd * math.sqrt(lam1), 2 * n_sd * math.sqrt(lam2),
                             angle=sudut, fill=False, color=warna[i], lw=2, alpha=1.2 - 0.4 * n_sd))
ax.set_xlabel("Luas bangunan (m2)")
ax.set_ylabel("log10 harga (juta Rp)   [3 = Rp 1 M, 4 = Rp 10 M]")
ax.set_title("Segmentasi harga rumah dengan GMM (elips = sebaran Gaussian tiap segmen)", fontweight="bold")
ax.legend(loc="lower right")
ax.grid(alpha=0.3)
plt.savefig(os.path.join(os.path.dirname(os.path.abspath(__file__)), "grafik_segmentasi_gmm.png"),
            dpi=130, bbox_inches="tight")
plt.show()
