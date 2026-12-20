# =====================================================================
#  24. LOG-LIKELIHOOD & MLE - REGRESI LOGISTIK BINER (NEWTON-RAPHSON)
#  Jurnal : Mukhlis, A., Ulum, D., Arifandi, M. Z., & Ummah, B. I. (2026).
#           Faktor-faktor yang Berkaitan dengan Ketepatan Waktu Kehadiran
#           Mahasiswa Tadris Matematika: Regresi Logistik Biner. Epsilon, 20(2).
#           https://ppjp.ulm.ac.id/journals/index.php/epsilon/article/view/19847
#  Kasus  : y = 1 jika mahasiswa datang tepat waktu; prediktor: menunda persiapan,
#           jarak tempuh (km), kendaraan pribadi (35 mahasiswa, data SIMULASI)
#  Library: Python murni (math, random) + matplotlib untuk grafik. TANPA NumPy.
# =====================================================================
import math
import os
import random

import matplotlib.pyplot as plt

# ---------------------------------------------------------------------
# BAGIAN 1 (baris 20-29): Data simulasi 35 mahasiswa (seed dipilih agar hasil mirip angka jurnal)
# ---------------------------------------------------------------------
sigmoid = lambda z: 1 / (1 + math.exp(-z))
rng = random.Random(15181)
n = 35
menunda = [1.0 if rng.random() < 0.4 else 0.0 for _ in range(n)]
jarak = [round(rng.uniform(1, 20), 1) for _ in range(n)]
kendaraan = [1.0 if rng.random() < 0.6 else 0.0 for _ in range(n)]
y = [1.0 if rng.random() < sigmoid(1.4 - 1.7 * m - 0.10 * j + 1.3 * k) else 0.0
     for m, j, k in zip(menunda, jarak, kendaraan)]
X = [[1.0, m, j, k] for m, j, k in zip(menunda, jarak, kendaraan)]    # kolom 1 = konstanta b0
NAMA = ["Konstanta", "Menunda persiapan (1 = ya)", "Jarak tempuh (km)", "Kendaraan pribadi (1 = ya)"]


# ---------------------------------------------------------------------
# BAGIAN 2 (baris 35-54): Log-likelihood LL(b) = SUM [ y ln p + (1 - y) ln(1 - p) ], p = sigmoid(X b)
# ---------------------------------------------------------------------
def peluang(b):
    return [sigmoid(sum(xi * bi for xi, bi in zip(x, b))) for x in X]


def log_likelihood(b):
    return sum(yi * math.log(pi) + (1 - yi) * math.log(1 - pi) for yi, pi in zip(y, peluang(b)))


def invers(A):
    """Invers matriks dengan eliminasi Gauss-Jordan."""
    k = len(A)
    M = [A[i][:] + [float(i == j) for j in range(k)] for i in range(k)]
    for c in range(k):
        p = max(range(c, k), key=lambda r: abs(M[r][c]))
        M[c], M[p] = M[p], M[c]
        M[c] = [v / M[c][c] for v in M[c]]
        for r in range(k):
            if r != c:
                M[r] = [a - M[r][c] * b for a, b in zip(M[r], M[c])]
    return [baris[k:] for baris in M]


# ---------------------------------------------------------------------
# BAGIAN 3 (baris 60-70): MLE dengan Newton-Raphson: b_baru = b + I^-1 U, U = X^T (y - p), I = X^T W X
# ---------------------------------------------------------------------
b = [0.0] * 4
jejak_LL = [log_likelihood(b)]
for iterasi in range(1, 26):
    p = peluang(b)
    U = [sum((yi - pi) * x[a] for yi, pi, x in zip(y, p, X)) for a in range(4)]            # skor (gradien)
    I = [[sum(pi * (1 - pi) * x[a] * x[c] for pi, x in zip(p, X)) for c in range(4)] for a in range(4)]
    langkah = [sum(r * u for r, u in zip(baris, U)) for baris in invers(I)]
    b = [bi + li for bi, li in zip(b, langkah)]
    jejak_LL.append(log_likelihood(b))
    if max(abs(v) for v in langkah) < 1e-10:                 # berhenti jika b sudah tidak berubah
        break

# ---------------------------------------------------------------------
# BAGIAN 4 (baris 75-92): Uji rasio likelihood G, uji Wald, odds ratio, dan ketepatan klasifikasi
# ---------------------------------------------------------------------
n1 = sum(y)
LL0 = n1 * math.log(n1 / n) + (n - n1) * math.log(1 - n1 / n)   # LL model hanya konstanta
LL = jejak_LL[-1]
G = 2 * (LL - LL0)                                             # G ~ chi-kuadrat, db = 3 prediktor
p_G = math.erfc(math.sqrt(G / 2)) + math.sqrt(2 * G / math.pi) * math.exp(-G / 2)   # P(chi2_3 > G)
I_inv = invers(I)
SE = [math.sqrt(I_inv[i][i]) for i in range(4)]                # galat baku = akar diagonal I^-1
print(f"n = {n}, tepat waktu = {n1:.0f}; Newton-Raphson konvergen dalam {iterasi} iterasi")
print(f"LL(konstanta saja) = {LL0:.4f}, LL(model) = {LL:.4f}")
print(f"Uji rasio likelihood G = 2(LL - LL0) = {G:.4f}, db = 3, p = {p_G:.4f}   (jurnal: p = 0,003)")
print(f"{'Prediktor':28s} {'b':>8} {'SE':>7} {'Wald z':>7} {'p':>7} {'OR = e^b':>9}   IK 95% OR")
for nama, bi, se in zip(NAMA, b, SE):
    z = bi / se
    print(f"{nama:28s} {bi:8.4f} {se:7.4f} {z:7.3f} {math.erfc(abs(z) / math.sqrt(2)):7.4f} {math.exp(bi):9.3f}"
          f"   {math.exp(bi - 1.96 * se):.3f} - {math.exp(bi + 1.96 * se):.3f}")
benar = sum((pi >= 0.5) == (yi == 1) for pi, yi in zip(peluang(b), y))
print(f"Pseudo R^2 McFadden = {1 - LL / LL0:.4f}; ketepatan klasifikasi = {benar / n * 100:.1f}%")
print("(jurnal: menunda persiapan p = 0,028; OR = 0,196)")

# ---------------------------------------------------------------------
# BAGIAN 5 (baris 97-110): Grafik kenaikan log-likelihood tiap iterasi Newton-Raphson sampai maksimum
# ---------------------------------------------------------------------
fig, ax = plt.subplots(figsize=(8.5, 4.8))
ax.plot(range(len(jejak_LL)), jejak_LL, marker="o", color="#257de0", lw=2, label="LL(b) model 3 prediktor")
ax.axhline(LL0, color="#f47230", ls="--", lw=1.5, label=f"LL model konstanta saja = {LL0:.2f}")
ax.annotate("", xy=(len(jejak_LL) - 1, LL), xytext=(len(jejak_LL) - 1, LL0),
            arrowprops=dict(arrowstyle="<->", color="black"))
ax.text(len(jejak_LL) - 1.2, (LL + LL0) / 2, f"G = 2(LL - LL0)\n= {G:.2f}, p = {p_G:.4f}", ha="right", va="center")
ax.set_xlabel("Iterasi Newton-Raphson")
ax.set_ylabel("Log-likelihood LL(b)")
ax.set_title(f"MLE: Newton-Raphson menaikkan log-likelihood sampai maksimum ({LL:.4f})", fontweight="bold")
ax.legend(loc="center")
ax.grid(alpha=0.3)
plt.savefig(os.path.join(os.path.dirname(os.path.abspath(__file__)), "grafik_log_likelihood.png"),
            dpi=130, bbox_inches="tight")
plt.show()
