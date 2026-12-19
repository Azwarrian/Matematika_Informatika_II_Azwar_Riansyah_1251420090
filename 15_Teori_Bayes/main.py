# =====================================================================
#  15. TEOREMA BAYES - SISTEM PAKAR DIAGNOSIS
#  Jurnal : Agustin, Y. H., Nuraeni, F., & Putri, A. D. (2024). Implementation of
#           Bayes Theorem Algorithm for Web-Based Expert Systems for Diagnosis of
#           Human Skin Diseases. JUTIF, 5(1), 191-199.
#           https://jutif.if.unsoed.ac.id/index.php/jurnal/article/view/1363
#  Kasus  : basis pengetahuan 14 penyakit (P01-P14) x 26 gejala (G01-G26) dengan
#           nilai pakar SIMULASI. Latihan matematika, BUKAN alat diagnosis medis.
#  Library: Python murni (math, random) + matplotlib untuk grafik. TANPA NumPy.
# =====================================================================
import math
import os
import random

import matplotlib.pyplot as plt

# ---------------------------------------------------------------------
# BAGIAN 1 (baris 20-27): Basis pengetahuan: nilai pakar P(gejala | penyakit), tiap penyakit 3-6 gejala
# ---------------------------------------------------------------------
N_PENYAKIT, N_GEJALA, EPS = 14, 26, 0.02     # EPS = peluang kecil gejala yang bukan ciri penyakit
rng = random.Random(0)
PAKAR = [[0.0] * N_GEJALA for _ in range(N_PENYAKIT)]
for d in range(N_PENYAKIT):
    for g in rng.sample(range(N_GEJALA), rng.randrange(3, 7)):
        PAKAR[d][g] = rng.choice([0.4, 0.5, 0.6, 0.7, 0.8, 0.9])
P_ = lambda d: f"P{d + 1:02d}"
G_ = lambda g: f"G{g + 1:02d}"


# ---------------------------------------------------------------------
# BAGIAN 2 (baris 33-39): Prosedur nilai Bayes 5 langkah seperti di jurnal (untuk satu penyakit)
# ---------------------------------------------------------------------
def nilai_bayes(e):
    """e = daftar nilai pakar P(E|H_i) untuk gejala pasien yang cocok dengan penyakit."""
    S = sum(e)                                              # 1. jumlahkan nilai gejala
    ph = [v / S for v in e]                                 # 2. P(H_i) = P(E|H_i) / S
    pe = sum(p * v for p, v in zip(ph, e))                  # 3. P(E) = SUM P(H_i) P(E|H_i)
    phe = [v * p / pe for v, p in zip(e, ph)]               # 4. P(H_i|E) = P(E|H_i) P(H_i) / P(E)
    return sum(v * q for v, q in zip(e, phe))               # 5. nilai Bayes = SUM P(E|H_i) P(H_i|E)


# ---------------------------------------------------------------------
# BAGIAN 3 (baris 45-63): Teorema Bayes untuk peringkat penyakit: P(H|E) = P(E|H) P(H) / P(E)
# ---------------------------------------------------------------------
def posterior(gejala):
    """Gejala dianggap saling bebas: P(E|H) = PROD P(g|H) (ada) x PROD (1 - P(g|H)) (tidak ada)."""
    prior = 1 / N_PENYAKIT                                  # P(H) sama untuk semua penyakit
    log_p = []
    for d in range(N_PENYAKIT):
        s = math.log(prior)
        for g in range(N_GEJALA):
            q = PAKAR[d][g] or EPS
            s += math.log(q) if g in gejala else math.log(1 - q)   # dijumlah dalam log agar tidak underflow
        log_p.append(s)
    m = max(log_p)
    w = [math.exp(v - m) for v in log_p]
    return [v / sum(w) for v in w]                          # dibagi P(E) = SUM_k P(E|H_k) P(H_k)


def pasien(d, rng):
    """Pasien simulasi berpenyakit d: gejala g muncul dengan peluang nilai pakar P(g|d)."""
    gejala = {g for g in range(N_GEJALA) if rng.random() < (PAKAR[d][g] or EPS)}
    return gejala or {max(range(N_GEJALA), key=lambda g: PAKAR[d][g])}


# ---------------------------------------------------------------------
# BAGIAN 4 (baris 69-89): Uji 30 kasus (seperti jurnal) dan satu pasien contoh
# ---------------------------------------------------------------------
print(f"Basis pengetahuan: {N_PENYAKIT} penyakit, {N_GEJALA} gejala, "
      f"{sum(v > 0 for b in PAKAR for v in b)} aturan gejala-penyakit")
uji = random.Random(30)
benar = 0
for _ in range(30):
    d = uji.randrange(N_PENYAKIT)
    post = posterior(pasien(d, uji))
    benar += max(range(N_PENYAKIT), key=post.__getitem__) == d
print(f"Uji 30 kasus: diagnosis benar {benar}/30 = {benar / 30 * 100:.1f}%   (jurnal: 25/30 = 83,3%)")

contoh = random.Random(7)
for _ in range(10):                                   # pasien contoh = pasien simulasi ke-10 penyakit P03
    gejala = pasien(2, contoh)
post = posterior(gejala)
top = max(range(N_PENYAKIT), key=post.__getitem__)
cocok = [PAKAR[top][g] for g in sorted(gejala) if PAKAR[top][g] > 0]
print(f"Pasien contoh (penyakit sebenarnya P03), gejala: {[G_(g) for g in sorted(gejala)]}")
print("  P(penyakit|gejala) teratas: " + ", ".join(
    f"{P_(d)} {post[d] * 100:.1f}%" for d in sorted(range(N_PENYAKIT), key=lambda d: -post[d])[:3]))
print(f"  Nilai Bayes cara jurnal untuk {P_(top)} (nilai pakar gejala cocok {cocok}) = "
      f"{nilai_bayes(cocok):.4f} = {nilai_bayes(cocok) * 100:.2f}%")

# ---------------------------------------------------------------------
# BAGIAN 5 (baris 94-107): Grafik peluang tiap penyakit untuk pasien contoh (hasil Teorema Bayes)
# ---------------------------------------------------------------------
fig, ax = plt.subplots(figsize=(9, 5))
warna = ["#257de0" if d == top else "#c2c2c2" for d in range(N_PENYAKIT)]
ax.barh([P_(d) for d in range(N_PENYAKIT)], [p * 100 for p in post], color=warna)
for d in range(N_PENYAKIT):
    ax.text(post[d] * 100 + 1, d, f"{post[d] * 100:.1f}%", va="center", fontsize=9)
ax.invert_yaxis()
ax.set_xlim(0, 112)
ax.set_xlabel("P(penyakit | gejala pasien) (%)")
ax.set_title(f"Teorema Bayes: diagnosis pasien dengan gejala {', '.join(G_(g) for g in sorted(gejala))}",
             fontweight="bold", fontsize=10)
ax.grid(axis="x", alpha=0.3)
plt.savefig(os.path.join(os.path.dirname(os.path.abspath(__file__)), "grafik_posterior_bayes.png"),
            dpi=130, bbox_inches="tight")
plt.show()
