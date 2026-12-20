# =====================================================================
#  18. BILANGAN (VARIABEL ACAK) KONTINU - METODE PERT & DISTRIBUSI NORMAL
#  Jurnal : Mardiani, G. T. (2018). Analisis Estimasi Waktu Penyelesaian Proyek
#           Perangkat Lunak Menggunakan Metode PERT. @is The Best, 3(2), 115-122.
#           https://ojs.unikom.ac.id/index.php/aisthebest/article/view/1523
#  Kasus  : proyek perangkat lunak 11 aktivitas, berapa peluang selesai <= 54 hari
#           (estimasi durasi SIMULASI). Durasi = variabel acak kontinu.
#  Library: Python murni (math, random) + matplotlib untuk grafik. TANPA NumPy.
# =====================================================================
import math
import os
import random

import matplotlib.pyplot as plt

# ---------------------------------------------------------------------
# BAGIAN 1 (baris 19-27): Data aktivitas: (nama, a = optimis, m = paling mungkin, b = pesimis, pendahulu)
# ---------------------------------------------------------------------
AKTIVITAS = {
    "A": ("Analisis kebutuhan", 3, 5, 10, []),       "B": ("Desain sistem", 4, 6, 12, ["A"]),
    "C": ("Desain basis data", 2, 4, 8, ["A"]),      "D": ("Desain UI/UX", 3, 5, 9, ["B"]),
    "E": ("Coding backend", 10, 15, 26, ["B", "C"]), "F": ("Coding frontend", 8, 12, 20, ["D"]),
    "G": ("Integrasi API", 3, 5, 10, ["E", "F"]),    "H": ("Pengujian", 4, 7, 14, ["G"]),
    "I": ("Perbaikan bug", 2, 4, 9, ["H"]),          "J": ("Dokumentasi", 3, 5, 8, ["E"]),
    "K": ("Deployment & pelatihan", 1, 2, 4, ["I", "J"]),
}
TENGGAT = 54                                          # hari

# ---------------------------------------------------------------------
# BAGIAN 2 (baris 32-49): Rumus PERT: te = (a + 4m + b)/6, varians = ((b - a)/6)^2, lalu jalur kritis
# ---------------------------------------------------------------------
te = {k: (a + 4 * m + b) / 6 for k, (_, a, m, b, _) in AKTIVITAS.items()}
var = {k: ((b - a) / 6) ** 2 for k, (_, a, m, b, _) in AKTIVITAS.items()}
ES, EF = {}, {}
for k, (*_, pendahulu) in AKTIVITAS.items():                      # hitung maju: mulai & selesai paling awal
    ES[k] = max([EF[p] for p in pendahulu], default=0.0)
    EF[k] = ES[k] + te[k]
TE = max(EF.values())
LS, LF = {}, {}
for k in reversed(list(AKTIVITAS)):                               # hitung mundur: paling lambat
    penerus = [j for j, akt in AKTIVITAS.items() if k in akt[4]]
    LF[k] = min([LS[j] for j in penerus], default=TE)
    LS[k] = LF[k] - te[k]
kritis = [k for k in AKTIVITAS if abs(LS[k] - ES[k]) < 1e-9]     # slack = 0 -> aktivitas kritis
sigma = math.sqrt(sum(var[k] for k in kritis))                    # var(T) = jumlah varians jalur kritis
for k, (nama, a, m, b, _) in AKTIVITAS.items():
    print(f"  {k} {nama:23s} a={a:2d} m={m:2d} b={b:2d} | te={te[k]:6.3f} var={var[k]:.3f} "
          f"ES={ES[k]:5.2f} slack={LS[k] - ES[k]:5.2f}")
print(f"Jalur kritis: {' - '.join(kritis)}; TE = {TE:.3f} hari, sigma = {sigma:.3f} hari")

# ---------------------------------------------------------------------
# BAGIAN 3 (baris 54-56): Peluang selesai tepat waktu: Z = (Td - TE)/sigma, P = Phi(Z) (luas kurva normal)
# ---------------------------------------------------------------------
phi = lambda z: 0.5 * (1 + math.erf(z / math.sqrt(2)))           # fungsi distribusi kumulatif normal
z = (TENGGAT - TE) / sigma
print(f"P(selesai <= {TENGGAT} hari) = Phi(({TENGGAT} - {TE:.3f}) / {sigma:.3f}) = Phi({z:.3f}) = {phi(z):.4f}")


# ---------------------------------------------------------------------
# BAGIAN 4 (baris 62-78): Cek dengan simulasi Monte Carlo (durasi tiap aktivitas ~ distribusi Beta kontinu)
# ---------------------------------------------------------------------
def durasi_acak(a, m, b):
    """Beta di [a, b] dengan rata-rata te dan simpangan baku (b - a)/6, sesuai asumsi PERT."""
    mu = ((a + 4 * m + b) / 6 - a) / (b - a)
    k = mu * (1 - mu) * 36 - 1
    return a + (b - a) * random.betavariate(mu * k, (1 - mu) * k)


random.seed(18)
T_sim = []
for _ in range(20000):
    selesai = {}
    for k, (_, a, m, b, pendahulu) in AKTIVITAS.items():
        selesai[k] = max([selesai[p] for p in pendahulu], default=0.0) + durasi_acak(a, m, b)
    T_sim.append(max(selesai.values()))
p_mc = sum(t <= TENGGAT for t in T_sim) / len(T_sim)
print(f"Monte Carlo 20000 kali: rata-rata {sum(T_sim) / len(T_sim):.2f} hari, P(T <= {TENGGAT}) = {p_mc:.4f}")
print("Kesimpulan: durasi proyek adalah variabel acak kontinu; peluangnya = luas di bawah kurva normal.")

# ---------------------------------------------------------------------
# BAGIAN 5 (baris 83-99): Grafik sebaran durasi proyek + kurva normal, area arsir = P(T <= tenggat)
# ---------------------------------------------------------------------
xs = [TE - 4 * sigma + i * 8 * sigma / 300 for i in range(301)]
pdf = [math.exp(-0.5 * ((x - TE) / sigma) ** 2) / (sigma * math.sqrt(2 * math.pi)) for x in xs]
fig, ax = plt.subplots(figsize=(9, 4.8))
ax.hist(T_sim, bins=60, density=True, color="#c2c2c2", label="simulasi Monte Carlo (20000 proyek)")
ax.plot(xs, pdf, color="#257de0", lw=2, label=f"Normal(TE = {TE:.1f}, sigma = {sigma:.2f})")
ax.fill_between([x for x in xs if x <= TENGGAT], [f for x, f in zip(xs, pdf) if x <= TENGGAT],
                color="#257de0", alpha=0.25, label=f"P(T <= {TENGGAT}) = Phi({z:.2f}) = {phi(z):.4f}")
ax.axvline(TENGGAT, color="#ec4647", ls="--", lw=1.5)
ax.text(TENGGAT + 0.3, max(pdf) * 0.9, f"tenggat\n{TENGGAT} hari", color="#ec4647")
ax.set_xlabel("Durasi proyek T (hari)")
ax.set_ylabel("Kepadatan peluang")
ax.set_title("PERT: peluang proyek selesai = luas di bawah kurva normal", fontweight="bold")
ax.legend(loc="upper left", fontsize=9)
ax.grid(alpha=0.3)
plt.savefig(os.path.join(os.path.dirname(os.path.abspath(__file__)), "grafik_peluang_pert.png"),
            dpi=130, bbox_inches="tight")
plt.show()
