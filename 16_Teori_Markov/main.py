# =====================================================================
#  16. RANTAI MARKOV (MARKOV CHAIN)
#  Jurnal : Permatasari, D. R., & Tarigan, A. I. (2024). Penerapan Rantai Markov
#           untuk Menganalisis Perilaku Perpindahan Merek Platform Streaming
#           Online. Jurnal SainTek, 1(1), 1-12.
#           https://jurnal.ut.ac.id/index.php/saintek/article/view/10038
#  Kasus  : perpindahan pelanggan antar 8 platform streaming selama 36 periode
#           (matriks transisi & pangsa awal SIMULASI)
#  Library: Python murni + matplotlib untuk grafik. TANPA NumPy.
# =====================================================================
import os

import matplotlib.pyplot as plt

# ---------------------------------------------------------------------
# BAGIAN 1 (baris 18-23): Data: pangsa pasar awal dan matriks transisi P (tiap baris berjumlah 1)
# ---------------------------------------------------------------------
MEREK = ["Netflix", "Disney+ Hotstar", "HBO GO", "Prime Video", "VIU", "WeTV", "Bioskop Online", "Lainnya"]
PI0 = [0.30, 0.15, 0.05, 0.12, 0.10, 0.08, 0.06, 0.14]           # pangsa pasar periode 0
PINDAH = [0.14, 0.30, 0.50, 0.20, 0.25, 0.30, 0.18, 0.14]        # peluang pelanggan pindah tiap periode
TUJUAN = [0.2018, 0.1463, 0.0, 0.1452, 0.0976, 0.0992, 0.1073, 0.2026]   # ke mana pelanggan pindah
# P[i][j] = peluang pelanggan merek i memakai merek j pada periode berikutnya
P = [[(1 - PINDAH[i] if i == j else 0.0) + PINDAH[i] * TUJUAN[j] for j in range(8)] for i in range(8)]


# ---------------------------------------------------------------------
# BAGIAN 2 (baris 29-35): Prediksi pangsa pasar: pi(t+1) = pi(t) x P (vektor baris x matriks)
# ---------------------------------------------------------------------
def kali(pi, P):
    return [sum(pi[i] * P[i][j] for i in range(len(pi))) for j in range(len(P[0]))]


jejak = [PI0]
for t in range(36):
    jejak.append(kali(jejak[-1], P))

# ---------------------------------------------------------------------
# BAGIAN 3 (baris 40-55): Steady state: pi = pi x P dan SUM pi = 1 (kalikan terus sampai tidak berubah)
# ---------------------------------------------------------------------
ss = PI0[:]
for _ in range(100000):
    baru = kali(ss, P)
    if max(abs(a - b) for a, b in zip(baru, ss)) < 1e-12:
        break
    ss = baru
periode_ss = next(t for t, pi in enumerate(jejak) if [round(v, 3) for v in pi] == [round(v, 3) for v in ss])

print("Matriks transisi P (baris = merek sekarang, kolom = merek periode berikutnya):")
for nama, baris in zip(MEREK, P):
    print(f"  {nama[:12]:12s} " + " ".join(f"{v:.3f}" for v in baris) + f"  | jumlah = {sum(baris):.3f}")
print(f"{'Merek':16s} {'awal':>7} {'periode 1':>10} {'periode 36':>11} {'steady state':>13}")
for j, nama in enumerate(MEREK):
    print(f"{nama:16s} {PI0[j] * 100:6.1f}% {jejak[1][j] * 100:9.1f}% {jejak[36][j] * 100:10.1f}% {ss[j] * 100:12.1f}%")
print(f"Pangsa (dibulatkan 3 desimal) sama dengan steady state mulai periode {periode_ss} (jurnal: periode 34)")
print("Kesimpulan: rantai Markov memprediksi pangsa pasar tiap periode dan keseimbangan jangka panjangnya.")

# ---------------------------------------------------------------------
# BAGIAN 4 (baris 60-75): Grafik pangsa pasar tiap merek selama 36 periode menuju steady state
# ---------------------------------------------------------------------
warna = ["#e50914", "#113ccf", "#6a4ce2", "#00a8e1", "#f2a600", "#ee7fac", "#00b894", "#666666"]
fig, ax = plt.subplots(figsize=(10, 5.4))
for j, (nama, w) in enumerate(zip(MEREK, warna)):
    ax.plot(range(37), [pi[j] * 100 for pi in jejak], color=w, lw=2, label=nama)
    ax.axhline(ss[j] * 100, color=w, ls=":", lw=1)
ax.axvline(periode_ss, color="gray", ls="--", lw=1)
ax.text(periode_ss - 0.4, 19, f"steady state\n(periode {periode_ss})", fontsize=9, color="gray", ha="right")
ax.set_xlabel("Periode")
ax.set_ylabel("Pangsa pasar (%)")
ax.set_title("Rantai Markov: pangsa pasar platform streaming menuju steady state (garis titik)",
             fontweight="bold")
ax.legend(ncol=4, fontsize=8, loc="upper center", bbox_to_anchor=(0.5, -0.13))
ax.grid(alpha=0.3)
plt.savefig(os.path.join(os.path.dirname(os.path.abspath(__file__)), "grafik_pangsa_pasar_markov.png"),
            dpi=130, bbox_inches="tight")
plt.show()
