# =====================================================================
#  17. BILANGAN (VARIABEL ACAK) DISKRIT - DISTRIBUSI POISSON & MODEL ANTRIAN
#  Jurnal : Suryowati, K., Titah JP, M., & Sari, E. P. (2018). Aplikasi Model
#           Antrian pada Optimalisasi Pelayanan PT KAI Stasiun Lempuyangan
#           Yogyakarta. Epsilon, 12(1), 11-20.
#           https://ppjp.ulm.ac.id/journals/index.php/epsilon/article/view/201
#  Kasus  : banyak penumpang yang datang ke loket per 5 menit (0, 1, 2, ...)
#           -> uji Poisson, lalu cari jumlah loket optimal (data SIMULASI)
#  Library: Python murni (math) + matplotlib untuk grafik. TANPA NumPy.
# =====================================================================
import math
import os

import matplotlib.pyplot as plt

# ---------------------------------------------------------------------
# BAGIAN 1 (baris 19-23): Data pengamatan: frekuensi kedatangan k = 0,1,...,5,>=6 dalam 50 interval 5 menit
# ---------------------------------------------------------------------
O = [2, 7, 11, 12, 9, 5, 4]                    # frekuensi teramati (k = 6 berarti 6 atau lebih)
n_interval = sum(O)
lam_5 = sum(k * o for k, o in enumerate(O)) / n_interval     # rata-rata kedatangan per 5 menit
LAMBDA, MU = lam_5 * 12, 40.0                  # per jam: kedatangan lambda, pelayanan mu per loket
BIAYA_LOKET, BIAYA_TUNGGU = 50000, 30000       # Rp per jam per loket, Rp per jam per penumpang


# ---------------------------------------------------------------------
# BAGIAN 2 (baris 29-42): Distribusi Poisson P(X = k) dan uji kecocokan chi-kuadrat
# ---------------------------------------------------------------------
def poisson(k, lam):
    return math.exp(-lam) * lam ** k / math.factorial(k)      # P(X = k) = e^-lam lam^k / k!


p = [poisson(k, lam_5) for k in range(6)]
p.append(1 - sum(p))                                          # P(X >= 6)
E = [n_interval * pk for pk in p]                             # frekuensi harapan
chi2 = sum((o - e) ** 2 / e for o, e in zip(O, E))            # chi2 = SUM (O - E)^2 / E
print(f"Rata-rata kedatangan per 5 menit = {lam_5:.2f} -> lambda = {LAMBDA:.0f} penumpang/jam, "
      f"mu = {MU:.0f}/jam per loket")
print("k        : " + " ".join(f"{k if k < 6 else '>=6':>6}" for k in range(7)))
print("teramati : " + " ".join(f"{o:6d}" for o in O))
print("harapan  : " + " ".join(f"{e:6.2f}" for e in E))
print(f"chi2 = {chi2:.3f} < 11.070 (tabel, db = 7-1-1 = 5, alfa 5%) -> kedatangan berdistribusi Poisson")


# ---------------------------------------------------------------------
# BAGIAN 3 (baris 48-54): Model antrian M/M/c: rumus P0, Lq, Wq, W, L untuk c loket
# ---------------------------------------------------------------------
def antrian(lam, mu, c):
    r, rho = lam / mu, lam / (mu * c)                         # rho = utilisasi tiap loket (syarat rho < 1)
    P0 = 1 / (sum(r ** k / math.factorial(k) for k in range(c)) + r ** c / (math.factorial(c) * (1 - rho)))
    Lq = P0 * r ** c * rho / (math.factorial(c) * (1 - rho) ** 2)   # rata-rata orang yang antre
    Wq = Lq / lam                                                    # waktu antre (jam)
    W = Wq + 1 / mu                                                  # waktu di sistem (jam)
    return dict(rho=rho, Lq=Lq, Wq=Wq, W=W, L=lam * W)


# ---------------------------------------------------------------------
# BAGIAN 4 (baris 60-68): Bandingkan 1-4 loket: waktu tunggu & biaya total, pilih yang termurah
# ---------------------------------------------------------------------
hasil = {}
for c in range(1, 5):
    h = antrian(LAMBDA, MU, c)
    h["biaya_loket"], h["biaya_tunggu"] = c * BIAYA_LOKET, h["L"] * BIAYA_TUNGGU
    hasil[c] = h
    print(f"  {c} loket: rho = {h['rho']:.2f} | antre Wq = {h['Wq'] * 60:5.2f} menit | di sistem W = "
          f"{h['W'] * 60:5.2f} menit | L = {h['L']:.2f} orang | biaya Rp{h['biaya_loket'] + h['biaya_tunggu']:,.0f}/jam")
c_opt = min(hasil, key=lambda c: hasil[c]["biaya_loket"] + hasil[c]["biaya_tunggu"])
print(f"-> jumlah loket optimal = {c_opt} (sama dengan kesimpulan jurnal: model M/M/2)")

# ---------------------------------------------------------------------
# BAGIAN 5 (baris 73-91): Grafik biaya per jam (biaya loket + biaya menunggu) untuk tiap jumlah loket
# ---------------------------------------------------------------------
c_list = list(hasil)
fig, ax = plt.subplots(figsize=(8, 4.8))
ax.bar(c_list, [hasil[c]["biaya_loket"] / 1000 for c in c_list], color="#257de0", label="biaya membuka loket")
ax.bar(c_list, [hasil[c]["biaya_tunggu"] / 1000 for c in c_list],
       bottom=[hasil[c]["biaya_loket"] / 1000 for c in c_list], color="#f47230", label="biaya penumpang menunggu")
for c in c_list:
    total = (hasil[c]["biaya_loket"] + hasil[c]["biaya_tunggu"]) / 1000
    ax.text(c, total + 5, f"Rp{total:.0f} rb\nantre {hasil[c]['Wq'] * 60:.1f} mnt", ha="center", fontsize=9,
            fontweight="bold" if c == c_opt else "normal")
ax.set_xticks(c_list, [f"{c} loket" + (" (optimal)" if c == c_opt else "") for c in c_list])
ax.set_ylabel("Biaya per jam (ribu Rp)")
ax.set_ylim(0, 380)
ax.set_title(f"Antrian loket M/M/c (lambda = {LAMBDA:.0f}/jam, mu = {MU:.0f}/jam): 2 loket paling efisien",
             fontweight="bold")
ax.legend(loc="upper right")
ax.grid(axis="y", alpha=0.3)
plt.savefig(os.path.join(os.path.dirname(os.path.abspath(__file__)), "grafik_biaya_antrian.png"),
            dpi=130, bbox_inches="tight")
plt.show()
