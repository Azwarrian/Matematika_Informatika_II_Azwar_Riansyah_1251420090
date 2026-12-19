# =====================================================================
#  25. LOG-DENSITAS NORMAL UNIVARIAT & MULTIVARIAT - DETEKSI ANOMALI
#  Jurnal : Patil, P. R., & Kale, G. (2023). Univariate and Multivariate Gaussian
#           Models for Anomaly Detection in Multi Tenant Distributed Systems.
#           IJACSA, 14(3). https://thesai.org/Publications/ViewPaper?Volume=14&Issue=3&Code=IJACSA&SerialNo=82
#  Kasus  : mendeteksi VM yang janggal dari metrik CPU (%) & Jaringan (MB/s)
#           yang saling berkorelasi (data SIMULASI)
#  Library: Python murni (math, random) + matplotlib untuk grafik. TANPA NumPy.
# =====================================================================
import math
import os
import random

import matplotlib.pyplot as plt

# ---------------------------------------------------------------------
# BAGIAN 1 (baris 19-53): Data simulasi: VM normal ~ Normal 2D berkorelasi, plus 2 jenis anomali
# ---------------------------------------------------------------------
MU, SD, RHO = [45.0, 30.0], [12.0, 9.0], 0.86      # CPU naik -> jaringan ikut naik (korelasi 0,86)
random.seed(25)


def vm_normal(n):
    """x = MU + L z dengan L = Cholesky kovarians (2x2 ditulis langsung)."""
    hasil = []
    for _ in range(n):
        z0, z1 = random.gauss(0, 1), random.gauss(0, 1)
        hasil.append([MU[0] + SD[0] * z0, MU[1] + SD[1] * (RHO * z0 + math.sqrt(1 - RHO ** 2) * z1)])
    return hasil


def vm_anomali(n):
    """Separuh 'ekstrem' (satu metrik sangat tinggi), separuh 'pola janggal' (melawan korelasi)."""
    data, jenis = [], []
    for i in range(n):
        if i < n // 2:
            x = vm_normal(1)[0]
            j = random.randrange(2)
            x[j] = MU[j] + SD[j] * random.uniform(3.2, 4.5)
            data.append(x)
            jenis.append("ekstrem")
        else:                                          # CPU rendah tapi jaringan tinggi (atau sebaliknya)
            s = 1 if i % 2 else -1
            data.append([MU[0] - s * SD[0] * random.uniform(0.8, 2.2), MU[1] + s * SD[1] * random.uniform(0.8, 2.2)])
            jenis.append("pola janggal")
    return data, jenis


latih = vm_normal(3000)                                 # data latih hanya berisi VM normal
val_a, _ = vm_anomali(60)
val_x, val_y = vm_normal(1000) + val_a, [0] * 1000 + [1] * 60
uji_a, jenis_uji = vm_anomali(60)
uji_x, uji_y = vm_normal(1000) + uji_a, [0] * 1000 + [1] * 60

# ---------------------------------------------------------------------
# BAGIAN 2 (baris 58-62): Taksir parameter: rata-rata m, varians tiap fitur, dan matriks kovarians S
# ---------------------------------------------------------------------
n = len(latih)
m = [sum(x[j] for x in latih) / n for j in range(2)]
S = [[sum((x[a] - m[a]) * (x[b] - m[b]) for x in latih) / n for b in range(2)] for a in range(2)]
det = S[0][0] * S[1][1] - S[0][1] ** 2
S_inv = [[S[1][1] / det, -S[0][1] / det], [-S[0][1] / det, S[0][0] / det]]


# ---------------------------------------------------------------------
# BAGIAN 3 (baris 68-80): Rumus log p(x): univariat (fitur dianggap bebas) & multivariat (pakai kovarians)
# ---------------------------------------------------------------------
def log_p_univariat(x):
    """log p(x) = SUM_j [ -1/2 ln(2 pi s_j^2) - (x_j - m_j)^2 / (2 s_j^2) ]."""
    return sum(-0.5 * math.log(2 * math.pi * S[j][j]) - (x[j] - m[j]) ** 2 / (2 * S[j][j]) for j in range(2))


def mahalanobis2(x):
    d = [x[0] - m[0], x[1] - m[1]]
    return sum(d[a] * S_inv[a][b] * d[b] for a in range(2) for b in range(2))       # (x-m)^T S^-1 (x-m)


def log_p_multivariat(x):
    """log p(x) = -(d/2) ln(2 pi) - 1/2 ln|S| - 1/2 (x - m)^T S^-1 (x - m), d = 2."""
    return -math.log(2 * math.pi) - 0.5 * math.log(det) - 0.5 * mahalanobis2(x)


# ---------------------------------------------------------------------
# BAGIAN 4 (baris 86-109): Pilih ambang log(epsilon) dengan F1 terbaik di data validasi, lalu uji
# ---------------------------------------------------------------------
def evaluasi(skor, label, t):
    tp = sum(s < t and l for s, l in zip(skor, label))           # anomali jika log p(x) < log(epsilon)
    fp = sum(s < t and not l for s, l in zip(skor, label))
    fn = sum(s >= t and l for s, l in zip(skor, label))
    P = tp / (tp + fp) if tp + fp else 0.0
    R = tp / (tp + fn) if tp + fn else 0.0
    return P, R, (2 * P * R / (P + R) if P + R else 0.0)


ambang = {}
print(f"Rata-rata latih: CPU {m[0]:.1f}%, Jaringan {m[1]:.1f} MB/s; korelasi = {S[0][1] / math.sqrt(S[0][0] * S[1][1]):.3f}")
for nama, f in (("Univariat", log_p_univariat), ("Multivariat", log_p_multivariat)):
    skor_val = [f(x) for x in val_x]
    urut = sorted(skor_val)
    kandidat = [(a + b) / 2 for a, b in zip(urut[:250], urut[1:251])]   # calon ambang di antara skor terendah
    ambang[nama] = max(kandidat, key=lambda t: evaluasi(skor_val, val_y, t)[2])
    skor_uji = [f(x) for x in uji_x]
    P, R, F1 = evaluasi(skor_uji, uji_y, ambang[nama])
    deteksi = {j: sum(skor_uji[1000 + i] < ambang[nama] for i, ji in enumerate(jenis_uji) if ji == j) / 30 * 100
               for j in ("ekstrem", "pola janggal")}
    print(f"  {nama:11s}: log(epsilon) = {ambang[nama]:7.3f} | precision {P * 100:5.1f}% recall {R * 100:5.1f}% "
          f"F1 {F1 * 100:5.1f}% | deteksi ekstrem {deteksi['ekstrem']:5.1f}%, pola janggal {deteksi['pola janggal']:5.1f}%")
print("Kesimpulan: model multivariat memakai kovarians sehingga VM yang melawan pola korelasi")
print("CPU-jaringan ikut terdeteksi. Bentuk log mengubah perkalian peluang menjadi penjumlahan (anti underflow).")

# ---------------------------------------------------------------------
# BAGIAN 5 (baris 114-137): Grafik data uji + batas keputusan log p(x) = log(epsilon) kedua model
# ---------------------------------------------------------------------
sudut = [2 * math.pi * i / 200 for i in range(201)]
r_uni = math.sqrt(-2 * (ambang["Univariat"] + 0.5 * math.log(4 * math.pi ** 2 * S[0][0] * S[1][1])))
r_mul = math.sqrt(-2 * (ambang["Multivariat"] + math.log(2 * math.pi) + 0.5 * math.log(det)))
l00, l10 = math.sqrt(S[0][0]), S[0][1] / math.sqrt(S[0][0])                # Cholesky S = L L^T
l11 = math.sqrt(S[1][1] - l10 ** 2)
fig, ax = plt.subplots(figsize=(8, 6))
ax.scatter([x[0] for x in uji_x[:1000]], [x[1] for x in uji_x[:1000]], s=8, color="#c2c2c2", label="VM normal")
for j, w in (("ekstrem", "#ec4647"), ("pola janggal", "#6a4ce2")):
    titik = [x for x, ji in zip(uji_a, jenis_uji) if ji == j]
    ax.scatter([x[0] for x in titik], [x[1] for x in titik], s=30, color=w, marker="x", label=f"anomali {j}")
ax.plot([m[0] + r_uni * math.sqrt(S[0][0]) * math.cos(t) for t in sudut],
        [m[1] + r_uni * math.sqrt(S[1][1]) * math.sin(t) for t in sudut], color="#f47230", lw=2, ls="--",
        label="batas univariat (fitur dianggap bebas)")
ax.plot([m[0] + r_mul * l00 * math.cos(t) for t in sudut],
        [m[1] + r_mul * (l10 * math.cos(t) + l11 * math.sin(t)) for t in sudut], color="#257de0", lw=2,
        label="batas multivariat (pakai kovarians)")
ax.set_xlabel("CPU (%)")
ax.set_ylabel("Jaringan (MB/s)")
ax.set_title("Deteksi anomali VM: di luar garis = log p(x) < log(epsilon)", fontweight="bold")
ax.legend(loc="upper left", bbox_to_anchor=(1.01, 1), fontsize=9)
ax.grid(alpha=0.3)
plt.savefig(os.path.join(os.path.dirname(os.path.abspath(__file__)), "grafik_batas_anomali.png"),
            dpi=130, bbox_inches="tight")
plt.show()
