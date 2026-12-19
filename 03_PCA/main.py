# =====================================================================
#  03. PRINCIPAL COMPONENT ANALYSIS (PCA) - EIGENFACE
#  Jurnal : Pratiwi, D. E., & Harjoko, A. (2013). Implementasi Pengenalan Wajah
#           Menggunakan PCA (Principal Component Analysis). IJEIS, 3(2), 175-184.
#           https://journal.ugm.ac.id/ijeis/article/view/3892
#  Kasus  : pengenalan wajah 8 orang x 10 foto 24x24 piksel (wajah SINTETIS)
#  Library: Python murni (math, random) + matplotlib untuk grafik. TANPA NumPy.
# =====================================================================
import math
import os
import random

import matplotlib.pyplot as plt

# ---------------------------------------------------------------------
# BAGIAN 1 (baris 18-57): Membuat dataset wajah sintetis (tiap wajah = vektor 576 piksel)
# ---------------------------------------------------------------------
random.seed(5)
UK = 24                                   # ukuran foto 24 x 24 piksel


def buat_orang():
    """Ciri khas satu orang: ukuran wajah, warna kulit, posisi mata, mulut, rambut."""
    u = random.uniform
    return dict(lebar=u(7, 9), tinggi=u(9, 11), kulit=u(0.55, 0.85), latar=u(0.15, 0.35),
                mata_dx=u(2.8, 4.5), mata_r=u(0.9, 1.6), mulut_w=u(2.5, 5), rambut=u(2, 6))


def foto(o, senyum):
    """Satu foto orang o: posisi, pencahayaan, ekspresi, dan noise sedikit berubah-ubah."""
    cx, cy = 12 + random.uniform(-0.6, 0.6), 12.5 + random.uniform(-0.6, 0.6)
    cahaya, miring = random.uniform(0.9, 1.1), random.uniform(-0.2, 0.2)
    piksel = []
    for y in range(UK):
        for x in range(UK):
            v = o["latar"]
            if ((x - cx) / o["lebar"]) ** 2 + ((y - cy) / o["tinggi"]) ** 2 < 1:   # wajah & rambut
                v = 0.15 if y < cy - o["tinggi"] + o["rambut"] else o["kulit"]
            for s in (-1, 1):                                                      # dua mata
                if (x - cx - s * o["mata_dx"]) ** 2 + (y - cy + 2) ** 2 < o["mata_r"] ** 2:
                    v = 0.1
            lengkung = 0.12 * (o["mulut_w"] ** 2 - (x - cx) ** 2) if senyum else 0  # mulut
            if abs(y - (cy + 5 - lengkung * 0.5)) < 0.7 and abs(x - cx) < o["mulut_w"]:
                v = 0.25
            v = v * cahaya * (1 + miring * (x - 12) / 12) + random.gauss(0, 0.03)
            piksel.append(min(max(v, 0.0), 1.0))
    return piksel


latih, label_latih, uji, label_uji = [], [], [], []
for p in range(8):
    orang = buat_orang()
    for j in range(10):                      # foto ke-0..5 = data latih, ke-6..9 = data uji
        (latih if j < 6 else uji).append(foto(orang, senyum=j % 2 == 1))
        (label_latih if j < 6 else label_uji).append(p)
M, D = len(latih), len(latih[0])
print(f"Dataset: 8 orang, data latih {M} foto, data uji {len(uji)} foto, {D} piksel per foto")


# ---------------------------------------------------------------------
# BAGIAN 2 (baris 63-101): Langkah PCA: rata-rata -> pusatkan -> kovarians -> vektor eigen (eigenface)
# ---------------------------------------------------------------------
def dot(a, b):
    return sum(x * y for x, y in zip(a, b))


rata = [sum(f[d] for f in latih) / M for d in range(D)]               # 1. wajah rata-rata
A = [[x - r for x, r in zip(f, rata)] for f in latih]                  # 2. Phi_i = x_i - rata
L = [[dot(A[i], A[j]) for j in range(M)] for i in range(M)]            # 3. L = A A^T (48x48, trik
# Turk-Pentland: vektor eigen kovarians 576x576 didapat dari matriks kecil L 48x48)
total_var = sum(L[i][i] for i in range(M))


def eigen_pangkat(L, k, iterasi=300):
    """4. k nilai & vektor eigen terbesar dengan metode pangkat + deflasi (L e = lambda e)."""
    L = [b[:] for b in L]
    nilai, vektor = [], []
    for _ in range(k):
        v = [random.random() for _ in L]
        for _ in range(iterasi):
            Lv = [dot(b, v) for b in L]
            panjang = math.sqrt(dot(Lv, Lv))
            v_baru = [x / panjang for x in Lv]
            selesai = max(abs(a - b) for a, b in zip(v, v_baru)) < 1e-10
            v = v_baru
            if selesai:
                break
        lam = dot(v, [dot(b, v) for b in L])
        nilai.append(lam)
        vektor.append(v)
        L = [[L[i][j] - lam * v[i] * v[j] for j in range(len(L))] for i in range(len(L))]   # deflasi
    return nilai, vektor


K_MAKS = 15
lam, V = eigen_pangkat(L, K_MAKS)
eigenface = []
for v in V:                                    # eigenface u_k = A^T v_k (dinormalkan panjangnya 1)
    u = [sum(c * a[d] for c, a in zip(v, A)) for d in range(D)]
    n = math.sqrt(dot(u, u))
    eigenface.append([x / n for x in u])


# ---------------------------------------------------------------------
# BAGIAN 3 (baris 107-131): Pengenalan: proyeksi ke k eigenface lalu cari wajah latih terdekat
# ---------------------------------------------------------------------
def proyeksi(f, k):
    """5. bobot w = E_k^T (x - rata): foto 576 piksel diringkas menjadi k angka."""
    phi = [x - r for x, r in zip(f, rata)]
    return [dot(phi, eigenface[j]) for j in range(k)]


def akurasi(k):
    w_latih = [proyeksi(f, k) for f in latih]
    benar = 0
    for f, lab in zip(uji, label_uji):
        w = proyeksi(f, k)
        terdekat = min(range(M), key=lambda i: math.dist(w, w_latih[i]))   # jarak Euclid
        benar += label_latih[terdekat] == lab
    return benar / len(uji) * 100


tanpa_pca = sum(label_latih[min(range(M), key=lambda i: math.dist(f, latih[i]))] == lab
                for f, lab in zip(uji, label_uji)) / len(uji) * 100
ks = list(range(1, K_MAKS + 1))
akurasi_k = [akurasi(k) for k in ks]
var_kum = [sum(lam[:k]) / total_var * 100 for k in ks]
for k in (1, 2, 3, 5, 10, 15):
    print(f"  {k:2d} eigenface: variansi tersimpan {var_kum[k - 1]:5.1f}%, akurasi pengenalan {akurasi_k[k - 1]:6.2f}%")
print(f"  Tanpa PCA ({D} piksel)  : akurasi {tanpa_pca:.2f}%   (jurnal: 82,81% pada wajah asli)")
print("Kesimpulan: cukup beberapa angka (bobot eigenface) untuk mengenali wajah dengan akurat.")

# ---------------------------------------------------------------------
# BAGIAN 4 (baris 136-149): Grafik akurasi pengenalan & variansi tersimpan vs jumlah eigenface
# ---------------------------------------------------------------------
fig, ax = plt.subplots(figsize=(8, 4.6))
ax.plot(ks, akurasi_k, marker="o", color="#257de0", lw=2, label="akurasi pengenalan wajah uji")
ax.plot(ks, var_kum, marker="s", color="#f47230", lw=2, label="variansi kumulatif yang tersimpan")
ax.axhline(tanpa_pca, color="gray", ls="--", lw=1, label=f"tanpa PCA ({D} piksel): {tanpa_pca:.0f}%")
ax.set_xlabel("Jumlah eigenface (komponen utama) yang dipakai")
ax.set_ylabel("Persen (%)")
ax.set_xticks(ks)
ax.set_ylim(0, 105)
ax.set_title(f"PCA: {D} piksel diringkas jadi beberapa eigenface, wajah tetap dikenali", fontweight="bold")
ax.legend(loc="lower right")
ax.grid(alpha=0.3)
plt.savefig(os.path.join(os.path.dirname(os.path.abspath(__file__)), "grafik_akurasi_eigenface.png"),
            dpi=130, bbox_inches="tight")
plt.show()
