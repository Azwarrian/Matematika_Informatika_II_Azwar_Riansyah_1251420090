# =====================================================================
#  23. ELIMINASI GAUSS DENGAN SUBSTITUSI BALIK
#  Jurnal : Yusuf, M., Yudistira, A. D., Lukito, S., Rifai, A., & Pangestu, R.
#           (2024). Pengembangan Aplikasi untuk Solusi Persamaan Linear
#           Menggunakan Metode Eliminasi Gauss dengan Substitusi Terbalik.
#           Jurnal Ilmiah FIFO, 16(1), 11-24.
#           https://publikasi.mercubuana.ac.id/index.php/fifo/article/view/26043
#  Kasus  : (1) sistem 3 persamaan 3 variabel, (2) interpolasi suhu harian
#           (5 titik -> polinomial derajat 4, data suhu SIMULASI)
#  Library: Python murni + matplotlib untuk grafik. TANPA NumPy.
# =====================================================================
import os

import matplotlib.pyplot as plt


# ---------------------------------------------------------------------
# BAGIAN 1 (baris 20-35): Fungsi eliminasi Gauss: eliminasi maju -> segitiga atas -> substitusi balik
# ---------------------------------------------------------------------
def gauss(A, b, pivot=True, cetak=False):
    n = len(A)
    M = [list(map(float, A[i])) + [float(b[i])] for i in range(n)]      # matriks diperbesar [A | b]
    for k in range(n - 1):                                               # eliminasi maju kolom k
        if pivot:                                                        # pivoting parsial: |a_kk| terbesar
            p = max(range(k, n), key=lambda r: abs(M[r][k]))
            M[k], M[p] = M[p], M[k]
        for i in range(k + 1, n):
            m = M[i][k] / M[k][k]                                        # m_ik = a_ik / a_kk
            M[i] = [a - m * c for a, c in zip(M[i], M[k])]               # R_i <- R_i - m_ik R_k
            if cetak:
                print(f"   R{i + 1} <- R{i + 1} - ({m:.4f}) x R{k + 1}  ->  {[round(v, 4) for v in M[i]]}")
    x = [0.0] * n
    for i in range(n - 1, -1, -1):                                       # substitusi balik dari bawah
        x[i] = (M[i][n] - sum(M[i][j] * x[j] for j in range(i + 1, n))) / M[i][i]
    return x, M


# ---------------------------------------------------------------------
# BAGIAN 2 (baris 41-49): Contoh 1: 2x + y + 3z = 19,  x + 2y + z = 12,  3x + y + 2z = 17
# ---------------------------------------------------------------------
A = [[2, 1, 3], [1, 2, 1], [3, 1, 2]]
b = [19, 12, 17]
print("Contoh 1 - eliminasi maju (tanpa tukar baris, sama dengan hitungan manual):")
x, U = gauss(A, b, pivot=False, cetak=True)
print("   Matriks segitiga atas [U | c]:")
for baris in U:
    print("   " + " ".join(f"{v:9.4f}" for v in baris))
print(f"   Substitusi balik: x = {x[0]:.4f}, y = {x[1]:.4f}, z = {x[2]:.4f}")
print(f"   Cek A x = {[sum(a * v for a, v in zip(baris, x)) for baris in A]} (= b = {b})")

# ---------------------------------------------------------------------
# BAGIAN 3 (baris 54-67): Contoh 2 (aplikasi): interpolasi suhu jam 6, 9, 12, 15, 18 -> polinomial derajat 4
# ---------------------------------------------------------------------
JAM, SUHU = [6, 9, 12, 15, 18], [24.0, 28.5, 32.0, 31.0, 27.0]
t = [(j - 12) / 6 for j in JAM]                                # skala t = (jam - 12) / 6 agar stabil
V = [[ti ** p for p in range(5)] for ti in t]                  # c0 + c1 t + c2 t^2 + c3 t^3 + c4 t^4 = suhu
c, _ = gauss(V, SUHU)
print("\nContoh 2 - interpolasi suhu: T(t) = " + " + ".join(f"({ci:.4f}) t^{p}" for p, ci in enumerate(c)))
t_cek = (10.5 - 12) / 6
print(f"   Perkiraan suhu jam 10.30 = {sum(ci * t_cek ** p for p, ci in enumerate(c)):.2f} derajat C")

# pivoting penting: pivot sangat kecil e membuat hasil tanpa pivoting rusak (galat pembulatan)
for e in (1e-6, 1e-14, 1e-18):
    tanpa, _ = gauss([[e, 1], [1, 1]], [1, 2], pivot=False)
    dengan, _ = gauss([[e, 1], [1, 1]], [1, 2], pivot=True)
    print(f"   Pivot kecil e = {e:.0e}: x tanpa pivoting = {tanpa[0]:.6f}, dengan pivoting = {dengan[0]:.6f}"
          f" (benar ~ 1.000000)")

# ---------------------------------------------------------------------
# BAGIAN 4 (baris 72-91): Grafik 3 bidang (3 persamaan) yang berpotongan tepat di titik solusi
# ---------------------------------------------------------------------
grid = [i * 5 / 20 for i in range(21)]                         # x, y dari 0 sampai 5
X = [gx for gy in grid for gx in grid]                         # titik-titik grid (dalam list datar)
Y = [gy for gy in grid for gx in grid]
fig = plt.figure(figsize=(8, 7))
ax = fig.add_subplot(projection="3d")
for (a1, a2, a3), bi, w in zip(A, b, ["#257de0", "#f47230", "#00b894"]):
    Z = [(bi - a1 * gx - a2 * gy) / a3 for gx, gy in zip(X, Y)]   # z = (b - a1 x - a2 y) / a3
    ax.plot_trisurf(X, Y, Z, color=w, alpha=0.4, shade=False)
    ax.plot([], [], color=w, lw=6, label=f"{a1}x + {a2}y + {a3}z = {bi}")
ax.scatter([x[0]], [x[1]], [x[2]], color="red", s=80, depthshade=False, label=f"solusi ({x[0]:.0f}, {x[1]:.0f}, {x[2]:.0f})")
ax.set_xlabel("x")
ax.set_ylabel("y")
ax.set_zlabel("z")
ax.set_zlim(-5, 15)
ax.view_init(elev=18, azim=-60)
ax.set_title("Solusi SPL = titik potong ketiga bidang", fontweight="bold")
ax.legend(loc="upper left")
plt.savefig(os.path.join(os.path.dirname(os.path.abspath(__file__)), "grafik_tiga_bidang.png"),
            dpi=130, bbox_inches="tight")
plt.show()
