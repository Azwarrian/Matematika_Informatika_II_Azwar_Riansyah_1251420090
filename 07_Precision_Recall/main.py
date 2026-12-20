# =====================================================================
#  07. PRECISION & RECALL (EVALUASI SISTEM TEMU KEMBALI INFORMASI)
#  Jurnal : Prabowo, T. T. (2021). Efektivitas Sistem Temu Kembali Informasi
#           Perpustakaan Digital ISI Yogyakarta dalam Tinjauan Recall dan
#           Precision. Media Pustakawan, 28(1), 37-48.
#           https://ejournal.perpusnas.go.id/mp/article/view/1087
#  Kasus  : 10 kata kunci bertema desain interior dicari pada koleksi 2000
#           dokumen perpustakaan digital (data SIMULASI)
#  Library: Python murni (random) + matplotlib untuk grafik. TANPA NumPy.
# =====================================================================
import os
import random

import matplotlib.pyplot as plt

# ---------------------------------------------------------------------
# BAGIAN 1 (baris 19-29): Simulasi koleksi: tiap dokumen punya label relevan (1/0) dan skor kecocokan
# ---------------------------------------------------------------------
KATA_KUNCI = ["desain interior", "furnitur", "pencahayaan", "tata ruang", "ergonomi",
              "warna ruang", "material", "rumah minimalis", "interior kafe", "interior kantor"]
N_DOKUMEN, AMBANG = 2000, 2.98          # sistem menampilkan dokumen dengan skor >= ambang
random.seed(8)
koleksi = []
for kk in KATA_KUNCI:
    n_relevan = random.randrange(25, 60)                     # dokumen relevan jauh lebih sedikit
    label = [1] * n_relevan + [0] * (N_DOKUMEN - n_relevan)
    # skor kecocokan: dokumen relevan ~ N(3.86, 1), dokumen tidak relevan ~ N(0, 1)
    skor = [random.gauss(3.86, 1) if l else random.gauss(0, 1) for l in label]
    koleksi.append((kk, label, skor))


# ---------------------------------------------------------------------
# BAGIAN 2 (baris 35-42): Rumus precision, recall, dan F1 dari tabel TP / FP / FN
# ---------------------------------------------------------------------
def evaluasi(label, skor, ambang):
    tp = sum(1 for l, s in zip(label, skor) if s >= ambang and l == 1)    # relevan & terambil
    fp = sum(1 for l, s in zip(label, skor) if s >= ambang and l == 0)    # tidak relevan tapi terambil
    fn = sum(1 for l, s in zip(label, skor) if s < ambang and l == 1)     # relevan tapi tidak terambil
    precision = tp / (tp + fp)          # ketepatan  : relevan yang terambil / semua yang terambil
    recall = tp / (tp + fn)             # kelengkapan: relevan yang terambil / semua yang relevan
    f1 = 2 * precision * recall / (precision + recall)
    return tp, fp, fn, precision, recall, f1


# ---------------------------------------------------------------------
# BAGIAN 3 (baris 48-65): Hitung P, R, F1 tiap kata kunci, rata-rata, dan pengaruh ambang
# ---------------------------------------------------------------------
print(f"Koleksi {N_DOKUMEN} dokumen, sistem menampilkan dokumen dengan skor >= {AMBANG}")
print(f"{'kata kunci':16s} {'TP':>4} {'FP':>4} {'FN':>4} {'Precision':>10} {'Recall':>8} {'F1':>7}")
P, R = [], []
for kk, label, skor in koleksi:
    tp, fp, fn, p, r, f1 = evaluasi(label, skor, AMBANG)
    P.append(p)
    R.append(r)
    print(f"{kk:16s} {tp:4d} {fp:4d} {fn:4d} {p:10.4f} {r:8.4f} {f1:7.4f}")
P_rata, R_rata = sum(P) / len(P), sum(R) / len(R)
print(f"Rata-rata: Precision = {P_rata * 100:.2f}%, Recall = {R_rata * 100:.2f}%"
      "   (jurnal: precision 92,37%, recall 80,79%)")
for t in (2.0, 2.98, 4.0):            # trade-off: ambang naik -> precision naik, recall turun
    hasil = [evaluasi(l, s, t) for _, l, s in koleksi]
    print(f"  ambang {t:4.2f}: precision {sum(h[3] for h in hasil) / 10 * 100:5.1f}% | "
          f"recall {sum(h[4] for h in hasil) / 10 * 100:5.1f}%")
akurasi = sum(sum((s >= AMBANG) == (l == 1) for l, s in zip(lb, sk)) for _, lb, sk in koleksi) / (10 * N_DOKUMEN)
print(f"Akurasi biasa = {akurasi * 100:.2f}% -> menyesatkan karena dokumen relevan sangat sedikit,")
print("karena itu sistem temu kembali dinilai dengan precision dan recall.")

# ---------------------------------------------------------------------
# BAGIAN 4 (baris 70-84): Grafik batang precision & recall tiap kata kunci + garis rata-rata
# ---------------------------------------------------------------------
x = range(len(KATA_KUNCI))
fig, ax = plt.subplots(figsize=(11, 4.8))
ax.bar([i - 0.2 for i in x], [p * 100 for p in P], width=0.4, color="#257de0", label="Precision")
ax.bar([i + 0.2 for i in x], [r * 100 for r in R], width=0.4, color="#f47230", label="Recall")
ax.axhline(P_rata * 100, color="#257de0", ls="--", lw=1.2, label=f"rata-rata precision {P_rata * 100:.1f}%")
ax.axhline(R_rata * 100, color="#f47230", ls="--", lw=1.2, label=f"rata-rata recall {R_rata * 100:.1f}%")
ax.set_xticks(list(x), KATA_KUNCI, rotation=25, ha="right")
ax.set_ylabel("Persen (%)")
ax.set_ylim(0, 125)
ax.set_title("Precision & recall pencarian perpustakaan digital per kata kunci", fontweight="bold")
ax.legend(ncol=4, loc="upper center", fontsize=9)
ax.grid(axis="y", alpha=0.3)
plt.savefig(os.path.join(os.path.dirname(os.path.abspath(__file__)), "grafik_precision_recall.png"),
            dpi=130, bbox_inches="tight")
plt.show()
