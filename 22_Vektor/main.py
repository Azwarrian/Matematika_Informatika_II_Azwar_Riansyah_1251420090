# =====================================================================
#  22. VEKTOR - VECTOR SPACE MODEL (VSM) UNTUK KEMIRIPAN DOKUMEN
#  Jurnal : Cuaca, A. C., Hiryanto, L., & Sutrisno, T. (2018). Pembuatan Aplikasi
#           Penentuan Tingkat Kemiripan antar Dokumen Teks Menggunakan Metode
#           Vector Space Model. JIKSI, 6(1), 17.
#           https://journal.untar.ac.id/index.php/jiksi/article/view/2592
#  Kasus  : 21 abstrak skripsi (16 asli + 5 hasil menyalin 15-90% kata) dicek
#           kemiripannya (dokumen SIMULASI dari daftar kata per topik)
#  Library: Python murni (math, random) + matplotlib untuk grafik. TANPA NumPy.
# =====================================================================
import math
import os
import random

import matplotlib.pyplot as plt

# ---------------------------------------------------------------------
# BAGIAN 1 (baris 20-53): Membuat dokumen simulasi dari kata topik + kata umum, lalu dokumen jiplakan
# ---------------------------------------------------------------------
TOPIK = {
    "jaringan": "jaringan router protokol bandwidth server klien paket latency topologi switch "
                "kabel nirkabel ip tcp udp firewall vpn gateway lalu_lintas qos",
    "citra": "citra piksel segmentasi tepi histogram filter konvolusi warna grayscale kontras "
             "kamera objek deteksi fitur tekstur resolusi noise biner morfologi threshold",
    "basisdata": "tabel query sql relasi indeks normalisasi transaksi kunci primer asing "
                 "join skema replikasi backup entitas atribut view prosedur trigger cache",
    "ai": "neural pelatihan bobot aktivasi klasifikasi akurasi dataset epoch gradien model "
          "prediksi label regresi optimasi overfitting validasi lapisan loss pembelajaran fitur_ai",
}
UMUM = ("penelitian metode sistem hasil data analisis pengujian aplikasi proses nilai penggunaan "
        "pengguna perancangan implementasi evaluasi kinerja waktu efisien kebutuhan teknologi "
        "informasi pengembangan tahap rancangan").split()
random.seed(27)


def dokumen_asli(topik, n_kata=120):
    """Tiap kata: 30% kata topik, 20% kata umum, 50% istilah khas dokumen (nama objek, tempat, dsb.)."""
    khas = ["".join(random.choice("bdgklmnprst") + random.choice("aiueo") for _ in range(3)) for _ in range(40)]
    hasil = []
    for _ in range(n_kata):
        r = random.random()
        hasil.append(random.choice(TOPIK[topik].split() if r < 0.3 else (UMUM if r < 0.5 else khas)))
    return hasil


nama_topik = list(TOPIK)
dokumen = [dokumen_asli(nama_topik[i // 4]) for i in range(16)]       # S01-S16: 4 dokumen per topik
JIPLAKAN = [(0, 0.90), (3, 0.70), (6, 0.50), (9, 0.30), (12, 0.15)]  # (sumber, porsi kata disalin)
for sumber, porsi in JIPLAKAN:                                        # S17-S21: menyalin dokumen lain
    salin = random.sample(dokumen[sumber], int(porsi * 120))
    lain = dokumen_asli(nama_topik[(sumber // 4 + 1) % 4], 120 - len(salin))
    dokumen.append(salin + lain)
nama = [f"S{i + 1:02d}" for i in range(len(dokumen))]

# ---------------------------------------------------------------------
# BAGIAN 2 (baris 58-62): Ubah dokumen menjadi vektor TF-IDF: w = tf x idf, idf = log10(N / df)
# ---------------------------------------------------------------------
N = len(dokumen)
kosakata = sorted(set(k for d in dokumen for k in d))
df = {k: sum(k in d for d in dokumen) for k in kosakata}
tfidf = lambda d: [d.count(k) * math.log10(N / df[k]) for k in kosakata]
vektor = [tfidf(d) for d in dokumen]


# ---------------------------------------------------------------------
# BAGIAN 3 (baris 68-90): Kemiripan cosine = (D1 . D2) / (|D1| x |D2|) untuk semua pasangan dokumen
# ---------------------------------------------------------------------
def cosine(a, b):
    titik = sum(x * y for x, y in zip(a, b))                  # perkalian titik
    panjang = math.sqrt(sum(x * x for x in a)) * math.sqrt(sum(y * y for y in b))
    return titik / panjang


def tingkat(persen):
    return "rendah" if persen < 30 else ("sedang" if persen <= 70 else "tinggi")


S = [[cosine(a, b) * 100 for b in vektor] for a in vektor]
print(f"{N} dokumen, kosakata {len(kosakata)} kata")
for i, (sumber, porsi) in enumerate(JIPLAKAN):
    j = 16 + i
    sudut = math.degrees(math.acos(min(1, S[sumber][j] / 100)))
    print(f"  {nama[sumber]} vs {nama[j]} (menyalin {porsi * 100:.0f}% kata): kemiripan {S[sumber][j]:5.1f}% "
          f"(sudut {sudut:4.1f} derajat) -> {tingkat(S[sumber][j])}")
bukan = [S[i][j] for i in range(16) for j in range(i + 1, 16)]
print(f"  Pasangan dokumen asli (bukan jiplakan): rata-rata {sum(bukan) / len(bukan):.1f}%, maks {max(bukan):.1f}%")
acak = dokumen[0][:]
random.shuffle(acak)
print(f"  Urutan kata S01 diacak: kemiripan VSM = {cosine(vektor[0], tfidf(acak)) * 100:.1f}% "
      "(VSM tidak memperhatikan urutan kata)")

# ---------------------------------------------------------------------
# BAGIAN 4 (baris 95-107): Grafik matriks kemiripan cosine antar 21 dokumen (heatmap)
# ---------------------------------------------------------------------
fig, ax = plt.subplots(figsize=(8.5, 7.5))
gambar = ax.imshow(S, cmap="Blues", vmin=0, vmax=100)
for i, (sumber, _) in enumerate(JIPLAKAN):                     # tulis angka pada pasangan jiplakan
    for r, c in ((sumber, 16 + i), (16 + i, sumber)):
        ax.text(c, r, f"{S[r][c]:.0f}", ha="center", va="center", fontsize=8,
                color="white" if S[r][c] > 60 else "black", fontweight="bold")
ax.set_xticks(range(N), nama, rotation=90, fontsize=8)
ax.set_yticks(range(N), nama, fontsize=8)
fig.colorbar(gambar, ax=ax, shrink=0.8, label="kemiripan cosine (%)")
ax.set_title("VSM: kemiripan dokumen (angka = pasangan jiplakan S17-S21)", fontweight="bold")
plt.savefig(os.path.join(os.path.dirname(os.path.abspath(__file__)), "grafik_matriks_kemiripan.png"),
            dpi=130, bbox_inches="tight")
plt.show()
