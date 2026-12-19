# =====================================================================
#  10. MAXIMUM MARGINAL RELEVANCE (MMR) - PERINGKASAN TEKS OTOMATIS
#  Jurnal : Mustaqhfiri, M., Abidin, Z., & Kusumawati, R. (2011). Peringkasan
#           Teks Otomatis Berita Berbahasa Indonesia Menggunakan Metode Maximum
#           Marginal Relevance. MATICS, 4(4).
#           https://ejournal.uin-malang.ac.id/index.php/saintek/article/view/1578
#  Kasus  : meringkas 1 berita banjir (14 kalimat, teks contoh buatan sendiri)
#           menjadi 30% kalimat, judul berita dipakai sebagai query
#  Library: Python murni (math, re) + matplotlib untuk grafik. TANPA NumPy.
# =====================================================================
import math
import os
import re

import matplotlib.pyplot as plt

# ---------------------------------------------------------------------
# BAGIAN 1 (baris 20-38): Teks berita contoh + label informasi (label sama = kalimat yang mengulang)
# ---------------------------------------------------------------------
JUDUL = "Banjir Rendam Ribuan Rumah Warga di Jakarta Timur"
BERITA = [
    ("rumah terendam", "Banjir merendam ribuan rumah warga di Jakarta Timur sejak Sabtu dini hari hingga Minggu pagi."),
    ("penyebab", "Banjir yang merendam ribuan rumah dipicu hujan deras dan luapan Sungai Ciliwung."),
    ("rumah terendam", "Sejak Sabtu dini hari hingga Minggu pagi ribuan rumah warga Jakarta Timur direndam banjir."),
    ("tinggi air", "Ketinggian banjir yang merendam rumah warga Jakarta Timur mencapai atap."),
    ("pengungsian", "Ribuan warga Jakarta Timur mengungsi karena rumah mereka direndam banjir."),
    ("kebutuhan", "Para pengungsi membutuhkan selimut, makanan siap saji, dan air bersih."),
    ("evakuasi", "Petugas BPBD mengevakuasi warga dari rumah yang direndam banjir dengan perahu karet."),
    ("tinggi air", "Di beberapa rumah warga Jakarta Timur, ketinggian banjir mencapai atap."),
    ("korban", "Dua warga Jakarta Timur meninggal dunia akibat tersengat listrik saat banjir."),
    ("rumah terendam", "Ribuan rumah di Jakarta Timur direndam banjir sejak Sabtu hingga Minggu pagi."),
    ("jalan lumpuh", "Banjir yang merendam ribuan rumah di Jakarta Timur juga melumpuhkan jalan utama."),
    ("prakiraan", "BMKG memperkirakan hujan lebat masih turun di Jakarta hingga tiga hari ke depan."),
    ("pompa", "Petugas juga menyalakan pompa air agar banjir cepat surut."),
    ("imbauan", "Warga diminta waspada dan segera mengungsi bila air kembali naik."),
]
ASPEK = [a for a, _ in BERITA]
KALIMAT = [k for _, k in BERITA]

# ---------------------------------------------------------------------
# BAGIAN 2 (baris 43-66): Preprocessing: case folding, tokenizing, filtering stopword, stemming sederhana
# ---------------------------------------------------------------------
STOPWORD = set("yang di ke dari dan sejak hingga untuk dengan akan masih juga para sebanyak saat bila "
               "belum bisa kembali segera diminta dilaporkan membuat sejumlah dini hari satu dua tiga "
               "setengah ini itu atau pada".split())


def stem(kata):
    """Stemming sederhana: buang akhiran (-nya, -kan, -an) lalu awalan (me-, di-, ter-, ber-, pe-)."""
    for akhiran in ("nya", "kan", "an"):
        if kata.endswith(akhiran) and len(kata) - len(akhiran) >= 4:
            kata = kata[:-len(akhiran)]
            break
    for awalan in ("meng", "meny", "mem", "men", "me", "di", "ter", "ber", "peng", "pe"):
        if kata.startswith(awalan) and len(kata) - len(awalan) >= 4:
            return kata[len(awalan):]
    return kata


def preprocessing(teks):
    token = re.findall(r"[a-z]+", teks.lower())                 # case folding + tokenizing
    return [stem(t) for t in token if t not in STOPWORD]         # filtering + stemming


dokumen = [preprocessing(k) for k in KALIMAT]
query = preprocessing(JUDUL)

# ---------------------------------------------------------------------
# BAGIAN 3 (baris 71-87): Pembobotan TF-IDF dan kemiripan cosine
# ---------------------------------------------------------------------
N = len(dokumen)
kosakata = sorted(set(t for d in dokumen for t in d))
df = {t: sum(t in d for d in dokumen) for t in kosakata}         # df(t) = kalimat yang memuat t
idf = {t: math.log10(N / df[t]) for t in kosakata}               # idf(t) = log10(N / df(t))
vektor = lambda token: [token.count(t) * idf[t] for t in kosakata]   # w(t, s) = tf x idf


def cosine(a, b):
    """cos(a, b) = (a . b) / (|a| x |b|)."""
    atas = sum(x * y for x, y in zip(a, b))
    bawah = math.sqrt(sum(x * x for x in a)) * math.sqrt(sum(y * y for y in b))
    return atas / bawah if bawah else 0.0


V = [vektor(d) for d in dokumen]
VQ = vektor(query)
relevansi = [cosine(v, VQ) for v in V]                           # cos(Si, Q)


# ---------------------------------------------------------------------
# BAGIAN 4 (baris 93-111): Algoritma MMR: pilih kalimat satu per satu dengan skor MMR terbesar
# ---------------------------------------------------------------------
def mmr(lam, k):
    """MMR(Si) = lambda cos(Si, Q) - (1 - lambda) max_{Sj di ringkasan} cos(Si, Sj)."""
    terpilih = []
    while len(terpilih) < k:
        skor = {i: lam * relevansi[i] - (1 - lam) * max([cosine(V[i], V[j]) for j in terpilih], default=0)
                for i in range(N) if i not in terpilih}
        terpilih.append(max(skor, key=skor.get))
    return terpilih


K_RINGKAS = math.ceil(0.3 * N)                                   # ringkasan = 30% kalimat
hasil = {"Relevansi saja (lambda = 1)": mmr(1.0, K_RINGKAS), "MMR (lambda = 0,7)": mmr(0.7, K_RINGKAS)}
for nama, pilih in hasil.items():
    redundansi = sum(cosine(V[i], V[j]) for i in pilih for j in pilih if i < j) / (K_RINGKAS * (K_RINGKAS - 1) / 2)
    print(f"{nama}: kalimat {[i + 1 for i in pilih]}, informasi berbeda {len(set(ASPEK[i] for i in pilih))} "
          f"dari {len(set(ASPEK))}, redundansi (rata-rata cosine antar kalimat) {redundansi:.3f}")
print("\nRingkasan MMR (urut sesuai posisi di berita):")
for i in sorted(hasil["MMR (lambda = 0,7)"]):
    print(f"  ({i + 1}) {KALIMAT[i]}")

# ---------------------------------------------------------------------
# BAGIAN 5 (baris 116-132): Grafik relevansi tiap kalimat dan kalimat yang dipilih tiap metode
# ---------------------------------------------------------------------
fig, ax = plt.subplots(figsize=(10, 6))
pilih_mmr, pilih_rel = hasil["MMR (lambda = 0,7)"], hasil["Relevansi saja (lambda = 1)"]
warna = ["#257de0" if i in pilih_mmr else "#d0d0d0" for i in range(N)]
ax.barh(range(N), relevansi, color=warna)
ax.scatter([relevansi[i] + 0.02 for i in pilih_rel], pilih_rel, marker="o", s=60, color="#f47230", zorder=3,
           label="dipilih metode relevansi saja")
ax.barh([0], [0], color="#257de0", label="dipilih MMR (lambda = 0,7)")
ax.set_yticks(range(N), [f"K{i + 1} [{ASPEK[i]}]" for i in range(N)])
ax.invert_yaxis()
ax.set_xlabel("Relevansi kalimat terhadap judul: cos(Si, Q)")
ax.set_title("MMR memilih kalimat relevan yang tidak saling mengulang (informasi lebih beragam)",
             fontweight="bold")
ax.legend(loc="lower right")
ax.grid(axis="x", alpha=0.3)
plt.savefig(os.path.join(os.path.dirname(os.path.abspath(__file__)), "grafik_pilihan_kalimat_mmr.png"),
            dpi=130, bbox_inches="tight")
plt.show()
