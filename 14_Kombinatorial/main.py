# =====================================================================
#  14. KOMBINATORIK UNTUK KEAMANAN PASSWORD
#  Jurnal : Ritonga dkk. (2025). Analisis Kombinatorik Dalam Menentukan Keamanan
#           dan Kompleksitas Password dengan Penerapan Teori Kombinatorik.
#           Katalis Pendidikan, 2(2), 49-64.
#           https://journal.lpkd.or.id/index.php/Katalis/article/view/1463
#  Kasus  : berapa lama password ditebak dengan brute force untuk berbagai
#           panjang & jenis karakter (asumsi 10^10 tebakan/detik, GPU offline)
#  Library: Python murni (math) + matplotlib untuk grafik. TANPA NumPy.
# =====================================================================
import math
import os

import matplotlib.pyplot as plt

# ---------------------------------------------------------------------
# BAGIAN 1 (baris 19-48): Rumus dasar kombinatorik dan pengubah detik menjadi teks yang mudah dibaca
# ---------------------------------------------------------------------
KECEPATAN = 1e10                         # tebakan per detik (asumsi program, bukan dari jurnal)
HIMPUNAN = {"huruf kecil": 26, "huruf kecil + besar": 52, "huruf + angka": 62,
            "huruf + angka + simbol": 94}


def banyak_password(n, L):
    return n ** L                        # aturan perkalian (boleh berulang): N = n^L


def permutasi(n, r):
    return math.factorial(n) // math.factorial(n - r)          # P(n, r) = n! / (n - r)!


def kombinasi(n, r):
    return math.factorial(n) // (math.factorial(r) * math.factorial(n - r))   # C(n, r)


def teks_waktu(detik):
    """Ubah detik menjadi teks yang mudah dibaca (menit, jam, hari, tahun, juta tahun, ...)."""
    if detik < 1:
        return "< 1 detik"
    for satuan, ukuran in (("tahun", 31536000), ("hari", 86400), ("jam", 3600), ("menit", 60), ("detik", 1)):
        if detik >= ukuran:
            nilai = detik / ukuran
            break
    if satuan == "tahun":
        for besar, nama in ((1e12, "triliun"), (1e9, "miliar"), (1e6, "juta"), (1e3, "ribu")):
            if nilai >= besar:
                return f"{nilai / besar:.1f} {nama} tahun"
    return f"{nilai:.1f} {satuan}"


# ---------------------------------------------------------------------
# BAGIAN 2 (baris 54-58): Waktu brute force T = n^L / kecepatan untuk tiap jenis karakter & panjang
# ---------------------------------------------------------------------
for nama, n in HIMPUNAN.items():
    print(f"{nama:24s} (n = {n:2d}): " + " | ".join(
        f"L={L}: {teks_waktu(banyak_password(n, L) / KECEPATAN)}" for L in (6, 8, 12, 16)))
H = 12 * math.log2(94)
print(f"Entropi password 12 karakter lengkap: H = L log2(n) = 12 x log2(94) = {H:.1f} bit")

# ---------------------------------------------------------------------
# BAGIAN 3 (baris 63-70): Permutasi, kombinasi, dan inklusi-eksklusi (aturan 'minimal 1 huruf & 1 angka')
# ---------------------------------------------------------------------
print(f"Permutasi: 8 huruf kecil tanpa huruf berulang P(26, 8) = {permutasi(26, 8):,}"
      f"  (dengan berulang 26^8 = {26 ** 8:,})")
print(f"Kombinasi: memilih 2 dari 8 posisi untuk angka C(8, 2) = {kombinasi(8, 2)}")
semua, tanpa_angka, tanpa_huruf = 62 ** 8, 52 ** 8, 10 ** 8
sah = semua - tanpa_angka - tanpa_huruf          # |A u B| = |A| + |B| - |A n B|, dengan |A n B| = 0
print(f"Inklusi-eksklusi (62 karakter, L = 8): {semua:,} - {tanpa_angka:,} - {tanpa_huruf:,} = {sah:,}"
      f" ({sah / semua * 100:.2f}% dari semua password)")
print("Kesimpulan: n^L naik eksponensial terhadap L, jadi panjang password paling menentukan keamanan.")

# ---------------------------------------------------------------------
# BAGIAN 4 (baris 75-90): Grafik waktu brute force vs panjang password (sumbu y logaritmik)
# ---------------------------------------------------------------------
panjang = list(range(4, 17))
fig, ax = plt.subplots(figsize=(9, 5.2))
for (nama, n), w in zip(HIMPUNAN.items(), ["#257de0", "#f47230", "#00b894", "#6a4ce2"]):
    ax.semilogy(panjang, [banyak_password(n, L) / KECEPATAN for L in panjang], marker="o", color=w,
                lw=2, label=f"{nama} (n = {n})")
for detik, teks in ((1, "1 detik"), (86400, "1 hari"), (31536000, "1 tahun"), (31536000e6, "1 juta tahun")):
    ax.axhline(detik, color="gray", ls=":", lw=1)
    ax.text(4, detik * 1.6, teks, fontsize=8, color="gray")
ax.set_xlabel("Panjang password L (karakter)")
ax.set_ylabel("Waktu brute force (detik, skala log)")
ax.set_title("Waktu menebak password = n^L / 10^10 tebakan per detik", fontweight="bold")
ax.legend(loc="lower right")
ax.grid(alpha=0.3)
plt.savefig(os.path.join(os.path.dirname(os.path.abspath(__file__)), "grafik_waktu_brute_force.png"),
            dpi=130, bbox_inches="tight")
plt.show()
