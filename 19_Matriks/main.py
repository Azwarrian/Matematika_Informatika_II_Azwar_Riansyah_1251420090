# =====================================================================
#  19. MATRIKS - HILL CIPHER UNTUK CITRA BERWARNA
#  Jurnal : Sholahudin, M. I., & Asmunin. (2020). Implementasi Algoritma Hill
#           Cipher untuk Enkripsi dan Dekripsi pada Citra Berwarna.
#           JINACS, 2(1), 69-78.
#           https://ejournal.unesa.ac.id/index.php/jinacs/article/view/36670
#  Kasus  : enkripsi & dekripsi citra RGB 121x160 dengan kunci matriks 2x2
#           (citra SIMULASI buatan program)
#  Library: Python murni (math, random) + matplotlib untuk grafik. TANPA NumPy.
# =====================================================================
import math
import os
import random

import matplotlib.pyplot as plt

# ---------------------------------------------------------------------
# BAGIAN 1 (baris 20-35): Citra RGB simulasi: langit bergradasi, matahari, rumah (tinggi ganjil = 121)
# ---------------------------------------------------------------------
H, W = 121, 160
random.seed(19)


def warna_piksel(x, y):
    r, g, b = 90 + y, 150 + y // 2, 230 - y // 3                       # langit
    if (x - 125) ** 2 + (y - 30) ** 2 < 300:
        r, g, b = 250, 200, 40                                         # matahari
    if y > 80:
        r, g, b = 60 + (x % 20), 150, 60                               # rumput
    if 30 < x < 90 and 60 < y < 105:
        r, g, b = 200, 90, 70                                          # rumah
    return [min(255, max(0, v + random.randint(-6, 6))) for v in (r, g, b)]


citra = [[warna_piksel(x, y) for x in range(W)] for y in range(H)]

# ---------------------------------------------------------------------
# BAGIAN 2 (baris 40-47): Kunci K 2x2 dan invers modulo 256: K^-1 = det(K)^-1 x adj(K) (mod 256)
# ---------------------------------------------------------------------
K = [[3, 2], [5, 7]]
det = (K[0][0] * K[1][1] - K[0][1] * K[1][0]) % 256        # det = 3*7 - 2*5 = 11
assert math.gcd(det, 256) == 1, "det harus ganjil (FPB(det, 256) = 1) agar kunci punya invers"
det_inv = pow(det, -1, 256)                               # invers modulo (algoritma Euclid diperluas)
K_inv = [[(det_inv * K[1][1]) % 256, (det_inv * -K[0][1]) % 256],    # adj(K) = [[d, -b], [-c, a]]
         [(det_inv * -K[1][0]) % 256, (det_inv * K[0][0]) % 256]]
cek = [[sum(K[i][k] * K_inv[k][j] for k in range(2)) % 256 for j in range(2)] for i in range(2)]
print(f"K = {K}, det(K) = {det}, det^-1 mod 256 = {det_inv}, K^-1 = {K_inv}, K x K^-1 mod 256 = {cek}")


# ---------------------------------------------------------------------
# BAGIAN 3 (baris 53-70): Enkripsi/dekripsi: setiap 2 piksel vertikal (per kanal R,G,B) dikali matriks
# ---------------------------------------------------------------------
def hill(gambar, kunci):
    """C = kunci x [p_atas, p_bawah]^T (mod 256) untuk setiap pasangan baris & kanal warna."""
    g = [baris[:] for baris in gambar]
    if len(g) % 2:                                     # padding: tinggi ganjil -> gandakan baris terakhir
        g.append(g[-1])
    hasil = [[[0, 0, 0] for _ in range(W)] for _ in range(len(g))]
    for y in range(0, len(g), 2):
        for x in range(W):
            for c in range(3):
                p1, p2 = g[y][x][c], g[y + 1][x][c]
                hasil[y][x][c] = (kunci[0][0] * p1 + kunci[0][1] * p2) % 256
                hasil[y + 1][x][c] = (kunci[1][0] * p1 + kunci[1][1] * p2) % 256
    return hasil


cipher = hill(citra, K)                                 # 122 baris (sudah dipadding)
dekripsi = hill(cipher, K_inv)[:H]                      # buang baris padding
salah = hill(cipher, [[3, 2], [5, 9]])[:H]              # dekripsi dengan kunci yang salah


# ---------------------------------------------------------------------
# BAGIAN 4 (baris 76-93): Ukur keamanan: entropi histogram & korelasi piksel bertetangga vertikal
# ---------------------------------------------------------------------
def entropi_korelasi(g, c=0):
    p = [g[y][x][c] for y in range(H) for x in range(W)]
    frek = [p.count(v) for v in range(256)]
    ent = -sum(f / len(p) * math.log2(f / len(p)) for f in frek if f)
    a = [g[y][x][c] for y in range(H - 1) for x in range(W)]
    b = [g[y + 1][x][c] for y in range(H - 1) for x in range(W)]
    ma, mb = sum(a) / len(a), sum(b) / len(b)
    kor = sum((u - ma) * (v - mb) for u, v in zip(a, b)) / math.sqrt(
        sum((u - ma) ** 2 for u in a) * sum((v - mb) ** 2 for v in b))
    return ent, kor


print(f"Citra {H}x{W}x3 (tinggi ganjil -> dipadding menjadi {len(cipher)} baris)")
print(f"Dekripsi dengan kunci benar sama persis dengan citra asli: {dekripsi == citra}")
for nama, g in (("asli", citra), ("terenkripsi", cipher)):
    e, k = entropi_korelasi(g)
    print(f"  Kanal R citra {nama:11s}: entropi {e:.3f} bit (maks 8) | korelasi piksel vertikal {k:+.3f}")
print("Kesimpulan: perkalian matriks kunci mod 256 mengacak piksel; dengan K^-1 citra kembali utuh.")

# ---------------------------------------------------------------------
# BAGIAN 5 (baris 98-107): Grafik citra asli, terenkripsi, hasil dekripsi, dan dekripsi dengan kunci salah
# ---------------------------------------------------------------------
fig, ax = plt.subplots(1, 4, figsize=(16, 3.8))
for a, (judul, g) in zip(ax, [("Citra asli", citra), ("Terenkripsi: C = K P mod 256", cipher),
                              ("Dekripsi: P = K^-1 C mod 256", dekripsi), ("Dekripsi kunci salah", salah)]):
    a.imshow(g)
    a.set_title(judul)
    a.axis("off")
fig.suptitle(f"Hill cipher citra berwarna, kunci K = {K}", fontweight="bold")
plt.savefig(os.path.join(os.path.dirname(os.path.abspath(__file__)), "grafik_hill_cipher.png"),
            dpi=130, bbox_inches="tight")
plt.show()
