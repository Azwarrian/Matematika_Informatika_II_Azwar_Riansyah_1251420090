# =====================================================================
#  06. DISCRETE FOURIER TRANSFORM (DFT) 2 DIMENSI - WATERMARKING CITRA
#  Jurnal : Solikhin dkk. (2022). Analisis Watermarking Menggunakan Metode
#           Discrete Cosine Transform (DCT) dan Discrete Fourier Transform
#           (DFT). Jurnal Sistem Cerdas, 5(3), 155-170.
#           https://apic.id/jurnal/index.php/jsc/article/view/192
#  Kasus  : menyisipkan logo biner 8x8 (64 bit) ke citra 64x64 lewat magnitudo
#           koefisien DFT frekuensi tengah, lalu diuji dengan serangan (SIMULASI)
#  Library: Python murni (math, cmath, random) + matplotlib. TANPA NumPy.
# =====================================================================
import cmath
import math
import os
import random

import matplotlib.pyplot as plt

# ---------------------------------------------------------------------
# BAGIAN 1 (baris 21-42): DFT 2-D = DFT tiap baris lalu tiap kolom (dihitung cepat dengan FFT)
# ---------------------------------------------------------------------
def fft(x):
    """DFT 1-D X[k] = SUM_n x[n] e^(-j 2 pi k n / N), dihitung dengan FFT radix-2 rekursif."""
    N = len(x)
    if N == 1:
        return [complex(x[0])]
    E, O = fft(x[0::2]), fft(x[1::2])
    T = [cmath.exp(-2j * math.pi * k / N) * O[k] for k in range(N // 2)]
    return [E[k] + T[k] for k in range(N // 2)] + [E[k] - T[k] for k in range(N // 2)]


def dft2(f):
    """F(u,v) = SUM_x SUM_y f(x,y) e^(-j 2 pi (ux/M + vy/N))."""
    baris = [fft(b) for b in f]
    kolom = [fft(list(k)) for k in zip(*baris)]
    return [list(b) for b in zip(*kolom)]


def idft2(F):
    """Invers: f = conj(DFT2(conj(F))) / (M N); bagian real dibulatkan ke piksel 0..255."""
    G = dft2([[z.conjugate() for z in b] for b in F])
    MN = len(F) * len(F[0])
    return [[min(max(round(z.real / MN), 0), 255) for z in b] for b in G]


# ---------------------------------------------------------------------
# BAGIAN 2 (baris 48-56): Citra host 64x64 dan logo watermark 8x8 (data simulasi)
# ---------------------------------------------------------------------
N = 64
random.seed(6)
citra = [[min(255, max(0, round(90 + 60 * math.sin(x / 9) * math.cos(y / 11) + 1.2 * y
                                + (70 if (x - 40) ** 2 + (y - 22) ** 2 < 150 else 0)
                                + random.gauss(0, 8)))) for x in range(N)] for y in range(N)]
LOGO = ["00111100", "01000010", "10100101", "10000001",
        "10100101", "10011001", "01000010", "00111100"]          # logo wajah tersenyum
bit = [int(c) for b in LOGO for c in b]
posisi = [(6 + 3 * i, 6 + 3 * j) for i in range(8) for j in range(8)]   # 64 koefisien frek. tengah


# ---------------------------------------------------------------------
# BAGIAN 3 (baris 62-87): Sisipkan & ekstraksi watermark pada magnitudo DFT (fase tidak diubah)
# ---------------------------------------------------------------------
def rata_tetangga(F, u, v):
    return sum(abs(F[u + a][v + b]) for a in (-1, 0, 1) for b in (-1, 0, 1) if a or b) / 8


def sisipkan(f, bit, delta=1000):
    """|F'(u,v)| = rata-rata |F| 8 tetangga + delta * s, s = +1 (bit 1) atau -1 (bit 0)."""
    F = dft2(f)
    for (u, v), b in zip(posisi, bit):
        mag = max(rata_tetangga(F, u, v) + delta * (1 if b else -1), 0)
        F[u][v] = cmath.rect(mag, cmath.phase(F[u][v]))            # magnitudo baru, fase tetap
        F[-u][-v] = F[u][v].conjugate()                             # simetri konjugat -> citra real
    return idft2(F)


def ekstraksi(g):
    """bit = 1 jika |F(u,v)| > rata-rata |F| tetangganya (tidak perlu citra asli)."""
    F = dft2(g)
    return [int(abs(F[u][v]) > rata_tetangga(F, u, v)) for u, v in posisi]


def korelasi(a, b):
    """r = SUM (a-abar)(b-bbar) / sqrt(SUM (a-abar)^2 SUM (b-bbar)^2), 1 = sama persis."""
    ma, mb = sum(a) / len(a), sum(b) / len(b)
    atas = sum((x - ma) * (y - mb) for x, y in zip(a, b))
    bawah = math.sqrt(sum((x - ma) ** 2 for x in a) * sum((y - mb) ** 2 for y in b))
    return atas / bawah if bawah else 0.0


# ---------------------------------------------------------------------
# BAGIAN 4 (baris 93-110): Ukur kualitas (PSNR) dan ketahanan watermark terhadap serangan
# ---------------------------------------------------------------------
wm = sisipkan(citra, bit)
mse = sum((a - b) ** 2 for ra, rb in zip(citra, wm) for a, b in zip(ra, rb)) / N ** 2
psnr = 10 * math.log10(255 ** 2 / mse)
print(f"Citra 64x64, watermark 8x8 = 64 bit, PSNR = {psnr:.2f} dB (>= 30 dB: tidak terlihat mata)")
klip = lambda v: min(max(round(v), 0), 255)
serangan = {
    "Tanpa serangan": wm,
    "Noise Gaussian (sd 5)": [[klip(p + random.gauss(0, 5)) for p in b] for b in wm],
    "Kecerahan +30": [[klip(p + 30) for p in b] for b in wm],
    "Geser (5, 7) piksel": [[wm[(y - 5) % N][(x - 7) % N] for x in range(N)] for y in range(N)],
    "Blur rata-rata 3x3": [[klip(sum(wm[(y + a) % N][(x + b) % N] for a in (-1, 0, 1) for b in (-1, 0, 1)) / 9)
                            for x in range(N)] for y in range(N)],
}
hasil = {}
print("Korelasi watermark asli vs hasil ekstraksi (1 = sama persis):")
for nama, g in serangan.items():
    hasil[nama] = ekstraksi(g)
    print(f"  {nama:24s}: r = {korelasi(bit, hasil[nama]):.4f}")

# ---------------------------------------------------------------------
# BAGIAN 5 (baris 115-130): Grafik citra asli, citra ber-watermark, logo asli, dan logo hasil ekstraksi
# ---------------------------------------------------------------------
logo2d = lambda b: [b[i * 8:(i + 1) * 8] for i in range(8)]
panel = [("Citra asli", citra, "gray"), (f"Ber-watermark DFT\nPSNR {psnr:.1f} dB", wm, "gray"),
         ("Logo watermark asli", logo2d(bit), "Greys"),
         (f"Ekstraksi setelah noise\nr = {korelasi(bit, hasil['Noise Gaussian (sd 5)']):.3f}",
          logo2d(hasil["Noise Gaussian (sd 5)"]), "Greys"),
         (f"Ekstraksi setelah digeser\nr = {korelasi(bit, hasil['Geser (5, 7) piksel']):.3f}",
          logo2d(hasil["Geser (5, 7) piksel"]), "Greys")]
fig, ax = plt.subplots(1, 5, figsize=(15, 3.6))
for a, (judul, data, cmap) in zip(ax, panel):
    a.imshow(data, cmap=cmap, vmin=0, vmax=255 if cmap == "gray" else 1)
    a.set_title(judul, fontsize=10)
    a.axis("off")
fig.suptitle("Watermarking DFT: tidak terlihat dan tetap terbaca setelah citra diserang", fontweight="bold")
plt.savefig(os.path.join(os.path.dirname(os.path.abspath(__file__)), "grafik_watermark_dft.png"),
            dpi=130, bbox_inches="tight")
plt.show()
