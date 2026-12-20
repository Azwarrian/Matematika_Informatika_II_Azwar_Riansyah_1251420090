# =====================================================================
#  05. FAST FOURIER TRANSFORM (FFT) RADIX-2 COOLEY-TUKEY
#  Jurnal : Suroqoh, K. F., & Hariyono, J. (2026). Sistem Identifikasi Suara
#           Berbasis Analisis Sinyal Wicara Menggunakan Algoritma Fast Fourier
#           Transform. Transmisi, 28(3), 133-139.
#           https://ejournal.undip.ac.id/index.php/transmisi/article/view/74120
#  Kasus  : identifikasi suara pria / wanita / anak dari frekuensi dominan
#           30 rekaman suara SINTETIS (fs = 8000 Hz, N = 4096 sampel)
#  Library: Python murni (math, cmath, random, time) + matplotlib. TANPA NumPy.
# =====================================================================
import cmath
import math
import os
import random
import time

import matplotlib.pyplot as plt

# ---------------------------------------------------------------------
# BAGIAN 1 (baris 22-35): Fungsi DFT (definisi, N^2 operasi) dan FFT (butterfly, N log2 N operasi)
# ---------------------------------------------------------------------
def dft(x):
    """X[k] = SUM_n x[n] e^(-j 2 pi k n / N)  -> dihitung langsung dari definisi."""
    N = len(x)
    return [sum(x[n] * cmath.exp(-2j * math.pi * k * n / N) for n in range(N)) for k in range(N)]


def fft(x):
    """FFT rekursif: X[k] = E[k] + W^k O[k],  X[k + N/2] = E[k] - W^k O[k]  (N = pangkat 2)."""
    N = len(x)
    if N == 1:
        return [complex(x[0])]
    E, O = fft(x[0::2]), fft(x[1::2])                  # DFT sampel genap & ganjil
    T = [cmath.exp(-2j * math.pi * k / N) * O[k] for k in range(N // 2)]
    return [E[k] + T[k] for k in range(N // 2)] + [E[k] - T[k] for k in range(N // 2)]


# ---------------------------------------------------------------------
# BAGIAN 2 (baris 41-53): Membuat 30 sinyal suara sintetis (nada dasar F0 + harmonik + noise)
# ---------------------------------------------------------------------
FS, N = 8000, 4096
random.seed(5)
RENTANG_F0 = {"Pria": (85, 155), "Wanita": (175, 245), "Anak": (265, 400)}


def suara(f0):
    """x(t) = SUM_h (1/h) sin(2 pi h f0 t + fase) + noise : suara vokal sederhana."""
    fase = [random.uniform(0, 2 * math.pi) for _ in range(6)]
    return [sum(math.sin(2 * math.pi * h * f0 * n / FS + fase[h - 1]) / h for h in range(1, 7))
            + random.gauss(0, 0.3) for n in range(N)]


rekaman = [(kelas, random.uniform(*RENTANG_F0[kelas])) for kelas in RENTANG_F0 for _ in range(10)]


# ---------------------------------------------------------------------
# BAGIAN 3 (baris 59-86): FFT tiap rekaman -> frekuensi dominan -> klasifikasi pria/wanita/anak
# ---------------------------------------------------------------------
def frekuensi_dominan(x):
    """Bin k dengan |X[k]| terbesar (rentang suara 60-600 Hz), frekuensinya f_k = k fs / N."""
    X = fft(x)
    k = max(range(int(60 * N / FS), int(600 * N / FS)), key=lambda i: abs(X[i]))
    return k * FS / N, X


def klasifikasi(f):
    return "Pria" if f < 165 else ("Wanita" if f <= 255 else "Anak")


benar, galat, contoh = 0, [], {}
for kelas, f0 in rekaman:
    f, X = frekuensi_dominan(suara(f0))
    benar += klasifikasi(f) == kelas
    galat.append(abs(f - f0))
    contoh.setdefault(kelas, (f, X))                    # simpan 1 contoh per kelas untuk grafik
print(f"{len(rekaman)} rekaman, fs = {FS} Hz, N = {N}, resolusi frekuensi fs/N = {FS / N:.2f} Hz")
print("Aturan: f dominan < 165 Hz = Pria, 165-255 Hz = Wanita, > 255 Hz = Anak")
print(f"Rata-rata selisih f dominan vs F0 sebenarnya = {sum(galat) / len(galat):.2f} Hz")
print(f"Akurasi identifikasi = {benar}/{len(rekaman)} = {benar / len(rekaman) * 100:.1f}%")

# cek FFT = DFT dan bandingkan kecepatannya (N = 1024 agar DFT tidak terlalu lama)
x = suara(200)[:1024]
t0 = time.perf_counter(); Xd = dft(x); t_dft = time.perf_counter() - t0
t0 = time.perf_counter(); Xf = fft(x); t_fft = time.perf_counter() - t0
print(f"N = 1024: selisih maks FFT vs DFT = {max(abs(a - b) for a, b in zip(Xd, Xf)):.1e} | "
      f"waktu DFT {t_dft * 1000:.0f} ms, FFT {t_fft * 1000:.1f} ms ({t_dft / t_fft:.0f}x lebih cepat)")

# ---------------------------------------------------------------------
# BAGIAN 4 (baris 91-107): Grafik spektrum |X(f)| satu suara pria, wanita, dan anak
# ---------------------------------------------------------------------
fig, ax = plt.subplots(3, 1, figsize=(9, 6.5), sharex=True)
batas = int(1000 * N / FS)                              # tampilkan 0 - 1000 Hz
frek = [k * FS / N for k in range(batas)]
for a, kelas, w in zip(ax, RENTANG_F0, ["#257de0", "#f47230", "#00b894"]):
    f, X = contoh[kelas]
    a.plot(frek, [abs(X[k]) for k in range(batas)], color=w, lw=1.2)
    a.axvline(f, color="black", ls="--", lw=1)
    a.text(f + 10, max(abs(X[k]) for k in range(batas)) * 0.8,
           f"f dominan = {f:.1f} Hz -> {klasifikasi(f)}", fontsize=9)
    a.set_ylabel(f"|X(f)|\n{kelas}")
    a.grid(alpha=0.3)
ax[-1].set_xlabel("Frekuensi (Hz)")
ax[0].set_title("Spektrum FFT suara: puncak pertama (nada dasar) membedakan pria, wanita, anak",
                fontweight="bold")
plt.savefig(os.path.join(os.path.dirname(os.path.abspath(__file__)), "grafik_spektrum_fft.png"),
            dpi=130, bbox_inches="tight")
plt.show()
