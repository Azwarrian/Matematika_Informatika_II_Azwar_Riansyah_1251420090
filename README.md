# Matfor2Rev
Pengerjaan Matfor yang codingannya diperpendek dan visual grafik dijadikan satu saja

Versi ringkas dari 25 program UAS Matematika Informatika II di repo
[MATFOR-NO-LIBRARY](https://github.com/Azwarrian/MATFOR-NO-LIBRARY) (repo sumber tidak diubah).
Semua hitungan ditulis dengan **Python murni tanpa NumPy**; **matplotlib** hanya dipakai untuk menggambar grafik.

Total kode turun dari ±10.400 baris menjadi ±2.700 baris (75–150 baris per algoritma).

## Isi setiap folder

| File | Isi |
|---|---|
| `main.py` | Kode ringkas: data studi kasus sesuai jurnal → algoritma → hasil → 1 grafik |
| `grafik_*.png` | Satu grafik yang paling menggambarkan hasil algoritma dan mendukung jurnal |
| `output_program.txt` | Salinan teks keluaran `main.py` |

## Cara membaca kode

Setiap `main.py` dibagi menjadi beberapa **BAGIAN**, dan judul tiap bagian menyebut nomor barisnya, misalnya:

```python
# ---------------------------------------------------------------------
# BAGIAN 2 (baris 39-61): Algoritma FCM (pembobot m = 2) dan indeks validitas PCI
# ---------------------------------------------------------------------
```

Artinya baris 39–61 berisi algoritma FCM. Di dalam bagian hanya ada komentar singkat untuk langkah penting
(misalnya `# E-step`, `# M-step`, rumus yang dipakai), bukan penjelasan di setiap baris.
Pola umumnya: **BAGIAN 1** data → **BAGIAN 2–3** rumus/algoritma → **BAGIAN berikutnya** hasil → **BAGIAN terakhir** grafik.

## Cara menjalankan

```bash
pip install -r requirements.txt        # hanya matplotlib
python run_all.py                      # jalankan ke-25 program (±30 detik), grafik & output tersimpan
python run_all.py 05 24                # hanya folder yang diawali 05 dan 24
cd 15_Teori_Bayes && python main.py    # atau satu folder saja (grafik juga tampil di layar)
```

## Daftar algoritma, studi kasus, dan grafik yang dipilih

| No | Folder | Studi kasus (jurnal) | Grafik yang dipilih | Baris |
|---|---|---|---|---|
| 1 | `01_Fuzzy_Gaussian_Mixture_Model` | Segmentasi citra multispektral (Xu dkk., 2019) | Peta segmentasi: citra, ground truth, FGMM tanpa & dengan prior HMRF | 136 |
| 2 | `02_Gaussian_Mixture_Model` | Segmentasi harga rumah (Raditya dkk., 2022) | Sebaran rumah per segmen + elips Gaussian tiap segmen | 134 |
| 3 | `03_PCA` | Pengenalan wajah eigenface (Pratiwi & Harjoko, 2013) | Akurasi pengenalan & variansi tersimpan vs jumlah eigenface | 149 |
| 4 | `04_FCM` | Pengelompokan kab/kota Jawa Timur (Dani dkk., 2022) | Derajat keanggotaan fuzzy tiap wilayah (batang bertumpuk) | 104 |
| 5 | `05_FFT` | Identifikasi suara pria/wanita/anak (Suroqoh & Hariyono, 2026) | Spektrum FFT 3 suara + frekuensi dominan | 107 |
| 6 | `06_DFT` | Watermarking citra dengan DFT (Solikhin dkk., 2022) | Citra asli, ber-watermark (PSNR), logo asli & hasil ekstraksi setelah serangan | 130 |
| 7 | `07_Precision_Recall` | Temu kembali perpustakaan digital ISI (Prabowo, 2021) | Precision & recall tiap kata kunci + rata-rata | 84 |
| 8 | `08_NDFI_NDVI` | Perubahan lahan hijau Kota Bogor (Denih dkk., 2024) | Peta kelas NDVI 2015 & 2020 + peta perubahan lahan hijau | 99 |
| 9 | `09_HNSW` | Pencarian tetangga terdekat (Malkov & Yashunin, 2020) | Perhitungan jarak per query: HNSW vs brute force | 142 |
| 10 | `10_MMR` | Peringkasan berita otomatis (Mustaqhfiri dkk., 2011) | Relevansi tiap kalimat + kalimat yang dipilih MMR vs relevansi saja | 132 |
| 11 | `11_Logaritma` | Perbaikan citra digital gelap (Adhinata dkk., 2020) | Citra sebelum/sesudah transformasi log + histogram | 89 |
| 12 | `12_Eksponensial` | Peramalan penjualan SES (Reskianto dkk., 2023) | Penjualan aktual vs ramalan SES 4 produk | 90 |
| 13 | `13_Matrix_Chain_Multiplication` | Urutan perkalian rantai matriks (Thota dkk., 2025) | Biaya tiap urutan kurung, urutan optimal DP disorot | 115 |
| 14 | `14_Kombinatorial` | Keamanan password (Ritonga dkk., 2025) | Waktu brute force vs panjang password (skala log) | 90 |
| 15 | `15_Teori_Bayes` | Sistem pakar penyakit kulit (Agustin dkk., 2024) | P(penyakit \| gejala) untuk satu pasien contoh | 107 |
| 16 | `16_Teori_Markov` | Perpindahan merek platform streaming (Permatasari & Tarigan, 2024) | Pangsa pasar 36 periode menuju steady state | 75 |
| 17 | `17_Bilangan_Diskrit` | Antrian loket PT KAI Lempuyangan (Suryowati dkk., 2018) | Biaya per jam (loket + menunggu) untuk 1–4 loket | 91 |
| 18 | `18_Bilangan_Continuous` | Estimasi waktu proyek PERT (Mardiani, 2018) | Sebaran durasi proyek + kurva normal, area = P(selesai ≤ tenggat) | 99 |
| 19 | `19_Matriks` | Hill cipher citra berwarna (Sholahudin & Asmunin, 2020) | Citra asli, terenkripsi, didekripsi, dan didekripsi dengan kunci salah | 107 |
| 20 | `20_Eigen` | AHP seleksi beasiswa Bidikmisi (Iflakhah & Hafiyusholeh, 2021) | Bobot kriteria (vektor eigen) + lambda_max, CI, CR | 81 |
| 21 | `21_Strassen` | AlphaTensor / perkalian matriks cepat (Fawzi dkk., 2022) | Banyak perkalian n³ vs Strassen n^2,807 | 115 |
| 22 | `22_Vektor` | Kemiripan dokumen Vector Space Model (Cuaca dkk., 2018) | Matriks kemiripan cosine 21 dokumen (heatmap) | 107 |
| 23 | `23_Eliminasi_Gauss` | Aplikasi SPL eliminasi Gauss (Yusuf dkk., 2024) | Tiga bidang berpotongan di titik solusi (3D) | 91 |
| 24 | `24_Log_Likelihood` | Regresi logistik ketepatan kehadiran (Mukhlis dkk., 2026) | Kenaikan log-likelihood tiap iterasi Newton-Raphson + uji G | 110 |
| 25 | `25_Log_Multivariate` | Deteksi anomali VM multi-tenant (Patil & Kale, 2023) | Data uji + batas keputusan model univariat vs multivariat | 137 |

Tautan lengkap tiap jurnal ada di komentar pembuka setiap `main.py`.

## Penyederhanaan dibanding repo sumber

- Hanya studi kasus jurnal yang dipertahankan; contoh perhitungan manual (BAGIAN A di repo sumber) tidak
  diulang, kecuali di `13` (contoh p = [10, 30, 5, 60, 20]) dan `23` (sistem 3 persamaan) yang memang
  menjadi kasus utamanya.
- Data studi kasus tetap **SIMULASI**. Folder 12, 13, 14, 15, 16, 17, 18, 20, 24 memakai data/seed/rumus yang sama dengan
  repo sumber sehingga angka utamanya sama; folder lain memakai simulasi yang lebih kecil sehingga angkanya sedikit
  berbeda, tetapi kesimpulannya sama.
- Beberapa bagian dibuat lebih sederhana agar mudah dijelaskan:
  - `01` kovarians tiap kelas dibuat diagonal (varians per band) dan citra 60×60 piksel.
  - `02` hanya model GMM (tanpa pembanding K-Means); jumlah klaster tetap dipilih dengan BIC.
  - `03` vektor eigen dicari dengan metode pangkat + deflasi (pengganti metode Jacobi).
  - `06` citra 64×64 dan logo 8×8 bit; pembanding LSB dihapus.
  - `09` tetangga dipilih M terdekat (Algoritma 3 paper) dan data berdimensi 8.
  - `10` satu berita contoh (14 kalimat, ditulis sendiri) dengan stemming sederhana.
  - `25` dua fitur (CPU & jaringan) agar batas keputusan bisa digambar.
- Folder 15 adalah latihan matematika, bukan alat diagnosis medis.
