# Matematika Informatika II Azwar Riansyah 1251420090 
## Isi setiap folder

| File | Isi |
|---|---|
| `main.py` | Kode ringkas: data studi kasus sesuai jurnal → algoritma → hasil → 1 grafik |
| `grafik_*.png` | Satu grafik yang paling menggambarkan hasil algoritma dan mendukung jurnal |
| `output_program.txt` | Salinan teks keluaran `main.py` |
| `perhitungan_manual.pdf` | Perhitungan manual langkah demi langkah dengan contoh kecil (Azwar Riansyah, 3D 1251420090) |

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
cd 15_Teori_Bayes && python main.py    # jalankan satu folder; grafik tampil dan tersimpan di folder itu
```

## Perhitungan manual

Setiap folder berisi `perhitungan_manual.pdf` dengan format: nama dan kelas/NIM di atas, judul, contoh soal,
lalu langkah pengerjaan beserta rumus dan angkanya. Contoh yang dipakai sengaja kecil agar bisa dihitung
dengan tangan atau kalkulator; beberapa memakai data yang sama persis dengan program.

| No | Contoh perhitungan manual |
|---|---|
| 01 | 4 piksel (1 band), 2 kelas: $d_{ij}$, keanggotaan fuzzy $u_{ij}$, pusat & varians baru, prior HMRF mengubah label |
| 02 | 6 harga rumah, 2 segmen: E-step, M-step, log-likelihood, pemilihan K dengan BIC |
| 03 | 3 foto 4 piksel: wajah rata-rata, $L = AA^T$, iterasi daya, eigenface, pengenalan foto uji |
| 04 | 4 wilayah, 2 indikator: pusat klaster, jarak, fungsi objektif, keanggotaan baru, PCI |
| 05 | Sinyal 4 sampel: DFT langsung vs FFT butterfly, frekuensi dominan 200 Hz |
| 06 | Citra 4×4: DFT 2-D, sisip 1 bit di magnitudo, invers DFT, ekstraksi, PSNR |
| 07 | 10 dokumen: TP/FP/FN, precision, recall, F1, pengaruh ambang, rata-rata kata kunci |
| 08 | Citra 3×3 tahun 2015 & 2020: NDVI tiap piksel, kelas, luas, perubahan lahan hijau |
| 09 | 8 titik: undian lapisan, penyisipan, graf 2 lapisan, pencarian greedy vs brute force |
| 10 | Berita 5 kalimat: TF-IDF, cosine, MMR λ = 0,7 vs relevansi saja |
| 11 | Citra 3×3 gelap: konstanta c, transformasi log tiap piksel, rata-rata & kontras |
| 12 | Penjualan kasur 6 bulan (data program), α = 0,3: ramalan, MAD, MSE, MAPE |
| 13 | p = [10, 30, 5, 60, 20] (contoh jurnal): tabel m dan s, kurung optimal 8 500 perkalian |
| 14 | Banyak password n^L, waktu brute force, entropi, permutasi, kombinasi, inklusi-eksklusi |
| 15 | Nilai Bayes 5 langkah (72,80%, sama dengan program) + posterior 3 penyakit × 4 gejala |
| 16 | 3 platform streaming: π(1), π(2), steady state dengan substitusi |
| 17 | Data kedatangan program: uji Poisson chi-kuadrat, M/M/1 dan M/M/2, biaya optimal 2 loket |
| 18 | 11 aktivitas proyek (data program): t_e, varians, jalur kritis, Z, peluang 85,84% |
| 19 | Kunci [[3,2],[5,7]]: Euclid diperluas, K⁻¹ mod 256, enkripsi & dekripsi satu pasang piksel |
| 20 | Matriks AHP jurnal: normalisasi, bobot, λ_max, CI, CR, skor pendaftar |
| 21 | Matriks 2×2: M1–M7 Strassen vs cara biasa, tabel jumlah perkalian |
| 22 | 4 abstrak: TF, DF, IDF, bobot, cosine, tingkat kemiripan |
| 23 | Sistem 3 persamaan (data program): eliminasi maju, substitusi balik, solusi (2, 3, 4) |
| 24 | 16 mahasiswa, 1 prediktor: iterasi Newton-Raphson, uji G, uji Wald, odds ratio |
| 25 | 5 VM latih: rata-rata, kovarians, invers, log p univariat vs multivariat untuk 3 VM |
| 26 | Grid 4×4: iterasi A* (f = g + h), jalur & waypoint, satu langkah APF (gain sigmoid, gaya tarik/tolak, posisi baru), minimum lokal |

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
| 26 | `26_Drone_A_Star_APF` | Jalur drone dengan A* + Artificial Potential Field (Zhao dkk., *Drones* 2026, Scopus Q1) | Peta 200×200 m: jalur A*, lintasan A*-APF, APF murni macet di minimum lokal | 195 |

Tautan lengkap tiap jurnal ada di komentar pembuka setiap `main.py`.
