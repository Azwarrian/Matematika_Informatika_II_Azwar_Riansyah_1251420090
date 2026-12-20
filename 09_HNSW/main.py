# =====================================================================
#  09. HIERARCHICAL NAVIGABLE SMALL WORLD (HNSW)
#  Jurnal : Malkov, Yu. A., & Yashunin, D. A. (2020). Efficient and Robust
#           Approximate Nearest Neighbor Search Using Hierarchical Navigable
#           Small World Graphs. IEEE TPAMI, 42(4), 824-836.
#           https://arxiv.org/abs/1603.09320
#  Kasus  : mencari 10 vektor terdekat (seperti vector database / rekomendasi)
#           pada 500-4000 vektor berdimensi 8 (data SIMULASI)
#  Library: Python murni (math, random, heapq) + matplotlib. TANPA NumPy.
# =====================================================================
import heapq
import math
import os
import random

import matplotlib.pyplot as plt


# ---------------------------------------------------------------------
# BAGIAN 1 (baris 22-32): Struktur HNSW: graf berlapis, lapisan atas jarang, lapisan 0 berisi semua titik
# ---------------------------------------------------------------------
class HNSW:
    def __init__(self, M=8, ef_konstruksi=40):
        self.M, self.ef_k = M, ef_konstruksi
        self.mL = 1 / math.log(M)          # lapisan maks l = floor(-ln(U) * mL), P(l >= k) = M^-k
        self.data, self.graf = [], []      # graf[lapisan][titik] = daftar tetangga
        self.masuk, self.puncak = None, -1  # entry point & lapisan teratas
        self.hitung = 0                    # banyak perhitungan jarak (ukuran biaya)

    def jarak(self, a, b):
        self.hitung += 1
        return sum((x - y) ** 2 for x, y in zip(a, b))         # jarak Euclid kuadrat

    # -----------------------------------------------------------------
    # BAGIAN 2 (baris 37-56): Pencarian di satu lapisan (beam search, daftar kandidat sebesar ef)
    # -----------------------------------------------------------------
    def cari_lapisan(self, q, awal, ef, lap):
        dikunjungi = set(awal)
        kandidat = [(self.jarak(q, self.data[e]), e) for e in awal]   # antrean terdekat dulu
        heapq.heapify(kandidat)
        hasil = [(-d, e) for d, e in kandidat]                          # ef terbaik (terjauh di atas)
        heapq.heapify(hasil)
        while kandidat:
            d, c = heapq.heappop(kandidat)
            if d > -hasil[0][0]:                  # kandidat sudah lebih jauh dari hasil terjauh: stop
                break
            for e in self.graf[lap][c]:
                if e not in dikunjungi:
                    dikunjungi.add(e)
                    de = self.jarak(q, self.data[e])
                    if len(hasil) < ef or de < -hasil[0][0]:
                        heapq.heappush(kandidat, (de, e))
                        heapq.heappush(hasil, (-de, e))
                        if len(hasil) > ef:
                            heapq.heappop(hasil)
        return sorted((-d, e) for d, e in hasil)

    # -----------------------------------------------------------------
    # BAGIAN 3 (baris 61-86): Menyisipkan titik baru (undian lapisan, cari tetangga, sambungkan 2 arah)
    # -----------------------------------------------------------------
    def sisipkan(self, x):
        i = len(self.data)
        self.data.append(x)
        l = int(-math.log(1 - random.random()) * self.mL)               # undian lapisan maksimum
        while len(self.graf) <= l:
            self.graf.append({})
        for lap in range(l + 1):
            self.graf[lap][i] = []
        if self.masuk is None:
            self.masuk, self.puncak = i, l
            return
        ep = [self.masuk]
        for lap in range(self.puncak, l, -1):                           # turun dengan greedy (ef = 1)
            ep = [self.cari_lapisan(x, ep, 1, lap)[0][1]]
        for lap in range(min(l, self.puncak), -1, -1):
            W = self.cari_lapisan(x, ep, self.ef_k, lap)
            self.graf[lap][i] = [e for _, e in W[:self.M]]               # M tetangga terdekat
            m_maks = 2 * self.M if lap == 0 else self.M
            for e in self.graf[lap][i]:                                  # sambungan balik
                self.graf[lap][e].append(i)
                if len(self.graf[lap][e]) > m_maks:                      # pangkas sambungan berlebih
                    self.graf[lap][e].sort(key=lambda t: self.jarak(self.data[e], self.data[t]))
                    del self.graf[lap][e][m_maks:]
            ep = [e for _, e in W]
        if l > self.puncak:
            self.masuk, self.puncak = i, l

    # -----------------------------------------------------------------
    # BAGIAN 4 (baris 91-95): Mencari k tetangga terdekat: greedy dari lapisan teratas, lalu lapisan 0
    # -----------------------------------------------------------------
    def cari(self, q, k=10, ef=40):
        ep = [self.masuk]
        for lap in range(self.puncak, 0, -1):
            ep = [self.cari_lapisan(q, ep, 1, lap)[0][1]]
        return [e for _, e in self.cari_lapisan(q, ep, max(ef, k), 0)[:k]]


# ---------------------------------------------------------------------
# BAGIAN 5 (baris 101-122): Uji: bandingkan HNSW dengan brute force (hitung jarak ke semua titik)
# ---------------------------------------------------------------------
random.seed(9)
D, K, Q = 8, 10, 100
daftar_N = [500, 1000, 2000, 4000]
semua = [[random.random() for _ in range(D)] for _ in range(max(daftar_N))]
query = [[random.random() for _ in range(D)] for _ in range(Q)]
biaya, recall = [], []
for N in daftar_N:
    indeks = HNSW()
    for x in semua[:N]:
        indeks.sisipkan(x)
    indeks.hitung, benar = 0, 0
    for q in query:
        hasil = indeks.cari(q, K)
        asli = sorted(range(N), key=lambda i: sum((a - b) ** 2 for a, b in zip(q, semua[i])))[:K]
        benar += len(set(hasil) & set(asli))                         # recall@10
    biaya.append(indeks.hitung / Q)
    recall.append(benar / (Q * K) * 100)
    lapisan = [len(g) for g in indeks.graf]
    print(f"N = {N:4d}: jarak dihitung per query HNSW = {biaya[-1]:6.1f} (brute force {N}), "
          f"recall@10 = {recall[-1]:5.1f}% | titik per lapisan {lapisan}")
print("Kesimpulan: HNSW hanya menghitung jarak ke sebagian kecil vektor, sehingga pencarian")
print("tetap cepat walau data bertambah besar, dengan recall yang tinggi.")

# ---------------------------------------------------------------------
# BAGIAN 6 (baris 127-142): Grafik banyak perhitungan jarak per query: HNSW vs brute force
# ---------------------------------------------------------------------
fig, ax = plt.subplots(figsize=(8, 4.8))
ax.plot(daftar_N, daftar_N, marker="s", color="gray", lw=2, label="brute force (cek semua vektor)")
ax.plot(daftar_N, biaya, marker="o", color="#257de0", lw=2, label="HNSW")
for n, b, r in zip(daftar_N, biaya, recall):
    ax.annotate(f"{b:.0f} jarak\nrecall {r:.0f}%", (n, b), textcoords="offset points", xytext=(0, -30),
                ha="center", fontsize=9, color="#257de0")
ax.set_ylim(-700, 4300)
ax.set_yticks(range(0, 4001, 500))
ax.set_xlabel("Banyak vektor di database (N)")
ax.set_ylabel("Perhitungan jarak per query")
ax.set_title("HNSW: biaya pencarian tumbuh jauh lebih lambat daripada brute force", fontweight="bold")
ax.legend()
ax.grid(alpha=0.3)
plt.savefig(os.path.join(os.path.dirname(os.path.abspath(__file__)), "grafik_biaya_hnsw.png"),
            dpi=130, bbox_inches="tight")
plt.show()
