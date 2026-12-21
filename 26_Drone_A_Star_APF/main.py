# =====================================================================
#  26. DRONE - PERENCANAAN JALUR UAV DENGAN A* + ARTIFICIAL POTENTIAL FIELD (A*-APF)
#  Jurnal : Zhao, J., Zhang, Y., Ning, L., Xiao, X., Bai, C., Zhang, J., & Yang, M. (2026).
#           Adaptive Path Planning of UAV Based on A* Algorithm and Artificial Potential
#           Field Method. Drones, 10(2), 93. https://doi.org/10.3390/drones10020093
#           https://www.mdpi.com/2504-446X/10/2/93   (Scopus Q1, open access CC BY)
#  Teori  : Teori graf (pencarian jalur terpendek A*, f(n) = g(n) + h(n), jarak Euclid)
#           + medan potensial buatan (gradien fungsi potensial, gaya tarik & tolak)
#           + fungsi sigmoid untuk gain adaptif.
#  Kasus  : drone terbang dari (0, 0) ke (200, 200) m di area 200 x 200 m berisi rintangan
#           (peta rintangan SIMULASI, ukuran peta & titik awal/tujuan sama dengan jurnal)
#  Library: Python murni (math, heapq) + matplotlib untuk grafik. TANPA NumPy.
# =====================================================================
import heapq
import math
import os

import matplotlib.pyplot as plt

# ---------------------------------------------------------------------
# BAGIAN 1 (baris 23-35): Peta 200 x 200 m, rintangan lingkaran (x, y, jari-jari), parameter
# ---------------------------------------------------------------------
S = 10.0                                         # 1 satuan hitung = 10 m (agar gaya seimbang)
AWAL, TUJUAN = (0.0, 0.0), (20.0, 20.0)          # (0,0) m -> (200,200) m seperti jurnal
RINTANGAN = [(4.0, 6.0, 1.4), (6.5, 2.5, 1.0), (16.5, 6.0, 1.5), (6.0, 16.0, 1.5),
             (16.5, 17.0, 1.0), (3.0, 11.0, 1.0), (11.0, 3.5, 1.0)]
# dinding berbentuk "L" yang sudut dalamnya menghadap drone -> jebakan minimum lokal APF
RINTANGAN += [(x, 13.5, 0.9) for x in (8.5, 9.7, 10.9, 12.1, 13.3)]
RINTANGAN += [(13.5, y, 0.9) for y in (8.5, 9.7, 10.9, 12.1)]
LANGKAH_GRID = 0.5                               # jarak antar simpul graf = 5 m
AMAN = 0.3                                       # margin keselamatan 3 m di sekitar rintangan
D0 = 1.5                                         # radius pengaruh gaya tolak d_0 = 15 m
KA_MIN, KA_MAX = 0.4, 1.2                        # rentang gain tarik k_a (Tabel A1 jurnal)
KR_MIN, KR_MAX = 0.6, 3.0                        # rentang gain tolak k_r (Tabel A1 jurnal)
KD, DT, V_MAKS, PANDANG = 2.0, 0.1, 0.8, 2.0     # redaman K_d, langkah waktu, kecepatan maks, jarak pandang


# ---------------------------------------------------------------------
# BAGIAN 2 (baris 41-70): Algoritma A* pada graf grid 8-tetangga, f(n) = g(n) + h(n), h = jarak Euclid
# ---------------------------------------------------------------------
def jarak_rintangan(x, y):
    """Jarak terdekat dari titik (x, y) ke permukaan rintangan, dan pusat rintangan itu."""
    return min((math.hypot(x - cx, y - cy) - r, (cx, cy)) for cx, cy, r in RINTANGAN)


def a_star(awal, tujuan):
    n = round(20 / LANGKAH_GRID)                 # simpul (i, j) <-> titik (i*0.5, j*0.5)
    bebas = lambda i, j: 0 <= i <= n and 0 <= j <= n and \
        jarak_rintangan(i * LANGKAH_GRID, j * LANGKAH_GRID)[0] > AMAN
    s = (round(awal[0] / LANGKAH_GRID), round(awal[1] / LANGKAH_GRID))
    t = (round(tujuan[0] / LANGKAH_GRID), round(tujuan[1] / LANGKAH_GRID))
    h = lambda a: math.hypot(a[0] - t[0], a[1] - t[1]) * LANGKAH_GRID
    g, asal, terbuka, dikunjungi = {s: 0.0}, {}, [(h(s), s)], 0
    while terbuka:
        _, u = heapq.heappop(terbuka)            # ambil simpul dengan f terkecil
        dikunjungi += 1
        if u == t:
            break
        for di in (-1, 0, 1):
            for dj in (-1, 0, 1):
                v = (u[0] + di, u[1] + dj)
                if (di or dj) and bebas(*v) and bebas(u[0] + di, u[1]) and bebas(u[0], u[1] + dj):
                    g_baru = g[u] + math.hypot(di, dj) * LANGKAH_GRID    # biaya 1 atau sqrt(2)
                    if g_baru < g.get(v, math.inf):
                        g[v], asal[v] = g_baru, u
                        heapq.heappush(terbuka, (g_baru + h(v), v))      # f = g + h
    jalur = [t]
    while jalur[-1] != s:
        jalur.append(asal[jalur[-1]])
    return [(i * LANGKAH_GRID, j * LANGKAH_GRID) for i, j in reversed(jalur)], dikunjungi


# ---------------------------------------------------------------------
# BAGIAN 3 (baris 76-81): Pangkas simpul segaris -> waypoint (titik belok) jalur A*
# ---------------------------------------------------------------------
def pangkas(jalur):
    wp = [jalur[0]]
    for a, b, c in zip(jalur, jalur[1:], jalur[2:]):
        if (b[0] - a[0], b[1] - a[1]) != (c[0] - b[0], c[1] - b[1]):   # arah berubah = titik belok
            wp.append(b)
    return wp + [jalur[-1]]


# ---------------------------------------------------------------------
# BAGIAN 4 (baris 87-132): APF: gaya tarik + gaya tolak, gain adaptif sigmoid, u = -grad U - K_d v
# ---------------------------------------------------------------------
sigmoid = lambda x: 1 / (1 + math.exp(-x))


def titik_pandang(p, wp, s_lama):
    """Titik referensi r(s*): proyeksi drone ke jalur A* lalu maju sejauh PANDANG."""
    ruas, s_total, terbaik = [], 0.0, (math.inf, s_lama)
    for a, b in zip(wp, wp[1:]):
        L = math.dist(a, b)
        t = max(0.0, min(1.0, ((p[0] - a[0]) * (b[0] - a[0]) + (p[1] - a[1]) * (b[1] - a[1])) / L ** 2))
        q = (a[0] + t * (b[0] - a[0]), a[1] + t * (b[1] - a[1]))
        if s_total + t * L >= s_lama - 1e-9:                     # proyeksi hanya boleh maju
            terbaik = min(terbaik, (math.dist(p, q), s_total + t * L))
        ruas.append((a, b, s_total, L))
        s_total += L
    s = min(terbaik[1] + PANDANG, s_total)
    for a, b, s0, L in ruas:
        if s <= s0 + L + 1e-9:
            t = (s - s0) / L
            return (a[0] + t * (b[0] - a[0]), a[1] + t * (b[1] - a[1])), terbaik[1]
    return wp[-1], terbaik[1]


def terbang_apf(wp=None, maks_langkah=6000):
    """wp=None -> APF murni (ditarik langsung ke tujuan); wp=waypoint A* -> A*-APF."""
    p, v, s, jejak = AWAL, (0.0, 0.0), 0.0, [AWAL]
    for _ in range(maks_langkah):
        target, s = (TUJUAN, s) if wp is None else titik_pandang(p, wp, s)
        dg = math.dist(p, TUJUAN)
        d, (ox, oy) = jarak_rintangan(*p)
        ka = KA_MIN + (KA_MAX - KA_MIN) * sigmoid(4 * (dg / (dg + D0) - 0.5))   # jauh -> tarik kuat
        kr = KR_MIN + (KR_MAX - KR_MIN) * sigmoid(4 * (D0 / (d + D0) - 0.5))    # dekat -> tolak kuat
        fx, fy = ka * (target[0] - p[0]), ka * (target[1] - p[1])               # -grad U_a
        if d < D0:                                                              # -grad U_r
            jo = math.hypot(p[0] - ox, p[1] - oy)
            besar = kr * (1 / d - 1 / D0) / d ** 2
            fx, fy = fx + besar * (p[0] - ox) / jo, fy + besar * (p[1] - oy) / jo
        ux, uy = fx - KD * v[0], fy - KD * v[1]                                  # u = -grad U - K_d v
        v = (v[0] + ux * DT, v[1] + uy * DT)
        laju = math.hypot(*v)
        if laju > V_MAKS:
            v = (v[0] * V_MAKS / laju, v[1] * V_MAKS / laju)
        p = (p[0] + v[0] * DT, p[1] + v[1] * DT)                                # p(t+1) = p(t) + v dt
        jejak.append(p)
        if math.dist(p, TUJUAN) < 0.1 or (len(jejak) > 300 and math.dist(p, jejak[-300]) < 0.05):
            break                                # sampai tujuan, atau diam di tempat (macet)
    return jejak


# ---------------------------------------------------------------------
# BAGIAN 5 (baris 138-167): Jalankan A*, APF murni, A*-APF lalu bandingkan panjang & kehalusan jalur
# ---------------------------------------------------------------------
def panjang(j):
    return sum(math.dist(a, b) for a, b in zip(j, j[1:])) * S


def total_belok(j, ruas=0.5):
    """Jumlah perubahan arah (derajat) setelah jalur dicuplik ulang tiap 5 m (adil untuk semua jalur)."""
    pilih = [j[0]]
    for q in j[1:]:
        while math.dist(q, pilih[-1]) >= ruas:
            a, t = pilih[-1], ruas / math.dist(q, pilih[-1])
            pilih.append((a[0] + t * (q[0] - a[0]), a[1] + t * (q[1] - a[1])))
    arah = [math.atan2(b[1] - a[1], b[0] - a[0]) for a, b in zip(pilih, pilih[1:])]
    return sum(abs(math.degrees((b - a + math.pi) % (2 * math.pi) - math.pi)) for a, b in zip(arah, arah[1:]))


jalur_astar, n_kunjung = a_star(AWAL, TUJUAN)
wp = pangkas(jalur_astar)
apf = terbang_apf()
astar_apf = terbang_apf(wp)
sampai = lambda j: math.dist(j[-1], TUJUAN) < 0.1
aman = lambda j: min(jarak_rintangan(*q)[0] for q in j) * S
print(f"A*        : {len(jalur_astar)} simpul jalur, {n_kunjung} simpul diperiksa, {len(wp)} waypoint setelah dipangkas")
for nama, j in [("A* (grid)", jalur_astar), ("A*-APF", astar_apf)]:
    print(f"{nama:10s}: sampai tujuan, panjang = {panjang(j):5.1f} m, total belok = {total_belok(j):5.1f} derajat, "
          f"jarak terdekat ke rintangan = {aman(j):.2f} m")
print(f"APF murni : {'sampai' if sampai(apf) else 'MACET (minimum lokal)'} di ({apf[-1][0] * S:.1f}, "
      f"{apf[-1][1] * S:.1f}) m, sisa jarak ke tujuan = {math.dist(apf[-1], TUJUAN) * S:.1f} m")
print(f"Garis lurus awal-tujuan = {math.dist(AWAL, TUJUAN) * S:.1f} m; A*-APF = "
      f"{panjang(astar_apf) / panjang(jalur_astar) * 100:.1f}% panjang A*, total belok turun "
      f"{100 - total_belok(astar_apf) / total_belok(jalur_astar) * 100:.1f}%")

# ---------------------------------------------------------------------
# BAGIAN 6 (baris 172-195): Grafik peta: rintangan, jalur A*, waypoint, lintasan A*-APF, APF macet
# ---------------------------------------------------------------------
fig, ax = plt.subplots(figsize=(7.6, 7.6))
for cx, cy, r in RINTANGAN:
    ax.add_patch(plt.Circle((cx * S, cy * S), r * S, color="#7a7a7a"))
    ax.add_patch(plt.Circle((cx * S, cy * S), (r + AMAN) * S, fill=False, ls=":", color="#7a7a7a"))
xy = lambda j: ([q[0] * S for q in j], [q[1] * S for q in j])
ax.plot(*xy(jalur_astar), "--", color="#257de0", lw=1.4, label=f"A* grid ({panjang(jalur_astar):.0f} m, "
        f"belok {total_belok(jalur_astar):.0f} derajat)")
ax.plot(*xy(wp), "o", color="#257de0", ms=5, label=f"Waypoint A* setelah dipangkas ({len(wp)})")
ax.plot(*xy(astar_apf), color="#1a9e5c", lw=2.6, label=f"A*-APF ({panjang(astar_apf):.0f} m, "
        f"belok {total_belok(astar_apf):.0f} derajat)")
ax.plot(*xy(apf), color="#d03b3b", lw=2, label="APF murni (terjebak minimum lokal)")
ax.plot(apf[-1][0] * S, apf[-1][1] * S, "x", color="#d03b3b", ms=12, mew=3)
ax.plot(0, 0, "s", color="black", ms=9)
ax.plot(200, 200, "*", color="#e0a800", ms=18, mec="black")
ax.text(4, -9, "Awal (0, 0)")
ax.text(150, 205, "Tujuan (200, 200)")
ax.set_xlim(-12, 212), ax.set_ylim(-14, 214), ax.set_aspect("equal")
ax.set_xlabel("x (m)"), ax.set_ylabel("y (m)")
ax.set_title("Jalur drone: A* (global) + medan potensial buatan (lokal)", fontweight="bold")
ax.legend(loc="upper left", fontsize=8.5, framealpha=0.95)
ax.grid(alpha=0.25)
plt.savefig(os.path.join(os.path.dirname(os.path.abspath(__file__)), "grafik_jalur_drone.png"),
            dpi=130, bbox_inches="tight")
plt.show()
