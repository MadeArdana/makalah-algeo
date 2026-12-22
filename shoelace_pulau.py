"""
Menghitung Luas dan Titik Pusat Pulau-Pulau Indonesia
dengan Formula Shoelace sebagai Jumlah Determinan 2x2.

Makalah IF2123 Aljabar Linier dan Geometri 2026/2027.

Inti perhitungan (shoelace, centroid, uji orientasi, point-in-polygon,
proyeksi, Douglas-Peucker) ditulis sendiri hanya dengan numpy.
pyproj dipakai HANYA sebagai pembanding (luas geodesik pada elipsoid WGS84).

Cara pakai:
    python shoelace_pulau.py ne_10m_land.geojson
Keluaran: folder hasil/ berisi tabel CSV dan grafik PNG.
"""
import json
import os
import sys
import time

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

# ---------------------------------------------------------------
# Konstanta elipsoid WGS84
# ---------------------------------------------------------------
A_WGS84 = 6378.137                 # sumbu semi-mayor (km)
F_WGS84 = 1 / 298.257223563        # pepatan
E2 = F_WGS84 * (2 - F_WGS84)       # eksentrisitas kuadrat
E = np.sqrt(E2)
R_AUTHALIC = 6371.0072             # jari-jari bola yang luasnya sama dengan elipsoid (km)

# Pulau yang dianalisis: nama -> titik di dalam pulau (bujur, lintang)
PULAU = {
    "Sumatra":            (101.5, 0.0),
    "Jawa":               (110.5, -7.3),
    "Kalimantan (Borneo)": (114.0, 0.5),
    "Sulawesi":           (120.3, -2.0),
    "Papua (New Guinea)": (140.0, -5.0),
    "Bali":               (115.1, -8.4),
    "Lombok":             (116.3, -8.6),
    "Flores":             (121.0, -8.7),
    "Timor":              (125.0, -9.3),
    "Halmahera":          (127.85, 1.6),
}
# Pulau lintang tinggi sebagai kontrol (untuk melihat efek proyeksi)
KONTROL = {
    "Britania Raya":      (-1.5, 52.5),
    "Greenland":          (-41.0, 72.0),
}


# ===============================================================
# 1. DETERMINAN DAN FORMULA SHOELACE
# ===============================================================
def det2(a, b, c, d):
    """Determinan matriks 2x2 [[a, b], [c, d]] = ad - bc."""
    return a * d - b * c


def det_berurutan(x, y):
    """
    Untuk ring tertutup P0..P(n-1), hitung d_i = det [[x_i, x_{i+1}], [y_i, y_{i+1}]]
    (indeks i+1 diambil modulo n). Dikerjakan secara vektor dengan numpy.
    """
    x1, y1 = np.roll(x, -1), np.roll(y, -1)
    return det2(x, x1, y, y1)


def luas_bertanda(x, y):
    """Formula shoelace: A = 1/2 * sum(d_i). Positif = berlawanan arah jarum jam."""
    return 0.5 * np.sum(det_berurutan(x, y))


def luas_bertanda_loop(x, y):
    """Versi loop eksplisit (untuk verifikasi dan perbandingan waktu)."""
    n = len(x)
    s = 0.0
    for i in range(n):
        j = (i + 1) % n
        s += det2(x[i], x[j], y[i], y[j])
    return 0.5 * s


def centroid_ring(x, y):
    """
    Titik pusat poligon:
        Cx = 1/(6A) * sum (x_i + x_{i+1}) d_i
        Cy = 1/(6A) * sum (y_i + y_{i+1}) d_i
    Mengembalikan (A_bertanda, Cx, Cy).
    """
    d = det_berurutan(x, y)
    A = 0.5 * d.sum()
    cx = np.sum((x + np.roll(x, -1)) * d) / (6 * A)
    cy = np.sum((y + np.roll(y, -1)) * d) / (6 * A)
    return A, cx, cy


def orientasi(x, y):
    """Tanda determinan menentukan orientasi ring."""
    return "CCW" if luas_bertanda(x, y) > 0 else "CW"


def luas_dan_centroid_poligon(rings_xy):
    """
    Poligon = ring luar + nol atau lebih lubang.
    Ring luar dipaksa CCW (luas positif) dan lubang CW (luas negatif),
    sehingga penjumlahan luas bertanda otomatis mengurangkan lubang.
    Centroid gabungan = rata-rata berbobot luas bertanda.
    """
    A_tot, mx, my = 0.0, 0.0, 0.0
    for k, (x, y) in enumerate(rings_xy):
        A, cx, cy = centroid_ring(x, y)
        ingin_positif = (k == 0)
        if (A > 0) != ingin_positif:        # balik orientasi bila perlu
            A = -A
        A_tot += A
        mx += A * cx
        my += A * cy
    return A_tot, mx / A_tot, my / A_tot


# ===============================================================
# 2. UJI TITIK DI DALAM POLIGON (ray casting)
# ===============================================================
def titik_di_dalam(px, py, x, y):
    x1, y1 = np.roll(x, -1), np.roll(y, -1)
    silang = (y > py) != (y1 > py)
    with np.errstate(divide="ignore", invalid="ignore"):
        xi = x + (py - y) * (x1 - x) / (y1 - y)
    return np.count_nonzero(silang & (px < xi)) % 2 == 1


# ===============================================================
# 3. PROYEKSI PETA (bujur, lintang dalam derajat -> km)
# ===============================================================
def q_authalic(phi):
    s = np.sin(phi)
    return (1 - E2) * (s / (1 - E2 * s * s)
                       - (1 / (2 * E)) * np.log((1 - E * s) / (1 + E * s)))


def proj_equal_area_elipsoid(lon, lat):
    """Lambert Cylindrical Equal-Area pada elipsoid WGS84: x = a*lambda, y = a*q/2."""
    lam, phi = np.radians(lon), np.radians(lat)
    return A_WGS84 * lam, A_WGS84 * q_authalic(phi) / 2


def proj_equal_area_bola(lon, lat):
    """Lambert Cylindrical Equal-Area pada bola: x = R*lambda, y = R*sin(phi)."""
    lam, phi = np.radians(lon), np.radians(lat)
    return R_AUTHALIC * lam, R_AUTHALIC * np.sin(phi)


def proj_mercator(lon, lat):
    """Mercator: x = R*lambda, y = R*ln tan(pi/4 + phi/2). Det Jacobian = R^2 sec(phi)."""
    lam, phi = np.radians(lon), np.radians(lat)
    return R_AUTHALIC * lam, R_AUTHALIC * np.log(np.tan(np.pi / 4 + phi / 2))


def proj_plate_carree(lon, lat):
    """Plate carree (derajat mentah diskalakan): x = R*lambda, y = R*phi."""
    lam, phi = np.radians(lon), np.radians(lat)
    return R_AUTHALIC * lam, R_AUTHALIC * phi


PROYEKSI = {
    "EqualArea_Elipsoid": proj_equal_area_elipsoid,
    "EqualArea_Bola":     proj_equal_area_bola,
    "PlateCarree":        proj_plate_carree,
    "Mercator":           proj_mercator,
}


def invers_equal_area_elipsoid(x, y, iterasi=10):
    """Kembalikan (x, y) proyeksi equal-area elipsoid ke (bujur, lintang)."""
    lon = np.degrees(x / A_WGS84)
    q = 2 * y / A_WGS84
    phi = np.arcsin(q / 2)                      # tebakan awal (bola)
    for _ in range(iterasi):                    # iterasi Newton (Snyder, 1987)
        s = np.sin(phi)
        phi = phi + (1 - E2 * s * s) ** 2 / (2 * np.cos(phi)) * (
            q / (1 - E2) - s / (1 - E2 * s * s)
            + (1 / (2 * E)) * np.log((1 - E * s) / (1 + E * s)))
    return lon, np.degrees(phi)


# ===============================================================
# 4. DOUGLAS-PEUCKER (penyederhanaan garis pantai)
# ===============================================================
def douglas_peucker(x, y, toleransi):
    """Versi iteratif. Ring dianggap tertutup; titik awal dipertahankan."""
    n = len(x)
    if n < 4:
        return x, y
    # buka ring di titik terjauh dari titik 0 supaya stabil
    jauh = int(np.argmax((x - x[0]) ** 2 + (y - y[0]) ** 2))
    simpan = np.zeros(n + 1, dtype=bool)
    X = np.append(x, x[0])
    Y = np.append(y, y[0])
    simpan[[0, jauh, n]] = True
    tumpukan = [(0, jauh), (jauh, n)]
    while tumpukan:
        i, j = tumpukan.pop()
        if j - i < 2:
            continue
        ax, ay, bx, by = X[i], Y[i], X[j], Y[j]
        px, py = X[i + 1:j], Y[i + 1:j]
        dx, dy = bx - ax, by - ay
        L = np.hypot(dx, dy)
        if L == 0:
            jarak = np.hypot(px - ax, py - ay)
        else:   # jarak titik ke garis = |det| / panjang alas  (determinan lagi!)
            jarak = np.abs(det2(dx, px - ax, dy, py - ay)) / L
        k = int(np.argmax(jarak))
        if jarak[k] > toleransi:
            m = i + 1 + k
            simpan[m] = True
            tumpukan += [(i, m), (m, j)]
    idx = np.nonzero(simpan[:-1])[0]
    return x[idx], y[idx]


# ===============================================================
# 5. MEMBACA DATA GEOJSON
# ===============================================================
def baca_poligon(path):
    with open(path) as f:
        data = json.load(f)
    hasil = []
    for ft in data["features"]:
        g = ft["geometry"]
        polys = [g["coordinates"]] if g["type"] == "Polygon" else g["coordinates"]
        for p in polys:
            rings = []
            for r in p:
                a = np.asarray(r, dtype=float)
                if np.allclose(a[0], a[-1]):
                    a = a[:-1]                  # buang titik penutup duplikat
                rings.append((a[:, 0], a[:, 1]))
            hasil.append(rings)
    return hasil


def cari_pulau(poligon, titik):
    """Pilih poligon yang memuat titik; bila banyak, ambil yang ring luarnya terkecil."""
    px, py = titik
    calon = []
    for rings in poligon:
        x, y = rings[0]
        if x.min() <= px <= x.max() and y.min() <= py <= y.max() and titik_di_dalam(px, py, x, y):
            calon.append(rings)
    if not calon:
        return None
    return min(calon, key=lambda r: len(r[0][0]))


def luas_geodesik(rings):
    """Pembanding: luas geodesik pada elipsoid WGS84 (pyproj / GeographicLib, Karney 2013)."""
    from pyproj import Geod
    geod = Geod(ellps="WGS84")
    tot = 0.0
    for k, (x, y) in enumerate(rings):
        a, _ = geod.polygon_area_perimeter(x, y)
        tot += abs(a) if k == 0 else -abs(a)
    return tot / 1e6     # m^2 -> km^2


# ===============================================================
# 6. EKSPERIMEN
# ===============================================================
def uji_dasar():
    print("== Uji dasar formula ==")
    kasus = {
        "Persegi satuan (CCW)": ([0, 1, 1, 0], [0, 0, 1, 1], 1.0, (0.5, 0.5)),
        "Persegi satuan (CW)":  ([0, 0, 1, 1], [0, 1, 1, 0], -1.0, (0.5, 0.5)),
        "Segitiga (0,0),(4,0),(0,3)": ([0, 4, 0], [0, 0, 3], 6.0, (4 / 3, 1.0)),
        "Bentuk L (tak cembung)": ([0, 2, 2, 1, 1, 0], [0, 0, 1, 1, 2, 2], 3.0, (5 / 6, 5 / 6)),
    }
    baris = []
    for nama, (x, y, A_ok, c_ok) in kasus.items():
        x, y = np.array(x, float), np.array(y, float)
        A, cx, cy = centroid_ring(x, y)
        ok = np.isclose(A, A_ok) and np.allclose((cx, cy), c_ok)
        print(f"  {nama:28s} A={A:+.4f} C=({cx:.4f},{cy:.4f}) {orientasi(x, y)} {'OK' if ok else 'SALAH'}")
        baris.append((nama, A, cx, cy, orientasi(x, y), ok))
    # Persegi dengan lubang
    luar = (np.array([0, 4, 4, 0.]), np.array([0, 0, 4, 4.]))
    lubang = (np.array([1, 2, 2, 1.]), np.array([1, 1, 2, 2.]))
    A, cx, cy = luas_dan_centroid_poligon([luar, lubang])
    ok = np.isclose(A, 15) and np.allclose((cx, cy), (2 + 0.5 / 15, 2 + 0.5 / 15))
    print(f"  {'Persegi 4x4 berlubang 1x1':28s} A={A:+.4f} C=({cx:.4f},{cy:.4f}) {'OK' if ok else 'SALAH'}")
    baris.append(("Persegi 4x4 berlubang 1x1", A, cx, cy, "-", ok))
    return baris


def tulis_csv(path, header, baris):
    with open(path, "w", encoding="utf-8") as f:
        f.write(",".join(header) + "\n")
        for b in baris:
            f.write(",".join(f"{v:.6g}" if isinstance(v, float) else str(v) for v in b) + "\n")


def main(path_geojson, out="hasil"):
    os.makedirs(out, exist_ok=True)
    tulis_csv(f"{out}/0_uji_dasar.csv", ["kasus", "luas", "cx", "cy", "orientasi", "benar"], uji_dasar())

    print("\nMembaca", path_geojson)
    poligon = baca_poligon(path_geojson)
    print(f"  {len(poligon)} poligon")

    semua = {**PULAU, **KONTROL}
    data_pulau = {}
    for nama, titik in semua.items():
        r = cari_pulau(poligon, titik)
        if r is None:
            print("  [!] tidak ditemukan:", nama)
            continue
        data_pulau[nama] = r

    # ---- Eksperimen 1 & 2: luas, orientasi, proyeksi
    print("\n== Eksperimen 1: luas tiap pulau (km^2) ==")
    head = ["pulau", "jumlah_titik", "orientasi_data", "lintang_pusat",
            "geodesik_pyproj"] + [f"luas_{p}" for p in PROYEKSI] + [f"galat%_{p}" for p in PROYEKSI]
    baris = []
    for nama, rings in data_pulau.items():
        ref = luas_geodesik(rings)
        n = sum(len(x) for x, _ in rings)
        ori = orientasi(*rings[0])
        luas = {}
        for p, f in PROYEKSI.items():
            A, _, _ = luas_dan_centroid_poligon([f(x, y) for x, y in rings])
            luas[p] = A
        lat_c = np.mean(rings[0][1])
        galat = {p: 100 * (luas[p] - ref) / ref for p in PROYEKSI}
        baris.append([nama, n, ori, float(lat_c), ref] + [luas[p] for p in PROYEKSI]
                     + [galat[p] for p in PROYEKSI])
        print(f"  {nama:22s} n={n:6d} {ori} ref={ref:12,.1f} EA-elip={luas['EqualArea_Elipsoid']:12,.1f} "
              f"({galat['EqualArea_Elipsoid']:+.4f}%) EA-bola {galat['EqualArea_Bola']:+.3f}% "
              f"PC {galat['PlateCarree']:+.3f}% Merc {galat['Mercator']:+.2f}%")
    tulis_csv(f"{out}/1_luas_pulau.csv", head, baris)

    # Grafik galat per proyeksi
    nama_p = [b[0] for b in baris]
    fig, ax = plt.subplots(figsize=(9, 4.8))
    w = 0.2
    xs = np.arange(len(nama_p))
    for k, p in enumerate(PROYEKSI):
        g = [b[5 + len(PROYEKSI) + k] for b in baris]
        ax.bar(xs + (k - 1.5) * w, g, w, label=p)
    ax.set_yscale("symlog", linthresh=0.1)
    ax.set_xticks(xs, nama_p, rotation=35, ha="right")
    ax.set_ylabel("Galat luas terhadap geodesik (%)")
    ax.set_title("Galat luas formula shoelace pada berbagai proyeksi")
    ax.axhline(0, color="k", lw=0.6)
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(f"{out}/1_galat_proyeksi.png", dpi=200)
    plt.close(fig)

    # Grafik: faktor skala luas (det Jacobian relatif) terhadap lintang
    lat = np.linspace(0, 75, 300)
    fig, ax = plt.subplots(figsize=(6, 4))
    ax.plot(lat, 1 / np.cos(np.radians(lat)) ** 2, label="Mercator: sec²φ")
    ax.plot(lat, 1 / np.cos(np.radians(lat)), label="Plate carrée: secφ")
    ax.plot(lat, np.ones_like(lat), label="Equal-area: 1")
    ax.axvspan(0, 11, color="orange", alpha=0.2, label="Rentang lintang Indonesia")
    ax.set_yscale("log")
    ax.set_xlabel("Lintang φ (°)")
    ax.set_ylabel("Faktor pembesaran luas")
    ax.set_title("Determinan Jacobian relatif tiap proyeksi")
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(f"{out}/2_faktor_jacobian.png", dpi=200)
    plt.close(fig)

    # ---- Eksperimen 3: centroid
    print("\n== Eksperimen 3: titik pusat (centroid) ==")
    head = ["pulau", "bujur_EA", "lintang_EA", "bujur_derajat", "lintang_derajat",
            "bujur_rata2_titik", "lintang_rata2_titik", "selisih_EA_vs_rata2_km"]
    baris_c = []
    pusat = {}
    for nama, rings in data_pulau.items():
        xy = [proj_equal_area_elipsoid(x, y) for x, y in rings]
        _, cx, cy = luas_dan_centroid_poligon(xy)
        lon_c, lat_c = invers_equal_area_elipsoid(cx, cy)
        _, dlon, dlat = luas_dan_centroid_poligon(rings)        # langsung di derajat
        mlon, mlat = rings[0][0].mean(), rings[0][1].mean()     # rata-rata titik (cara naif)
        mx, my = proj_equal_area_elipsoid(mlon, mlat)
        sel = float(np.hypot(mx - cx, my - cy))
        pusat[nama] = (lon_c, lat_c, mlon, mlat)
        baris_c.append([nama, lon_c, lat_c, dlon, dlat, mlon, mlat, sel])
        print(f"  {nama:22s} centroid=({lon_c:.4f}, {lat_c:.4f})  rata2 titik=({mlon:.4f}, {mlat:.4f})  selisih {sel:.1f} km")
    tulis_csv(f"{out}/3_centroid.csv", head, baris_c)

    # Peta pulau Indonesia + centroid
    fig, ax = plt.subplots(figsize=(12, 5))
    for nama in PULAU:
        if nama not in data_pulau:
            continue
        x, y = data_pulau[nama][0]
        ax.fill(x, y, color="#cfe3c8", ec="#3b6e3b", lw=0.4)
        lon_c, lat_c, mlon, mlat = pusat[nama]
        ax.plot(lon_c, lat_c, "r*", ms=10)
        ax.plot(mlon, mlat, "bx", ms=6)
        ax.annotate(nama.split(" ")[0], (lon_c, lat_c), xytext=(4, 4),
                    textcoords="offset points", fontsize=8)
    ax.plot([], [], "r*", label="Centroid (shoelace, equal-area)")
    ax.plot([], [], "bx", label="Rata-rata titik batas (naif)")
    ax.set_aspect("equal")
    ax.set_xlabel("Bujur (°)")
    ax.set_ylabel("Lintang (°)")
    ax.set_title("Titik pusat pulau-pulau Indonesia")
    ax.legend(loc="lower left", fontsize=8)
    fig.tight_layout()
    fig.savefig(f"{out}/3_peta_centroid.png", dpi=200)
    plt.close(fig)

    # ---- Eksperimen 4: Douglas-Peucker
    print("\n== Eksperimen 4: penyederhanaan garis pantai (Douglas-Peucker) ==")
    toleransi = [0, 0.05, 0.1, 0.25, 0.5, 1, 2, 5, 10, 20]     # km
    head = ["pulau", "toleransi_km", "jumlah_titik", "persen_titik", "luas_km2", "galat_luas_%",
            "geser_centroid_km"]
    baris_dp = []
    uji = ["Sumatra", "Jawa", "Sulawesi", "Bali"]
    fig, axs = plt.subplots(1, 2, figsize=(11, 4.2))
    for nama in uji:
        x, y = proj_equal_area_elipsoid(*data_pulau[nama][0])
        A0, cx0, cy0 = centroid_ring(x, y)
        A0 = abs(A0)
        n0 = len(x)
        P, G = [], []
        for t in toleransi:
            sx, sy = (x, y) if t == 0 else douglas_peucker(x, y, t)
            A, cx, cy = centroid_ring(sx, sy)
            g = 100 * (abs(A) - A0) / A0
            geser = float(np.hypot(cx - cx0, cy - cy0))
            baris_dp.append([nama, float(t), len(sx), 100 * len(sx) / n0, abs(A), g, geser])
            P.append(100 * len(sx) / n0)
            G.append(abs(g))
        axs[0].plot(toleransi[1:], G[1:], "o-", label=nama)
        axs[1].plot(P[1:], G[1:], "o-", label=nama)
        print(f"  {nama}: n0={n0}, toleransi 1 km -> {baris_dp[-5][2]} titik, galat {baris_dp[-5][5]:+.3f}%")
    for a in axs:
        a.set_yscale("log")
        a.set_ylabel("|Galat luas| (%)")
        a.grid(alpha=0.3)
        a.legend(fontsize=8)
    axs[0].set_xscale("log")
    axs[0].set_xlabel("Toleransi Douglas-Peucker (km)")
    axs[1].set_xscale("log")
    axs[1].set_xlabel("Titik yang dipertahankan (%)")
    fig.suptitle("Pengaruh penyederhanaan garis pantai terhadap luas")
    fig.tight_layout()
    fig.savefig(f"{out}/4_douglas_peucker.png", dpi=200)
    plt.close(fig)
    tulis_csv(f"{out}/4_douglas_peucker.csv", head, baris_dp)

    # Visual Jawa pada beberapa toleransi
    x, y = proj_equal_area_elipsoid(*data_pulau["Jawa"][0])
    fig, axs = plt.subplots(3, 1, figsize=(9, 7))
    for a, t in zip(axs, [0, 2, 10]):
        sx, sy = (x, y) if t == 0 else douglas_peucker(x, y, t)
        A = abs(luas_bertanda(sx, sy))
        a.fill(sx, sy, color="#cfe3c8", ec="#3b6e3b", lw=0.6)
        a.set_aspect("equal")
        a.axis("off")
        a.set_title(f"toleransi {t} km: {len(sx)} titik, luas {A:,.0f} km²", fontsize=9)
    fig.tight_layout()
    fig.savefig(f"{out}/4_jawa_disederhanakan.png", dpi=200)
    plt.close(fig)

    # ---- Eksperimen 5: waktu komputasi (vektor vs loop)
    print("\n== Eksperimen 5: waktu komputasi ==")
    head = ["pulau", "jumlah_titik", "waktu_loop_ms", "waktu_numpy_ms", "selisih_luas"]
    baris_t = []
    for nama in ["Bali", "Jawa", "Sumatra", "Kalimantan (Borneo)", "Papua (New Guinea)"]:
        x, y = proj_equal_area_elipsoid(*data_pulau[nama][0])
        t0 = time.perf_counter(); a1 = luas_bertanda_loop(x, y); t1 = time.perf_counter()
        for _ in range(20):
            a2 = luas_bertanda(x, y)
        t2 = time.perf_counter()
        baris_t.append([nama, len(x), 1000 * (t1 - t0), 1000 * (t2 - t1) / 20, abs(a1 - a2)])
        print(f"  {nama:22s} n={len(x):6d} loop {1000*(t1-t0):8.2f} ms  numpy {1000*(t2-t1)/20:6.3f} ms")
    tulis_csv(f"{out}/5_waktu.csv", head, baris_t)

    # Ilustrasi konsep: segitiga bertanda dari titik asal
    x = np.array([1.0, 4.0, 5.0, 3.0, 2.5, 1.5])
    y = np.array([1.0, 0.8, 3.0, 2.2, 4.0, 3.2])
    fig, ax = plt.subplots(figsize=(5.5, 4.5))
    d = det_berurutan(x, y)
    for i in range(len(x)):
        j = (i + 1) % len(x)
        ax.fill([0, x[i], x[j]], [0, y[i], y[j]],
                color="tab:blue" if d[i] > 0 else "tab:red", alpha=0.25)
    ax.fill(x, y, fill=False, ec="k", lw=2)
    ax.plot(0, 0, "ko")
    ax.annotate("O", (0, 0), xytext=(-12, -4), textcoords="offset points")
    for i in range(len(x)):
        ax.annotate(f"P{i}", (x[i], y[i]), xytext=(4, 4), textcoords="offset points")
    ax.set_aspect("equal")
    ax.set_title("Biru: det > 0 (ditambah), merah: det < 0 (dikurangi)", fontsize=9)
    fig.tight_layout()
    fig.savefig(f"{out}/0_ilustrasi_segitiga_bertanda.png", dpi=200)
    plt.close(fig)

    print(f"\nSelesai. Hasil di folder '{out}/'.")


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "ne_10m_land.geojson")
