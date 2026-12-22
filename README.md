# Luas dan Titik Pusat Pulau Indonesia dengan Formula Shoelace (Determinan 2×2)

## Cara menjalankan
```
pip install numpy matplotlib pyproj
python shoelace_pulau.py ne_10m_land.geojson
```
Semua hasil (CSV dan PNG) masuk ke folder `hasil/`. Waktu jalan sekitar 3 detik.

## Data
`ne_10m_land.geojson` diambil dari Natural Earth, 1:10m Land (domain publik),
https://github.com/nvkelso/natural-earth-vector, diunduh 22 Desember 2026.

## Isi program
| Fungsi | Isi |
|---|---|
| `det2`, `det_berurutan` | determinan 2×2 untuk tiap pasangan titik berurutan |
| `luas_bertanda` | formula shoelace A = ½ Σ det(Pᵢ, Pᵢ₊₁) |
| `centroid_ring`, `luas_dan_centroid_poligon` | titik pusat, termasuk poligon berlubang |
| `orientasi` | CCW/CW dari tanda determinan |
| `proj_*` | proyeksi equal-area (elipsoid & bola), plate carrée, Mercator |
| `douglas_peucker` | penyederhanaan garis pantai (jarak titik–garis juga lewat determinan) |
| `luas_geodesik` | pembanding: pyproj (GeographicLib), tidak dipakai di perhitungan inti |

## Berkas hasil
- `0_uji_dasar.csv`: uji formula pada bangun yang luasnya diketahui
- `0_ilustrasi_segitiga_bertanda.png`: gambar konsep untuk bab teori
- `1_luas_pulau.csv`, `1_galat_proyeksi.png`: luas tiap pulau dan galat per proyeksi
- `2_faktor_jacobian.png`: faktor pembesaran luas (determinan Jacobian) terhadap lintang
- `3_centroid.csv`, `3_peta_centroid.png`: titik pusat pulau
- `4_douglas_peucker.csv/.png`, `4_jawa_disederhanakan.png`: efek penyederhanaan garis pantai
- `5_waktu.csv`: waktu loop biasa dibanding numpy
