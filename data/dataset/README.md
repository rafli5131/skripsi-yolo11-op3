# Dataset Deteksi Objek Sepak Bola Robot Humanoid (`advance_vision_human`)

Direktori ini menyimpan konfigurasi dataset penelitian yang digunakan pada Bab 3 (Subbab 3.2.4) dan Bab 5 (Subbab 5.4.1).

## Spesifikasi Dataset
- **Sumber Akuisisi**: Kamera **Logitech C920** pada ROBOTIS OP3 dengan resolusi tangkapan **640 × 480 piksel** di Ruang Kerja Humanoid, Gedung A FILKOM Universitas Brawijaya (arena rumput sintetis).
- **Platform Anotasi**: Roboflow (Workspace: `humanoid-atom`, Proyek: `advance_vision_human`, Format ekspor: `YOLO11`).
- **Ukuran Masukan Model**: Citra di-*letterbox* menjadi **640 × 640 piksel** saat pelatihan dan inferensi.

## Pemetaan Kelas Objek (`data.yaml`)

| ID Kelas | Nama Kelas (`data.yaml`) | Objek pada Skripsi | Ambang Confidence Deployment |
| :---: | --- | --- | :---: |
| `0` | `ball` | Bola sepak robot | `0,25` |
| `1` | `gawang` | Gawang lapangan | `0,20` |
| `2` | `robot` | Robot humanoid | `0,25` |

Pemetaan `0:ball`, `1:gawang`, dan `2:robot` dijaga konsisten dari [`data.yaml`](data.yaml), pelatihan FP32, fine-tuning QAT, konversi OpenVINO, hingga publikasi pesan `Detection2DArray` pada node ROS 2.

## Pembagian Data (Split TRAIN, VAL, dan TEST)

Total keseluruhan dataset terdiri atas **6.405 citra** dan **8.402 anotasi objek** (lihat grafik [Gambar 3.4](../../docs/figures/gambar_3_4_proporsi_dataset.svg)):

| Kelompok Data | Jumlah Citra | Persentase | Jumlah Anotasi Objek | Citra Background | Fungsi dalam Penelitian |
| --- | ---: | ---: | ---: | ---: | --- |
| **TRAIN** | **4.600** | 71,82% | 6.143 | 4 | Pelatihan model FP32, fine-tuning QAT, dan inisialisasi rentang aktivasi NNCF (128–512 sampel). |
| **VAL** | **1.213** | 18,94% | 1.525 | 2 | Pemantauan konvergensi tiap epoch, seleksi kandidat QAT terbaik (C1–C5), validasi numerik RMAE ekspor OpenVINO (32 citra), dan evaluasi Tabel 6.3. |
| **TEST** | **592** | 9,24% | 734 | 1 | **Disisihkan murni (held-out)** untuk evaluasi akhir kualitas deteksi sebelum konversi OpenVINO (Tabel 6.1 & Tabel 6.2). Tidak pernah dipakai untuk pelatihan maupun pemilihan model. |
| **Total** | **6.405** | **100,00%** | **8.402** | **7** | — |

## Mengapa Folder `data/raw/` Tidak Disimpan di Git?
Ribuan berkas citra mentah (`data/raw/advance_vision_human/`) sengaja dimasukkan ke dalam [`.gitignore`](../../.gitignore) agar ukuran repositori kode tetap ringkas dan tidak membebani kuota penyimpanan Git. Untuk mengunduh ulang dan memvalidasi dataset secara otomatis:

```bash
# 1. Isi ROBOFLOW_API_KEY dan ROBOFLOW_VERSION pada berkas .env (lihat .env.example)
uv run python scripts/step01_download_dataset.py

# 2. Jalankan audit pasangan citra-label dan validasi koordinat kotak pembatas YOLO (Kode Program 5.1 / A.2)
uv run python scripts/step02_audit_dataset.py
```

> **Catatan Audit Anotasi (Bab 5.4.1):** Pada penyiapan awal ditemukan satu anotasi poligon pada kelompok `TRAIN`; anotasi tersebut telah dikonversi menjadi kotak pembatas (*bounding box*) berdasarkan titik minimum dan maksimum poligon serta lolos seluruh pemeriksaan `validate_line()` pada `step02_audit_dataset.py`.
