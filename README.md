# Optimasi Deteksi Objek Real-Time pada Robot Humanoid Menggunakan Teknik Quantization-Aware Training dan Akselerasi OpenVINO

Repositori resmi kode program, konfigurasi dataset, artefak model (`FP32` & `QAT INT8`), paket ROS 2 Jazzy, serta seluruh data mentah dan grafik hasil pengujian skripsi:

- **Penulis**: Rafliansyah Rizqi Pratama Bukhori (NIM: `235150300111024`)
- **Dosen Pembimbing**: Dr. Eng. Gembong Edhi Setyawan, S.T., M.T.
- **Program Studi**: Teknik Komputer, Departemen Teknik Informatika, Fakultas Ilmu Komputer, Universitas Brawijaya (2026)
- **Subjek & Perangkat Target**: Robot Humanoid **ROBOTIS OP3** — CPU **Intel NUC12WSHi5** (Intel Core i5-1240P, 12 core / 16 thread), Kamera **Logitech C920** (`640 × 480 @ 30 FPS`), Ubuntu 24.04 LTS, **ROS 2 Jazzy**, **NNCF**, dan **Intel OpenVINO Runtime**.

---

## Ringkasan Hasil Utama Penelitian

| Aspek Evaluasi | FP32 Ultralytics | FP32 OpenVINO | QAT INT8 OpenVINO | Dampak Optimasi QAT INT8 |
| --- | ---: | ---: | ---: | --- |
| **Ukuran Model Deployment** | — (`best.pt` PyTorch) | 10,259 MiB | **3,319 MiB** | **−67,64%** ukuran berkas IR |
| **mAP50 (TEST, 592 citra)** | 96,42% | — *(sebelum konversi)* | **95,39%** *(QAT PyTorch)* | −1,03 poin persentase (tetap tinggi) |
| **mAP50–95 (TEST, 592 citra)** | 77,99% | — *(sebelum konversi)* | **65,73%** *(QAT PyTorch)* | −12,26 poin persentase |
| **mAP50 / mAP50–95 (VAL OpenVINO)** | 97,34% / 77,83% | 97,30% / 77,13% | **96,14% / 65,49%** | Konsisten pascakonversi (RMAE `0,7503%`) |
| **Inferensi Sintetis Tanpa ROS 2** | 52,70 ms (18,07 FPS) | 28,05 ms (33,46 FPS) | **11,23 ms (77,23 FPS)** | **4,69×** lebih cepat dari Ultralytics (**2,50×** dari FP32 OV) |
| **Inferensi & FPS Robot Diam** | 52,42 ms (17,40 FPS) | 29,37 ms (29,46 FPS) | **11,60 ms (29,93 FPS)** | Inferensi **−60,50%** vs FP32 OV (99,77% batas kamera 30 FPS) |
| **Inferensi & FPS Robot Bergerak** | 55,03 ms (16,84 FPS) | 29,46 ms (29,63 FPS) | **11,46 ms (29,93 FPS)** | Inferensi **−61,10%** vs FP32 OV, latensi **14,31 ms** |
| **CPU Sistem (Diam / Bergerak)** | 50,25% / 52,45% | 52,24% / 54,70% | **10,00% / 9,83%** | Hemat CPU sistem hingga **82,03%** |
| **CPU Proses Detektor (Diam / Bergerak)** | 797,40% / 801,52% | 817,45% / 837,17% | **152,96% / 152,04%** | Hemat **>81%** (~1,52 core vs ~8,37 core logis) |
| **Memori RSS Detektor (Diam / Bergerak)** | 397,80 / 394,38 MB | 280,78 / 283,94 MB | **266,71 / 266,09 MB** | Hemat **5,01%–6,29%** vs FP32 OV (~33% vs Ultralytics) |

---

## Navigasi Cepat Berdasarkan Bab Skripsi (Siap Sidang)

Gunakan tabel di bawah untuk langsung menuju data, tabel, grafik, maupun kode program sesuai bab pada naskah skripsi:

| Bagian Naskah Skripsi | Penjelasan & Isi Utama | Tautan Langsung di Repositori |
| --- | --- | --- |
| **Panduan Sidang & Peta Kode** | Peta lengkap Kode Program 5.1–5.8, Lampiran A.1–A.14, dan poin tanya-jawab sidang | [`docs/PANDUAN_SIDANG_DAN_PETA_KODE.md`](docs/PANDUAN_SIDANG_DAN_PETA_KODE.md) |
| **Penjelasan Semua Fungsi Kode** | Penjelasan lengkap seluruh 56 file kode aktif (`.py` & `.sh`), fungsi (`def`), dan kelas (`class`) | [`docs/PENJELASAN_FUNGSI_KODE.md`](docs/PENJELASAN_FUNGSI_KODE.md) |
| **Peta Hitung Manual Metrik** | Lokasi file & rumus manual Precision, Recall, F1, mAP, inferensi, FPS, CPU, dan RSS | [`fitur.md`](fitur.md) |
| **Bab 3.2.4 & Bab 5.4.1 — Dataset** | 6.405 citra (`ball`, `gawang`, `robot`): 4.600 TRAIN, 1.213 VAL, 592 TEST + skrip unduh & audit | [`data/dataset/README.md`](data/dataset/README.md) · [`data.yaml`](data/dataset/data.yaml) · [`step01`](scripts/step01_download_dataset.py) · [`step02`](scripts/step02_audit_dataset.py) |
| **Bab 5.4.2 — Pelatihan FP32 (Tabel 5.1)** | Konfigurasi `AdamW` 100 epoch, kurva pelatihan (**Gambar 5.20**), dan checkpoint `best.pt` | [`experiments/01_pelatihan_fp32/TABEL_5_1_PELATIHAN_FP32.md`](experiments/01_pelatihan_fp32/TABEL_5_1_PELATIHAN_FP32.md) · [`artifacts/checkpoints/fp32/`](artifacts/checkpoints/fp32/) |
| **Bab 5.4.3 — QAT NNCF (Tabel 5.2)** | Seleksi 5 kandidat QAT (C1–C5) pada VAL (**Gambar 5.21**), pemenang **C4 epoch 5** (`qat_best.pt`) | [`experiments/02_seleksi_qat/TABEL_5_2_SELEKSI_KANDIDAT_QAT.md`](experiments/02_seleksi_qat/TABEL_5_2_SELEKSI_KANDIDAT_QAT.md) · [`artifacts/checkpoints/qat/`](artifacts/checkpoints/qat/) |
| **Bab 5.4.4 — Ekspor OpenVINO IR** | Konversi langsung `FP32` & `QAT INT8` (112 `FakeQuantize`, 88 konstanta INT8, RMAE `0,7503%`) | [`scripts/step07_export_openvino.py`](scripts/step07_export_openvino.py) · [`artifacts/openvino/`](artifacts/openvino/) |
| **Bab 5.4.5 — Node ROS 2 (Tabel 5.3)** | Paket `yolo11_op3_vision` (`detector.py`, topik `/thesis/image_raw` → `/vision/detections`) | [`ros2_ws/src/yolo11_op3_vision/`](ros2_ws/src/yolo11_op3_vision/) |
| **Bab 6.1 — Kualitas Deteksi (Tabel 6.1–6.3)** | Evaluasi TEST PyTorch (**Tabel 6.1 & 6.2**) dan verifikasi VAL OpenVINO (**Tabel 6.3**) | [`03_evaluasi_test_pytorch`](experiments/03_evaluasi_test_pytorch/TABEL_6_1_DAN_6_2_EVALUASI_TEST.md) · [`04_verifikasi_val_openvino`](experiments/04_verifikasi_val_openvino/VAL_METRICS_REPORT.md) |
| **Bab 6.2 — Waktu Komputasi Tanpa ROS 2 (Tabel 6.4)** | Masukan sintetis 300 iterasi (**Gambar 6.4**) & kamera langsung 60 detik (**Gambar 6.5**) | [`experiments/05_op3_tanpa_ros2/TABEL_6_4_OP3_TANPA_ROS2.md`](experiments/05_op3_tanpa_ros2/TABEL_6_4_OP3_TANPA_ROS2.md) |
| **Bab 6.2 & 6.3 — Robot Diam & Bergerak (Tabel 6.5–6.10)** | 18 run (`3 model × 2 kondisi × 3 ulangan × 60s`), CPU/RSS, & **18 video bukti `.avi`** | [`experiments/06_op3_diam_dan_bergerak/TABEL_6_5_SAMPAI_6_10_OP3_DIAM_BERGERAK.md`](experiments/06_op3_diam_dan_bergerak/TABEL_6_5_SAMPAI_6_10_OP3_DIAM_BERGERAK.md) |
| **Galeri Grafik Skripsi** | Seluruh grafik `.svg` (`Gambar 3.4`, `Gambar 5.20–5.21`, `Gambar 6.1–6.10`) | [`docs/figures/README.md`](docs/figures/README.md) |
| **Arsip Eksperimen Eksplorasi** | Eksperimen awal/gagal, diagnostik QoS lama, PTQ pembanding, dan catatan fase historis | [`archive/README.md`](archive/README.md) |

---

## Struktur Direktori Repositori

```text
skripsi-yolo11-op3/
├── configs/
│   ├── base.yaml                         # Hyperparameter pelatihan FP32 (Tabel 5.1) & pemetaan kelas
│   └── qat_best_search.yaml              # Ruang pencarian 5 kandidat fine-tuning QAT C1–C5 (Tabel 5.2)
├── data/
│   └── dataset/
│       ├── data.yaml                     # Konfigurasi path TRAIN, VAL, TEST dan kelas 0:ball, 1:gawang, 2:robot
│       └── README.md                     # Dokumentasi proporsi 6.405 citra & prosedur unduh/audit dataset
├── artifacts/
│   ├── checkpoints/
│   │   ├── fp32/                         # Model baseline FP32 (best.pt, results.csv, args.yaml)
│   │   ├── qat/                          # Model QAT terpilih C4 (qat_best.pt, nncf_structure_config.json)
│   │   └── qat_search/                   # Riwayat pelatihan kelima kandidat QAT (C1–C5)
│   └── openvino/
│       ├── fp32/                         # OpenVINO IR FP32 (model.xml & model.bin — 10,259 MiB)
│       ├── qat_int8/                     # OpenVINO IR QAT INT8 (model.xml & model.bin — 3,319 MiB)
│       ├── export_manifest.json          # Manifest ekspor FP32
│       └── qat_export_diagnostic.json    # Bukti validasi graf QAT (112 FakeQuantize, 88 INT8, RMAE 0,7503%)
├── scripts/
│   ├── step01_download_dataset.py        # Tahap 1: Unduh dataset YOLO11 dari Roboflow (Lampiran A.1)
│   ├── step02_audit_dataset.py           # Tahap 2: Pemeriksaan pasangan citra & label YOLO (Kode 5.1 / A.2)
│   ├── step03_train_fp32.py              # Tahap 3: Pelatihan baseline YOLO11n FP32 (Kode 5.2 / A.3)
│   ├── step04_train_qat.py               # Tahap 4: Pelatihan fine-tuning QAT tunggal
│   ├── step05_select_qat_best.py         # Tahap 5: Seleksi 5 kandidat QAT pada VAL (Kode 5.4 / A.5)
│   ├── step06_evaluate_final_test.py     # Tahap 6: Evaluasi akhir pada held-out TEST (Lampiran A.6 & A.11)
│   ├── step07_export_openvino.py         # Tahap 7: Konversi model QAT ke OpenVINO IR (Kode 5.5 / A.7)
│   ├── run_op3.sh                        # Skrip operator tunggal untuk pengujian pada ROBOTIS OP3
│   ├── _shared/                          # Modul bersama NNCF quantization & OpenVINO export core
│   ├── deployment/                       # Skrip benchmark OP3 standalone & runner ROS 2 (Lampiran A.12 & A.13)
│   ├── diagnostics/                      # Verifikasi teknis NNCF QAT (Kode 5.3 / A.4) & evaluasi VAL OpenVINO
│   └── reporting/                        # Generator grafik SVG & tabel hasil pengujian skripsi
├── ros2_ws/
│   └── src/yolo11_op3_vision/            # Paket ROS 2 Jazzy detektor objek pada ROBOTIS OP3 (Kode 5.6–5.8, A.8–A.10, A.14)
├── experiments/
│   ├── README.md                         # Indeks seluruh hasil pengujian Bab 5 & Bab 6
│   ├── 01_pelatihan_fp32/                # Hasil pelatihan FP32 100 epoch (Tabel 5.1 & Gambar 5.20)
│   ├── 02_seleksi_qat/                   # Hasil seleksi 5 kandidat QAT pada VAL (Tabel 5.2 & Gambar 5.21)
│   ├── 03_evaluasi_test_pytorch/         # Hasil evaluasi held-out TEST (Tabel 6.1 & Tabel 6.2)
│   ├── 04_verifikasi_val_openvino/       # Hasil verifikasi pascakonversi OpenVINO pada VAL (Tabel 6.3)
│   ├── 05_op3_tanpa_ros2/                # Hasil waktu komputasi sintetis & kamera tanpa ROS 2 (Tabel 6.4)
│   └── 06_op3_diam_dan_bergerak/         # Hasil 18 run robot diam & bergerak + 18 video .avi (Tabel 6.5–6.10)
├── docs/
│   ├── README.md                         # Indeks dokumentasi
│   ├── PANDUAN_SIDANG_DAN_PETA_KODE.md   # Peta kode lengkap & panduan penjelasan sidang skripsi
│   └── figures/                          # Galeri 13 grafik SVG hasil penelitian
└── archive/                              # Arsip percobaan gagal/lama, diagnostik QoS awal, PTQ, & catatan historis
```

---

## Reproduksi & Menjalankan Sistem

### 1. Penyiapan Lingkungan & Artefak Git LFS
Berkas bobot `.pt` dan OpenVINO `.bin`/`.xml` disimpan menggunakan **Git LFS**:

```bash
git lfs pull
uv sync
```

### 2. Pipeline Pengembangan Model (Server / Workstation GPU)
Sesuai urutan metodologi pada Bab 5:

```bash
uv run python scripts/step01_download_dataset.py      # Butuh ROBOFLOW_API_KEY & ROBOFLOW_VERSION di .env
uv run python scripts/step02_audit_dataset.py         # Validasi label & bounding box YOLO
uv run python scripts/step03_train_fp32.py            # Pelatihan baseline YOLO11n FP32 (100 epoch)
uv run python scripts/step05_select_qat_best.py       # Fine-tuning 5 kandidat NNCF QAT & promosi pemenang C4
uv run python scripts/step06_evaluate_final_test.py   # Evaluasi satu kali pada split TEST (592 citra)
uv run python scripts/step07_export_openvino.py       # Ekspor langsung ke OpenVINO IR & validasi RMAE < 1%
```

### 3. Integrasi ROS 2 & Pengujian pada ROBOTIS OP3 (Intel NUC12WSHi5)
Build paket ROS 2 terisolasi `yolo11_op3_vision`:

```bash
source /opt/ros/jazzy/setup.bash
cd ros2_ws && colcon build --symlink-install && source install/setup.bash
```

Menjalankan pengujian menggunakan skrip operator tunggal dari root repositori:

```bash
# Pengujian ROS 2 (3 ulangan x 60 detik, QoS RELIABLE depth 1, preview & rekaman bukti video aktif)
bash scripts/run_op3.sh --model qat --action ros --condition diam
bash scripts/run_op3.sh --model qat --action ros --condition berjalan
bash scripts/run_op3.sh --model fp32 --action ros --condition diam
bash scripts/run_op3.sh --model fp32 --action ros --condition berjalan

# Pengujian pembanding FP32 Ultralytics (3 ulangan x 60 detik)
bash scripts/run_op3.sh --model non_openvino --action camera --condition diam --runs 3
bash scripts/run_op3.sh --model non_openvino --action camera --condition berjalan --runs 3
```
