# Peta Lokasi Data & Cara Hitung Manual Metrik Skripsi (`fitur.md`)

Dokumen ini merangkum lokasi berkas sumber, nama kolom/kunci data, serta rumus perhitungan manual untuk seluruh metrik yang dilaporkan pada **`SKRIPSI Final.docx`** (kualitas model, kecepatan, dan penggunaan sumber daya) agar mudah ditunjukkan dan dijelaskan saat sidang skripsi.

---

## 1. Kualitas Model (Precision, Recall, F1-score, mAP50, mAP50–95)

### Lokasi File Utama
- **Evaluasi TEST — sebelum konversi OpenVINO (Tabel 6.1 & Tabel 6.2; 592 citra, 734 anotasi)**
  - FP32 PyTorch: [`experiments/03_evaluasi_test_pytorch/fp32_test_metrics.json`](experiments/03_evaluasi_test_pytorch/fp32_test_metrics.json) dan [`confusion_matrix.png`](experiments/03_evaluasi_test_pytorch/fp32_plots/confusion_matrix.png)
  - QAT PyTorch (C4): [`experiments/03_evaluasi_test_pytorch/qat_test_metrics.json`](experiments/03_evaluasi_test_pytorch/qat_test_metrics.json) dan [`confusion_matrix.png`](experiments/03_evaluasi_test_pytorch/qat_plots/confusion_matrix.png)
  - Rekap perbandingan: [`experiments/03_evaluasi_test_pytorch/comparison.csv`](experiments/03_evaluasi_test_pytorch/comparison.csv)
- **Verifikasi VAL — pascakonversi OpenVINO (Tabel 6.3; 1.213 citra, 1.525 anotasi)**
  - FP32 PyTorch: [`experiments/04_verifikasi_val_openvino/val_fp32_native.json`](experiments/04_verifikasi_val_openvino/val_fp32_native.json)
  - FP32 OpenVINO: [`experiments/04_verifikasi_val_openvino/val_fp32_openvino.json`](experiments/04_verifikasi_val_openvino/val_fp32_openvino.json)
  - QAT INT8 OpenVINO: [`experiments/04_verifikasi_val_openvino/val_qat_int8.json`](experiments/04_verifikasi_val_openvino/val_qat_int8.json)
  - Rekap perbandingan: [`experiments/04_verifikasi_val_openvino/val_comparison.csv`](experiments/04_verifikasi_val_openvino/val_comparison.csv)

### Cara Hitung Manual per Metrik

| Metrik | Key di JSON / File Sumber | Rumus & Cara Hitung Manual | Catatan Penting Saat Sidang |
| --- | --- | --- | --- |
| **Precision** | `overall.precision` dan `per_class.<kelas>.precision` | `TP / (TP + FP)` | Nilai di JSON dihitung Ultralytics pada *confidence optimal* (F1 tertinggi). Jika dihitung manual dari `confusion_matrix.png` (ambang tetap `conf = 0,25`), angkanya akan sedikit berbeda. |
| **Recall** | `overall.recall` dan `per_class.<kelas>.recall` | `TP / (TP + FN)` | Sama seperti Precision; **TN tidak ada** pada deteksi objek karena jumlah area *background* tidak terbatas. |
| **F1-score** | `overall.F1` dan `per_class.<kelas>.F1` | `2 × (Precision × Recall) / (Precision + Recall)` | Dapat dicek manual persis dari JSON. Contoh FP32 TEST: `2 × 0,931347 × 0,950572 / (0,931347 + 0,950572) = 0,940861` (`94,09%`). |
| **mAP50** | `overall.mAP50` dan `per_class.<kelas>.mAP50` | `(AP50_ball + AP50_gawang + AP50_robot) / 3` | Contoh FP32 TEST: `(98,48 + 92,34 + 98,46) / 3 = 96,42%`. AP tiap kelas berasal dari luas di bawah kurva `BoxPR_curve.png` pada IoU `0,50`. |
| **mAP50–95** | `overall.mAP50-95` dan `per_class.<kelas>.mAP50-95` | Rata-rata AP pada 10 ambang IoU (`0,50; 0,55; ...; 0,95`) untuk 3 kelas, atau `(AP50-95_ball + AP50-95_gawang + AP50-95_robot) / 3` | Contoh FP32 TEST: `(91,30 + 56,83 + 85,85) / 3 = 77,99%`. Contoh QAT TEST: `(73,34 + 53,23 + 70,63) / 3 = 65,73%`. |

### Ringkasan TP, FP, dan FN dari Confusion Matrix TEST (`734` Objek)

> Diambil dari `confusion_matrix.png` bawaan Ultralytics pada ambang tetap (`conf = 0,25`, `IoU = 0,45`).

| Model | Kelas | TP (Benar) | FP (Salah / *background*) | FN (Terlewat) | Total Ground Truth |
| --- | --- | ---: | ---: | ---: | ---: |
| **FP32 PyTorch** | `ball` | 82 | 3 | 1 | 83 |
| **FP32 PyTorch** | `gawang` | 505 | 174 | 27 | 532 |
| **FP32 PyTorch** | `robot` | 117 | 3 | 2 | 119 |
| **FP32 PyTorch** | **Total** | **704** | **180** | **30** | **734** |
| **QAT PyTorch (C4)** | `ball` | 82 | 17 | 1 | 83 |
| **QAT PyTorch (C4)** | `gawang` | 505 | 212 | 27 | 532 |
| **QAT PyTorch (C4)** | `robot` | 117 | 30 | 2 | 119 |
| **QAT PyTorch (C4)** | **Total** | **704** | **259** | **30** | **734** |

---

## 2. Kecepatan (Waktu Inferensi, Latensi Pemrosesan, dan FPS Efektif)

### Lokasi File Utama
- **Tanpa ROS 2 (Tabel 6.4 & Gambar 6.4–6.5)** di [`experiments/05_op3_tanpa_ros2/`](experiments/05_op3_tanpa_ros2/):
  - Masukan sintetis (300 iterasi): `benchmark_fp32_pytorch.csv/.json`, `synthetic_fp32.csv/.json`, `synthetic_qat_int8.csv/.json`
  - Kamera langsung (60 detik): `camera_benchmark_fp32_pytorch.csv/.json`, `camera_fp32.csv/.json`, `camera_qat_int8.csv/.json`
  - Rekap: [`comparison_three_models.csv`](experiments/05_op3_tanpa_ros2/comparison_three_models.csv)
- **Robot Diam & Bergerak (Tabel 6.5–6.7 & Gambar 6.6–6.7)** di [`experiments/06_op3_diam_dan_bergerak/operator_runs/`](experiments/06_op3_diam_dan_bergerak/operator_runs/):
  - ROS 2 OpenVINO: `<sesi>/latency/*_frames.csv` dan `<sesi>/run_metadata/*.json`
  - FP32 Ultralytics: `<sesi>/run_0X/camera_benchmark_fp32_pytorch.csv` dan `camera_benchmark_fp32_pytorch.json`
  - Rekap 18 run: [`rekap_18_run_diam_dan_bergerak.csv`](experiments/06_op3_diam_dan_bergerak/rekap_18_run_diam_dan_bergerak.csv)
  - Rekap gabungan: [`rekap_gabungan_tabel_6_7_dan_6_10.csv`](experiments/06_op3_diam_dan_bergerak/rekap_gabungan_tabel_6_7_dan_6_10.csv)

### Cara Hitung Manual

| Metrik | Kolom CSV / Key JSON | Rumus & Cara Hitung Manual |
| --- | --- | --- |
| **Waktu Inferensi (ms)** | • Raw CSV: kolom `inference_ms`<br>• JSON: `latency_ms.inference_ms.mean` (atau `median`) | Rata-rata seluruh nilai `inference_ms` pasca-*warm-up* (`=AVERAGE(inference_ms)`). Untuk gabungan 3 run, gabungkan semua baris frame dari 3 CSV lalu rata-ratakan. |
| **Latensi Pemrosesan (ms)** | • ROS 2 CSV: `latency_ms`<br>• Standalone OpenVINO CSV: `loop_wall_ms`<br>• Ultralytics CSV: `end_to_end_wall_ms` | `=AVERAGE(...)` dari seluruh baris frame pasca-*warm-up*. Mencakup prapemrosesan, inferensi, dan pascapemrosesan. |
| **FPS Efektif** | • `N`: total baris frame di CSV (atau `results.frames_processed` / `experimental_setup.camera_frames_processed` di JSON)<br>• `T`: `setup.benchmark_seconds_measured` (ROS 2) atau `experimental_setup.duration_measured_seconds` (Ultralytics) | `FPS = N / T`. Contoh QAT Diam run_01: `1796 / 60,0058 = 29,93 FPS`. **Jangan** menghitung FPS kamera dengan `1000 / mean inference_ms` karena terdapat jeda kamera & overhead pipeline. |

---

## 3. Sumber Daya (CPU Usage & RSS)

### Lokasi File Utama
- **Tanpa ROS 2**: `resources_fp32_pytorch.csv`, `resources_synthetic_*.csv`, `resources_camera_*.csv` di [`experiments/05_op3_tanpa_ros2/`](experiments/05_op3_tanpa_ros2/).
- **Robot Diam & Bergerak (Tabel 6.8–6.10 & Gambar 6.8–6.10)** di [`experiments/06_op3_diam_dan_bergerak/operator_runs/`](experiments/06_op3_diam_dan_bergerak/operator_runs/):
  - ROS 2 OpenVINO: `<sesi>/resources/*.csv` (disampel `psutil` tiap `0,2` detik)
  - FP32 Ultralytics: `<sesi>/run_0X/resources_camera_benchmark_fp32_pytorch.csv`
  - Rekap gabungan: [`rekap_gabungan_tabel_6_7_dan_6_10.csv`](experiments/06_op3_diam_dan_bergerak/rekap_gabungan_tabel_6_7_dan_6_10.csv)

### Cara Hitung Manual

| Metrik | Kolom di `resources*.csv` | Rumus & Cara Hitung Manual | Catatan Satuan |
| --- | --- | --- | --- |
| **CPU Sistem (%)** | `system_cpu_percent` *(identik dengan `cpu_usage_percent` pada CSV ROS 2)* | • Rata-rata: `=AVERAGE(system_cpu_percent)`<br>• SD sampel: `=STDEV.S(system_cpu_percent)` | Rentang `0–100%` gabungan seluruh 16 CPU logis (thread) pada Intel Core i5-1240P. |
| **CPU Proses Detektor (%)** | `process_cpu_percent` *(identik dengan `detector_process_cpu_percent` pada CSV ROS 2)* | • Rata-rata: `=AVERAGE(process_cpu_percent)`<br>• SD sampel: `=STDEV.S(process_cpu_percent)` | `100% = 1 CPU logis penuh`. Contoh: `152,96%` ≈ `1,53` core logis. Nilai >100% normal untuk proses multithread. |
| **RSS Detektor (MB)** | `detector_rss_mb` *(CSV ROS 2)* atau `rss_bytes` *(semua CSV)* | • Konversi: `rss_mb = rss_bytes / 1.000.000`<br>• Rata-rata: `=AVERAGE(detector_rss_mb)`<br>• SD sampel: `=STDEV.S(detector_rss_mb)` | Menggunakan **MB desimal** (`bytes ÷ 1.000.000`), bukan MiB (`1.048.576`). |

> Untuk gabungan 3 pengulangan (Tabel 6.7 & Tabel 6.10), seluruh baris data dari ketiga CSV digabungkan terlebih dahulu, lalu dihitung rata-rata dan standar deviasi sampel (`ddof=1` / `STDEV.S`).
