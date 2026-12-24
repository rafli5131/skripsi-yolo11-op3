# Deployment & Pengujian pada ROBOTIS OP3 (`scripts/deployment/`)

Direktori ini berisi perkakas pengukuran waktu komputasi (inferensi, latensi pemrosesan, FPS efektif) serta penggunaan sumber daya (`CPU sistem`, `CPU proses`, dan `RSS detektor` melalui `psutil`) pada komputer bawaan ROBOTIS OP3 (**Intel NUC12WSHi5**).

## Daftar Skrip Utama
- [`benchmark_op3.py`](benchmark_op3.py): Pengukuran waktu komputasi model OpenVINO (`FP32 OpenVINO` & `QAT INT8 OpenVINO`) tanpa ROS 2 pada mode `synthetic` (300 iterasi) dan `camera` (60 detik) — **Lampiran A.12** & **Tabel 6.4**.
- [`benchmark_op3_pytorch.py`](benchmark_op3_pytorch.py): Pengukuran pembanding model `FP32 Ultralytics` (`best.pt`) pada CPU ROBOTIS OP3 (mode sintetis & kamera, kondisi `diam` maupun `berjalan`).
- [`run_op3_qat_experiments.py`](run_op3_qat_experiments.py): Runner otomatis pengujian terintegrasi ROS 2 (`3 × 60 detik`, `QoS RELIABLE depth 1`, warm-up 30 inferensi + 30 frame kamera, perekaman bukti video `.avi`) — **Lampiran A.13** & **Tabel 6.5–6.10**.
- [`build_op3_model_comparison.py`](build_op3_model_comparison.py) & [`build_op3_thesis_tables.py`](build_op3_thesis_tables.py): Utilitas perangkum CSV/JSON hasil benchmark ke tabel ringkasan.
- [`audit_hardware_op3.py`](audit_hardware_op3.py), [`audit_op3_models.py`](audit_op3_models.py), [`verify_op3_ros_topics.py`](verify_op3_ros_topics.py): Pemeriksaan kesiapan perangkat keras, berkas model, dan topik ROS 2 sebelum pengambilan data.
- [`test_op3_operator_commands.py`](test_op3_operator_commands.py) & [`test_op3_thesis_tables.py`](test_op3_thesis_tables.py): Unit test verifikasi argumen runner operator dan perhitungan statistik tabel.

## Menjalankan Pengujian Melalui Entrypoint Operator

Gunakan [`scripts/run_op3.sh`](../run_op3.sh) dari root repositori pada ROBOTIS OP3:

```bash
# Pengujian ROS 2 (FP32 OpenVINO & QAT INT8 OpenVINO)
bash scripts/run_op3.sh --model qat --action ros --condition diam
bash scripts/run_op3.sh --model qat --action ros --condition berjalan
bash scripts/run_op3.sh --model fp32 --action ros --condition diam
bash scripts/run_op3.sh --model fp32 --action ros --condition berjalan

# Pengujian FP32 Ultralytics (3 pengulangan x 60 detik)
bash scripts/run_op3.sh --model non_openvino --action camera --condition diam --runs 3
bash scripts/run_op3.sh --model non_openvino --action camera --condition berjalan --runs 3
```

Hasil pengujian resmi yang digunakan pada Bab 6 tersimpan di [`experiments/05_op3_tanpa_ros2/`](../../experiments/05_op3_tanpa_ros2/) dan [`experiments/06_op3_diam_dan_bergerak/`](../../experiments/06_op3_diam_dan_bergerak/).
