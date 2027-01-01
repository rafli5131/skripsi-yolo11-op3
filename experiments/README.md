# Indeks Hasil Pengujian Skripsi (`experiments/`)

Direktori `experiments/` telah dirapikan dan diberi nomor urut mengikuti tahapan pada **Bab 5 (Implementasi)** dan **Bab 6 (Pengujian)** di naskah `SKRIPSI Final.docx`. Seluruh eksperimen gagal, uji coba awal protokol `BEST_EFFORT`, dan komparator di luar batasan masalah telah dipindahkan ke [`archive/`](../archive/README.md).

## Peta Folder ke Tabel & Gambar pada Naskah Skripsi

| Folder | Tahap Penelitian | Tabel & Gambar di Skripsi | Rekap Cepat (Markdown & CSV) |
| --- | --- | --- | --- |
| [`01_pelatihan_fp32/`](01_pelatihan_fp32/) | Pelatihan baseline YOLO11n FP32 (100 epoch, `AdamW`, GPU AI Center FILKOM) | **Tabel 5.1**, **Gambar 5.20** | [`TABEL_5_1_PELATIHAN_FP32.md`](01_pelatihan_fp32/TABEL_5_1_PELATIHAN_FP32.md) · [`results.csv`](01_pelatihan_fp32/results.csv) |
| [`02_seleksi_qat/`](02_seleksi_qat/) | Fine-tuning & seleksi 5 kandidat QAT NNCF (C1–C5) pada split VAL (pemenang: **C4 epoch 5**) | **Tabel 5.2**, **Gambar 5.21** | [`TABEL_5_2_SELEKSI_KANDIDAT_QAT.md`](02_seleksi_qat/TABEL_5_2_SELEKSI_KANDIDAT_QAT.md) · [`tabel_5_2_kandidat_qat.csv`](02_seleksi_qat/tabel_5_2_kandidat_qat.csv) |
| [`03_evaluasi_test_pytorch/`](03_evaluasi_test_pytorch/) | Evaluasi kualitas deteksi FP32 vs QAT sebelum konversi pada held-out **TEST** (592 citra, `batch=16, rect=True`) | **Tabel 6.1**, **Tabel 6.2**, **Gambar 6.1–6.3** | [`TABEL_6_1_DAN_6_2_EVALUASI_TEST.md`](03_evaluasi_test_pytorch/TABEL_6_1_DAN_6_2_EVALUASI_TEST.md) · [`comparison.csv`](03_evaluasi_test_pytorch/comparison.csv) |
| [`03b_evaluasi_test_openvino_identik/`](03b_evaluasi_test_openvino_identik/) | Evaluasi identik keempat model (`FP32 PyTorch`, `FP32 OpenVINO`, `QAT PyTorch`, `QAT INT8 OpenVINO`) pada **TEST** (592 citra, `batch=1, rect=False`) | **Tabel 6.3** (Revisi Sidang) | [`TEST_IDENTICAL_REPORT.md`](03b_evaluasi_test_openvino_identik/TEST_IDENTICAL_REPORT.md) · [`test_overall_identical.csv`](03b_evaluasi_test_openvino_identik/test_overall_identical.csv) |
| [`04_verifikasi_val_openvino/`](04_verifikasi_val_openvino/) | Evaluasi pendukung pascakonversi OpenVINO pada split **VAL** (1.213 citra) | Subbab 6.1.3.3 (pendukung) | [`VAL_METRICS_REPORT.md`](04_verifikasi_val_openvino/VAL_METRICS_REPORT.md) · [`val_comparison.csv`](04_verifikasi_val_openvino/val_comparison.csv) |
| [`05_op3_tanpa_ros2/`](05_op3_tanpa_ros2/) | Benchmark waktu komputasi pada CPU ROBOTIS OP3 tanpa ROS 2 (Sintetis 300 iterasi & Kamera 60s) | **Tabel 6.4**, Subbab 6.2.3.2, **Gambar 6.4–6.5** | [`TABEL_6_4_OP3_TANPA_ROS2.md`](05_op3_tanpa_ros2/TABEL_6_4_OP3_TANPA_ROS2.md) · [`tabel_6_4_sintetis_tanpa_ros2.csv`](05_op3_tanpa_ros2/tabel_6_4_sintetis_tanpa_ros2.csv) |
| [`06_op3_diam_dan_bergerak/`](06_op3_diam_dan_bergerak/) | Pengujian waktu komputasi, CPU sistem, CPU proses, & RSS detektor pada kondisi **Diam** & **Bergerak** (18 run + 18 video `.avi`) | **Tabel 6.5 s.d. Tabel 6.10**, **Gambar 6.6–6.10** | [`TABEL_6_5_SAMPAI_6_10_OP3_DIAM_BERGERAK.md`](06_op3_diam_dan_bergerak/TABEL_6_5_SAMPAI_6_10_OP3_DIAM_BERGERAK.md) |

---

## Rincian 7 Sesi Final di `06_op3_diam_dan_bergerak/operator_runs/`

Ketujuh folder sesi di bawah ini memuat **18 pengulangan resmi** (masing-masing ~60 detik dengan bukti rekaman video beranotasi `.avi`, berkas waktu per-frame `.csv`, dan sampel `psutil` `.csv` setiap 0,2 detik):

1. **FP32 Ultralytics — Kondisi Diam (Ulangan 1–3)**: [`20261130T085013_fp32_pytorch_camera_diam_17409/`](06_op3_diam_dan_bergerak/operator_runs/20261130T085013_fp32_pytorch_camera_diam_17409/)
2. **FP32 Ultralytics — Kondisi Bergerak (Ulangan 1–3)**: [`20261214T052049_fp32_pytorch_camera_berjalan_8015/`](06_op3_diam_dan_bergerak/operator_runs/20261214T052049_fp32_pytorch_camera_berjalan_8015/)
3. **FP32 OpenVINO (ROS 2) — Kondisi Diam (Ulangan 1)**: [`20261130T084848_fp32_ros_diam_17170/`](06_op3_diam_dan_bergerak/operator_runs/20261130T084848_fp32_ros_diam_17170/)
4. **FP32 OpenVINO (ROS 2) — Kondisi Diam (Ulangan 2–3)**: [`20261214T051333_fp32_ros_diam_6713/`](06_op3_diam_dan_bergerak/operator_runs/20261214T051333_fp32_ros_diam_6713/)
5. **FP32 OpenVINO (ROS 2) — Kondisi Bergerak (Ulangan 1–3)**: [`20261214T051721_fp32_ros_berjalan_7523/`](06_op3_diam_dan_bergerak/operator_runs/20261214T051721_fp32_ros_berjalan_7523/)
6. **QAT INT8 OpenVINO (ROS 2) — Kondisi Diam (Ulangan 1–3)**: [`20261130T084512_qat_int8_ros_diam_16709/`](06_op3_diam_dan_bergerak/operator_runs/20261130T084512_qat_int8_ros_diam_16709/)
7. **QAT INT8 OpenVINO (ROS 2) — Kondisi Bergerak (Ulangan 1–3)**: [`20261130T085351_qat_int8_ros_berjalan_17781/`](06_op3_diam_dan_bergerak/operator_runs/20261130T085351_qat_int8_ros_berjalan_17781/)
