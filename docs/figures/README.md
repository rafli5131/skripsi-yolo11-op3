# Galeri Grafik Hasil Penelitian (`SKRIPSI Final.docx`)

Seluruh grafik di direktori ini dibuat langsung dari data pengukuran CSV/JSON yang tersimpan di [`experiments/`](../../experiments/) dan [`artifacts/`](../../artifacts/) melalui skrip [`scripts/reporting/generate_sidang_svg_figures.py`](../../scripts/reporting/generate_sidang_svg_figures.py).

| Gambar di Skripsi | Berkas Grafik | Sumber Data |
| --- | --- | --- |
| **Gambar 3.4** Proporsi TRAIN, VAL, dan TEST | [`gambar_3_4_proporsi_dataset.svg`](gambar_3_4_proporsi_dataset.svg) | [`data/dataset/data.yaml`](../../data/dataset/data.yaml) |
| **Gambar 5.20** Kurva Pelatihan & Validasi FP32 | [`gambar_5_20_kurva_pelatihan_fp32.svg`](gambar_5_20_kurva_pelatihan_fp32.svg) | [`experiments/01_pelatihan_fp32/results.csv`](../../experiments/01_pelatihan_fp32/results.csv) |
| **Gambar 5.21** Perkembangan Kandidat Model QAT | [`gambar_5_21_kandidat_qat.svg`](gambar_5_21_kandidat_qat.svg) | [`artifacts/checkpoints/qat/selection_manifest.json`](../../artifacts/checkpoints/qat/selection_manifest.json) |
| **Gambar 6.1** Kinerja YOLO11n Sebelum & Sesudah QAT | [`gambar_6_1_kinerja_sebelum_sesudah_qat.svg`](gambar_6_1_kinerja_sebelum_sesudah_qat.svg) | [`experiments/03_evaluasi_test_pytorch/comparison.csv`](../../experiments/03_evaluasi_test_pytorch/comparison.csv) |
| **Gambar 6.2** Perbandingan AP50 per Kelas | [`gambar_6_2_ap50_per_kelas.svg`](gambar_6_2_ap50_per_kelas.svg) | [`experiments/03_evaluasi_test_pytorch/comparison.csv`](../../experiments/03_evaluasi_test_pytorch/comparison.csv) |
| **Gambar 6.3** Perbandingan AP50–95 per Kelas | [`gambar_6_3_ap50_95_per_kelas.svg`](gambar_6_3_ap50_95_per_kelas.svg) | [`experiments/03_evaluasi_test_pytorch/comparison.csv`](../../experiments/03_evaluasi_test_pytorch/comparison.csv) |
| **Gambar 6.4** Boxplot Waktu Sintetis Tanpa ROS 2 | [`gambar_6_4_boxplot_waktu_sintetis.svg`](gambar_6_4_boxplot_waktu_sintetis.svg) | [`experiments/05_op3_tanpa_ros2/`](../../experiments/05_op3_tanpa_ros2/) |
| **Gambar 6.5** FPS Efektif Tanpa ROS 2 | [`gambar_6_5_fps_tanpa_ros2.svg`](gambar_6_5_fps_tanpa_ros2.svg) | [`experiments/05_op3_tanpa_ros2/comparison_three_models.csv`](../../experiments/05_op3_tanpa_ros2/comparison_three_models.csv) |
| **Gambar 6.6** Waktu Inferensi & Latensi (Diam vs Bergerak) | [`gambar_6_6_waktu_komputasi_diam_bergerak.svg`](gambar_6_6_waktu_komputasi_diam_bergerak.svg) | [`experiments/06_op3_diam_dan_bergerak/rekap_gabungan_tabel_6_7_dan_6_10.csv`](../../experiments/06_op3_diam_dan_bergerak/rekap_gabungan_tabel_6_7_dan_6_10.csv) |
| **Gambar 6.7** FPS Efektif Ketiga Model (Diam vs Bergerak) | [`gambar_6_7_fps_diam_bergerak.svg`](gambar_6_7_fps_diam_bergerak.svg) | [`experiments/06_op3_diam_dan_bergerak/rekap_gabungan_tabel_6_7_dan_6_10.csv`](../../experiments/06_op3_diam_dan_bergerak/rekap_gabungan_tabel_6_7_dan_6_10.csv) |
| **Gambar 6.8** Penggunaan CPU Sistem | [`gambar_6_8_cpu_sistem_diam_bergerak.svg`](gambar_6_8_cpu_sistem_diam_bergerak.svg) | [`experiments/06_op3_diam_dan_bergerak/rekap_gabungan_tabel_6_7_dan_6_10.csv`](../../experiments/06_op3_diam_dan_bergerak/rekap_gabungan_tabel_6_7_dan_6_10.csv) |
| **Gambar 6.9** Penggunaan CPU Proses Detektor | [`gambar_6_9_cpu_proses_diam_bergerak.svg`](gambar_6_9_cpu_proses_diam_bergerak.svg) | [`experiments/06_op3_diam_dan_bergerak/rekap_gabungan_tabel_6_7_dan_6_10.csv`](../../experiments/06_op3_diam_dan_bergerak/rekap_gabungan_tabel_6_7_dan_6_10.csv) |
| **Gambar 6.10** Penggunaan RSS Proses Detektor | [`gambar_6_10_rss_detektor_diam_bergerak.svg`](gambar_6_10_rss_detektor_diam_bergerak.svg) | [`experiments/06_op3_diam_dan_bergerak/rekap_gabungan_tabel_6_7_dan_6_10.csv`](../../experiments/06_op3_diam_dan_bergerak/rekap_gabungan_tabel_6_7_dan_6_10.csv) |

## Pratinjau Grafik Utama

![Gambar 6.1](gambar_6_1_kinerja_sebelum_sesudah_qat.svg)

![Gambar 6.4](gambar_6_4_boxplot_waktu_sintetis.svg)

![Gambar 6.6](gambar_6_6_waktu_komputasi_diam_bergerak.svg)

![Gambar 6.7](gambar_6_7_fps_diam_bergerak.svg)

![Gambar 6.8](gambar_6_8_cpu_sistem_diam_bergerak.svg)

![Gambar 6.9](gambar_6_9_cpu_proses_diam_bergerak.svg)

![Gambar 6.10](gambar_6_10_rss_detektor_diam_bergerak.svg)
