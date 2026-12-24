# Evaluasi Kinerja Deteksi pada Held-out TEST (Bab 6.1, Tabel 6.1 & Tabel 6.2)

Evaluasi dilakukan pada dataset **TEST (592 citra, 734 anotasi objek)** sebelum konversi ke OpenVINO.

## Tabel 6.1 Hasil Pengujian Kinerja Model YOLO11n Sebelum dan Sesudah QAT

| Metrik | FP32 PyTorch (%) | QAT PyTorch (%) | Selisih (poin persentase) |
| --- | ---: | ---: | ---: |
| Precision | 93.13 | 86.71 | -6.43 |
| Recall | 95.06 | 93.31 | -1.75 |
| F1-score | 94.09 | 89.89 | -4.20 |
| mAP50 | 96.42 | 95.39 | -1.03 |
| mAP50–95 | 77.99 | 65.73 | -12.26 |

## Tabel 6.2 Hasil Pengujian AP Berdasarkan Kelas Objek

| Kelas | AP50 FP32 (%) | AP50 QAT (%) | AP50–95 FP32 (%) | AP50–95 QAT (%) |
| --- | ---: | ---: | ---: | ---: |
| Bola | 98.48 | 97.63 | 91.30 | 73.34 |
| Gawang | 92.34 | 92.34 | 56.83 | 53.23 |
| Robot | 98.46 | 96.21 | 85.85 | 70.63 |

## Berkas Sumber
- Metrik mentah FP32: [`fp32_test_metrics.json`](fp32_test_metrics.json) & plot [`fp32_plots/`](fp32_plots/)
- Metrik mentah QAT (Kandidat C4): [`qat_test_metrics.json`](qat_test_metrics.json) & plot [`qat_plots/`](qat_plots/)
- Tabel CSV perbandingan: [`comparison.csv`](comparison.csv)
