# Verifikasi Kinerja Model Setelah Konversi OpenVINO pada VAL (Bab 6.1.3.3, Tabel 6.3)

Evaluasi pendukung pada dataset **VAL (1.213 citra, 1.525 anotasi objek)** untuk memverifikasi konsistensi akurasi setelah konversi ke format OpenVINO IR (`imgsz=640`, batch 1, CPU, IoU 0,7).

## Tabel 6.3 Perbandingan Kinerja Model YOLO11n Setelah Konversi OpenVINO pada Dataset VAL

| Metrik | FP32 PyTorch (%) | FP32 OpenVINO (%) | QAT INT8 OpenVINO (%) |
| --- | ---: | ---: | ---: |
| Precision | 94.74 | 93.62 | 86.57 |
| Recall | 94.65 | 95.76 | 93.05 |
| F1-score | 94.70 | 94.68 | 89.70 |
| mAP50 | 97.34 | 97.30 | 96.14 |
| mAP50–95 | 77.83 | 77.13 | 65.49 |

## Berkas Sumber
- JSON per model: [`val_fp32_native.json`](val_fp32_native.json), [`val_fp32_openvino.json`](val_fp32_openvino.json), [`val_qat_int8.json`](val_qat_int8.json)
- Rekap CSV: [`val_comparison.csv`](val_comparison.csv) & [`val_per_class.csv`](val_per_class.csv)
