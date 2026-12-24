# Perbandingan FP32 dan QAT PyTorch

## Status

**DONE — laporan dibuat dari hasil evaluasi native PyTorch yang sudah dibekukan.**
Tidak ada model yang dimuat dan tidak ada inference/evaluasi ulang yang dijalankan.

Split: `TEST (frozen existing reports; no re-evaluation)`; images: `592`; annotations: `734`.

## Metrik keseluruhan

| Metrik | FP32 PyTorch | QAT PyTorch | Delta absolut | Delta relatif |
|---|---:|---:|---:|---:|
| precision | 0.931347 | 0.867069 | -0.064278 | -6.901609% |
| recall | 0.950572 | 0.933103 | -0.017469 | -1.837749% |
| F1 | 0.940861 | 0.898875 | -0.041986 | -4.462555% |
| mAP50 | 0.964232 | 0.953929 | -0.010303 | -1.068512% |
| mAP50-95 | 0.779908 | 0.657343 | -0.122565 | -15.715358% |
| Latency (ms/image; diagnostic GPU) | 2.822238 | 13.805566 | 10.983328 | 389.170835% |
| FPS (derived; diagnostic GPU) | 354.328709 | 72.434553 | -281.894155 | -79.557244% |

## Metrik per kelas

| Kelas | Metrik | FP32 PyTorch | QAT PyTorch | Delta absolut | Delta relatif |
|---|---|---:|---:|---:|---:|
| ball | precision | 0.972209 | 0.904985 | -0.067224 | -6.914519% |
| ball | recall | 0.987952 | 0.975904 | -0.012048 | -1.219512% |
| ball | F1 | 0.980017 | 0.939107 | -0.040910 | -4.174380% |
| ball | mAP50 | 0.984762 | 0.976302 | -0.008460 | -0.859117% |
| ball | mAP50-95 | 0.912989 | 0.733423 | -0.179566 | -19.667960% |
| gawang | precision | 0.846951 | 0.890228 | 0.043276 | 5.109649% |
| gawang | recall | 0.885338 | 0.845865 | -0.039474 | -4.458599% |
| gawang | F1 | 0.865720 | 0.867479 | 0.001760 | 0.203275% |
| gawang | mAP50 | 0.923352 | 0.923365 | 0.000013 | 0.001354% |
| gawang | mAP50-95 | 0.568273 | 0.532279 | -0.035994 | -6.333888% |
| robot | precision | 0.974881 | 0.805994 | -0.168886 | -17.323808% |
| robot | recall | 0.978425 | 0.977539 | -0.000885 | -0.090500% |
| robot | F1 | 0.976650 | 0.883517 | -0.093133 | -9.535927% |
| robot | mAP50 | 0.984581 | 0.962120 | -0.022461 | -2.281281% |
| robot | mAP50-95 | 0.858462 | 0.706326 | -0.152136 | -17.721918% |

## Interpretasi

- Precision, recall, mAP, dan F1 berasal dari evaluasi native PyTorch pada TEST yang telah dilakukan sebelumnya.
- Latency/FPS adalah pengukuran diagnostik GPU dari evaluator, bukan benchmark deployment ROBOTIS OP3.
- CPU utilization dan RAM tidak tersedia pada laporan ini; keduanya memerlukan benchmark terkontrol di perangkat target.
- Perbedaan ini membandingkan kualitas model PyTorch FP32 dengan model PyTorch QAT, bukan validitas ekspor OpenVINO.
- TEST tidak dibaca ulang, tidak dipakai untuk training, kalibrasi, tuning, atau pemilihan checkpoint dalam pembuatan laporan ini.

## Artefak terkait

- FP32 report: `C:\Users\rafli\OneDrive\Skripsi\skripsi-yolo11-op3\experiments\final_test\fp32_test_metrics.json`
- QAT report: `C:\Users\rafli\OneDrive\Skripsi\skripsi-yolo11-op3\experiments\final_test\qat_test_metrics.json`
- JSON comparison: `C:\Users\rafli\OneDrive\Skripsi\skripsi-yolo11-op3\experiments\final_test\pytorch_comparison.json`
- CSV comparison: `C:\Users\rafli\OneDrive\Skripsi\skripsi-yolo11-op3\experiments\final_test\pytorch_comparison.csv`
