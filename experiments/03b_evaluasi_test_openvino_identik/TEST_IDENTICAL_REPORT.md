# Evaluasi Identik Keempat Model pada Dataset Held-Out TEST (Revisi Sidang Poin 2)

Evaluasi dilakukan pada **dataset held-out `TEST` yang sama (`592` citra, `734` anotasi: `83` bola, `532` gawang, `119` robot)** dengan **konfigurasi evaluator 100% identik** di seluruh model (`split="test"`, `imgsz=640`, `batch=1`, `rect=False` / *letterbox* statis `[1, 3, 640, 640]` sesuai node detektor ROBOTIS OP3, `augment=False`, `amp=False`, `conf=0,001` dari default `conf=None`, `iou=0,7`, CPU, Ultralytics `8.4.130`, OpenVINO `2024.4.0`, NNCF `2.13.0`).

> **Catatan Konfigurasi vs Tabel 6.1 Lama:** Pada Tabel 6.1 sebelum revisi (`step06_evaluate_final_test.py`), kedua model PyTorch dievaluasi menggunakan `batch=16, rect=True` (*rectangular batch padding*), sedangkan model OpenVINO IR diekspor dengan dimensi masukan statis `[1, 3, 640, 640]` (`dynamic=False`). Penyeragaman ke `batch=1, rect=False` memastikan keempat model menerima tensor *letterbox* `640 × 640` yang identik piksel demi piksel.

---

## 1. Perbandingan Keseluruhan pada Dataset TEST (`592` Citra, Konfigurasi Identik)

| Metrik | FP32 PyTorch (%) | FP32 OpenVINO (%) | QAT PyTorch (%) | QAT INT8 OpenVINO (%) | Δ Konversi FP32 (`FP32 OV − FP32 PT`, pp) | Δ Konversi QAT (`QAT OV − QAT PT`, pp) | Δ Akhir (`QAT OV − FP32 OV`, pp) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **Precision** | 91,48 | 91,76 | 84,19 | **84,46** | +0,28 | +0,27 | −7,30 |
| **Recall** | 94,65 | 94,29 | 92,41 | **91,88** | −0,36 | −0,54 | −2,41 |
| **F1-score** | 93,04 | 93,01 | 88,11 | **88,01** | −0,03 | −0,10 | −5,00 |
| **mAP50** | 96,60 | 96,62 | 95,17 | **95,29** | +0,02 | +0,12 | −1,33 |
| **mAP50–95** | 77,87 | 77,89 | 66,27 | **65,72** | +0,02 | −0,55 | −12,17 |

---

## 2. Perbandingan Per Kelas pada Dataset TEST (`592` Citra, Konfigurasi Identik)

| Kelas Objek (`n` anotasi) | Metrik | FP32 PyTorch (%) | FP32 OpenVINO (%) | QAT PyTorch (%) | QAT INT8 OpenVINO (%) | Δ (`QAT OV − FP32 OV`, pp) |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| **Bola (`n = 83`)** | Precision | 92,68 | 92,91 | 82,10 | **83,05** | −9,87 |
| | Recall | 98,80 | 98,80 | 98,80 | **98,80** | 0,00 |
| | F1-score | 95,64 | 95,76 | 89,68 | **90,24** | −5,53 |
| | AP50 | 98,93 | 98,94 | 96,81 | **97,53** | −1,42 |
| | AP50–95 | 91,12 | 91,18 | 72,34 | **72,01** | **−19,17** |
| **Gawang (`n = 532`)** | Precision | 86,79 | 86,97 | 91,39 | **90,65** | +3,68 |
| | Recall | 87,69 | 86,60 | 81,81 | **80,20** | −6,40 |
| | F1-score | 87,24 | 86,79 | 86,34 | **85,11** | −1,68 |
| | AP50 | 92,70 | 92,75 | 92,81 | **92,52** | −0,23 |
| | AP50–95 | 57,63 | 57,64 | 54,37 | **53,71** | **−3,93** |
| **Robot (`n = 119`)** | Precision | 94,99 | 95,40 | 79,07 | **79,69** | −15,71 |
| | Recall | 97,48 | 97,48 | 96,64 | **96,64** | −0,84 |
| | F1-score | 96,22 | 96,43 | 86,98 | **87,35** | −9,08 |
| | AP50 | 98,17 | 98,17 | 95,90 | **95,81** | −2,36 |
| | AP50–95 | 84,86 | 84,86 | 72,10 | **71,44** | **−13,41** |

---

## 3. Temuan Utama
1. **Konversi ke OpenVINO tidak menurunkan akurasi model:** Pada konfigurasi *letterbox* `640 × 640` yang identik, selisih antara `FP32 PyTorch` dan `FP32 OpenVINO` hanya **`+0,02 pp` pada `mAP50`** (`96,60% → 96,62%`) dan **`+0,02 pp` pada `mAP50–95`** (`77,87% → 77,89%`). Demikian pula, `QAT PyTorch` dan `QAT INT8 OpenVINO` sangat konsisten dengan selisih **`+0,12 pp` pada `mAP50`** (`95,17% → 95,29%`) dan **`−0,55 pp` pada `mAP50–95`** (`66,27% → 65,72%`).
2. **Penurunan `mAP50–95` murni berasal dari kuantisasi penuh INT8 (bukan konversi OpenVINO):** Dibandingkan `FP32 OpenVINO`, `QAT INT8 OpenVINO` mempertahankan `mAP50` sangat tinggi di **`95,29%`** (hanya turun `1,33 pp`), tetapi mengalami penurunan `mAP50–95` sebesar **`12,17 pp`** (`77,89% → 65,72%`), terutama pada objek berdimensi piksel kecil seperti **bola** (`91,18% → 72,01%`, `−19,17 pp`, dengan *Recall* bola tetap utuh **`98,80%`**).

## Berkas Artefak
- JSON lengkap + SHA-256 artefak: [`test_all_models_identical.json`](test_all_models_identical.json)
- CSV keseluruhan: [`test_overall_identical.csv`](test_overall_identical.csv)
- CSV per kelas: [`test_per_class_identical.csv`](test_per_class_identical.csv)
