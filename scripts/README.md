# Struktur Script Penelitian (`scripts/`)

Direktori `scripts/` berisi pipeline pengembangan model tujuh langkah (**STEP 01–07**), skrip deployment & pengujian pada ROBOTIS OP3, verifikasi diagnostik NNCF/OpenVINO, serta generator grafik hasil penelitian.

## 1. Pipeline Utama Pengembangan Model (Bab 5 & Lampiran A)

| Tahap | Script | Fungsi & Keluaran Utama | Rujukan Naskah Skripsi |
| :---: | --- | --- | --- |
| **01** | [`step01_download_dataset.py`](step01_download_dataset.py) | Mengunduh dataset Roboflow `advance_vision_human` format YOLO11 | Bab 5.4.1, **Lampiran A.1** |
| **02** | [`step02_audit_dataset.py`](step02_audit_dataset.py) | Memeriksa pasangan citra-label dan validitas koordinat bounding box YOLO | Bab 5.4.1, **Kode 5.1 / A.2** |
| **03** | [`step03_train_fp32.py`](step03_train_fp32.py) | Melatih model baseline YOLO11n FP32 (100 epoch) → `experiments/01_pelatihan_fp32/` | Bab 5.4.2, **Kode 5.2 / A.3** |
| **04** | [`step04_train_qat.py`](step04_train_qat.py) | Menjalankan pelatihan fine-tuning QAT NNCF tunggal | Bab 5.4.3 |
| **05** | [`step05_select_qat_best.py`](step05_select_qat_best.py) | Menjalankan 5 kandidat QAT (C1–C5) & mempromosikan pemenang VAL (C4) → `artifacts/checkpoints/qat/` | Bab 5.4.3, **Kode 5.4 / A.5** |
| **06** | [`step06_evaluate_final_test.py`](step06_evaluate_final_test.py) | Mengevaluasi FP32 & QAT pada split held-out TEST (592 citra) → `experiments/03_evaluasi_test_pytorch/` | Bab 6.1, **Lampiran A.6 & A.11** |
| **07** | [`step07_export_openvino.py`](step07_export_openvino.py) | Mengekspor model QAT secara langsung ke OpenVINO IR & memvalidasi RMAE < 1% → `artifacts/openvino/qat_int8/` | Bab 5.4.4, **Kode 5.5 / A.7** |

## 2. Subdirektori Pendukung & Pengujian Robot

- [`run_op3.sh`](run_op3.sh): Skrip operator utama untuk menjalankan seluruh skenario pengujian pada ROBOTIS OP3 (ROS 2 maupun standalone, kondisi `diam` maupun `berjalan`).
- [`_shared/`](_shared/): Modul inti pembentukan kuantisasi NNCF (`nncf_reference_quant.py`), konversi OpenVINO (`openvino_export_core.py`), dan audit provenance model (`op3_model_audit.py`).
- [`deployment/`](deployment/README.md): Skrip pengukuran waktu komputasi & sumber daya pada ROBOTIS OP3 (`benchmark_op3.py` — **Lampiran A.12**, `benchmark_op3_pytorch.py`, `run_op3_qat_experiments.py` — **Lampiran A.13**).
- [`diagnostics/`](diagnostics/README.md): Implementasi siklus trainer NNCF QAT (`smoke_train_qat.py` — **Kode 5.3 / Lampiran A.4**), evaluasi VAL pascakonversi OpenVINO (`evaluate_server_val.py` — **Tabel 6.3**), dan pemeriksaan lingkungan GPU/CPU.
- [`reporting/`](reporting/): Generator grafik SVG resmi skripsi (`generate_sidang_svg_figures.py` & `generate_thesis_figures.py`) ke [`docs/figures/`](../docs/figures/README.md).
