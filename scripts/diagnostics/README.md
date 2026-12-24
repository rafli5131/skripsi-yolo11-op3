# Modul Verifikasi & Evaluasi Pendukung (`scripts/diagnostics/`)

Direktori ini menyimpan modul implementasi siklus trainer NNCF QAT, evaluasi VAL pascakonversi OpenVINO, serta perkakas diagnostik lingkungan:

- [`smoke_train_qat.py`](smoke_train_qat.py): Implementasi pembentukan model NNCF QAT (`create_compressed_model`), inisialisasi rentang aktivasi (`initialize_ranges`), dan loop pelatihan QAT yang dipanggil oleh `step05_select_qat_best.py` — **Kode Program 5.3 / Lampiran A.4**.
- [`evaluate_server_val.py`](evaluate_server_val.py): Evaluasi kualitas deteksi pada split **VAL** (1.213 citra) untuk membandingkan `FP32 PyTorch`, `FP32 OpenVINO`, dan `QAT INT8 OpenVINO` — sumber **Tabel 6.3** di [`experiments/04_verifikasi_val_openvino/`](../../experiments/04_verifikasi_val_openvino/).
- [`compare_pytorch_fp32_qat.py`](compare_pytorch_fp32_qat.py): Membuat ringkasan perbandingan metrik TEST dari JSON beku di [`experiments/03_evaluasi_test_pytorch/`](../../experiments/03_evaluasi_test_pytorch/).
- `probe_qat_compatibility.py`, `verify_nncf_reference_quant.py`, `diagnose_qat_cpu_cuda.py`, `diagnose_qat_export_state.py`, `diagnose_gpu.py`, `diagnose_system.py`, `verify_torch_cuda.py`: Alat bantu diagnostik kompatibilitas selama tahap rekayasa awal.
