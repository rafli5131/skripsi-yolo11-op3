# Penjelasan Lengkap Setiap File & Fungsi Kode di Repositori

Dokumen ini menjelaskan **seluruh 56 berkas kode aktif** (55 berkas Python `.py` dan 1 berkas shell `.sh`) di repositori `skripsi-yolo11-op3`, lengkap dengan fungsi setiap `class` dan `def` serta nomor barisnya.

Tujuannya supaya saat **sidang skripsi**, kamu bisa langsung mencari nama file atau fungsi apa pun yang ditunjuk penguji dan menjelaskannya dengan jelas tanpa bingung — **tanpa mengubah file kode asli** sehingga nomor baris di `SKRIPSI Final.docx` dan Lampiran A tetap utuh.

> **Cara cepat mencari saat sidang:** tekan `Ctrl + F`, ketik nama file (mis. `detector.py`) atau nama fungsi (mis. `letterbox`, `select_best`, `postprocess`, `validate_line`).

---

## Daftar Kelompok Kode

1. [Pipeline Utama Skripsi (`scripts/step01` – `step07`)](#1-pipeline-utama-skripsi-scriptsstep01--step07)
2. [Modul Inti Bersama (`scripts/_shared/`)](#2-modul-inti-bersama-scripts_shared)
3. [Paket ROS 2 Deteksi Objek (`ros2_ws/src/yolo11_op3_vision/`)](#3-paket-ros-2-deteksi-objek-ros2_wssrcyolo11_op3_vision)
4. [Pengujian & Deployment pada ROBOTIS OP3 (`scripts/deployment/` & `run_op3.sh`)](#4-pengujian--deployment-pada-robotis-op3-scriptsdeployment--run_op3sh)
5. [Verifikasi Teknis & Evaluasi Pendukung (`scripts/diagnostics/`)](#5-verifikasi-teknis--evaluasi-pendukung-scriptsdiagnostics)
6. [Pembuatan Grafik Skripsi (`scripts/reporting/`)](#6-pembuatan-grafik-skripsi-scriptsreporting)

---

## 1. Pipeline Utama Skripsi (`scripts/step01` – `step07`)

Ini adalah 7 skrip inti metodologi yang dipakai pada **Bab 5** dan **Lampiran A**.

### 1.1 `scripts/step01_download_dataset.py` (136 baris) — *Lampiran A.1*
Mengunduh dataset deteksi objek (`ball`, `gawang`, `robot`) dari Roboflow dalam format `YOLO11`.

| Fungsi / Baris | Kegunaan |
| --- | --- |
| `project_root()` (L35) | Mencari folder root repositori (yang berisi `pyproject.toml`) supaya path selalu konsisten. |
| `require_environment()` (L42) | Membaca variabel wajib dari `.env` (`ROBOFLOW_API_KEY` dan `ROBOFLOW_VERSION`); berhenti jika kosong. |
| `normalize_names()` (L49) | Menyamakan format daftar nama kelas dari `data.yaml` bawaan Roboflow menjadi dict `{0: "ball", 1: "gawang", 2: "robot"}`. |
| `locate_dataset_root()` (L68) | Menemukan lokasi folder hasil unduhan Roboflow yang berisi `data.yaml`. |
| `main()` (L90) | Menjalankan proses unduh `version.download("YOLO11")` ke `data/raw/advance_vision_human` dan memverifikasi struktur awalnya. |

### 1.2 `scripts/step02_audit_dataset.py` (183 baris) — *Kode Program 5.1 / Lampiran A.2*
Memeriksa kualitas dan keutuhan anotasi YOLO sebelum dipakai training.

| Kelas / Fungsi / Baris | Kegunaan |
| --- | --- |
| `class SplitAudit` (L37) | Wadah data hasil audit untuk satu split (`train`, `valid`, atau `test`): jumlah gambar, label, background, error, dll. |
| `parse_arguments()` (L50) | Membaca argumen baris perintah (mis. lokasi dataset / opsi penulisan ulang YAML). |
| `image_files()` (L56) | Mengambil daftar semua file citra (`.jpg`, `.png`, dll.) di folder `images/`. |
| `label_files()` (L60) | Mengambil daftar semua file anotasi `.txt` di folder `labels/`. |
| `validate_line()` (L64) | **Inti audit:** mengecek satu baris label YOLO apakah punya tepat 5 token (`class_id x_center y_center width height`), ID kelas valid (`0, 1, 2`), nilai berhingga (`isfinite`), pusat `0..1`, serta lebar/tinggi `(0, 1]`. |
| `audit_split()` (L81) | Memeriksa satu split penuh: mencocokkan pasangan gambar–label, mendeteksi label yatim (*orphan*), menghitung citra *background* (label kosong), dan memvalidasi tiap baris dengan `validate_line()`. |
| `print_split()` (L120) | Menampilkan ringkasan hasil audit split ke terminal secara rapi. |
| `normalized_split_path()` (L134) | Mengubah path folder split menjadi path absolut yang valid untuk `data/dataset/data.yaml`. |
| `main()` (L144) | Mengaudit `train`, `valid`, `test`; jika lolos, menulis ulang `data/dataset/data.yaml` yang bersih. |

### 1.3 `scripts/step03_train_fp32.py` (264 baris) — *Kode Program 5.2 / Lampiran A.3*
Melatih model baseline **YOLO11n FP32** selama 100 epoch dari bobot pralatih `yolo11n.pt`.

| Fungsi / Baris | Kegunaan |
| --- | --- |
| `project_root()` (L45) | Memastikan skrip dijalankan dari root repositori. |
| `parse_arguments()` (L52) | Membaca opsi `--resume`, `--enable-wandb`, `--wandb-project`, dan `--wandb-name`. |
| `require_cuda()` (L76) | Mengecek ketersediaan GPU CUDA dan menampilkan nama GPU serta kapasitas VRAM. |
| `resolve_resume_checkpoint()` (L88) | Menentukan file checkpoint `last.pt` yang dipakai jika training dilanjutkan (`--resume`). |
| `serializable_metrics()` (L100) | Mengubah metrik per epoch dari trainer Ultralytics menjadi angka standar JSON agar mudah dicatat. |
| `initialize_wandb()` (L110) | Menyalakan pencatatan opsional ke Weights & Biases (hanya jika `--enable-wandb` dipakai). |
| `write_manifest()` (L129) | Menulis metadata training (versi PyTorch, GPU, hyperparameter, status `started`/`completed`/`failed`) ke `manifest.json`. |
| `main()` (L134) | Memuat `configs/base.yaml` dan `data.yaml`, menyiapkan `train_arguments` (Tabel 5.1), lalu menjalankan `model.train(**train_arguments)`. |

### 1.4 `scripts/step04_train_qat.py` (573 baris)
Menjalankan pelatihan **true NNCF QAT** tunggal dengan dukungan *resume* penuh termasuk state quantizer NNCF.

| Kelas / Fungsi / Baris | Kegunaan |
| --- | --- |
| `class FinalQATStop` (L83) | Exception khusus untuk menghentikan run secara aman jika state QAT tidak valid. |
| `parse_args()` (L87) | Membaca argumen baris perintah (epoch, LR, resume, dll.). |
| `cpu_state_dict()` (L109) | Menyalin bobot model ke CPU supaya aman disimpan ke file checkpoint. |
| `read_resume_payload()` (L113) | Membaca isi checkpoint QAT untuk memastikan state NNCF, optimizer, dan scheduler lengkap saat *resume*. |
| `class FinalQATDetectionTrainer` (L137) | Turunan `DetectionTrainer` Ultralytics yang disisipi NNCF fake quantization. |
| `↳ __init__()` (L140) | Menyiapkan parameter tambahan khusus resume dan state QAT. |
| `↳ get_model()` (L146) | Membentuk model QAT menggunakan NNCF (`create_compressed_model`), memulihkan bobot/state jika resume, dan menginisialisasi rentang aktivasi. |
| `↳ _install_resume_quantizer_counter()` (L188) | Memasang penghitung berapa kali modul fake quantizer dipanggil selama forward pass untuk bukti bahwa QAT benar-benar aktif. |
| `↳ resume_training()` (L199) | Memulihkan state optimizer, learning rate scheduler, dan EMA setelah Ultralytics selesai membangunnya. |
| `↳ save_model()` (L222) | Menyimpan `qat_best.pt`/`qat_last.pt` lengkap dengan bobot model, `compression_state` NNCF, dan konfigurasi struktur. |
| `initialize_wandb()` (L262) | Logging opsional ke W&B. |
| `checkpoint_format_file()` (L290) | Menulis `nncf_checkpoint_format.json` yang menjelaskan isi & struktur checkpoint QAT. |
| `freeze_artifacts()` (L312) | Menyalin artefak QAT yang sudah lolos verifikasi *reload* ke `artifacts/checkpoints/qat/`. |
| `reload_only()` (L336) | Menyelesaikan verifikasi *reload* & *freeze* untuk run QAT yang training-nya sudah selesai. |
| `main()` (L389) | Mengatur alur penuh: cek CUDA, aktifkan backend pure-PyTorch NNCF (jika tanpa `nvcc`), jalankan training QAT, lalu verifikasi *reload*. |

### 1.5 `scripts/step05_select_qat_best.py` (423 baris) — *Kode Program 5.4 / Lampiran A.5*
Menjalankan pencarian 5 kandidat QAT (C1–C5 pada Tabel 5.2) dan memilih yang terbaik **hanya dari split VAL**.

| Kelas / Fungsi / Baris | Kegunaan |
| --- | --- |
| `class TuneStop` (L35) | Exception terkendali jika konfigurasi atau hasil kandidat QAT tidak valid. |
| `parse_args()` (L39) | Membaca argumen seperti `--config`, `--dry-run`, `--force`. |
| `load_config()` (L60) | Memuat dan memvalidasi ruang pencarian dari `configs/qat_best_search.yaml`. |
| `normalized_candidate()` (L75) | Menggabungkan parameter umum (`common`) dengan parameter khusus tiap kandidat (C1–C5). |
| `candidate_paths()` (L118) | Menghasilkan path folder output run dan artefak untuk satu kandidat. |
| `passed_manifest()` (L125) | Mengecek apakah suatu kandidat sudah pernah selesai dan lolos validasi sebelumnya (supaya tidak diulang). |
| `child_code()` (L135) | Menyiapkan skrip Python anak yang menjalankan satu kandidat QAT lewat `smoke_train_qat.py`. |
| `run_candidate()` (L169) | Menjalankan satu kandidat QAT dalam proses terpisah (isolasi memori GPU) dan mendukung auto-resume. |
| `annotate_manifest()` (L210) | Menambahkan label hyperparameter kandidat dan penanda `TEST split used = false` ke manifest kandidat. |
| `metric()` (L228) | Mengambil nilai metrik VAL tertentu (mis. `mAP50-95`) dari manifest kandidat. |
| `select_best()` (L245) | **Inti seleksi:** membandingkan semua kandidat berdasarkan `mAP50-95` sebagai metrik utama, dengan *tie-breaker* `mAP50`, `precision`, dan `recall` di split VAL. |
| `promote()` (L262) | Menyalin pemenang (kandidat **C4**, epoch ke-5) ke lokasi kanonis `artifacts/checkpoints/qat/`. |
| `write_selection_manifest()` (L309) | Menyimpan `selection_manifest.json` berisi seluruh perbandingan C1–C5 dan bukti bahwa TEST tidak dipakai. |
| `main()` (L364) | Menjalankan semua kandidat berurutan, memanggil `select_best()`, lalu `promote()` ke folder final. |

### 1.6 `scripts/step06_evaluate_final_test.py` (512 baris) — *Lampiran A.6 & A.11*
Mengevaluasi model **FP32 PyTorch** dan **QAT PyTorch terpilih (C4)** satu kali pada split **held-out TEST** (592 citra, 734 anotasi).

| Kelas / Fungsi / Baris | Kegunaan |
| --- | --- |
| `class EvaluationStop` (L69) | Exception terkendali jika evaluasi TEST tidak memenuhi syarat. |
| `class ReadOnlyTestYOLODataset` (L73) | Turunan `YOLODataset` agar penulisan file cache label diarahkan keluar dari folder dataset TEST (dataset TEST tetap murni *read-only*). |
| `↳ _load_or_scan_cache()` (L80) | Mengalihkan path penyimpanan cache hasil scan label ke folder cache lokal. |
| `resolve_split()` (L86) | Mencari path folder gambar untuk split `train`/`val`/`test`. |
| `load_dataset_definition()` (L106) | Membaca `data/dataset/data.yaml` dan memvalidasi pemetaan 3 kelas (`ball`, `gawang`, `robot`). |
| `evaluation_args()` (L135) | Mengembalikan konfigurasi evaluator Ultralytics yang identik untuk FP32 & QAT (`split="test"`, `imgsz=640`, `rect=True`, `augment=False`, `iou=0.7`, `conf=None`/0.001). |
| `build_test_dataset()` (L162) | Membangun objek `ReadOnlyTestYOLODataset` khusus split TEST. |
| `annotation_count()` (L189) | Menghitung total baris anotasi ground truth (734 objek). |
| `f1_score()` (L193) | Menghitung rata-rata harmonik `2*P*R / (P+R)`. |
| `trainer_context()` (L198) | Menyiapkan context dummy minimal yang diperlukan validator Ultralytics. |
| `extract_detection_metrics()` (L218) | Mengambil nilai `precision`, `recall`, `F1`, `mAP50`, `mAP50-95` keseluruhan maupun per kelas (`ball`, `gawang`, `robot`). |
| `evaluate_native_model()` (L246) | Menjalankan validasi TEST pada model PyTorch, menyimpan grafik (`confusion_matrix.png`, kurva PR/F1), dan mengembalikan ringkasan metrik. |
| `load_fp32()` (L316) | Memuat checkpoint FP32 (`artifacts/checkpoints/fp32/best.pt`). |
| `load_qat()` (L324) | Membangun ulang struktur NNCF QAT dari FP32 lalu memulihkan bobot dan parameter quantizer dari `qat_best.pt`. |
| `delta_row()` (L354) | Menghitung selisih absolut (`QAT - FP32`) dan selisih relatif (%). |
| `build_comparison()` (L368) | Menyusun tabel perbandingan menyeluruh (overall + per kelas) antara FP32 dan QAT. |
| `write_json()` (L379) | Menulis hasil ke file JSON dengan format rapi. |
| `main()` (L384) | Mengevaluasi FP32 lalu QAT pada TEST, menulis `fp32_test_metrics.json`, `qat_test_metrics.json`, `comparison.json`, dan `comparison.csv`. |

### 1.7 `scripts/step07_export_openvino.py` (303 baris) — *Kode Program 5.5 / Lampiran A.7*
Mengekspor model **QAT terpilih** secara langsung ke format **OpenVINO IR** (`model.xml` + `model.bin`) tanpa kalibrasi PTQ tambahan, lalu memverifikasi ekuivalensi numeriknya (`relative MAE ≤ 1%`) pada 32 citra VAL.

| Fungsi / Baris | Kegunaan |
| --- | --- |
| `_val_names()` (L28) | Mengambil daftar 32 nama file citra VAL representatif untuk uji ekuivalensi. |
| `load_cpu_cuda_evidence()` (L37) | Memastikan sudah ada bukti kesetaraan model QAT antara CUDA dan CPU pada 32 citra VAL. |
| `qat_cuda_cpu_equivalence()` (L68) | Membandingkan output model QAT yang sama di GPU CUDA vs CPU sebelum ekspor dilakukan. |
| `candidate_from_direct_openvino()` (L117) | **Jalur yang terpilih (Candidate A):** mengekspor model QAT NNCF langsung lewat `torch2openvino(..., quantize=None, calibration_dataset=None)`, memeriksa jumlah node `FakeQuantize` & konstanta INT8, dan mengecek `relative MAE ≤ 1%` pada 32 citra VAL. |
| `candidate_from_controller_export()` (L203) | Jalur pembanding (Candidate B): ekspor melalui controller NNCF ke ONNX lalu ke OpenVINO (tidak dipakai sebagai final). |
| `main()` (L288) | Menjalankan diagnostik ekspor QAT, mempromosikan artefak yang lolos gate ke `artifacts/openvino/qat_int8/`, dan menulis `qat_export_diagnostic.json`. |

---

## 2. Modul Inti Bersama (`scripts/_shared/`)

### 2.1 `scripts/_shared/nncf_reference_quant.py` (239 baris)
Implementasi pure-PyTorch untuk *fake quantization* NNCF 2.13 supaya QAT tetap bisa jalan di server CUDA tanpa kompiler `nvcc`.

| Kelas / Fungsi / Baris | Kegunaan |
| --- | --- |
| `class BackendReport` (L35) | Menyimpan status apakah backend pure-PyTorch diaktifkan, hasil uji numerik, dan smoke check CUDA. |
| `class PureTorchQuantizedFunctions` (L45) | Pengganti fungsi kuantisasi C++/CUDA bawaan NNCF dengan operasi PyTorch murni. |
| `↳ Quantize_forward()` (L49) | Melakukan simulasi pembulatan & pemotongan rentang (*clamp*) fake quantization saat forward pass. |
| `↳ Quantize_backward()` (L65) | Menghitung gradien *Straight-Through Estimator* (STE) dan gradien parameter rentang saat backpropagation. |
| `_assert_supported_nncf()` (L97) | Memastikan versi NNCF yang terpasang cocok dengan implementasi backend ini. |
| `_numerical_self_check()` (L106) | Membandingkan hasil forward/backward versi PyTorch dengan persamaan referensi NumPy NNCF agar akurat. |
| `_cuda_smoke_check()` (L159) | Menguji satu langkah forward/backward kecil di GPU CUDA. |
| `configure_nncf_reference_quantization()` (L175) | Mengaktifkan *monkey-patch* backend pure-PyTorch ke NNCF ketika `nvcc` tidak tersedia. |

### 2.2 `scripts/_shared/op3_model_audit.py` (264 baris)
Pemeriksaan keaslian & kelengkapan bukti (*provenance gate*) model sebelum diuji di ROBOTIS OP3.

| Fungsi / Baris | Kegunaan |
| --- | --- |
| `read_json()` (L16) | Membaca file JSON dengan aman (mengembalikan `None` jika file hilang/rusak). |
| `lfs_pointer()` (L24) | Mendeteksi apakah file model masih berupa *pointer* Git LFS yang belum terunduh (`git lfs pull`). |
| `_valid_numerical_summary()` (L38) | Mengecek apakah semua citra VAL lolos batas `relative MAE ≤ 1%` saat ekspor OpenVINO. |
| `qat_validation_gate()` (L55) | Memverifikasi 3 syarat model QAT: (1) berasal dari true NNCF `create_compressed_model`, (2) pemenang seleksi VAL tanpa TEST, dan (3) lolos ekuivalensi numerik ekspor OpenVINO. |
| `ptq_validation_gate()` (L206) | Memverifikasi manifest model PTQ pembanding yang berada di `archive/ptq_comparator/`. |

### 2.3 `scripts/_shared/openvino_export_core.py` (776 baris)
Mesin inti konversi model PyTorch/NNCF ke format OpenVINO IR (`model.xml` + `model.bin`).

| Kelas / Fungsi / Baris | Kegunaan |
| --- | --- |
| `class ExportStop` (L71) | Exception terkendali agar artefak OpenVINO yang salah tidak ikut tersimpan. |
| `class TensorOutputExportWrapper` (L75) | Membungkus model YOLO agar keluaran saat ekspor hanya berupa satu tensor prediksi (tanpa struktur dict tambahan). |
| `enable_ultralytics_detect_export()` (L93) | Mengaktifkan mode ekspor pada layer `Detect` Ultralytics. |
| `parse_args()` (L107) | Membaca argumen baris perintah ekspor. |
| `normalized_names()` (L118) | Normalisasi mapping ID kelas → nama kelas. |
| `require_checkpoint()` (L126) | Memastikan file checkpoint `.pt` ada dan bukan LFS pointer. |
| `resolve_val_images()` (L133) | Mengambil path gambar VAL dari `data.yaml`. |
| `preprocess_deployment_image()` (L153) | Preprocessing standar deployment: letterbox 640×640, BGR→RGB, NCHW, `float32 [0, 1]`. |
| `val_input()` (L164) | Memuat satu gambar VAL lalu memprosesnya dengan `preprocess_deployment_image()`. |
| `representative_qat_inputs()` (L174) | Menyiapkan 1 input sintetis + 32 citra VAL deterministik untuk validasi numerik. |
| `tensor_leaves()` (L194) | Mengekstrak semua tensor daun dari struktur nested output model. |
| `output_summary()` (L202) | Menghitung statistik ringkas (shape, finite, max, mean abs) dari output PyTorch. |
| `compare_summaries()` (L215) | Membandingkan output referensi vs kandidat (cosine similarity, MAE, relative MAE, shape). |
| `ov_output_summary()` (L255) | Menjalankan inferensi pada model OpenVINO IR dan menghitung statistik outputnya. |
| `sanity_check()` (L269) | Pemeriksaan kewarasan dasar model IR setelah ekspor. |
| `graph_report()` (L294) | Menghitung isi graf OpenVINO IR: jumlah operasi `FakeQuantize`, jumlah konstanta `INT8`/`U8`, dan tipe node lainnya. |
| `file_sizes()` (L323) | Menghitung ukuran file `model.xml`, `model.bin`, dan totalnya dalam byte/MiB. |
| `save_openvino_ir()` (L332) | Mengonversi dan menyimpan IR menggunakan `openvino.save_model(compress_to_fp16=False)`. |
| `load_fp32()` (L344) | Memuat model FP32 dari `best.pt`. |
| `load_qat()` (L352) | Memulihkan model NNCF QAT beserta controller state-nya. |
| `write_json()` (L379) | Utilitas penulisan file JSON. |
| `compact_summary()` (L384) | Meringkas statistik perbandingan agar mudah dibaca. |
| `controller_api_report()` (L388) | Mencatat versi & metode API yang dimiliki controller NNCF. |
| `load_cpu_cuda_evidence()` (L400) | Memuat hasil diagnostik CPU vs CUDA sebelumnya. |
| `representative_summary()` (L417) | Merangkum hasil validasi `relative MAE` pada 32 citra VAL (min, median, mean, p95, max). |
| `qat_cuda_cpu_equivalence()` (L439) | Membandingkan inferensi QAT antara CUDA dan CPU pada 32 citra VAL. |
| `candidate_from_direct_openvino()` (L479) | Engine ekspor jalur langsung (`torch2openvino` tanpa strip dan tanpa PTQ). |
| `candidate_from_controller_export()` (L544) | Engine ekspor jalur controller ONNX → OpenVINO. |
| `restore_qat_with_controller()` (L599) | Helper pemulihan struktur NNCF + bobot terlatih QAT. |
| `run_qat_export_diagnostics()` (L622) | Orkestrator ekspor & seleksi rute terbaik yang lolos validasi numerik. |
| `main()` (L687) | Menjalankan ekspor FP32 IR dan (jika diminta) diagnostik ekspor QAT. |

---

## 3. Paket ROS 2 Deteksi Objek (`ros2_ws/src/yolo11_op3_vision/`)

Paket ROS 2 Jazzy yang dijalankan langsung di CPU **Intel NUC12WSHi5** pada ROBOTIS OP3.

### 3.1 `yolo11_op3_vision/detector.py` (654 baris) — *Kode Program 5.6–5.8 / Lampiran A.8–A.10, A.14*
Node utama ROS 2 yang menerima gambar kamera, menjalankan inferensi OpenVINO, memublikasikan hasil deteksi, dan merekam data performa.

| Kelas / Fungsi / Baris | Kegunaan |
| --- | --- |
| `percentile_stats()` (L36) | Menghitung statistik (`mean`, `median`, `min`, `max`, `std`, `p50`, `p90`, `p95`, `p99`) dari daftar angka latensi/resource. |
| `letterbox()` (L53) | Mengubah ukuran citra kamera (640×480) menjadi 640×640 dengan padding abu-abu agar rasio aspek objek tidak gepeng, konversi BGR→RGB, normalisasi `/255`, dan susun tensor `NCHW`. |
| `nms_indices()` (L69) | *Non-Maximum Suppression* per kelas untuk menghapus kotak pembatas yang tumpang tindih di atas ambang `IoU` (0,45). |
| `postprocess()` (L94) | Mengubah tensor keluaran `[1, 7, 8400]` menjadi daftar deteksi (`class_id`, `class_name`, `confidence`, `x1, y1, x2, y2`), menyaring threshold per kelas, menjalankan NMS, dan mengembalikan koordinat ke skala citra asli. |
| `class Yolo11Op3Vision` (L155) | Kelas node ROS 2 utama (`Node`). |
| `↳ __init__()` (L156) | Membaca semua parameter ROS 2, memverifikasi & mengompilasi model OpenVINO di `"CPU"`, melakukan **30 iterasi warm-up** (*Kode 5.6*), membuat publisher/subscriber dengan QoS `RELIABLE depth 1`, dan memulai perekam CSV/video bila diaktifkan. |
| `↳ _is_lfs_pointer()` (L323) | Menolak jika file `.xml`/`.bin` masih berupa pointer Git LFS. |
| `↳ _start_sampler()` (L329) | Menyalakan thread latar untuk mencuplik CPU & memori secara periodik. |
| `↳ _sample_resources()` (L334) | *Lampiran A.14:* setiap `0,2 detik`, mengambil `CPU sistem (%)`, `CPU proses detektor (%)`, `RSS (MB)`, dan suhu via `psutil`. |
| `↳ _begin_measurement()` (L373) | Menandai awal pengukuran resmi setelah 30 frame warm-up kamera selesai. |
| `↳ _annotate()` (L381) | Menggambar kotak pembatas berwarna, nama kelas, dan nilai confidence pada citra untuk preview/video bukti. |
| `↳ on_image()` (L392) | *Kode 5.7 & 5.8:* callback setiap menerima frame dari `/thesis/image_raw` → `imgmsg_to_cv2` → `letterbox` → `request.infer()` → `postprocess` → catat waktu `perf_counter_ns()` → publikasi `Detection2DArray` ke `/vision/detections`. |
| `↳ _check_duration()` (L495) | Memeriksa apakah durasi pengujian (mis. 60 detik) sudah tercapai atau suhu melebihi batas aman (90 °C). |
| `↳ _repo_commit()` (L505) | Mencatat hash commit Git saat pengujian dijalankan untuk *reproducibility*. |
| `↳ _summary()` (L515) | Menyusun ringkasan statistik akhir JSON. |
| `↳ _finalize()` (L518) | Menghentikan sampler, menutup perekam CSV & video, menghitung FPS efektif (`N / T`), dan menulis file metadata `.json`. |
| `↳ destroy_node()` (L628) | Membersihkan resource dengan aman saat node dimatikan. |
| `main()` (L635) | Inisialisasi `rclpy`, menjalankan node `Yolo11Op3Vision` hingga durasi selesai atau dihentikan pengguna. |

### 3.2 `yolo11_op3_vision/measurement.py` (77 baris)
Pencatat streaming CSV untuk frame latensi dan sampel sumber daya selama pengujian berlangsung.

| Kelas / Fungsi / Baris | Kegunaan |
| --- | --- |
| `temperatures_c()` (L23) | Membaca suhu dari sensor thermal Linux yang tersedia. |
| `class RunRecorder` (L35) | Menulis baris CSV frame dan resource langsung ke disk (*streaming*) agar tidak hilang jika proses berhenti mendadak. |
| `↳ frame()` (L60) | Menyimpan satu baris hasil pengukuran latensi satu frame. |
| `↳ resource()` (L64) | Menyimpan satu baris sampel CPU/RAM/RSS/suhu. |
| `↳ close()` (L68) | Menutup file CSV secara aman. |
| `↳ rows()` (L72) | Membaca kembali baris CSV yang sudah tercatat untuk perhitungan ringkasan akhir. |

### 3.3 `yolo11_op3_vision/preview.py` (63 baris)
Menampilkan jendela pratinjau hasil deteksi di proses terpisah agar koneksi SSH X11 yang lambat tidak menghambat inferensi.

| Kelas / Fungsi / Baris | Kegunaan |
| --- | --- |
| `_show_frames()` (L9) | Fungsi di proses terpisah yang menampilkan frame beranotasi menggunakan `cv2.imshow()`. |
| `class PreviewWindow` (L34) | Mengelola antrean terbatas ke proses preview; `submit()` mengirim frame terbaru tanpa memblokir, dan `close()` menutup jendela dengan rapi. |

### 3.4 `yolo11_op3_vision/thresholds.py` (12 baris)
| Fungsi / Baris | Kegunaan |
| --- | --- |
| `confidence_mask()` (L8) | Membuat mask boolean penyaringan skor confidence per kelas: kelas `1` (`gawang`) memakai ambang `0,20`, sedangkan kelas lain (`ball` dan `robot`) memakai `0,25`. |

### 3.5 `yolo11_op3_vision/video_evidence.py` (123 baris)
Merekam video bukti beranotasi (`.avi` MJPG, maks. 10 FPS) secara *asynchronous* di thread latar beserta timestamp per frame.

| Kelas / Fungsi / Baris | Kegunaan |
| --- | --- |
| `class VideoEvidence` (L15) | Mengelola antrean frame, penulisan `.avi`, `.timestamps.csv`, dan metadata `.video.json`. |
| `↳ submit()` (L39) | Memasukkan salinan frame ke antrean rekaman sesuai laju sampling (maks. 10 FPS). |
| `↳ _write()` (L57) | Thread latar yang menulis frame ke file `.avi` dan mencatat timestamp UTC-nya. |
| `↳ close()` (L93) | Menguras antrean, menutup video, dan menyimpan status kelengkapan ke `.video.json`. |

### 3.6 `yolo11_op3_vision/soccer.py` (328 baris) — *Integrasi Opsional*
Jembatan opsional untuk meneruskan deteksi `ball` ke modul sepak bola bawaan ROBOTIS OP3 (di luar ruang lingkup evaluasi utama Bab 6).

| Kelas / Fungsi / Baris | Kegunaan |
| --- | --- |
| `conflicting_publishers()` (L38) | Mengecek apakah ada node lain yang juga mengirim perintah ke topik aktuator/gerak (mencegah tabrakan kontrol). |
| `ball_candidate()` (L54) | Memilih satu deteksi `ball` dengan confidence tertinggi dan mengonversi koordinatnya ke format modul soccer. |
| `class SoccerBridge` (L76) | Node jembatan yang menerima `/vision/detections` dan meneruskan posisi bola (atau hanya mengamati pada mode `observe-only`). |
| `terminate()` / `main()` (L169, L184) | Menjalankan dan menghentikan node jembatan dengan aman. |

### 3.7 `launch/detector.launch.py` (93 baris) & `setup.py` (29 baris)
| File / Fungsi | Kegunaan |
| --- | --- |
| `launch/detector.launch.py` → `generate_launch_description()` (L8) | File launch ROS 2 untuk menyalakan node `detector.py` lengkap dengan argumen default (`model_path`, `input_topic`, `image_qos_reliability=reliable`, `image_qos_depth=1`, `goal_confidence_threshold=0.20`, dll.). |
| `setup.py` | Metadata instalasi paket Python/ROS 2 (`colcon build`). |

### 3.8 Unit Test Paket ROS 2 (`test/`)
| File | Fungsi Test | Kegunaan |
| --- | --- | --- |
| `test/test_confidence_thresholds.py` | `test_class_threshold_mask_and_overrides`, `test_postprocessing_keeps_low_confidence_goal_only` | Memastikan kelas `gawang` bisa lolos pada confidence `0,20` sementara kelas lain wajib `≥ 0,25`. |
| `test/test_soccer_bridge.py` | `test_ownership_*`, `test_geometry_*`, `test_reject_*`, `test_choose_one_*`, `test_observe_*` | Menguji keamanan & geometri adapter `soccer.py` tanpa menggerakkan motor. |
| `test/test_video_evidence.py` | `test_recording_has_readable_annotated_frames_and_timestamps`, `test_empty_recording_is_reported_as_incomplete` | Memastikan file video bukti `.avi` dan sidecar timestamp valid & bisa dibaca ulang. |

---

## 4. Pengujian & Deployment pada ROBOTIS OP3 (`scripts/deployment/` & `run_op3.sh`)

### 4.1 `scripts/run_op3.sh` (271 baris)
Skrip menu operator utama di ROBOTIS OP3. Dipakai untuk memilih model (`fp32`, `qat`, `non_openvino`) dan skenario (`ros`, `camera`, `synthetic`, `visual`, `init`/`start`/`stop` gerak), dengan default `QoS RELIABLE depth 1`, 3 ulangan × 60 detik, dan perekaman bukti video.

### 4.2 `scripts/deployment/benchmark_op3.py` (593 baris) — *Lampiran A.12*
Benchmark **OpenVINO standalone (tanpa ROS 2)** pada mode `synthetic` (300 iterasi) dan `camera` (60 detik) untuk **Tabel 6.4**.

| Kelas / Fungsi / Baris | Kegunaan |
| --- | --- |
| `parse_args()` (L51) | Membaca argumen (`--model-kind`, `--mode`, `--iterations`, `--seconds`, `--warmup`, `--show`, dll.). |
| `run_command()` (L74) | Menjalankan perintah shell singkat (mis. info perangkat keras). |
| `percentile_stats()` (L82) | Statistik ringkas (`mean`, `median`, `std`, `p50`, `p90`, `p95`, `p99`). |
| `letterbox()`, `box_iou_one()`, `nms_indices()`, `postprocess()` (L99–L141) | Prapemrosesan dan pascapemrosesan yang identik dengan node ROS 2 agar perbandingan adil. |
| `class ResourceSampler` (L207) | Thread latar `psutil` untuk mencuplik CPU sistem, CPU proses, dan RSS setiap `0,2 detik`. |
| `resource_summary()` (L250) | Merangkum statistik hasil sampling `ResourceSampler`. |
| `save_csv()` (L274) | Menyimpan baris pengukuran per frame / resource ke CSV. |
| `draw_detections()` (L282) | Menggambar bounding box deteksi untuk preview/video bukti. |
| `main()` (L295) | Memuat model OpenVINO, melakukan 30 warm-up, menjalankan loop `one_frame()` sebanyak 300 iterasi sintetis atau 60 detik kamera, dan menulis CSV + JSON. |

### 4.3 `scripts/deployment/benchmark_op3_pytorch.py` (460 baris)
Benchmark pembanding **FP32 Ultralytics (`best.pt`)** pada CPU ROBOTIS OP3 (mode sintetis & kamera, kondisi `diam` maupun `berjalan`).

| Kelas / Fungsi / Baris | Kegunaan |
| --- | --- |
| `parse_args()` (L45) | Membaca argumen model, mode, durasi, kondisi (`diam`/`berjalan`), kamera, preview. |
| `stats()` (L77) | Statistik ringkas metrik waktu. |
| `class ResourceSampler` (L94) | Pencuplik CPU & RSS berbasis `psutil` tiap `0,2 detik`. |
| `resource_summary()` (L137) | Ringkasan rata-rata/min/max/std dari `ResourceSampler`. |
| `write_csv()` (L156) | Menulis hasil timing & resource ke CSV. |
| `write_resource_plot()` (L165) | Membuat grafik PNG pemanfaatan CPU/RAM dari sesi tersebut. |
| `main()` (L194) | Menjalankan inferensi Ultralytics CPU (`rect=False` agar 640×480 di-letterbox ke 640×640), 30 warm-up, lalu menyimpan CSV, JSON, dan video bukti. |

### 4.4 `scripts/deployment/run_op3_qat_experiments.py` (213 baris) — *Lampiran A.13*
Runner otomatis untuk menjalankan 3 ulangan × 60 detik pengujian ROS 2 secara konsisten.

| Fungsi / Baris | Kegunaan |
| --- | --- |
| `stop()` (L17) | Menghentikan subprocess kamera/detektor dengan rapi saat selesai atau ditekan Ctrl+C. |
| `camera_users()` (L40) | Mengecek PID mana yang sedang memakai `/dev/video0` sebelum tes dimulai. |
| `main()` (L52) | Menyalakan node `usb_cam`, lalu menjalankan `detector.py` sebanyak `--runs` kali (default 3 × 60 detik) dengan `QoS RELIABLE depth 1`, warm-up 30 frame, dan perekaman video bukti. |

### 4.5 Utilitas Audit, Perbandingan, & Unit Test (`scripts/deployment/`)

| File | Fungsi Utama | Kegunaan |
| --- | --- | --- |
| `audit_hardware_op3.py` (209L) | `cpu_summary`, `camera_audit`, `openvino_audit`, `ros_audit`, `main` | Mencatat spesifikasi CPU, RAM, kamera C920, versi OpenVINO, dan ROS 2 di ROBOTIS OP3. |
| `audit_op3_models.py` (242L) | `git_commit`, `inspect_blob`, `main` | Memeriksa status file model (bukan LFS pointer) dan provenance sebelum deployment. |
| `benchmark_op3_ros2.py` (382L) | `NodeResourceSampler`, `BenchmarkSubscriber`, `detector_pid`, `summarize_resources`, `main` | Skrip pengukuran ROS 2 versi awal berbasis subscriber topik `/vision/benchmark`. |
| `build_op3_model_comparison.py` (131L) | `plot_camera`, `write_table`, `build` | Merangkum perbandingan benchmark standalone antarmodel ke CSV, Markdown, dan grafik. |
| `build_op3_thesis_tables.py` (121L) | `read_csv`, `stats`, `write_table`, `build` | Membangun ulang tabel CSV/Markdown dari hasil run ROS 2 dengan SD sampel (`ddof=1`). |
| `capture_op3_evidence.py` (450L) | `draw_detection_card`, `render_resource_plot`, `render_capture_resource_plot`, `main` | Mengambil satu foto bukti deteksi langsung dari kamera C920 beserta kartu grafik resource. |
| `plot_op3_resources.py` (54L) | `plot_resources`, `main` | Menggambar grafik garis CPU, RSS, dan suhu dari satu file `resources*.csv`. |
| `verify_op3_ros_topics.py` (54L) | `detections`, `benchmark`, `image` | Mengecek apakah topik `/thesis/image_raw`, `/vision/detections`, dan `/vision/benchmark` aktif memublikasikan pesan. |
| `test_op3_operator_commands.py` (57L) | `dry_run`, `test_six_requested_routes`, `test_preview_can_be_disabled` | Unit test mode `--dry-run` untuk memastikan perintah `run_op3.sh` sesuai protokol 3×60s `RELIABLE depth 1`. |
| `test_op3_thesis_tables.py` (40L) | `test_sample_sd`, `test_error_exclusion_and_missing_walking` | Unit test perhitungan FPS dan SD sampel (`ddof=1`) pada tabel skripsi. |

---

## 5. Verifikasi Teknis & Evaluasi Pendukung (`scripts/diagnostics/`)

### 5.1 `scripts/diagnostics/smoke_train_qat.py` (717 baris) — *Kode Program 5.3 / Lampiran A.4*
Implementasi inti pembentukan model **NNCF QAT** dan siklus *reload/validation* yang dipanggil oleh `step05_select_qat_best.py`.

| Kelas / Fungsi / Baris | Kegunaan |
| --- | --- |
| `make_nncf_structure_config()` (L120) | Menghasilkan konfigurasi fake quantization NNCF yang sudah terbukti kompatibel dengan YOLO11n. |
| `initialize_ranges()` (L135) | Menentukan rentang kuantisasi awal menggunakan subset citra `TRAIN` (128, 256, atau 512 gambar). |
| `quantizers()` / `quantizers_enabled()` (L171, L175) | Menghitung jumlah modul quantizer (184 modul) dan memastikan semuanya aktif. |
| `install_quantizer_counter()` (L181) | Memasang penghitung panggilan forward fake quantizer. |
| `class QATSmokeDetectionTrainer` (L283) | Trainer Ultralytics yang disisipi `create_compressed_model()` + `initialize_ranges()` pada `get_model()` (*Kode 5.3*) dan menyimpan checkpoint yang bisa direkonstruksi NNCF pada `save_model()`. |
| `build_reload_validation_context()` (L203) & `reload_and_validate()` (L415) | Memuat ulang model QAT dari disk untuk memastikan bobot dan state quantizer benar-benar tersimpan utuh. |
| `main()` / `reload_only()` (L546, L492) | Entry point untuk menjalankan satu kandidat QAT atau verifikasi reload-nya saja. |

### 5.2 `scripts/diagnostics/evaluate_server_val.py` (274 baris) — *Sumber Tabel 6.3*
Mengevaluasi model `FP32 PyTorch`, `FP32 OpenVINO`, dan `QAT INT8 OpenVINO` pada split **VAL** (1.213 citra, 1.525 anotasi).

| Fungsi / Baris | Kegunaan |
| --- | --- |
| `require_artifacts()` (L65) | Memastikan artefak ada dan lolos `qat_validation_gate()`. |
| `val_dataset()` (L87) | Memverifikasi jumlah gambar (1.213) dan anotasi (1.525) split VAL. |
| `harmonic_f1()` (L109) | Menghitung `F1 = 2*P*R / (P+R)`. |
| `extract_metrics()` (L114) | Mengambil metrik keseluruhan & per kelas dari evaluator Ultralytics. |
| `stage_ir()` (L143) | Menyiapkan symlink sementara berformat `*_openvino_model` agar bisa dibaca loader Ultralytics. |
| `save_json()` / `save_comparison()` (L151, L155) | Menulis hasil per model (`val_*.json`) dan rekap perbandingan (`val_comparison.csv`). |
| `main()` (L209) | Menjalankan evaluasi semua model pada CPU server dengan konfigurasi identik. |

### 5.3 Skrip Diagnostik Pendukung Lainnya (`scripts/diagnostics/`)

| File | Fungsi Utama | Kegunaan |
| --- | --- | --- |
| `compare_pytorch_fp32_qat.py` (306L) | `extract_metrics`, `delta_row`/`metric_row`, `build_payload`, `write_csv`, `write_markdown` | Membuat ringkasan perbandingan `FP32 PyTorch` vs `QAT PyTorch` dari file JSON TEST yang sudah dibekukan. |
| `probe_qat_compatibility.py` (497L) | `YoloTrainInitializingDataLoader`, `attach_ultralytics_training_args`, `restore_ultralytics_trainer_trainability`, `api_report` | Probe awal untuk membuktikan bahwa NNCF true QAT kompatibel dengan arsitektur YOLO11n Ultralytics. |
| `diagnose_qat_cpu_cuda.py` (277L) | `raw_output`, `compare`, `quantizer_state`, `val_summary` | Membandingkan output model QAT yang sama di GPU CUDA vs CPU pada 32 citra VAL. |
| `diagnose_qat_export_state.py` (216L) | `raw_prediction`, `compare`, `model_state`, `fresh_model` | Diagnostik teknis untuk mengisolasi perbedaan state model saat proses ekspor QAT. |
| `benchmark_fp32_speed.py` (288L) | `estimate_ram_cache`, `validate_ram_cache_argument`, `make_epoch_timer`, `print_table` | Menguji kecepatan 1 epoch FP32 di berbagai ukuran *batch* (16, 32, 64) sebelum training final. |
| `smoke_train_fp32.py` (161L) | `require_cuda`, `write_manifest`, `main` | Uji coba 1 epoch training FP32 untuk memastikan pipeline GPU berjalan normal. |
| `diagnose_gpu.py` (72L) | `report_command`, `main` | Menampilkan status GPU NVIDIA (`nvidia-smi`) secara read-only. |
| `diagnose_system.py` (50L) | `gibibytes`, `main` | Mencetak detail CPU, RAM, OS, dan versi Python untuk dokumentasi lingkungan. |
| `verify_nncf_reference_quant.py` (78L) | `main` | Memastikan backend pure-PyTorch NNCF (`nncf_reference_quant.py`) lolos uji CPU & CUDA. |
| `verify_torch_cuda.py` (63L) | `gibibytes`, `main` | Mengecek apakah PyTorch yang terpasang bisa menjalankan operasi matriks di GPU CUDA. |

---

## 6. Pembuatan Grafik Skripsi (`scripts/reporting/`)

| File | Kelas / Fungsi Utama | Kegunaan |
| --- | --- | --- |
| `generate_sidang_svg_figures.py` (411L) | `fmt`, `esc`, `svg_wrap`, `grouped_bar_svg`, `line_chart_svg`, `main` | **Generator utama saat ini:** membuat **13 grafik `.svg`** (`Gambar 3.4`, `Gambar 5.20–5.21`, `Gambar 6.1–6.10`) langsung dari data CSV/JSON final di `experiments/` dan `artifacts/`. |
| `generate_thesis_figures.py` (369L) | `class Figures` (`rows`, `data`, `save`, `compare`, `training`, `losses`, `build`, `server`, `stability`, `write_index`) | Generator grafik matplotlib PNG/SVG/PDF dari CSV/JSON beku dengan skala batang dari nol dan detail titik. |
| `figure_style.py` (112L) | `configure`, `local_limits`, `style_axis`, `comparison`, `delta_plot` | Utilitas gaya grafik akademik (palet warna ramah buta warna, batas sumbu lokal, dan plot selisih bertanda). |
| `test_figure_style.py` (82L) | `class FigureContracts` | Unit test yang memastikan batang absolut tetap mulai dari nol, plot delta dua arah benar, dan file PNG/SVG/PDF valid. |
