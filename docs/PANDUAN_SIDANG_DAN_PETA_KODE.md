# Panduan Persiapan Sidang Skripsi & Peta Kode Program Lengkap

Dokumen ini dirancang khusus sebagai pegangan cepat saat **Sidang Skripsi** agar setiap pertanyaan penguji mengenai **kode program**, **dataset**, **arsitektur QAT NNCF & OpenVINO**, **integrasi ROS 2**, maupun **angka hasil pengujian** dapat langsung ditunjukkan ke berkas aslinya dalam hitungan detik.

---

## 1. Peta Lengkap Kode Program (Bab 5 & Lampiran A.1 – A.14)

Setiap cuplikan kode pada naskah skripsi berasal langsung dari implementasi berikut:

| Nomor di Skripsi | Judul Cuplikan Kode | Berkas & Baris | Penjelasan Singkat untuk Sidang |
| --- | --- | --- | --- |
| **Lampiran A.1** | Pengunduhan Dataset Roboflow | [`scripts/step01_download_dataset.py` (L90–111)](../scripts/step01_download_dataset.py#L90-L111) | Mengunduh dataset `humanoid-atom/advance_vision_human` format `YOLO11` dari API Roboflow ke `data/raw/` berdasarkan konfigurasi `configs/base.yaml`. |
| **Kode 5.1 / A.2** | Pemeriksaan label YOLO (`validate_line`) | [`scripts/step02_audit_dataset.py` (L64–78)](../scripts/step02_audit_dataset.py#L64-L78) | Memastikan setiap baris `.txt` memiliki tepat 5 token (`class_id xc yc w h`), ID kelas valid (`0, 1, 2`), bernilai berhingga (`isfinite`), pusat `0..1`, serta `w, h ∈ (0, 1]`. |
| **Kode 5.2 / A.3** | Pelatihan model pembanding FP32 | [`scripts/step03_train_fp32.py` (L241–249)](../scripts/step03_train_fp32.py#L241-L249) | Menjalankan `model.train(**train_arguments)` 100 epoch dari `yolo11n.pt` dengan `AdamW` (`lr0=0.001111`, batch 16, `imgsz=640`, `AMP=True`) dan mencatat status ke `manifest.json`. |
| **Kode 5.3 / A.4** | Pembentukan model QAT & inisialisasi rentang | [`scripts/diagnostics/smoke_train_qat.py` (L335–351)](../scripts/diagnostics/smoke_train_qat.py#L335-L351) | Membungkus model FP32 (`best.pt`) menggunakan `create_compressed_model()` dari NNCF (menyisipkan **184 modul fake quantizer**), lalu memanggil `initialize_ranges()` memakai sampel `TRAIN` sebelum fine-tuning dimulai. |
| **Kode 5.4 / A.5** | Pemilihan kandidat QAT pada VAL (`select_best`) | [`scripts/step05_select_qat_best.py` (L245–259)](../scripts/step05_select_qat_best.py#L245-L259) | Memilih kandidat QAT terbaik dari 5 kandidat (C1–C5) hanya berdasarkan skor `VAL` (`mAP50-95` utama; `mAP50`, `precision`, `recall` sebagai *tie-breaker*) tanpa menyentuh `TEST`. Pemenang: **C4 epoch 5**. |
| **Lampiran A.6** | Konfigurasi Evaluasi Held-out TEST (`evaluation_args`) | [`scripts/step06_evaluate_final_test.py` (L135–159)](../scripts/step06_evaluate_final_test.py#L135-L159) | Mengatur evaluator Ultralytics yang identik untuk FP32 & QAT pada `split="test"` (`imgsz=640`, `rect=True`, `augment=False`, `iou=0.7`, `conf=None`/0.001). |
| **Kode 5.5 / A.7** | Konversi model QAT ke OpenVINO (`torch2openvino`) | [`scripts/step07_export_openvino.py` (L140–158)](../scripts/step07_export_openvino.py#L140-L158) | Membungkus model QAT dengan `TensorOutputExportWrapper`, mengekspor langsung ke OpenVINO IR dengan `quantize=None, calibration_dataset=None` (tanpa PTQ tambahan), menghasilkan **112 `FakeQuantize`** & **88 konstanta INT8**. |
| **Kode 5.6 / A.8** | Pemuatan & kompilasi model OpenVINO | [`ros2_ws/.../detector.py` (L246–276)](../ros2_ws/src/yolo11_op3_vision/yolo11_op3_vision/detector.py#L246-L276) | Membaca `model.xml`, memverifikasi input statis `[1, 3, 640, 640]`, `compile_model(model, "CPU")`, membuat `InferRequest` reusable, dan menjalankan **30 iterasi warm-up** + cek `NaN/Inf`. |
| **Kode 5.7 / A.9** | Prapemrosesan, inferensi, & pascapemrosesan citra | [`ros2_ws/.../detector.py` (L400–455)](../ros2_ws/src/yolo11_op3_vision/yolo11_op3_vision/detector.py#L400-L455) | Konversi pesan ROS `bgr8` → `letterbox()` 640×640 BGR-ke-RGB float32 NCHW → `self.request.infer()` → `postprocess()` (threshold `0.25` bola/robot, `0.20` gawang, NMS per kelas `IoU=0.45`), sembari mencatat waktu dengan `perf_counter_ns()`. |
| **Kode 5.8 / A.10** | Publikasi hasil deteksi `Detection2DArray` | [`ros2_ws/.../detector.py` (L457–472)](../ros2_ws/src/yolo11_op3_vision/yolo11_op3_vision/detector.py#L457-L472) | Membungkus setiap deteksi ke `vision_msgs/msg/Detection2DArray` dengan `class_id` berformat `"0:ball"`, `"1:gawang"`, `"2:robot"`, pusat & ukuran bounding box piksel, lalu memublikasikan ke `/vision/detections`. |
| **Lampiran A.11** | Evaluasi akhir deteksi pada TEST | [`scripts/step06_evaluate_final_test.py` (L442–450)](../scripts/step06_evaluate_final_test.py#L442-L450) | Memuat checkpoint FP32 (`best.pt`) dan QAT (`qat_best.pt` + struktur NNCF), menjalankan `evaluate_native_model` pada 592 citra TEST, dan menyimpan JSON metrik. |
| **Lampiran A.12** | Pengukuran inferensi OpenVINO tanpa ROS 2 (`one_frame`) | [`scripts/deployment/benchmark_op3.py` (L359–368)](../scripts/deployment/benchmark_op3.py#L359-L368) | Mengukur waktu `letterbox`, `request.infer()`, dan `postprocess` secara standalone tanpa middleware ROS 2 (digunakan untuk Tabel 6.4 & kamera standalone). |
| **Lampiran A.13** | Konfigurasi pengukuran melalui ROS 2 | [`scripts/deployment/run_op3_qat_experiments.py` (L162–172)](../scripts/deployment/run_op3_qat_experiments.py#L162-L172) | Mengatur parameter run otomatis (`QoS RELIABLE`, `depth=1`, `warmup_camera_frames=30`, `benchmark_seconds=60`) untuk 3 pengulangan kondisi `diam` dan `berjalan`. |
| **Lampiran A.14** | Pengukuran CPU & memori (`_sample_resources`) | [`ros2_ws/.../detector.py` (L334–344)](../ros2_ws/src/yolo11_op3_vision/yolo11_op3_vision/detector.py#L334-L344) | Thread latar berbasis `psutil` setiap `0,2 detik` yang mencatat `CPU sistem (%)`, `CPU proses detektor (%)`, dan `RSS fisik proses detektor (MB)`. |

---

## 2. Poin Kunci Jawaban untuk Pertanyaan Penguji Sidang

### Q1: Mengapa pada pengujian ROS 2 (Tabel 6.5–6.7), FPS efektif QAT INT8 OpenVINO (29,93 FPS) dan FP32 OpenVINO (29,46–29,63 FPS) terlihat berdekatan, padahal waktu inferensinya turun drastis?
- **Jawaban**: Karena kamera Logitech C920 dikonfigurasi pada **30 FPS** (jeda antarframe **33,33 ms**). Ketika latensi pemrosesan sudah berada di bawah 33,33 ms, laju output detektor dibatasi oleh laju kedatangan citra kamera (*camera-bound*).
- Namun perbedaan utamanya sangat krusial pada **latensi dan sisa kapasitas CPU**:
  - **FP32 OpenVINO** membutuhkan latensi **32,15–32,37 ms** (hampir menghabiskan seluruh jendela 33,33 ms dan memakai **817%–837% CPU proses** atau ~8,2–8,4 core logis!).
  - **QAT INT8 OpenVINO** menyelesaikan pemrosesan hanya dalam **14,31–14,39 ms** (< separuh jeda kamera) dan hanya memakai **152%–153% CPU proses** (~1,52 core logis) serta **~10% CPU sistem**! Artinya lebih dari **80% kapasitas CPU** pada Intel NUC12WSHi5 berhasil dihemat untuk modul lokomosi/gait, lokalisasi, dan strategi sepak bola robot.
  - Tanpa batasan kamera (uji masukan sintetis **Tabel 6.4**), throughput murni QAT INT8 OpenVINO mencapai **77,23 FPS** (vs 33,46 FPS pada FP32 OpenVINO dan 18,07 FPS pada FP32 Ultralytics).

### Q2: Mengapa nilai `mAP50` setelah QAT hanya turun tipis (`96,42% → 95,39%`, selisih `-1,03 pp`), tetapi `mAP50–95` turun lebih besar (`77,99% → 65,73%`, selisih `-12,26 pp`)?
- **Jawaban**: Kuantisasi dari `FP32` ke `INT8` memetakan aktivasi dan bobot ke 256 tingkat diskret. Pembulatan numerik ini menyebabkan pergeseran kecil beberapa piksel pada regresi batas *bounding box*.
- Pada ambang longgar **IoU 0,50 (`mAP50`)**, objek bola (`97,63%`), robot (`96,21%`), dan gawang (`92,34%`) tetap terdeteksi dengan sangat akurat (kemampuan mengenali keberadaan & posisi umum objek tetap terjaga).
- Namun `mAP50–95` merata-ratakan AP hingga ambang sangat ketat (**IoU 0,75–0,95**), di mana pergeseran tepi kotak beberapa piksel saja menurunkan skor IoU di bawah ambang tinggi tersebut. Kelas `gawang` memiliki AP50–95 paling rendah karena bentuk objeknya berupa kerangka tipis berongga yang batas kotaknya sensitif terhadap sudut pandang.

### Q3: Mengapa nilai `CPU proses (%)` pada Tabel 6.8–6.10 bisa melebihi 100% (misalnya `817,45%`), sedangkan `CPU sistem (%)` berada pada `52,24%`?
- **Jawaban**: Sesuai definisi `psutil` pada Linux multi-core (**Tabel 3.1**):
  - **`CPU proses (%)`** menggunakan skala **100% = 1 core CPU logis penuh**. Intel Core i5-1240P pada NUC12WSHi5 memiliki **12 core fisik / 16 thread (CPU logis)**, sehingga batas teoretis maksimum satu proses multithread adalah `1.600%`. Angka `817,45%` pada FP32 OpenVINO berarti runtime memakai rata-rata **~8,17 thread/core logis**, sedangkan `152,96%` pada QAT INT8 OpenVINO berarti hanya memakai **~1,53 thread/core logis**.
  - **`CPU sistem (%)`** mengukur rata-rata utilisasi seluruh 16 thread sistem dalam rentang `0%–100%` (`52,24%` pada FP32 OpenVINO turun menjadi **`10,00%`** pada QAT INT8 OpenVINO).

### Q4: Mengapa ukuran berkas model OpenVINO IR turun `67,64%` (`10,259 MiB → 3,319 MiB`), tetapi memori `RSS detektor` hanya turun `5,01%–6,29%` (`280,78 MB → 266,71 MB`)?
- **Jawaban**: Karena `RSS` (*Resident Set Size*) adalah total memori fisik seluruh proses Python detektor di RAM — yang didominasi oleh *shared libraries* Python, OpenVINO Runtime, middleware DDS/ROS 2, OpenCV, serta buffer citra dan tensor masukan/keluaran, bukan hanya ukuran bobot model (yang hanya beberapa megabita). Meski demikian, dibandingkan `FP32 Ultralytics` (`397,80 MB`, yang memuat runtime PyTorch penuh), QAT INT8 OpenVINO menghemat RSS sebesar **~33% (`~131 MB`)**.

### Q5: Bagaimana cara memastikan data `TEST` tidak bocor (*data leakage*) selama pelatihan dan pemilihan model QAT?
- **Jawaban**:
  1. Pelatihan FP32 (`step03`) dan fine-tuning 5 kandidat QAT (`step05`) hanya membaca split `TRAIN` (4.600 citra) dan `VAL` (1.213 citra).
  2. Inisialisasi rentang kuantisasi NNCF (`initialize_ranges`) hanya mengambil subset deterministik dari `TRAIN` (128, 256, atau 512 citra).
  3. Pemilihan kandidat terbaik (`C4`, epoch 5) pada `step05_select_qat_best.py` hanya melihat `mAP50–95` pada `VAL`, dibuktikan oleh field `"TEST split used for selection": false` pada [`selection_manifest.json`](../artifacts/checkpoints/qat/selection_manifest.json).
  4. Validasi ekuivalensi numerik ekspor OpenVINO (`step07_export_openvino.py`, RMAE `0,7503% ≤ 1%`) juga hanya memakai 32 citra `VAL`. Split `TEST` (592 citra) baru dievaluasi satu kali di akhir menggunakan `step06_evaluate_final_test.py`.
