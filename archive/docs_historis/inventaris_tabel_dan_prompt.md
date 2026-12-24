# Inventaris Tabel Penelitian dan Prompt Server/OP3

## Cakupan dan cara membaca

Versi awal inventaris hanya mencatat **15 tabel** di [draft hasil pengujian akhir skripsi](draft_hasil_pengujian_akhir_skripsi_20261019.md). Pemeriksaan lanjutan memperluas cakupan ke alur penelitian sebelum dan selama training. Ringkasan berikut membedakan tabel yang memang sudah tertulis dari parameter/hasil yang tersimpan di konfigurasi, manifest, atau CSV.

Draft menggabungkan beberapa jenis pengujian. Karena itu, angka dengan nama metrik yang sama belum tentu berasal dari protokol yang sama. Tabel TEST mengukur akurasi checkpoint PyTorch; benchmark standalone mengukur pipeline tanpa ROS; tabel ROS mengukur runtime kamera/ROS; dan stability merupakan satu pengujian 600 detik. Pertahankan pemisahan tersebut saat membaca atau membuat ulang tabel.

## Cakupan tabel dari awal penelitian

| Tahap | Status tabel saat ini | Parameter atau bukti yang tersedia | Catatan kelengkapan |
|---|---|---|---|
| Lingkungan sebelum eksperimen | Belum ada tabel ringkas | Host/server, Python, PyTorch, torchvision, CUDA runtime, Ultralytics, NNCF, OpenVINO, GPU dan VRAM di `docs/01_environment.md`/manifest | Driver NVIDIA tidak direkam; jangan mengisi dengan dugaan. |
| Dataset dan split | Sudah ada di `docs/02_dataset.md` | Split; jumlah gambar; jumlah anotasi; jumlah background | Jumlah anotasi per kelas dan versi Roboflow belum tersimpan/terkonfirmasi. |
| Pemetaan kelas | Ada sebagai teks/config, belum sebagai tabel tersendiri | Class ID; nama kelas (`ball`, `gawang`, `robot`) | Sumber: `configs/base.yaml` dan `data/dataset/data.yaml`. |
| Audit data dan koreksi label | Belum ada tabel hasil audit | Pasangan image/label; label kosong/background; orphan label; class ID; validitas koordinat; koreksi satu polygon menjadi bounding box | Audit akhir dicatat passed, tetapi rincian per-file/per-kelas dan sebagian hitungan tidak dipersistenkan. |
| Preprocessing dan augmentasi | Belum ada tabel gabungan | `imgsz`, `rect`, parameter augmentasi di `args.yaml`; preprocessing deployment yang eksplisit di kode export | Pisahkan training-time augmentation dari preprocessing OpenVINO saat inferensi. Detail transform yang tidak dicatat harus ditandai tidak tersedia. |
| Konfigurasi training FP32 | Belum ada tabel tersendiri | Model/pretrained, epoch, patience, batch, workers, image size, optimizer, learning rate, momentum, weight decay, seed, device, AMP, cache | Nilai tersedia di `docs/03_fp32_training.md`, `configs/base.yaml`, manifest dan `args.yaml`. |
| Riwayat training FP32 | Belum ada tabel ringkasan di dokumen; ada CSV per epoch | Epoch, waktu kumulatif, train/validation loss, precision, recall, mAP50, mAP50-95, learning rate | Sumber: `artifacts/checkpoints/fp32/results.csv`. Jangan menyebut metrik epoch terakhir sebagai metrik checkpoint best. |
| Desain dan implementasi QAT | Belum ada tabel ringkasan | API true-QAT NNCF, sumber checkpoint FP32, quantizer, range initialization, sampel TRAIN, batch, kebijakan parameter trainable | Rincian tersebar di `docs/04_qat_design.md`, `docs/05_qat_implementation.md`, kode dan manifest. |
| Pencarian/seleksi kandidat QAT | Belum ada tabel Markdown; data kandidat tersedia | Nama kandidat, epochs, LR, LRF, range-init samples/batch, batch, imgsz, seed, metrik VAL, status pemenang | Sumber utama `artifacts/checkpoints/qat/selection_manifest.json`; TEST tidak dipakai untuk seleksi. |
| Riwayat epoch QAT final terpilih | Belum ada tabel ringkasan di dokumen; ada CSV | Epoch, waktu, train/validation loss, precision, recall, mAP50, mAP50-95, learning rate | Gunakan `artifacts/checkpoints/qat/results.csv`. `experiments/qat/qat_final/results.csv` adalah run historis 5 epoch, bukan checkpoint final terkini. |
| Evaluasi final TEST | Sudah ada | Precision, recall, F1, mAP50, mAP50-95 untuk FP32/QAT | Native PyTorch pada TEST beku; sudah dirangkum di `docs/08_final_test_evaluation.md` dan draft akhir. |
| Export dan provenance OpenVINO | Tabel model/artifact/sumber sudah ada di `docs/09_openvino_export.md` | Model; artifact; sumber checkpoint/konversi | Validasi ekuivalensi dan detail graph tersedia di diagnostic JSON/prosa, belum sebagai tabel ringkas. |
| Runtime dan pengujian OP3 | Sudah ada 15 tabel dalam draft hasil akhir | Akurasi, ukuran model, latency/FPS, resource, kondisi, run dan stability | Inventaris parameter per tabel tercantum di bagian berikut. |
| Urutan pipeline skripsi | Sudah ada di `docs/29_urutan_skrip_laporan.md` | Nomor tahap; tahap; script; keluaran utama | Ini tabel alur implementasi, bukan tabel hasil eksperimen. |

**Kesimpulan pemeriksaan:** tabel dataset split dan pipeline sudah ada, tetapi tabel khusus preprocessing, konfigurasi/riwayat training, audit data, dan seleksi QAT belum disajikan sebagai tabel di dokumen. Sumber parameternya sebagian besar tersedia; beberapa rincian audit dan lingkungan memang tidak tersedia.

## Daftar 15 tabel di draft hasil akhir dan parameternya

### 1. FINAL TEST — checkpoint native PyTorch

**Parameter/kolom:** model; precision; recall; F1; mAP50; mAP50-95.

**Isi:** membandingkan checkpoint FP32 PyTorch dan NNCF QAT PyTorch pada split TEST beku. Ini adalah tabel akurasi, bukan evaluasi akurasi OpenVINO atau pengukuran runtime OP3.

**Sumber:** [metrik FP32](../experiments/final_test/fp32_test_metrics.json), [metrik QAT](../experiments/final_test/qat_test_metrics.json).

### 2. Ukuran artefak OpenVINO

**Parameter/kolom:** model; ukuran XML (byte); ukuran BIN (byte); total ukuran pasangan model (MB).

**Isi:** membandingkan ukuran artefak deployment FP32 dan QAT INT8. Total adalah XML + BIN dalam MB desimal; jangan menggantinya dengan ukuran checkpoint pelatihan.

**Sumber:** pasangan artefak di `artifacts/openvino/fp32/` dan `artifacts/openvino/qat_int8/`.

### 3. Benchmark OpenVINO standalone pada CPU OP3

**Parameter/kolom:** mode (synthetic/camera); model; jumlah frame/iterasi; inference mean dan P95 (ms); loop mean dan P95 (ms); effective FPS; CPU sistem dan CPU proses mean (%); RAM sistem dan RSS proses mean (MB).

**Isi:** runtime FP32 dan QAT INT8 pada mode synthetic dan camera, tanpa pipeline ROS. Effective FPS adalah jumlah frame berhasil dibagi durasi aktual; jangan menghitungnya sebagai 1000 dibagi mean inference.

**Sumber:** [raw benchmark standalone](../experiments/hardware_op3/comparison_models/20261007_four_models_run1/).

### 4. ROS QAT INT8 — robot diam, latency dan FPS

**Parameter/kolom:** run; frame; durasi (s); inference mean/P95 (ms); pipeline mean/P95 (ms); effective FPS; jumlah exception.

**Isi:** tiga run QAT diam dan baris gabungan. Latency pipeline mengukur callback hingga deteksi siap sebelum publikasi.

**Sumber:** [data QAT diam](../experiments/hardware_op3/final_qat/).

### 5. ROS QAT INT8 — resource per run dan gabungan

**Parameter/kolom:** run; CPU sistem/CPU proses mean (%); RAM sistem mean (MB); RSS proses mean/peak (MB); suhu mean/maksimum (°C); jumlah sampel resource.

**Isi:** resource untuk tiga run QAT diam dan agregatnya. RAM sistem dan RSS detector adalah dua ukuran berbeda.

**Sumber:** [data QAT diam](../experiments/hardware_op3/final_qat/).

### 6. ROS QAT INT8 — variasi antar tiga run diam

**Parameter/kolom:** metrik; rata-rata nilai per run; simpangan baku (SD) sampel antar-run.

**Metrik baris:** effective FPS; mean inference (ms); mean pipeline (ms); CPU sistem mean (%); CPU proses mean (%); RAM sistem mean (MB); RSS mean (MB).

**Catatan:** SD antar-run memakai ddof=1 dan tidak sama dengan statistik gabungan seluruh frame/sampel.

### 7. ROS QAT INT8 — robot diam versus berjalan, latency dan FPS

**Parameter/kolom:** kondisi/run; frame; durasi (s); inference mean/P95 (ms); pipeline mean/P95 (ms); effective FPS; jumlah exception.

**Isi:** run berjalan 19 Oktober dibandingkan dengan agregat referensi diam QAT yang lebih lama. Tanggal/protokol sumbernya perlu disebutkan agar perbandingan tidak terbaca sebagai satu dataset yang sama.

**Sumber:** [raw run berjalan QAT](../experiments/hardware_op3/operator_runs/20261019T131319Z_qat_berjalan_final/), [data referensi QAT diam](../experiments/hardware_op3/final_qat/).

### 8. ROS QAT INT8 — resource berjalan dan perbandingan gabungan

**Parameter/kolom:** kondisi/run; CPU sistem/CPU proses mean (%); RAM sistem mean (MB); RSS mean/peak (MB); suhu mean/maksimum (°C); jumlah sampel.

**Isi:** resource per run berjalan serta agregat kondisi diam dan berjalan.

**Catatan:** bagian sumber dan keterbatasan pada draft menjelaskan bahwa tingkat penopangan/kontak lantai tidak diukur rinci dan kondisi lain tidak sepenuhnya terkendali.

### 9. ROS QAT INT8 — variasi antar tiga run berjalan

**Parameter/kolom:** metrik; rata-rata nilai per run; SD sampel antar-run.

**Metrik baris:** frame; effective FPS; mean inference (ms); mean pipeline (ms); CPU sistem mean (%); CPU detector mean (%); RAM sistem mean (MB); RSS detector mean (MB); suhu mean (°C).

### 10. ROS FP32 — robot berjalan dan perbandingan dengan QAT, latency/FPS

**Parameter/kolom:** model/kondisi; frame; durasi (s); inference mean/P95 (ms); pipeline mean/P95 (ms); effective FPS; jumlah exception.

**Isi:** tiga run FP32 berjalan, agregat FP32 berjalan, dan agregat QAT berjalan untuk perbandingan model. Hasil per-run FP32 dan agregat QAT perlu tetap dibedakan dengan label yang jelas.

**Sumber:** [hasil FP32 berjalan](../experiments/hardware_op3/operator_runs/20261019T132747Z_fp32_berjalan_final/analysis/FP32_QAT_ROS_FINAL_RESULTS.md), [hasil QAT berjalan](../experiments/hardware_op3/operator_runs/20261019T131319Z_qat_berjalan_final/analysis/WALKING_RESULTS.md).

### 11. ROS FP32 — resource berjalan per run dan perbandingan model

**Parameter/kolom:** model/run; CPU sistem/CPU proses mean (%); RAM sistem mean (MB); RSS mean/peak (MB); suhu mean/maksimum (°C); jumlah sampel.

**Isi:** resource tiga run FP32 serta agregat FP32 dan QAT berjalan.

### 12. ROS FP32 — variasi antar tiga run berjalan

**Parameter/kolom:** metrik; rata-rata nilai per run; SD sampel antar-run.

**Metrik baris:** frame; effective FPS; mean inference (ms); mean pipeline (ms); CPU sistem mean (%); CPU detector mean (%); RAM sistem mean (MB); RSS detector mean (MB); suhu mean (°C).

### 13. Ringkasan ROS diam dan berjalan — dataset 19 Oktober

**Parameter/kolom:** model/kondisi; frame; durasi (s); inference mean/P95 (ms); pipeline mean/P95 (ms); effective FPS; jumlah exception.

**Isi:** empat agregat yang terpisah: FP32 diam, QAT diam, FP32 berjalan, dan QAT berjalan. Berbeda dari tabel 7, tabel ini menggunakan dataset diam 19 Oktober untuk kedua model. Jangan mencampur nilai FPS/resource tabel ini dengan sesi protokol awal pada tabel 15.

### 14. Stability QAT 600 detik

**Parameter/kolom:** durasi (s); frame; inference mean/P95 (ms); pipeline mean/P95 (ms); FPS; exception; CPU sistem/proses mean (%); RAM sistem/RSS mean (MB); suhu maksimum (°C).

**Keterangan tambahan di bawah tabel:** RSS awal; RSS akhir; pertumbuhan RSS (byte); jumlah sampel resource. Pengujian ini satu run terpisah dan tidak dipool dengan run 60 detik.

**Sumber:** [raw stability QAT](../experiments/hardware_op3/stability_qat/20261007_ros_qat/).

### 15. Perbandingan tambahan ROS FP32 dan QAT — 19 Oktober, protokol awal

**Parameter/kolom:** model; frame; durasi (s); inference mean/P95 gabungan (ms); pipeline mean/P95 gabungan (ms); FPS gabungan; CPU sistem/CPU proses mean (%); RAM sistem/RSS mean (MB).

**Isi:** agregat sesi FP32 dan QAT diam pada protokol awal. Ini adalah dataset terpisah dari ringkasan 19 Oktober di tabel 13; nilai FPS yang berbeda harus dipertahankan bersama konteks sumbernya.

**Sumber:** [raw sesi ROS protokol awal](../experiments/hardware_op3/operator_runs/20261019T094035Z_ros_fp32_vs_qat_diam_29153/).

## Pola dan aturan penyusunan

- Tabel 1 berisi metrik akurasi pada TEST berlabel. Tabel 2 berisi ukuran file. Tabel 3–15 berisi metrik runtime/resource dengan protokol berbeda.
- Kolom latency berpasangan mean/P95; pertahankan satuan ms dan label inference versus pipeline/loop.
- Bedakan CPU sistem (%) dari CPU proses/detector (%). CPU proses dapat melebihi 100% karena multithreading.
- Bedakan RAM sistem dari RSS proses. Draft runtime memakai MB desimal (byte/1.000.000), kecuali sumber menyatakan unit lain.
- Effective FPS dihitung dari frame berhasil/durasi aktual. Frame yang tidak masuk callback bukan exception.
- Tabel berisi data agregat tidak boleh diperlakukan sebagai raw per-run. SD tabel variasi adalah SD sampel antar-run (ddof=1); P95 gabungan berasal dari frame mentah.
- Jangan menyatukan TEST PyTorch, benchmark standalone, ROS diam/berjalan, stability 600 detik, dan sesi protokol awal menjadi satu komparasi tanpa label sumber.
- Kamera live tidak memiliki ground truth; jangan membuat precision/recall/F1/mAP dari hitungan deteksi live.
- Pertahankan keterbatasan bukti yang tertulis, khususnya bahwa pengujian berjalan didampingi/ditopang operator dan bukan validasi gait mandiri atau bukti kausal.

## Prompt 1 — Komputer lab/server

Gunakan prompt ini untuk pekerjaan yang sumber datanya berasal dari komputer lab/server: dataset, preprocessing, training, validasi model, TEST, dan export. Prompt ini tidak mencakup benchmark realtime kamera/ROS di robot.

```text
Anda adalah asisten penulisan skripsi untuk tahap komputer lab/server pada penelitian YOLO11n FP32 dan NNCF QAT INT8. Susun tabel dari lingkungan eksperimen dan dataset sampai training, seleksi model, evaluasi TEST, serta export/validasi OpenVINO. Gunakan dokumen dan artefak yang ada di repository. Sajikan tabel Markdown dengan judul, satuan, sumber, dan catatan ketersediaan.

Buat/rapikan kelompok tabel berikut:
1. Lingkungan eksperimen: komponen; nilai; catatan. Cakup host/OS bila tercatat, CPU/GPU, VRAM, Python, PyTorch/torchvision, CUDA runtime/driver, Ultralytics, NNCF, dan OpenVINO. Tandai informasi yang tidak direkam sebagai tidak tersedia.
2. Dataset: tabel split berisi split; jumlah gambar; jumlah anotasi; jumlah background. Tambahkan tabel pemetaan kelas berisi class ID; nama kelas. Jangan mengisi jumlah anotasi per kelas jika sumbernya tidak tersedia.
3. Audit data: pemeriksaan; aturan/parameter; hasil tercatat; sumber/catatan. Cakup pasangan image-label, label kosong/background, orphan label, class ID, koordinat bounding box, dan koreksi polygon ke bounding box. Jangan mengarang nama file atau hitungan audit yang tidak dipersistenkan.
4. Preprocessing dan augmentasi: tahap; operasi/parameter; nilai; sumber. Pisahkan training-time preprocessing/augmentasi dari preprocessing deployment OpenVINO. Ambil imgsz, rect, HSV, transformasi geometri, flip, mosaic, mixup, cutmix, copy-paste, erasing dan parameter lain dari konfigurasi/args run yang benar. Detail LetterBox 640 (auto=false, stride 32), BGR ke RGB, NCHW float32, dan pembagian 255 hanya boleh dilabeli preprocessing deployment jika sesuai dengan kode export.
5. Konfigurasi training FP32: model/pretrained; epochs; patience; batch; workers; imgsz; optimizer; lr0/lrf; momentum; weight decay; seed; device; AMP; cache; augmentasi yang relevan. Gunakan konfigurasi dan manifest FP32 yang berlaku.
6. Riwayat epoch FP32: epoch; waktu; train box/cls/DFL loss; validation precision/recall/mAP50/mAP50-95; validation losses; learning rate. Sumber artifacts/checkpoints/fp32/results.csv. Tegaskan bahwa metrik epoch terakhir tidak otomatis merupakan metrik checkpoint best.pt.
7. Metode dan konfigurasi QAT: langkah; API NNCF; checkpoint sumber; split yang digunakan; epochs; learning rate; range-init samples/batch; optimizer; batch; imgsz; quantizer/struktur; kebijakan parameter trainable; bukti. Bedakan true QAT (create_compressed_model) dari PTQ, smoke test, dan run historis.
8. Seleksi kandidat QAT: kandidat; epochs; lr0; lrf; range-init samples/batch; batch; imgsz; seed; mAP50-95 VAL; mAP50; precision; recall; status terpilih. Gunakan artifacts/checkpoints/qat/selection_manifest.json; pemilihan hanya berdasarkan VAL, bukan TEST.
9. Riwayat epoch checkpoint QAT terpilih: epoch; waktu; train losses; validation precision/recall/mAP50/mAP50-95/losses; learning rate. Gunakan artifacts/checkpoints/qat/results.csv. Tandai experiments/qat/qat_final/results.csv sebagai run historis 5 epoch, bukan checkpoint final terkini.
10. Evaluasi final TEST native PyTorch: model; precision; recall; F1; mAP50; mAP50-95; delta absolut/relatif bila tersedia. Gunakan JSON TEST beku. Jangan klaim tabel ini sebagai akurasi OpenVINO.
11. Artefak dan export: model; XML bytes; BIN bytes; total ukuran; checkpoint sumber; jalur export; provenance/status. Cantumkan tabel validasi OpenVINO terpisah dengan jumlah gambar VAL, relative MAE/gate, node FakeQuantize/INT8-U8, penggunaan PTQ/calibration, dan status hanya jika tercatat di diagnostic/manifests.
12. Hasil validasi/benchmark server OpenVINO: gunakan data server di experiments/server_openvino/ dan dokumen docs/22_ptq_comparison.md, docs/23_server_openvino_benchmark.md, docs/28_server_val_detection_comparison.md. Sertakan metric/kelas/model, latency/FPS, dan resource hanya sesuai tabel/sumber yang tersedia. Beri label VAL dan pisahkan dari benchmark OP3.

Aturan:
- Prioritaskan checkpoint dan manifest canonical saat ini. Jangan menyajikan run QAT historis sebagai hasil final.
- Jangan menebak nilai yang hilang. Beri label tidak tersedia/unresolved dan tunjukkan sumbernya.
- Pisahkan TRAIN, VAL, dan TEST. TRAIN boleh digunakan untuk training/range initialization; kandidat dipilih dengan VAL; TEST hanya untuk evaluasi final satu kali.
- Jangan campur metrik native PyTorch, akurasi OpenVINO VAL, dan hasil runtime robot.
- Pertahankan presisi nilai dan satuan dari sumber, sertakan file sumber di setiap tabel, dan beri interpretasi singkat tanpa klaim kausal.
```

## Prompt 2 — Robot ROBOTIS OP3

Gunakan prompt ini untuk deployment dan pengukuran inference realtime/on-device. Training, tuning QAT, dan evaluasi TEST dilakukan pada komputer lab/server, bukan pada robot.

```text
Anda adalah asisten penulisan skripsi untuk deployment model yang sudah dilatih dan diekspor pada ROBOTIS OP3. Susun tabel runtime dari artefak dan raw measurement robot. Jangan memindahkan hasil training/server ke bagian realtime robot dan jangan menyatakan kamera live memiliki metrik akurasi tanpa ground truth.

Buat tabel protokol/identitas pengujian robot jika datanya tercatat: model/runtime dan path artefak; perangkat/CPU; OS dan versi ROS/OpenVINO; kamera/resolusi/format/FPS; ukuran input dan batch; confidence/IoU; warmup; kondisi (synthetic/camera/diam/berjalan); durasi; CPU; QoS/domain ROS; sampling resource; status run. Nilai yang tidak tercatat harus ditandai tidak tersedia.

Pertahankan tabel runtime hasil akhir berikut:
1. OpenVINO standalone CPU OP3: mode; model; frame/iterasi; inference mean/P95 (ms); loop mean/P95 (ms); effective FPS; CPU sistem/proses mean (%); RAM sistem/RSS mean (MB). Pisahkan synthetic dan camera.
2. ROS QAT diam per run/gabungan: run; frame; durasi (s); inference mean/P95 (ms); pipeline mean/P95 (ms); effective FPS; exception.
3. ROS QAT diam resource: run; CPU sistem/proses mean (%); RAM sistem mean (MB); RSS mean/peak (MB); suhu mean/maksimum (°C); sampel.
4. Variasi QAT diam: metrik; rata-rata per run; SD sampel antar-run.
5. QAT diam vs berjalan: kondisi/run; frame; durasi; inference mean/P95; pipeline mean/P95; effective FPS; exception.
6. Resource QAT berjalan/perbandingan: kondisi/run; CPU sistem/proses; RAM sistem; RSS mean/peak; suhu mean/maksimum; sampel.
7. Variasi QAT berjalan: metrik; rata-rata per run; SD sampel antar-run.
8. FP32 berjalan vs QAT: model/kondisi; frame; durasi; inference mean/P95; pipeline mean/P95; effective FPS; exception.
9. Resource FP32 berjalan/perbandingan: model/run; CPU sistem/proses; RAM sistem; RSS mean/peak; suhu mean/maksimum; sampel.
10. Variasi FP32 berjalan: metrik; rata-rata per run; SD sampel antar-run.
11. Ringkasan ROS empat kondisi dataset 19 Oktober: model/kondisi; frame; durasi; inference mean/P95; pipeline mean/P95; effective FPS; exception.
12. Stability QAT 600 detik: durasi; frame; inference mean/P95; pipeline mean/P95; FPS; exception; CPU sistem/proses; RAM sistem/RSS; suhu maksimum. Sertakan RSS awal/akhir, growth byte, dan jumlah sampel sebagai catatan bila tersedia.
13. Perbandingan ROS FP32/QAT protokol awal: model; frame; durasi; inference mean/P95 gabungan; pipeline mean/P95 gabungan; FPS gabungan; CPU sistem/proses; RAM sistem/RSS.

Gunakan sumber robot di experiments/hardware_op3/ dan draft docs/draft_hasil_pengujian_akhir_skripsi_20261019.md. Pertahankan pemisahan sesi QAT diam referensi, dataset diam/berjalan 19 Oktober, protokol awal, standalone, ROS, dan stability. Jangan pool data berbeda tanggal/protokol.

Aturan:
- Jangan melatih, fine-tune, memilih kandidat, atau melakukan calibration pada robot; laporkan hanya model yang sudah diekspor dari server.
- Effective FPS = jumlah frame berhasil dibagi durasi aktual; jangan menghitungnya sebagai 1000/mean inference. Frame yang hilang sebelum callback bukan exception.
- Untuk gabungan frame hitung P95 dari raw frame; SD variasi antar-run gunakan ddof=1. Bedakan angka pooled dari rata-rata per-run.
- Bedakan inference, pipeline ROS, dan loop latency; bedakan CPU sistem/proses dan RAM sistem/RSS. Gunakan MB desimal sesuai sumber.
- Suhu adalah pembacaan sensor yang tersedia; jangan menyebutnya CPU package jika sensor tidak teridentifikasi.
- Jangan menyatakan precision/recall/F1/mAP dari live camera. Jangan mengklaim gerak robot menyebabkan perubahan FPS; nyatakan keterbatasan kondisi dan operator yang dicatat.
- Pertahankan run gagal/arsip hanya sebagai catatan eksklusi, jangan gabungkan ke tabel utama. Sertakan sumber untuk setiap tabel dan interpretasi deskriptif singkat.
```
