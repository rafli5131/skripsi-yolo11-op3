# Satu script operator OP3

Dari root repository:

```bash
bash scripts/run_op3.sh
```

Pilih model: **1 FP32 OpenVINO**, **2 QAT INT8 OpenVINO**, **3 PTQ INT8 OpenVINO**, atau **4 FP32 PyTorch tanpa OpenVINO**. IR memakai `artifacts/openvino/{fp32,qat_int8,ptq_int8}/model.xml`; native memakai `artifacts/checkpoints/fp32/best.pt`. Memilih model tidak mengaktifkan gerak.

Menu operasi:

| Pilihan | Operasi |
| --- | --- |
| 1 | Visual kamera 120 detik; membutuhkan SSH `-X`/DISPLAY; `q` atau Esc untuk selesai |
| 2 | Benchmark CPU synthetic, warmup 30 + 300 iteration |
| 3 | Benchmark kamera standalone 60 detik; pilih kondisi aktual diam/berjalan |
| 4 | Benchmark ROS OpenVINO, 3 × 60 detik; pilih kondisi aktual diam/berjalan |
| 5 | Jalankan controller hardware tanpa auto init pose; konfirmasi `MANAGER` |
| 6 | Init pose; konfirmasi `INIT`, topang robot saat bergerak |
| 7 | Aktifkan walking dengan parameter existing; konfirmasi `JALAN` setelah posisi stabil |
| 8 | Stop walking; tidak memutus daya motor |
| 9 | Ganti model |
| 10 | Soccer existing: walking-ready pose, kepala mengikuti bola, walking menuju bola, kick dan get-up |
| 11 | Uji adapter YOLO → soccer selama 15 detik tanpa perintah motor |
| 0 | Keluar; kirim stop untuk walking yang dimulai dari menu ini |

Untuk pengukuran berjalan: pilih model → 5 (jika manager belum aktif) → 6 → tunggu robot stabil → 7 → 3 atau 4 → pilih `berjalan` → konfirmasi `UKUR`. Setelah selesai pilih 8. Script tidak mengganti parameter gait dan menolak start/init langsung jika motion gateway existing aktif, agar tidak ada dua pemilik kontrol gerak.

FP32 tanpa OpenVINO memakai menu 1/2/3. Menu 4 menggunakan node OpenVINO; script tidak menyebut pengujian native PyTorch sebagai ROS benchmark. Benchmark tidak otomatis menginisialisasi atau memulai walking.

Hasil baru per model/action/condition disimpan di `experiments/hardware_op3/operator_runs/<timestamp>_<model>_<action>_<condition>_<pid>/`. Raw data final sebelumnya tetap dipertahankan. Visualisasi adalah functional check dan ditandai bukan benchmark resmi. Metadata standalone mencatat kondisi yang dikonfirmasi operator; ROS raw CSV mempunyai condition/run_id.

Pengujian yang menggunakan kamera merekam tampilan kamera dengan kotak deteksi secara otomatis. Untuk benchmark ROS, setiap run memiliki `video/<kondisi>_run_XX.avi` sendiri; benchmark kamera dan visual standalone menyimpan video di `video/`. Soccer dan soccer-observe menyimpan `detections.avi` di direktori sesi masing-masing. Pengujian synthetic tidak memakai kamera sehingga tidak menghasilkan video kamera.

Video AVI menggunakan MJPG dan menampilkan timestamp UTC, nama kelas, dan confidence. Rekaman mengambil sampel hingga 10 frame per detik dari frame yang diproses detektor; ia bukan rekaman seluruh frame kamera dan durasi playback bisa berbeda dari durasi sebenarnya. File `.timestamps.csv` menyimpan waktu setiap frame video, sedangkan `.video.json` mencatat jumlah frame yang ditulis, frame yang tidak masuk antrean, dan status rekaman. Perekaman menambah beban CPU dan disk; FPS efektif dan resource mencerminkan beban tersebut. Pengukuran durasi callback ROS berhenti sebelum frame dimasukkan ke antrean video. Catat bahwa pengukuran dilakukan dengan video dan jangan campur hasilnya dengan protokol lama tanpa rekaman. Gambar kamera robot tidak membuktikan gerak fisik robot dari sudut luar.

Controller yang dijalankan menu 5 berjalan sebagai process terpisah, dengan PID/log di `experiments/hardware_op3/operator_sessions/`. Keluar dari menu menghentikan walking yang dimulai lewat menu, tetapi tidak mematikan manager atau motor. Selama inference/benchmark berjalan di foreground, gunakan terminal kedua untuk stop segera:

```bash
bash scripts/run_op3.sh --action stop
```

Shortcut visual:

```bash
bash scripts/run_op3.sh --model qat --action visual
bash scripts/run_op3.sh --model non_openvino --action visual
```

Shortcut benchmark berjalan, setelah robot benar-benar berjalan:

```bash
bash scripts/run_op3.sh --model ptq --action ros --condition berjalan
bash scripts/run_op3.sh --model non_openvino --action camera --condition berjalan
```

Nama model CLI: `fp32`, `qat`, `ptq`, `non_openvino`. Set kamera audited dengan `--camera-device /dev/video0` atau `OP3_CAMERA_DEVICE`. Runtime bisa diatur melalui `OP3_PYTHON` dan `OP3_TORCH_PYTHON`; lama visual melalui `OP3_VISUAL_SECONDS` (default 120). Jika memakai sparse checkout, sertakan `ros2_ws` melalui `git sparse-checkout add ros2_ws`.

Benchmark ROS yang memulai `usb_cam` menggunakan QoS gambar **reliable, depth 1** secara default. Pengaturan ini mengurangi kehilangan throughput yang diamati dengan QAT pada `best_effort`, depth 5, dan menjaga antrean tetap pendek. Untuk mengulang protokol lama, tentukan `--image-qos-reliability best_effort --image-qos-depth 5` secara eksplisit; simpan hasilnya terpisah dan jangan gabungkan dengan pengukuran protokol baru. FPS aktual tetap bergantung pada laju kamera dan kondisi pengujian.

Ambang confidence deteksi gawang (`class_id` 1) adalah **0,20**; ambang umum bola dan robot tetap **0,25** pada benchmark. Mode soccer tetap memakai ambang bola sendiri, yaitu 0,40. Pengaturan gawang dicatat dalam protokol dan metadata hasil baru; hasil dengan ambang berbeda perlu dilaporkan sebagai protokol berbeda.

## Enam skenario dengan preview dan rekaman

Jalankan dari sesi `ssh -X`, satu perintah setiap kali. Saat `DISPLAY` tersedia, preview deteksi otomatis aktif untuk benchmark ROS dan kamera. Tampilan memakai proses terpisah dan hanya menampilkan sampel frame; `--no-preview` mematikannya. Tekan `q` atau `Esc` pada jendela untuk menghentikan pengujian sebelum selesai. Preview dan perekaman tetap menambah beban sistem sehingga harus dicatat dalam protokol pengukuran.

Ketiga model pada setiap kondisi di bawah memakai 3 run × 60 detik. ROS memiliki default 3 run; `--runs 3` diperlukan untuk mode kamera. Setiap run menyimpan video sendiri. Setelah selesai, runner menampilkan direktori hasil.

```bash
# Robot diam
bash scripts/run_op3.sh --model qat --action ros --condition diam
bash scripts/run_op3.sh --model fp32 --action ros --condition diam
bash scripts/run_op3.sh --model non_openvino --action camera --condition diam --runs 3

# Robot bergerak: jalankan hanya setelah operator memulai dan mengonfirmasi gerak
bash scripts/run_op3.sh --model qat --action ros --condition berjalan
bash scripts/run_op3.sh --model fp32 --action ros --condition berjalan
bash scripts/run_op3.sh --model non_openvino --action camera --condition berjalan --runs 3
```

Label `berjalan` hanya mencatat kondisi yang dikonfirmasi operator; keenam perintah tersebut tidak memulai atau menghentikan gerak. FP32 Ultralytics menggunakan jalur kamera standalone, sedangkan FP32 dan QAT OpenVINO di atas menggunakan ROS. Laju FPS, waktu pipeline, dan resource dari dua jalur ini tidak boleh dinyatakan sebagai perbandingan terkontrol runtime semata. Untuk pengulangan OpenVINO pada jalur yang sama dengan Ultralytics, gunakan `--action camera --runs 3` untuk ketiga model.

Preview perintah tanpa menjalankan inference atau motor:

```bash
bash scripts/run_op3.sh --model qat --action start --dry-run
bash scripts/run_op3.sh --model fp32 --action ros --condition berjalan --dry-run
```

Validasi implementation: route empat model dan pergantian menu diuji dengan dry-run; native `--show` diuji menggunakan kamera C920 dan Qt offscreen selama 3 detik. Record ada di `experiments/hardware_op3/operator_ui_check/native_visual_offscreen/`. Pengujian offscreen tidak membuktikan koneksi SSH X pengguna. Tidak ada command manager/init/start/stop aktual yang dieksekusi selama pengembangan script.

## Soccer dengan model skripsi

Pilih model OpenVINO → **11** untuk memeriksa kamera dan adapter tanpa gerak. Untuk hardware soccer: **5** jika manager belum aktif → **6** → tunggu init pose stabil → letakkan bola terlihat kamera → **10** → ketik `SOCCER` ketika operator sudah siap. Jangan gunakan menu 7 sebelum menu 10: soccer menjadi pemilik kontrol walking. Node soccer existing mengambil alih joint kepala dan badan, menjalankan walking-ready action, lalu state PLAYING untuk mengejar bola.

Soccer menggunakan `op3_demo/op_demo_node` existing, bukan algoritma gait baru. Node ini juga dapat **menendang dan melakukan get-up otomatis**. Robot harus ditopang saat startup dan area kaki/kepala harus bebas. Kualitas gait belum tervalidasi oleh pengujian adapter; offset servo, gait, FOV kamera dan estimasi jarak existing tidak dituning oleh perubahan ini. Soccer tersedia untuk FP32/QAT/PTQ OpenVINO; backend PyTorch native tetap standalone.

Jika X11 aktif, visual bounding box muncul otomatis; `q`/Esc atau Ctrl+C mengakhiri sesi. Tanpa DISPLAY, soccer tetap bisa berjalan dan menerbitkan `/thesis_soccer/debug_image`. Untuk stop dari terminal kedua:

```bash
cd ~/ros2_jazzy/skripsi-yolo11-op3
bash scripts/run_op3.sh --action stop
```

Menu 8/shortcut stop mengirim state FINISHED dan stop demo sebelum stop walking bila thesis soccer aktif. Penghentian tidak memutus daya motor. Proses manager yang sudah ada tetap berjalan.

Adapter memakai hanya kelas `0:ball`, confidence minimal 0.4, memilih confidence tertinggi, menormalisasi pusat ke [-1,1], dan mengirim radius pixel sesuai detector existing. Topic deteksi soccer terpisah: `/thesis_soccer/detections`. Game state khusus `/thesis_soccer/game_state` tidak mengirim PLAYING ke GameController kompetisi. Menolak startup jika pemilik kontrol soccer/motion lain terdeteksi. Kamera, deteksi dan IMU harus fresh; setelah aktif, data stale >1.5 detik atau bola hilang >3 detik menghentikan demo. Resume harus menjalankan soccer lagi; tidak otomatis melanjutkan setelah watchdog stop. Tidak ada pencarian bola dengan walking saat bola hilang.

Kamera `usb_cam` dan detektor soccer menggunakan QoS gambar **reliable, depth 1**. Pengujian tanpa gerak dapat dilakukan melalui `soccer_observe`; perubahan laju deteksi ini tidak dengan sendirinya memvalidasi perilaku gerak soccer.

Log kamera/detector/demo, screenshot deteksi, raw adapter `ball_adapter.csv`, dan `session.json` berada di `experiments/hardware_op3/soccer_sessions/<timestamp>_<model>_<action>_<pid>/`. Ini bukti functional integration, bukan benchmark gait atau hasil akurasi dataset. Observe-only memakai `/thesis_soccer/preview/circle_set` dan tidak membuat publisher aktuator maupun menjalankan `op_demo_node`.

```bash
bash scripts/run_op3.sh --model qat --action soccer_observe
bash scripts/run_op3.sh --model qat --action soccer --dry-run
# Setelah robot siap dan operator berada di dekatnya:
bash scripts/run_op3.sh --model qat --action soccer
```

Verifikasi pada 2026-10-07: observe-only C920 dengan model folder QAT menerima 150 frame bola selama sesi 15 detik. Sesi berikutnya 5 detik menerima 29 frame bola, menyimpan 29 raw rows dan screenshot ball/robot, tanpa actuator demo. Bukti sesi kedua: `experiments/hardware_op3/soccer_sessions/20261007T142326_qat_int8_soccer_observe_31147/`. Empat test adapter/watchdog lulus dan build package skripsi berhasil. Jalur startup live hanya diverifikasi dry-run; kepala, gait, kick/get-up dan stop fisik belum diuji oleh perubahan ini.
