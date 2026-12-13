# Diagnosis penurunan FPS QAT pada pipeline ROS

Temuan utama: pada profil diagnostik QAT, driver mengambil hampir 30 buffer kamera per detik tetapi detector menerima sekitar 16,5 frame per detik. Kehilangan/terlewatinya frame di jalur gambar ROS setelah capture menjelaskan rendahnya effective FPS; waktu inference yang lebih singkat tidak menjamin semua frame mencapai callback. Mekanisme DDS/antrean yang spesifik belum dibuktikan.

## Bukti dari enam run asli

| Model | Run | FPS | Inference mean (ms) | Callback mean (ms) | Median jarak timestamp frame (ms) | Waktu callback / durasi run (%) |
|---|---|---:|---:|---:|---:|---:|
| fp32 | run_01 | 24.86 | 30.52 | 34.23 | 32.03 | 85.1 |
| fp32 | run_02 | 23.66 | 31.20 | 35.11 | 32.03 | 83.1 |
| fp32 | run_03 | 24.92 | 30.72 | 34.43 | 32.03 | 85.8 |
| qat_int8 | run_01 | 13.79 | 13.38 | 18.16 | 67.99 | 25.0 |
| qat_int8 | run_02 | 13.21 | 13.48 | 18.44 | 67.99 | 24.4 |
| qat_int8 | run_03 | 14.17 | 13.34 | 18.10 | 67.99 | 25.6 |

Rumus effective FPS cocok dengan CSV: frame berhasil / durasi aktual. `frames_received` hanya menghitung callback gambar yang diterima detector; bukan seluruh frame hasil kamera. Nol exception berarti tidak ada exception callback, bukan jaminan tidak ada frame hilang sebelum callback. Waktu di luar callback yang diukur tidak otomatis merupakan waktu tunggu kamera; karena itu dilakukan profiling tambahan.

## Diagnostik singkat terpisah

Semua pemeriksaan berikut hanya untuk diagnosis, bukan tambahan run final 3 × 60 detik. Tidak ada perintah aktuator, manager, training, export, atau evaluasi TEST. Data diagnostik berada di subdirektori ini dan tidak digabung ke angka enam run asli.

| Pemeriksaan | Hasil | Arti |
|---|---|---|
| Capture V4L2 langsung, 150 frame | 29.94 FPS menurut timestamp buffer | C920 mampu memasok hampir 30 FPS pada saat diagnosis |
| Kamera ROS tanpa model, 10 detik setelah 30 frame warmup | 26.04 FPS | Jalur ROS sendiri sudah dapat melewatkan sebagian frame dibanding capture langsung; pengukuran dilakukan berurutan |
| Profil callback QAT, 10 detik | 12.86 FPS; full callback mean 18.64 ms | Menunjukkan penurunan berulang dalam profil singkat |
| Tambahan waktu CSV flush dan pembungkus callback | mean 0.095 ms; P95 0.113 ms | Tidak menjelaskan jeda puluhan milidetik per frame |
| Trace ioctl saat QAT, jendela 9.983 detik | 299 DQBUF sukses pada driver; 165 frame tercatat detector | Kehilangan/terlewatnya gambar terjadi sesudah capture driver dan sebelum callback detector |

Penghitung ROS independen pada profil QAT juga menerima sekitar 14 FPS. Ini memperkuat bahwa pembatas bukan hanya inference atau pencatatan di callback detector. Trace menambah overhead dan hasilnya bukan pengganti run final. Selisih jumlah buffer dan frame bukan pengukuran formal packet loss DDS.

## Kode dan konfigurasi yang relevan

- `detector.py:257`: subscription memakai `qos_profile_sensor_data`, yaitu BEST_EFFORT dengan antrean kecil. Pesan dapat terlewat tanpa exception Python.
- Driver `usb_cam_node.cpp:48`: publisher memakai `rclcpp::QoS{100}`. Driver memanggil publish setelah mengambil buffer dan menyalin timestamp V4L2 ke header gambar.
- RMW saat diagnosis: `rmw_fastrtps_cpp`. Ukuran gambar mentah YUYV 640×480 adalah 614.400 byte per pesan. Pengiriman pesan besar melalui DDS/QoS/antrean merupakan fokus pemeriksaan berikutnya; belum diketahui apakah segmen SHM, fragmentasi, buffer, atau scheduling tertentu yang menyebabkan penurunan.
- Pembacaan properti OpenVINO saat diagnosis: FP32 LATENCY/1 stream/12 thread/pinning=false; QAT LATENCY/1 stream/4 thread/pinning=true. Ini konfigurasi otomatis berdasarkan model, tidak dibekukan dalam metadata run asli. Perbedaan tersebut belum terbukti sebagai penyebab kehilangan frame.
- Afinitas main thread sebelum dan sesudah 30 warmup dan run QAT tetap mencakup CPU 0–15 pada profil ini.
- Auto-exposure dan dynamic framerate kamera aktif. Namun capture langsung dan trace driver sama-sama menunjukkan hampir 30 FPS, sehingga keduanya tidak dapat dinyatakan sebagai penyebab pada pemeriksaan ini. [Dokumentasi kontrol kamera Linux](https://www.kernel.org/doc/html/latest/userspace-api/media/v4l/ext-ctrls-camera.html) menjelaskan bahwa dynamic framerate mengizinkan perubahan laju ketika exposure otomatis aktif.
- Kernel journal pada waktu sesi asli tidak memuat pesan USB reset/UVC error dalam jendela yang tersedia. Ada satu pesan perf mengenai sample rate interrupt; tidak cukup untuk menetapkan sebab FPS.
- Penghitung UDP sistem saat pemeriksaan memiliki RcvbufErrors kumulatif. Tidak ada baseline sebelum enam run, sehingga error itu tidak boleh diatribusikan langsung kepada sesi ini.
- `camera_delivery_ms` dihitung sesudah pemrosesan/publikasi, sehingga mencakup waktu callback dan bukan latency pengiriman murni. Diagnosis jarak frame di atas menggunakan header timestamp langsung.

## Tindak lanjut minimal yang disarankan

1. Pertahankan angka dan berkas enam run asli sebagai pengukuran pipeline dengan konfigurasi awal. Jangan mengganti FPS dengan 1000/latency atau menghapus hasil yang lebih rendah.
2. Sebelum mengubah konfigurasi permanen, lakukan satu diagnosis singkat jalur pengiriman gambar: bandingkan QoS/transport sambil menghitung buffer driver dan frame subscriber pada jendela yang sama. Mengubah subscription ke RELIABLE adalah kandidat uji, bukan perbaikan yang sudah terbukti; retransmisi/backpressure juga dapat menaikkan latency.
3. Laporkan perubahan QoS/transport yang diusulkan dan alasannya terlebih dahulu. Jika perubahan diperlukan, gunakan branch terpisah untuk perubahan kode minimal. Terapkan konfigurasi yang sama ke kedua model.
4. Ulangi perbandingan final 3 × 60 detik hanya sesudah konfigurasi diperiksa dan disetujui. Gunakan direktori baru; pisahkan protokol awal dan protokol revisi dalam laporan.

Belum ada perubahan source, model, QoS, buffer DDS, pengaturan daya CPU, atau kontrol kamera manual yang diterapkan. Kamera ROS mengikuti setelan startup driver existing selama diagnosis. Seluruh proses diagnostik telah dihentikan; tidak dilakukan commit/push. Checksum pasangan model tetap sama.

Berkas: `analysis.json`, `camera_stream.txt`, `ros_camera_only.json`, `ros_camera_only_frames.csv`, `qat_profile/`, `qat_camera_trace/`, dan `camera_ioctl_trace.txt`.
