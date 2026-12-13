# Diagnostik FPS QAT pada OP3, 30 November 2026

Uji vision tanpa perintah gerak pada NUC OP3, model QAT INT8 OpenVINO CPU, input 640×640, kamera Logitech C920 `/dev/video0` 640×480 dengan permintaan 30 FPS, ROS Jazzy, domain 172 dan discovery localhost. Dua run masing-masing sekitar 20 detik, dengan 30 warmup inference dan 30 frame kamera, dijalankan berurutan menggunakan `usb_cam` dan node detector. Debug image dan benchmark telemetry dimatikan. Kondisi fisik robot tidak diklaim sebagai kondisi diam atau berjalan. Setiap run menggunakan proses kamera baru dan adegan/beban tidak dikontrol identik.

| QoS subscriber | Frame | FPS efektif | Inferensi mean (ms) | Pipeline mean (ms) | Umur frame setelah publish P95 (ms) | Exception |
|---|---:|---:|---:|---:|---:|---:|
| BEST_EFFORT, depth 5 | 243 | 12,14 | 13,44 | 17,92 | 54,75 | 0 |
| RELIABLE, depth 1 | 599 | 29,94 | 11,36 | 13,61 | 58,59 | 0 |

FPS adalah jumlah frame yang diproses dibagi durasi aktual. Umur frame setelah publish (`camera_delivery_ms` pada metadata) dihitung dari timestamp kamera sampai setelah publish deteksi, bukan latency transport murni atau waktu penerimaan di consumer. QoS dan depth berubah bersamaan sehingga uji ini tidak mengisolasi efek masing-masing. Hasil mendukung penggunaan RELIABLE/1 pada publisher `usb_cam` yang menawarkan RELIABLE; penyebab internal DDS/scheduling dan jumlah frame hilang tidak terukur. Uji singkat ini bukan bukti kondisi berjalan, kestabilan jangka panjang, atau hasil pengujian skripsi 3 × 60 detik.

Metadata, CSV frame/resource, dan log dua run disalin ke direktori ini. Metadata mempertahankan command dan path asli di `/tmp`; file yang disimpan di sini memakai awalan `best_effort` atau `reliable`. `camera_reliable.log` adalah log kamera pada run RELIABLE, bukan run pertama. Pada percobaan awal RELIABLE, recorder menolak nama output yang sudah ada; percobaan gagal tidak dipakai dalam tabel dan run dilanjutkan dengan ID berbeda.

Verifikasi terpisah menggunakan runner aktual dan default baru, mode `functional`, debug image serta telemetry aktif, selama 15 detik: 449 frame, **29,93 FPS**, nol exception. Protokol, metadata, dan CSV tersedia pada `runner_check/`. Angka ini tidak dipool dengan dua run di atas karena mode functional mengaktifkan keluaran tambahan.

Mode soccer diuji terpisah dengan `--observe-only --seconds 15`: bridge mencatat 450 frame deteksi dan 162 frame bola, tanpa memulai demo aktuator. Angka ini merupakan jumlah frame yang diterima, bukan benchmark FPS resmi. Session, CSV adapter, dan log ada pada `soccer_observe/`. Perilaku soccer yang menggerakkan robot tidak diuji.

Default runner, soccer, dan node detektor sekarang RELIABLE/1 sesuai pilihan pengguna. Publisher BEST_EFFORT memerlukan subscriber BEST_EFFORT yang dipilih secara eksplisit. Protokol historis tetap dapat dipilih dan hasil lama tidak diubah.
