# Pengujian Waktu Komputasi Tanpa ROS 2 pada ROBOTIS OP3 (Bab 6.2.3.1–6.2.3.2, Tabel 6.4, Gambar 6.4 & 6.5)

Pengujian standalone pada CPU Intel NUC12WSHi5 ROBOTIS OP3 (input 640 × 640, batch 1, warm-up 30 iterasi).

## Tabel 6.4 Hasil Pengujian Waktu Komputasi Menggunakan Masukan Sintetis (300 Iterasi)

| Model | Rata-rata waktu inferensi (ms) | Median inferensi (ms) | IQR inferensi (ms) | Rata-rata latensi pemrosesan (ms) | Median latensi (ms) | FPS efektif |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| FP32 Ultralytics | 52.70 | 53.15 | 1.76 | 55.31 | 55.65 | 18.07 |
| FP32 OpenVINO | 28.05 | 27.96 | 1.31 | 29.87 | 29.77 | 33.46 |
| QAT INT8 OpenVINO | 11.23 | 11.19 | 0.11 | 12.93 | 12.89 | 77.23 |

## Hasil Pengujian Kamera Langsung Tanpa ROS 2 (60 Detik — Subbab 6.2.3.2 & Gambar 6.5)

| Model | Frame terproses | Rata-rata waktu inferensi (ms) | Rata-rata latensi loop (ms) | FPS efektif |
| --- | ---: | ---: | ---: | ---: |
| FP32 Ultralytics | 1055 | 50.92 | 56.85 | 17.58 |
| FP32 OpenVINO | 1238 | 37.17 | 48.47 | 20.63 |
| QAT INT8 OpenVINO | 1459 | 12.10 | 41.11 | 24.31 |
