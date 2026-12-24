# Hasil Pengujian ROBOTIS OP3: Kondisi Diam & Bergerak (Bab 6.2–6.3, Tabel 6.5 s.d. Tabel 6.10)

Seluruh angka di bawah dihitung langsung dari data mentah CSV/JSON pada 7 folder sesi final di [`operator_runs/`](operator_runs/) (3 model × 2 kondisi × 3 pengulangan × ~60 detik = **18 run + 18 video bukti `.avi`**).

## Tabel 6.5 Hasil Pengujian Waktu Komputasi pada Kondisi Robot Diam

| Model | Ulangan | Durasi (s) | Inferensi (ms) | Latensi (ms) | FPS | Bukti Video & Raw CSV |
| --- | :---: | ---: | ---: | ---: | ---: | --- |
| FP32 Ultralytics | 1 | 60.03 | 53.19 | 57.13 | 17.44 | [CSV](operator_runs/20261130T085013_fp32_pytorch_camera_diam_17409/run_01/camera_benchmark_fp32_pytorch.csv) · [JSON](operator_runs/20261130T085013_fp32_pytorch_camera_diam_17409/run_01/camera_benchmark_fp32_pytorch.json) · [Video](operator_runs/20261130T085013_fp32_pytorch_camera_diam_17409/run_01/video/camera_benchmark_fp32_pytorch.avi) |
| FP32 Ultralytics | 2 | 60.01 | 49.25 | 55.47 | 17.96 | [CSV](operator_runs/20261130T085013_fp32_pytorch_camera_diam_17409/run_02/camera_benchmark_fp32_pytorch.csv) · [JSON](operator_runs/20261130T085013_fp32_pytorch_camera_diam_17409/run_02/camera_benchmark_fp32_pytorch.json) · [Video](operator_runs/20261130T085013_fp32_pytorch_camera_diam_17409/run_02/video/camera_benchmark_fp32_pytorch.avi) |
| FP32 Ultralytics | 3 | 60.03 | 55.00 | 59.36 | 16.79 | [CSV](operator_runs/20261130T085013_fp32_pytorch_camera_diam_17409/run_03/camera_benchmark_fp32_pytorch.csv) · [JSON](operator_runs/20261130T085013_fp32_pytorch_camera_diam_17409/run_03/camera_benchmark_fp32_pytorch.json) · [Video](operator_runs/20261130T085013_fp32_pytorch_camera_diam_17409/run_03/video/camera_benchmark_fp32_pytorch.avi) |
| **FP32 Ultralytics (gabungan)** | — | **180.08** | **52.42** | **57.28** | **17.40** | — |
| FP32 OpenVINO | 1 | 60.02 | 29.32 | 32.28 | 29.54 | [CSV](operator_runs/20261130T084848_fp32_ros_diam_17170/latency/diam_run_01_frames.csv) · [JSON](operator_runs/20261130T084848_fp32_ros_diam_17170/run_metadata/diam_run_01.json) · [Video](operator_runs/20261130T084848_fp32_ros_diam_17170/video/diam_run_01.avi) |
| FP32 OpenVINO | 2 | 60.02 | 29.20 | 32.19 | 29.56 | [CSV](operator_runs/20261214T051333_fp32_ros_diam_6713/latency/diam_run_01_frames.csv) · [JSON](operator_runs/20261214T051333_fp32_ros_diam_6713/run_metadata/diam_run_01.json) · [Video](operator_runs/20261214T051333_fp32_ros_diam_6713/video/diam_run_01.avi) |
| FP32 OpenVINO | 3 | 60.02 | 29.60 | 32.64 | 29.27 | [CSV](operator_runs/20261214T051333_fp32_ros_diam_6713/latency/diam_run_02_frames.csv) · [JSON](operator_runs/20261214T051333_fp32_ros_diam_6713/run_metadata/diam_run_02.json) · [Video](operator_runs/20261214T051333_fp32_ros_diam_6713/video/diam_run_02.avi) |
| **FP32 OpenVINO (gabungan)** | — | **180.06** | **29.37** | **32.37** | **29.46** | — |
| QAT INT8 OpenVINO | 1 | 60.01 | 11.60 | 14.44 | 29.93 | [CSV](operator_runs/20261130T084512_qat_int8_ros_diam_16709/latency/diam_run_01_frames.csv) · [JSON](operator_runs/20261130T084512_qat_int8_ros_diam_16709/run_metadata/diam_run_01.json) · [Video](operator_runs/20261130T084512_qat_int8_ros_diam_16709/video/diam_run_01.avi) |
| QAT INT8 OpenVINO | 2 | 60.01 | 11.62 | 14.45 | 29.93 | [CSV](operator_runs/20261130T084512_qat_int8_ros_diam_16709/latency/diam_run_02_frames.csv) · [JSON](operator_runs/20261130T084512_qat_int8_ros_diam_16709/run_metadata/diam_run_02.json) · [Video](operator_runs/20261130T084512_qat_int8_ros_diam_16709/video/diam_run_02.avi) |
| QAT INT8 OpenVINO | 3 | 60.02 | 11.60 | 14.29 | 29.92 | [CSV](operator_runs/20261130T084512_qat_int8_ros_diam_16709/latency/diam_run_03_frames.csv) · [JSON](operator_runs/20261130T084512_qat_int8_ros_diam_16709/run_metadata/diam_run_03.json) · [Video](operator_runs/20261130T084512_qat_int8_ros_diam_16709/video/diam_run_03.avi) |
| **QAT INT8 OpenVINO (gabungan)** | — | **180.03** | **11.60** | **14.39** | **29.93** | — |

## Tabel 6.6 Hasil Pengujian Waktu Komputasi pada Kondisi Robot Bergerak

| Model | Ulangan | Durasi (s) | Inferensi (ms) | Latensi (ms) | FPS | Bukti Video & Raw CSV |
| --- | :---: | ---: | ---: | ---: | ---: | --- |
| FP32 Ultralytics | 1 | 60.06 | 56.43 | 60.56 | 16.45 | [CSV](operator_runs/20261214T052049_fp32_pytorch_camera_berjalan_8015/run_01/camera_benchmark_fp32_pytorch.csv) · [JSON](operator_runs/20261214T052049_fp32_pytorch_camera_berjalan_8015/run_01/camera_benchmark_fp32_pytorch.json) · [Video](operator_runs/20261214T052049_fp32_pytorch_camera_berjalan_8015/run_01/video/camera_benchmark_fp32_pytorch.avi) |
| FP32 Ultralytics | 2 | 60.02 | 56.54 | 60.40 | 16.50 | [CSV](operator_runs/20261214T052049_fp32_pytorch_camera_berjalan_8015/run_02/camera_benchmark_fp32_pytorch.csv) · [JSON](operator_runs/20261214T052049_fp32_pytorch_camera_berjalan_8015/run_02/camera_benchmark_fp32_pytorch.json) · [Video](operator_runs/20261214T052049_fp32_pytorch_camera_berjalan_8015/run_02/video/camera_benchmark_fp32_pytorch.avi) |
| FP32 Ultralytics | 3 | 60.03 | 52.30 | 56.67 | 17.58 | [CSV](operator_runs/20261214T052049_fp32_pytorch_camera_berjalan_8015/run_03/camera_benchmark_fp32_pytorch.csv) · [JSON](operator_runs/20261214T052049_fp32_pytorch_camera_berjalan_8015/run_03/camera_benchmark_fp32_pytorch.json) · [Video](operator_runs/20261214T052049_fp32_pytorch_camera_berjalan_8015/run_03/video/camera_benchmark_fp32_pytorch.avi) |
| **FP32 Ultralytics (gabungan)** | — | **180.10** | **55.03** | **59.16** | **16.84** | — |
| FP32 OpenVINO | 1 | 60.03 | 28.92 | 31.54 | 29.85 | [CSV](operator_runs/20261214T051721_fp32_ros_berjalan_7523/latency/berjalan_run_01_frames.csv) · [JSON](operator_runs/20261214T051721_fp32_ros_berjalan_7523/run_metadata/berjalan_run_01.json) · [Video](operator_runs/20261214T051721_fp32_ros_berjalan_7523/video/berjalan_run_01.avi) |
| FP32 OpenVINO | 2 | 60.03 | 29.66 | 32.30 | 29.63 | [CSV](operator_runs/20261214T051721_fp32_ros_berjalan_7523/latency/berjalan_run_02_frames.csv) · [JSON](operator_runs/20261214T051721_fp32_ros_berjalan_7523/run_metadata/berjalan_run_02.json) · [Video](operator_runs/20261214T051721_fp32_ros_berjalan_7523/video/berjalan_run_02.avi) |
| FP32 OpenVINO | 3 | 60.00 | 29.81 | 32.62 | 29.42 | [CSV](operator_runs/20261214T051721_fp32_ros_berjalan_7523/latency/berjalan_run_03_frames.csv) · [JSON](operator_runs/20261214T051721_fp32_ros_berjalan_7523/run_metadata/berjalan_run_03.json) · [Video](operator_runs/20261214T051721_fp32_ros_berjalan_7523/video/berjalan_run_03.avi) |
| **FP32 OpenVINO (gabungan)** | — | **180.07** | **29.46** | **32.15** | **29.63** | — |
| QAT INT8 OpenVINO | 1 | 60.03 | 11.58 | 14.40 | 29.93 | [CSV](operator_runs/20261130T085351_qat_int8_ros_berjalan_17781/latency/berjalan_run_01_frames.csv) · [JSON](operator_runs/20261130T085351_qat_int8_ros_berjalan_17781/run_metadata/berjalan_run_01.json) · [Video](operator_runs/20261130T085351_qat_int8_ros_berjalan_17781/video/berjalan_run_01.avi) |
| QAT INT8 OpenVINO | 2 | 60.01 | 11.53 | 14.33 | 29.93 | [CSV](operator_runs/20261130T085351_qat_int8_ros_berjalan_17781/latency/berjalan_run_02_frames.csv) · [JSON](operator_runs/20261130T085351_qat_int8_ros_berjalan_17781/run_metadata/berjalan_run_02.json) · [Video](operator_runs/20261130T085351_qat_int8_ros_berjalan_17781/video/berjalan_run_02.avi) |
| QAT INT8 OpenVINO | 3 | 60.01 | 11.29 | 14.21 | 29.93 | [CSV](operator_runs/20261130T085351_qat_int8_ros_berjalan_17781/latency/berjalan_run_03_frames.csv) · [JSON](operator_runs/20261130T085351_qat_int8_ros_berjalan_17781/run_metadata/berjalan_run_03.json) · [Video](operator_runs/20261130T085351_qat_int8_ros_berjalan_17781/video/berjalan_run_03.avi) |
| **QAT INT8 OpenVINO (gabungan)** | — | **180.04** | **11.46** | **14.31** | **29.93** | — |

## Tabel 6.7 Perbandingan Keseluruhan Waktu Komputasi Ketiga Model

| Kondisi | Parameter | FP32 Ultralytics | FP32 OpenVINO | QAT INT8 OpenVINO |
| --- | --- | ---: | ---: | ---: |
| Diam | Inferensi (ms) | 52.42 | 29.37 | **11.60** |
| Diam | Latensi (ms) | 57.28 | 32.37 | **14.39** |
| Diam | FPS efektif | 17.40 | 29.46 | **29.93** |
| Bergerak | Inferensi (ms) | 55.03 | 29.46 | **11.46** |
| Bergerak | Latensi (ms) | 59.16 | 32.15 | **14.31** |
| Bergerak | FPS efektif | 16.84 | 29.63 | **29.93** |

## Tabel 6.8 Hasil Pengujian Penggunaan CPU dan Memori pada Kondisi Robot Diam

| Model | Ulangan | CPU sistem (%) | CPU proses (%) | RSS proses (MB) | Raw Resource CSV |
| --- | :---: | ---: | ---: | ---: | --- |
| FP32 Ultralytics | 1 | 50.49 | 801.10 | 397.68 | [CSV](operator_runs/20261130T085013_fp32_pytorch_camera_diam_17409/run_01/resources_camera_benchmark_fp32_pytorch.csv) |
| FP32 Ultralytics | 2 | 49.79 | 788.23 | 399.50 | [CSV](operator_runs/20261130T085013_fp32_pytorch_camera_diam_17409/run_02/resources_camera_benchmark_fp32_pytorch.csv) |
| FP32 Ultralytics | 3 | 50.47 | 802.88 | 396.22 | [CSV](operator_runs/20261130T085013_fp32_pytorch_camera_diam_17409/run_03/resources_camera_benchmark_fp32_pytorch.csv) |
| **FP32 Ultralytics (gabungan)** | — | **50.25 ± 3.01** | **797.40 ± 12.07** | **397.80 ± 5.84** | — |
| FP32 OpenVINO | 1 | 52.34 | 819.21 | 283.96 | [CSV](operator_runs/20261130T084848_fp32_ros_diam_17170/resources/diam_run_01.csv) |
| FP32 OpenVINO | 2 | 52.13 | 816.47 | 278.06 | [CSV](operator_runs/20261214T051333_fp32_ros_diam_6713/resources/diam_run_01.csv) |
| FP32 OpenVINO | 3 | 52.25 | 816.66 | 280.34 | [CSV](operator_runs/20261214T051333_fp32_ros_diam_6713/resources/diam_run_02.csv) |
| **FP32 OpenVINO (gabungan)** | — | **52.24 ± 1.38** | **817.45 ± 19.96** | **280.78 ± 2.99** | — |
| QAT INT8 OpenVINO | 1 | 9.94 | 153.10 | 266.38 | [CSV](operator_runs/20261130T084512_qat_int8_ros_diam_16709/resources/diam_run_01.csv) |
| QAT INT8 OpenVINO | 2 | 10.04 | 153.17 | 267.09 | [CSV](operator_runs/20261130T084512_qat_int8_ros_diam_16709/resources/diam_run_02.csv) |
| QAT INT8 OpenVINO | 3 | 10.02 | 152.61 | 266.68 | [CSV](operator_runs/20261130T084512_qat_int8_ros_diam_16709/resources/diam_run_03.csv) |
| **QAT INT8 OpenVINO (gabungan)** | — | **10.00 ± 0.52** | **152.96 ± 4.77** | **266.71 ± 4.68** | — |

## Tabel 6.9 Hasil Pengujian Penggunaan CPU dan Memori pada Kondisi Robot Bergerak

| Model | Ulangan | CPU sistem (%) | CPU proses (%) | RSS proses (MB) | Raw Resource CSV |
| --- | :---: | ---: | ---: | ---: | --- |
| FP32 Ultralytics | 1 | 52.75 | 802.90 | 391.70 | [CSV](operator_runs/20261214T052049_fp32_pytorch_camera_berjalan_8015/run_01/resources_camera_benchmark_fp32_pytorch.csv) |
| FP32 Ultralytics | 2 | 52.41 | 803.02 | 394.74 | [CSV](operator_runs/20261214T052049_fp32_pytorch_camera_berjalan_8015/run_02/resources_camera_benchmark_fp32_pytorch.csv) |
| FP32 Ultralytics | 3 | 52.19 | 798.65 | 396.69 | [CSV](operator_runs/20261214T052049_fp32_pytorch_camera_berjalan_8015/run_03/resources_camera_benchmark_fp32_pytorch.csv) |
| **FP32 Ultralytics (gabungan)** | — | **52.45 ± 3.00** | **801.52 ± 8.28** | **394.38 ± 7.03** | — |
| FP32 OpenVINO | 1 | 54.19 | 827.23 | 284.13 | [CSV](operator_runs/20261214T051721_fp32_ros_berjalan_7523/resources/berjalan_run_01.csv) |
| FP32 OpenVINO | 2 | 54.94 | 841.79 | 283.75 | [CSV](operator_runs/20261214T051721_fp32_ros_berjalan_7523/resources/berjalan_run_02.csv) |
| FP32 OpenVINO | 3 | 54.97 | 842.48 | 283.93 | [CSV](operator_runs/20261214T051721_fp32_ros_berjalan_7523/resources/berjalan_run_03.csv) |
| **FP32 OpenVINO (gabungan)** | — | **54.70 ± 1.57** | **837.17 ± 23.09** | **283.94 ± 1.13** | — |
| QAT INT8 OpenVINO | 1 | 10.02 | 152.60 | 266.49 | [CSV](operator_runs/20261130T085351_qat_int8_ros_berjalan_17781/resources/berjalan_run_01.csv) |
| QAT INT8 OpenVINO | 2 | 9.91 | 152.33 | 265.68 | [CSV](operator_runs/20261130T085351_qat_int8_ros_berjalan_17781/resources/berjalan_run_02.csv) |
| QAT INT8 OpenVINO | 3 | 9.57 | 151.19 | 266.12 | [CSV](operator_runs/20261130T085351_qat_int8_ros_berjalan_17781/resources/berjalan_run_03.csv) |
| **QAT INT8 OpenVINO (gabungan)** | — | **9.83 ± 0.51** | **152.04 ± 4.21** | **266.09 ± 4.66** | — |

## Tabel 6.10 Perbandingan Keseluruhan Penggunaan CPU dan Memori pada ROBOTIS OP3

| Kondisi | Parameter | FP32 Ultralytics | FP32 OpenVINO | QAT INT8 OpenVINO |
| --- | --- | ---: | ---: | ---: |
| Diam | CPU sistem (%) | 50.25 ± 3.01 | 52.24 ± 1.38 | **10.00 ± 0.52** |
| Diam | CPU proses (%) | 797.40 ± 12.07 | 817.45 ± 19.96 | **152.96 ± 4.77** |
| Diam | RSS proses (MB) | 397.80 ± 5.84 | 280.78 ± 2.99 | **266.71 ± 4.68** |
| Bergerak | CPU sistem (%) | 52.45 ± 3.00 | 54.70 ± 1.57 | **9.83 ± 0.51** |
| Bergerak | CPU proses (%) | 801.52 ± 8.28 | 837.17 ± 23.09 | **152.04 ± 4.21** |
| Bergerak | RSS proses (MB) | 394.38 ± 7.03 | 283.94 ± 1.13 | **266.09 ± 4.66** |
