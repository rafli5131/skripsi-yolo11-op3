# Arsip Eksperimen Eksplorasi, Percobaan Gagal, dan Dokumen Historis (`archive/`)

Direktori `archive/` menyimpan seluruh riwayat percobaan selama proses penelitian yang **tidak dimasukkan ke dalam hasil akhir `SKRIPSI Final.docx`**, sehingga direktori utama [`experiments/`](../experiments/README.md) dan [`docs/`](../docs/README.md) tetap bersih, fokus, dan 100% selaras dengan naskah skripsi.

## Isi Direktori Arsip

| Subdirektori | Keterangan & Alasan Diarsipkan |
| --- | --- |
| [`experiments_unused/operator_runs_gagal_dan_protokol_lama/`](experiments_unused/operator_runs_gagal_dan_protokol_lama/) | 27 sesi pengujian awal/berulang pada ROBOTIS OP3 (termasuk pengujian 7 & 19 Oktober dengan protokol lama `QoS BEST_EFFORT depth 5` sebelum perbaikan ke `RELIABLE depth 1`, sesi yang terputus di tengah pengulangan, serta 13 tes visual berulang pada 30 November). Berkas CSV/JSON/log tetap disimpan; berkas video `.avi` pada run gagal dihapus untuk menghemat ~925 MB. |
| [`experiments_unused/video_checks_20261130/`](experiments_unused/video_checks_20261130/) | Uji coba awal fitur perekaman bukti video (`.avi` dihapus, metadata CSV/JSON disimpan). |
| [`experiments_unused/op3_uji_awal_dan_diagnostik/`](experiments_unused/op3_uji_awal_dan_diagnostik/) | Pengujian diagnostik QoS A/B, uji stabilitas 600 detik (10 menit), sesi observasi `soccer_bridge`, dan benchmark awal 7 Oktober yang tidak masuk ke Bab 6. |
| [`experiments_unused/server_openvino_epyc_latency/`](experiments_unused/server_openvino_epyc_latency/) | Benchmark waktu inferensi sintetis pada CPU server AMD EPYC (hanya diagnostik host pelatihan; pengujian waktu komputasi skripsi dilakukan langsung di CPU Intel NUC12WSHi5 ROBOTIS OP3). |
| [`experiments_unused/debug_dan_smoke/`](experiments_unused/debug_dan_smoke/) & [`qat_final_5epoch_historis/`](experiments_unused/qat_final_5epoch_historis/) | Uji *smoke test* awal pelatihan FP32/QAT, uji kecepatan *batch size*, serta run QAT 5-epoch awal sebelum pencarian 5 kandidat QAT (C1–C5). |
| [`experiments_unused/openvino_export_diagnostics_lama/`](experiments_unused/openvino_export_diagnostics_lama/) | Catatan diagnostik jalur ekspor ONNX lama sebelum jalur *direct OpenVINO* terpilih dan lolos validasi. |
| [`ptq_comparator/`](ptq_comparator/) | Artefak dan hasil evaluasi *Post-Training Quantization* (PTQ INT8). Sesuai **Bab 1.5 Batasan Masalah (c)** dan **Bab 7.2 Saran (a)**, penelitian akhir dibatasi pada perbandingan FP32 vs QAT INT8 tanpa menguji metode kuantisasi lain. |
| [`metrics_a9a5b9d5_sebelum_sinkron_skripsi/`](metrics_a9a5b9d5_sebelum_sinkron_skripsi/) | Cadangan berkas CSV/JSON dari commit `a9a5b9d5` sebelum diselaraskan kembali dengan hasil asli kandidat QAT C4 (`cdb440ca` & `5240e0f9`) yang tertulis pada Tabel 6.1–6.3 `SKRIPSI Final.docx`. |
| [`docs_historis/`](docs_historis/) & [`figures_historis/`](figures_historis/) | Catatan perkembangan per fase (`00_` s.d. `33_`), draf laporan 19 Oktober 2026, serta grafik PNG/SVG versi lama. |
| [`legacy_scripts/`](legacy_scripts/) | Skrip ekspor dan wrapper shell lama yang sudah digantikan oleh `step01`–`step07` dan `scripts/run_op3.sh`. |
