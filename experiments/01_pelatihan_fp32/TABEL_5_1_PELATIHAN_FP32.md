# Pelatihan Model Baseline YOLO11n FP32 (Bab 5.4.2, Tabel 5.1, Gambar 5.20)

## Konfigurasi Pelatihan (Tabel 5.1)

| Parameter | Nilai |
| --- | --- |
| Bobot awal | `yolo11n.pt` |
| Ukuran masukan | 640 × 640 piksel |
| Epoch maksimum | 100 |
| Batch size | 16 |
| Optimizer | AdamW |
| Learning rate awal (`lr0`) | 0,001111 |
| Momentum | 0,9 |
| Weight decay | 0,0005 |
| Seed | 42 |
| Patience | 20 |
| Automatic Mixed Precision (AMP) | Aktif |
| Workers | 2 |

## Ringkasan Hasil Pelatihan (100 Epoch)
- **Durasi pelatihan**: 56 menit 26 detik (`3385,78 detik` pada `results.csv`).
- **Metrik validasi epoch ke-100**: Precision **94,75%**, Recall **94,70%**, mAP50 **97,38%**, mAP50–95 **77,85%**.
- **Artefak bobot terpilih**: [`artifacts/checkpoints/fp32/best.pt`](../../artifacts/checkpoints/fp32/best.pt)
- **Riwayat per epoch**: [`results.csv`](results.csv) (sumber kurva **Gambar 5.20**).
