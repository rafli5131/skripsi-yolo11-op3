# Seleksi Kandidat Fine-Tuning QAT NNCF pada VAL (Bab 5.4.3, Tabel 5.2, Gambar 5.21)

Pemilihan model QAT terbaik dilakukan murni pada split **VAL (1.213 citra)** menggunakan metrik utama `mAP50–95` tanpa menyentuh split `TEST`.

## Konfigurasi & Hasil Evaluasi Lima Kandidat QAT (Tabel 5.2)

| Kandidat | Nama Run | Learning rate awal (`lr0`) | Faktor LR akhir (`lrf`) | Epoch maks. | Sampel inisialisasi | Precision VAL (%) | Recall VAL (%) | mAP50 VAL (%) | mAP50–95 VAL (%) | Status |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| **C1** | `qat_lr1e5_r128_e10` | 0.00001 | 0.2 | 10 | 128 | 87.38 | 92.51 | 95.96 | **65.40** | Kandidat |
| **C2** | `qat_lr3e5_r128_e10` | 0.00003 | 0.2 | 10 | 128 | 87.10 | 93.34 | 95.91 | **65.65** | Kandidat |
| **C3** | `qat_lr5e5_r256_e15` | 0.00005 | 0.1 | 15 | 256 | 85.63 | 94.46 | 96.05 | **66.34** | Kandidat |
| **C4** | `qat_lr1e4_r256_e15` | 0.00010 | 0.1 | 15 | 256 | 85.63 | 94.47 | 96.07 | **66.47** | **Terpilih (Epoch 5)** |
| **C5** | `qat_lr3e5_r512_e20` | 0.00003 | 0.1 | 20 | 512 | 86.10 | 94.17 | 96.09 | **65.90** | Kandidat |

## Artefak Terkait
- Checkpoint QAT terpilih (C4, 184 modul quantizer): [`artifacts/checkpoints/qat/qat_best.pt`](../../artifacts/checkpoints/qat/qat_best.pt)
- Riwayat pelatihan C1–C5 per epoch (sumber **Gambar 5.21**): [`artifacts/checkpoints/qat_search/`](../../artifacts/checkpoints/qat_search/)
- Manifest seleksi: [`selection_manifest.json`](selection_manifest.json)
