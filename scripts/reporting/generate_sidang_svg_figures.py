#!/usr/bin/env python3
"""Generate publication-ready SVG figures in docs/figures/ matching SKRIPSI Final.docx."""
from __future__ import annotations

import csv
import html
import json
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
OUT = REPO / "docs" / "figures"

C_ULTRA = "#4C78A8"   # Slate blue - FP32 Ultralytics
C_FP32 = "#F58518"    # Academic orange - FP32 OpenVINO
C_QAT = "#2B8CBE"     # Teal/cyan-blue - QAT INT8 OpenVINO
C_QAT_ALT = "#54A24B" # Green accent
PALETTE_5 = ["#4C78A8", "#F58518", "#54A24B", "#E45756", "#B279A2"]


def fmt(val: float, dec: int = 2) -> str:
    return f"{val:.{dec}f}".replace(".", ",")


def esc(s: str) -> str:
    return html.escape(str(s))


def svg_wrap(width: int, height: int, title: str, subtitle: str, body: list[str], footer: str = "") -> str:
    lines = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" viewBox="0 0 {width} {height}" style="font-family: \'Segoe UI\', Arial, sans-serif; background: #ffffff;">',
        f'  <title>{esc(title)}</title>',
        f'  <rect width="{width}" height="{height}" fill="#ffffff"/>',
        f'  <text x="{width/2:.1f}" y="28" text-anchor="middle" font-size="16" font-weight="700" fill="#1a1a1a">{esc(title)}</text>',
        f'  <text x="{width/2:.1f}" y="48" text-anchor="middle" font-size="12" fill="#555555">{esc(subtitle)}</text>',
        *body,
    ]
    if footer:
        lines.append(f'  <text x="{width/2:.1f}" y="{height - 12}" text-anchor="middle" font-size="11" fill="#666666">{esc(footer)}</text>')
    lines.append("</svg>\n")
    return "\n".join(lines)


def grouped_bar_svg(
    title: str,
    subtitle: str,
    groups: list[str],
    series: list[tuple[str, str, list[float]]],
    y_label: str,
    y_max: float,
    y_step: float,
    decimals: int = 2,
    footer: str = "",
    width: int = 760,
    height: int = 420,
) -> str:
    left, right, top, bottom = 78, width - 32, 86, height - 62
    pw, ph = right - left, bottom - top
    body = []

    # Legend
    lx = left
    for name, color, _ in series:
        body.append(f'  <rect x="{lx}" y="60" width="14" height="14" rx="2" fill="{color}"/>')
        body.append(f'  <text x="{lx + 20}" y="71" font-size="12" fill="#222222">{esc(name)}</text>')
        lx += 28 + len(name) * 7.4

    # Grid & Y ticks
    t = 0.0
    while t <= y_max + 1e-6:
        y = bottom - (t / y_max) * ph
        stroke = "#cccccc" if t == 0 else "#eeeeee"
        body.append(f'  <line x1="{left}" y1="{y:.1f}" x2="{right}" y2="{y:.1f}" stroke="{stroke}" stroke-width="1"/>')
        lbl = fmt(t, 0 if y_step >= 1 else 1)
        body.append(f'  <text x="{left - 10}" y="{y + 4:.1f}" text-anchor="end" font-size="11" fill="#444444">{lbl}</text>')
        t += y_step

    body.append(f'  <line x1="{left}" y1="{top}" x2="{left}" y2="{bottom}" stroke="#888888" stroke-width="1.2"/>')
    body.append(f'  <line x1="{left}" y1="{bottom}" x2="{right}" y2="{bottom}" stroke="#555555" stroke-width="1.2"/>')
    body.append(f'  <text x="22" y="{(top + bottom)/2:.1f}" text-anchor="middle" font-size="12" font-weight="600" fill="#333333" transform="rotate(-90 22 {(top + bottom)/2:.1f})">{esc(y_label)}</text>')

    ng = len(groups)
    ns = len(series)
    gw = pw / ng
    bw = min(56.0, (gw * 0.72) / ns)
    total_bw = bw * ns + (ns - 1) * 6

    for gi, gname in enumerate(groups):
        gx = left + gi * gw + gw / 2
        start_x = gx - total_bw / 2
        for si, (sname, color, vals) in enumerate(series):
            val = vals[gi]
            bh = (val / y_max) * ph
            bx = start_x + si * (bw + 6)
            by = bottom - bh
            body.append(f'  <rect x="{bx:.1f}" y="{by:.1f}" width="{bw:.1f}" height="{bh:.1f}" rx="2" fill="{color}"/>')
            body.append(f'  <text x="{bx + bw/2:.1f}" y="{by - 6:.1f}" text-anchor="middle" font-size="11" font-weight="600" fill="#222222">{fmt(val, decimals)}</text>')
        body.append(f'  <text x="{gx:.1f}" y="{bottom + 22}" text-anchor="middle" font-size="12" font-weight="600" fill="#222222">{esc(gname)}</text>')

    return svg_wrap(width, height, title, subtitle, body, footer)


def line_chart_svg(
    title: str,
    subtitle: str,
    series: list[tuple[str, str, list[tuple[float, float]]]],
    x_label: str,
    y_label: str,
    x_max: float,
    y_min: float,
    y_max: float,
    y_step: float,
    highlight_point: tuple[float, float, str] | None = None,
    footer: str = "",
    width: int = 760,
    height: int = 420,
) -> str:
    left, right, top, bottom = 78, width - 36, 88, height - 62
    pw, ph = right - left, bottom - top
    body = []

    lx = left
    for name, color, _ in series:
        body.append(f'  <line x1="{lx}" y1="65" x2="{lx + 18}" y2="65" stroke="{color}" stroke-width="2.5"/>')
        body.append(f'  <circle cx="{lx + 9}" cy="65" r="3.5" fill="{color}"/>')
        body.append(f'  <text x="{lx + 24}" y="69" font-size="12" fill="#222222">{esc(name)}</text>')
        lx += 36 + len(name) * 7.2

    t = y_min
    while t <= y_max + 1e-6:
        y = bottom - ((t - y_min) / (y_max - y_min)) * ph
        body.append(f'  <line x1="{left}" y1="{y:.1f}" x2="{right}" y2="{y:.1f}" stroke="#eeeeee" stroke-width="1"/>')
        body.append(f'  <text x="{left - 10}" y="{y + 4:.1f}" text-anchor="end" font-size="11" fill="#444444">{fmt(t, 1 if y_step < 1 else 0)}</text>')
        t += y_step

    for xv in range(0, int(x_max) + 1, max(1, int(x_max // 5))):
        if xv == 0:
            xv = 1
        x = left + (xv / x_max) * pw
        body.append(f'  <line x1="{x:.1f}" y1="{bottom}" x2="{x:.1f}" y2="{bottom + 5}" stroke="#555555"/>')
        body.append(f'  <text x="{x:.1f}" y="{bottom + 20}" text-anchor="middle" font-size="11" fill="#444444">{xv}</text>')

    body.append(f'  <line x1="{left}" y1="{top}" x2="{left}" y2="{bottom}" stroke="#888888" stroke-width="1.2"/>')
    body.append(f'  <line x1="{left}" y1="{bottom}" x2="{right}" y2="{bottom}" stroke="#555555" stroke-width="1.2"/>')
    body.append(f'  <text x="{(left + right)/2:.1f}" y="{bottom + 40}" text-anchor="middle" font-size="12" font-weight="600" fill="#333333">{esc(x_label)}</text>')
    body.append(f'  <text x="22" y="{(top + bottom)/2:.1f}" text-anchor="middle" font-size="12" font-weight="600" fill="#333333" transform="rotate(-90 22 {(top + bottom)/2:.1f})">{esc(y_label)}</text>')

    for name, color, pts in series:
        coords = []
        for xv, yv in pts:
            px = left + (xv / x_max) * pw
            py = bottom - ((yv - y_min) / (y_max - y_min)) * ph
            coords.append((px, py))
        d = " ".join(f"{'M' if i == 0 else 'L'} {px:.1f} {py:.1f}" for i, (px, py) in enumerate(coords))
        body.append(f'  <path d="{d}" fill="none" stroke="{color}" stroke-width="2.2"/>')
        for px, py in coords:
            body.append(f'  <circle cx="{px:.1f}" cy="{py:.1f}" r="3" fill="{color}"/>')

    if highlight_point:
        hx, hy, hlabel = highlight_point
        px = left + (hx / x_max) * pw
        py = bottom - ((hy - y_min) / (y_max - y_min)) * ph
        body.append(f'  <circle cx="{px:.1f}" cy="{py:.1f}" r="6.5" fill="none" stroke="#111111" stroke-width="2"/>')
        body.append(f'  <text x="{px + 10:.1f}" y="{py - 8:.1f}" font-size="11" font-weight="700" fill="#111111">{esc(hlabel)}</text>')

    return svg_wrap(width, height, title, subtitle, body, footer)


def main():
    OUT.mkdir(parents=True, exist_ok=True)

    # 1. Gambar 3.4 Proporsi TRAIN, VAL, dan TEST
    (OUT / "gambar_3_4_proporsi_dataset.svg").write_text(
        grouped_bar_svg(
            "Gambar 3.4 Proporsi Dataset TRAIN, VAL, dan TEST",
            "Total 6.405 citra dan 8.402 anotasi objek (ball, gawang, robot)",
            ["TRAIN (71,82%)", "VAL (18,94%)", "TEST (9,24%)"],
            [("Jumlah Citra", C_ULTRA, [4600, 1213, 592]), ("Jumlah Anotasi Objek", C_FP32, [6143, 1525, 734])],
            "Jumlah", 7000, 1000, decimals=0,
            footer="Sumber: data/dataset/data.yaml dan audit dataset Roboflow advance_vision_human.",
        ),
        encoding="utf-8",
    )

    # 2. Gambar 5.20 Kurva Pelatihan dan Validasi FP32 (sampel epoch 1, 5, 10, ..., 100)
    fp32_rows = list(csv.DictReader((REPO / "experiments/01_pelatihan_fp32/results.csv").open(encoding="utf-8")))
    sampled = [r for r in fp32_rows if int(float(r["epoch"].strip())) == 1 or int(float(r["epoch"].strip())) % 5 == 0]
    (OUT / "gambar_5_20_kurva_pelatihan_fp32.svg").write_text(
        line_chart_svg(
            "Gambar 5.20 Perkembangan Metrik Validasi Pelatihan YOLO11n FP32",
            "Sampel epoch ke-1 dan kelipatan 5 hingga epoch ke-100 pada split VAL",
            [
                ("mAP50 (%)", C_ULTRA, [(float(r["epoch"]), float(r["metrics/mAP50(B)"]) * 100) for r in sampled]),
                ("Precision (%)", C_FP32, [(float(r["epoch"]), float(r["metrics/precision(B)"]) * 100) for r in sampled]),
                ("Recall (%)", C_QAT_ALT, [(float(r["epoch"]), float(r["metrics/recall(B)"]) * 100) for r in sampled]),
                ("mAP50–95 (%)", "#E45756", [(float(r["epoch"]), float(r["metrics/mAP50-95(B)"]) * 100) for r in sampled]),
            ],
            "Epoch", "Skor Validasi (%)", 100, 30, 100, 10,
            footer="Sumber: experiments/01_pelatihan_fp32/results.csv (100 epoch, durasi 56 menit 26 detik).",
        ),
        encoding="utf-8",
    )

    # 3. Gambar 5.21 Perkembangan metrik evaluasi kandidat QAT C1–C5
    sel = json.loads((REPO / "artifacts/checkpoints/qat/selection_manifest.json").read_text(encoding="utf-8"))
    qat_series = []
    for i, c in enumerate(sel["candidates"]):
        c_rows = list(csv.DictReader((REPO / f"artifacts/checkpoints/qat_search/{c['name']}/results.csv").open(encoding="utf-8")))
        pts = [(float(r["epoch"]), float(r["metrics/mAP50-95(B)"]) * 100) for r in c_rows]
        qat_series.append((f"C{i+1} ({c['name']})", PALETTE_5[i], pts))
    (OUT / "gambar_5_21_kandidat_qat.svg").write_text(
        line_chart_svg(
            "Gambar 5.21 Perkembangan mAP50–95 Kandidat Model QAT pada VAL",
            "Lima kandidat fine-tuning NNCF QAT (C1–C5); C4 terpilih pada epoch ke-5 (66,47%)",
            qat_series,
            "Epoch", "mAP50–95 VAL (%)", 20, 62, 68, 1,
            highlight_point=(5.0, 66.472, "C4 Terpilih (Epoch 5: 66,47%)"),
            footer="Sumber: artifacts/checkpoints/qat_search/*/results.csv & selection_manifest.json.",
        ),
        encoding="utf-8",
    )

    # 4. Gambar 6.1, 6.2, 6.3 (TEST PyTorch - Tabel 6.1 & 6.2)
    fp32_t = json.loads((REPO / "experiments/03_evaluasi_test_pytorch/fp32_test_metrics.json").read_text(encoding="utf-8"))
    qat_t = json.loads((REPO / "experiments/03_evaluasi_test_pytorch/qat_test_metrics.json").read_text(encoding="utf-8"))
    m_keys = [("Precision", "precision"), ("Recall", "recall"), ("F1-score", "F1"), ("mAP50", "mAP50"), ("mAP50–95", "mAP50-95")]
    (OUT / "gambar_6_1_kinerja_sebelum_sesudah_qat.svg").write_text(
        grouped_bar_svg(
            "Gambar 6.1 Perbandingan Kinerja Model YOLO11n Sebelum dan Sesudah QAT",
            "Evaluasi pada dataset TEST (592 citra, 734 anotasi objek) — Tabel 6.1",
            [k[0] for k in m_keys],
            [
                ("FP32 PyTorch (%)", C_ULTRA, [fp32_t["overall"][k[1]] * 100 for k in m_keys]),
                ("QAT PyTorch (%)", C_QAT, [qat_t["overall"][k[1]] * 100 for k in m_keys]),
            ],
            "Skor (%)", 105, 20, decimals=2,
            footer="Selisih (QAT − FP32): Precision −6,43 | Recall −1,75 | F1 −4,20 | mAP50 −1,03 | mAP50–95 −12,26 poin persentase.",
        ),
        encoding="utf-8",
    )

    classes = [("Bola", "ball"), ("Gawang", "gawang"), ("Robot", "robot")]
    (OUT / "gambar_6_2_ap50_per_kelas.svg").write_text(
        grouped_bar_svg(
            "Gambar 6.2 Perbandingan Nilai AP50 pada Setiap Kelas Objek",
            "Evaluasi pada dataset TEST (592 citra, 734 anotasi objek) — Tabel 6.2",
            [c[0] for c in classes],
            [
                ("FP32 PyTorch (%)", C_ULTRA, [fp32_t["per_class"][c[1]]["mAP50"] * 100 for c in classes]),
                ("QAT PyTorch (%)", C_QAT, [qat_t["per_class"][c[1]]["mAP50"] * 100 for c in classes]),
            ],
            "AP50 (%)", 105, 20, decimals=2,
            footer="Sumber: experiments/03_evaluasi_test_pytorch/comparison.csv.",
        ),
        encoding="utf-8",
    )
    (OUT / "gambar_6_3_ap50_95_per_kelas.svg").write_text(
        grouped_bar_svg(
            "Gambar 6.3 Perbandingan Nilai AP50–95 pada Setiap Kelas Objek",
            "Evaluasi pada dataset TEST (592 citra, 734 anotasi objek) — Tabel 6.2",
            [c[0] for c in classes],
            [
                ("FP32 PyTorch (%)", C_ULTRA, [fp32_t["per_class"][c[1]]["mAP50-95"] * 100 for c in classes]),
                ("QAT PyTorch (%)", C_QAT, [qat_t["per_class"][c[1]]["mAP50-95"] * 100 for c in classes]),
            ],
            "AP50–95 (%)", 100, 20, decimals=2,
            footer="Sumber: experiments/03_evaluasi_test_pytorch/comparison.csv.",
        ),
        encoding="utf-8",
    )

    # 5. Gambar 6.4 Boxplot waktu sintetis (preserve existing high-detail SVG boxplot & update source note)
    orig_box = REPO / "archive/figures_historis/op3_boxplot_latensi_tiga_model.svg"
    if orig_box.exists():
        box_svg = orig_box.read_text(encoding="utf-8").replace(
            "experiments/hardware_op3/comparison_models/20261007_four_models_run1",
            "experiments/05_op3_tanpa_ros2",
        )
        (OUT / "gambar_6_4_boxplot_waktu_sintetis.svg").write_text(box_svg, encoding="utf-8")

    # 6. Gambar 6.5 Perbandingan FPS efektif tanpa ROS 2
    st_rows = {(r["mode"], r["model"]): r for r in csv.DictReader((REPO / "experiments/05_op3_tanpa_ros2/comparison_three_models.csv").open(encoding="utf-8"))}
    models_3 = [("FP32 Ultralytics", C_ULTRA), ("FP32 OpenVINO", C_FP32), ("QAT INT8 OpenVINO", C_QAT)]
    (OUT / "gambar_6_5_fps_tanpa_ros2.svg").write_text(
        grouped_bar_svg(
            "Gambar 6.5 Perbandingan FPS Efektif pada Pengujian Tanpa ROS 2",
            "Masukan sintetis (300 iterasi) vs kamera langsung Logitech C920 (60 detik) pada CPU ROBOTIS OP3",
            ["Masukan Sintetis", "Kamera Langsung"],
            [(m, col, [float(st_rows[("synthetic", m)]["effective_fps"]), float(st_rows[("camera", m)]["effective_fps"])]) for m, col in models_3],
            "FPS Efektif", 90, 15, decimals=2,
            footer="Sumber: experiments/05_op3_tanpa_ros2/comparison_three_models.csv (Tabel 6.4 & Subbab 6.2.3.2).",
        ),
        encoding="utf-8",
    )

    # 7. Gambar 6.6 s.d. Gambar 6.10 (Diam vs Bergerak — Tabel 6.7 & Tabel 6.10)
    pooled = {(r["condition"], r["model"]): r for r in csv.DictReader((REPO / "experiments/06_op3_diam_dan_bergerak/rekap_gabungan_tabel_6_7_dan_6_10.csv").open(encoding="utf-8"))}

    (OUT / "gambar_6_6_waktu_komputasi_diam_bergerak.svg").write_text(
        grouped_bar_svg(
            "Gambar 6.6 Perbandingan Waktu Inferensi dan Latensi Pemrosesan Ketiga Model",
            "Rata-rata gabungan 3 × 60 detik per model pada kondisi robot diam dan bergerak (Tabel 6.7)",
            ["Inferensi (Diam)", "Latensi (Diam)", "Inferensi (Bergerak)", "Latensi (Bergerak)"],
            [
                (m, col, [
                    float(pooled[("Diam", m)]["inference_mean_ms"]),
                    float(pooled[("Diam", m)]["latency_mean_ms"]),
                    float(pooled[("Bergerak", m)]["inference_mean_ms"]),
                    float(pooled[("Bergerak", m)]["latency_mean_ms"]),
                ])
                for m, col in models_3
            ],
            "Waktu (ms)", 70, 10, decimals=2,
            footer="Sumber: experiments/06_op3_diam_dan_bergerak/rekap_gabungan_tabel_6_7_dan_6_10.csv.",
            width=820,
        ),
        encoding="utf-8",
    )

    (OUT / "gambar_6_7_fps_diam_bergerak.svg").write_text(
        grouped_bar_svg(
            "Gambar 6.7 Perbandingan FPS Efektif Ketiga Model pada ROBOTIS OP3",
            "Kondisi robot diam dan bergerak (3 × 60 detik per model; batas laju kamera 30 FPS) — Tabel 6.7",
            ["Kondisi Robot Diam", "Kondisi Robot Bergerak"],
            [(m, col, [float(pooled[("Diam", m)]["effective_fps"]), float(pooled[("Bergerak", m)]["effective_fps"])]) for m, col in models_3],
            "FPS Efektif", 35, 5, decimals=2,
            footer="Sumber: experiments/06_op3_diam_dan_bergerak/rekap_gabungan_tabel_6_7_dan_6_10.csv.",
        ),
        encoding="utf-8",
    )

    (OUT / "gambar_6_8_cpu_sistem_diam_bergerak.svg").write_text(
        grouped_bar_svg(
            "Gambar 6.8 Perbandingan Penggunaan CPU Sistem pada ROBOTIS OP3",
            "Utilisasi gabungan CPU sistem Intel Core i5-1240P (%) pada kondisi diam dan bergerak — Tabel 6.10",
            ["Kondisi Robot Diam", "Kondisi Robot Bergerak"],
            [(m, col, [float(pooled[("Diam", m)]["system_cpu_mean"]), float(pooled[("Bergerak", m)]["system_cpu_mean"])]) for m, col in models_3],
            "CPU Sistem (%)", 65, 10, decimals=2,
            footer="QAT INT8 OpenVINO menghemat beban CPU sistem sebesar 80,86% (diam) dan 82,03% (bergerak) dibanding FP32 OpenVINO.",
        ),
        encoding="utf-8",
    )

    (OUT / "gambar_6_9_cpu_proses_diam_bergerak.svg").write_text(
        grouped_bar_svg(
            "Gambar 6.9 Perbandingan Penggunaan CPU Proses Detektor pada ROBOTIS OP3",
            "Utilisasi CPU proses detektor (% terhadap 1 core logis; 16 thread total) — Tabel 6.10",
            ["Kondisi Robot Diam", "Kondisi Robot Bergerak"],
            [(m, col, [float(pooled[("Diam", m)]["process_cpu_mean"]), float(pooled[("Bergerak", m)]["process_cpu_mean"])]) for m, col in models_3],
            "CPU Proses Detektor (%)", 950, 150, decimals=2,
            footer="QAT INT8 OpenVINO hanya memakai ~1,52–1,53 core logis vs ~8,17–8,37 core logis pada FP32 OpenVINO.",
        ),
        encoding="utf-8",
    )

    (OUT / "gambar_6_10_rss_detektor_diam_bergerak.svg").write_text(
        grouped_bar_svg(
            "Gambar 6.10 Perbandingan Penggunaan Memori Fisik (RSS) Proses Detektor",
            "Resident Set Size (MB desimal) proses detektor pada kondisi robot diam dan bergerak — Tabel 6.10",
            ["Kondisi Robot Diam", "Kondisi Robot Bergerak"],
            [(m, col, [float(pooled[("Diam", m)]["rss_mean_mb"]), float(pooled[("Bergerak", m)]["rss_mean_mb"])]) for m, col in models_3],
            "RSS Proses Detektor (MB)", 450, 75, decimals=2,
            footer="QAT INT8 OpenVINO mencatat RSS terendah: 266,71 MB (diam) dan 266,09 MB (bergerak).",
        ),
        encoding="utf-8",
    )

    # Write docs/figures/README.md
    readme = [
        "# Galeri Grafik Hasil Penelitian (`SKRIPSI Final.docx`)",
        "",
        "Seluruh grafik di direktori ini dibuat langsung dari data pengukuran CSV/JSON yang tersimpan di [`experiments/`](../../experiments/) dan [`artifacts/`](../../artifacts/) melalui skrip [`scripts/reporting/generate_sidang_svg_figures.py`](../../scripts/reporting/generate_sidang_svg_figures.py).",
        "",
        "| Gambar di Skripsi | Berkas Grafik | Sumber Data |",
        "| --- | --- | --- |",
        "| **Gambar 3.4** Proporsi TRAIN, VAL, dan TEST | [`gambar_3_4_proporsi_dataset.svg`](gambar_3_4_proporsi_dataset.svg) | [`data/dataset/data.yaml`](../../data/dataset/data.yaml) |",
        "| **Gambar 5.20** Kurva Pelatihan & Validasi FP32 | [`gambar_5_20_kurva_pelatihan_fp32.svg`](gambar_5_20_kurva_pelatihan_fp32.svg) | [`experiments/01_pelatihan_fp32/results.csv`](../../experiments/01_pelatihan_fp32/results.csv) |",
        "| **Gambar 5.21** Perkembangan Kandidat Model QAT | [`gambar_5_21_kandidat_qat.svg`](gambar_5_21_kandidat_qat.svg) | [`artifacts/checkpoints/qat/selection_manifest.json`](../../artifacts/checkpoints/qat/selection_manifest.json) |",
        "| **Gambar 6.1** Kinerja YOLO11n Sebelum & Sesudah QAT | [`gambar_6_1_kinerja_sebelum_sesudah_qat.svg`](gambar_6_1_kinerja_sebelum_sesudah_qat.svg) | [`experiments/03_evaluasi_test_pytorch/comparison.csv`](../../experiments/03_evaluasi_test_pytorch/comparison.csv) |",
        "| **Gambar 6.2** Perbandingan AP50 per Kelas | [`gambar_6_2_ap50_per_kelas.svg`](gambar_6_2_ap50_per_kelas.svg) | [`experiments/03_evaluasi_test_pytorch/comparison.csv`](../../experiments/03_evaluasi_test_pytorch/comparison.csv) |",
        "| **Gambar 6.3** Perbandingan AP50–95 per Kelas | [`gambar_6_3_ap50_95_per_kelas.svg`](gambar_6_3_ap50_95_per_kelas.svg) | [`experiments/03_evaluasi_test_pytorch/comparison.csv`](../../experiments/03_evaluasi_test_pytorch/comparison.csv) |",
        "| **Gambar 6.4** Boxplot Waktu Sintetis Tanpa ROS 2 | [`gambar_6_4_boxplot_waktu_sintetis.svg`](gambar_6_4_boxplot_waktu_sintetis.svg) | [`experiments/05_op3_tanpa_ros2/`](../../experiments/05_op3_tanpa_ros2/) |",
        "| **Gambar 6.5** FPS Efektif Tanpa ROS 2 | [`gambar_6_5_fps_tanpa_ros2.svg`](gambar_6_5_fps_tanpa_ros2.svg) | [`experiments/05_op3_tanpa_ros2/comparison_three_models.csv`](../../experiments/05_op3_tanpa_ros2/comparison_three_models.csv) |",
        "| **Gambar 6.6** Waktu Inferensi & Latensi (Diam vs Bergerak) | [`gambar_6_6_waktu_komputasi_diam_bergerak.svg`](gambar_6_6_waktu_komputasi_diam_bergerak.svg) | [`experiments/06_op3_diam_dan_bergerak/rekap_gabungan_tabel_6_7_dan_6_10.csv`](../../experiments/06_op3_diam_dan_bergerak/rekap_gabungan_tabel_6_7_dan_6_10.csv) |",
        "| **Gambar 6.7** FPS Efektif Ketiga Model (Diam vs Bergerak) | [`gambar_6_7_fps_diam_bergerak.svg`](gambar_6_7_fps_diam_bergerak.svg) | [`experiments/06_op3_diam_dan_bergerak/rekap_gabungan_tabel_6_7_dan_6_10.csv`](../../experiments/06_op3_diam_dan_bergerak/rekap_gabungan_tabel_6_7_dan_6_10.csv) |",
        "| **Gambar 6.8** Penggunaan CPU Sistem | [`gambar_6_8_cpu_sistem_diam_bergerak.svg`](gambar_6_8_cpu_sistem_diam_bergerak.svg) | [`experiments/06_op3_diam_dan_bergerak/rekap_gabungan_tabel_6_7_dan_6_10.csv`](../../experiments/06_op3_diam_dan_bergerak/rekap_gabungan_tabel_6_7_dan_6_10.csv) |",
        "| **Gambar 6.9** Penggunaan CPU Proses Detektor | [`gambar_6_9_cpu_proses_diam_bergerak.svg`](gambar_6_9_cpu_proses_diam_bergerak.svg) | [`experiments/06_op3_diam_dan_bergerak/rekap_gabungan_tabel_6_7_dan_6_10.csv`](../../experiments/06_op3_diam_dan_bergerak/rekap_gabungan_tabel_6_7_dan_6_10.csv) |",
        "| **Gambar 6.10** Penggunaan RSS Proses Detektor | [`gambar_6_10_rss_detektor_diam_bergerak.svg`](gambar_6_10_rss_detektor_diam_bergerak.svg) | [`experiments/06_op3_diam_dan_bergerak/rekap_gabungan_tabel_6_7_dan_6_10.csv`](../../experiments/06_op3_diam_dan_bergerak/rekap_gabungan_tabel_6_7_dan_6_10.csv) |",
        "",
        "## Pratinjau Grafik Utama",
        "",
        "![Gambar 6.1](gambar_6_1_kinerja_sebelum_sesudah_qat.svg)",
        "",
        "![Gambar 6.4](gambar_6_4_boxplot_waktu_sintetis.svg)",
        "",
        "![Gambar 6.6](gambar_6_6_waktu_komputasi_diam_bergerak.svg)",
        "",
        "![Gambar 6.7](gambar_6_7_fps_diam_bergerak.svg)",
        "",
        "![Gambar 6.8](gambar_6_8_cpu_sistem_diam_bergerak.svg)",
        "",
        "![Gambar 6.9](gambar_6_9_cpu_proses_diam_bergerak.svg)",
        "",
        "![Gambar 6.10](gambar_6_10_rss_detektor_diam_bergerak.svg)",
        "",
    ]
    (OUT / "README.md").write_text("\n".join(readme), encoding="utf-8")
    print(f"Generated {len(list(OUT.glob('*.svg')))} SVG figures in {OUT}")


if __name__ == "__main__":
    main()
