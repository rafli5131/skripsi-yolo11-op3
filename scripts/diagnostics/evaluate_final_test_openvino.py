"""Evaluate all four frozen models (FP32 PyTorch, QAT PyTorch, FP32 OpenVINO,
QAT INT8 OpenVINO) on the canonical held-out TEST split (592 images, 734
annotations) with an IDENTICAL evaluation configuration.

Why `batch=1, rect=False`?
Both OpenVINO IR models were exported with static input shape `[1, 3, 640, 640]`
(`dynamic=False`), matching `detector.py` on ROBOTIS OP3. Setting `batch=1` and
`rect=False` guarantees that PyTorch and OpenVINO receive the exact same
`[1, 3, 640, 640]` letterboxed tensors, NMS IoU threshold (`0.7`), and
confidence threshold (`conf=None` -> `0.001`).
"""

from __future__ import annotations

import sys as _bootstrap_sys
from pathlib import Path as _BootstrapPath

_bootstrap_sys.path.insert(0, str(_BootstrapPath(__file__).resolve().parents[1]))

import copy
import csv
import hashlib
import json
import platform
import shutil
import subprocess
import sys
import tempfile
from datetime import datetime, timezone
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import nncf
import openvino as ov
import torch
import ultralytics
import yaml
from nncf import NNCFConfig
from nncf.torch import create_compressed_model, load_state
from ultralytics import YOLO
from ultralytics.cfg import DEFAULT_CFG, get_cfg
from ultralytics.data.build import build_dataloader
from ultralytics.data.dataset import YOLODataset
from ultralytics.models.yolo.detect.val import DetectionValidator

from _shared.nncf_reference_quant import configure_nncf_reference_quantization
from _shared.op3_model_audit import qat_validation_gate
from diagnostics.probe_qat_compatibility import (
    attach_ultralytics_training_args,
    restore_ultralytics_trainer_trainability,
)
from diagnostics.smoke_train_qat import install_quantizer_counter, quantizers, quantizers_enabled


ROOT = Path(__file__).resolve().parents[2]
RAW_DATASET_ROOT = ROOT / "data/raw/advance_vision_human"
OUTPUT_DIR = ROOT / "experiments/03b_evaluasi_test_openvino_identik"
CLASSES = {0: "ball", 1: "gawang", 2: "robot"}
EXPECTED_TEST_IMAGES = 592
EXPECTED_TEST_ANNOTATIONS = 734
EXPECTED_QUANTIZERS = 184

IDENTICAL_CONFIG = {
    "task": "detect",
    "mode": "val",
    "split": "test",
    "imgsz": 640,
    "batch": 1,
    "workers": 0,
    "device": "cpu",
    "cache": False,
    "fraction": 1.0,
    "augment": False,
    "amp": False,
    "conf": None,
    "iou": 0.7,
    "rect": False,
    "plots": False,
    "save_json": False,
    "save_txt": False,
    "verbose": False,
}
METRICS = ("precision", "recall", "F1", "mAP50", "mAP50-95")


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def harmonic_f1(precision: float, recall: float) -> float:
    total = precision + recall
    return 0.0 if total == 0 else 2.0 * precision * recall / total


def verify_test_split() -> tuple[Path, Path, Path, int]:
    train_dir = (RAW_DATASET_ROOT / "train" / "images").resolve()
    val_dir = (RAW_DATASET_ROOT / "valid" / "images").resolve()
    test_dir = (RAW_DATASET_ROOT / "test" / "images").resolve()
    labels_dir = test_dir.parent / "labels"
    if not test_dir.is_dir() or not labels_dir.is_dir():
        raise RuntimeError(f"Held-out TEST split not found at {test_dir}")
    exts = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
    images = sorted(p for p in test_dir.iterdir() if p.is_file() and p.suffix.lower() in exts)
    annotations = 0
    for img in images:
        lbl = labels_dir / f"{img.stem}.txt"
        if lbl.is_file():
            annotations += sum(bool(line.strip()) for line in lbl.read_text(encoding="utf-8").splitlines())
    if len(images) != EXPECTED_TEST_IMAGES or annotations != EXPECTED_TEST_ANNOTATIONS:
        raise RuntimeError(
            f"TEST population mismatch: got {len(images)} images, {annotations} annotations; "
            f"expected {EXPECTED_TEST_IMAGES} images, {EXPECTED_TEST_ANNOTATIONS} annotations."
        )
    return train_dir, val_dir, test_dir, annotations


class ReadOnlyTestYOLODataset(YOLODataset):
    """Redirect Ultralytics label-cache writes outside the held-out TEST directory."""

    def __init__(self, *args: Any, external_cache_path: Path, **kwargs: Any) -> None:
        self.external_cache_path = external_cache_path
        super().__init__(*args, **kwargs)

    def _load_or_scan_cache(self, cache_path: Path, cache_hash: str):
        del cache_path
        self.external_cache_path.parent.mkdir(parents=True, exist_ok=True)
        return super()._load_or_scan_cache(self.external_cache_path, cache_hash)


def extract_from_box_metrics(box_metrics: Any) -> tuple[dict[str, float], dict[str, dict[str, float]]]:
    values = [float(v) for v in box_metrics.mean_results()]
    p, r, m50, m5095 = values[:4]
    overall = {
        "precision": p,
        "recall": r,
        "F1": harmonic_f1(p, r),
        "mAP50": m50,
        "mAP50-95": m5095,
    }
    per_class = {name: {m: 0.0 for m in METRICS} for name in CLASSES.values()}
    for idx, raw_cid in enumerate(box_metrics.ap_class_index):
        cid = int(raw_cid)
        cp, cr, cm50, cm5095 = (float(v) for v in box_metrics.class_result(idx)[:4])
        per_class[CLASSES[cid]] = {
            "precision": cp,
            "recall": cr,
            "F1": harmonic_f1(cp, cr),
            "mAP50": cm50,
            "mAP50-95": cm5095,
        }
    return overall, per_class


def evaluate_pytorch_module(
    label: str,
    model: torch.nn.Module,
    data_dict: dict[str, Any],
    temp_dir: Path,
    quantizer_items: list[Any] | None = None,
) -> dict[str, Any]:
    device = torch.device("cpu")
    args = get_cfg(DEFAULT_CFG, IDENTICAL_CONFIG)
    model.to(device).float().eval()
    stride = max(int(model.stride.max()), 32)
    dataset = ReadOnlyTestYOLODataset(
        img_path=data_dict["test"],
        imgsz=args.imgsz,
        batch_size=args.batch,
        augment=False,
        hyp=copy.copy(args),
        rect=args.rect,
        cache=False,
        single_cls=False,
        stride=stride,
        pad=0.5,
        prefix="test: ",
        task="detect",
        classes=None,
        data=data_dict,
        fraction=1.0,
        external_cache_path=temp_dir / "test_labels.cache",
    )
    loader = build_dataloader(
        dataset,
        batch=args.batch,
        workers=args.workers,
        shuffle=False,
        rank=-1,
        drop_last=False,
        device=device,
    )
    validator = DetectionValidator(loader, save_dir=temp_dir / f"run_{label}", args=copy.copy(args))
    zero = torch.zeros((), device=device)
    ctx = SimpleNamespace(
        device=device,
        data=data_dict,
        amp=False,
        ema=SimpleNamespace(ema=model),
        model=model,
        args=args,
        loss_items={"box_loss": zero, "cls_loss": zero, "dfl_loss": zero},
        world_size=1,
        label_loss_items=lambda loss_items, prefix="train": {
            f"{prefix}/{k}": round(float(v), 5) for k, v in loss_items.items()
        },
        stopper=SimpleNamespace(possible_stop=False),
        epoch=0,
        epochs=1,
    )
    calls: dict[int, int] = {}
    hooks: list[Any] = []
    if quantizer_items is not None:
        calls, hooks = install_quantizer_counter(quantizer_items)
    try:
        validator(ctx)
    finally:
        for h in hooks:
            h.remove()
    overall, per_class = extract_from_box_metrics(validator.metrics)
    fake_calls = sum(calls.values()) if quantizer_items is not None else None
    if quantizer_items is not None and (fake_calls is None or fake_calls < 1):
        raise RuntimeError("QAT fake quantizers did not fire during TEST evaluation!")
    return {
        "label": label,
        "overall": overall,
        "per_class": per_class,
        "fake_quant_calls": fake_calls,
        "resolved_conf": float(validator.args.conf),
        "resolved_iou": float(validator.args.iou),
        "resolved_rect": bool(validator.args.rect),
        "resolved_batch": int(validator.args.batch),
        "resolved_imgsz": int(validator.args.imgsz),
    }


def evaluate_openvino_ir(
    slug: str,
    label: str,
    source_xml: Path,
    eval_yaml: Path,
    temp_dir: Path,
) -> dict[str, Any]:
    staged = temp_dir / f"{slug}_openvino_model"
    staged.mkdir(parents=True, exist_ok=True)
    for src in (source_xml, source_xml.with_suffix(".bin")):
        shutil.copy2(src, staged / src.name)
    # Provide metadata.yaml so Ultralytics AutoBackend resolves names & imgsz cleanly
    (staged / "metadata.yaml").write_text(
        yaml.safe_dump(
            {
                "task": "detect",
                "stride": 32,
                "names": CLASSES,
                "imgsz": [640, 640],
                "batch": 1,
            },
            sort_keys=False,
        ),
        encoding="utf-8",
    )
    yolo_ov = YOLO(str(staged), task="detect", verbose=False)
    metrics = yolo_ov.val(
        data=str(eval_yaml),
        split="test",
        imgsz=640,
        batch=1,
        workers=0,
        device="cpu",
        cache=False,
        fraction=1.0,
        augment=False,
        amp=False,
        conf=None,
        iou=0.7,
        rect=False,
        plots=False,
        save_json=False,
        save_txt=False,
        project=str(temp_dir / "ov_runs"),
        name=slug,
        exist_ok=True,
        verbose=False,
    )
    overall, per_class = extract_from_box_metrics(metrics)
    return {
        "label": label,
        "overall": overall,
        "per_class": per_class,
        "fake_quant_calls": None,
        "resolved_conf": 0.001,
        "resolved_iou": 0.7,
        "resolved_rect": False,
        "resolved_batch": 1,
        "resolved_imgsz": 640,
        "artifacts": [
            {
                "path": str(p.relative_to(ROOT)).replace("\\", "/"),
                "size_bytes": p.stat().st_size,
                "sha256": sha256_file(p),
            }
            for p in (source_xml, source_xml.with_suffix(".bin"))
        ],
    }


def patch_nncf_cpu_reference() -> dict[str, Any]:
    from _shared.nncf_reference_quant import PureTorchQuantizedFunctions, _assert_supported_nncf, _numerical_self_check
    from nncf.torch.quantization import extensions as nncf_extensions

    _assert_supported_nncf()
    _numerical_self_check()
    cpu_ns = getattr(nncf_extensions, "QuantizedFunctionsCPU")
    object.__setattr__(cpu_ns, "_loaded_namespace", PureTorchQuantizedFunctions)
    if torch.cuda.is_available():
        cuda_ns = getattr(nncf_extensions, "QuantizedFunctionsCUDA")
        object.__setattr__(cuda_ns, "_loaded_namespace", PureTorchQuantizedFunctions)
    return {"backend": "pure-pytorch-nncf-reference-cpu", "nncf_version": str(nncf.__version__)}


def load_qat_cpu(qat_path: Path, fp32_path: Path) -> tuple[torch.nn.Module, list[Any], dict[str, Any]]:
    backend_report = patch_nncf_cpu_reference()
    saved = torch.load(qat_path, map_location="cpu", weights_only=False)
    fp32_model = YOLO(str(fp32_path)).model
    attach_ultralytics_training_args(fp32_model, ROOT)
    restore_ultralytics_trainer_trainability(fp32_model)
    _, qat_model = create_compressed_model(
        fp32_model,
        NNCFConfig.from_dict(saved["nncf_config"]),
        compression_state=saved["compression_state"],
        dump_graphs=False,
    )
    qat_model.to(torch.device("cpu"))
    load_state(qat_model, saved["model_state_dict"], is_resume=True)
    items = quantizers(qat_model)
    if len(items) != EXPECTED_QUANTIZERS or not quantizers_enabled(items):
        raise RuntimeError(f"Unexpected QAT quantizer state: count={len(items)}, enabled={quantizers_enabled(items)}")
    return qat_model, items, backend_report


def main() -> int:
    qat_gate = qat_validation_gate(ROOT)
    if not qat_gate["accepted"]:
        raise RuntimeError(f"QAT provenance gate failed: {qat_gate['reasons']}")

    train_dir, val_dir, test_dir, annotations = verify_test_split()
    fp32_pt_path = ROOT / "artifacts/checkpoints/fp32/best.pt"
    qat_pt_path = ROOT / "artifacts/checkpoints/qat/qat_best.pt"
    fp32_ov_xml = ROOT / "artifacts/openvino/fp32/model.xml"
    qat_ov_xml = ROOT / "artifacts/openvino/qat_int8/model.xml"

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    data_dict = {
        "path": str(RAW_DATASET_ROOT),
        "train": str(train_dir),
        "val": str(val_dir),
        "test": str(test_dir),
        "names": CLASSES,
        "nc": len(CLASSES),
        "channels": 3,
    }

    results: dict[str, dict[str, Any]] = {}
    with tempfile.TemporaryDirectory(prefix="test_identik_") as tmp_str:
        tmp = Path(tmp_str)
        # Note: redirect label cache writes into temp directory by copying test labels/symlinking?
        # Wait: YOLO.val() writes `test/labels.cache` next to `test/labels` if writable; clean it up afterward if created!
        cache_file = test_dir.parent / "labels.cache"
        had_cache = cache_file.exists()

        eval_yaml = tmp / "test_data.yaml"
        eval_yaml.write_text(
            yaml.safe_dump(
                {
                    "path": str(RAW_DATASET_ROOT),
                    "train": str(train_dir),
                    "val": str(val_dir),
                    "test": str(test_dir),
                    "names": CLASSES,
                    "nc": len(CLASSES),
                    "task": "detect",
                },
                sort_keys=False,
            ),
            encoding="utf-8",
        )

        try:
            print("[1/4] Evaluating FP32 PyTorch (baseline) on 592 TEST images (batch=1, rect=False)...", flush=True)
            fp32_module = YOLO(str(fp32_pt_path)).model
            attach_ultralytics_training_args(fp32_module, ROOT)
            results["fp32_pytorch"] = evaluate_pytorch_module("FP32 PyTorch", fp32_module, data_dict, tmp)
            del fp32_module

            print("[2/4] Evaluating QAT PyTorch (NNCF fake-quant) on 592 TEST images (batch=1, rect=False)...", flush=True)
            qat_module, q_items, backend_report = load_qat_cpu(qat_pt_path, fp32_pt_path)
            results["qat_pytorch"] = evaluate_pytorch_module("QAT PyTorch", qat_module, data_dict, tmp, q_items)
            results["qat_pytorch"]["nncf_backend"] = backend_report
            del qat_module

            print("[3/4] Evaluating FP32 OpenVINO on 592 TEST images (batch=1, rect=False)...", flush=True)
            results["fp32_openvino"] = evaluate_openvino_ir("fp32_ov", "FP32 OpenVINO", fp32_ov_xml, eval_yaml, tmp)

            print("[4/4] Evaluating QAT INT8 OpenVINO on 592 TEST images (batch=1, rect=False)...", flush=True)
            results["qat_int8_openvino"] = evaluate_openvino_ir(
                "qat_int8_ov", "QAT INT8 OpenVINO", qat_ov_xml, eval_yaml, tmp
            )
        finally:
            if not had_cache and cache_file.exists():
                cache_file.unlink()

    try:
        git_rev = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip()
    except Exception:
        git_rev = "unknown"

    baseline = results["fp32_pytorch"]["overall"]
    order = ("fp32_pytorch", "qat_pytorch", "fp32_openvino", "qat_int8_openvino")
    payload = {
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "split": "test",
        "test_images": EXPECTED_TEST_IMAGES,
        "test_annotations": annotations,
        "identical_configuration": {
            "split": "test",
            "imgsz": 640,
            "batch": 1,
            "rect": False,
            "augment": False,
            "amp": False,
            "conf": 0.001,
            "iou": 0.7,
            "device": "cpu",
        },
        "versions": {
            "python": platform.python_version(),
            "torch": torch.__version__,
            "ultralytics": ultralytics.__version__,
            "openvino": ov.__version__,
            "nncf": nncf.__version__,
            "os": platform.platform(),
        },
        "git_commit_at_evaluation": git_rev,
        "results": results,
        "delta_pp_vs_fp32_pytorch": {
            slug: {m: 100.0 * (results[slug]["overall"][m] - baseline[m]) for m in METRICS}
            for slug in order[1:]
        },
        "delta_pp_qat_ov_vs_fp32_ov": {
            m: 100.0 * (results["qat_int8_openvino"]["overall"][m] - results["fp32_openvino"]["overall"][m])
            for m in METRICS
        },
        "delta_pp_qat_ov_vs_qat_pytorch": {
            m: 100.0 * (results["qat_int8_openvino"]["overall"][m] - results["qat_pytorch"]["overall"][m])
            for m in METRICS
        },
    }

    (OUTPUT_DIR / "test_all_models_identical.json").write_text(
        json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )

    with (OUTPUT_DIR / "test_overall_identical.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.writer(f, lineterminator="\n")
        w.writerow(["metric", *order])
        for m in METRICS:
            w.writerow([m, *(results[s]["overall"][m] for s in order)])

    with (OUTPUT_DIR / "test_per_class_identical.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.writer(f, lineterminator="\n")
        w.writerow(["class", "metric", *order])
        for cname in CLASSES.values():
            for m in METRICS:
                w.writerow([cname, m, *(results[s]["per_class"][cname][m] for s in order)])

    print("\n=== HELD-OUT TEST RESULTS (592 images, 734 annotations, IDENTICAL batch=1, rect=False, 640x640) ===")
    header = f"{'Metric':<12} | {'FP32 PyTorch':>13} | {'FP32 OpenVINO':>13} | {'QAT PyTorch':>13} | {'QAT INT8 OV':>13} | {'QAT OV - FP32 PT':>16}"
    print(header)
    print("-" * len(header))
    for m in METRICS:
        v_fp32_pt = 100 * results["fp32_pytorch"]["overall"][m]
        v_fp32_ov = 100 * results["fp32_openvino"]["overall"][m]
        v_qat_pt = 100 * results["qat_pytorch"]["overall"][m]
        v_qat_ov = 100 * results["qat_int8_openvino"]["overall"][m]
        diff = v_qat_ov - v_fp32_pt
        print(f"{m:<12} | {v_fp32_pt:12.2f}% | {v_fp32_ov:12.2f}% | {v_qat_pt:12.2f}% | {v_qat_ov:12.2f}% | {diff:+13.2f} pp")

    print("\n=== PER-CLASS AP50 & AP50-95 (%) ===")
    for cname in CLASSES.values():
        for m in ("precision", "recall", "F1", "mAP50", "mAP50-95"):
            v1 = 100 * results["fp32_pytorch"]["per_class"][cname][m]
            v2 = 100 * results["fp32_openvino"]["per_class"][cname][m]
            v3 = 100 * results["qat_pytorch"]["per_class"][cname][m]
            v4 = 100 * results["qat_int8_openvino"]["per_class"][cname][m]
            print(f"{cname:<8} {m:<10} | FP32_PT={v1:6.2f} | FP32_OV={v2:6.2f} | QAT_PT={v3:6.2f} | QAT_OV={v4:6.2f} (d_PT={v4-v1:+.2f})")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
