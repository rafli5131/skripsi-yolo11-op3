"""Audit fixed FP32/QAT artifacts before deployment on ROBOTIS OP3."""

from __future__ import annotations

import sys as _bootstrap_sys
from pathlib import Path as _BootstrapPath
_bootstrap_sys.path.insert(0, str(_BootstrapPath(__file__).resolve().parents[1]))

import json
import subprocess
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from _shared.op3_model_audit import (
    EXPECTED_CLASSES,
    lfs_pointer,
    ptq_validation_gate,
    qat_validation_gate,
    read_json,
)


ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "experiments/06_op3_diam_dan_bergerak/model_inventory.json"


def git_commit() -> str | None:
    result = subprocess.run(
        ["git", "rev-parse", "HEAD"], cwd=ROOT, text=True, capture_output=True, check=False
    )
    return result.stdout.strip() if result.returncode == 0 else None


def inspect_blob(relative_path: str, cache_path: Path | None = None) -> dict[str, Any]:
    path = ROOT / relative_path
    record: dict[str, Any] = {"repository_path": relative_path, "exists": path.is_file()}
    pointer = lfs_pointer(path) if path.is_file() else None
    if pointer:
        record.update({"size_bytes": pointer["size_bytes"], "storage": "Git LFS"})
    elif path.is_file():
        record.update({"size_bytes": path.stat().st_size, "storage": "Git blob"})
    if cache_path:
        local = cache_path.resolve()
        cached = {"path": str(local), "exists": local.is_file()}
        if local.is_file():
            cached.update({"size_bytes": local.stat().st_size})
        record["runtime_copy"] = cached
    return record


def main() -> int:
    fp32_manifest = read_json(ROOT / "artifacts/checkpoints/fp32/manifest.json") or {}
    fp32_checkpoint_pointer = lfs_pointer(ROOT / "artifacts/checkpoints/fp32/best.pt")
    qat_manifest = read_json(ROOT / "artifacts/checkpoints/qat/manifest.json") or {}
    qat_gate = qat_validation_gate(ROOT)
    ptq_gate = ptq_validation_gate(ROOT)
    export_manifest = read_json(ROOT / "artifacts/openvino/export_manifest.json") or {}
    ptq_manifest = read_json(ROOT / "archive/ptq_comparator/experiments_ptq/manifest.json") or {}
    ptq_comparison = read_json(ROOT / "archive/ptq_comparator/experiments_ptq/comparison.json") or {}
    final_test = read_json(ROOT / "experiments/03_evaluasi_test_pytorch/comparison.json") or {}

    fp32_xml_cache = ROOT / ".cache/hardware_models/fp32/model.xml"
    fp32_bin_cache = ROOT / ".cache/hardware_models/fp32/model.bin"
    fp32_native_cache = ROOT / ".cache/hardware_models/fp32_pytorch/best.pt"
    fp32_native = inspect_blob("artifacts/checkpoints/fp32/best.pt", fp32_native_cache)
    fp32_xml = inspect_blob("artifacts/openvino/fp32/model.xml", fp32_xml_cache)
    fp32_bin = inspect_blob("artifacts/openvino/fp32/model.bin", fp32_bin_cache)
    canonical_ptq_xml = inspect_blob("archive/ptq_comparator/artifacts_openvino_ptq_int8/model.xml")
    canonical_ptq_bin = inspect_blob("archive/ptq_comparator/artifacts_openvino_ptq_int8/model.bin")
    canonical_qat_xml = inspect_blob("artifacts/openvino/qat_int8/model.xml")
    canonical_qat_bin = inspect_blob("artifacts/openvino/qat_int8/model.bin")
    ptq_fp32 = ptq_manifest.get("PTQ artifact")
    fp32_export_valid = bool(
        isinstance(ptq_fp32, dict)
        and ptq_comparison.get("models", {}).get("FP32 OpenVINO", {}).get("status") == "VALID"
        and fp32_manifest.get("status") in {"completed", "passed"}
        and fp32_xml.get("exists") is True
        and fp32_bin.get("exists") is True
        and fp32_xml.get("runtime_copy", {}).get("exists") is True
        and fp32_bin.get("runtime_copy", {}).get("exists") is True
    )
    fp32_native_valid = bool(
        fp32_manifest.get("status") in {"completed", "passed"}
        and fp32_manifest.get("class_mapping") == EXPECTED_CLASSES
        and fp32_native.get("exists") is True
        and fp32_native.get("runtime_copy", {}).get("exists") is True
    )

    fp32_test = read_json(ROOT / "experiments/03_evaluasi_test_pytorch/fp32_test_metrics.json") or {}
    qat_test = read_json(ROOT / "experiments/03_evaluasi_test_pytorch/qat_test_metrics.json") or {}
    accuracy = {
        "source": "experiments/03_evaluasi_test_pytorch/{fp32_test_metrics,qat_test_metrics}.json",
        "split": "test",
        "test_images": fp32_test.get("test_images"),
        "test_annotations": fp32_test.get("test_annotations"),
        "fp32": fp32_test.get("overall", {}),
        "qat_native_pytorch": qat_test.get("overall", {}),
        "note": "Dataset metrics only; not derived from live camera observations.",
    }
    def payload_status(xml_record: dict[str, Any], bin_record: dict[str, Any]) -> str:
        if not xml_record.get("exists") or not bin_record.get("exists"):
            return "blocked: XML/BIN file is missing"
        if xml_record.get("storage") == "Git LFS" or bin_record.get("storage") == "Git LFS":
            return "blocked: Git LFS payload is not materialized in this working tree"
        return "materialized; ready for runtime sanity test"

    qat_payload_status = payload_status(canonical_qat_xml, canonical_qat_bin)
    inventory = {
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "git_commit": git_commit(),
        "deployment_policy": {
            "model_label_source": "user-confirmed trained/uploaded models; folder names determine deployment labels",
            "artifact_identity_verification": "not performed; SHA256 checks disabled by user request",
            "hardware": "NUC12 is the actual test host; no NUC11 requirement blocks deployment",
        },
        "runtime_sanity": read_json(ROOT / "experiments/06_op3_diam_dan_bergerak/openvino_sanity.json"),
        "expected_class_mapping": EXPECTED_CLASSES,
        "fp32_baseline": {
            "name": "YOLO11n FP32 OpenVINO IR",
            "format": "OpenVINO IR XML + BIN",
            "checkpoint": {
                "path": "artifacts/checkpoints/fp32/best.pt",
                "size_bytes": fp32_checkpoint_pointer.get("size_bytes") if fp32_checkpoint_pointer else None,
                "manifest_status": fp32_manifest.get("status"),
                "source": fp32_manifest.get("checkpoint_source"),
                "class_mapping": fp32_manifest.get("class_mapping"),
            },
            "quantization_method": "none (FP32)",
            "openvino_xml": fp32_xml,
            "openvino_bin": fp32_bin,
            "validity": "valid" if fp32_export_valid else "unknown",
            "validity_evidence": [
                "FP32 checkpoint manifest status completed",
                "PTQ comparison manifest labels FP32 OpenVINO VALID",
                "FP32 OpenVINO XML/BIN artifacts are present",
                "runtime XML/BIN copies are present",
            ],
        },
        "fp32_native_pytorch": {
            "name": "YOLO11n FP32 native PyTorch (no OpenVINO)",
            "format": "PyTorch checkpoint",
            "checkpoint": fp32_native,
            "quantization_method": "none (FP32)",
            "class_mapping": fp32_manifest.get("class_mapping"),
            "validity": "valid" if fp32_native_valid else "unknown",
            "validity_evidence": [
                "FP32 checkpoint manifest status completed",
                "class mapping matches expected three classes",
                "runtime PyTorch checkpoint copy is present",
            ],
        },
        "true_qat_checkpoint": {
            "name": "YOLO11n true NNCF QAT best checkpoint",
            "format": "PyTorch checkpoint",
            "path": "artifacts/checkpoints/qat/qat_best.pt",
            "size_bytes": (lfs_pointer(ROOT / "artifacts/checkpoints/qat/qat_best.pt") or {}).get("size_bytes"),
            "provenance_status": "confirmed by checkpoint manifest"
            if qat_gate.get("true_nncf_qat_provenance")
            else "unknown",
            "method": qat_manifest.get("QAT API"),
            "manifest_status": qat_manifest.get("status"),
            "quantizer_count": qat_manifest.get("quantizer count after reload"),
            "class_mapping": qat_manifest.get("class mapping"),
            "selection_manifest_present": bool(qat_gate.get("selection_manifest")),
        },
        "qat_openvino_int8": {
            "name": "YOLO11n QAT INT8 OpenVINO",
            "format": "OpenVINO IR XML + BIN",
            "xml": inspect_blob("artifacts/openvino/qat_int8/model.xml"),
            "bin": inspect_blob("artifacts/openvino/qat_int8/model.bin"),
            "quantization_method": "QAT as declared by user; training method is described in repository manifests",
            "validity": (
                "manifest export accepted; deployment payload unresolved"
                if qat_gate["accepted"] and qat_payload_status.startswith("blocked")
                else "user-supplied QAT; manifest evidence accepted; identity not checked" if qat_gate["accepted"] else "manifest evidence incomplete"
            ),
            "deployment_status": qat_payload_status,
            "gate": qat_gate,
        },
        "canonical_openvino_artifacts": {
            "fp32": {
                "xml": fp32_xml,
                "bin": fp32_bin,
                "deployment_status": payload_status(fp32_xml, fp32_bin),
            },
            "ptq_int8": {
                "xml": canonical_ptq_xml,
                "bin": canonical_ptq_bin,
                "deployment_status": payload_status(canonical_ptq_xml, canonical_ptq_bin),
                "provenance_note": "Canonical branch path; audit separately from the existing experiments/ptq comparator.",
            },
            "qat_int8": {
                "xml": canonical_qat_xml,
                "bin": canonical_qat_bin,
                "deployment_status": qat_payload_status,
                "manifest_export_status": qat_gate["status"],
            },
        },
        "ptq_openvino_int8": {
            "name": "YOLO11n existing calibrated PTQ INT8 OpenVINO comparator",
            "format": "OpenVINO IR XML + BIN",
            "xml": inspect_blob("archive/ptq_comparator/experiments_ptq/backend_models/ptq_openvino_model/model.xml"),
            "bin": inspect_blob("archive/ptq_comparator/experiments_ptq/backend_models/ptq_openvino_model/model.bin"),
            "quantization_method": ptq_manifest.get("PTQ API"),
            "validity": "valid comparator" if ptq_gate["accepted"] else "blocked",
            "gate": ptq_gate,
            "accuracy_metrics": "existing VAL diagnostic/comparator only; not held-out TEST metrics",
        },
        "dataset_accuracy": accuracy,
        "current_branch_deployment_status": {
            "git_commit": git_commit(),
            "canonical_openvino_root": "artifacts/openvino",
            "fp32": payload_status(fp32_xml, fp32_bin),
            "ptq_int8": payload_status(canonical_ptq_xml, canonical_ptq_bin),
            "qat_int8": qat_payload_status,
            "qat_export_manifest_status": qat_gate["status"],
            "qat_hardware_benchmark": "camera functional run recorded with visualization enabled; model label supplied by user",
        },
        "ptq_comparison_status": ptq_comparison.get("models", {}).get("PTQ INT8", {}).get("status"),
        "warnings": [
            "Model labels follow user-confirmed artifact folder names; payload identity is not independently verified.",
            "Canonical OpenVINO paths under artifacts/openvino are recorded separately from experiment comparator copies.",
            "A passed export manifest does not mean a Git LFS pointer is a loadable model in the current working tree.",
            "PTQ metrics are not relabeled or used as QAT results.",
            "Dataset P/R/F1/mAP metrics are not derived from camera observations.",
        ],
    }
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(inventory, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(f"Wrote {OUT.relative_to(ROOT)}")
    print(f"FP32 OpenVINO: {inventory['fp32_baseline']['validity']}")
    print(f"FP32 native PyTorch: {inventory['fp32_native_pytorch']['validity']}")
    print(f"PTQ OpenVINO: {ptq_gate['status']}")
    print(f"QAT OpenVINO: {qat_gate['status']}")
    if not qat_gate["accepted"]:
        print("BLOCKED: no validated QAT OpenVINO artifact")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
