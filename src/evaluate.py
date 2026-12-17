"""Model evaluation script for YOLOv8n missing-keycap detector.

Evaluates `models/best.pt` on `val` and independent `test` splits, computes Precision,
Recall, F1, mAP50, mAP50-95, confusion matrix counts (TP/FP/FN), confidence threshold
sweep, and inference latency, and saves plots + JSON/Markdown reports.
"""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any

import cv2
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from src.utils import detect_hardware, load_config, parse_yolo_label, resolve_path, setup_logging

LOGGER = setup_logging("evaluate")
IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


def _box_iou_matrix(boxes_a: np.ndarray, boxes_b: np.ndarray) -> np.ndarray:
    """Compute pairwise IoU between two arrays of `[x1, y1, x2, y2]` boxes."""
    if len(boxes_a) == 0 or len(boxes_b) == 0:
        return np.zeros((len(boxes_a), len(boxes_b)), dtype=float)
    xa1 = np.maximum(boxes_a[:, None, 0], boxes_b[None, :, 0])
    ya1 = np.maximum(boxes_a[:, None, 1], boxes_b[None, :, 1])
    xa2 = np.minimum(boxes_a[:, None, 2], boxes_b[None, :, 2])
    ya2 = np.minimum(boxes_a[:, None, 3], boxes_b[None, :, 3])

    inter = np.maximum(0.0, xa2 - xa1) * np.maximum(0.0, ya2 - ya1)
    area_a = np.maximum(0.0, boxes_a[:, 2] - boxes_a[:, 0]) * np.maximum(0.0, boxes_a[:, 3] - boxes_a[:, 1])
    area_b = np.maximum(0.0, boxes_b[:, 2] - boxes_b[:, 0]) * np.maximum(0.0, boxes_b[:, 3] - boxes_b[:, 1])
    union = area_a[:, None] + area_b[None, :] - inter
    return np.where(union > 0, inter / union, 0.0)


def _compute_f1(precision: float, recall: float) -> float:
    if precision + recall == 0:
        return 0.0
    return 2.0 * precision * recall / (precision + recall)


def evaluate_split_ultralytics(
    model: Any,
    data_yaml: Path,
    split: str,
    device: str,
    workers: int,
    eval_dir: Path,
    imgsz: int = 640,
    conf: float = 0.25,
    iou: float = 0.50,
) -> dict[str, Any]:
    """Run Ultralytics `.val()` on a named split (`val` or `test`)."""
    metrics = model.val(
        data=str(data_yaml),
        split=split,
        imgsz=imgsz,
        conf=conf,
        iou=iou,
        device=device,
        workers=workers,
        project=str(eval_dir),
        name=f"yolo_{split}",
        exist_ok=True,
        plots=True,
        verbose=False,
    )

    precision = float(metrics.box.mp)
    recall = float(metrics.box.mr)
    map50 = float(metrics.box.map50)
    map50_95 = float(metrics.box.map)
    f1 = _compute_f1(precision, recall)

    cm_matrix = metrics.confusion_matrix.matrix.tolist() if hasattr(metrics, "confusion_matrix") else []
    return {
        "split": split,
        "conf": conf,
        "iou": iou,
        "precision": round(precision, 4),
        "recall": round(recall, 4),
        "f1_score": round(f1, 4),
        "map50": round(map50, 4),
        "map50_95": round(map50_95, 4),
        "confusion_matrix": cm_matrix,
        "plots_dir": str(eval_dir / f"yolo_{split}"),
    }


def evaluate_threshold_sweep_and_latency(
    model: Any,
    split_dir: Path,
    conf_thresholds: list[float],
    iou_match_threshold: float,
    device: str,
    imgsz: int = 640,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Measure per-image latency and TP/FP/FN across confidence thresholds on a split."""
    images_dir = split_dir / "images"
    labels_dir = split_dir / "labels"
    image_paths = sorted(p for p in images_dir.iterdir() if p.is_file() and p.suffix.lower() in IMAGE_EXTENSIONS)

    min_conf = min(conf_thresholds)
    latencies_ms: list[float] = []
    cached_predictions: list[tuple[np.ndarray, np.ndarray, np.ndarray]] = []

    # Warm-up run for accurate GPU timing
    if image_paths:
        model.predict(source=str(image_paths[0]), imgsz=imgsz, conf=min_conf, device=device, verbose=False)

    for img_path in image_paths:
        img = cv2.imread(str(img_path))
        h, w = img.shape[:2]

        lbl_path = labels_dir / f"{img_path.stem}.txt"
        gt_boxes_list: list[list[float]] = []
        if lbl_path.exists():
            valid_boxes, _ = parse_yolo_label(lbl_path)
            for _, xc, yc, bw, bh in valid_boxes:
                gt_boxes_list.append(
                    [(xc - bw / 2) * w, (yc - bh / 2) * h, (xc + bw / 2) * w, (yc + bh / 2) * h]
                )
        gt_arr = np.asarray(gt_boxes_list, dtype=float) if gt_boxes_list else np.zeros((0, 4), dtype=float)

        t0 = time.perf_counter()
        preds = model.predict(source=str(img_path), imgsz=imgsz, conf=min_conf, iou=0.45, device=device, verbose=False)
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        latencies_ms.append(elapsed_ms)

        boxes_obj = preds[0].boxes
        if boxes_obj is not None and len(boxes_obj) > 0:
            pred_xyxy = boxes_obj.xyxy.cpu().numpy()
            pred_conf = boxes_obj.conf.cpu().numpy()
        else:
            pred_xyxy = np.zeros((0, 4), dtype=float)
            pred_conf = np.zeros((0,), dtype=float)

        cached_predictions.append((gt_arr, pred_xyxy, pred_conf))

    sweep_results: list[dict[str, Any]] = []
    for thr in sorted(conf_thresholds):
        tp = 0
        fp = 0
        fn = 0
        for gt_arr, pred_xyxy, pred_conf in cached_predictions:
            keep = pred_conf >= thr
            sel_boxes = pred_xyxy[keep]
            sel_confs = pred_conf[keep]

            if len(gt_arr) == 0:
                fp += len(sel_boxes)
                continue
            if len(sel_boxes) == 0:
                fn += len(gt_arr)
                continue

            order = np.argsort(-sel_confs)
            sel_boxes = sel_boxes[order]
            iou_mat = _box_iou_matrix(sel_boxes, gt_arr)
            matched_gt: set[int] = set()
            for pred_idx in range(len(sel_boxes)):
                best_gt = int(np.argmax(iou_mat[pred_idx]))
                if iou_mat[pred_idx, best_gt] >= iou_match_threshold and best_gt not in matched_gt:
                    matched_gt.add(best_gt)
                    tp += 1
                else:
                    fp += 1
            fn += len(gt_arr) - len(matched_gt)

        prec = tp / (tp + fp) if (tp + fp) > 0 else 0.0
        rec = tp / (tp + fn) if (tp + fn) > 0 else 0.0
        f1 = _compute_f1(prec, rec)
        sweep_results.append(
            {
                "conf_threshold": thr,
                "tp": tp,
                "fp": fp,
                "fn": fn,
                "precision": round(prec, 4),
                "recall": round(rec, 4),
                "f1_score": round(f1, 4),
            }
        )

    lat_arr = np.asarray(latencies_ms, dtype=float) if latencies_ms else np.array([0.0])
    mean_ms = float(lat_arr.mean())
    latency_stats = {
        "num_images": len(image_paths),
        "mean_ms": round(mean_ms, 2),
        "median_ms": round(float(np.median(lat_arr)), 2),
        "p95_ms": round(float(np.percentile(lat_arr, 95)), 2),
        "fps": round(1000.0 / mean_ms, 2) if mean_ms > 0 else 0.0,
    }
    return sweep_results, latency_stats


def save_threshold_sweep_plot(sweep: list[dict[str, Any]], out_path: Path) -> None:
    """Plot Precision, Recall, and F1 vs confidence threshold."""
    if not sweep:
        return
    confs = [row["conf_threshold"] for row in sweep]
    precs = [row["precision"] for row in sweep]
    recs = [row["recall"] for row in sweep]
    f1s = [row["f1_score"] for row in sweep]

    fig, ax = plt.subplots(figsize=(8, 5))
    ax.plot(confs, precs, marker="o", label="Precision")
    ax.plot(confs, recs, marker="s", label="Recall")
    ax.plot(confs, f1s, marker="^", label="F1 Score")
    ax.set_title("Test Split Performance vs. Confidence Threshold")
    ax.set_xlabel("Confidence Threshold")
    ax.set_ylabel("Score")
    ax.set_ylim(0.0, 1.05)
    ax.grid(True, alpha=0.3)
    ax.legend()
    plt.tight_layout()
    plt.savefig(out_path, dpi=140)
    plt.close(fig)


def build_eval_markdown(report: dict[str, Any]) -> str:
    """Generate a concise Markdown evaluation report with explicit limitations."""
    val_m = report["val_metrics"]
    test_m = report["test_metrics"]
    lat = report["latency_test_split"]
    lines = [
        "# Model Evaluation Report — YOLOv8n (`missing-key`)",
        "",
        f"- **Weights evaluated:** `{report['weights_path']}`",
        f"- **Device:** `{report['hardware']['device']}` ({report['hardware'].get('gpu_name') or 'CPU'})",
        "",
        "## 1. Validation & Independent Test Split Metrics",
        "| Split | Precision | Recall | F1 Score | mAP50 | mAP50-95 |",
        "|---|---:|---:|---:|---:|---:|",
        f"| Validation (`val`) | {val_m['precision']:.4f} | {val_m['recall']:.4f} | {val_m['f1_score']:.4f} | {val_m['map50']:.4f} | {val_m['map50_95']:.4f} |",
        f"| Holdout Test (`test`) | {test_m['precision']:.4f} | {test_m['recall']:.4f} | {test_m['f1_score']:.4f} | {test_m['map50']:.4f} | {test_m['map50_95']:.4f} |",
        "",
        "## 2. Test Split Confidence-Threshold Sweep (Recall Priority)",
        "| Conf Threshold | TP | FP | FN | Precision | Recall | F1 Score |",
        "|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for row in report["test_threshold_sweep"]:
        lines.append(
            f"| {row['conf_threshold']:.2f} | {row['tp']} | {row['fp']} | {row['fn']} | "
            f"{row['precision']:.4f} | {row['recall']:.4f} | {row['f1_score']:.4f} |"
        )

    lines.extend(
        [
            "",
            "## 3. Inference Speed (Test Split)",
            f"- **Images benchmarked:** {lat['num_images']}",
            f"- **Mean latency:** {lat['mean_ms']} ms/image ({lat['fps']} FPS)",
            f"- **P95 latency:** {lat['p95_ms']} ms/image",
            "",
            "## 4. Scope & Limitations",
            "- These metrics reflect performance on the holdout `test` split derived from the Roboflow `keyboard-anomaly` dataset (single mechanical keyboard model, no defect-free negative images).",
            "- Do not interpret these validation/test metrics as real-world manufacturing accuracy across diverse keyboard models, layouts, or factory lighting conditions.",
        ]
    )
    return "\n".join(lines) + "\n"


def run_evaluation(config_path: str | Path | None = None) -> dict[str, Any]:
    """Evaluate `models/best.pt` on cleaned validation and holdout test splits."""
    from ultralytics import YOLO

    cfg = load_config(config_path)
    weights_path = resolve_path(cfg["paths"]["best_weights"])
    if not weights_path.exists():
        raise FileNotFoundError(f"Trained weights not found at {weights_path}. Run `python -m src.train` first.")

    processed_dir = resolve_path(cfg["paths"]["processed_dataset_dir"])
    data_yaml = processed_dir / "data.yaml"
    if not data_yaml.exists():
        raise FileNotFoundError(f"Cleaned dataset YAML not found at {data_yaml}.")

    metrics_dir = resolve_path(cfg["paths"]["metrics_dir"])
    eval_dir = metrics_dir / "eval"
    eval_dir.mkdir(parents=True, exist_ok=True)

    eval_cfg = cfg["evaluation"]
    default_conf = float(eval_cfg.get("default_conf", 0.25))
    iou_thr = float(eval_cfg.get("iou_threshold", 0.50))
    conf_sweep = [float(x) for x in eval_cfg.get("conf_thresholds", [0.15, 0.25, 0.35, 0.50])]
    imgsz = int(cfg["training"].get("imgsz", 640))

    hw = detect_hardware()
    model = YOLO(str(weights_path))

    LOGGER.info("Evaluating on validation split...")
    val_metrics = evaluate_split_ultralytics(
        model, data_yaml, "val", hw["device"], hw["workers"], eval_dir, imgsz, default_conf, iou_thr
    )

    LOGGER.info("Evaluating on independent holdout test split...")
    test_metrics = evaluate_split_ultralytics(
        model, data_yaml, "test", hw["device"], hw["workers"], eval_dir, imgsz, default_conf, iou_thr
    )

    LOGGER.info("Running threshold sweep and latency benchmark on test split...")
    sweep, latency = evaluate_threshold_sweep_and_latency(
        model, processed_dir / "test", conf_sweep, iou_thr, hw["device"], imgsz
    )
    sweep_plot = eval_dir / "threshold_sweep.png"
    save_threshold_sweep_plot(sweep, sweep_plot)

    report = {
        "weights_path": str(weights_path),
        "dataset_yaml": str(data_yaml),
        "hardware": hw,
        "val_metrics": val_metrics,
        "test_metrics": test_metrics,
        "test_threshold_sweep": sweep,
        "latency_test_split": latency,
        "threshold_sweep_plot": str(sweep_plot),
    }

    json_out = metrics_dir / "evaluation_report.json"
    md_out = metrics_dir / "evaluation_report.md"
    json_out.write_text(json.dumps(report, indent=2), encoding="utf-8")
    md_out.write_text(build_eval_markdown(report), encoding="utf-8")

    LOGGER.info("Evaluation report saved to %s and %s", json_out, md_out)
    return report


if __name__ == "__main__":
    run_evaluation()
