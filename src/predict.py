"""Modular inference pipeline and YOLOv8 missing-keycap defect detector.

Defines a pluggable `BaseInspectionModule` interface and `InspectionPipeline` so future
detectors (OCR layout check, PatchCore/EfficientAD anomaly detection, geometric alignment)
can be composed alongside the YOLOv8 defect detector.
"""

from __future__ import annotations

import argparse
import csv
import io
import json
import time
from abc import ABC, abstractmethod
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import cv2
import numpy as np

from src.preprocess import assess_image_quality, load_image_rgb
from src.utils import detect_hardware, load_config, resolve_path, setup_logging

LOGGER = setup_logging("predict")

PASS_SCOPE_DISCLAIMER = (
    "PASS indicates no supported visual defects (currently: missing-key) were detected "
    "above the threshold. It does NOT guarantee freedom from electrical, mechanical, "
    "or unsupported visual defects."
)


@dataclass
class DefectDetection:
    """Single detected defect bounding box."""

    defect_id: int
    defect_type: str
    confidence: float
    bbox_xyxy: list[int]
    area_percent: float
    module: str


@dataclass
class InspectionResult:
    """Structured output of an inspection run."""

    status: str  # PASS | FAIL | REVIEW
    status_reason: str
    disclaimer: str
    defect_count: int
    detections: list[DefectDetection] = field(default_factory=list)
    borderline_detections: list[DefectDetection] = field(default_factory=list)
    quality: dict[str, Any] = field(default_factory=dict)
    inference_time_ms: float = 0.0
    conf_threshold: float = 0.25
    review_conf_low: float = 0.15
    model_name: str = "yolov8n"
    supported_defects: list[str] = field(default_factory=lambda: ["missing-key"])
    tiled_inference: bool = False
    tile_count: int = 1
    timestamp_utc: str = field(
        default_factory=lambda: datetime.now(timezone.utc).isoformat(timespec="seconds")
    )
    annotated_image_rgb: np.ndarray | None = field(default=None, repr=False)

    def to_report_dict(self) -> dict[str, Any]:
        """Serialize the inspection result without raw image arrays."""
        return {
            "timestamp_utc": self.timestamp_utc,
            "status": self.status,
            "status_reason": self.status_reason,
            "disclaimer": self.disclaimer,
            "defect_count": self.defect_count,
            "inference_time_ms": self.inference_time_ms,
            "conf_threshold": self.conf_threshold,
            "review_conf_low": self.review_conf_low,
            "model_name": self.model_name,
            "supported_defects": self.supported_defects,
            "tiled_inference": self.tiled_inference,
            "tile_count": self.tile_count,
            "quality": self.quality,
            "detections": [asdict(d) for d in self.detections],
            "borderline_detections": [asdict(d) for d in self.borderline_detections],
        }

    def to_json(self) -> str:
        return json.dumps(self.to_report_dict(), indent=2)

    def to_csv(self) -> str:
        buf = io.StringIO()
        writer = csv.writer(buf)
        writer.writerow(
            ["status", "defect_id", "defect_type", "confidence", "x1", "y1", "x2", "y2", "area_percent", "module"]
        )
        if not self.detections:
            writer.writerow([self.status, "", "", "", "", "", "", "", "", ""])
        else:
            for d in self.detections:
                x1, y1, x2, y2 = d.bbox_xyxy
                writer.writerow(
                    [
                        self.status,
                        d.defect_id,
                        d.defect_type,
                        f"{d.confidence:.4f}",
                        x1,
                        y1,
                        x2,
                        y2,
                        f"{d.area_percent:.2f}",
                        d.module,
                    ]
                )
        return buf.getvalue()


class BaseInspectionModule(ABC):
    """Abstract base class for pluggable visual or functional inspection modules."""

    name: str
    supported_defects: list[str]

    @abstractmethod
    def detect(
        self,
        image_rgb: np.ndarray,
        conf_threshold: float = 0.25,
        review_conf_low: float = 0.15,
    ) -> tuple[list[DefectDetection], list[DefectDetection]]:
        """Return `(confirmed_detections, borderline_detections)` for an RGB image."""


def draw_detections_rgb(
    image_rgb: np.ndarray,
    detections: list[DefectDetection],
    borderline: list[DefectDetection] | None = None,
) -> np.ndarray:
    """Draw clean industrial bounding boxes and confidence labels onto an RGB copy."""
    canvas = image_rgb.copy()
    h, w = canvas.shape[:2]
    thickness = max(2, int(round(min(h, w) / 280)))
    font_scale = max(0.48, min(h, w) / 1100.0)

    def _draw_box(det: DefectDetection, color: tuple[int, int, int], prefix: str = "") -> None:
        x1, y1, x2, y2 = det.bbox_xyxy
        cv2.rectangle(canvas, (x1, y1), (x2, y2), color, thickness)
        label = f"{prefix}{det.defect_type} {det.confidence * 100:.1f}%"
        (tw, th), baseline = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, font_scale, max(1, thickness - 1))
        ty1 = max(0, y1 - th - baseline - 6)
        cv2.rectangle(canvas, (x1, ty1), (min(w - 1, x1 + tw + 8), ty1 + th + baseline + 6), color, -1)
        cv2.putText(
            canvas,
            label,
            (x1 + 4, ty1 + th + 3),
            cv2.FONT_HERSHEY_SIMPLEX,
            font_scale,
            (255, 255, 255),
            max(1, thickness - 1),
            cv2.LINE_AA,
        )

    for det in detections:
        _draw_box(det, (239, 68, 68))  # Red for confirmed defects

    if borderline:
        for det in borderline:
            _draw_box(det, (245, 158, 11), prefix="REVIEW? ")  # Amber for borderline

    return canvas


def compute_wide_tiles(
    width: int,
    height: int,
    min_aspect_ratio: float = 1.8,
    overlap: float = 0.25,
    min_tile_trigger_dim: int = 750,
) -> list[tuple[int, int, int, int]]:
    """Generate overlapping tiles for wide keyboards and standard high-res 16:9/4:3 photos."""
    if width <= 0 or height <= 0:
        return []

    aspect = width / float(height)
    clamped_overlap = min(max(overlap, 0.0), 0.75)

    # Wide tightly-cropped full-size keyboards (e.g., 1024x279, 1600x474)
    if aspect >= min_aspect_ratio:
        tile_w = min(width, max(height, int(round(height * 1.35))))
        if tile_w >= width:
            return []
        stride = max(1, int(round(tile_w * (1.0 - clamped_overlap))))
        tiles: list[tuple[int, int, int, int]] = []
        x1 = 0
        while x1 + tile_w < width:
            tiles.append((x1, 0, x1 + tile_w, height))
            x1 += stride
        tiles.append((max(0, width - tile_w), 0, width, height))
        return tiles

    # Standard 16:9 / 4:3 smartphone or webcam frames (leave small <=640 inputs untiled)
    if max(width, height) < min_tile_trigger_dim:
        return []

    tiles = []
    # Scale 1: 2 overlapping horizontal center-band halves (row context at ~2x zoom)
    y1_band = int(round(0.14 * height))
    y2_band = int(round(0.84 * height))
    tw_half = int(round(width * 0.56))
    if tw_half < width and y2_band > y1_band:
        tiles.append((0, y1_band, tw_half, y2_band))
        tiles.append((width - tw_half, y1_band, width, y2_band))

    # Scale 2: 3x2 overlapping 2D grid (fine switch detail at ~2.5x zoom)
    rows, cols = 2, 3
    tw = min(width, int(round(width / (cols - (cols - 1) * clamped_overlap))))
    th = min(height, int(round(height / (rows - (rows - 1) * clamped_overlap))))
    xs = [int(round(i * (width - tw) / (cols - 1))) for i in range(cols)]
    ys = [int(round(j * (height - th) / (rows - 1))) for j in range(rows)]
    for ty1 in ys:
        for tx1 in xs:
            tiles.append((tx1, ty1, min(width, tx1 + tw), min(height, ty1 + th)))
    return tiles


def _nms_boxes(boxes: np.ndarray, scores: np.ndarray, iou_threshold: float = 0.45) -> list[int]:
    """Class-agnostic greedy NMS returning kept indices sorted by descending score."""
    if len(boxes) == 0:
        return []

    x1 = boxes[:, 0]
    y1 = boxes[:, 1]
    x2 = boxes[:, 2]
    y2 = boxes[:, 3]
    areas = np.maximum(0.0, x2 - x1) * np.maximum(0.0, y2 - y1)
    order = np.argsort(-scores)

    keep: list[int] = []
    while len(order) > 0:
        i = int(order[0])
        keep.append(i)
        if len(order) == 1:
            break
        rest = order[1:]
        xx1 = np.maximum(x1[i], x1[rest])
        yy1 = np.maximum(y1[i], y1[rest])
        xx2 = np.minimum(x2[i], x2[rest])
        yy2 = np.minimum(y2[i], y2[rest])
        inter = np.maximum(0.0, xx2 - xx1) * np.maximum(0.0, yy2 - yy1)
        union = areas[i] + areas[rest] - inter
        iou = np.where(union > 0.0, inter / union, 0.0)
        order = rest[iou <= iou_threshold]
    return keep


class KeyboardDefectDetector(BaseInspectionModule):
    """YOLOv8-based detector for visible keyboard manufacturing defects."""

    name = "yolov8_missing_key"
    supported_defects = ["missing-key"]

    def __init__(
        self,
        weights_path: str | Path | None = None,
        config_path: str | Path | None = None,
        device: str | None = None,
    ) -> None:
        from ultralytics import YOLO

        self.cfg = load_config(config_path)
        self.weights_path = (
            resolve_path(weights_path)
            if weights_path
            else resolve_path(self.cfg["paths"]["best_weights"])
        )
        if not self.weights_path.exists():
            raise FileNotFoundError(
                f"Model weights not found at {self.weights_path}. Train locally or place best.pt in models/."
            )

        hw = detect_hardware()
        self.device = device if device is not None else hw["device"]
        self.imgsz = int(self.cfg["training"].get("imgsz", 960))
        self.iou_threshold = float(self.cfg["inference"].get("iou_threshold", 0.45))
        tiling_cfg = self.cfg["inference"].get("tiling", {})
        self.tiling_enabled = bool(tiling_cfg.get("enabled", True))
        self.min_aspect_ratio = float(tiling_cfg.get("min_aspect_ratio", 1.8))
        self.min_tile_trigger_dim = int(tiling_cfg.get("min_tile_trigger_dim", 750))
        self.tile_overlap = float(tiling_cfg.get("overlap", 0.25))
        self.tile_nms_iou = float(tiling_cfg.get("nms_iou", 0.45))
        self.last_tile_count = 1
        self.model = YOLO(str(self.weights_path))
        self.class_names = self.model.names if hasattr(self.model, "names") else {0: "missing-key"}

    def _predict_single(
        self,
        crop_rgb: np.ndarray,
        low_thr: float,
        offset_x: int = 0,
        offset_y: int = 0,
    ) -> tuple[list[list[float]], list[float], list[int]]:
        preds = self.model.predict(
            source=crop_rgb,
            imgsz=self.imgsz,
            conf=low_thr,
            iou=self.iou_threshold,
            device=self.device,
            verbose=False,
        )
        boxes_obj = preds[0].boxes
        if boxes_obj is None or len(boxes_obj) == 0:
            return [], [], []
        xyxy = boxes_obj.xyxy.cpu().numpy()
        confs = boxes_obj.conf.cpu().numpy()
        clss = boxes_obj.cls.cpu().numpy().astype(int)
        out_boxes = [
            [float(b[0] + offset_x), float(b[1] + offset_y), float(b[2] + offset_x), float(b[3] + offset_y)]
            for b in xyxy
        ]
        return out_boxes, [float(c) for c in confs], [int(c) for c in clss]

    def detect(
        self,
        image_rgb: np.ndarray,
        conf_threshold: float = 0.25,
        review_conf_low: float = 0.15,
    ) -> tuple[list[DefectDetection], list[DefectDetection]]:
        h, w = image_rgb.shape[:2]
        img_area = float(max(1, h * w))
        low_thr = min(conf_threshold, review_conf_low)

        all_boxes, all_confs, all_clss = self._predict_single(image_rgb, low_thr, 0, 0)
        tiles = (
            compute_wide_tiles(
                w, h, self.min_aspect_ratio, self.tile_overlap, self.min_tile_trigger_dim
            )
            if self.tiling_enabled
            else []
        )
        self.last_tile_count = 1 + len(tiles)
        for tx1, ty1, tx2, ty2 in tiles:
            tb, tc, tcl = self._predict_single(image_rgb[ty1:ty2, tx1:tx2], low_thr, tx1, ty1)
            all_boxes.extend(tb)
            all_confs.extend(tc)
            all_clss.extend(tcl)

        confirmed: list[DefectDetection] = []
        borderline: list[DefectDetection] = []

        if not all_boxes:
            return confirmed, borderline

        boxes_arr = np.asarray(all_boxes, dtype=float)
        confs_arr = np.asarray(all_confs, dtype=float)
        clss_arr = np.asarray(all_clss, dtype=int)
        kept = _nms_boxes(boxes_arr, confs_arr, iou_threshold=self.tile_nms_iou)

        det_idx = 1
        for idx in kept:
            conf = float(confs_arr[idx])
            cid = int(clss_arr[idx])
            cname = str(self.class_names.get(cid, "missing-key"))
            x1, y1, x2, y2 = [int(round(v)) for v in boxes_arr[idx]]
            x1, y1 = max(0, x1), max(0, y1)
            x2, y2 = min(w - 1, x2), min(h - 1, y2)
            box_area_pct = round(((max(0, x2 - x1) * max(0, y2 - y1)) / img_area) * 100.0, 2)

            det = DefectDetection(
                defect_id=det_idx,
                defect_type=cname,
                confidence=round(conf, 4),
                bbox_xyxy=[x1, y1, x2, y2],
                area_percent=box_area_pct,
                module=self.name,
            )
            det_idx += 1

            if conf >= conf_threshold:
                confirmed.append(det)
            elif conf >= review_conf_low:
                borderline.append(det)

        return confirmed, borderline


class InspectionPipeline:
    """Orchestrates image quality checks and one or more `BaseInspectionModule` detectors."""

    def __init__(
        self,
        modules: list[BaseInspectionModule],
        config_path: str | Path | None = None,
    ) -> None:
        self.modules = modules
        self.cfg = load_config(config_path)

    @classmethod
    def from_default(
        cls,
        weights_path: str | Path | None = None,
        config_path: str | Path | None = None,
    ) -> "InspectionPipeline":
        detector = KeyboardDefectDetector(weights_path=weights_path, config_path=config_path)
        return cls(modules=[detector], config_path=config_path)

    def inspect(
        self,
        image_source: str | Path | bytes | np.ndarray,
        conf_threshold: float | None = None,
        review_conf_low: float | None = None,
    ) -> InspectionResult:
        """Run quality checks and all registered defect modules on an image."""
        inf_cfg = self.cfg["inference"]
        qual_cfg = inf_cfg["quality"]
        conf_thr = float(conf_threshold if conf_threshold is not None else inf_cfg.get("default_conf", 0.25))
        rev_low = float(review_conf_low if review_conf_low is not None else inf_cfg.get("review_conf_low", 0.15))

        image_rgb = load_image_rgb(image_source)
        quality = assess_image_quality(
            image_rgb,
            min_resolution=int(qual_cfg.get("min_resolution", 224)),
            blur_laplacian_threshold=float(qual_cfg.get("blur_laplacian_threshold", 40.0)),
            min_brightness=float(qual_cfg.get("min_brightness", 35.0)),
            max_brightness=float(qual_cfg.get("max_brightness", 235.0)),
        )

        t0 = time.perf_counter()
        confirmed_all: list[DefectDetection] = []
        borderline_all: list[DefectDetection] = []
        supported: list[str] = []

        for mod in self.modules:
            supported.extend(mod.supported_defects)
            conf_dets, bord_dets = mod.detect(
                image_rgb, conf_threshold=conf_thr, review_conf_low=rev_low
            )
            confirmed_all.extend(conf_dets)
            borderline_all.extend(bord_dets)

        elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 2)
        tile_counts = [getattr(m, "last_tile_count", 1) for m in self.modules]
        max_tiles = max(tile_counts) if tile_counts else 1

        # Re-number defect IDs cleanly
        for i, d in enumerate(confirmed_all, start=1):
            d.defect_id = i
        for i, d in enumerate(borderline_all, start=1):
            d.defect_id = i

        if confirmed_all:
            status = "FAIL"
            status_reason = (
                f"Detected {len(confirmed_all)} defect(s) at confidence >= {conf_thr:.2f}."
            )
        elif not quality["ok"] and borderline_all:
            status = "REVIEW"
            status_reason = (
                f"Image quality warning(s) and {len(borderline_all)} borderline detection(s) "
                f"({rev_low:.2f} <= conf < {conf_thr:.2f})."
            )
        elif not quality["ok"]:
            status = "REVIEW"
            status_reason = "Unsuitable image quality: " + "; ".join(quality["warnings"])
        elif borderline_all:
            status = "REVIEW"
            status_reason = (
                f"{len(borderline_all)} uncertain borderline detection(s) between "
                f"{rev_low:.2f} and {conf_thr:.2f} confidence."
            )
        else:
            status = "PASS"
            status_reason = f"No supported defects detected above {rev_low:.2f} confidence."

        annotated = draw_detections_rgb(image_rgb, confirmed_all, borderline_all)
        return InspectionResult(
            status=status,
            status_reason=status_reason,
            disclaimer=PASS_SCOPE_DISCLAIMER,
            defect_count=len(confirmed_all),
            detections=confirmed_all,
            borderline_detections=borderline_all,
            quality=quality,
            inference_time_ms=elapsed_ms,
            conf_threshold=conf_thr,
            review_conf_low=rev_low,
            model_name=" + ".join(m.name for m in self.modules),
            supported_defects=sorted(set(supported)),
            tiled_inference=max_tiles > 1,
            tile_count=max_tiles,
            annotated_image_rgb=annotated,
        )


def main() -> None:
    parser = argparse.ArgumentParser(description="Run keyboard defect inference on an image.")
    parser.add_argument("--image", required=True, help="Path to input JPG/PNG keyboard image.")
    parser.add_argument("--weights", default=None, help="Optional path to YOLO weights (.pt).")
    parser.add_argument("--conf", type=float, default=None, help="Confidence threshold (0-1).")
    parser.add_argument("--save", action="store_true", help="Save annotated image and JSON report to outputs/predictions/.")
    args = parser.parse_args()

    pipeline = InspectionPipeline.from_default(weights_path=args.weights)
    result = pipeline.inspect(args.image, conf_threshold=args.conf)
    print(result.to_json())

    if args.save:
        cfg = load_config()
        pred_dir = resolve_path(cfg["paths"]["predictions_dir"])
        pred_dir.mkdir(parents=True, exist_ok=True)
        stem = Path(args.image).stem
        out_img = pred_dir / f"{stem}_inspected.png"
        out_json = pred_dir / f"{stem}_report.json"
        if result.annotated_image_rgb is not None:
            cv2.imwrite(str(out_img), cv2.cvtColor(result.annotated_image_rgb, cv2.COLOR_RGB2BGR))
        out_json.write_text(result.to_json(), encoding="utf-8")
        LOGGER.info("Saved prediction image to %s and report to %s", out_img, out_json)


if __name__ == "__main__":
    main()
