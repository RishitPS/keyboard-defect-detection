"""Tests for image quality assessment, status classification, and inference pipeline."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from src.predict import (
    BaseInspectionModule,
    DefectDetection,
    InspectionPipeline,
    _nms_boxes,
    compute_wide_tiles,
)
from src.preprocess import assess_image_quality


class _StubDetector(BaseInspectionModule):
    name = "stub_detector"
    supported_defects = ["missing-key"]

    def __init__(self, confirmed=None, borderline=None) -> None:
        self._confirmed = confirmed or []
        self._borderline = borderline or []

    def detect(self, image_rgb, conf_threshold=0.25, review_conf_low=0.15):
        return list(self._confirmed), list(self._borderline)


def _sharp_image() -> np.ndarray:
    rng = np.random.default_rng(42)
    img = rng.integers(60, 200, size=(320, 320, 3), dtype=np.uint8)
    return img


def test_assess_image_quality_sharp_vs_dark_and_blurry():
    sharp = _sharp_image()
    q_ok = assess_image_quality(sharp)
    assert q_ok["ok"] is True

    dark = np.full((320, 320, 3), 10, dtype=np.uint8)
    q_dark = assess_image_quality(dark)
    assert q_dark["ok"] is False
    assert len(q_dark["warnings"]) >= 1

    small = np.full((100, 100, 3), 120, dtype=np.uint8)
    q_small = assess_image_quality(small)
    assert q_small["ok"] is False


def test_pipeline_pass_fail_review_statuses():
    img = _sharp_image()

    # PASS
    p_pass = InspectionPipeline(modules=[_StubDetector()])
    r_pass = p_pass.inspect(img)
    assert r_pass.status == "PASS"
    assert r_pass.defect_count == 0
    assert "does NOT guarantee" in r_pass.disclaimer

    # FAIL
    det = DefectDetection(1, "missing-key", 0.91, [20, 20, 80, 80], 3.5, "stub_detector")
    p_fail = InspectionPipeline(modules=[_StubDetector(confirmed=[det])])
    r_fail = p_fail.inspect(img)
    assert r_fail.status == "FAIL"
    assert r_fail.defect_count == 1
    parsed = json.loads(r_fail.to_json())
    assert parsed["status"] == "FAIL"
    assert "missing-key" in r_fail.to_csv()

    # REVIEW (borderline detection)
    b_det = DefectDetection(1, "missing-key", 0.19, [20, 20, 80, 80], 3.5, "stub_detector")
    p_rev = InspectionPipeline(modules=[_StubDetector(borderline=[b_det])])
    r_rev = p_rev.inspect(img)
    assert r_rev.status == "REVIEW"


def test_wide_tiling_and_nms():
    assert compute_wide_tiles(640, 640) == []
    wide_tiles = compute_wide_tiles(1024, 279, min_aspect_ratio=1.8, overlap=0.25)
    assert len(wide_tiles) >= 3
    assert wide_tiles[0][0] == 0
    assert wide_tiles[-1][2] == 1024

    phone_16x9_tiles = compute_wide_tiles(1024, 575, min_aspect_ratio=1.8, overlap=0.25, min_tile_trigger_dim=750)
    assert len(phone_16x9_tiles) == 8  # 2 center-band halves + 3x2 grid
    assert all(0 <= x1 < x2 <= 1024 and 0 <= y1 < y2 <= 575 for (x1, y1, x2, y2) in phone_16x9_tiles)

    boxes = np.array([[100, 100, 140, 140], [102, 101, 141, 141], [300, 100, 340, 140]], dtype=float)
    scores = np.array([0.85, 0.72, 0.90], dtype=float)
    kept = _nms_boxes(boxes, scores, iou_threshold=0.45)
    assert kept == [2, 0]


def test_real_model_inference_if_weights_exist():
    root = Path(__file__).resolve().parent.parent
    weights = root / "models" / "best.pt"
    samples = sorted((root / "data" / "samples").glob("*.jpg"))
    if not weights.exists() or not samples:
        return  # Skip gracefully before training runs

    pipeline = InspectionPipeline.from_default(weights_path=weights)
    res = pipeline.inspect(samples[0])
    assert res.status in {"PASS", "FAIL", "REVIEW"}
    assert res.annotated_image_rgb is not None
