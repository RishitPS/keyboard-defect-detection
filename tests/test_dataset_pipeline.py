"""Tests for dataset parsing, validation, leakage-free grouping, and cleaning."""

from __future__ import annotations

import math
from pathlib import Path

import cv2
import numpy as np

from src.clean_dataset import group_split_prefixes
from src.utils import extract_source_prefix, parse_yolo_label, validate_bbox


def test_extract_source_prefix_roboflow_name():
    name = "PXL_20240225_133625045_jpg.rf.45b3a7f76523c42332e5ee573a46ecfb.jpg"
    assert extract_source_prefix(name) == "PXL_20240225_133625045_jpg"
    assert extract_source_prefix("plain_keyboard_01.png") == "plain_keyboard_01"


def test_validate_bbox_rules():
    assert validate_bbox(0.5, 0.5, 0.08, 0.09) == (True, None)
    assert validate_bbox(1.2, 0.5, 0.08, 0.09)[0] is False
    assert validate_bbox(0.5, 0.5, 0.001, 0.001)[0] is False
    assert validate_bbox(0.5, 0.5, 0.9, 0.9)[0] is False
    assert validate_bbox(math.nan, 0.5, 0.1, 0.1)[0] is False


def test_parse_yolo_label_flags_invalid_lines(tmp_path: Path):
    lbl = tmp_path / "sample.txt"
    lbl.write_text(
        "22 0.2773 0.6906 0.0672 0.0938\n"
        "bad line\n"
        "3 1.5000 0.5000 0.1000 0.1000\n"
        "-1 0.5000 0.5000 0.1000 0.1000\n",
        encoding="utf-8",
    )
    valid, flagged = parse_yolo_label(lbl)
    assert len(valid) == 1
    assert valid[0][0] == 22
    assert len(flagged) == 3


def test_group_split_prefixes_zero_leakage():
    prefixes = [f"img_{i:03d}" for i in range(100)]
    splits = group_split_prefixes(prefixes, 0.70, 0.15, 0.15, seed=42)
    assert len(splits["train"]) == 70
    assert len(splits["valid"]) == 15
    assert len(splits["test"]) == 15
    assert not (splits["train"] & splits["valid"])
    assert not (splits["train"] & splits["test"])
    assert not (splits["valid"] & splits["test"])


def test_clean_and_split_integration(tmp_path: Path):
    # Create a tiny synthetic raw dataset with 3 prefixes x 2 augmentations each
    raw_dir = tmp_path / "raw"
    for split in ("train", "valid"):
        (raw_dir / split / "images").mkdir(parents=True)
        (raw_dir / split / "labels").mkdir(parents=True)

    (raw_dir / "data.yaml").write_text("nc: 2\nnames: ['a', 'b']\n", encoding="utf-8")

    img_arr = np.full((256, 256, 3), 128, dtype=np.uint8)
    for idx, split in [(0, "train"), (1, "train"), (2, "valid")]:
        for aug in ("a", "b"):
            stem = f"kb_{idx:02d}_jpg.rf.{aug}"
            cv2.imwrite(str(raw_dir / split / "images" / f"{stem}.jpg"), img_arr)
            (raw_dir / split / "labels" / f"{stem}.txt").write_text(
                f"{idx} 0.5 0.5 0.1 0.1\n", encoding="utf-8"
            )

    # Also add one corrupt/invalid label sample that must be flagged
    cv2.imwrite(str(raw_dir / "train" / "images" / "bad_01_jpg.rf.a.jpg"), img_arr)
    (raw_dir / "train" / "labels" / "bad_01_jpg.rf.a.txt").write_text(
        "0 2.0 0.5 0.1 0.1\n", encoding="utf-8"
    )

    cfg_path = tmp_path / "config.yaml"
    processed_dir = tmp_path / "processed"
    samples_dir = tmp_path / "samples"
    reports_dir = tmp_path / "reports"
    cfg_path.write_text(
        f"""
paths:
  raw_dataset_dir: "{raw_dir.as_posix()}"
  processed_dataset_dir: "{processed_dir.as_posix()}"
  samples_dir: "{samples_dir.as_posix()}"
  reports_dir: "{reports_dir.as_posix()}"
dataset:
  seed: 42
  split_ratios:
    train: 0.70
    valid: 0.15
    test: 0.15
  target_class_id: 0
  target_class_name: "missing-key"
  bbox_validation:
    min_norm_area: 0.0005
    max_norm_area: 0.50
    min_dim: 0.005
""",
        encoding="utf-8",
    )

    from src.clean_dataset import clean_and_split_dataset

    report = clean_and_split_dataset(config_path=cfg_path)
    assert report["total_valid_images"] == 6
    assert report["flagged_count"] == 1
    assert report["prefix_overlap_verified_zero"] is True

    # Confirm all labels remapped to class 0
    for s in ("train", "valid", "test"):
        for lbl_file in (processed_dir / s / "labels").glob("*.txt"):
            for line in lbl_file.read_text().splitlines():
                assert line.startswith("0 ")
