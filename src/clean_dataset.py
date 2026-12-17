"""Clean the raw dataset and create a leakage-free train/valid/test split.

Reads `data/raw/keyboard-anomaly/` without altering it, validates all images and YOLO
annotations, logs any flagged/invalid items without silent relabelling, remaps valid
annotations to a single `missing-key` class (ID 0), and splits by source image prefix
to prevent augmentation leakage across splits.
"""

from __future__ import annotations

import json
import random
import shutil
from collections import defaultdict
from pathlib import Path
from typing import Any

import cv2
import yaml

from src.utils import (
    extract_source_prefix,
    load_config,
    parse_yolo_label,
    resolve_path,
    setup_logging,
)

IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
LOGGER = setup_logging("clean_dataset")


def group_split_prefixes(
    prefixes: list[str],
    train_ratio: float = 0.70,
    valid_ratio: float = 0.15,
    test_ratio: float = 0.15,
    seed: int = 42,
) -> dict[str, set[str]]:
    """Deterministically split source prefixes into train, valid, and test groups."""
    total_ratio = train_ratio + valid_ratio + test_ratio
    if abs(total_ratio - 1.0) > 1e-6:
        raise ValueError(f"Split ratios must sum to 1.0, got {total_ratio}")

    ordered = sorted(set(prefixes))
    rng = random.Random(seed)
    rng.shuffle(ordered)

    n = len(ordered)
    n_train = int(round(n * train_ratio))
    n_valid = int(round(n * valid_ratio))
    if n >= 3:
        n_train = max(1, min(n - 2, n_train))
        n_valid = max(1, min(n - n_train - 1, n_valid))

    train_set = set(ordered[:n_train])
    valid_set = set(ordered[n_train : n_train + n_valid])
    test_set = set(ordered[n_train + n_valid :])

    return {"train": train_set, "valid": valid_set, "test": test_set}


def clean_and_split_dataset(config_path: str | Path | None = None) -> dict[str, Any]:
    """Build a cleaned single-class YOLOv8 dataset in `data/processed/`."""
    cfg = load_config(config_path)
    raw_dir = resolve_path(cfg["paths"]["raw_dataset_dir"])
    processed_dir = resolve_path(cfg["paths"]["processed_dataset_dir"])
    samples_dir = resolve_path(cfg["paths"]["samples_dir"])
    reports_dir = resolve_path(cfg["paths"]["reports_dir"])
    reports_dir.mkdir(parents=True, exist_ok=True)
    samples_dir.mkdir(parents=True, exist_ok=True)

    if not raw_dir.exists():
        raise FileNotFoundError(f"Raw dataset directory not found: {raw_dir}")

    ds_cfg = cfg["dataset"]
    bbox_cfg = ds_cfg["bbox_validation"]
    target_cls_id = int(ds_cfg.get("target_class_id", 0))
    target_cls_name = str(ds_cfg.get("target_class_name", "missing-key"))
    seed = int(ds_cfg.get("seed", 42))
    ratios = ds_cfg["split_ratios"]

    # Pool all valid items across raw splits without modifying raw_dir
    pooled_items: list[dict[str, Any]] = []
    flagged_items: list[dict[str, Any]] = []
    raw_splits = [d for d in sorted(raw_dir.iterdir()) if d.is_dir() and (d / "images").exists()]

    for split_dir in raw_splits:
        images_dir = split_dir / "images"
        labels_dir = split_dir / "labels"
        for img_path in sorted(images_dir.iterdir()):
            if not img_path.is_file() or img_path.suffix.lower() not in IMAGE_EXTENSIONS:
                continue

            img = cv2.imread(str(img_path), cv2.IMREAD_COLOR)
            if img is None:
                flagged_items.append(
                    {
                        "source_split": split_dir.name,
                        "image": img_path.name,
                        "reason": "corrupt_or_unreadable_image",
                    }
                )
                continue

            lbl_path = labels_dir / f"{img_path.stem}.txt"
            if not lbl_path.exists():
                flagged_items.append(
                    {
                        "source_split": split_dir.name,
                        "image": img_path.name,
                        "reason": "missing_label_file",
                    }
                )
                continue

            valid_boxes, invalid_lines = parse_yolo_label(
                lbl_path,
                min_norm_area=float(bbox_cfg.get("min_norm_area", 0.0005)),
                max_norm_area=float(bbox_cfg.get("max_norm_area", 0.50)),
                min_dim=float(bbox_cfg.get("min_dim", 0.005)),
            )
            if invalid_lines:
                flagged_items.append(
                    {
                        "source_split": split_dir.name,
                        "image": img_path.name,
                        "label": lbl_path.name,
                        "reason": "invalid_bbox_lines",
                        "details": invalid_lines,
                    }
                )
                if not valid_boxes:
                    continue

            if not valid_boxes:
                flagged_items.append(
                    {
                        "source_split": split_dir.name,
                        "image": img_path.name,
                        "label": lbl_path.name,
                        "reason": "empty_label_file",
                    }
                )
                continue

            remapped_boxes = [(target_cls_id, xc, yc, bw, bh) for _, xc, yc, bw, bh in valid_boxes]
            pooled_items.append(
                {
                    "source_split": split_dir.name,
                    "prefix": extract_source_prefix(img_path.name),
                    "image_path": img_path,
                    "boxes": remapped_boxes,
                }
            )

    if not pooled_items:
        raise RuntimeError("No valid annotated samples found to build cleaned dataset.")

    prefix_groups = group_split_prefixes(
        [item["prefix"] for item in pooled_items],
        train_ratio=float(ratios["train"]),
        valid_ratio=float(ratios["valid"]),
        test_ratio=float(ratios["test"]),
        seed=seed,
    )

    # Assert zero leakage across splits
    assert not (prefix_groups["train"] & prefix_groups["valid"]), "Prefix leakage: train/valid"
    assert not (prefix_groups["train"] & prefix_groups["test"]), "Prefix leakage: train/test"
    assert not (prefix_groups["valid"] & prefix_groups["test"]), "Prefix leakage: valid/test"

    # Rebuild processed directory cleanly
    if processed_dir.exists():
        shutil.rmtree(processed_dir)

    split_counts: dict[str, dict[str, int]] = defaultdict(lambda: {"images": 0, "boxes": 0, "prefixes": 0})
    for split_name in ("train", "valid", "test"):
        (processed_dir / split_name / "images").mkdir(parents=True, exist_ok=True)
        (processed_dir / split_name / "labels").mkdir(parents=True, exist_ok=True)
        split_counts[split_name]["prefixes"] = len(prefix_groups[split_name])

    test_copied_images: list[Path] = []
    for item in pooled_items:
        prefix = item["prefix"]
        if prefix in prefix_groups["train"]:
            target_split = "train"
        elif prefix in prefix_groups["valid"]:
            target_split = "valid"
        else:
            target_split = "test"

        img_src: Path = item["image_path"]
        img_dst = processed_dir / target_split / "images" / img_src.name
        lbl_dst = processed_dir / target_split / "labels" / f"{img_src.stem}.txt"

        shutil.copy2(img_src, img_dst)
        label_lines = [
            f"{cid} {xc:.8f} {yc:.8f} {bw:.8f} {bh:.8f}"
            for cid, xc, yc, bw, bh in item["boxes"]
        ]
        lbl_dst.write_text("\n".join(label_lines) + "\n", encoding="utf-8")

        split_counts[target_split]["images"] += 1
        split_counts[target_split]["boxes"] += len(item["boxes"])
        if target_split == "test":
            test_copied_images.append(img_dst)

    # Preserve Roboflow attribution and write clean data.yaml
    raw_yaml_path = raw_dir / "data.yaml"
    raw_yaml = yaml.safe_load(raw_yaml_path.read_text(encoding="utf-8")) if raw_yaml_path.exists() else {}
    roboflow_meta = raw_yaml.get("roboflow", {})

    clean_yaml = {
        "path": str(processed_dir),
        "train": "train/images",
        "val": "valid/images",
        "test": "test/images",
        "nc": 1,
        "names": {target_cls_id: target_cls_name},
        "roboflow": roboflow_meta,
    }
    (processed_dir / "data.yaml").write_text(
        yaml.safe_dump(clean_yaml, sort_keys=False), encoding="utf-8"
    )

    for doc_name in ("README.dataset.txt", "README.roboflow.txt"):
        doc_src = raw_dir / doc_name
        if doc_src.exists():
            shutil.copy2(doc_src, processed_dir / doc_name)

    # Copy up to 6 independent test samples into data/samples/ for quick UI inspection
    for existing in samples_dir.glob("*.*"):
        if existing.name != ".gitkeep":
            existing.unlink()
    for sample_src in sorted(test_copied_images)[:6]:
        shutil.copy2(sample_src, samples_dir / sample_src.name)

    flagged_path = reports_dir / "flagged_annotations.json"
    flagged_path.write_text(json.dumps(flagged_items, indent=2), encoding="utf-8")

    cleaning_report = {
        "raw_dataset_dir": str(raw_dir),
        "processed_dataset_dir": str(processed_dir),
        "seed": seed,
        "target_class": {target_cls_id: target_cls_name},
        "total_valid_images": len(pooled_items),
        "flagged_count": len(flagged_items),
        "splits": dict(split_counts),
        "prefix_overlap_verified_zero": True,
        "sample_images_copied": min(6, len(test_copied_images)),
    }
    report_path = reports_dir / "cleaning_report.json"
    report_path.write_text(json.dumps(cleaning_report, indent=2), encoding="utf-8")

    LOGGER.info("Cleaned dataset created at %s", processed_dir)
    LOGGER.info("Split summary: %s", dict(split_counts))
    LOGGER.info("Flagged items: %d (saved to %s)", len(flagged_items), flagged_path)
    return cleaning_report


if __name__ == "__main__":
    clean_and_split_dataset()
