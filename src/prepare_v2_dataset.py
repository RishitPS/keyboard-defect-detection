"""Build the V2 hybrid YOLOv8 dataset combining V1 real images, defect-free negatives,
verified AI-generated defective boards, and real-patch Copy-Paste augmentation.

Strict leakage controls:
- Preserves V1's independent `valid` (98 imgs) and `test` (82 imgs) splits untouched
  for apples-to-apples V1 vs V2 comparison.
- Downsamples V1 `train` to 1 image per source prefix (168 images) so the single white
  keyboard does not overwhelm black/RGB/membrane/laptop keyboards.
- Keeps `data/eval_ood/` (user's real Redragon photo) 100% excluded.
- Separates AI defective `train` (7 keyboards) and `valid` (2 unseen keyboards).
"""

from __future__ import annotations

import json
import random
import shutil
from collections import Counter
from pathlib import Path
from typing import Any

import cv2
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import yaml

from src.utils import extract_source_prefix, load_config, parse_yolo_label, resolve_path, setup_logging

LOGGER = setup_logging("prepare_v2_dataset")
IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


def _clip_box_to_crop(
    box: tuple[float, float, float, float],
    crop_x1: int,
    crop_y1: int,
    crop_x2: int,
    crop_y2: int,
    orig_w: int,
    orig_h: int,
) -> tuple[float, float, float, float] | None:
    """Project a normalized box `(xc, yc, w, h)` into a pixel crop, returning None if clipped."""
    xc, yc, bw, bh = box
    bx1 = (xc - bw / 2.0) * orig_w
    by1 = (yc - bh / 2.0) * orig_h
    bx2 = (xc + bw / 2.0) * orig_w
    by2 = (yc + bh / 2.0) * orig_h

    ix1 = max(bx1, float(crop_x1))
    iy1 = max(by1, float(crop_y1))
    ix2 = min(bx2, float(crop_x2))
    iy2 = min(by2, float(crop_y2))

    inter_w = max(0.0, ix2 - ix1)
    inter_h = max(0.0, iy2 - iy1)
    orig_area = max(1e-6, (bx2 - bx1) * (by2 - by1))
    if (inter_w * inter_h) / orig_area < 0.65:
        return None

    cw = float(crop_x2 - crop_x1)
    ch = float(crop_y2 - crop_y1)
    nxc = ((ix1 + ix2) / 2.0 - crop_x1) / cw
    nyc = ((iy1 + iy2) / 2.0 - crop_y1) / ch
    nw = inter_w / cw
    nh = inter_h / ch
    if nw < 0.008 or nh < 0.008:
        return None
    return (nxc, nyc, nw, nh)


def _save_sample(
    out_dir: Path,
    split: str,
    stem: str,
    img_bgr: np.ndarray,
    boxes: list[tuple[float, float, float, float]],
) -> None:
    img_path = out_dir / split / "images" / f"{stem}.jpg"
    lbl_path = out_dir / split / "labels" / f"{stem}.txt"
    cv2.imwrite(str(img_path), img_bgr, [cv2.IMWRITE_JPEG_QUALITY, 95])
    lines = [f"0 {xc:.6f} {yc:.6f} {bw:.6f} {bh:.6f}" for xc, yc, bw, bh in boxes]
    lbl_path.write_text("\n".join(lines) + ("\n" if lines else ""), encoding="utf-8")


def _extract_switch_patches(
    sources: list[tuple[Path, list[tuple[float, float, float, float]], str]],
) -> list[dict[str, Any]]:
    """Extract real and AI exposed-switch crops for Copy-Paste augmentation."""
    patches: list[dict[str, Any]] = []
    for img_path, boxes, kind in sources:
        img = cv2.imread(str(img_path))
        if img is None:
            continue
        h, w = img.shape[:2]
        for xc, yc, bw, bh in boxes:
            pw = int(round(bw * w))
            ph = int(round(bh * h))
            x1 = max(0, int(round((xc - bw / 2.0) * w)))
            y1 = max(0, int(round((yc - bh / 2.0) * h)))
            x2 = min(w, x1 + pw)
            y2 = min(h, y1 + ph)
            crop = img[y1:y2, x1:x2]
            if crop.shape[0] >= 14 and crop.shape[1] >= 14:
                patches.append({"patch": crop, "kind": kind})
    return patches


def _paste_patch_feathered(
    canvas: np.ndarray,
    patch: np.ndarray,
    cx: int,
    cy: int,
    target_w: int,
    target_h: int,
    rng: random.Random,
) -> tuple[int, int, int, int] | None:
    """Blend a switch patch cleanly onto a keyboard canvas with feathered edges."""
    ch, cw = canvas.shape[:2]
    x1 = cx - target_w // 2
    y1 = cy - target_h // 2
    x2 = x1 + target_w
    y2 = y1 + target_h
    if x1 < 4 or y1 < 4 or x2 >= cw - 4 or y2 >= ch - 4:
        return None

    resized = cv2.resize(patch, (target_w, target_h), interpolation=cv2.INTER_AREA)

    # Subtle brightness/contrast jitter to match diverse lighting
    alpha_gain = rng.uniform(0.85, 1.15)
    beta_shift = rng.uniform(-10.0, 10.0)
    resized = np.clip(resized.astype(np.float32) * alpha_gain + beta_shift, 0, 255).astype(np.uint8)

    # Rounded feathered alpha mask
    mask = np.zeros((target_h, target_w), dtype=np.float32)
    margin = max(2, int(min(target_w, target_h) * 0.12))
    cv2.rectangle(
        mask,
        (margin, margin),
        (target_w - margin, target_h - margin),
        1.0,
        -1,
    )
    k = max(3, (min(target_w, target_h) // 6) | 1)
    mask = cv2.GaussianBlur(mask, (k, k), 0)
    mask_3 = mask[..., None]

    roi = canvas[y1:y2, x1:x2].astype(np.float32)
    blended = roi * (1.0 - mask_3) + resized.astype(np.float32) * mask_3
    canvas[y1:y2, x1:x2] = np.clip(blended, 0, 255).astype(np.uint8)
    return (x1, y1, x2, y2)


def _apply_photometric_jitter(img: np.ndarray, rng: random.Random) -> np.ndarray:
    """Apply realistic camera brightness, contrast, and slight warmth shift."""
    gain = rng.uniform(0.82, 1.18)
    bias = rng.uniform(-14.0, 14.0)
    out = np.clip(img.astype(np.float32) * gain + bias, 0, 255).astype(np.uint8)
    if rng.random() < 0.35:
        out = cv2.GaussianBlur(out, (3, 3), rng.uniform(0.3, 0.7))
    return out


def build_v2_dataset(config_path: str | Path | None = None) -> dict[str, Any]:
    """Assemble `data/processed/keyboard-missing-key-v2/` and zip bundle for Colab."""
    cfg = load_config(config_path)
    root = resolve_path(".")
    v1_dir = resolve_path(cfg["paths"]["processed_dataset_dir"])
    v2_dir = v1_dir.parent / "keyboard-missing-key-v2"
    reports_dir = resolve_path(cfg["paths"]["reports_dir"])
    outputs_dir = resolve_path(cfg["paths"]["outputs_dir"])

    rng = random.Random(42)

    if v2_dir.exists():
        shutil.rmtree(v2_dir)
    for split in ("train", "valid", "test"):
        (v2_dir / split / "images").mkdir(parents=True, exist_ok=True)
        (v2_dir / split / "labels").mkdir(parents=True, exist_ok=True)

    counts: dict[str, Counter[str]] = {s: Counter() for s in ("train", "valid", "test")}

    # 1. Preserve V1 valid (98) and test (82) verbatim for apples-to-apples comparison
    for split in ("valid", "test"):
        for img_path in sorted((v1_dir / split / "images").glob("*.*")):
            lbl_path = v1_dir / split / "labels" / f"{img_path.stem}.txt"
            shutil.copy2(img_path, v2_dir / split / "images" / img_path.name)
            shutil.copy2(lbl_path, v2_dir / split / "labels" / lbl_path.name)
            counts[split]["v1_real_white"] += 1

    # 2. Downsample V1 train to 1 representative image per source prefix (168 imgs)
    seen_prefixes: set[str] = set()
    v1_train_sources: list[tuple[Path, list[tuple[float, float, float, float]], str]] = []
    for img_path in sorted((v1_dir / "train" / "images").glob("*.*")):
        prefix = extract_source_prefix(img_path.name)
        if prefix in seen_prefixes:
            continue
        seen_prefixes.add(prefix)
        lbl_path = v1_dir / "train" / "labels" / f"{img_path.stem}.txt"
        shutil.copy2(img_path, v2_dir / "train" / "images" / img_path.name)
        shutil.copy2(lbl_path, v2_dir / "train" / "labels" / lbl_path.name)
        counts["train"]["v1_real_white"] += 1

        valid_boxes, _ = parse_yolo_label(lbl_path)
        v1_train_sources.append((img_path, [(x, y, w, h) for _, x, y, w, h in valid_boxes], "v1_white_switch"))

    # 3. Verified AI-generated defective keyboards (7 train, 2 unseen valid)
    ai_def_dir = root / "data" / "external" / "ai_generated" / "defective"
    ai_lbl_dir = root / "data" / "external" / "ai_generated" / "labels"
    ai_valid_stems = {"ai_def_08_grey_compact_mech", "ai_def_10_black_rgb_angled_bench"}

    ai_train_sources: list[tuple[Path, list[tuple[float, float, float, float]], str]] = []

    for img_path in sorted(ai_def_dir.glob("*.jpg")):
        stem = img_path.stem
        lbl_path = ai_lbl_dir / f"{stem}.txt"
        if not lbl_path.exists():
            continue
        valid_boxes, _ = parse_yolo_label(lbl_path)
        boxes = [(x, y, bw, bh) for _, x, y, bw, bh in valid_boxes]
        img = cv2.imread(str(img_path))
        h, w = img.shape[:2]

        if stem in ai_valid_stems:
            _save_sample(v2_dir, "valid", stem, img, boxes)
            counts["valid"]["ai_defective_full"] += 1
            # Also add right-half / left-half crops to valid to test tiled/cropped inference
            for tag, (cx1, cy1, cx2, cy2) in [
                ("left", (0, int(0.15 * h), int(0.62 * w), int(0.88 * h))),
                ("right", (int(0.38 * w), int(0.15 * h), w, int(0.88 * h))),
            ]:
                c_boxes = [
                    b for b in (_clip_box_to_crop(bx, cx1, cy1, cx2, cy2, w, h) for bx in boxes) if b is not None
                ]
                if c_boxes:
                    _save_sample(v2_dir, "valid", f"{stem}_{tag}", img[cy1:cy2, cx1:cx2], c_boxes)
                    counts["valid"]["ai_defective_crop"] += 1
            continue

        # Train AI defective: save full + augmented crops containing defects
        kind = "ai_rgb" if "rgb" in stem else ("ai_laptop" if "laptop" in stem else "ai_mech_or_membrane")
        ai_train_sources.append((img_path, boxes, kind))
        _save_sample(v2_dir, "train", stem, img, boxes)
        counts["train"]["ai_defective_full"] += 1

        # Add photometric variants + half/wide crops preserving defects
        for v_idx in range(2):
            aug_img = _apply_photometric_jitter(img, rng)
            _save_sample(v2_dir, "train", f"{stem}_aug{v_idx}", aug_img, boxes)
            counts["train"]["ai_defective_aug"] += 1

        crop_specs = [
            ("wide_tight", (int(0.03 * w), int(0.22 * h), int(0.97 * w), int(0.84 * h))),
            ("left", (0, int(0.16 * h), int(0.60 * w), int(0.88 * h))),
            ("right", (int(0.40 * w), int(0.16 * h), w, int(0.88 * h))),
        ]
        for c_name, (cx1, cy1, cx2, cy2) in crop_specs:
            c_boxes = [
                b for b in (_clip_box_to_crop(bx, cx1, cy1, cx2, cy2, w, h) for bx in boxes) if b is not None
            ]
            if c_boxes:
                _save_sample(
                    v2_dir,
                    "train",
                    f"{stem}_{c_name}",
                    _apply_photometric_jitter(img[cy1:cy2, cx1:cx2], rng),
                    c_boxes,
                )
                counts["train"]["ai_defective_crop"] += 1

    # 4. Real & AI intact defect-free negative samples (empty labels)
    intact_bases = [
        {
            "name": "redragon_real",
            "path": root / "data" / "external" / "real_negatives" / "redragon_intact.jpg",
            # Keyboard bounds & key-zones (normalized) for safe Copy-Paste placement
            "zones": [
                (0.06, 0.62, 0.14, 0.72),  # main alphanumeric + F-row
                (0.68, 0.79, 0.16, 0.48),  # nav cluster (Ins/Del/Home/End)
                (0.68, 0.79, 0.60, 0.90),  # arrow cluster (Up/Left/Down/Right)
                (0.82, 0.96, 0.22, 0.88),  # numpad
            ],
            "key_norm_wh": (0.036, 0.105),
        },
        {
            "name": "ai_black_rgb_ok",
            "path": root / "data" / "external" / "ai_generated" / "intact" / "ai_ok_01_black_rgb_full.jpg",
            "zones": [
                (0.11, 0.62, 0.34, 0.68),
                (0.65, 0.75, 0.41, 0.54),
                (0.66, 0.75, 0.61, 0.73),
                (0.77, 0.90, 0.42, 0.72),
            ],
            "key_norm_wh": (0.034, 0.062),
        },
        {
            "name": "ai_white_office_ok",
            "path": root / "data" / "external" / "ai_generated" / "intact" / "ai_ok_06_white_office_membrane.jpg",
            "zones": [
                (0.10, 0.61, 0.35, 0.67),
                (0.65, 0.75, 0.42, 0.54),
                (0.66, 0.75, 0.61, 0.73),
                (0.78, 0.91, 0.42, 0.72),
            ],
            "key_norm_wh": (0.035, 0.062),
        },
    ]

    loaded_bases: list[dict[str, Any]] = []
    for base in intact_bases:
        im = cv2.imread(str(base["path"]))
        if im is None:
            raise FileNotFoundError(f"Missing intact base image: {base['path']}")
        loaded_bases.append({**base, "img": im})

        h, w = im.shape[:2]
        # Full original intact image in train
        _save_sample(v2_dir, "train", f"neg_{base['name']}_full", im, [])
        counts["train"]["negative_intact"] += 1

        # Add varied intact crops + photometric jitter to train (24 per base -> 72)
        for i in range(24):
            mode = i % 4
            if mode == 0:
                crop = im
            elif mode == 1:
                crop = im[:, : int(0.62 * w)]  # left half
            elif mode == 2:
                crop = im[:, int(0.38 * w) :]  # right half (arrows + numpad)
            else:
                x1 = int(rng.uniform(0.0, 0.15) * w)
                x2 = int(rng.uniform(0.85, 1.0) * w)
                y1 = int(rng.uniform(0.0, 0.15) * h)
                y2 = int(rng.uniform(0.85, 1.0) * h)
                crop = im[y1:y2, x1:x2]
            _save_sample(v2_dir, "train", f"neg_{base['name']}_c{i:02d}", _apply_photometric_jitter(crop, rng), [])
            counts["train"]["negative_intact"] += 1

        # Add 4 distinct intact crops to valid (12 total negative valid samples)
        for j, (cx1, cx2) in enumerate([(0.05, 0.55), (0.45, 0.95), (0.15, 0.85), (0.0, 1.0)]):
            crop = im[:, int(cx1 * w) : int(cx2 * w)]
            _save_sample(v2_dir, "valid", f"neg_{base['name']}_v{j:02d}", _apply_photometric_jitter(crop, rng), [])
            counts["valid"]["negative_intact"] += 1

    # 5. Real-Patch Copy-Paste Augmentation (from V1 train + AI train patches ONLY)
    all_patches = _extract_switch_patches(ai_train_sources) * 2 + _extract_switch_patches(v1_train_sources[:50])
    LOGGER.info("Extracted %d switch patch entries for Copy-Paste.", len(all_patches))

    preview_items: list[tuple[np.ndarray, list[tuple[float, float, float, float]], str]] = []
    num_copypaste = 150
    for idx in range(num_copypaste):
        base = loaded_bases[idx % len(loaded_bases)]
        canvas = base["img"].copy()
        h, w = canvas.shape[:2]
        kw, kh = base["key_norm_wh"]

        # Place 1 to 3 missing switches on valid keyboard key zones (biased toward arrows/numpad + letters)
        n_paste = rng.choice([1, 1, 2, 2, 3])
        placed_px: list[tuple[int, int, int, int]] = []

        for _ in range(n_paste):
            # Prefer matching dark/RGB switches on dark boards & white/dark on light boards
            if base["name"] in ("redragon_real", "ai_black_rgb_ok"):
                pool = [p for p in all_patches if p["kind"] != "v1_white_switch"] or all_patches
                if rng.random() < 0.75:
                    pool = [p for p in all_patches if p["kind"] in ("ai_rgb", "ai_mech_or_membrane", "ai_laptop")]
            else:
                pool = all_patches
            patch_entry = rng.choice(pool)
            patch_img = patch_entry["patch"]

            # 45% chance to target arrow/numpad cluster specifically
            if rng.random() < 0.45:
                zone = rng.choice(base["zones"][1:])
            else:
                zone = base["zones"][0]
            zx1, zx2, zy1, zy2 = zone

            for _try in range(8):
                cx = int(rng.uniform(zx1, zx2) * w)
                cy = int(rng.uniform(zy1, zy2) * h)
                tw = max(16, int(kw * w * rng.uniform(0.88, 1.15)))
                th = max(16, int(kh * h * rng.uniform(0.88, 1.15)))

                # Avoid overlapping another pasted switch on the same image
                overlaps = any(
                    not (cx + tw // 2 < px1 or cx - tw // 2 > px2 or cy + th // 2 < py1 or cy - th // 2 > py2)
                    for (px1, py1, px2, py2) in placed_px
                )
                if overlaps:
                    continue
                res_box = _paste_patch_feathered(canvas, patch_img, cx, cy, tw, th, rng)
                if res_box is not None:
                    placed_px.append(res_box)
                    break

        if not placed_px:
            continue

        canvas = _apply_photometric_jitter(canvas, rng)

        # Mix full-wide frames and right/left/center half-crops so tiled inference sees matching scales
        crop_roll = rng.random()
        if crop_roll < 0.45:
            cx1, cy1, cx2, cy2 = 0, 0, w, h
        elif crop_roll < 0.72:
            # Right half (contains arrow cluster + numpad)
            cx1, cy1, cx2, cy2 = int(0.45 * w), 0, w, h
        else:
            # Left/center half
            cx1, cy1, cx2, cy2 = 0, 0, int(0.65 * w), h

        norm_boxes_full = [
            (((x1 + x2) / 2.0) / w, ((y1 + y2) / 2.0) / h, (x2 - x1) / w, (y2 - y1) / h)
            for (x1, y1, x2, y2) in placed_px
        ]
        cropped_boxes = [
            b for b in (_clip_box_to_crop(bx, cx1, cy1, cx2, cy2, w, h) for bx in norm_boxes_full) if b is not None
        ]
        if not cropped_boxes:
            # Fall back to full image if crop missed all pasted boxes
            cx1, cy1, cx2, cy2 = 0, 0, w, h
            cropped_boxes = norm_boxes_full

        out_img = canvas[cy1:cy2, cx1:cx2]
        stem = f"cp_{base['name']}_{idx:03d}"
        _save_sample(v2_dir, "train", stem, out_img, cropped_boxes)
        counts["train"]["copypaste_real_patch"] += 1

        if len(preview_items) < 6 and len(cropped_boxes) >= 1:
            preview_items.append((out_img, cropped_boxes, stem))

    # Save data.yaml with Roboflow attribution preserved
    raw_yaml = yaml.safe_load((resolve_path(cfg["paths"]["raw_dataset_dir"]) / "data.yaml").read_text(encoding="utf-8"))
    v2_yaml = {
        "path": str(v2_dir),
        "train": "train/images",
        "val": "valid/images",
        "test": "test/images",
        "nc": 1,
        "names": {0: "missing-key"},
        "roboflow": raw_yaml.get("roboflow", {}),
    }
    (v2_dir / "data.yaml").write_text(yaml.safe_dump(v2_yaml, sort_keys=False), encoding="utf-8")

    # Render Copy-Paste sanity-check preview
    if preview_items:
        fig, axes = plt.subplots(2, 3, figsize=(16, 7))
        for ax, (im_bgr, bxs, title) in zip(axes.flat, preview_items):
            im_rgb = cv2.cvtColor(im_bgr, cv2.COLOR_BGR2RGB)
            ih, iw = im_rgb.shape[:2]
            for xc, yc, bw, bh in bxs:
                x1, y1 = int((xc - bw / 2) * iw), int((yc - bh / 2) * ih)
                x2, y2 = int((xc + bw / 2) * iw), int((yc + bh / 2) * ih)
                cv2.rectangle(im_rgb, (x1, y1), (x2, y2), (255, 50, 50), 3)
            ax.imshow(im_rgb)
            ax.set_title(title, fontsize=9)
            ax.axis("off")
        plt.tight_layout()
        preview_out = reports_dir / "v2_copypaste_preview.png"
        plt.savefig(preview_out, dpi=130)
        plt.close(fig)
        LOGGER.info("Saved Copy-Paste preview to %s", preview_out)

    # Zip V2 dataset for Colab upload
    zip_base = outputs_dir / "v2_dataset_bundle"
    bundle_zip = shutil.make_archive(str(zip_base), "zip", root_dir=v2_dir)

    summary = {
        "v2_dataset_dir": str(v2_dir),
        "bundle_zip": bundle_zip,
        "bundle_size_mb": round(Path(bundle_zip).stat().st_size / (1024 * 1024), 2),
        "splits_breakdown": {s: dict(c) for s, c in counts.items()},
        "split_totals": {s: sum(c.values()) for s, c in counts.items()},
    }
    (reports_dir / "v2_dataset_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    LOGGER.info("V2 dataset ready: %s", summary["split_totals"])
    LOGGER.info("V2 Colab bundle zip: %s (%.2f MB)", bundle_zip, summary["bundle_size_mb"])
    return summary


if __name__ == "__main__":
    build_v2_dataset()
