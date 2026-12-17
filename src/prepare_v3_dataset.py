"""Build the V3 hybrid YOLOv8 dataset combining:
1. Balanced V1 real white keyboards (`150` train, `50` valid, untouched `82` test)
2. Real Redragon Photo 1 (`9` variants in train) + real Redragon switch patch
3. 16 real photographed keyboards + 2 empty backgrounds from `sample.zip` (Pascal VOC
   exact per-keycap bounding boxes -> real intact negatives + exact-keycap Copy-Paste)
4. 9 verified AI-generated defective keyboards (`7` train, `2` unseen valid)
5. Redragon/AI intact negatives & Copy-Paste with LED bloom + 16:9 desk framing + phone blur

Strict zero-leakage guarantees:
- `data/eval_ood/redragon_missing_two_keys.jpg` is 100% excluded from train & valid.
- `sample.zip` keyboards are split strictly by keyboard model between `train` (13 + empty5)
  and `valid` (aukey12, isy28, samsung_pc18 + empty62).
"""

from __future__ import annotations

import json
import random
import shutil
import xml.etree.ElementTree as ET
from collections import Counter
from pathlib import Path
from typing import Any

import cv2
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import yaml

from src.prepare_v2_dataset import (
    _apply_photometric_jitter,
    _clip_box_to_crop,
    _extract_switch_patches,
    _paste_patch_feathered,
    _save_sample,
)
from src.utils import extract_source_prefix, load_config, parse_yolo_label, resolve_path, setup_logging

LOGGER = setup_logging("prepare_v3_dataset")


def _add_led_bloom(patch: np.ndarray, rng: random.Random) -> np.ndarray:
    """Simulate real smartphone top-mounted SMD LED flare/bloom on a switch patch."""
    out = patch.astype(np.float32).copy()
    ph, pw = out.shape[:2]
    yy, xx = np.mgrid[0:ph, 0:pw]
    cx = rng.uniform(0.38, 0.62) * pw
    cy = rng.uniform(0.15, 0.35) * ph
    sigma = max(2.0, min(pw, ph) * rng.uniform(0.16, 0.28))
    glow = np.exp(-(((xx - cx) ** 2 + (yy - cy) ** 2) / (2.0 * sigma * sigma)))

    tint = rng.choice(
        [
            np.array([120.0, 210.0, 255.0], dtype=np.float32),
            np.array([70.0, 120.0, 255.0], dtype=np.float32),
            np.array([255.0, 200.0, 130.0], dtype=np.float32),
        ]
    )
    intensity = rng.uniform(0.75, 1.35)
    out += (glow[..., None] * intensity) * tint
    return np.clip(out, 0, 255).astype(np.uint8)


def _make_16x9_desk_canvas(
    board_bgr: np.ndarray,
    desk_source_bgr: np.ndarray,
    target_w: int = 1280,
    target_h: int = 720,
) -> tuple[np.ndarray, tuple[int, int, int, int]]:
    """Composite a tightly cropped keyboard onto a 16:9 wooden desk background."""
    bh, bw = board_bgr.shape[:2]
    scale = (target_w * 0.94) / float(bw)
    new_w = int(round(bw * scale))
    new_h = int(round(bh * scale))
    resized_board = cv2.resize(board_bgr, (new_w, new_h), interpolation=cv2.INTER_AREA)

    dh, dw = desk_source_bgr.shape[:2]
    top_strip = desk_source_bgr[: int(0.27 * dh), :]
    bot_strip = desk_source_bgr[int(0.78 * dh) :, :]
    desk_bg = cv2.resize(np.vstack([top_strip, bot_strip]), (target_w, target_h), interpolation=cv2.INTER_CUBIC)

    x_off = (target_w - new_w) // 2
    y_off = (target_h - new_h) // 2
    canvas = desk_bg.copy()
    canvas[y_off : y_off + new_h, x_off : x_off + new_w] = resized_board
    return canvas, (x_off, y_off, new_w, new_h)


def _parse_voc_keycaps(xml_path: Path) -> list[tuple[int, int, int, int]]:
    """Parse individual keycap `(xmin, ymin, xmax, ymax)` boxes from Pascal VOC XML."""
    root = ET.fromstring(xml_path.read_text(encoding="utf-8", errors="replace"))
    boxes: list[tuple[int, int, int, int]] = []
    for obj in root.findall("object"):
        name = (obj.findtext("name") or "").strip().lower()
        if name == "keyboard":
            continue
        bb = obj.find("bndbox")
        if bb is None:
            continue
        x1 = int(float(bb.findtext("xmin", "0")))
        y1 = int(float(bb.findtext("ymin", "0")))
        x2 = int(float(bb.findtext("xmax", "0")))
        y2 = int(float(bb.findtext("ymax", "0")))
        # Keep reasonably square/normal keycap boxes (skip huge Spacebar for switch replacement)
        bw, bh = x2 - x1, y2 - y1
        if bw >= 12 and bh >= 12 and (bw / max(1, bh)) <= 2.4:
            boxes.append((x1, y1, x2, y2))
    return boxes


def _is_dark_keyboard(img_bgr: np.ndarray, key_boxes: list[tuple[int, int, int, int]]) -> bool:
    """Heuristically detect whether keycaps are dark/black vs light/white."""
    if not key_boxes:
        return float(img_bgr.mean()) < 110.0
    means = []
    h, w = img_bgr.shape[:2]
    for x1, y1, x2, y2 in key_boxes[:12]:
        roi = img_bgr[max(0, y1) : min(h, y2), max(0, x1) : min(w, x2)]
        if roi.size:
            means.append(float(roi.mean()))
    return (sum(means) / max(1, len(means))) < 115.0


def _generate_voc_exact_copypaste(
    out_dir: Path,
    split: str,
    prefix_tag: str,
    count: int,
    voc_items: list[dict[str, Any]],
    patch_pool: list[dict[str, Any]],
    rng: random.Random,
    preview_out: list[tuple[np.ndarray, list[tuple[float, float, float, float]], str]] | None = None,
) -> int:
    """Replace exact Pascal VOC keycap locations with real exposed switch patches."""
    if not voc_items:
        return 0
    created = 0
    for idx in range(count):
        item = voc_items[idx % len(voc_items)]
        canvas = item["img"].copy()
        h, w = canvas.shape[:2]
        key_boxes = item["key_boxes"]
        is_dark = item["is_dark"]

        n_paste = min(len(key_boxes), rng.choice([1, 1, 2, 2, 3]))
        chosen_keys = rng.sample(key_boxes, n_paste)
        placed_px: list[tuple[int, int, int, int]] = []

        for kx1, ky1, kx2, ky2 in chosen_keys:
            if is_dark:
                dark_pool = [p for p in patch_pool if p["kind"] != "v1_white_switch"]
                pool = dark_pool if (dark_pool and rng.random() < 0.85) else patch_pool
            else:
                pool = patch_pool

            entry = rng.choice(pool)
            p_img = entry["patch"].copy()
            if rng.random() < 0.5:
                p_img = cv2.flip(p_img, 1)
            if is_dark and rng.random() < 0.40:
                p_img = _add_led_bloom(p_img, rng)

            cx = (kx1 + kx2) // 2
            cy = (ky1 + ky2) // 2
            # Expand slightly so keycap rim is covered cleanly
            tw = max(14, int(round((kx2 - kx1) * rng.uniform(0.95, 1.10))))
            th = max(14, int(round((ky2 - ky1) * rng.uniform(0.95, 1.10))))
            res_box = _paste_patch_feathered(canvas, p_img, cx, cy, tw, th, rng)
            if res_box is not None:
                placed_px.append(res_box)

        if not placed_px:
            continue

        canvas = _apply_photometric_jitter(canvas, rng)
        if rng.random() < 0.35:
            canvas = cv2.GaussianBlur(canvas, (3, 3), rng.uniform(0.6, 1.2))

        crop_roll = rng.random()
        if crop_roll < 0.55:
            cx1, cy1, cx2, cy2 = 0, 0, w, h
        elif crop_roll < 0.80:
            cx1, cy1, cx2, cy2 = int(0.42 * w), 0, w, h
        else:
            cx1, cy1, cx2, cy2 = 0, 0, int(0.65 * w), h

        norm_full = [
            (((x1 + x2) / 2.0) / w, ((y1 + y2) / 2.0) / h, (x2 - x1) / w, (y2 - y1) / h)
            for (x1, y1, x2, y2) in placed_px
        ]
        cropped_boxes = [
            b for b in (_clip_box_to_crop(bx, cx1, cy1, cx2, cy2, w, h) for bx in norm_full) if b is not None
        ]
        if not cropped_boxes:
            cx1, cy1, cx2, cy2 = 0, 0, w, h
            cropped_boxes = norm_full

        out_img = canvas[cy1:cy2, cx1:cx2]
        stem = f"{prefix_tag}_{item['short_name']}_{idx:03d}"
        _save_sample(out_dir, split, stem, out_img, cropped_boxes)
        created += 1

        if preview_out is not None and len(preview_out) < 3:
            preview_out.append((out_img, cropped_boxes, stem))
    return created


def _generate_copypaste_samples(
    out_dir: Path,
    split: str,
    prefix_tag: str,
    count: int,
    bases: list[dict[str, Any]],
    patch_pool: list[dict[str, Any]],
    rng: random.Random,
    preview_out: list[tuple[np.ndarray, list[tuple[float, float, float, float]], str]] | None = None,
) -> int:
    created = 0
    for idx in range(count):
        base = bases[idx % len(bases)]
        canvas = base["img"].copy()
        h, w = canvas.shape[:2]
        kw, kh = base["key_norm_wh"]

        n_paste = rng.choice([1, 1, 2, 2, 3])
        placed_px: list[tuple[int, int, int, int]] = []

        for _ in range(n_paste):
            if base["is_dark"]:
                dark_pool = [p for p in patch_pool if p["kind"] != "v1_white_switch"]
                pool = dark_pool if (dark_pool and rng.random() < 0.85) else patch_pool
            else:
                pool = patch_pool

            entry = rng.choice(pool)
            p_img = entry["patch"].copy()
            if rng.random() < 0.5:
                p_img = cv2.flip(p_img, 1)
            if base["is_dark"] and rng.random() < 0.40:
                p_img = _add_led_bloom(p_img, rng)

            zone = rng.choice(base["zones"][1:]) if rng.random() < 0.50 else base["zones"][0]
            zx1, zx2, zy1, zy2 = zone

            for _try in range(10):
                cx = int(rng.uniform(zx1, zx2) * w)
                cy = int(rng.uniform(zy1, zy2) * h)
                tw = max(16, int(kw * w * rng.uniform(0.88, 1.15)))
                th = max(16, int(kh * h * rng.uniform(0.88, 1.15)))
                overlaps = any(
                    not (cx + tw // 2 < px1 or cx - tw // 2 > px2 or cy + th // 2 < py1 or cy - th // 2 > py2)
                    for (px1, py1, px2, py2) in placed_px
                )
                if overlaps:
                    continue
                res_box = _paste_patch_feathered(canvas, p_img, cx, cy, tw, th, rng)
                if res_box is not None:
                    placed_px.append(res_box)
                    break

        if not placed_px:
            continue

        canvas = _apply_photometric_jitter(canvas, rng)
        if rng.random() < 0.35:
            canvas = cv2.GaussianBlur(canvas, (3, 3), rng.uniform(0.7, 1.3))

        crop_roll = rng.random()
        if crop_roll < 0.50:
            cx1, cy1, cx2, cy2 = 0, 0, w, h
        elif crop_roll < 0.78:
            cx1, cy1, cx2, cy2 = int(0.45 * w), 0, w, h
        else:
            cx1, cy1, cx2, cy2 = 0, 0, int(0.65 * w), h

        norm_full = [
            (((x1 + x2) / 2.0) / w, ((y1 + y2) / 2.0) / h, (x2 - x1) / w, (y2 - y1) / h)
            for (x1, y1, x2, y2) in placed_px
        ]
        cropped_boxes = [
            b for b in (_clip_box_to_crop(bx, cx1, cy1, cx2, cy2, w, h) for bx in norm_full) if b is not None
        ]
        if not cropped_boxes:
            cx1, cy1, cx2, cy2 = 0, 0, w, h
            cropped_boxes = norm_full

        out_img = canvas[cy1:cy2, cx1:cx2]
        stem = f"{prefix_tag}_{base['name']}_{idx:03d}"
        _save_sample(out_dir, split, stem, out_img, cropped_boxes)
        created += 1

        if preview_out is not None and len(preview_out) < 3:
            preview_out.append((out_img, cropped_boxes, stem))
    return created


def build_v3_dataset(config_path: str | Path | None = None) -> dict[str, Any]:
    """Assemble `data/processed/keyboard-missing-key-v3/` and Colab zip bundle."""
    cfg = load_config(config_path)
    root = resolve_path(".")
    v1_dir = resolve_path(cfg["paths"]["v1_processed_dataset_dir"])
    v3_dir = resolve_path(cfg["paths"]["processed_dataset_dir"])
    reports_dir = resolve_path(cfg["paths"]["reports_dir"])
    outputs_dir = resolve_path(cfg["paths"]["outputs_dir"])

    rng = random.Random(42)

    if v3_dir.exists():
        shutil.rmtree(v3_dir)
    for split in ("train", "valid", "test"):
        (v3_dir / split / "images").mkdir(parents=True, exist_ok=True)
        (v3_dir / split / "labels").mkdir(parents=True, exist_ok=True)

    counts: dict[str, Counter[str]] = {s: Counter() for s in ("train", "valid", "test")}

    # 1. Preserve V1 test (82) verbatim + balanced V1 train (150) & valid (50)
    for img_path in sorted((v1_dir / "test" / "images").glob("*.*")):
        lbl_path = v1_dir / "test" / "labels" / f"{img_path.stem}.txt"
        shutil.copy2(img_path, v3_dir / "test" / "images" / img_path.name)
        shutil.copy2(lbl_path, v3_dir / "test" / "labels" / lbl_path.name)
        counts["test"]["v1_real_white"] += 1

    v1_train_sources: list[tuple[Path, list[tuple[float, float, float, float]], str]] = []
    seen_prefixes: set[str] = set()
    for img_path in sorted((v1_dir / "train" / "images").glob("*.*")):
        prefix = extract_source_prefix(img_path.name)
        if prefix in seen_prefixes:
            continue
        seen_prefixes.add(prefix)
        lbl_path = v1_dir / "train" / "labels" / f"{img_path.stem}.txt"
        if counts["train"]["v1_real_white"] < 150:
            shutil.copy2(img_path, v3_dir / "train" / "images" / img_path.name)
            shutil.copy2(lbl_path, v3_dir / "train" / "labels" / lbl_path.name)
            counts["train"]["v1_real_white"] += 1
            valid_boxes, _ = parse_yolo_label(lbl_path)
            v1_train_sources.append((img_path, [(x, y, w, h) for _, x, y, w, h in valid_boxes], "v1_white_switch"))

    for img_path in sorted((v1_dir / "valid" / "images").glob("*.*"))[:50]:
        lbl_path = v1_dir / "valid" / "labels" / f"{img_path.stem}.txt"
        shutil.copy2(img_path, v3_dir / "valid" / "images" / img_path.name)
        shutil.copy2(lbl_path, v3_dir / "valid" / "labels" / lbl_path.name)
        counts["valid"]["v1_real_white"] += 1

    # 2. Real Redragon Photo 1 -> train + switch patch
    photo1_path = root / "data" / "eval_ood" / "redragon_missing_up_arrow.jpg"
    photo1_img = cv2.imread(str(photo1_path))
    p1h, p1w = photo1_img.shape[:2]
    p1_box = ((758 + 795) / (2.0 * p1w), (189 + 217) / (2.0 * p1h), (795 - 758) / float(p1w), (217 - 189) / float(p1h))
    ai_ok_01_img = cv2.imread(str(root / "data" / "external" / "ai_generated" / "intact" / "ai_ok_01_black_rgb_full.jpg"))

    _save_sample(v3_dir, "train", "real_redragon_p1_full", photo1_img, [p1_box])
    counts["train"]["real_redragon_p1"] += 1
    for i in range(3):
        _save_sample(v3_dir, "train", f"real_redragon_p1_aug{i}", _apply_photometric_jitter(photo1_img, rng), [p1_box])
        counts["train"]["real_redragon_p1"] += 1
    for i, x_start in enumerate([0.42, 0.50]):
        cx1 = int(x_start * p1w)
        cboxes = [b for b in [_clip_box_to_crop(p1_box, cx1, 0, p1w, p1h, p1w, p1h)] if b is not None]
        if cboxes:
            _save_sample(v3_dir, "train", f"real_redragon_p1_right{i}", photo1_img[:, cx1:p1w], cboxes)
            counts["train"]["real_redragon_p1"] += 1

    p1_16x9, (xo, yo, nw, nh) = _make_16x9_desk_canvas(photo1_img, ai_ok_01_img, 1280, 720)
    dh, dw = p1_16x9.shape[:2]
    p1_16x9_box = ((xo + p1_box[0] * nw) / dw, (yo + p1_box[1] * nh) / dh, (p1_box[2] * nw) / dw, (p1_box[3] * nh) / dh)
    _save_sample(v3_dir, "train", "real_redragon_p1_16x9", p1_16x9, [p1_16x9_box])
    counts["train"]["real_redragon_p1"] += 1
    for i in range(2):
        blurred = cv2.GaussianBlur(_apply_photometric_jitter(p1_16x9, rng), (3, 3), rng.uniform(0.6, 1.1))
        _save_sample(v3_dir, "train", f"real_redragon_p1_16x9_soft{i}", blurred, [p1_16x9_box])
        counts["train"]["real_redragon_p1"] += 1

    redragon_patch = photo1_img[186:220, 755:798]

    # 3. Verified AI defective keyboards (7 train, 2 unseen valid)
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
            _save_sample(v3_dir, "valid", stem, img, boxes)
            counts["valid"]["ai_defective"] += 1
            for tag, (cx1, cy1, cx2, cy2) in [
                ("left", (0, int(0.15 * h), int(0.62 * w), int(0.88 * h))),
                ("right", (int(0.38 * w), int(0.15 * h), w, int(0.88 * h))),
            ]:
                c_boxes = [b for b in (_clip_box_to_crop(bx, cx1, cy1, cx2, cy2, w, h) for bx in boxes) if b is not None]
                if c_boxes:
                    _save_sample(v3_dir, "valid", f"{stem}_{tag}", img[cy1:cy2, cx1:cx2], c_boxes)
                    counts["valid"]["ai_defective"] += 1
            continue

        kind = "ai_rgb" if "rgb" in stem else ("ai_laptop" if "laptop" in stem else "ai_mech_or_membrane")
        ai_train_sources.append((img_path, boxes, kind))
        _save_sample(v3_dir, "train", stem, img, boxes)
        counts["train"]["ai_defective"] += 1
        for v_idx in range(2):
            _save_sample(v3_dir, "train", f"{stem}_aug{v_idx}", _apply_photometric_jitter(img, rng), boxes)
            counts["train"]["ai_defective"] += 1
        for c_name, (cx1, cy1, cx2, cy2) in [
            ("wide_tight", (int(0.03 * w), int(0.22 * h), int(0.97 * w), int(0.84 * h))),
            ("left", (0, int(0.16 * h), int(0.60 * w), int(0.88 * h))),
            ("right", (int(0.40 * w), int(0.16 * h), w, int(0.88 * h))),
        ]:
            c_boxes = [b for b in (_clip_box_to_crop(bx, cx1, cy1, cx2, cy2, w, h) for bx in boxes) if b is not None]
            if c_boxes:
                _save_sample(v3_dir, "train", f"{stem}_{c_name}", _apply_photometric_jitter(img[cy1:cy2, cx1:cx2], rng), c_boxes)
                counts["train"]["ai_defective"] += 1

    # 4. Load & split real keyboards + empty backgrounds from sample.zip (Pascal VOC)
    voc_dir = root / "data" / "external" / "real_keyboards_voc"
    voc_valid_prefixes = {"aukey12", "isy28", "samsung_pc18"}
    voc_exclude_prefixes = {"mac2", "sonstiges63"}
    voc_train_items: list[dict[str, Any]] = []
    voc_valid_items: list[dict[str, Any]] = []

    if voc_dir.exists():
        for img_path in sorted(voc_dir.glob("*.jpg")):
            short_name = img_path.name.split("_jpg")[0].split("_jpeg")[0]
            if short_name in voc_exclude_prefixes:
                continue
            xml_path = img_path.with_suffix(".xml")
            if not xml_path.exists():
                continue
            im = cv2.imread(str(img_path))
            if im is None:
                continue

            # Empty non-keyboard backgrounds -> real negative samples
            if short_name.startswith("empty"):
                target_split = "valid" if short_name == "empty62" else "train"
                _save_sample(v3_dir, target_split, f"neg_bg_{short_name}", im, [])
                counts[target_split]["negative_intact"] += 1
                h, w = im.shape[:2]
                for ci in range(3 if target_split == "train" else 1):
                    crop = im[int(0.1 * h) : int(0.9 * h), int(0.1 * w) : int(0.9 * w)] if ci == 0 else _apply_photometric_jitter(im, rng)
                    _save_sample(v3_dir, target_split, f"neg_bg_{short_name}_c{ci}", crop, [])
                    counts[target_split]["negative_intact"] += 1
                continue

            key_boxes = _parse_voc_keycaps(xml_path)
            if not key_boxes:
                continue

            item = {
                "short_name": short_name,
                "img": im,
                "key_boxes": key_boxes,
                "is_dark": _is_dark_keyboard(im, key_boxes),
            }
            target_split = "valid" if short_name in voc_valid_prefixes else "train"
            if target_split == "valid":
                voc_valid_items.append(item)
            else:
                voc_train_items.append(item)

            # Real defect-free intact negatives from each VOC keyboard
            h, w = im.shape[:2]
            _save_sample(v3_dir, target_split, f"neg_voc_{short_name}_full", im, [])
            counts[target_split]["negative_intact"] += 1
            n_crops = 4 if target_split == "train" else 2
            for ci in range(n_crops):
                crop = im[:, : int(0.62 * w)] if ci % 2 == 0 else im[:, int(0.38 * w) :]
                _save_sample(v3_dir, target_split, f"neg_voc_{short_name}_c{ci}", _apply_photometric_jitter(crop, rng), [])
                counts[target_split]["negative_intact"] += 1

    # 5. Redragon & AI intact canvases + negatives
    redragon_intact = cv2.imread(str(root / "data" / "external" / "real_negatives" / "redragon_intact.jpg"))
    redragon_16x9, (rxo, ryo, rnw, rnh) = _make_16x9_desk_canvas(redragon_intact, ai_ok_01_img, 1280, 720)
    rdh, rdw = redragon_16x9.shape[:2]

    def _project_zone(zx1, zx2, zy1, zy2):
        return ((rxo + zx1 * rnw) / rdw, (rxo + zx2 * rnw) / rdw, (ryo + zy1 * rnh) / rdh, (ryo + zy2 * rnh) / rdh)

    redragon_zones = [(0.06, 0.62, 0.14, 0.72), (0.68, 0.79, 0.16, 0.48), (0.68, 0.79, 0.60, 0.90), (0.82, 0.96, 0.22, 0.88)]
    bases = [
        {"name": "redragon_real", "img": redragon_intact, "is_dark": True, "zones": redragon_zones, "key_norm_wh": (0.036, 0.105)},
        {"name": "redragon_16x9", "img": redragon_16x9, "is_dark": True, "zones": [_project_zone(*z) for z in redragon_zones], "key_norm_wh": (0.036 * rnw / rdw, 0.105 * rnh / rdh)},
        {"name": "ai_black_rgb_ok", "img": ai_ok_01_img, "is_dark": True, "zones": [(0.11, 0.62, 0.34, 0.68), (0.65, 0.75, 0.41, 0.54), (0.66, 0.75, 0.61, 0.73), (0.77, 0.90, 0.42, 0.72)], "key_norm_wh": (0.034, 0.062)},
        {"name": "ai_white_office_ok", "img": cv2.imread(str(root / "data" / "external" / "ai_generated" / "intact" / "ai_ok_06_white_office_membrane.jpg")), "is_dark": False, "zones": [(0.10, 0.61, 0.35, 0.67), (0.65, 0.75, 0.42, 0.54), (0.66, 0.75, 0.61, 0.73), (0.78, 0.91, 0.42, 0.72)], "key_norm_wh": (0.035, 0.062)},
    ]

    for b in bases:
        im = b["img"]
        h, w = im.shape[:2]
        _save_sample(v3_dir, "train", f"neg_{b['name']}_full", im, [])
        counts["train"]["negative_intact"] += 1
        for i in range(15):
            mode = i % 4
            if mode == 0:
                crop = im
            elif mode == 1:
                crop = im[:, : int(0.62 * w)]
            elif mode == 2:
                crop = im[:, int(0.38 * w) :]
            else:
                x1, x2 = int(rng.uniform(0.0, 0.14) * w), int(rng.uniform(0.86, 1.0) * w)
                y1, y2 = int(rng.uniform(0.0, 0.14) * h), int(rng.uniform(0.86, 1.0) * h)
                crop = im[y1:y2, x1:x2]
            aug = _apply_photometric_jitter(crop, rng)
            if rng.random() < 0.3:
                aug = cv2.GaussianBlur(aug, (3, 3), rng.uniform(0.6, 1.2))
            _save_sample(v3_dir, "train", f"neg_{b['name']}_c{i:02d}", aug, [])
            counts["train"]["negative_intact"] += 1

        for j, (cx1, cx2) in enumerate([(0.05, 0.55), (0.45, 0.95), (0.0, 1.0)]):
            crop = im[:, int(cx1 * w) : int(cx2 * w)]
            _save_sample(v3_dir, "valid", f"neg_{b['name']}_v{j:02d}", _apply_photometric_jitter(crop, rng), [])
            counts["valid"]["negative_intact"] += 1

    # 6. Disjoint Copy-Paste pools for train vs valid
    ai_patches = _extract_switch_patches(ai_train_sources)
    v1_patches = _extract_switch_patches(v1_train_sources[:60])
    real_rd_patches = [{"patch": redragon_patch, "kind": "real_redragon_rgb"}]

    train_patch_pool = real_rd_patches * 8 + ai_patches[2:] * 2 + v1_patches[10:]
    valid_patch_pool = ai_patches[:2] * 3 + v1_patches[:10]

    preview_items: list[tuple[np.ndarray, list[tuple[float, float, float, float]], str]] = []
    counts["train"]["copypaste_redragon_ai"] = _generate_copypaste_samples(
        v3_dir, "train", "cp", 120, bases, train_patch_pool, rng, preview_out=preview_items
    )
    counts["train"]["copypaste_voc_exact"] = _generate_voc_exact_copypaste(
        v3_dir, "train", "cpvoc", 140, voc_train_items, train_patch_pool, rng, preview_out=preview_items
    )
    counts["valid"]["copypaste_redragon_ai"] = _generate_copypaste_samples(
        v3_dir, "valid", "cpval", 18, bases, valid_patch_pool, rng, preview_out=None
    )
    counts["valid"]["copypaste_voc_exact"] = _generate_voc_exact_copypaste(
        v3_dir, "valid", "cpvocval", 18, voc_valid_items, valid_patch_pool, rng, preview_out=None
    )

    raw_yaml = yaml.safe_load((resolve_path(cfg["paths"]["raw_dataset_dir"]) / "data.yaml").read_text(encoding="utf-8"))
    v3_yaml = {
        "path": str(v3_dir),
        "train": "train/images",
        "val": "valid/images",
        "test": "test/images",
        "nc": 1,
        "names": {0: "missing-key"},
        "roboflow": raw_yaml.get("roboflow", {}),
    }
    (v3_dir / "data.yaml").write_text(yaml.safe_dump(v3_yaml, sort_keys=False), encoding="utf-8")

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
        preview_out = reports_dir / "v3_copypaste_preview.png"
        plt.savefig(preview_out, dpi=130)
        plt.close(fig)

    bundle_zip = shutil.make_archive(str(outputs_dir / "v3_dataset_bundle"), "zip", root_dir=v3_dir)
    summary = {
        "v3_dataset_dir": str(v3_dir),
        "bundle_zip": bundle_zip,
        "bundle_size_mb": round(Path(bundle_zip).stat().st_size / (1024 * 1024), 2),
        "voc_train_keyboards": [it["short_name"] for it in voc_train_items],
        "voc_valid_keyboards": [it["short_name"] for it in voc_valid_items],
        "splits_breakdown": {s: dict(c) for s, c in counts.items()},
        "split_totals": {s: sum(c.values()) for s, c in counts.items()},
    }
    (reports_dir / "v3_dataset_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    LOGGER.info("V3 dataset ready: %s", summary["split_totals"])
    LOGGER.info("V3 Colab bundle zip: %s (%.2f MB)", bundle_zip, summary["bundle_size_mb"])
    return summary


if __name__ == "__main__":
    build_v3_dataset()
