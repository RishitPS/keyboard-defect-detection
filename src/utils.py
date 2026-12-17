"""Shared utilities for configuration, logging, hardware detection, and YOLO label parsing."""

from __future__ import annotations

import logging
import math
import platform
from pathlib import Path
from typing import Any

import yaml

PROJECT_ROOT = Path(__file__).resolve().parent.parent


def get_project_root() -> Path:
    """Return the repository root directory."""
    return PROJECT_ROOT


def resolve_path(path_value: str | Path, root: Path | None = None) -> Path:
    """Resolve a relative path against the project root or return an absolute path."""
    p = Path(path_value)
    if p.is_absolute():
        return p
    base = root if root is not None else PROJECT_ROOT
    return (base / p).resolve()


def load_config(config_path: str | Path | None = None) -> dict[str, Any]:
    """Load YAML configuration from config.yaml."""
    cfg_file = resolve_path(config_path) if config_path else PROJECT_ROOT / "config.yaml"
    if not cfg_file.exists():
        raise FileNotFoundError(f"Configuration file not found: {cfg_file}")
    with cfg_file.open("r", encoding="utf-8") as fh:
        data = yaml.safe_load(fh)
    if not isinstance(data, dict):
        raise ValueError(f"Invalid configuration structure in {cfg_file}")
    return data


def setup_logging(name: str = "keyboard_qc", level: int = logging.INFO) -> logging.Logger:
    """Configure and return a console logger with consistent formatting."""
    logger = logging.getLogger(name)
    if not logger.handlers:
        handler = logging.StreamHandler()
        formatter = logging.Formatter(
            fmt="%(asctime)s | %(levelname)-8s | %(name)s | %(message)s",
            datefmt="%Y-%m-%d %H:%M:%S",
        )
        handler.setFormatter(formatter)
        logger.addHandler(handler)
    logger.setLevel(level)
    logger.propagate = False
    return logger


def detect_hardware(
    default_batch: int = 16,
    low_vram_batch: int = 8,
    low_vram_threshold_gb: float = 4.5,
) -> dict[str, Any]:
    """Detect CUDA GPU availability, VRAM capacity, and recommended batch size."""
    info: dict[str, Any] = {
        "os": platform.system(),
        "cuda_available": False,
        "device": "cpu",
        "gpu_name": None,
        "vram_gb": 0.0,
        "recommended_batch_size": low_vram_batch,
        "workers": 0 if platform.system() == "Windows" else 2,
    }
    try:
        import torch

        if torch.cuda.is_available():
            props = torch.cuda.get_device_properties(0)
            vram_gb = round(props.total_memory / (1024**3), 2)
            info["cuda_available"] = True
            info["device"] = "0"
            info["gpu_name"] = props.name
            info["vram_gb"] = vram_gb
            info["recommended_batch_size"] = (
                low_vram_batch if vram_gb <= low_vram_threshold_gb else default_batch
            )
        else:
            info["recommended_batch_size"] = low_vram_batch
    except Exception as exc:  # pragma: no cover - defensive fallback
        info["detection_error"] = str(exc)
    return info


def extract_source_prefix(filename: str) -> str:
    """Extract the source image prefix before Roboflow's `.rf.` augmentation hash."""
    stem = Path(filename).stem
    if ".rf." in stem:
        return stem.split(".rf.", 1)[0]
    return stem


def validate_bbox(
    xc: float,
    yc: float,
    w: float,
    h: float,
    min_norm_area: float = 0.0005,
    max_norm_area: float = 0.50,
    min_dim: float = 0.005,
) -> tuple[bool, str | None]:
    """Validate normalized YOLO bounding box coordinates `(xc, yc, w, h)`."""
    vals = (xc, yc, w, h)
    if any(not math.isfinite(v) for v in vals):
        return False, "non_finite_coordinate"
    if not (0.0 <= xc <= 1.0 and 0.0 <= yc <= 1.0):
        return False, "center_out_of_bounds"
    if not (min_dim <= w <= 1.0 and min_dim <= h <= 1.0):
        return False, "invalid_dimensions"
    area = w * h
    if area < min_norm_area:
        return False, "area_too_small"
    if area > max_norm_area:
        return False, "area_too_large"
    x1, y1 = xc - w / 2.0, yc - h / 2.0
    x2, y2 = xc + w / 2.0, yc + h / 2.0
    if x1 < -0.02 or y1 < -0.02 or x2 > 1.02 or y2 > 1.02:
        return False, "box_exceeds_image_bounds"
    return True, None


def parse_yolo_label(
    label_path: Path,
    min_norm_area: float = 0.0005,
    max_norm_area: float = 0.50,
    min_dim: float = 0.005,
) -> tuple[list[tuple[int, float, float, float, float]], list[dict[str, Any]]]:
    """Parse a YOLO `.txt` label file into valid boxes and flagged invalid lines."""
    valid_boxes: list[tuple[int, float, float, float, float]] = []
    flagged: list[dict[str, Any]] = []

    raw_text = label_path.read_text(encoding="utf-8", errors="replace")
    for line_no, raw_line in enumerate(raw_text.splitlines(), start=1):
        stripped = raw_line.strip()
        if not stripped:
            continue
        parts = stripped.split()
        if len(parts) != 5:
            flagged.append(
                {
                    "line": line_no,
                    "raw": stripped,
                    "reason": f"expected_5_fields_got_{len(parts)}",
                }
            )
            continue
        try:
            cls_id = int(float(parts[0]))
            xc, yc, w, h = (float(x) for x in parts[1:5])
        except ValueError:
            flagged.append({"line": line_no, "raw": stripped, "reason": "parse_error"})
            continue

        if cls_id < 0:
            flagged.append({"line": line_no, "raw": stripped, "reason": "negative_class_id"})
            continue

        ok, reason = validate_bbox(
            xc, yc, w, h,
            min_norm_area=min_norm_area,
            max_norm_area=max_norm_area,
            min_dim=min_dim,
        )
        if not ok:
            flagged.append({"line": line_no, "raw": stripped, "reason": reason})
            continue
        valid_boxes.append((cls_id, xc, yc, w, h))

    return valid_boxes, flagged
