"""Image loading and quality pre-checks for industrial inspection."""

from __future__ import annotations

from io import BytesIO
from pathlib import Path
from typing import Any

import cv2
import numpy as np
from PIL import Image


def load_image_rgb(source: str | Path | bytes | Image.Image | np.ndarray) -> np.ndarray:
    """Load an image from path, bytes, PIL Image, or numpy array as an RGB uint8 ndarray."""
    if isinstance(source, np.ndarray):
        if source.ndim == 2:
            return cv2.cvtColor(source, cv2.COLOR_GRAY2RGB)
        if source.shape[2] == 4:
            return cv2.cvtColor(source, cv2.COLOR_RGBA2RGB)
        return source.copy()

    if isinstance(source, Image.Image):
        return np.asarray(source.convert("RGB"), dtype=np.uint8)

    if isinstance(source, (bytes, bytearray)):
        pil_img = Image.open(BytesIO(source)).convert("RGB")
        return np.asarray(pil_img, dtype=np.uint8)

    path = Path(source)
    if not path.exists():
        raise FileNotFoundError(f"Image file not found: {path}")

    bgr = cv2.imread(str(path), cv2.IMREAD_COLOR)
    if bgr is None:
        raise ValueError(f"Unable to decode image file: {path}")
    return cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)


def assess_image_quality(
    image_rgb: np.ndarray,
    min_resolution: int = 224,
    blur_laplacian_threshold: float = 40.0,
    min_brightness: float = 35.0,
    max_brightness: float = 235.0,
) -> dict[str, Any]:
    """Evaluate image sharpness, brightness, and resolution to flag unsuitable frames."""
    if image_rgb is None or image_rgb.size == 0:
        return {
            "ok": False,
            "warnings": ["Empty or unreadable image."],
            "metrics": {"width": 0, "height": 0, "blur_score": 0.0, "brightness": 0.0},
        }

    h, w = image_rgb.shape[:2]
    gray = cv2.cvtColor(image_rgb, cv2.COLOR_RGB2GRAY) if image_rgb.ndim == 3 else image_rgb
    blur_score = float(cv2.Laplacian(gray, cv2.CV_64F).var())
    brightness = float(np.mean(gray))

    warnings: list[str] = []
    if min(w, h) < min_resolution:
        warnings.append(
            f"Low resolution ({w}x{h}); minimum recommended side is {min_resolution}px."
        )
    if blur_score < blur_laplacian_threshold:
        warnings.append(
            f"Image appears blurry (sharpness={blur_score:.1f} < {blur_laplacian_threshold:.1f})."
        )
    if brightness < min_brightness:
        warnings.append(
            f"Image is underexposed/too dark (brightness={brightness:.1f} < {min_brightness:.1f})."
        )
    elif brightness > max_brightness:
        warnings.append(
            f"Image is overexposed/too bright (brightness={brightness:.1f} > {max_brightness:.1f})."
        )

    return {
        "ok": len(warnings) == 0,
        "warnings": warnings,
        "metrics": {
            "width": int(w),
            "height": int(h),
            "blur_score": round(blur_score, 2),
            "brightness": round(brightness, 2),
        },
    }
