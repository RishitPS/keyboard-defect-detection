"""Optional local OpenCV live webcam inspection module.

Usage:
    python -m src.camera --camera 0 --conf 0.25
    python -m src.camera --list
"""

from __future__ import annotations

import argparse
import time
from datetime import datetime
from pathlib import Path

import cv2

from src.predict import InspectionPipeline
from src.utils import load_config, resolve_path, setup_logging

LOGGER = setup_logging("camera")


def list_available_cameras(max_index: int = 5) -> list[int]:
    """Probe camera indices `[0, max_index)` and return working indices."""
    available: list[int] = []
    for idx in range(max_index):
        cap = cv2.VideoCapture(idx)
        try:
            if cap.isOpened():
                ok, _ = cap.read()
                if ok:
                    available.append(idx)
        finally:
            cap.release()
    return available


def _status_bgr_color(status: str) -> tuple[int, int, int]:
    if status == "PASS":
        return (34, 197, 94)   # Green (BGR)
    if status == "FAIL":
        return (68, 68, 239)   # Red (BGR)
    return (11, 158, 245)      # Amber (BGR)


def run_live_camera(
    camera_index: int = 0,
    weights_path: str | Path | None = None,
    conf_threshold: float | None = None,
) -> None:
    """Open local webcam, run real-time missing-keycap inspection, and render HUD."""
    cfg = load_config()
    pred_dir = resolve_path(cfg["paths"]["predictions_dir"])
    pred_dir.mkdir(parents=True, exist_ok=True)

    pipeline = InspectionPipeline.from_default(weights_path=weights_path)
    cap = cv2.VideoCapture(camera_index)
    if not cap.isOpened():
        raise RuntimeError(
            f"Could not open camera index {camera_index}. Run `python -m src.camera --list` to check devices."
        )

    window_name = "Keyboard Visual QC - Live Camera (S: Save | Q/ESC: Quit)"
    LOGGER.info("Starting live camera inspection on device %d. Press 's' to save, 'q' or ESC to quit.", camera_index)

    fps_ema = 0.0
    try:
        while True:
            ok, frame_bgr = cap.read()
            if not ok or frame_bgr is None:
                LOGGER.warning("Failed to grab frame from camera %d.", camera_index)
                break

            t0 = time.perf_counter()
            frame_rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
            result = pipeline.inspect(frame_rgb, conf_threshold=conf_threshold)
            elapsed = max(time.perf_counter() - t0, 1e-6)
            inst_fps = 1.0 / elapsed
            fps_ema = inst_fps if fps_ema == 0.0 else (0.85 * fps_ema + 0.15 * inst_fps)

            display_bgr = (
                cv2.cvtColor(result.annotated_image_rgb, cv2.COLOR_RGB2BGR)
                if result.annotated_image_rgb is not None
                else frame_bgr.copy()
            )

            # Industrial HUD overlay
            badge_color = _status_bgr_color(result.status)
            cv2.rectangle(display_bgr, (10, 10), (430, 82), (20, 24, 30), -1)
            cv2.rectangle(display_bgr, (10, 10), (430, 82), badge_color, 2)
            cv2.putText(
                display_bgr,
                f"STATUS: {result.status} | Defects: {result.defect_count}",
                (22, 40),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.7,
                badge_color,
                2,
                cv2.LINE_AA,
            )
            cv2.putText(
                display_bgr,
                f"FPS: {fps_ema:.1f} | Infer: {result.inference_time_ms:.1f} ms | S=Save Q=Quit",
                (22, 68),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.48,
                (220, 225, 230),
                1,
                cv2.LINE_AA,
            )

            cv2.imshow(window_name, display_bgr)
            key = cv2.waitKey(1) & 0xFF
            if key in (ord("q"), ord("Q"), 27):
                break
            if key in (ord("s"), ord("S")):
                stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
                img_out = pred_dir / f"cam_{camera_index}_{stamp}.png"
                json_out = pred_dir / f"cam_{camera_index}_{stamp}.json"
                cv2.imwrite(str(img_out), display_bgr)
                json_out.write_text(result.to_json(), encoding="utf-8")
                LOGGER.info("Saved live inspection frame to %s", img_out)
    finally:
        cap.release()
        cv2.destroyAllWindows()
        LOGGER.info("Camera resources released.")


def main() -> None:
    parser = argparse.ArgumentParser(description="Live OpenCV webcam keyboard defect inspection.")
    parser.add_argument("--camera", type=int, default=0, help="Camera device index (default: 0).")
    parser.add_argument("--weights", default=None, help="Optional path to trained weights (.pt).")
    parser.add_argument("--conf", type=float, default=None, help="Confidence threshold (0-1).")
    parser.add_argument("--list", action="store_true", help="List available camera indices and exit.")
    args = parser.parse_args()

    if args.list:
        cams = list_available_cameras()
        print("Available camera indices:", cams)
        return

    run_live_camera(
        camera_index=args.camera,
        weights_path=args.weights,
        conf_threshold=args.conf,
    )


if __name__ == "__main__":
    main()
