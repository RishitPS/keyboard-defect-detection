"""Reproducible YOLOv8n training pipeline for missing-keycap defect detection."""

from __future__ import annotations

import json
import shutil
import time
from pathlib import Path
from typing import Any

from src.utils import detect_hardware, load_config, resolve_path, setup_logging

LOGGER = setup_logging("train")


def train_model(
    config_path: str | Path | None = None,
    epochs_override: int | None = None,
    batch_override: int | None = None,
) -> dict[str, Any]:
    """Train YOLOv8n on the cleaned dataset and export weights to `models/best.pt`."""
    import torch
    from ultralytics import YOLO

    cfg = load_config(config_path)
    processed_dir = resolve_path(cfg["paths"]["processed_dataset_dir"])
    data_yaml = processed_dir / "data.yaml"
    if not data_yaml.exists():
        raise FileNotFoundError(
            f"Cleaned dataset YAML not found at {data_yaml}. Run `python -m src.clean_dataset` first."
        )

    train_cfg = cfg["training"]
    hw = detect_hardware(
        default_batch=int(train_cfg.get("batch", 16)),
        low_vram_batch=int(train_cfg.get("low_vram_batch", 8)),
        low_vram_threshold_gb=float(train_cfg.get("low_vram_threshold_gb", 4.5)),
    )

    epochs = int(epochs_override if epochs_override is not None else train_cfg.get("epochs", 50))
    imgsz = int(train_cfg.get("imgsz", 640))
    patience = int(train_cfg.get("patience", 15))
    seed = int(train_cfg.get("seed", 42))
    iou = float(train_cfg.get("iou", 0.5))
    base_model = str(train_cfg.get("base_model", "yolov8n.pt"))
    batch = int(batch_override if batch_override is not None else hw["recommended_batch_size"])
    workers = int(hw["workers"])

    metrics_dir = resolve_path(cfg["paths"]["metrics_dir"])
    metrics_dir.mkdir(parents=True, exist_ok=True)
    best_dest = resolve_path(cfg["paths"]["best_weights"])
    best_dest.parent.mkdir(parents=True, exist_ok=True)

    LOGGER.info(
        "Hardware detected: cuda=%s, gpu=%s, vram=%.2fGB, device=%s, batch=%d, workers=%d",
        hw["cuda_available"],
        hw["gpu_name"],
        hw["vram_gb"],
        hw["device"],
        batch,
        workers,
    )

    start_time = time.time()
    used_batch = batch

    # Try requested batch size, falling back on CUDA OOM
    batch_candidates = [batch] + [b for b in (8, 4) if b < batch]
    results = None
    last_error: Exception | None = None

    for candidate_batch in batch_candidates:
        try:
            used_batch = candidate_batch
            LOGGER.info(
                "Starting YOLOv8n training: epochs=%d, imgsz=%d, batch=%d, patience=%d, seed=%d",
                epochs,
                imgsz,
                used_batch,
                patience,
                seed,
            )
            model = YOLO(base_model)
            results = model.train(
                data=str(data_yaml),
                epochs=epochs,
                imgsz=imgsz,
                batch=used_batch,
                patience=patience,
                seed=seed,
                deterministic=True,
                device=hw["device"],
                workers=workers,
                iou=iou,
                project=str(metrics_dir),
                name="train",
                exist_ok=True,
                verbose=True,
            )
            break
        except (torch.cuda.OutOfMemoryError, RuntimeError) as exc:
            last_error = exc
            if "out of memory" in str(exc).lower() and candidate_batch != batch_candidates[-1]:
                LOGGER.warning(
                    "CUDA OOM at batch=%d; clearing cache and retrying with smaller batch.",
                    candidate_batch,
                )
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()
                continue
            raise

    if results is None and last_error is not None:
        raise last_error

    duration_sec = round(time.time() - start_time, 2)
    run_dir = Path(results.save_dir) if hasattr(results, "save_dir") else (metrics_dir / "train")
    trained_best = run_dir / "weights" / "best.pt"
    if not trained_best.exists():
        raise FileNotFoundError(f"Expected trained weights not found at {trained_best}")

    shutil.copy2(trained_best, best_dest)
    LOGGER.info("Copied best trained weights to %s", best_dest)

    summary = {
        "hardware": hw,
        "hyperparameters": {
            "base_model": base_model,
            "epochs": epochs,
            "imgsz": imgsz,
            "batch": used_batch,
            "patience": patience,
            "seed": seed,
            "iou": iou,
            "workers": workers,
        },
        "duration_seconds": duration_sec,
        "run_dir": str(run_dir),
        "best_weights_path": str(best_dest),
    }

    summary_path = metrics_dir / "training_summary.json"
    summary_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    LOGGER.info("Saved training summary to %s", summary_path)
    return summary


if __name__ == "__main__":
    train_model()
