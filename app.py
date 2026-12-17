"""Streamlit Industrial Visual Quality Inspection Dashboard for Keyboards."""

from __future__ import annotations

import io
import json
from pathlib import Path
from typing import Any

import pandas as pd
import streamlit as st
from PIL import Image

from src.predict import InspectionPipeline, InspectionResult, PASS_SCOPE_DISCLAIMER
from src.utils import detect_hardware, load_config, resolve_path

st.set_page_config(
    page_title="Keyboard Visual QC | Defect Inspection",
    page_icon="⌨️",
    layout="wide",
    initial_sidebar_state="expanded",
)

CUSTOM_CSS = """
<style>
    .block-container { padding-top: 1.4rem; padding-bottom: 2rem; }
    .status-banner {
        padding: 1rem 1.25rem;
        border-radius: 8px;
        border-left: 6px solid;
        margin-bottom: 1rem;
        background-color: #131A26;
    }
    .status-PASS { border-color: #22C55E; background-color: rgba(34, 197, 94, 0.10); }
    .status-FAIL { border-color: #EF4444; background-color: rgba(239, 68, 68, 0.12); }
    .status-REVIEW { border-color: #F59E0B; background-color: rgba(245, 158, 11, 0.12); }
    .status-title { font-size: 1.35rem; font-weight: 700; margin: 0 0 0.25rem 0; }
    .status-sub { font-size: 0.92rem; color: #CBD5E1; margin: 0; }
    .metric-card {
        background-color: #131A26;
        border: 1px solid #243044;
        border-radius: 8px;
        padding: 0.85rem 1rem;
    }
    .metric-label { font-size: 0.78rem; color: #94A3B8; text-transform: uppercase; letter-spacing: 0.04em; }
    .metric-value { font-size: 1.45rem; font-weight: 700; color: #F8FAFC; margin-top: 0.2rem; }
    .disclaimer-box {
        font-size: 0.84rem;
        color: #94A3B8;
        border: 1px solid #243044;
        border-radius: 6px;
        padding: 0.65rem 0.9rem;
        background-color: #0F1520;
        margin-bottom: 1rem;
    }
</style>
"""
st.markdown(CUSTOM_CSS, unsafe_allow_html=True)


@st.cache_resource(show_spinner="Loading YOLOv8 inspection model...")
def get_pipeline(weights_str: str) -> InspectionPipeline:
    return InspectionPipeline.from_default(weights_path=weights_str)


def _image_rgb_to_png_bytes(image_rgb: Any) -> bytes:
    buf = io.BytesIO()
    Image.fromarray(image_rgb).save(buf, format="PNG")
    return buf.getvalue()


def _render_inspection_result(
    original_rgb: Any,
    result: InspectionResult,
    source_name: str,
) -> None:
    color_map = {"PASS": "#22C55E", "FAIL": "#EF4444", "REVIEW": "#F59E0B"}
    badge_hex = color_map.get(result.status, "#F59E0B")

    st.markdown(
        f"""
        <div class="status-banner status-{result.status}">
            <div class="status-title" style="color: {badge_hex};">
                INSPECTION STATUS: {result.status}
            </div>
            <p class="status-sub">{result.status_reason}</p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    st.markdown(
        f'<div class="disclaimer-box"><strong>Scope Notice:</strong> {PASS_SCOPE_DISCLAIMER}</div>',
        unsafe_allow_html=True,
    )

    max_conf = (
        f"{max(d.confidence for d in result.detections) * 100:.1f}%"
        if result.detections
        else "—"
    )
    q_metrics = result.quality.get("metrics", {})
    q_text = "OK" if result.quality.get("ok", True) else "Warning"
    mode_tag = f"Tiled ({result.tile_count} passes)" if result.tiled_inference else "Full frame"

    c1, c2, c3, c4, c5 = st.columns(5)
    cards = [
        (c1, "Status", result.status, badge_hex),
        (c2, "Defects Detected", str(result.defect_count), "#F8FAFC"),
        (c3, "Top Confidence", max_conf, "#F8FAFC"),
        (c4, "Inference Time", f"{result.inference_time_ms:.1f} ms ({mode_tag})", "#F8FAFC"),
        (c5, "Image Quality", f"{q_text} (Sharp: {q_metrics.get('blur_score', 0):.0f})", "#F8FAFC"),
    ]
    for col, label, val, val_color in cards:
        col.markdown(
            f"""
            <div class="metric-card">
                <div class="metric-label">{label}</div>
                <div class="metric-value" style="color: {val_color};">{val}</div>
            </div>
            """,
            unsafe_allow_html=True,
        )

    st.write("")
    col_orig, col_ann = st.columns(2)
    with col_orig:
        st.subheader("Original Image")
        st.image(original_rgb, use_container_width=True)
    with col_ann:
        st.subheader("Inspected Output")
        if result.annotated_image_rgb is not None:
            st.image(result.annotated_image_rgb, use_container_width=True)

    st.subheader("Defect Details")
    if result.detections:
        rows = [
            {
                "Defect ID": d.defect_id,
                "Defect Type": d.defect_type,
                "Confidence (%)": round(d.confidence * 100.0, 2),
                "Bounding Box [x1, y1, x2, y2]": str(d.bbox_xyxy),
                "Area (%)": d.area_percent,
                "Module": d.module,
            }
            for d in result.detections
        ]
        st.dataframe(pd.DataFrame(rows), use_container_width=True, hide_index=True)
    else:
        st.info("No confirmed defects above the active confidence threshold.")

    if result.borderline_detections:
        with st.expander(f"Borderline Detections ({len(result.borderline_detections)})"):
            b_rows = [
                {
                    "ID": d.defect_id,
                    "Defect Type": d.defect_type,
                    "Confidence (%)": round(d.confidence * 100.0, 2),
                    "Bounding Box": str(d.bbox_xyxy),
                }
                for d in result.borderline_detections
            ]
            st.dataframe(pd.DataFrame(b_rows), use_container_width=True, hide_index=True)

    st.subheader("Export Artifacts")
    dl1, dl2, dl3 = st.columns(3)
    stem = Path(source_name).stem
    if result.annotated_image_rgb is not None:
        dl1.download_button(
            "Download Annotated Image (PNG)",
            data=_image_rgb_to_png_bytes(result.annotated_image_rgb),
            file_name=f"{stem}_inspected.png",
            mime="image/png",
            use_container_width=True,
        )
    dl2.download_button(
        "Download Report (JSON)",
        data=result.to_json(),
        file_name=f"{stem}_inspection_report.json",
        mime="application/json",
        use_container_width=True,
    )
    dl3.download_button(
        "Download Report (CSV)",
        data=result.to_csv(),
        file_name=f"{stem}_inspection_report.csv",
        mime="text/csv",
        use_container_width=True,
    )


def main() -> None:
    cfg = load_config()
    weights_path = resolve_path(cfg["paths"]["best_weights"])
    samples_dir = resolve_path(cfg["paths"]["samples_dir"])
    metrics_dir = resolve_path(cfg["paths"]["metrics_dir"])
    reports_dir = resolve_path(cfg["paths"]["reports_dir"])
    hw = detect_hardware()

    st.sidebar.title("Keyboard Visual QC")
    st.sidebar.caption("AI Manufacturing Inspection Prototype")

    page = st.sidebar.radio(
        "Navigation",
        ["Image Inspection", "Live / Snapshot Camera", "Model & Evaluation", "System Architecture"],
    )

    st.sidebar.divider()
    st.sidebar.subheader("Inspection Controls")
    conf_thr = st.sidebar.slider(
        "Confidence Threshold",
        min_value=0.05,
        max_value=0.95,
        value=float(cfg["inference"].get("default_conf", 0.25)),
        step=0.05,
        help="Lower threshold increases recall (fewer missed defects) at the cost of more false positives.",
    )
    rev_low = st.sidebar.slider(
        "Review Band Lower Bound",
        min_value=0.05,
        max_value=0.50,
        value=min(float(cfg["inference"].get("review_conf_low", 0.15)), conf_thr),
        step=0.05,
        help="Detections between this bound and the confidence threshold trigger REVIEW status.",
    )

    st.sidebar.divider()
    st.sidebar.subheader("Model Information")
    weights_ready = weights_path.exists()
    if weights_ready:
        st.sidebar.success("Model Weights: Ready (`models/best.pt`)")
    else:
        st.sidebar.error("Model Weights: Not found (`models/best.pt`)")
    st.sidebar.markdown(
        f"""
        - **Architecture:** YOLOv8n (`imgsz={cfg['training'].get('imgsz', 960)}`)
        - **Active Defect:** `missing-key`
        - **Wide Tiling:** `{'Enabled' if cfg['inference'].get('tiling', {}).get('enabled', True) else 'Disabled'}`
        - **Device:** `{hw['gpu_name'] or 'CPU'} ({hw['device']})`
        """
    )

    if page == "Image Inspection":
        st.title("Keyboard Defect Inspection")
        st.caption("Upload a keyboard photograph or test using a sample holdout image.")

        if not weights_ready:
            st.error(
                f"Trained weights not found at `{weights_path}`. Run `python -m src.train` "
                "or place `best.pt` trained in Colab inside `models/`."
            )
            return

        pipeline = get_pipeline(str(weights_path))
        sample_files = (
            sorted(p for p in samples_dir.iterdir() if p.is_file() and p.suffix.lower() in {".jpg", ".jpeg", ".png"})
            if samples_dir.exists()
            else []
        )

        src_mode = st.radio(
            "Input Source",
            ["Upload Keyboard Image", "Use Sample Test Image"],
            horizontal=True,
        )

        image_source = None
        source_name = "keyboard.png"
        if src_mode == "Upload Keyboard Image":
            uploaded = st.file_uploader(
                "Upload keyboard photograph (JPG, JPEG, PNG)",
                type=["jpg", "jpeg", "png"],
            )
            if uploaded is not None:
                image_source = uploaded.getvalue()
                source_name = uploaded.name
        else:
            if not sample_files:
                st.warning("No sample images found in `data/samples/`. Run `python -m src.clean_dataset`.")
            else:
                chosen = st.selectbox("Select sample test image", [p.name for p in sample_files])
                sample_path = samples_dir / chosen
                image_source = sample_path
                source_name = sample_path.name

        if image_source is not None:
            from src.preprocess import load_image_rgb

            orig_rgb = load_image_rgb(image_source)
            result = pipeline.inspect(
                orig_rgb,
                conf_threshold=conf_thr,
                review_conf_low=min(rev_low, conf_thr),
            )
            _render_inspection_result(orig_rgb, result, source_name)

    elif page == "Live / Snapshot Camera":
        st.title("Camera Inspection")
        st.caption("Capture a snapshot directly in the browser or launch the OpenCV real-time inspection feed.")

        if not weights_ready:
            st.error("Trained weights `models/best.pt` are required before running camera inspection.")
            return

        pipeline = get_pipeline(str(weights_path))
        cam_photo = st.camera_input("Capture Keyboard Photo")
        if cam_photo is not None:
            from src.preprocess import load_image_rgb

            orig_rgb = load_image_rgb(cam_photo.getvalue())
            result = pipeline.inspect(
                orig_rgb,
                conf_threshold=conf_thr,
                review_conf_low=min(rev_low, conf_thr),
            )
            _render_inspection_result(orig_rgb, result, "webcam_snapshot.png")

        st.divider()
        st.subheader("Local OpenCV Real-Time Webcam Mode")
        st.markdown(
            "For continuous FPS overlay and keyboard-triggered frame capture (`S` to save, `Q`/`ESC` to quit), "
            "run the local OpenCV camera module from your terminal:"
        )
        st.code(
            ".venv\\Scripts\\python.exe -m src.camera --list\n"
            f".venv\\Scripts\\python.exe -m src.camera --camera 0 --conf {conf_thr:.2f}",
            language="powershell",
        )

    elif page == "Model & Evaluation":
        st.title("Dataset & Model Evaluation")
        eval_json = metrics_dir / "evaluation_report.json"
        if eval_json.exists():
            data = json.loads(eval_json.read_text(encoding="utf-8"))
            st.subheader("Validation vs. Independent Holdout Test Metrics")
            m_df = pd.DataFrame([data["val_metrics"], data["test_metrics"]])[
                ["split", "precision", "recall", "f1_score", "map50", "map50_95"]
            ]
            st.dataframe(m_df, use_container_width=True, hide_index=True)

            st.subheader("Test Split Confidence-Threshold Sweep")
            st.dataframe(pd.DataFrame(data["test_threshold_sweep"]), use_container_width=True, hide_index=True)

            lat = data["latency_test_split"]
            st.info(
                f"Test-split speed ({lat['num_images']} images): "
                f"Mean **{lat['mean_ms']} ms/image** (**{lat['fps']} FPS**), P95 **{lat['p95_ms']} ms**."
            )

            sweep_plot = Path(data.get("threshold_sweep_plot", ""))
            cm_plot = metrics_dir / "eval" / "yolo_test" / "confusion_matrix.png"
            p1, p2 = st.columns(2)
            if sweep_plot.exists():
                p1.image(str(sweep_plot), caption="Precision / Recall / F1 vs Confidence Threshold", use_container_width=True)
            if cm_plot.exists():
                p2.image(str(cm_plot), caption="Holdout Test Confusion Matrix", use_container_width=True)

            st.warning(
                "Scope limitation: Evaluation reflects the holdout split of the single-keyboard Roboflow dataset "
                "without defect-free negative samples. Do not equate this with real-world factory accuracy."
            )
        else:
            st.info("No evaluation report found yet. Run `python -m src.evaluate`.")

        insp_md = reports_dir / "dataset_inspection_report.md"
        if insp_md.exists():
            with st.expander("Dataset Inspection Report"):
                st.markdown(insp_md.read_text(encoding="utf-8"))

    else:
        st.title("System Architecture & Extensibility")
        st.markdown(
            """
            The inspection engine uses a modular `BaseInspectionModule` + `InspectionPipeline` pattern so
            additional visual and functional checks can be added without rewriting the UI or reporting layer.

            | Module | Target Defects | Status |
            |---|---|---|
            | **YOLOv8n Object Detector** (`src/predict.py`) | `missing-key` | **Active (Prototype v0.1)** |
            | **Multi-class Defect YOLO** | `damaged-keycap`, `scratch-crack`, `surface-discoloration` | Planned |
            | **OCR & Layout Verification** | `misplaced-keycap`, `incorrect-character`, `rotated-keycap` | Planned |
            | **Unsupervised Anomaly Detection (PatchCore / EfficientAD)** | `unknown-anomaly` | Planned |
            | **OpenCV Geometric Inspection** | Key spacing, skew, alignment | Planned |
            | **USB HID Functional Test** | Electrical key switch actuation | Planned (separate station) |
            """
        )


if __name__ == "__main__":
    main()
