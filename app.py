"""Streamlit monitoring dashboard for Guardex AI Conveyor Belt Monitoring System."""

from __future__ import annotations

import json
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import cv2
import streamlit as st

from src.calibration import load_calibration_profile, uncalibrated_profile
from src.config import ensure_ultralytics_config_dir, load_config
from src.pipeline import FramePipelineResult, run_pipeline

ensure_ultralytics_config_dir()

st.set_page_config(page_title="Guardex AI — Conveyor Monitor", layout="wide")
st.title("Guardex AI — Real-Time Conveyor Belt Monitoring")

cfg = load_config()
input_dir = Path(cfg["video"]["input_dir"])
available_videos = sorted(input_dir.glob("*.mp4")) if input_dir.exists() else []
available_models = sorted(Path("models").glob("*.pt")) if Path("models").exists() else []

with st.sidebar:
    st.header("Pipeline Controls")
    video_source = st.radio("Video source", ["Workspace video", "Upload MP4"])
    selected_video_path: Path | None = None
    if video_source == "Workspace video":
        if available_videos:
            selected_video_path = st.selectbox(
                "Select video", available_videos, format_func=lambda p: p.name
            )
        else:
            st.warning("No .mp4 files found in data/videos/input/")
    else:
        uploaded = st.file_uploader("Upload conveyor video", type=["mp4", "avi", "mov"])
        if uploaded is not None:
            tmp = tempfile.NamedTemporaryFile(delete=False, suffix=Path(uploaded.name).suffix)
            tmp.write(uploaded.read())
            tmp.flush()
            selected_video_path = Path(tmp.name)

    model_options = [str(p) for p in available_models] or ["models/yolo11n.pt"]
    selected_model = st.selectbox("YOLO weights", model_options)
    det_mode = st.selectbox("Detector mode", ["hybrid", "yolo"], index=0)
    conf_thresh = st.slider("Confidence threshold", 0.10, 0.85, float(cfg["detection"]["confidence_threshold"]), 0.05)
    sample_stride = st.slider("Frame stride", 1, 6, 2, 1)

    st.subheader("Counting Line & Direction")
    line_y = st.slider("Counting line Y (normalized)", 0.25, 0.90, float(cfg["counting"]["line_start_norm"][1]), 0.02)
    direction = st.selectbox("Counting direction", ["up", "down", "both"], index=0)

    st.subheader("Calibration")
    calib_path = Path(cfg["calibration"]["profile_path"])
    calib_profile = load_calibration_profile(calib_path) if calib_path.exists() else uncalibrated_profile()
    if calib_profile.calibrated:
        st.success("Homography calibrated (reporting cm/s)")
    else:
        st.info("Uncalibrated profile: reporting px/s (never fabricated cm/s)")

    run_btn = st.button("Start Processing", type="primary", use_container_width=True)

col_video, col_metrics = st.columns([2, 1])
frame_slot = col_video.empty()

with col_metrics:
    m_count = st.empty()
    m_belt = st.empty()
    m_fps = st.empty()
    m_classes = st.empty()
    m_speeds = st.empty()

if run_btn:
    if selected_video_path is None or not selected_video_path.exists():
        st.error("Please select or upload a valid video file.")
    else:
        run_cfg = json.loads(json.dumps(cfg))
        run_cfg["detection"]["model_path"] = selected_model
        run_cfg["detection"]["mode"] = det_mode
        run_cfg["detection"]["confidence_threshold"] = conf_thresh
        run_cfg["counting"]["line_start_norm"][1] = line_y
        run_cfg["counting"]["line_end_norm"][1] = line_y
        run_cfg["counting"]["direction"] = direction

        out_dir = Path("outputs/dashboard_runs")
        out_video = out_dir / f"{selected_video_path.stem}_annotated.mp4"
        out_csv = out_dir / f"{selected_video_path.stem}_metrics.csv"
        out_json = out_dir / f"{selected_video_path.stem}_summary.json"

        def on_frame(res: FramePipelineResult) -> None:
            rgb = cv2.cvtColor(res.annotated_frame, cv2.COLOR_BGR2RGB)
            frame_slot.image(rgb, channels="RGB", caption=f"Frame #{res.frame_idx} ({res.timestamp_s:.2f}s)")
            m_count.metric("Total Objects Passed", res.total_count)
            belt_val = f"{res.belt_estimate.speed:.2f} {res.belt_estimate.unit}" if res.belt_estimate.speed is not None else "N/A"
            m_belt.metric(
                f"Belt Speed [{res.belt_estimate.state}]",
                belt_val,
                delta=f"conf {res.belt_estimate.confidence:.2f}",
            )
            m_fps.metric("Processing FPS", f"{res.processing_fps:.1f}", delta=f"{res.latency_ms:.0f} ms")
            if res.per_class_counts:
                m_classes.write({"Per-class counts": res.per_class_counts})
            valid_spds = {
                f"ID {tid}": f"{s.speed:.2f} {s.unit}"
                for tid, s in res.object_speeds.items()
                if s.valid and s.speed is not None
            }
            if valid_spds:
                m_speeds.write({"Active object speeds": valid_spds})

        with st.spinner("Running conveyor monitoring pipeline..."):
            summary = run_pipeline(
                video_path=selected_video_path,
                cfg=run_cfg,
                output_video_path=out_video,
                output_metrics_csv=out_csv,
                output_summary_json=out_json,
                sample_stride=sample_stride,
                calibration=calib_profile,
                frame_callback=on_frame,
            )

        st.success("Processing complete!")
        st.download_button("Download Summary JSON", data=json.dumps(summary, indent=2), file_name=out_json.name)
        if out_csv.exists():
            st.download_button("Download Metrics CSV", data=out_csv.read_bytes(), file_name=out_csv.name)
