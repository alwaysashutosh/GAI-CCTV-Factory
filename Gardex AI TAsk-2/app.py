"""Optional Phase 11 Streamlit interface for classical CV fruit detection."""

from __future__ import annotations

import cv2
import numpy as np
import pandas as pd
import streamlit as st

from src.detection import detect_fruits_in_image

st.set_page_config(page_title="Classical CV Fruit Detector", layout="wide")
st.title("Classical Computer Vision Fruit Detection (Apples & Oranges)")
st.caption(
    "Pure Python + OpenCV pipeline (HSV/LAB masking, morphology, distance transform, "
    "watershed, and rule-based classification — no YOLO or neural networks)."
)

uploaded = st.file_uploader(
    "Upload a still image containing apples and/or oranges",
    type=["png", "jpg", "jpeg", "bmp", "webp"],
)
col_opt1, col_opt2 = st.columns(2)
with col_opt1:
    include_green = st.checkbox(
        "Enable optional green-apple colour rule",
        value=False,
        help="Adds green HSV/LAB apple detection on top of the red-apple & orange baseline.",
    )
with col_opt2:
    show_masks = st.checkbox("Show intermediate cleaned masks", value=False)

if uploaded is not None:
    raw_bytes = np.frombuffer(uploaded.read(), dtype=np.uint8)
    bgr = cv2.imdecode(raw_bytes, cv2.IMREAD_COLOR)
    if bgr is None or bgr.size == 0:
        st.error("Could not decode the uploaded image with OpenCV.")
    else:
        result = detect_fruits_in_image(
            bgr,
            image_name=uploaded.name,
            include_green_apples=include_green,
        )

        m1, m2, m3, m4, m5 = st.columns(5)
        m1.metric("Apples", result.apple_count)
        m2.metric("Oranges", result.orange_count)
        m3.metric("Total Fruits", result.total_fruit_count)
        m4.metric("Unknown", result.unknown_count)
        m5.metric("Time (ms)", f"{result.processing_time_ms:.1f}")

        left, right = st.columns(2)
        with left:
            st.subheader("Original Image")
            st.image(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB), use_container_width=True)
        with right:
            st.subheader("Annotated Detections")
            st.image(
                cv2.cvtColor(result.annotated_bgr, cv2.COLOR_BGR2RGB),
                use_container_width=True,
            )

        if result.detections:
            st.subheader("Detection Details")
            st.dataframe(pd.DataFrame([d.to_record() for d in result.detections]))
        else:
            st.info("No accepted apple or orange detections found.")

        if show_masks:
            with st.expander("Intermediate Cleaned Masks", expanded=True):
                c1, c2, c3 = st.columns(3)
                c1.image(result.cleaned_masks.apple_mask, caption="Cleaned Apple Mask")
                c2.image(result.cleaned_masks.orange_mask, caption="Cleaned Orange Mask")
                c3.image(result.cleaned_masks.combined_mask, caption="Cleaned Combined Mask")
