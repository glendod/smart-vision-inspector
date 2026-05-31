import io
import json
from pathlib import Path

import cv2
import numpy as np
import requests
import streamlit as st
from PIL import Image

API_URL = "http://localhost:8000"

st.set_page_config(
    page_title="Smart Vision Inspector",
    page_icon="🔍",
    layout="wide",
)

st.title("Smart Vision Inspector")
st.caption("Real-time object detection powered by YOLOv8 · [API Docs](http://localhost:8000/docs)")

# ── Sidebar controls ──────────────────────────────────────────────────────────
with st.sidebar:
    st.header("Settings")

    confidence = st.slider("Confidence threshold", 0.05, 1.0, 0.25, 0.05)

    try:
        resp = requests.get(f"{API_URL}/classes", timeout=3)
        all_classes = resp.json()["classes"]
    except Exception:
        all_classes = []
        st.warning("API not reachable — start the backend first.")

    class_filter = st.multiselect(
        "Filter classes (leave empty = all)",
        options=sorted(all_classes),
    )

    mode = st.radio("Input mode", ["Image upload", "Video upload", "Webcam stream"])

classes_param = ",".join(class_filter) if class_filter else None
params = {"confidence": confidence}
if classes_param:
    params["classes"] = classes_param


# ── Image upload ──────────────────────────────────────────────────────────────
if mode == "Image upload":
    uploaded = st.file_uploader("Upload an image", type=["jpg", "jpeg", "png", "bmp", "webp"])

    if uploaded:
        col_orig, col_ann = st.columns(2)
        with col_orig:
            st.subheader("Original")
            st.image(uploaded, use_container_width=True)

        with st.spinner("Running detection..."):
            files = {"file": (uploaded.name, uploaded.getvalue(), uploaded.type)}

            ann_resp = requests.post(
                f"{API_URL}/detect/image/annotated", files=files, params=params
            )
            json_resp = requests.post(
                f"{API_URL}/detect/image",
                files={"file": (uploaded.name, uploaded.getvalue(), uploaded.type)},
                params=params,
            )

        if ann_resp.ok and json_resp.ok:
            with col_ann:
                st.subheader("Detected")
                st.image(ann_resp.content, use_container_width=True)

            data = json_resp.json()

            st.divider()
            m1, m2, m3 = st.columns(3)
            m1.metric("Objects detected", data["total_objects"])
            m2.metric("Inference time", f"{data['inference_ms']} ms")
            m3.metric("Image size", f"{data['image_width']}×{data['image_height']} px")

            if data["summary"]:
                st.subheader("Detection summary")
                st.dataframe(
                    data["summary"],
                    column_config={
                        "label": "Class",
                        "count": "Count",
                        "avg_confidence": st.column_config.NumberColumn("Avg confidence", format="%.3f"),
                    },
                    hide_index=True,
                    use_container_width=True,
                )

            st.subheader("Export results")
            col_j, col_c = st.columns(2)
            with col_j:
                json_dl = requests.post(
                    f"{API_URL}/detect/image/export",
                    files={"file": (uploaded.name, uploaded.getvalue(), uploaded.type)},
                    params={**params, "format": "json"},
                )
                st.download_button("Download JSON", json_dl.content, "detections.json", "application/json")
            with col_c:
                csv_dl = requests.post(
                    f"{API_URL}/detect/image/export",
                    files={"file": (uploaded.name, uploaded.getvalue(), uploaded.type)},
                    params={**params, "format": "csv"},
                )
                st.download_button("Download CSV", csv_dl.content, "detections.csv", "text/csv")
        else:
            st.error(f"Detection failed: {ann_resp.text or json_resp.text}")


# ── Video upload ──────────────────────────────────────────────────────────────
elif mode == "Video upload":
    uploaded = st.file_uploader("Upload a video", type=["mp4", "avi", "mov", "mkv"])

    if uploaded:
        st.video(uploaded)
        if st.button("Run detection on video"):
            with st.spinner("Processing video — this may take a moment..."):
                files = {"file": (uploaded.name, uploaded.getvalue(), uploaded.type)}
                resp = requests.post(f"{API_URL}/detect/video", files=files, params=params, timeout=300)

            if resp.ok:
                st.success("Done! Download the annotated video below.")
                st.download_button("Download annotated video", resp.content, "annotated.mp4", "video/mp4")
            else:
                st.error(f"Video processing failed: {resp.text}")


# ── Webcam stream ─────────────────────────────────────────────────────────────
elif mode == "Webcam stream":
    stream_url = f"{API_URL}/stream?confidence={confidence}"
    if classes_param:
        stream_url += f"&classes={classes_param}"

    st.info(
        "The webcam stream is served as an MJPEG feed from the backend. "
        "Open the URL below directly in your browser, or view it in the frame below."
    )
    st.code(stream_url)
    st.image(stream_url, caption="Live webcam feed with detections", use_container_width=True)
