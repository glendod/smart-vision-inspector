import csv
import io
import json
import tempfile
from contextlib import asynccontextmanager
from typing import List, Optional

import cv2
from fastapi import FastAPI, File, HTTPException, Query, UploadFile
from fastapi.responses import JSONResponse, Response, StreamingResponse

from app.detector import Detector
from app.schemas import ClassesResponse, DetectionResponse
from app.utils import build_summary, detections_to_schema, draw_detections, encode_image

detector: Detector = None


@asynccontextmanager
async def lifespan(app: FastAPI):
    global detector
    detector = Detector()
    yield


app = FastAPI(
    title="Smart Vision Inspector",
    description="Real-time object detection API powered by YOLOv8",
    version="1.0.0",
    lifespan=lifespan,
)


@app.get("/classes", response_model=ClassesResponse, tags=["info"])
def get_classes():
    """Return all class names the model can detect."""
    return ClassesResponse(classes=detector.available_classes)


@app.post("/detect/image", response_model=DetectionResponse, tags=["detection"])
async def detect_image(
    file: UploadFile = File(...),
    confidence: float = Query(0.25, ge=0.0, le=1.0, description="Confidence threshold"),
    classes: Optional[str] = Query(None, description="Comma-separated class filter, e.g. 'person,car'"),
):
    """Upload an image and receive detection results as JSON."""
    if not file.content_type.startswith("image/"):
        raise HTTPException(status_code=400, detail="File must be an image.")

    class_filter = [c.strip() for c in classes.split(",")] if classes else None
    image_bytes = await file.read()
    detections, image, elapsed_ms = detector.detect_from_bytes(image_bytes, confidence, class_filter)

    h, w = image.shape[:2]
    return DetectionResponse(
        detections=detections_to_schema(detections),
        summary=build_summary(detections),
        total_objects=len(detections),
        inference_ms=elapsed_ms,
        image_width=w,
        image_height=h,
    )


@app.post("/detect/image/annotated", tags=["detection"])
async def detect_image_annotated(
    file: UploadFile = File(...),
    confidence: float = Query(0.25, ge=0.0, le=1.0),
    classes: Optional[str] = Query(None),
):
    """Upload an image and receive an annotated image with bounding boxes drawn."""
    if not file.content_type.startswith("image/"):
        raise HTTPException(status_code=400, detail="File must be an image.")

    class_filter = [c.strip() for c in classes.split(",")] if classes else None
    image_bytes = await file.read()
    detections, image, _ = detector.detect_from_bytes(image_bytes, confidence, class_filter)

    annotated = draw_detections(image, detections)
    return Response(content=encode_image(annotated), media_type="image/jpeg")


@app.post("/detect/image/export", tags=["detection"])
async def detect_image_export(
    file: UploadFile = File(...),
    confidence: float = Query(0.25, ge=0.0, le=1.0),
    classes: Optional[str] = Query(None),
    format: str = Query("json", description="Export format: json or csv"),
):
    """Detect objects and export results as JSON or CSV."""
    if not file.content_type.startswith("image/"):
        raise HTTPException(status_code=400, detail="File must be an image.")
    if format not in ("json", "csv"):
        raise HTTPException(status_code=400, detail="Format must be 'json' or 'csv'.")

    class_filter = [c.strip() for c in classes.split(",")] if classes else None
    image_bytes = await file.read()
    detections, image, elapsed_ms = detector.detect_from_bytes(image_bytes, confidence, class_filter)
    h, w = image.shape[:2]

    if format == "json":
        data = {
            "total_objects": len(detections),
            "inference_ms": elapsed_ms,
            "image_width": w,
            "image_height": h,
            "detections": [
                {"label": d.label, "confidence": d.confidence, "box": d.box}
                for d in detections
            ],
        }
        return Response(
            content=json.dumps(data, indent=2),
            media_type="application/json",
            headers={"Content-Disposition": "attachment; filename=detections.json"},
        )

    output = io.StringIO()
    writer = csv.writer(output)
    writer.writerow(["label", "confidence", "x1", "y1", "x2", "y2"])
    for d in detections:
        writer.writerow([d.label, d.confidence, *d.box])
    return Response(
        content=output.getvalue(),
        media_type="text/csv",
        headers={"Content-Disposition": "attachment; filename=detections.csv"},
    )


@app.post("/detect/video", tags=["detection"])
async def detect_video(
    file: UploadFile = File(...),
    confidence: float = Query(0.25, ge=0.0, le=1.0),
    classes: Optional[str] = Query(None),
):
    """Upload a video and receive an annotated video with bounding boxes."""
    if not file.content_type.startswith("video/"):
        raise HTTPException(status_code=400, detail="File must be a video.")

    class_filter = [c.strip() for c in classes.split(",")] if classes else None
    video_bytes = await file.read()

    with tempfile.NamedTemporaryFile(suffix=".mp4", delete=False) as tmp_in:
        tmp_in.write(video_bytes)
        tmp_in_path = tmp_in.name

    cap = cv2.VideoCapture(tmp_in_path)
    if not cap.isOpened():
        raise HTTPException(status_code=400, detail="Could not open video file.")

    fps = cap.get(cv2.CAP_PROP_FPS) or 25
    w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

    with tempfile.NamedTemporaryFile(suffix=".mp4", delete=False) as tmp_out:
        tmp_out_path = tmp_out.name

    writer = cv2.VideoWriter(tmp_out_path, cv2.VideoWriter_fourcc(*"mp4v"), fps, (w, h))

    while True:
        ret, frame = cap.read()
        if not ret:
            break
        detections, _ = detector.detect(frame, confidence, class_filter)
        annotated = draw_detections(frame, detections)
        writer.write(annotated)

    cap.release()
    writer.release()

    with open(tmp_out_path, "rb") as f:
        video_data = f.read()

    return Response(
        content=video_data,
        media_type="video/mp4",
        headers={"Content-Disposition": "attachment; filename=annotated.mp4"},
    )


def generate_stream(confidence: float, class_filter: List[str]):
    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        return

    try:
        while True:
            ret, frame = cap.read()
            if not ret:
                break
            detections, _ = detector.detect(frame, confidence, class_filter)
            annotated = draw_detections(frame, detections)
            _, buf = cv2.imencode(".jpg", annotated)
            frame_bytes = buf.tobytes()
            yield (
                b"--frame\r\nContent-Type: image/jpeg\r\n\r\n"
                + frame_bytes
                + b"\r\n"
            )
    finally:
        cap.release()


@app.get("/stream", tags=["detection"])
def webcam_stream(
    confidence: float = Query(0.25, ge=0.0, le=1.0),
    classes: Optional[str] = Query(None),
):
    """MJPEG stream from the default webcam with real-time detections."""
    class_filter = [c.strip() for c in classes.split(",")] if classes else None
    return StreamingResponse(
        generate_stream(confidence, class_filter),
        media_type="multipart/x-mixed-replace; boundary=frame",
    )
