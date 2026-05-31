from collections import defaultdict
from typing import List

import cv2
import numpy as np

from app.detector import DetectionResult
from app.schemas import BoundingBox, Detection, DetectionSummary

PALETTE = [
    (255, 56, 56), (255, 157, 151), (255, 112, 31), (255, 178, 29),
    (207, 210, 49), (72, 249, 10), (146, 204, 23), (61, 219, 134),
    (26, 147, 52), (0, 212, 187), (44, 153, 168), (0, 194, 255),
    (52, 69, 147), (100, 115, 255), (0, 24, 236), (132, 56, 255),
    (82, 0, 133), (203, 56, 255), (255, 149, 200), (255, 55, 199),
]


def color_for_label(label: str) -> tuple:
    return PALETTE[hash(label) % len(PALETTE)]


def draw_detections(image: np.ndarray, detections: List[DetectionResult]) -> np.ndarray:
    annotated = image.copy()
    for det in detections:
        x1, y1, x2, y2 = [int(c) for c in det.box]
        color = color_for_label(det.label)
        cv2.rectangle(annotated, (x1, y1), (x2, y2), color, 2)
        label_text = f"{det.label} {det.confidence:.2f}"
        (text_w, text_h), baseline = cv2.getTextSize(
            label_text, cv2.FONT_HERSHEY_SIMPLEX, 0.55, 1
        )
        cv2.rectangle(annotated, (x1, y1 - text_h - baseline - 4), (x1 + text_w, y1), color, -1)
        cv2.putText(
            annotated, label_text, (x1, y1 - baseline - 2),
            cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 1, cv2.LINE_AA
        )
    return annotated


def encode_image(image: np.ndarray, fmt: str = ".jpg") -> bytes:
    _, buf = cv2.imencode(fmt, image)
    return buf.tobytes()


def build_summary(detections: List[DetectionResult]) -> List[DetectionSummary]:
    counts: dict = defaultdict(list)
    for d in detections:
        counts[d.label].append(d.confidence)
    return [
        DetectionSummary(
            label=label,
            count=len(confs),
            avg_confidence=round(sum(confs) / len(confs), 4),
        )
        for label, confs in sorted(counts.items())
    ]


def detections_to_schema(detections: List[DetectionResult]) -> List[Detection]:
    return [
        Detection(
            label=d.label,
            confidence=d.confidence,
            box=BoundingBox(x1=d.box[0], y1=d.box[1], x2=d.box[2], y2=d.box[3]),
        )
        for d in detections
    ]
