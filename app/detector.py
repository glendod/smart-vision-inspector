import time
from pathlib import Path
from typing import List

import cv2
import numpy as np
from ultralytics import YOLO

MODEL_PATH = Path(__file__).parent.parent / "models" / "yolov8n.pt"


class DetectionResult:
    def __init__(self, label: str, confidence: float, box: List[float]):
        self.label = label
        self.confidence = round(confidence, 4)
        self.box = box  # [x1, y1, x2, y2]


class Detector:
    def __init__(self, model_path: str = str(MODEL_PATH)):
        self.model = YOLO(model_path)
        self.class_names = self.model.names

    def detect(
        self,
        image: np.ndarray,
        confidence_threshold: float = 0.25,
        class_filter: List[str] = None,
    ) -> tuple[List[DetectionResult], float]:
        start = time.perf_counter()
        results = self.model(image, conf=confidence_threshold, verbose=False)[0]
        elapsed_ms = (time.perf_counter() - start) * 1000

        detections = []
        for box in results.boxes:
            label = self.class_names[int(box.cls)]
            if class_filter and label not in class_filter:
                continue
            detections.append(
                DetectionResult(
                    label=label,
                    confidence=float(box.conf),
                    box=[round(float(c), 2) for c in box.xyxy[0]],
                )
            )

        return detections, round(elapsed_ms, 2)

    def detect_from_bytes(
        self,
        image_bytes: bytes,
        confidence_threshold: float = 0.25,
        class_filter: List[str] = None,
    ) -> tuple[List[DetectionResult], np.ndarray, float]:
        arr = np.frombuffer(image_bytes, np.uint8)
        image = cv2.imdecode(arr, cv2.IMREAD_COLOR)
        detections, elapsed_ms = self.detect(image, confidence_threshold, class_filter)
        return detections, image, elapsed_ms

    @property
    def available_classes(self) -> List[str]:
        return list(self.class_names.values())
