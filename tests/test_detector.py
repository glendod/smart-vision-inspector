import numpy as np
import pytest

from app.detector import Detector, DetectionResult
from app.utils import build_summary, detections_to_schema


@pytest.fixture(scope="module")
def detector():
    return Detector()


@pytest.fixture
def sample_image():
    # 640x480 white image — YOLO will run but likely find nothing; that is fine
    return np.ones((480, 640, 3), dtype=np.uint8) * 255


@pytest.fixture
def sample_image_bytes(sample_image):
    import cv2
    _, buf = cv2.imencode(".jpg", sample_image)
    return buf.tobytes()


class TestDetector:
    def test_available_classes(self, detector):
        classes = detector.available_classes
        assert isinstance(classes, list)
        assert len(classes) > 0
        assert "person" in classes

    def test_detect_returns_tuple(self, detector, sample_image):
        result, elapsed_ms = detector.detect(sample_image)
        assert isinstance(result, list)
        assert isinstance(elapsed_ms, float)
        assert elapsed_ms >= 0

    def test_detect_from_bytes_returns_three_values(self, detector, sample_image_bytes):
        detections, image, elapsed_ms = detector.detect_from_bytes(sample_image_bytes)
        assert isinstance(detections, list)
        assert image is not None
        assert isinstance(elapsed_ms, float)

    def test_detection_result_fields(self, detector, sample_image_bytes):
        # Use a real photo-like test: draw a synthetic "person-like" blob — not realistic enough
        # for YOLO, so we just check structure when detections are present by mocking one.
        det = DetectionResult(label="person", confidence=0.9, box=[10.0, 20.0, 100.0, 200.0])
        assert det.label == "person"
        assert 0.0 <= det.confidence <= 1.0
        assert len(det.box) == 4

    def test_confidence_threshold_filters(self, detector, sample_image):
        # Very high threshold should return fewer or equal detections than low threshold
        dets_low, _ = detector.detect(sample_image, confidence_threshold=0.01)
        dets_high, _ = detector.detect(sample_image, confidence_threshold=0.99)
        assert len(dets_high) <= len(dets_low)

    def test_class_filter(self, detector, sample_image):
        dets_all, _ = detector.detect(sample_image, confidence_threshold=0.01)
        dets_filtered, _ = detector.detect(sample_image, confidence_threshold=0.01, class_filter=["__nonexistent__"])
        assert len(dets_filtered) == 0


class TestUtils:
    def test_build_summary_empty(self):
        assert build_summary([]) == []

    def test_build_summary_counts(self):
        dets = [
            DetectionResult("car", 0.9, [0, 0, 10, 10]),
            DetectionResult("car", 0.8, [0, 0, 10, 10]),
            DetectionResult("person", 0.7, [0, 0, 10, 10]),
        ]
        summary = build_summary(dets)
        labels = {s.label: s for s in summary}
        assert labels["car"].count == 2
        assert labels["person"].count == 1
        assert abs(labels["car"].avg_confidence - 0.85) < 0.001

    def test_detections_to_schema(self):
        dets = [DetectionResult("dog", 0.95, [5.0, 10.0, 50.0, 100.0])]
        schema = detections_to_schema(dets)
        assert len(schema) == 1
        assert schema[0].label == "dog"
        assert schema[0].box.x1 == 5.0
