from typing import List, Optional

from pydantic import BaseModel, Field


class BoundingBox(BaseModel):
    x1: float
    y1: float
    x2: float
    y2: float


class Detection(BaseModel):
    label: str
    confidence: float = Field(ge=0.0, le=1.0)
    box: BoundingBox


class DetectionSummary(BaseModel):
    label: str
    count: int
    avg_confidence: float


class DetectionResponse(BaseModel):
    detections: List[Detection]
    summary: List[DetectionSummary]
    total_objects: int
    inference_ms: float
    image_width: int
    image_height: int


class ClassesResponse(BaseModel):
    classes: List[str]


class ErrorResponse(BaseModel):
    detail: str
