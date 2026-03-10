"""YOLO-based object detection for game elements."""

import logging
from typing import List, Optional

import numpy as np

from gameml.types import BoundingBox

logger = logging.getLogger(__name__)


class YOLODetector:
    """Wraps Ultralytics YOLO model for game element detection."""

    def __init__(
        self,
        model_path: str = "models/yolov8n.pt",
        confidence: float = 0.5,
        iou_threshold: float = 0.45,
        device: str = "cuda",
    ):
        self.model_path = model_path
        self.confidence = confidence
        self.iou_threshold = iou_threshold
        self.device = device
        self.model = None
        self.class_names = {}

    def load(self):
        """Load the YOLO model."""
        from ultralytics import YOLO

        self.model = YOLO(self.model_path)
        self.model.to(self.device)
        self.class_names = self.model.names
        logger.info(f"YOLO model loaded: {self.model_path} on {self.device}")
        logger.info(f"Classes: {self.class_names}")

    def detect(self, frame: np.ndarray) -> List[BoundingBox]:
        """Run detection on a frame.

        Args:
            frame: BGR numpy array (H, W, 3).

        Returns:
            List of BoundingBox detections.
        """
        if self.model is None:
            self.load()

        results = self.model(
            frame,
            conf=self.confidence,
            iou=self.iou_threshold,
            verbose=False,
        )

        boxes = []
        for result in results:
            for box in result.boxes:
                xyxy = box.xyxy[0].cpu().numpy()
                conf = float(box.conf[0])
                cls_id = int(box.cls[0])
                cls_name = self.class_names.get(cls_id, str(cls_id))

                boxes.append(BoundingBox(
                    x1=float(xyxy[0]),
                    y1=float(xyxy[1]),
                    x2=float(xyxy[2]),
                    y2=float(xyxy[3]),
                    confidence=conf,
                    class_id=cls_id,
                    class_name=cls_name,
                ))

        return boxes

    def annotate(self, frame: np.ndarray, detections: List[BoundingBox]) -> np.ndarray:
        """Draw bounding boxes on frame for visualization."""
        import cv2

        annotated = frame.copy()
        for det in detections:
            x1, y1 = int(det.x1), int(det.y1)
            x2, y2 = int(det.x2), int(det.y2)

            color = self._class_color(det.class_id)
            cv2.rectangle(annotated, (x1, y1), (x2, y2), color, 2)

            label = f"{det.class_name} {det.confidence:.2f}"
            (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 1)
            cv2.rectangle(annotated, (x1, y1 - th - 4), (x1 + tw, y1), color, -1)
            cv2.putText(annotated, label, (x1, y1 - 2),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)

        return annotated

    @staticmethod
    def _class_color(class_id: int) -> tuple:
        """Generate a consistent color for a class ID."""
        colors = [
            (0, 255, 0), (255, 0, 0), (0, 0, 255), (255, 255, 0),
            (255, 0, 255), (0, 255, 255), (128, 255, 0), (255, 128, 0),
        ]
        return colors[class_id % len(colors)]
