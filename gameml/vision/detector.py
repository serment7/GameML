"""YOLO-based object detection for game elements.

Supports SAHI-style sliced inference for detecting small objects
(e.g. Factorio items on belts, tiny entities when zoomed out).
"""

import logging
from typing import List, Optional, Tuple

import numpy as np

from gameml.types import BoundingBox

logger = logging.getLogger(__name__)

# Sliced inference defaults
DEFAULT_SLICE_SIZE = 640       # each tile is 640x640
DEFAULT_SLICE_OVERLAP = 0.2   # 20% overlap between tiles
DEFAULT_IMGSZ = 1280          # YOLO inference resolution (higher = better for small objects)


class YOLODetector:
    """Wraps Ultralytics YOLO model for game element detection.

    Supports two modes:
    - Standard: single-pass inference (fast, misses small objects)
    - Sliced (SAHI-style): splits frame into overlapping tiles,
      runs YOLO on each, merges results with NMS (slower, catches small objects)
    """

    def __init__(
        self,
        model_path: str = "models/yolov8n.pt",
        confidence: float = 0.3,
        iou_threshold: float = 0.45,
        device: str = "cuda",
        imgsz: int = DEFAULT_IMGSZ,
        use_slicing: bool = True,
        slice_size: int = DEFAULT_SLICE_SIZE,
        slice_overlap: float = DEFAULT_SLICE_OVERLAP,
    ):
        self.model_path = model_path
        self.confidence = confidence
        self.iou_threshold = iou_threshold
        self.device = device
        self.imgsz = imgsz
        self.use_slicing = use_slicing
        self.slice_size = slice_size
        self.slice_overlap = slice_overlap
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

    def hot_swap(self, new_model_path: str):
        """Hot-swap YOLO weights without stopping the detection loop.

        Loads the new model into memory first, then replaces the reference
        atomically. If loading fails, the old model stays active.
        """
        from ultralytics import YOLO

        logger.info(f"Hot-swapping YOLO model: {self.model_path} -> {new_model_path}")
        new_model = YOLO(new_model_path)
        new_model.to(self.device)

        # Atomic swap: Python GIL guarantees reference assignment is thread-safe
        self.model = new_model
        self.model_path = new_model_path
        self.class_names = new_model.names
        logger.info(f"YOLO hot-swap done. Classes: {self.class_names}")

    def detect(self, frame: np.ndarray) -> List[BoundingBox]:
        """Run detection on a frame.

        Uses sliced inference when enabled to catch small objects.
        Falls back to standard single-pass if slicing is disabled.

        Args:
            frame: BGR numpy array (H, W, 3).

        Returns:
            List of BoundingBox detections.
        """
        if self.model is None:
            self.load()

        if self.use_slicing:
            return self._detect_sliced(frame)
        return self._detect_single(frame)

    def _detect_single(self, frame: np.ndarray) -> List[BoundingBox]:
        """Standard single-pass YOLO inference."""
        results = self.model(
            frame,
            conf=self.confidence,
            iou=self.iou_threshold,
            imgsz=self.imgsz,
            verbose=False,
        )
        return self._parse_results(results)

    def _detect_sliced(self, frame: np.ndarray) -> List[BoundingBox]:
        """SAHI-style sliced inference for small object detection.

        1. Run full-frame pass at high resolution (catches large objects)
        2. Slice frame into overlapping tiles, run YOLO on each (catches small objects)
        3. Merge all detections and apply NMS to remove duplicates
        """
        h, w = frame.shape[:2]
        all_boxes: List[BoundingBox] = []

        # Pass 1: full-frame at high resolution (large objects, context)
        full_results = self.model(
            frame,
            conf=self.confidence,
            iou=self.iou_threshold,
            imgsz=self.imgsz,
            verbose=False,
        )
        all_boxes.extend(self._parse_results(full_results))

        # Pass 2: sliced tiles (small objects)
        stride = int(self.slice_size * (1 - self.slice_overlap))
        for y0 in range(0, h, stride):
            for x0 in range(0, w, stride):
                x1 = min(x0 + self.slice_size, w)
                y1 = min(y0 + self.slice_size, h)

                # Skip tiny edge tiles
                if (x1 - x0) < self.slice_size * 0.5 or (y1 - y0) < self.slice_size * 0.5:
                    continue

                tile = frame[y0:y1, x0:x1]
                tile_results = self.model(
                    tile,
                    conf=self.confidence,
                    iou=self.iou_threshold,
                    imgsz=self.slice_size,
                    verbose=False,
                )

                # Offset tile detections back to full-frame coordinates
                for det in self._parse_results(tile_results):
                    all_boxes.append(BoundingBox(
                        x1=det.x1 + x0,
                        y1=det.y1 + y0,
                        x2=det.x2 + x0,
                        y2=det.y2 + y0,
                        confidence=det.confidence,
                        class_id=det.class_id,
                        class_name=det.class_name,
                    ))

        # NMS across all detections to remove duplicates from overlapping tiles
        return self._nms(all_boxes, self.iou_threshold)

    @staticmethod
    def _parse_results(results) -> List[BoundingBox]:
        """Parse Ultralytics results into BoundingBox list."""
        boxes = []
        for result in results:
            names = result.names or {}
            for box in result.boxes:
                xyxy = box.xyxy[0].cpu().numpy()
                conf = float(box.conf[0])
                cls_id = int(box.cls[0])
                cls_name = names.get(cls_id, str(cls_id))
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

    @staticmethod
    def _nms(boxes: List[BoundingBox], iou_threshold: float) -> List[BoundingBox]:
        """Non-Maximum Suppression across all boxes (class-agnostic)."""
        if not boxes:
            return []

        # Sort by confidence descending
        boxes = sorted(boxes, key=lambda b: b.confidence, reverse=True)
        keep = []

        while boxes:
            best = boxes.pop(0)
            keep.append(best)
            remaining = []
            for b in boxes:
                if _iou(best, b) < iou_threshold:
                    remaining.append(b)
            boxes = remaining

        return keep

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


def _iou(a: BoundingBox, b: BoundingBox) -> float:
    """Compute Intersection over Union between two bounding boxes."""
    ix1 = max(a.x1, b.x1)
    iy1 = max(a.y1, b.y1)
    ix2 = min(a.x2, b.x2)
    iy2 = min(a.y2, b.y2)

    inter = max(0, ix2 - ix1) * max(0, iy2 - iy1)
    if inter == 0:
        return 0.0

    area_a = (a.x2 - a.x1) * (a.y2 - a.y1)
    area_b = (b.x2 - b.x1) * (b.y2 - b.y1)
    union = area_a + area_b - inter
    return inter / union if union > 0 else 0.0
