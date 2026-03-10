"""Automatic dataset generation for YOLO training."""

import os
import time
import json
import logging
from typing import List, Optional, Dict

import numpy as np

from gameml.types import BoundingBox, GameState

logger = logging.getLogger(__name__)


class AutoDatasetGenerator:
    """Automatically captures and labels training data during gameplay."""

    def __init__(self, profile_name: str, base_dir: str = "datasets"):
        self.profile_name = profile_name
        self.base_dir = os.path.join(base_dir, profile_name)
        self.images_dir = os.path.join(self.base_dir, "images")
        self.labels_dir = os.path.join(self.base_dir, "labels")
        os.makedirs(self.images_dir, exist_ok=True)
        os.makedirs(self.labels_dir, exist_ok=True)

        self._prev_state: Optional[GameState] = None
        self._sample_count = 0

    def should_capture(self, current_state: GameState) -> bool:
        """Determine if current state warrants a training sample."""
        if self._prev_state is None:
            self._prev_state = current_state
            return True

        # Capture on significant HP change
        hp_delta = abs(current_state.hp_ratio - self._prev_state.hp_ratio)
        if hp_delta > 0.05:
            return True

        # Capture on inventory change
        if current_state.inventory != self._prev_state.inventory:
            return True

        # Capture on new entity types appearing
        prev_types = set(self._prev_state.nearby_entities)
        curr_types = set(current_state.nearby_entities)
        if curr_types - prev_types:
            return True

        # Periodic capture (every ~5 seconds at 30fps = ~150 frames)
        if (current_state.frame_id - self._prev_state.frame_id) > 150:
            return True

        return False

    def save_sample(
        self,
        frame: np.ndarray,
        detections: List[BoundingBox],
        state: GameState,
    ):
        """Save a frame and its YOLO-format labels."""
        import cv2

        timestamp = int(time.time() * 1000)
        name = f"{timestamp}_{self._sample_count:06d}"

        # Save image
        img_path = os.path.join(self.images_dir, f"{name}.jpg")
        cv2.imwrite(img_path, frame)

        # Save YOLO format labels (class_id cx cy w h - normalized)
        h, w = frame.shape[:2]
        label_path = os.path.join(self.labels_dir, f"{name}.txt")
        with open(label_path, "w") as f:
            for det in detections:
                cx = ((det.x1 + det.x2) / 2) / w
                cy = ((det.y1 + det.y2) / 2) / h
                bw = (det.x2 - det.x1) / w
                bh = (det.y2 - det.y1) / h
                f.write(f"{det.class_id} {cx:.6f} {cy:.6f} {bw:.6f} {bh:.6f}\n")

        # Save metadata
        meta_path = os.path.join(self.base_dir, f"meta_{name}.json")
        with open(meta_path, "w") as f:
            json.dump({
                "frame_id": state.frame_id,
                "timestamp": state.timestamp,
                "hp_ratio": state.hp_ratio,
                "inventory": state.inventory,
                "num_detections": len(detections),
            }, f)

        self._sample_count += 1
        self._prev_state = state
        logger.debug(f"Saved training sample: {name} ({len(detections)} objects)")

    def export_yolo_yaml(self, class_names: Dict[int, str]) -> str:
        """Generate Ultralytics YOLO training data.yaml."""
        yaml_path = os.path.join(self.base_dir, "data.yaml")

        content = f"""path: {os.path.abspath(self.base_dir)}
train: images
val: images

names:
"""
        for cls_id in sorted(class_names.keys()):
            content += f"  {cls_id}: {class_names[cls_id]}\n"

        with open(yaml_path, "w") as f:
            f.write(content)

        logger.info(f"YOLO dataset config exported: {yaml_path}")
        return yaml_path
