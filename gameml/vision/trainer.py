"""YOLO model training wrapper."""

import os
import logging
from typing import Optional, Callable

logger = logging.getLogger(__name__)


class YOLOTrainer:
    """Trains YOLO models on auto-generated game datasets."""

    def __init__(
        self,
        base_model: str = "yolov8n.pt",
        output_dir: str = "models",
    ):
        self.base_model = base_model
        self.output_dir = output_dir
        os.makedirs(output_dir, exist_ok=True)

    def train(
        self,
        data_yaml: str,
        epochs: int = 50,
        imgsz: int = 640,
        batch_size: int = 16,
        device: str = "0",
        project: Optional[str] = None,
        name: Optional[str] = None,
        progress_callback: Optional[Callable] = None,
    ) -> str:
        """Train a YOLO model.

        Returns:
            Path to the best weights file.
        """
        from ultralytics import YOLO

        model = YOLO(self.base_model)

        project = project or self.output_dir
        name = name or "train"

        logger.info(f"Starting YOLO training: {data_yaml}, epochs={epochs}")

        results = model.train(
            data=data_yaml,
            epochs=epochs,
            imgsz=imgsz,
            batch=batch_size,
            device=device,
            project=project,
            name=name,
            exist_ok=True,
        )

        best_path = os.path.join(project, name, "weights", "best.pt")
        logger.info(f"Training complete. Best model: {best_path}")
        return best_path
