"""Vision process: screen capture + YOLO detection loop.

YOLO runs inference only. Fine-tuning is handled separately via
the GUI "YOLO Train" button to avoid VRAM contention with RL training.
"""

import multiprocessing as mp
import time
import os
import json
import logging

import cv2
import numpy as np

from gameml.ipc import SharedBus
from gameml.types import DetectionResult
from gameml.vision.capture import ScreenCapture
from gameml.vision.detector import YOLODetector
from gameml.vision.dataset import AutoDatasetGenerator
from gameml.utils.logging import setup_process_logging

# Thumbnail size for RL vision encoder (grayscale)
# 160x160 retains more detail than 84x84 for small-object games like Factorio
THUMBNAIL_SIZE = (160, 160)

# Cursor crop: high-res patch around cursor for object-level visual RL
CURSOR_CROP_SIZE = 96       # output size (96x96 grayscale) — high-res for small objects
CURSOR_CROP_RADIUS = 48     # source crop radius in pixels (captures ~96x96 area, 1:1 scale)

logger = logging.getLogger(__name__)


class VisionProcess(mp.Process):
    """Captures screen and runs YOLO inference in a dedicated process."""

    def __init__(
        self,
        shared_bus: SharedBus,
        capture_region: tuple = None,
        target_fps: int = 30,
        model_path: str = "models/yolov8n.pt",
        confidence: float = 0.5,
        profile_name: str = "default",
        auto_dataset: bool = True,
        game_hwnd: int = None,
    ):
        super().__init__(daemon=True)
        self.bus = shared_bus
        self.capture_region = capture_region
        self.target_fps = target_fps
        self.model_path = model_path
        self.confidence = confidence
        self.profile_name = profile_name
        self.auto_dataset = auto_dataset
        self.game_hwnd = game_hwnd  # for window tracking

    def run(self):
        setup_process_logging("vision", self.bus.gui_log_queue)
        logger.info("Vision process started")

        try:
            self._run_inner()
        except Exception as e:
            import traceback
            logger.error(f"Vision process crashed: {e}\n{traceback.format_exc()}")
        finally:
            logger.info("Vision process exiting")

    def _run_inner(self):
        self.bus.update_heartbeat("vision")

        # Check for previously fine-tuned model before falling back to default
        model_path = self._resolve_model_path()

        capture = ScreenCapture(
            target_fps=self.target_fps,
            region=self.capture_region,
        )
        detector = YOLODetector(
            model_path=model_path,
            confidence=self.confidence,
            use_slicing=True,
        )

        dataset_gen = None
        if self.auto_dataset:
            dataset_gen = AutoDatasetGenerator(self.profile_name)

        # Set up window tracking for dynamic region updates
        coord_mapper = None
        if self.game_hwnd:
            from gameml.vision.coordinate import CoordinateMapper
            coord_mapper = CoordinateMapper(self.game_hwnd, auto_track=True)

            def _on_window_change(mapper):
                new_region = mapper.capture_region
                capture.update_region(new_region)

            coord_mapper.on_change(_on_window_change)
            logger.info("Window position/resize tracking enabled")

        capture.start()
        logger.info("Screen capture started")
        self.bus.update_heartbeat("vision")

        detector.load()
        logger.info("YOLO detector loaded")
        self.bus.update_heartbeat("vision")

        frame_id = 0
        frame_interval = 1.0 / self.target_fps

        # YOLO retrain is now a separate process (launched via GUI "YOLO Train" button)
        # to avoid VRAM contention with RL training during gameplay.

        logger.info("Vision loop running")

        while not self.bus.emergency:
            loop_start = time.perf_counter()

            # Check pause
            if self.bus.pause_event.is_set():
                time.sleep(0.1)
                continue

            # Capture frame
            frame = capture.grab_frame()
            if frame is None:
                time.sleep(0.001)
                continue

            frame_id += 1
            timestamp = time.time()

            # YOLO detection — sliced every 5th frame for small objects,
            # fast single-pass on other frames to maintain FPS.
            detector.use_slicing = (frame_id % 5 == 0)
            detections = detector.detect(frame)

            # Create annotated frame for GUI
            annotated = detector.annotate(frame, detections)

            # Create downscaled RGB thumbnail for RL vision encoder
            # RGB preserves color info critical for distinguishing resources
            # (e.g., copper ore vs terrain have similar brightness but different hue)
            rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            thumbnail = cv2.resize(rgb, THUMBNAIL_SIZE, interpolation=cv2.INTER_AREA)
            thumbnail = thumbnail.astype(np.float32) / 255.0  # (160, 160, 3)

            # Cursor crop: 96x96 RGB crop around current cursor position
            # 1:1 pixel scale preserves detail for objects as small as 10px
            cursor_crop = self._make_cursor_crop(rgb, frame.shape[1], frame.shape[0])

            # Toolbar crop: bottom strip for inventory bar pixel monitoring
            toolbar_crop = self._make_toolbar_crop(rgb, frame.shape[1], frame.shape[0])

            result = DetectionResult(
                frame_id=frame_id,
                timestamp=timestamp,
                boxes=detections,
                frame_width=frame.shape[1],
                frame_height=frame.shape[0],
                thumbnail=thumbnail,
                cursor_crop=cursor_crop,
                toolbar_crop=toolbar_crop,
            )

            # Auto-dataset: capture training samples on significant events
            if dataset_gen is not None:
                from gameml.types import GameState
                pseudo_state = GameState(
                    frame_id=frame_id,
                    timestamp=timestamp,
                    detections=detections,
                    nearby_entities=[d.class_name for d in detections],
                )
                if dataset_gen.should_capture(pseudo_state):
                    dataset_gen.save_sample(frame, detections, pseudo_state)

            # Send to strategy process
            try:
                self.bus.vision_queue.put_nowait(result)
            except Exception:
                pass  # Queue full, skip

            # Send annotated frame to GUI (vision tab)
            try:
                self.bus.gui_vision_queue.put_nowait(annotated)
            except Exception:
                pass

            # Send to training tab preview (lower priority, skip if full)
            try:
                self.bus.gui_preview_queue.put_nowait(annotated)
            except Exception:
                pass

            # Update heartbeat
            self.bus.update_heartbeat("vision")

            # Adaptive sleep to maintain target FPS
            elapsed = time.perf_counter() - loop_start
            sleep_time = frame_interval - elapsed
            if sleep_time > 0:
                time.sleep(sleep_time)

        # Cleanup
        if coord_mapper:
            coord_mapper.stop_tracking()
        capture.stop()
        logger.info("Vision process stopped")

    @staticmethod
    def _make_cursor_crop(rgb_frame: np.ndarray, frame_w: int, frame_h: int) -> np.ndarray:
        """Crop a 96x96 RGB patch around the cursor from the full-res frame.

        1:1 pixel scale (no downscale) preserves detail for objects as small
        as 10px. RGB retains color for resource type distinction.
        """
        import ctypes

        class POINT(ctypes.Structure):
            _fields_ = [("x", ctypes.c_long), ("y", ctypes.c_long)]

        pt = POINT()
        ctypes.windll.user32.GetCursorPos(ctypes.byref(pt))
        cx, cy = pt.x, pt.y

        # Crop region in frame coordinates
        r = CURSOR_CROP_RADIUS
        x0 = max(cx - r, 0)
        y0 = max(cy - r, 0)
        x1 = min(cx + r, frame_w)
        y1 = min(cy + r, frame_h)

        # Extract and resize to fixed size
        if x1 - x0 < 10 or y1 - y0 < 10:
            return np.zeros((CURSOR_CROP_SIZE, CURSOR_CROP_SIZE, 3), dtype=np.float32)

        crop = rgb_frame[y0:y1, x0:x1]
        crop = cv2.resize(crop, (CURSOR_CROP_SIZE, CURSOR_CROP_SIZE), interpolation=cv2.INTER_AREA)
        return crop.astype(np.float32) / 255.0

    @staticmethod
    def _make_toolbar_crop(rgb_frame: np.ndarray, frame_w: int, frame_h: int) -> np.ndarray:
        """Crop the bottom toolbar/hotbar area for inventory pixel monitoring.

        Factorio hotbar: bottom ~6% of screen, center ~60% width.
        Resized to 160x24 RGB for cheap pixel comparison.
        """
        h_start = int(frame_h * 0.94)
        w_margin = int(frame_w * 0.20)
        crop = rgb_frame[h_start:frame_h, w_margin:frame_w - w_margin]
        if crop.size == 0:
            return np.zeros((24, 160, 3), dtype=np.float32)
        crop = cv2.resize(crop, (160, 24), interpolation=cv2.INTER_AREA)
        return crop.astype(np.float32) / 255.0

    def _resolve_model_path(self) -> str:
        """Find the best available YOLO model: fine-tuned > default.

        Checks for a previously saved fine-tuned model path before
        falling back to the profile's default (usually yolov8n.pt).
        """
        meta_path = os.path.join("models", self.profile_name, "best_model.json")
        if os.path.exists(meta_path):
            try:
                with open(meta_path, "r", encoding="utf-8") as f:
                    meta = json.load(f)
                saved_path = meta.get("model_path", "")
                if saved_path and os.path.exists(saved_path):
                    logger.info(f"Loading fine-tuned YOLO model: {saved_path}")
                    return saved_path
            except Exception:
                pass

        logger.info(f"Using default YOLO model: {self.model_path}")
        return self.model_path
