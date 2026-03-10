"""Vision process: screen capture + YOLO detection loop."""

import multiprocessing as mp
import time
import logging

from gameml.ipc import SharedBus
from gameml.types import DetectionResult
from gameml.vision.capture import ScreenCapture
from gameml.vision.detector import YOLODetector
from gameml.vision.dataset import AutoDatasetGenerator
from gameml.utils.logging import setup_process_logging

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

        capture = ScreenCapture(
            target_fps=self.target_fps,
            region=self.capture_region,
        )
        detector = YOLODetector(
            model_path=self.model_path,
            confidence=self.confidence,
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

            # YOLO detection
            detections = detector.detect(frame)

            # Create annotated frame for GUI
            annotated = detector.annotate(frame, detections)

            result = DetectionResult(
                frame_id=frame_id,
                timestamp=timestamp,
                boxes=detections,
                frame_width=frame.shape[1],
                frame_height=frame.shape[0],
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
