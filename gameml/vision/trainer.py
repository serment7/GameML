"""YOLO model training wrapper.

Runs training in a subprocess to avoid daemon-process restrictions
and allow graceful interruption (partial weights are preserved).
"""

import os
import sys
import json
import logging
import subprocess
import threading
from typing import Optional, Callable

logger = logging.getLogger(__name__)

# Project root — all relative paths resolve from here
_PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))


class YOLOTrainer:
    """Trains YOLO models on auto-generated game datasets.

    Training runs in a separate subprocess so that:
    - Daemon processes (VisionProcess) can launch it without errors
    - STOP kills the subprocess; Ultralytics saves last.pt each epoch
    - The caller gets best.pt or falls back to last.pt
    """

    def __init__(
        self,
        base_model: str = "yolov8n.pt",
        output_dir: str = "models",
    ):
        self.base_model = base_model
        self.output_dir = output_dir
        self._active_proc: Optional[subprocess.Popen] = None
        self._lock = threading.Lock()
        os.makedirs(os.path.join(_PROJECT_ROOT, output_dir), exist_ok=True)

    def kill(self):
        """Kill the active training subprocess if running."""
        with self._lock:
            if self._active_proc and self._active_proc.poll() is None:
                logger.info("Killing YOLO training subprocess")
                self._active_proc.kill()
                self._active_proc.wait(timeout=10)
                self._active_proc = None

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
        stop_event: Optional[threading.Event] = None,
    ) -> str:
        """Train a YOLO model in a subprocess.

        Args:
            stop_event: If set, the subprocess will be killed early.

        Returns:
            Path to the best (or last) weights file.

        Raises:
            RuntimeError: If training fails completely (no weights produced).
        """
        project = project or self.output_dir
        name = name or "train"

        # Resolve all paths to absolute (subprocess may have different CWD)
        abs_project = os.path.join(_PROJECT_ROOT, project) if not os.path.isabs(project) else project
        abs_base_model = os.path.join(_PROJECT_ROOT, self.base_model) if not os.path.isabs(self.base_model) else self.base_model
        abs_data_yaml = os.path.join(_PROJECT_ROOT, data_yaml) if not os.path.isabs(data_yaml) else data_yaml

        weights_dir = os.path.join(abs_project, name, "weights")
        best_path = os.path.join(weights_dir, "best.pt")
        last_path = os.path.join(weights_dir, "last.pt")

        # Check for existing weights from a previous interrupted run
        if os.path.exists(best_path):
            logger.info(f"Previous best.pt found, resuming not needed: {best_path}")
            return best_path

        # Build training config as JSON for the subprocess
        train_config = {
            "base_model": abs_base_model,
            "data_yaml": abs_data_yaml,
            "epochs": epochs,
            "imgsz": imgsz,
            "batch_size": batch_size,
            "device": device,
            "project": abs_project,
            "name": name,
            "resume_from": last_path if os.path.exists(last_path) else "",
        }

        if os.path.exists(last_path):
            logger.info(f"Found last.pt from previous interrupted run, resuming: {last_path}")

        logger.info(f"Starting YOLO training (subprocess): {abs_data_yaml}, "
                     f"epochs={epochs}, base={abs_base_model}")

        # Run training in a separate process, streaming output in real-time
        proc = None
        try:
            proc = subprocess.Popen(
                [sys.executable, "-u", "-c", _TRAIN_SCRIPT],
                stdin=subprocess.PIPE,
                stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT,
                text=True,
                encoding="utf-8",
                errors="replace",
                cwd=_PROJECT_ROOT,
            )

            with self._lock:
                self._active_proc = proc

            # Send config via stdin and close
            proc.stdin.write(json.dumps(train_config))
            proc.stdin.close()

            # Stream output line by line, checking stop_event
            for line in proc.stdout:
                # Check if we should abort
                if stop_event and stop_event.is_set():
                    logger.info("Stop event set, killing YOLO training subprocess")
                    proc.kill()
                    proc.wait(timeout=10)
                    break

                line = line.rstrip()
                if line:
                    logger.info(f"[YOLO train] {line}")
                    if progress_callback:
                        progress_callback(line)

            proc.wait(timeout=3600)

            if proc.returncode not in (None, 0):
                logger.error(f"YOLO training subprocess failed (exit {proc.returncode})")
            else:
                logger.info("YOLO training subprocess completed successfully")

        except subprocess.TimeoutExpired:
            if proc:
                proc.kill()
                proc.wait()
            logger.warning("YOLO training timed out after 1 hour")
        except Exception as e:
            if proc and proc.poll() is None:
                proc.kill()
                proc.wait()
            logger.error(f"YOLO training subprocess error: {e}")
        finally:
            with self._lock:
                self._active_proc = None

        # Return best available weights
        if os.path.exists(best_path):
            logger.info(f"Training complete. Best model: {best_path}")
            return best_path

        if os.path.exists(last_path):
            logger.warning(f"best.pt not found, using last.pt: {last_path}")
            return last_path

        raise RuntimeError(
            f"YOLO training produced no weights in {weights_dir}"
        )


# Inline script executed by subprocess — self-contained, no imports from gameml
_TRAIN_SCRIPT = '''
import sys, json

config = json.loads(sys.stdin.read())

from ultralytics import YOLO

# Resume from last.pt if a previous run was interrupted
resume_from = config.get("resume_from", "")
if resume_from:
    print(f"Resuming training from: {resume_from}")
    model = YOLO(resume_from)
    model.train(resume=True)
else:
    model = YOLO(config["base_model"])
    model.train(
        data=config["data_yaml"],
        epochs=config["epochs"],
        imgsz=config["imgsz"],
        batch=config["batch_size"],
        device=config["device"],
        project=config["project"],
        name=config["name"],
        exist_ok=True,
        workers=2,
    )

print("YOLO training done")
'''
