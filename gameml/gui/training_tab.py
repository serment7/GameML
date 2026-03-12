"""Training control tab."""

import threading
import time
import ctypes

from PySide6.QtWidgets import (
    QWidget, QVBoxLayout, QHBoxLayout, QFormLayout, QGroupBox,
    QComboBox, QDoubleSpinBox, QSpinBox, QLabel, QMessageBox,
)
from PySide6.QtCore import QTimer, Qt
from PySide6.QtGui import QImage, QPixmap

from gameml.ipc import SharedBus
from gameml.utils.config import Config
from gameml.utils.window import WindowManager
from gameml.gui.widgets import ProcessControlBar


class MouseTestRunner:
    """Traces the game window boundary rectangle with the mouse cursor."""

    def __init__(self):
        self._thread = None
        self._running = False

    @property
    def is_running(self) -> bool:
        return self._running

    def start(self, hwnd: int, on_done=None):
        """Start tracing the window rect in a background thread."""
        if self._running:
            return
        self._running = True
        self._thread = threading.Thread(
            target=self._trace_rect, args=(hwnd, on_done), daemon=True
        )
        self._thread.start()

    def stop(self):
        self._running = False

    def _trace_rect(self, hwnd: int, on_done):
        """Move the mouse cursor along the game client area rectangle."""
        from gameml.vision.coordinate import CoordinateMapper

        mapper = CoordinateMapper(hwnd, auto_track=False)
        left, top, right, bottom = mapper.capture_region
        w = right - left
        h = bottom - top

        # Total points along the perimeter
        step_px = 4  # pixels per step
        perimeter = 2 * (w + h)
        steps = max(perimeter // step_px, 40)
        delay = 3.0 / steps  # Complete in ~3 seconds

        user32 = ctypes.windll.user32
        screen_w = user32.GetSystemMetrics(0)
        screen_h = user32.GetSystemMetrics(1)

        def move_abs(x, y):
            ax = int(x * 65535 / screen_w)
            ay = int(y * 65535 / screen_h)
            user32.SetCursorPos(x, y)

        points = []

        # Top edge: left→right
        for i in range(w):
            if i % step_px == 0:
                points.append((left + i, top))
        # Right edge: top→bottom
        for i in range(h):
            if i % step_px == 0:
                points.append((right, top + i))
        # Bottom edge: right→left
        for i in range(w):
            if i % step_px == 0:
                points.append((right - i, bottom))
        # Left edge: bottom→top
        for i in range(h):
            if i % step_px == 0:
                points.append((left, bottom - i))

        # Close the rect
        points.append((left, top))

        actual_delay = 3.0 / max(len(points), 1)

        for px, py in points:
            if not self._running:
                break
            move_abs(px, py)
            time.sleep(actual_delay)

        self._running = False
        if on_done:
            on_done()


class TrainingTab(QWidget):
    """Controls training start/stop and hyperparameter configuration."""

    def __init__(self, shared_bus: SharedBus, config: Config, parent=None):
        super().__init__(parent)
        self.bus = shared_bus
        self.config = config
        self._mouse_test = MouseTestRunner()
        self._setup_ui()

    def _setup_ui(self):
        layout = QVBoxLayout(self)

        # Process control
        self.control_bar = ProcessControlBar()
        self.control_bar.btn_mouse_test.clicked.connect(self._run_mouse_test)
        layout.addWidget(self.control_bar)

        # Profile selection
        profile_group = QGroupBox("Game Profile")
        pf = QFormLayout(profile_group)
        self.profile_combo = QComboBox()
        self.profile_combo.addItems(self.config.list_profiles())
        pf.addRow("Profile:", self.profile_combo)
        layout.addWidget(profile_group)

        # Hyperparameters
        hp_group = QGroupBox("Hyperparameters")
        hf = QFormLayout(hp_group)

        self.spin_lr = QDoubleSpinBox()
        self.spin_lr.setDecimals(6)
        self.spin_lr.setRange(0.000001, 0.1)
        self.spin_lr.setValue(self.config.get("strategy.learning_rate", 0.0003))
        self.spin_lr.setSingleStep(0.0001)

        self.spin_gamma = QDoubleSpinBox()
        self.spin_gamma.setDecimals(3)
        self.spin_gamma.setRange(0.0, 1.0)
        self.spin_gamma.setValue(self.config.get("strategy.gamma", 0.99))

        self.spin_epsilon = QDoubleSpinBox()
        self.spin_epsilon.setDecimals(3)
        self.spin_epsilon.setRange(0.0, 1.0)
        self.spin_epsilon.setValue(self.config.get("strategy.epsilon", 0.1))

        self.spin_batch = QSpinBox()
        self.spin_batch.setRange(8, 512)
        self.spin_batch.setValue(self.config.get("strategy.batch_size", 64))

        self.spin_fps = QSpinBox()
        self.spin_fps.setRange(10, 60)
        self.spin_fps.setValue(self.config.get("vision.target_fps", 30))

        hf.addRow("Learning Rate:", self.spin_lr)
        hf.addRow("Gamma (Discount):", self.spin_gamma)
        hf.addRow("Epsilon (Exploration):", self.spin_epsilon)
        hf.addRow("Batch Size:", self.spin_batch)
        hf.addRow("Target FPS:", self.spin_fps)

        layout.addWidget(hp_group)

        # YOLO Training parameters
        yolo_group = QGroupBox("YOLO Fine-tune")
        yf = QFormLayout(yolo_group)

        self.spin_yolo_epochs = QSpinBox()
        self.spin_yolo_epochs.setRange(5, 200)
        self.spin_yolo_epochs.setValue(self.config.get("yolo.epochs", 30))

        self.spin_yolo_batch = QSpinBox()
        self.spin_yolo_batch.setRange(1, 64)
        self.spin_yolo_batch.setValue(self.config.get("yolo.batch_size", 8))

        self.spin_yolo_imgsz = QSpinBox()
        self.spin_yolo_imgsz.setRange(320, 1280)
        self.spin_yolo_imgsz.setSingleStep(32)
        self.spin_yolo_imgsz.setValue(self.config.get("yolo.imgsz", 640))

        self.yolo_status_label = QLabel("YOLO: Idle")
        self.yolo_status_label.setStyleSheet("color: #aaa;")

        yf.addRow("Epochs:", self.spin_yolo_epochs)
        yf.addRow("Batch Size:", self.spin_yolo_batch)
        yf.addRow("Image Size:", self.spin_yolo_imgsz)
        yf.addRow("Status:", self.yolo_status_label)
        layout.addWidget(yolo_group)

        # LLM info
        llm_group = QGroupBox("LLM Configuration")
        lf = QFormLayout(llm_group)
        llm_info = QLabel("Using local claude CLI (subprocess)")
        llm_info.setStyleSheet("color: #aaa;")
        lf.addRow("Backend:", llm_info)
        layout.addWidget(llm_group)

        # Capture preview
        preview_group = QGroupBox("Capture Preview")
        preview_layout = QVBoxLayout(preview_group)
        self.preview_label = QLabel("No capture")
        self.preview_label.setAlignment(Qt.AlignCenter)
        self.preview_label.setFixedHeight(180)
        self.preview_label.setStyleSheet("background-color: #1a1a1a; color: #666;")
        preview_layout.addWidget(self.preview_label)
        layout.addWidget(preview_group)

        # Stats
        self.status_label = QLabel("Status: Idle")
        self.episode_label = QLabel("Episode: 0 | Step: 0")
        layout.addWidget(self.status_label)
        layout.addWidget(self.episode_label)
        layout.addStretch()

        # Preview update timer (~5 Hz, lightweight)
        self._preview_timer = QTimer(self)
        self._preview_timer.timeout.connect(self._update_preview)
        self._preview_timer.start(200)

    def _run_mouse_test(self):
        """Find the game window from selected profile and trace its boundary."""
        if self._mouse_test.is_running:
            self._mouse_test.stop()
            self.control_bar.btn_mouse_test.setText("Mouse Test")
            return

        profile_name = self.profile_combo.currentText()
        if not profile_name:
            QMessageBox.warning(self, "Error", "Select a profile first")
            return

        profile = self.config.load_profile(profile_name)
        if not profile:
            QMessageBox.warning(self, "Error", f"Profile '{profile_name}' not found")
            return

        # Find the game window
        hwnd = None
        if profile.process_name:
            hwnd = WindowManager.find_window_by_process(profile.process_name)
        if not hwnd and profile.window_title:
            hwnd = WindowManager.find_window(profile.window_title)

        if not hwnd:
            search = profile.process_name or profile.window_title or "(empty)"
            QMessageBox.warning(
                self, "Error",
                f"Game window not found for: {search}\n"
                "Make sure the game is running."
            )
            return

        # Get window info for status
        from gameml.vision.coordinate import CoordinateMapper
        mapper = CoordinateMapper(hwnd, auto_track=False)
        left, top, right, bottom = mapper.capture_region
        w, h = mapper.size
        self.status_label.setText(
            f"Mouse Test: ({left},{top}) - ({right},{bottom})  [{w}x{h}]"
        )

        self.control_bar.btn_mouse_test.setText("Stop Test")

        def on_done():
            self.control_bar.btn_mouse_test.setText("Mouse Test")
            # Update status back on main thread via label
            self.status_label.setText(f"Mouse Test complete  [{w}x{h}]")

        self._mouse_test.start(hwnd, on_done)

    def get_training_params(self) -> dict:
        """Get current training parameters."""
        return {
            "profile": self.profile_combo.currentText(),
            "learning_rate": self.spin_lr.value(),
            "gamma": self.spin_gamma.value(),
            "epsilon": self.spin_epsilon.value(),
            "batch_size": self.spin_batch.value(),
            "target_fps": self.spin_fps.value(),
        }

    def _update_preview(self):
        """Pull latest frame from preview queue and display."""
        frame = None
        while not self.bus.gui_preview_queue.empty():
            try:
                frame = self.bus.gui_preview_queue.get_nowait()
            except Exception:
                break

        if frame is None:
            return

        import numpy as np
        h, w, ch = frame.shape
        bytes_per_line = ch * w
        qt_image = QImage(frame.data, w, h, bytes_per_line, QImage.Format_BGR888)
        pixmap = QPixmap.fromImage(qt_image)
        scaled = pixmap.scaled(
            self.preview_label.size(),
            Qt.KeepAspectRatio,
            Qt.SmoothTransformation,
        )
        self.preview_label.setPixmap(scaled)

    def get_yolo_params(self) -> dict:
        """Get current YOLO training parameters."""
        return {
            "epochs": self.spin_yolo_epochs.value(),
            "batch_size": self.spin_yolo_batch.value(),
            "imgsz": self.spin_yolo_imgsz.value(),
        }

    def refresh_profiles(self):
        self.profile_combo.clear()
        self.profile_combo.addItems(self.config.list_profiles())
