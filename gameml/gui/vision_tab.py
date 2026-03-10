"""Real-time YOLO detection display tab."""

from PySide6.QtWidgets import QWidget, QVBoxLayout, QLabel, QHBoxLayout
from PySide6.QtCore import QTimer, Qt
from PySide6.QtGui import QImage, QPixmap
import numpy as np

from gameml.ipc import SharedBus
from gameml.gui.widgets import FPSCounter


class VisionTab(QWidget):
    """Displays real-time game capture with YOLO bounding box overlay."""

    def __init__(self, shared_bus: SharedBus, parent=None):
        super().__init__(parent)
        self.bus = shared_bus
        self._setup_ui()

        # Poll for frames at ~30 Hz
        self._timer = QTimer(self)
        self._timer.timeout.connect(self._update_frame)
        self._timer.start(33)

    def _setup_ui(self):
        layout = QVBoxLayout(self)

        # Info bar
        info_bar = QHBoxLayout()
        self.fps_counter = FPSCounter()
        self.detection_count = QLabel("Detections: 0")
        info_bar.addWidget(self.fps_counter)
        info_bar.addWidget(self.detection_count)
        info_bar.addStretch()
        layout.addLayout(info_bar)

        # Frame display
        self.frame_label = QLabel()
        self.frame_label.setAlignment(Qt.AlignCenter)
        self.frame_label.setMinimumSize(640, 360)
        self.frame_label.setStyleSheet("background-color: #1a1a1a;")
        self.frame_label.setText("No capture active")
        layout.addWidget(self.frame_label, 1)

    def _update_frame(self):
        """Pull the latest annotated frame from the queue."""
        frame = None
        # Drain queue to get latest frame
        while not self.bus.gui_vision_queue.empty():
            try:
                frame = self.bus.gui_vision_queue.get_nowait()
            except Exception:
                break

        if frame is not None:
            self._display_frame(frame)
            self.fps_counter.tick()

    def _display_frame(self, frame: np.ndarray):
        """Convert numpy array to QPixmap and display."""
        h, w, ch = frame.shape
        bytes_per_line = ch * w
        qt_image = QImage(frame.data, w, h, bytes_per_line, QImage.Format_BGR888)

        pixmap = QPixmap.fromImage(qt_image)
        scaled = pixmap.scaled(
            self.frame_label.size(),
            Qt.KeepAspectRatio,
            Qt.SmoothTransformation,
        )
        self.frame_label.setPixmap(scaled)
