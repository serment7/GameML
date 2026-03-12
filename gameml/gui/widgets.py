"""Reusable custom widgets for the GUI."""

from PySide6.QtWidgets import QWidget, QHBoxLayout, QPushButton, QLabel
from PySide6.QtCore import Qt, QTimer
from PySide6.QtGui import QPainter, QColor
import time


class StatusIndicator(QWidget):
    """A small colored dot indicating status (green=running, red=stopped)."""

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setFixedSize(16, 16)
        self._color = QColor(128, 128, 128)  # Gray = idle

    def set_running(self):
        self._color = QColor(0, 200, 0)
        self.update()

    def set_stopped(self):
        self._color = QColor(200, 0, 0)
        self.update()

    def set_idle(self):
        self._color = QColor(128, 128, 128)
        self.update()

    def set_paused(self):
        self._color = QColor(255, 165, 0)
        self.update()

    def paintEvent(self, event):
        painter = QPainter(self)
        painter.setRenderHint(QPainter.Antialiasing)
        painter.setBrush(self._color)
        painter.setPen(Qt.NoPen)
        painter.drawEllipse(2, 2, 12, 12)


class ProcessControlBar(QWidget):
    """Start/Stop/Pause control buttons."""

    def __init__(self, parent=None):
        super().__init__(parent)
        layout = QHBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)

        self.status = StatusIndicator()
        self.btn_start = QPushButton("Start")
        self.btn_stop = QPushButton("Stop")
        self.btn_pause = QPushButton("Pause")
        self.btn_mouse_test = QPushButton("Mouse Test")
        self.btn_mouse_test.setToolTip("Trace the detected game window boundary with the mouse cursor")

        self.btn_demo = QPushButton("Demo Play")
        self.btn_demo.setToolTip("YOU play the game, RL observes and learns from your actions")
        self.btn_demo.setStyleSheet(
            "QPushButton { background-color: #2a5a2a; color: white; font-weight: bold; }"
            "QPushButton:checked { background-color: #00aa00; }"
            "QPushButton:disabled { background-color: #444; color: #888; }"
        )

        self.btn_yolo_train = QPushButton("YOLO Train")
        self.btn_yolo_train.setToolTip("Fine-tune YOLO model on collected dataset (runs separately from gameplay)")

        self.btn_stop.setEnabled(False)
        self.btn_pause.setEnabled(False)

        layout.addWidget(self.status)
        layout.addWidget(self.btn_start)
        layout.addWidget(self.btn_demo)
        layout.addWidget(self.btn_stop)
        layout.addWidget(self.btn_pause)
        layout.addWidget(self.btn_yolo_train)
        layout.addWidget(self.btn_mouse_test)
        layout.addStretch()

    def set_running(self):
        self.status.set_running()
        self.btn_start.setEnabled(False)
        self.btn_demo.setEnabled(False)
        self.btn_stop.setEnabled(True)
        self.btn_pause.setEnabled(True)
        self.btn_yolo_train.setEnabled(False)

    def set_demo_running(self):
        self.status.set_running()
        self.btn_start.setEnabled(False)
        self.btn_demo.setEnabled(False)
        self.btn_demo.setText("Demo Running...")
        self.btn_stop.setEnabled(True)
        self.btn_pause.setEnabled(True)
        self.btn_yolo_train.setEnabled(False)

    def set_stopped(self):
        self.status.set_stopped()
        self.btn_start.setEnabled(True)
        self.btn_demo.setEnabled(True)
        self.btn_demo.setText("Demo Play")
        self.btn_stop.setEnabled(False)
        self.btn_pause.setEnabled(False)
        self.btn_yolo_train.setEnabled(True)

    def set_yolo_training(self):
        self.status.set_running()
        self.btn_start.setEnabled(False)
        self.btn_yolo_train.setEnabled(False)
        self.btn_yolo_train.setText("YOLO Training...")

    def set_yolo_stopped(self):
        self.status.set_stopped()
        self.btn_start.setEnabled(True)
        self.btn_yolo_train.setEnabled(True)
        self.btn_yolo_train.setText("YOLO Train")

    def set_paused(self):
        self.status.set_paused()
        self.btn_pause.setText("Resume")

    def set_resumed(self):
        self.status.set_running()
        self.btn_pause.setText("Pause")


class FPSCounter(QLabel):
    """Displays current FPS."""

    def __init__(self, parent=None):
        super().__init__("FPS: --", parent)
        self._frame_times = []
        self._timer = QTimer(self)
        self._timer.timeout.connect(self._update)
        self._timer.start(500)

    def tick(self):
        self._frame_times.append(time.time())
        # Keep last 2 seconds
        cutoff = time.time() - 2.0
        self._frame_times = [t for t in self._frame_times if t > cutoff]

    def _update(self):
        if len(self._frame_times) > 1:
            fps = len(self._frame_times) / 2.0
            self.setText(f"FPS: {fps:.1f}")
        else:
            self.setText("FPS: --")
