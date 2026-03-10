"""Log display tab."""

from PySide6.QtWidgets import QWidget, QVBoxLayout, QPlainTextEdit, QHBoxLayout, QPushButton, QComboBox
from PySide6.QtCore import QTimer
from PySide6.QtGui import QTextCharFormat, QColor

from gameml.ipc import SharedBus


class LogTab(QWidget):
    """Displays aggregated logs from all processes."""

    def __init__(self, shared_bus: SharedBus, parent=None):
        super().__init__(parent)
        self.bus = shared_bus
        self._setup_ui()

        self._timer = QTimer(self)
        self._timer.timeout.connect(self._poll_logs)
        self._timer.start(200)

    def _setup_ui(self):
        layout = QVBoxLayout(self)

        # Controls
        controls = QHBoxLayout()
        self.filter_combo = QComboBox()
        self.filter_combo.addItems(["ALL", "DEBUG", "INFO", "WARNING", "ERROR", "CRITICAL"])
        self.filter_combo.setCurrentText("INFO")
        controls.addWidget(self.filter_combo)

        self.btn_clear = QPushButton("Clear")
        self.btn_clear.clicked.connect(self._clear)
        controls.addWidget(self.btn_clear)
        controls.addStretch()
        layout.addLayout(controls)

        # Log display
        self.log_view = QPlainTextEdit()
        self.log_view.setReadOnly(True)
        self.log_view.setMaximumBlockCount(5000)
        self.log_view.setStyleSheet("""
            QPlainTextEdit {
                background-color: #1a1a1a;
                color: #cccccc;
                font-family: 'Consolas', 'Courier New', monospace;
                font-size: 11px;
            }
        """)
        layout.addWidget(self.log_view)

    def _poll_logs(self):
        """Pull log messages from the queue."""
        count = 0
        while not self.bus.gui_log_queue.empty() and count < 50:
            try:
                msg = self.bus.gui_log_queue.get_nowait()
                self._append_log(msg)
                count += 1
            except Exception:
                break

    def _append_log(self, message: str):
        """Append a colored log message."""
        level_filter = self.filter_combo.currentText()

        # Check level filter
        if level_filter != "ALL":
            levels = ["DEBUG", "INFO", "WARNING", "ERROR", "CRITICAL"]
            min_idx = levels.index(level_filter) if level_filter in levels else 0
            msg_level = "INFO"
            for lvl in levels:
                if f"| {lvl} |" in message:
                    msg_level = lvl
                    break
            if levels.index(msg_level) < min_idx:
                return

        # Color based on level
        if "| ERROR |" in message or "| CRITICAL |" in message:
            color = "#ff4444"
        elif "| WARNING |" in message:
            color = "#ffaa00"
        elif "| DEBUG |" in message:
            color = "#888888"
        else:
            color = "#cccccc"

        self.log_view.appendHtml(f'<span style="color:{color}">{message}</span>')

    def _clear(self):
        self.log_view.clear()
