"""GameML - Universal Game AI Agent Framework
Entry point: launches emergency thread, then starts PySide6 GUI.
"""

import sys
import os
import logging

# Ensure the project root is in path
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from gameml.ipc import SharedBus
from gameml.utils.config import Config
from gameml.utils.logging import setup_root_logging
from gameml.emergency.hotkey import EmergencyStop, Watchdog


def main():
    # Load config
    config = Config("config.yaml")

    # Create shared IPC bus
    shared_bus = SharedBus()

    # Setup logging
    log_level = getattr(logging, config.get("general.log_level", "INFO"))
    logger = setup_root_logging(shared_bus.gui_log_queue, log_level)
    logger.info("GameML starting...")

    # Start emergency stop listener (highest priority - must be first)
    emergency = EmergencyStop(shared_bus)
    emergency.start()
    logger.info("Emergency stop listener active")

    # Start watchdog
    watchdog = Watchdog(shared_bus, timeout_sec=30)
    watchdog.start()

    # Launch PySide6 GUI
    from PySide6.QtWidgets import QApplication
    from PySide6.QtGui import QPalette, QColor
    from PySide6.QtCore import Qt
    from gameml.gui.main_window import MainWindow

    app = QApplication(sys.argv)
    app.setApplicationName("GameML")

    # Dark theme
    palette = QPalette()
    palette.setColor(QPalette.Window, QColor(43, 43, 43))
    palette.setColor(QPalette.WindowText, QColor(208, 208, 208))
    palette.setColor(QPalette.Base, QColor(30, 30, 30))
    palette.setColor(QPalette.AlternateBase, QColor(43, 43, 43))
    palette.setColor(QPalette.ToolTipBase, QColor(43, 43, 43))
    palette.setColor(QPalette.ToolTipText, QColor(208, 208, 208))
    palette.setColor(QPalette.Text, QColor(208, 208, 208))
    palette.setColor(QPalette.Button, QColor(53, 53, 53))
    palette.setColor(QPalette.ButtonText, QColor(208, 208, 208))
    palette.setColor(QPalette.BrightText, QColor(255, 51, 51))
    palette.setColor(QPalette.Link, QColor(42, 130, 218))
    palette.setColor(QPalette.Highlight, QColor(42, 130, 218))
    palette.setColor(QPalette.HighlightedText, QColor(0, 0, 0))
    app.setPalette(palette)

    app.setStyleSheet("""
        QGroupBox {
            border: 1px solid #555;
            border-radius: 4px;
            margin-top: 8px;
            padding-top: 16px;
            color: #d0d0d0;
        }
        QGroupBox::title {
            subcontrol-origin: margin;
            left: 10px;
        }
        QPushButton {
            padding: 6px 16px;
            border: 1px solid #555;
            border-radius: 3px;
            background-color: #3a3a3a;
        }
        QPushButton:hover { background-color: #4a4a4a; }
        QPushButton:pressed { background-color: #2a2a2a; }
        QPushButton:disabled { color: #666; }
        QTabWidget::pane { border: 1px solid #555; }
        QTabBar::tab {
            padding: 8px 20px;
            border: 1px solid #555;
            background-color: #353535;
        }
        QTabBar::tab:selected {
            background-color: #2b2b2b;
            border-bottom: 2px solid #2a82da;
        }
        QComboBox, QSpinBox, QDoubleSpinBox, QLineEdit {
            padding: 4px;
            border: 1px solid #555;
            border-radius: 3px;
            background-color: #1e1e1e;
            color: #d0d0d0;
        }
    """)

    window = MainWindow(shared_bus, config)
    window.show()

    logger.info("GameML ready")

    exit_code = app.exec()

    # Cleanup
    emergency.stop()
    watchdog.stop()
    logger.info("GameML shutdown")

    sys.exit(exit_code)


if __name__ == "__main__":
    main()
