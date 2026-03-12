"""Main application window."""

import logging
import time
import threading
from typing import Optional

from PySide6.QtWidgets import (
    QMainWindow, QTabWidget, QToolBar, QLabel, QMessageBox,
)
from PySide6.QtCore import QTimer
from PySide6.QtGui import QAction

from gameml.ipc import SharedBus
from gameml.utils.config import Config
from gameml.gui.profile_tab import ProfileTab
from gameml.gui.training_tab import TrainingTab
from gameml.gui.vision_tab import VisionTab
from gameml.gui.reward_tab import RewardTab
from gameml.gui.log_tab import LogTab
from gameml.gui.widgets import StatusIndicator
from gameml.vision.process import VisionProcess
from gameml.vision.trainer import YOLOTrainer
from gameml.strategy.process import StrategyProcess
from gameml.vision.coordinate import CoordinateMapper
from gameml.utils.window import WindowManager
from gameml.input.mouse import MouseController
from gameml.input.keyboard import KeyboardController, resolve_key
from gameml.input.timing import HumanTiming
from gameml.constants import ActionType

logger = logging.getLogger(__name__)


class ActionExecutor:
    """Executes actions from the strategy process in a dedicated thread.

    Supports composite actions: simultaneous key holds + mouse actions.
    Uses KeyStateManager to track which keys are held across frames.
    """

    def __init__(self, shared_bus: SharedBus, coord_mapper: Optional[CoordinateMapper] = None):
        timing = HumanTiming()
        self.bus = shared_bus
        self.mouse = MouseController(coord_mapper, timing)
        self.keyboard = KeyboardController(timing)
        self._thread: Optional[threading.Thread] = None
        self._running = False

        from gameml.input.state_manager import KeyStateManager
        self.key_state = KeyStateManager(self.keyboard, self.mouse)

        # Dynamic screen center (no hardcoded 960x540)
        import ctypes
        self._screen_cx = ctypes.windll.user32.GetSystemMetrics(0) // 2
        self._screen_cy = ctypes.windll.user32.GetSystemMetrics(1) // 2

    def start(self):
        """Start the action execution thread."""
        self._running = True
        self._thread = threading.Thread(target=self._run_loop, daemon=True)
        self._thread.start()
        logger.info("Action executor thread started")

    def stop(self):
        """Stop the action execution thread."""
        self._running = False
        self.key_state.release_all()
        if self._thread:
            self._thread.join(timeout=2)

    def _run_loop(self):
        """Continuously pull and execute actions from the queue."""
        action_count = 0
        while self._running and not self.bus.emergency:
            try:
                action = self.bus.action_queue.get(timeout=0.5)
            except Exception:
                continue

            try:
                self._execute(action)
                action_count += 1
                if action_count % 50 == 1:
                    logger.info(f"Action #{action_count}: {action.action_type.name} - {action.description}")
            except Exception as e:
                logger.error(f"Action execution error: {e}")

        # Release all keys on exit
        self.key_state.release_all()

    def _execute(self, action):
        """Execute a single action, including composite (simultaneous) actions."""
        t = action.action_type
        p = action.params

        if t == ActionType.COMPOSITE:
            # Composite action: update held keys + mouse buttons simultaneously
            hold_keys = set(p.get("hold_keys", []))
            self.key_state.apply_state(hold_keys)

            # Update mouse button hold state
            from gameml.input.state_manager import MOUSE_LEFT, MOUSE_RIGHT
            desired_mouse = set()
            for mb in p.get("hold_mouse", []):
                if mb in ("left_hold", "mouse_left"):
                    desired_mouse.add(MOUSE_LEFT)
                elif mb in ("right_hold", "mouse_right"):
                    desired_mouse.add(MOUSE_RIGHT)
            mx = p.get("x", self._screen_cx)
            my = p.get("y", self._screen_cy)
            self.key_state.apply_mouse_state(desired_mouse, mx, my)

            # Execute one-shot mouse action if present (tap-style, not hold)
            mouse_action = p.get("mouse_action")
            if mouse_action == "click":
                self.mouse.click(p.get("x", self._screen_cx), p.get("y", self._screen_cy), "left")
            elif mouse_action == "right_click":
                self.mouse.click(p.get("x", self._screen_cx), p.get("y", self._screen_cy), "right")
            elif mouse_action == "move":
                self.mouse.move_to(p.get("x", self._screen_cx), p.get("y", self._screen_cy))
            elif mouse_action == "scroll":
                self.mouse.scroll(p.get("amount", 1))
            elif mouse_action == "tap":
                tap_key = p.get("tap_key", "")
                if tap_key:
                    self.keyboard.tap(tap_key)
            return

        # Legacy single-action execution
        modifiers = p.get("modifiers", [])

        try:
            for mod in modifiers:
                self.keyboard.press(mod)
                time.sleep(0.02)

            if t == ActionType.CLICK:
                self.mouse.click(p.get("x", self._screen_cx), p.get("y", self._screen_cy), "left")
            elif t == ActionType.RIGHT_CLICK:
                self.mouse.click(p.get("x", self._screen_cx), p.get("y", self._screen_cy), "right")
            elif t == ActionType.DOUBLE_CLICK:
                self.mouse.double_click(p.get("x", self._screen_cx), p.get("y", self._screen_cy))
            elif t == ActionType.KEYPRESS:
                self.keyboard.tap(p.get("key", "space"))
            elif t == ActionType.KEY_HOLD:
                # Non-blocking: use key_state to hold, don't sleep
                self.key_state.apply_state(
                    self.key_state.held_keys | {p.get("key", "w")}
                )
            elif t == ActionType.KEY_RELEASE:
                key = p.get("key", "")
                if key:
                    self.key_state.apply_state(
                        {k for k in self.key_state.held_keys
                         if k != resolve_key(key)}
                    )
            elif t == ActionType.DRAG:
                self.mouse.drag(p.get("x1", 0), p.get("y1", 0),
                                p.get("x2", 100), p.get("y2", 100))
            elif t == ActionType.MOVE:
                self.mouse.move_to(p.get("x", self._screen_cx), p.get("y", self._screen_cy))
            elif t == ActionType.SCROLL:
                self.mouse.scroll(p.get("amount", 1))
            elif t == ActionType.WAIT:
                time.sleep(p.get("duration", 0.5))
            elif t == ActionType.TYPE_STRING:
                self.keyboard.type_string(p.get("text", ""))

            for mod in reversed(modifiers):
                time.sleep(0.02)
                self.keyboard.release(mod)

        except Exception as e:
            for mod in reversed(modifiers):
                try:
                    self.keyboard.release(mod)
                except Exception:
                    pass
            logger.error(f"Action execution failed: {e}")


class MainWindow(QMainWindow):
    """Top-level application window with tabbed interface."""

    def __init__(self, shared_bus: SharedBus, config: Config):
        super().__init__()
        self.bus = shared_bus
        self.config = config

        self._vision_proc: Optional[VisionProcess] = None
        self._strategy_proc: Optional[StrategyProcess] = None
        self._action_executor: Optional[ActionExecutor] = None
        self._yolo_trainer: Optional[YOLOTrainer] = None
        self._yolo_stop_event: Optional[threading.Event] = None
        self._yolo_thread: Optional[threading.Thread] = None

        self.setWindowTitle("GameML - Universal Game AI Agent")
        self.setMinimumSize(800, 600)

        self._setup_toolbar()
        self._setup_tabs()
        self._setup_statusbar()

        # Connect training tab controls
        self.training_tab.control_bar.btn_start.clicked.connect(self._start_training)
        self.training_tab.control_bar.btn_demo.clicked.connect(self._start_demo)
        self.training_tab.control_bar.btn_stop.clicked.connect(self._stop_training)
        self.training_tab.control_bar.btn_pause.clicked.connect(self._toggle_pause)
        self.training_tab.control_bar.btn_yolo_train.clicked.connect(self._start_yolo_training)

        # Poll emergency flag so hotkey stop updates the GUI
        self._emergency_timer = QTimer(self)
        self._emergency_timer.timeout.connect(self._check_emergency)
        self._emergency_timer.start(500)

    def _setup_toolbar(self):
        toolbar = QToolBar()
        toolbar.setStyleSheet("QToolButton { color: #ff4444; font-weight: bold; }")
        self.addToolBar(toolbar)

        self.emergency_action = QAction("EMERGENCY STOP (F11)", self)
        self.emergency_action.triggered.connect(self._emergency_stop)
        toolbar.addAction(self.emergency_action)


    def _setup_tabs(self):
        self.tabs = QTabWidget()
        self.setCentralWidget(self.tabs)

        self.profile_tab = ProfileTab(self.config)
        self.training_tab = TrainingTab(self.bus, self.config)
        self.vision_tab = VisionTab(self.bus)
        self.reward_tab = RewardTab(self.bus)
        self.log_tab = LogTab(self.bus)

        self.tabs.addTab(self.profile_tab, "Profiles")
        self.tabs.addTab(self.training_tab, "Training")
        self.tabs.addTab(self.vision_tab, "Vision")
        self.tabs.addTab(self.reward_tab, "Rewards")
        self.tabs.addTab(self.log_tab, "Logs")

        # Refresh training profiles when profile tab changes
        self.profile_tab.profile_selected.connect(
            lambda _: self.training_tab.refresh_profiles()
        )

    def _setup_statusbar(self):
        self.global_status = StatusIndicator()
        self.status_label = QLabel("Ready")
        sb = self.statusBar()
        sb.addWidget(self.global_status)
        sb.addWidget(self.status_label)

    def _start_training(self):
        """Start vision and strategy processes."""
        try:
            logger.info("Start button clicked")

            params = self.training_tab.get_training_params()
            profile_name = params["profile"]
            logger.info(f"Profile: '{profile_name}'")

            if not profile_name:
                QMessageBox.warning(self, "Error", "Select a game profile first")
                return

            profile = self.config.load_profile(profile_name)
            if not profile:
                QMessageBox.warning(self, "Error", f"Profile '{profile_name}' not found")
                return

            # Find game window: try process name first, then window title
            hwnd = None
            if profile.process_name:
                hwnd = WindowManager.find_window_by_process(profile.process_name)
                if hwnd:
                    logger.info(f"Game window found by process: {profile.process_name} (hwnd={hwnd})")
            if not hwnd and profile.window_title:
                hwnd = WindowManager.find_window(profile.window_title)
                if hwnd:
                    logger.info(f"Game window found by title: {profile.window_title} (hwnd={hwnd})")

            coord_mapper = None
            capture_region = None

            if hwnd:
                coord_mapper = CoordinateMapper(hwnd)
                capture_region = coord_mapper.capture_region
                logger.info(f"Capture region: {capture_region}")
            else:
                search = profile.process_name or profile.window_title
                logger.warning(f"Game window not found: {search}, using full screen")

            self.bus.reset()

            # Start Vision process
            self._vision_proc = VisionProcess(
                shared_bus=self.bus,
                capture_region=capture_region,
                target_fps=params["target_fps"],
                model_path=profile.yolo_model_path,
                profile_name=profile_name,
                game_hwnd=hwnd,
            )
            self._vision_proc.start()
            logger.info("Vision process started")

            # Start Strategy process
            self._strategy_proc = StrategyProcess(
                shared_bus=self.bus,
                profile_name=profile_name,
                learning_rate=params["learning_rate"],
                gamma=params["gamma"],
                batch_size=params["batch_size"],
                reward_config=profile.reward_config or None,
            )
            self._strategy_proc.start()
            logger.info("Strategy process started")

            # Start action executor thread (non-blocking, separate from GUI)
            self._action_executor = ActionExecutor(self.bus, coord_mapper)
            self._action_executor.start()

            self.training_tab.control_bar.set_running()
            self.global_status.set_running()
            self.status_label.setText(f"Running: {profile_name}")
            logger.info("Training started successfully")

        except Exception as e:
            logger.error(f"Failed to start training: {e}", exc_info=True)
            QMessageBox.critical(
                self, "Start Failed",
                f"Failed to start training:\n\n{e}"
            )
            self.training_tab.control_bar.set_stopped()
            self.global_status.set_stopped()

    def _start_demo(self):
        """Start demo mode: vision + strategy (observing), no action executor."""
        try:
            logger.info("Demo Play button clicked")

            params = self.training_tab.get_training_params()
            profile_name = params["profile"]

            if not profile_name:
                QMessageBox.warning(self, "Error", "Select a game profile first")
                return

            profile = self.config.load_profile(profile_name)
            if not profile:
                QMessageBox.warning(self, "Error", f"Profile '{profile_name}' not found")
                return

            # Find game window
            hwnd = None
            if profile.process_name:
                hwnd = WindowManager.find_window_by_process(profile.process_name)
            if not hwnd and profile.window_title:
                hwnd = WindowManager.find_window(profile.window_title)

            coord_mapper = None
            capture_region = None
            if hwnd:
                coord_mapper = CoordinateMapper(hwnd)
                capture_region = coord_mapper.capture_region
                logger.info(f"Demo capture region: {capture_region}")
            else:
                logger.warning("Game window not found, using full screen")

            self.bus.reset()
            self.bus.demo_mode = True  # Enable demo BEFORE starting processes

            # Start Vision process (captures screen normally)
            self._vision_proc = VisionProcess(
                shared_bus=self.bus,
                capture_region=capture_region,
                target_fps=params["target_fps"],
                model_path=profile.yolo_model_path,
                profile_name=profile_name,
                game_hwnd=hwnd,
            )
            self._vision_proc.start()

            # Start Strategy process (observes human, doesn't output actions)
            self._strategy_proc = StrategyProcess(
                shared_bus=self.bus,
                profile_name=profile_name,
                learning_rate=params["learning_rate"],
                gamma=params["gamma"],
                batch_size=params["batch_size"],
                reward_config=profile.reward_config or None,
            )
            self._strategy_proc.start()

            # NO ActionExecutor — human controls the game directly
            self._action_executor = None

            self.training_tab.control_bar.set_demo_running()
            self.global_status.set_running()
            self.status_label.setText(f"Demo: {profile_name} — YOU play, RL learns")
            logger.info("Demo mode started — human plays, RL observes")

        except Exception as e:
            logger.error(f"Failed to start demo: {e}", exc_info=True)
            QMessageBox.critical(self, "Demo Failed", f"Failed to start demo:\n\n{e}")
            self.training_tab.control_bar.set_stopped()
            self.global_status.set_stopped()
            self.bus.demo_mode = False

    def _stop_training(self):
        """Stop all processes."""
        # Stop YOLO training if running
        if self._yolo_thread and self._yolo_thread.is_alive():
            self._stop_yolo_training()

        self.bus.stop_event.set()
        self.bus.trigger_emergency()

        if self._vision_proc and self._vision_proc.is_alive():
            self._vision_proc.join(timeout=2)
            if self._vision_proc.is_alive():
                self._vision_proc.terminate()

        if self._strategy_proc and self._strategy_proc.is_alive():
            self._strategy_proc.join(timeout=2)
            if self._strategy_proc.is_alive():
                self._strategy_proc.terminate()

        if self._action_executor:
            self._action_executor.stop()
            self._action_executor = None

        self._vision_proc = None
        self._strategy_proc = None

        self.bus.demo_mode = False
        self.training_tab.control_bar.set_stopped()
        self.global_status.set_stopped()
        self.status_label.setText("Stopped")
        logger.info("Training stopped")

    def _toggle_pause(self):
        """Toggle pause state."""
        if self.bus.pause_event.is_set():
            self.bus.pause_event.clear()
            self.training_tab.control_bar.set_resumed()
            self.status_label.setText("Running")
        else:
            self.bus.pause_event.set()
            self.training_tab.control_bar.set_paused()
            self.status_label.setText("Paused")

    def _start_yolo_training(self):
        """Start YOLO fine-tuning in a background thread (separate from gameplay)."""
        # If already running, stop it
        if self._yolo_thread and self._yolo_thread.is_alive():
            self._stop_yolo_training()
            return

        try:
            params = self.training_tab.get_training_params()
            yolo_params = self.training_tab.get_yolo_params()
            profile_name = params["profile"]

            if not profile_name:
                QMessageBox.warning(self, "Error", "Select a game profile first")
                return

            profile = self.config.load_profile(profile_name)
            if not profile:
                QMessageBox.warning(self, "Error", f"Profile '{profile_name}' not found")
                return

            # Find dataset: prefer VLM-labeled, fall back to auto-collected
            import os
            vlm_yaml = os.path.join("datasets", profile_name, "data.yaml")
            if not os.path.exists(vlm_yaml):
                QMessageBox.warning(
                    self, "No Dataset",
                    f"No YOLO dataset found at:\n{vlm_yaml}\n\n"
                    "Run pseudo-labeling first or collect data during gameplay."
                )
                return

            base_model = profile.yolo_model_path
            # Check for previously fine-tuned model
            meta_path = os.path.join("models", profile_name, "best_model.json")
            if os.path.exists(meta_path):
                try:
                    import json
                    with open(meta_path, "r", encoding="utf-8") as f:
                        meta = json.load(f)
                    saved = meta.get("model_path", "")
                    if saved and os.path.exists(saved):
                        base_model = saved
                        logger.info(f"Resuming from fine-tuned model: {saved}")
                except Exception:
                    pass

            self._yolo_stop_event = threading.Event()
            self._yolo_trainer = YOLOTrainer(base_model=base_model)

            def _run_yolo():
                try:
                    self.training_tab.yolo_status_label.setText("YOLO: Training...")
                    best_path = self._yolo_trainer.train(
                        data_yaml=os.path.abspath(vlm_yaml),
                        epochs=yolo_params["epochs"],
                        imgsz=yolo_params["imgsz"],
                        batch_size=yolo_params["batch_size"],
                        device="0",
                        project=os.path.join("models", profile_name),
                        name="yolo_finetune",
                        progress_callback=lambda line: self.training_tab.yolo_status_label.setText(
                            f"YOLO: {line[-60:]}" if len(line) > 60 else f"YOLO: {line}"
                        ),
                        stop_event=self._yolo_stop_event,
                    )
                    # Save best model path for future gameplay
                    self._save_yolo_model_path(profile_name, best_path)
                    self.training_tab.yolo_status_label.setText(f"YOLO: Done - {os.path.basename(best_path)}")
                    logger.info(f"YOLO fine-tune complete: {best_path}")
                except Exception as e:
                    self.training_tab.yolo_status_label.setText(f"YOLO: Failed - {e}")
                    logger.error(f"YOLO fine-tune failed: {e}")
                finally:
                    self._yolo_trainer = None
                    self._yolo_thread = None
                    self.training_tab.control_bar.set_yolo_stopped()

            self.training_tab.control_bar.set_yolo_training()
            self.status_label.setText(f"YOLO Training: {profile_name}")
            self._yolo_thread = threading.Thread(target=_run_yolo, daemon=True)
            self._yolo_thread.start()
            logger.info(f"YOLO fine-tune started: epochs={yolo_params['epochs']}, batch={yolo_params['batch_size']}")

        except Exception as e:
            logger.error(f"Failed to start YOLO training: {e}", exc_info=True)
            QMessageBox.critical(self, "YOLO Train Failed", f"Failed to start YOLO training:\n\n{e}")
            self.training_tab.control_bar.set_yolo_stopped()

    def _stop_yolo_training(self):
        """Stop YOLO fine-tuning."""
        if self._yolo_stop_event:
            self._yolo_stop_event.set()
        if self._yolo_trainer:
            self._yolo_trainer.kill()
        self.training_tab.yolo_status_label.setText("YOLO: Stopped")
        self.training_tab.control_bar.set_yolo_stopped()
        self.status_label.setText("Stopped")
        logger.info("YOLO fine-tune stopped")

    @staticmethod
    def _save_yolo_model_path(profile_name: str, best_path: str):
        """Persist the best YOLO model path for future gameplay sessions."""
        import os, json
        meta_dir = os.path.join("models", profile_name)
        os.makedirs(meta_dir, exist_ok=True)
        meta_path = os.path.join(meta_dir, "best_model.json")
        with open(meta_path, "w", encoding="utf-8") as f:
            json.dump({"model_path": best_path}, f)
        logger.info(f"Saved best YOLO model: {best_path}")

    def _check_emergency(self):
        """Poll emergency flag — updates GUI when hotkey triggers stop."""
        if self.bus.emergency and self.status_label.text() not in ("Stopped", "Ready", "EMERGENCY STOPPED"):
            self._stop_training()
            self.status_label.setText("EMERGENCY STOPPED")

    def _emergency_stop(self):
        """Manual emergency stop from GUI."""
        self.bus.trigger_emergency()
        self._stop_training()
        self.status_label.setText("EMERGENCY STOPPED")
        QMessageBox.warning(self, "Emergency Stop", "All processes terminated.")

    def closeEvent(self, event):
        """Clean up on window close — kill any orphan GPU subprocesses."""
        self._stop_training()
        self._kill_orphan_training_procs()
        event.accept()

    def _kill_orphan_training_procs(self):
        """Kill any lingering YOLO training subprocesses that hold VRAM."""
        try:
            import psutil
            current = psutil.Process()
            for child in current.children(recursive=True):
                try:
                    cmdline = " ".join(child.cmdline())
                    if "ultralytics" in cmdline or "YOLO" in cmdline:
                        logger.info(f"Killing orphan training process PID={child.pid}")
                        child.kill()
                except (psutil.NoSuchProcess, psutil.AccessDenied):
                    pass
        except ImportError:
            pass  # psutil not installed, skip
