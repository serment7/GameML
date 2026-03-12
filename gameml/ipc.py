"""Inter-Process Communication infrastructure."""

import multiprocessing as mp
from multiprocessing import Queue, Value, Event
from dataclasses import dataclass, field
from typing import Optional
import logging

logger = logging.getLogger(__name__)


@dataclass
class SharedBus:
    """Central IPC bus shared across all processes."""

    # Vision -> Strategy: detection results
    vision_queue: Queue = field(default_factory=lambda: Queue(maxsize=30))

    # Strategy -> Input: actions to execute
    action_queue: Queue = field(default_factory=lambda: Queue(maxsize=100))

    # Vision -> GUI: annotated frames for display
    gui_vision_queue: Queue = field(default_factory=lambda: Queue(maxsize=5))

    # All -> GUI: log records
    gui_log_queue: Queue = field(default_factory=lambda: Queue(maxsize=1000))

    # Strategy -> GUI: reward data points
    gui_reward_queue: Queue = field(default_factory=lambda: Queue(maxsize=500))

    # Strategy -> GUI: game state updates
    gui_state_queue: Queue = field(default_factory=lambda: Queue(maxsize=10))

    # Vision -> GUI: preview frames for training tab (separate from vision tab)
    gui_preview_queue: Queue = field(default_factory=lambda: Queue(maxsize=2))

    # GUI -> Strategy: manual reward signals from human operator
    manual_reward_queue: Queue = field(default_factory=lambda: Queue(maxsize=100))

    # Emergency flag - shared across all processes
    _emergency_flag: Optional[Value] = None

    # Demo mode flag - human plays, RL observes and learns
    _demo_mode_flag: Optional[Value] = None

    # Process heartbeat values
    _vision_heartbeat: Optional[Value] = None
    _strategy_heartbeat: Optional[Value] = None

    # Command events
    start_event: Event = field(default_factory=Event)
    stop_event: Event = field(default_factory=Event)
    pause_event: Event = field(default_factory=Event)

    def __post_init__(self):
        if self._emergency_flag is None:
            self._emergency_flag = Value('b', False)
        if self._demo_mode_flag is None:
            self._demo_mode_flag = Value('b', False)
        if self._vision_heartbeat is None:
            self._vision_heartbeat = Value('d', 0.0)
        if self._strategy_heartbeat is None:
            self._strategy_heartbeat = Value('d', 0.0)

    @property
    def emergency(self) -> bool:
        return bool(self._emergency_flag.value)

    @emergency.setter
    def emergency(self, val: bool):
        self._emergency_flag.value = val

    @property
    def demo_mode(self) -> bool:
        return bool(self._demo_mode_flag.value)

    @demo_mode.setter
    def demo_mode(self, val: bool):
        self._demo_mode_flag.value = val

    def trigger_emergency(self):
        """Set the emergency flag to stop all processes."""
        logger.critical("EMERGENCY STOP TRIGGERED")
        self._emergency_flag.value = True
        self.stop_event.set()

    def update_heartbeat(self, process_name: str):
        """Update heartbeat timestamp for a process."""
        import time
        ts = time.time()
        if process_name == "vision":
            self._vision_heartbeat.value = ts
        elif process_name == "strategy":
            self._strategy_heartbeat.value = ts

    def get_heartbeat(self, process_name: str) -> float:
        if process_name == "vision":
            return self._vision_heartbeat.value
        elif process_name == "strategy":
            return self._strategy_heartbeat.value
        return 0.0

    def drain_queue(self, q: Queue):
        """Empty a queue safely."""
        while not q.empty():
            try:
                q.get_nowait()
            except Exception:
                break

    def reset(self):
        """Reset all flags and drain all queues."""
        self._emergency_flag.value = False
        self.start_event.clear()
        self.stop_event.clear()
        self.pause_event.clear()
        self._vision_heartbeat.value = 0.0
        self._strategy_heartbeat.value = 0.0
        for q in [self.vision_queue, self.action_queue, self.gui_vision_queue,
                   self.gui_log_queue, self.gui_reward_queue, self.gui_state_queue,
                   self.gui_preview_queue, self.manual_reward_queue]:
            self.drain_queue(q)
