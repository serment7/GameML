"""High-level mouse controller with human-like behavior."""

import time
import logging
from typing import Optional, Tuple

from gameml.input.sendinput import (
    send_mouse_event, send_mouse_move_absolute,
    MOUSEEVENTF_LEFTDOWN, MOUSEEVENTF_LEFTUP,
    MOUSEEVENTF_RIGHTDOWN, MOUSEEVENTF_RIGHTUP,
    MOUSEEVENTF_WHEEL,
)
from gameml.input.timing import HumanTiming
from gameml.vision.coordinate import CoordinateMapper

logger = logging.getLogger(__name__)


class MouseController:
    """Mouse operations with human-like movement and jitter."""

    def __init__(
        self,
        coord_mapper: Optional[CoordinateMapper] = None,
        timing: Optional[HumanTiming] = None,
    ):
        self.coord = coord_mapper
        self.timing = timing or HumanTiming()

    def move_to(self, x: int, y: int, steps: int = 20):
        """Move mouse to (x, y) in game coordinates using Bezier curve."""
        # Clamp to game window
        if self.coord:
            x, y = self.coord.clamp(x, y)
            x, y = self.coord.game_to_screen(x, y)

        # Get current position
        import ctypes
        class POINT(ctypes.Structure):
            _fields_ = [("x", ctypes.c_long), ("y", ctypes.c_long)]
        pt = POINT()
        ctypes.windll.user32.GetCursorPos(ctypes.byref(pt))

        # Generate Bezier path
        path = self.timing.bezier_curve((pt.x, pt.y), (x, y), steps)

        for px, py in path:
            jx, jy = self.timing.movement_jitter()
            send_mouse_move_absolute(px + jx, py + jy)
            time.sleep(self.timing.action_delay() / steps)

        # Final exact position
        send_mouse_move_absolute(x, y)

    def click(self, x: int, y: int, button: str = "left"):
        """Click at game coordinates."""
        self.move_to(x, y)
        time.sleep(self.timing.action_delay())

        if button == "left":
            send_mouse_event(MOUSEEVENTF_LEFTDOWN, 0, 0)
            time.sleep(self.timing.key_hold_duration())
            send_mouse_event(MOUSEEVENTF_LEFTUP, 0, 0)
        elif button == "right":
            send_mouse_event(MOUSEEVENTF_RIGHTDOWN, 0, 0)
            time.sleep(self.timing.key_hold_duration())
            send_mouse_event(MOUSEEVENTF_RIGHTUP, 0, 0)

        logger.debug(f"Click ({button}) at ({x}, {y})")

    def double_click(self, x: int, y: int):
        """Double-click at game coordinates."""
        self.click(x, y, "left")
        time.sleep(0.05 + self.timing.action_delay() * 0.3)
        self.click(x, y, "left")

    def drag(self, x1: int, y1: int, x2: int, y2: int):
        """Drag from (x1,y1) to (x2,y2) in game coordinates."""
        self.move_to(x1, y1)
        time.sleep(self.timing.action_delay())

        send_mouse_event(MOUSEEVENTF_LEFTDOWN, 0, 0)
        time.sleep(0.05)

        self.move_to(x2, y2, steps=30)

        time.sleep(0.05)
        send_mouse_event(MOUSEEVENTF_LEFTUP, 0, 0)
        logger.debug(f"Drag ({x1},{y1}) -> ({x2},{y2})")

    def press(self, x: int, y: int, button: str = "left"):
        """Press (hold down) mouse button at game coordinates without releasing."""
        self.move_to(x, y)
        time.sleep(self.timing.action_delay())

        if button == "left":
            send_mouse_event(MOUSEEVENTF_LEFTDOWN, 0, 0)
        elif button == "right":
            send_mouse_event(MOUSEEVENTF_RIGHTDOWN, 0, 0)

        logger.debug(f"Mouse press ({button}) at ({x}, {y})")

    def release(self, button: str = "left"):
        """Release a held mouse button."""
        if button == "left":
            send_mouse_event(MOUSEEVENTF_LEFTUP, 0, 0)
        elif button == "right":
            send_mouse_event(MOUSEEVENTF_RIGHTUP, 0, 0)

        logger.debug(f"Mouse release ({button})")

    def scroll(self, amount: int, x: Optional[int] = None, y: Optional[int] = None):
        """Scroll at position. amount > 0 = up, < 0 = down."""
        if x is not None and y is not None:
            self.move_to(x, y)
            time.sleep(self.timing.action_delay())

        # WHEEL_DELTA = 120
        send_mouse_event(MOUSEEVENTF_WHEEL, 0, 0, amount * 120)
