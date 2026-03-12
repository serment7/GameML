"""Capture human player's keyboard/mouse input for demonstration learning.

In demo mode the RL agent observes the human playing and learns from
their actions + the automatic reward signals. The human's inputs are
encoded into the same action format the RL uses (hold_keys + mouse_action
+ target_grid_cell) so they go directly into the experience buffer.
"""

import ctypes
import ctypes.wintypes
import logging
from typing import List, Set, Tuple

from gameml.types import GameState, Action
from gameml.constants import ActionType

logger = logging.getLogger(__name__)

GetAsyncKeyState = ctypes.windll.user32.GetAsyncKeyState
GetCursorPos = ctypes.windll.user32.GetCursorPos

# VK codes for keys we track
_VK_MAP = {
    "w": 0x57, "a": 0x41, "s": 0x53, "d": 0x44,
    "e": 0x45, "r": 0x52, "q": 0x51, "f": 0x46,
    "z": 0x5A, "c": 0x43, "t": 0x54, "b": 0x42,
    "g": 0x47, "y": 0x59, "x": 0x58, "v": 0x56,
    "1": 0x31, "2": 0x32, "3": 0x33, "4": 0x34, "5": 0x35,
    "shift": 0x10, "ctrl": 0x11, "alt": 0x12,
    "space": 0x20,
}
VK_LBUTTON = 0x01
VK_RBUTTON = 0x02


class DemoCapture:
    """Captures human input and converts to RL-compatible action encoding."""

    def __init__(self, hold_keys: List[str], n_mouse: int,
                 grid_w: int = 8, grid_h: int = 6):
        """
        Args:
            hold_keys: List of holdable key names (must match TacticalAgent.hold_keys)
            n_mouse: Number of mouse/tap actions in the action table
            grid_w: Mouse target grid width
            grid_h: Mouse target grid height
        """
        self.hold_keys = hold_keys
        self.n_mouse = n_mouse
        self.grid_w = grid_w
        self.grid_h = grid_h

        # Screen dimensions for coordinate normalization
        self._screen_w = float(ctypes.windll.user32.GetSystemMetrics(0))
        self._screen_h = float(ctypes.windll.user32.GetSystemMetrics(1))

        # Previous button state for edge detection (tap vs hold)
        self._prev_lmb = False
        self._prev_rmb = False
        self._prev_keys: Set[str] = set()

    def capture(self, state: GameState) -> Tuple[Action, Set[str], int, int]:
        """Capture current human input state.

        Returns:
            (action, active_hold_keys, mouse_action_idx, target_grid_idx)
            These can be fed directly into TacticalAgent's encoding.
        """
        # --- Capture held keys ---
        active_holds = set()
        for key_name in self.hold_keys:
            if key_name in ("left_hold", "right_hold"):
                continue  # handled separately below
            vk = _VK_MAP.get(key_name.lower())
            if vk and (GetAsyncKeyState(vk) & 0x8000):
                active_holds.add(key_name)

        # Mouse button holds
        lmb_down = bool(GetAsyncKeyState(VK_LBUTTON) & 0x8000)
        rmb_down = bool(GetAsyncKeyState(VK_RBUTTON) & 0x8000)

        if lmb_down and "left_hold" in self.hold_keys:
            active_holds.add("left_hold")
        if rmb_down and "right_hold" in self.hold_keys:
            active_holds.add("right_hold")

        # --- Detect mouse action type (tap = edge, not hold) ---
        mouse_action_idx = self.n_mouse - 1  # default: WAIT (last action)

        lmb_tap = lmb_down and not self._prev_lmb
        rmb_tap = rmb_down and not self._prev_rmb

        if lmb_tap:
            mouse_action_idx = 0  # click nearest (first action)
        elif rmb_tap:
            # Find right_click action in the table, or use first
            mouse_action_idx = min(1, self.n_mouse - 1)

        # Detect tap keys (edge: down now, wasn't before)
        current_keys = set()
        for key_name, vk in _VK_MAP.items():
            if GetAsyncKeyState(vk) & 0x8000:
                current_keys.add(key_name)

        new_taps = current_keys - self._prev_keys
        # If a non-hold key was just tapped, find its index in mouse_actions
        # (we don't have the exact mapping, so we just note it happened)

        self._prev_lmb = lmb_down
        self._prev_rmb = rmb_down
        self._prev_keys = current_keys

        # --- Cursor position → grid cell ---
        class POINT(ctypes.Structure):
            _fields_ = [("x", ctypes.c_long), ("y", ctypes.c_long)]
        pt = POINT()
        GetCursorPos(ctypes.byref(pt))

        fw = float(getattr(state, '_frame_width', 0) or self._screen_w)
        fh = float(getattr(state, '_frame_height', 0) or self._screen_h)
        col = min(int(pt.x / fw * self.grid_w), self.grid_w - 1)
        row = min(int(pt.y / fh * self.grid_h), self.grid_h - 1)
        target_idx = row * self.grid_w + col

        # --- Build Action object (for reward calculation) ---
        kb_holds = {k for k in active_holds if k not in ("left_hold", "right_hold")}
        mouse_holds = {k for k in active_holds if k in ("left_hold", "right_hold")}

        mouse_action_str = None
        if lmb_tap:
            mouse_action_str = "click"
        elif rmb_tap:
            mouse_action_str = "right_click"
        elif lmb_down or rmb_down:
            mouse_action_str = "move"

        action = Action(
            action_type=ActionType.COMPOSITE,
            params={
                "hold_keys": list(kb_holds),
                "hold_mouse": list(mouse_holds),
                "mouse_action": mouse_action_str,
                "x": pt.x,
                "y": pt.y,
            },
            description=f"Demo: {'+'.join(sorted(active_holds)) or 'idle'} @({col},{row})",
        )

        return action, active_holds, mouse_action_idx, target_idx
