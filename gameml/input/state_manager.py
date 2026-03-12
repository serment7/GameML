"""Key & mouse button state manager — enables simultaneous holds.

Instead of executing one action at a time, this tracks which keys and
mouse buttons should be held down, enabling combinations like
"hold W + hold right_click" (move forward + mine in Factorio).
"""

import time
import logging
from typing import Dict, Set, Optional

from gameml.input.keyboard import KeyboardController, resolve_key, BLOCKED_VK
from gameml.input.mouse import MouseController
from gameml.input.timing import HumanTiming
from gameml.constants import VK

# Dangerous key combos that must never be held simultaneously
# Each entry is a frozenset of VK codes
BLOCKED_COMBOS = [
    frozenset({VK.SHIFT, VK.TAB}),       # Steam overlay
    frozenset({VK.MENU, VK.TAB}),         # Alt+Tab (window switch)
    frozenset({VK.MENU, VK.F4}),          # Alt+F4 (close window)
]

# Virtual mouse button identifiers (not real VK codes, internal-only)
MOUSE_LEFT = "mouse_left"
MOUSE_RIGHT = "mouse_right"
MOUSE_BUTTONS = {MOUSE_LEFT, MOUSE_RIGHT}

logger = logging.getLogger(__name__)


class KeyStateManager:
    """Manages keyboard + mouse button state — tracks what is currently held.

    Each frame, the tactical agent outputs a desired state:
    - keyboard keys that should be held (set of key names)
    - mouse buttons that should be held (set of MOUSE_LEFT / MOUSE_RIGHT)

    This manager computes the diff and sends only the necessary
    press/release events.
    """

    def __init__(self, keyboard: KeyboardController,
                 mouse: Optional[MouseController] = None):
        self.keyboard = keyboard
        self.mouse = mouse
        self._held_keys: Set[int] = set()       # VK codes currently held
        self._held_mouse: Set[str] = set()       # mouse buttons currently held
        self._mouse_hold_pos: Dict[str, tuple] = {}  # button → (x, y) where pressed

    @property
    def held_keys(self) -> Set[int]:
        return set(self._held_keys)

    @property
    def held_mouse(self) -> Set[str]:
        return set(self._held_mouse)

    def apply_state(self, desired_keys: Set[str]):
        """Apply desired keyboard key state — press new keys, release old ones.

        Args:
            desired_keys: Set of key names that should be held down.
                          (mouse buttons are handled separately via apply_mouse_state)
        """
        # Resolve to VK codes, filtering blocked keys
        desired_vk = set()
        for key in desired_keys:
            try:
                vk = resolve_key(key)
                if vk not in BLOCKED_VK:
                    desired_vk.add(vk)
            except ValueError:
                pass

        # Block dangerous key combos (e.g. Shift+Tab = Steam overlay)
        for combo in BLOCKED_COMBOS:
            if combo.issubset(desired_vk):
                # Remove the non-modifier key from the combo to break it
                for vk in combo:
                    if vk not in (VK.SHIFT, VK.CONTROL, VK.MENU):
                        desired_vk.discard(vk)
                        logger.warning(f"Blocked dangerous combo: {combo}")
                        break

        # Keys to release (currently held but not desired)
        to_release = self._held_keys - desired_vk
        # Keys to press (desired but not currently held)
        to_press = desired_vk - self._held_keys

        # Release first, then press (safer order)
        for vk in to_release:
            try:
                from gameml.input.sendinput import send_key_event, KEYEVENTF_KEYUP
                send_key_event(vk, 0, KEYEVENTF_KEYUP)
            except Exception as e:
                logger.error(f"Failed to release key {vk:#x}: {e}")
            self._held_keys.discard(vk)

        for vk in to_press:
            try:
                from gameml.input.sendinput import send_key_event
                send_key_event(vk, 0, 0)
            except Exception as e:
                logger.error(f"Failed to press key {vk:#x}: {e}")
            self._held_keys.add(vk)

    def apply_mouse_state(self, desired_buttons: Set[str],
                          x: int = 0, y: int = 0):
        """Apply desired mouse button state — hold/release mouse buttons.

        Args:
            desired_buttons: Set of MOUSE_LEFT / MOUSE_RIGHT that should be held.
            x, y: Game coordinates for any newly pressed button.
        """
        if self.mouse is None:
            return

        desired = desired_buttons & MOUSE_BUTTONS
        to_release = self._held_mouse - desired
        to_press = desired - self._held_mouse

        for btn in to_release:
            button = "left" if btn == MOUSE_LEFT else "right"
            try:
                self.mouse.release(button)
            except Exception as e:
                logger.error(f"Failed to release mouse {button}: {e}")
            self._held_mouse.discard(btn)
            self._mouse_hold_pos.pop(btn, None)

        for btn in to_press:
            button = "left" if btn == MOUSE_LEFT else "right"
            try:
                self.mouse.press(x, y, button)
            except Exception as e:
                logger.error(f"Failed to press mouse {button}: {e}")
            self._held_mouse.add(btn)
            self._mouse_hold_pos[btn] = (x, y)

    def release_all(self):
        """Release all held keys and mouse buttons (safety)."""
        for vk in list(self._held_keys):
            try:
                from gameml.input.sendinput import send_key_event, KEYEVENTF_KEYUP
                send_key_event(vk, 0, KEYEVENTF_KEYUP)
            except Exception:
                pass
        self._held_keys.clear()

        if self.mouse:
            for btn in list(self._held_mouse):
                button = "left" if btn == MOUSE_LEFT else "right"
                try:
                    self.mouse.release(button)
                except Exception:
                    pass
        self._held_mouse.clear()
        self._mouse_hold_pos.clear()

    def is_held(self, key: str) -> bool:
        try:
            vk = resolve_key(key)
            return vk in self._held_keys
        except ValueError:
            return False

    def is_mouse_held(self, button: str) -> bool:
        return button in self._held_mouse
