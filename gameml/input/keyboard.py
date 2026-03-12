"""High-level keyboard controller with human-like timing."""

import time
import logging
from typing import Optional

from gameml.input.sendinput import send_key_event, KEYEVENTF_KEYUP
from gameml.input.timing import HumanTiming
from gameml.constants import VK

logger = logging.getLogger(__name__)

# Character to virtual key code mapping
CHAR_TO_VK = {}
for c in "ABCDEFGHIJKLMNOPQRSTUVWXYZ":
    CHAR_TO_VK[c.lower()] = getattr(VK, f"KEY_{c}")
    CHAR_TO_VK[c] = getattr(VK, f"KEY_{c}")
for d in "0123456789":
    CHAR_TO_VK[d] = getattr(VK, f"KEY_{d}")
CHAR_TO_VK[" "] = VK.SPACE
CHAR_TO_VK["\t"] = VK.TAB
CHAR_TO_VK["\n"] = VK.RETURN

# Common key name aliases
KEY_ALIASES = {
    "space": VK.SPACE,
    "enter": VK.RETURN,
    "return": VK.RETURN,
    "tab": VK.TAB,
    "escape": VK.ESCAPE,
    "esc": VK.ESCAPE,
    "backspace": VK.BACK,
    "shift": VK.SHIFT,
    "ctrl": VK.CONTROL,
    "control": VK.CONTROL,
    "alt": VK.MENU,
    "left": VK.LEFT,
    "right": VK.RIGHT,
    "up": VK.UP,
    "down": VK.DOWN,
    "f1": VK.F1, "f2": VK.F2, "f3": VK.F3, "f4": VK.F4,
    "f5": VK.F5, "f6": VK.F6, "f7": VK.F7, "f8": VK.F8,
    "f9": VK.F9, "f10": VK.F10, "f11": VK.F11, "f12": VK.F12,
}


# Keys that must NEVER be sent by the agent
BLOCKED_VK = {
    VK.ESCAPE,  # ESC - could open pause/exit
    VK.TAB,     # Tab - could open inventory/menu
    VK.F1, VK.F2, VK.F3, VK.F4, VK.F5, VK.F6,
    VK.F7, VK.F8, VK.F9, VK.F10, VK.F11, VK.F12,
}


def resolve_key(key: str) -> int:
    """Resolve a key name or character to a virtual key code."""
    if isinstance(key, int):
        if key in BLOCKED_VK:
            raise ValueError(f"Blocked key: vk={key:#x}")
        return key
    key_lower = key.lower()
    if key_lower in ("escape", "esc"):
        raise ValueError("ESC key is blocked for safety")
    if key_lower in KEY_ALIASES:
        return KEY_ALIASES[key_lower]
    if key in CHAR_TO_VK:
        return CHAR_TO_VK[key]
    raise ValueError(f"Unknown key: {key}")


class KeyboardController:
    """Keyboard operations with human-like timing."""

    def __init__(self, timing: Optional[HumanTiming] = None):
        self.timing = timing or HumanTiming()

    def press(self, key):
        """Press a key down."""
        vk = resolve_key(key)
        send_key_event(vk, 0, 0)

    def release(self, key):
        """Release a key."""
        vk = resolve_key(key)
        send_key_event(vk, 0, KEYEVENTF_KEYUP)

    def tap(self, key, hold_ms: Optional[float] = None):
        """Press and release a key with human-like hold duration."""
        vk = resolve_key(key)
        send_key_event(vk, 0, 0)
        if hold_ms is not None:
            time.sleep(hold_ms / 1000.0)
        else:
            time.sleep(self.timing.key_hold_duration())
        send_key_event(vk, 0, KEYEVENTF_KEYUP)
        logger.debug(f"Tap key: {key} (vk={vk:#x})")

    def type_string(self, text: str):
        """Type a string character by character with human-like delays."""
        for char in text:
            needs_shift = char.isupper() or char in '!@#$%^&*()_+{}|:"<>?'
            if needs_shift:
                self.press("shift")
                time.sleep(0.02)

            try:
                vk = resolve_key(char.lower() if char.isalpha() else char)
                send_key_event(vk, 0, 0)
                time.sleep(self.timing.key_hold_duration())
                send_key_event(vk, 0, KEYEVENTF_KEYUP)
            except ValueError:
                logger.warning(f"Cannot type character: {char}")

            if needs_shift:
                time.sleep(0.02)
                self.release("shift")

            time.sleep(self.timing.action_delay() * 0.5)

    def combo(self, *keys):
        """Press a key combination (e.g., combo('ctrl', 'c'))."""
        for key in keys:
            self.press(key)
            time.sleep(0.02)

        time.sleep(self.timing.key_hold_duration())

        for key in reversed(keys):
            self.release(key)
            time.sleep(0.02)

    def hold(self, key, duration_sec: float):
        """Hold a key for a specified duration."""
        self.press(key)
        time.sleep(duration_sec)
        self.release(key)
