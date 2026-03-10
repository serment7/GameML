"""Key state manager — enables simultaneous key holds + mouse actions.

Instead of executing one action at a time, this tracks which keys should be
held down and which should be released, enabling combinations like
"hold W + hold Shift + click" (move forward + sprint + shoot).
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

logger = logging.getLogger(__name__)


class KeyStateManager:
    """Manages keyboard state — tracks which keys are currently held.

    Each frame, the tactical agent outputs a desired key state (set of keys
    that should be held). This manager computes the diff and sends only
    the necessary press/release events.
    """

    def __init__(self, keyboard: KeyboardController):
        self.keyboard = keyboard
        self._held_keys: Set[int] = set()  # VK codes currently held down

    @property
    def held_keys(self) -> Set[int]:
        return set(self._held_keys)

    def apply_state(self, desired_keys: Set[str]):
        """Apply desired key state — press new keys, release old ones.

        Args:
            desired_keys: Set of key names that should be held down.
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

    def release_all(self):
        """Release all held keys (safety)."""
        for vk in list(self._held_keys):
            try:
                from gameml.input.sendinput import send_key_event, KEYEVENTF_KEYUP
                send_key_event(vk, 0, KEYEVENTF_KEYUP)
            except Exception:
                pass
        self._held_keys.clear()

    def is_held(self, key: str) -> bool:
        try:
            vk = resolve_key(key)
            return vk in self._held_keys
        except ValueError:
            return False
