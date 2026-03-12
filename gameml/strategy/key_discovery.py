"""Dynamic key mapping discovery via LLM inference and exploration.

Two phases:
1. LLM Inference: Extract key bindings from wiki/YouTube knowledge
2. Exploration: Try unknown keys, observe screen changes, learn effects
"""

import os
import json
import time
import logging
import hashlib
from typing import List, Dict, Optional, Tuple
from dataclasses import dataclass, field, asdict

import numpy as np

from gameml.types import Action, GameState
from gameml.constants import ActionType, VK
from gameml.utils.llm import call_llm_json

logger = logging.getLogger(__name__)

# Keys that are NEVER allowed to be pressed
BLOCKED_KEYS = frozenset({
    "escape", "esc",           # Could open pause menu / exit game
    "tab",                     # Could open inventory/menu in many games
    "alt+f4",                  # Close window
    "alt+tab",                 # Switch window
    "shift+tab",               # Steam overlay
    "alt+left", "alt+right",  # Window navigation (UI only, not gameplay)
    "ctrl+alt+delete",         # System interrupt
    "win",                     # Start menu
    "f1", "f2", "f3", "f4", "f5", "f6",  # Function keys
    "f7", "f8", "f9", "f10", "f11", "f12",
})

# All candidate keys the explorer may try
EXPLORABLE_KEYS = [
    # Letters
    *list("abcdefghijklmnopqrstuvwxyz"),
    # Numbers
    *list("1234567890"),
    # Common game keys
    "space", "shift", "ctrl", "enter",
    "left", "right", "up", "down",
]

# Remove blocked keys from explorable set
EXPLORABLE_KEYS = [k for k in EXPLORABLE_KEYS if k.lower() not in BLOCKED_KEYS]

LLM_KEYBIND_PROMPT = """You are analyzing a game's controls. Based on the following game knowledge (wiki pages, gameplay descriptions), extract all keyboard/mouse bindings you can find.

=== Game Knowledge ===
{knowledge_context}

Return a JSON object mapping action descriptions to keys. Example:
{{
  "move_forward": {{"key": "w", "type": "hold", "description": "Move forward"}},
  "move_left": {{"key": "a", "type": "hold", "description": "Move left"}},
  "jump": {{"key": "space", "type": "tap", "description": "Jump"}},
  "attack": {{"key": "left_click", "type": "tap", "description": "Primary attack"}},
  "interact": {{"key": "e", "type": "tap", "description": "Interact with object"}},
  "inventory": {{"key": "i", "type": "tap", "description": "Open inventory"}},
  "hotbar_1": {{"key": "1", "type": "tap", "description": "Select hotbar slot 1"}},
  "split_stack": {{"key": "left_click", "modifiers": ["ctrl"], "type": "tap", "description": "Split item stack"}},
  "sprint": {{"key": "w", "modifiers": ["ctrl"], "type": "hold", "description": "Sprint forward"}},
  "sneak": {{"key": "shift", "type": "hold", "description": "Sneak/crouch"}}
}}

Rules:
- "type" is either "tap" (press and release) or "hold" (hold while moving)
- "modifiers" is an optional list of modifier keys: ["ctrl"], ["shift"], ["alt"], ["ctrl", "shift"], etc.
- Include mouse actions as "left_click", "right_click", "middle_click", "scroll_up", "scroll_down"
- Mouse combos: {{"key": "left_click", "modifiers": ["ctrl"], ...}} for ctrl+click etc.
- Only include bindings you are confident about from the knowledge
- Do NOT include Escape or any system keys (alt+f4, alt+tab, etc.)
- Return ONLY the JSON object, no other text
"""


@dataclass
class KeyBinding:
    key: str
    action_type: str  # "tap", "hold", "click"
    description: str
    modifiers: List[str] = field(default_factory=list)  # ["ctrl"], ["shift"], etc.
    source: str = "unknown"  # "llm", "explored", "default"
    confidence: float = 0.5
    effect_score: float = 0.0  # How much screen change this key causes


@dataclass
class KeyMap:
    """Dynamic key mapping for a game."""
    bindings: Dict[str, KeyBinding] = field(default_factory=dict)
    explored_keys: Dict[str, float] = field(default_factory=dict)  # key -> effect_score
    blocked_keys: List[str] = field(default_factory=lambda: list(BLOCKED_KEYS))

    def to_actions(self) -> List[Action]:
        """Convert key map to a list of Actions for the tactical agent."""
        actions = []

        for name, kb in self.bindings.items():
            key = kb.key.lower()
            mods = [m.lower() for m in kb.modifiers] if kb.modifiers else []

            # Safety: never include blocked keys
            if key in BLOCKED_KEYS:
                continue
            combo = "+".join(mods + [key])
            if combo in BLOCKED_KEYS:
                continue

            if key in ("left_click", "right_click", "middle_click"):
                atype = {
                    "left_click": ActionType.CLICK,
                    "right_click": ActionType.RIGHT_CLICK,
                    "middle_click": ActionType.CLICK,
                }[key]
                actions.append(Action(
                    action_type=atype,
                    params={"target": "nearest_entity", "modifiers": mods},
                    description=kb.description,
                ))
            elif key in ("scroll_up", "scroll_down"):
                amount = 1 if key == "scroll_up" else -1
                actions.append(Action(
                    action_type=ActionType.SCROLL,
                    params={"amount": amount, "modifiers": mods},
                    description=kb.description,
                ))
            elif kb.action_type == "hold":
                actions.append(Action(
                    action_type=ActionType.KEY_HOLD,
                    params={"key": key, "duration": 0.3, "modifiers": mods},
                    description=kb.description,
                ))
            else:
                actions.append(Action(
                    action_type=ActionType.KEYPRESS,
                    params={"key": key, "modifiers": mods},
                    description=kb.description,
                ))

        # Always include mouse clicks and wait
        base_actions = [
            Action(ActionType.CLICK, {"target": "random_detection"},
                   description="Click random object"),
            Action(ActionType.WAIT, {"duration": 0.5},
                   description="Wait/Observe"),
        ]

        seen = {a.description for a in actions}
        for ba in base_actions:
            if ba.description not in seen:
                actions.append(ba)

        return actions

    def save(self, path: str):
        os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
        data = {
            "bindings": {k: asdict(v) for k, v in self.bindings.items()},
            "explored_keys": self.explored_keys,
        }
        with open(path, "w", encoding="utf-8") as f:
            json.dump(data, f, indent=2, ensure_ascii=False)

    @classmethod
    def load(cls, path: str) -> "KeyMap":
        if not os.path.exists(path):
            return cls()
        with open(path, "r", encoding="utf-8") as f:
            data = json.load(f)
        km = cls()
        for k, v in data.get("bindings", {}).items():
            # Fix legacy bug: modifiers stored as string instead of list
            if isinstance(v.get("modifiers"), str):
                v["modifiers"] = [] if v["modifiers"] == "default" else [v["modifiers"]]
            km.bindings[k] = KeyBinding(**v)
        km.explored_keys = data.get("explored_keys", {})
        return km


class KeyDiscovery:
    """Discovers game key bindings through LLM + exploration."""

    def __init__(
        self,
        profile_name: str,
    ):
        self.profile_name = profile_name
        self._keymap_path = os.path.join("data", profile_name, "keymap.json")
        self.keymap = KeyMap.load(self._keymap_path)

    # --- Phase 1: LLM-based inference from knowledge -----------------------

    def infer_from_knowledge(self, knowledge_context: str) -> KeyMap:
        """Ask LLM to extract key bindings from game knowledge.

        Skips LLM call if keymap already has non-default bindings (e.g.
        manually configured or from a previous successful LLM run).
        """
        # Skip LLM if keymap already has substantive bindings
        non_default = [b for b in self.keymap.bindings.values()
                       if b.source != "default"]
        if non_default:
            logger.info(f"Keymap already has {len(non_default)} configured bindings, "
                        f"skipping LLM inference")
            return self.keymap

        if not knowledge_context or knowledge_context == "No relevant knowledge found.":
            logger.info("No knowledge available for key inference, using defaults")
            self._apply_defaults()
            return self.keymap

        prompt = LLM_KEYBIND_PROMPT.format(knowledge_context=knowledge_context)

        try:
            result = call_llm_json(prompt, max_tokens=2000)

            # Result may be the bindings dict directly, or wrapped
            bindings = result if isinstance(result, dict) else {}
            count = 0

            for name, info in bindings.items():
                # Skip non-dict values (malformed response)
                if not isinstance(info, dict):
                    continue

                key = info.get("key", "").lower()
                if not key:
                    continue
                if key in BLOCKED_KEYS:
                    logger.warning(f"LLM suggested blocked key '{key}' for {name}, skipping")
                    continue

                mods = [m.lower() for m in info.get("modifiers", [])]
                self.keymap.bindings[name] = KeyBinding(
                    key=key,
                    action_type=info.get("type", "tap"),
                    description=info.get("description", name),
                    modifiers=mods,
                    source="llm",
                    confidence=0.8,
                )
                count += 1

            logger.info(f"LLM inferred {count} key bindings")

        except Exception as e:
            logger.error(f"LLM key inference failed: {e}")
            self._apply_defaults()

        self.keymap.save(self._keymap_path)
        return self.keymap

    def _apply_defaults(self):
        """Apply common game key defaults (WASD + mouse)."""
        defaults = {
            "move_forward": KeyBinding(key="w", action_type="hold", description="Move forward", source="default", confidence=0.3),
            "move_left": KeyBinding(key="a", action_type="hold", description="Move left", source="default", confidence=0.3),
            "move_backward": KeyBinding(key="s", action_type="hold", description="Move backward", source="default", confidence=0.3),
            "move_right": KeyBinding(key="d", action_type="hold", description="Move right", source="default", confidence=0.3),
            "jump": KeyBinding(key="space", action_type="tap", description="Jump", source="default", confidence=0.3),
            "interact": KeyBinding(key="e", action_type="tap", description="Interact", source="default", confidence=0.3),
            "attack": KeyBinding(key="left_click", action_type="tap", description="Attack", source="default", confidence=0.5),
            "use_item": KeyBinding(key="right_click", action_type="tap", description="Use item", source="default", confidence=0.5),
            "hotbar_1": KeyBinding(key="1", action_type="tap", description="Hotbar slot 1", source="default", confidence=0.2),
            "hotbar_2": KeyBinding(key="2", action_type="tap", description="Hotbar slot 2", source="default", confidence=0.2),
            "hotbar_3": KeyBinding(key="3", action_type="tap", description="Hotbar slot 3", source="default", confidence=0.2),
        }
        for name, kb in defaults.items():
            if name not in self.keymap.bindings:
                self.keymap.bindings[name] = kb

    # --- Phase 2: Exploration via random key testing -----------------------

    def get_exploration_action(self) -> Optional[Action]:
        """Get a random unexplored key to test.

        Returns an Action, or None if all keys have been explored.
        """
        # Find keys not yet explored
        untested = [
            k for k in EXPLORABLE_KEYS
            if k not in self.keymap.explored_keys
            and k not in BLOCKED_KEYS
        ]

        if not untested:
            return None

        # Pick a random untested key
        import random
        key = random.choice(untested)

        return Action(
            action_type=ActionType.KEYPRESS,
            params={"key": key, "_exploring": True},
            description=f"Explore key: {key}",
        )

    def record_exploration_result(
        self,
        key: str,
        before_frame: np.ndarray,
        after_frame: np.ndarray,
        before_state: GameState,
        after_state: GameState,
    ):
        """Record the effect of pressing a key during exploration.

        Compares before/after frames and states to estimate the key's effect.
        """
        if key in BLOCKED_KEYS:
            return

        # Calculate visual change (mean absolute pixel difference)
        if before_frame is not None and after_frame is not None:
            # Resize to small for fast comparison
            h, w = 64, 64
            import cv2
            bf = cv2.resize(before_frame, (w, h)).astype(np.float32)
            af = cv2.resize(after_frame, (w, h)).astype(np.float32)
            pixel_diff = np.mean(np.abs(af - bf)) / 255.0
        else:
            pixel_diff = 0.0

        # Calculate state change
        state_change = 0.0

        # HP changed?
        if abs(after_state.hp_ratio - before_state.hp_ratio) > 0.01:
            state_change += 0.5

        # Position changed?
        if before_state.position and after_state.position:
            dx = after_state.position[0] - before_state.position[0]
            dy = after_state.position[1] - before_state.position[1]
            dist = (dx * dx + dy * dy) ** 0.5
            if dist > 5:
                state_change += 0.3

        # Inventory changed?
        if after_state.inventory != before_state.inventory:
            state_change += 0.4

        # Detection count changed significantly?
        det_diff = abs(len(after_state.detections) - len(before_state.detections))
        if det_diff > 2:
            state_change += 0.2

        effect_score = min(1.0, pixel_diff * 2 + state_change)
        self.keymap.explored_keys[key] = effect_score

        # If key has significant effect, auto-register it
        if effect_score > 0.15:
            action_name = f"discovered_{key}"
            if action_name not in self.keymap.bindings:
                self.keymap.bindings[action_name] = KeyBinding(
                    key=key,
                    action_type="tap",
                    description=f"Key '{key}' (effect: {effect_score:.2f})",
                    source="explored",
                    confidence=min(0.9, effect_score + 0.3),
                    effect_score=effect_score,
                )
                logger.info(f"Discovered effective key: '{key}' (score={effect_score:.2f})")
        else:
            logger.debug(f"Key '{key}' had low effect ({effect_score:.2f})")

        self.keymap.save(self._keymap_path)

    @property
    def exploration_progress(self) -> float:
        """How much of the key space has been explored (0-1)."""
        if not EXPLORABLE_KEYS:
            return 1.0
        return len(self.keymap.explored_keys) / len(EXPLORABLE_KEYS)

    # --- LLM helpers -------------------------------------------------------

    @staticmethod
    def _parse_llm_response(text: str) -> dict:
        try:
            return json.loads(text)
        except json.JSONDecodeError:
            start = text.find("{")
            end = text.rfind("}") + 1
            if start >= 0 and end > start:
                return json.loads(text[start:end])
            return {}
