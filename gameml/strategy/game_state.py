"""Game state aggregation from raw detections."""

import time
import logging
from typing import List, Optional, Dict
from collections import deque

from gameml.types import BoundingBox, DetectionResult, GameState

logger = logging.getLogger(__name__)


class GameStateBuilder:
    """Aggregates raw YOLO detections into structured game state."""

    def __init__(self, history_size: int = 30):
        self.history: deque = deque(maxlen=history_size)
        self._prev_hp = 1.0

    def build(self, detection: DetectionResult) -> GameState:
        """Build a GameState from a DetectionResult."""
        boxes = detection.boxes

        hp_ratio = self._extract_hp(boxes)
        inventory = self._extract_inventory(boxes)
        position = self._extract_position(boxes)
        entities = self._extract_entities(boxes)

        state = GameState(
            frame_id=detection.frame_id,
            timestamp=detection.timestamp,
            detections=boxes,
            hp_ratio=hp_ratio,
            inventory=inventory,
            position=position,
            nearby_entities=entities,
        )
        # Attach frame dimensions for coordinate calculations
        state._frame_width = detection.frame_width
        state._frame_height = detection.frame_height

        self.history.append(state)
        return state

    def _extract_hp(self, boxes: List[BoundingBox]) -> float:
        """Extract HP ratio from detected health bar.

        This is a heuristic: look for 'hp_bar' class detections
        and estimate fill ratio from bounding box width.
        """
        for box in boxes:
            if "hp" in box.class_name.lower() or "health" in box.class_name.lower():
                # Assume HP bar width correlates with HP percentage
                # This would be refined per game profile
                self._prev_hp = min(1.0, box.width / 200.0)
                return self._prev_hp
        return self._prev_hp

    def _extract_inventory(self, boxes: List[BoundingBox]) -> Dict[str, int]:
        """Extract inventory items from detections."""
        inventory = {}
        for box in boxes:
            name = box.class_name.lower()
            if "item" in name or "slot" in name:
                inventory[box.class_name] = inventory.get(box.class_name, 0) + 1
        return inventory

    def _extract_position(self, boxes: List[BoundingBox]) -> Optional[tuple]:
        """Extract player position from minimap or player detection."""
        for box in boxes:
            if "player" in box.class_name.lower():
                return box.center
            if "minimap" in box.class_name.lower():
                return box.center
        return None

    def _extract_entities(self, boxes: List[BoundingBox]) -> List[str]:
        """Extract nearby entity names."""
        entities = []
        skip_categories = {"hp", "health", "item", "slot", "ui", "minimap"}
        for box in boxes:
            name = box.class_name.lower()
            if not any(s in name for s in skip_categories):
                entities.append(box.class_name)
        return entities

    def get_state_description(self, state: GameState) -> str:
        """Generate natural language description for LLM input."""
        desc = f"HP: {state.hp_ratio:.0%}"

        if state.inventory:
            items = ", ".join(f"{k}: {v}" for k, v in state.inventory.items())
            desc += f" | Inventory: [{items}]"

        if state.position:
            desc += f" | Position: ({state.position[0]:.0f}, {state.position[1]:.0f})"

        if state.nearby_entities:
            desc += f" | Nearby: {', '.join(state.nearby_entities[:10])}"

        desc += f" | Detected objects: {len(state.detections)}"

        return desc

    def get_temporal_context(self, n: int = 5) -> str:
        """Get description of recent state changes."""
        if len(self.history) < 2:
            return "No state history available."

        recent = list(self.history)[-n:]
        lines = []
        for i, state in enumerate(recent):
            lines.append(f"  T-{len(recent)-1-i}: {self.get_state_description(state)}")
        return "Recent states:\n" + "\n".join(lines)
