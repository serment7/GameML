"""Game state aggregation from raw detections."""

import time
import logging
from typing import List, Optional, Dict, Set
from collections import deque

from gameml.types import BoundingBox, DetectionResult, GameState, FactoryState

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Factorio YOLO class name → category mapping
# Keys are substrings matched against lowercased class_name.
# Order matters: first match wins.
# ---------------------------------------------------------------------------
_FACTORIO_PRODUCTION = [
    "assembl", "furnace", "chem", "refinery", "centrifuge", "rocket_silo",
]
_FACTORIO_LOGISTICS = [
    "belt", "inserter", "splitter", "underground", "loader",
    "pipe", "pump", "roboport", "logistic", "train", "rail",
    "station", "cargo", "fluid_wagon",
]
_FACTORIO_POWER = [
    "steam_engine", "solar", "accumulator", "power_pole", "substation",
    "boiler", "heat_exchanger", "nuclear_reactor", "turbine",
]
_FACTORIO_DEFENSE = [
    "turret", "wall", "gate", "radar", "laser", "flamethrower",
    "artillery", "landmine",
]
_FACTORIO_MINING = [
    "mining_drill", "drill", "pumpjack", "offshore_pump",
]
_FACTORIO_RESEARCH = [
    "lab", "science", "beacon",
]
_FACTORIO_RESOURCES = [
    "iron_ore", "copper_ore", "coal", "stone", "uranium",
    "oil", "crude", "ore_patch",
]
_FACTORIO_ENEMIES = [
    "biter", "spitter", "worm", "nest", "spawner",
]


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
        factory = self._extract_factory_state(boxes)

        state = GameState(
            frame_id=detection.frame_id,
            timestamp=detection.timestamp,
            detections=boxes,
            hp_ratio=hp_ratio,
            inventory=inventory,
            position=position,
            nearby_entities=entities,
            raw_frame=detection.thumbnail,
            cursor_crop=detection.cursor_crop,
            toolbar_crop=detection.toolbar_crop,
            factory=factory,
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

    @staticmethod
    def _classify_entity(name: str) -> tuple:
        """Classify a YOLO class name into a Factorio category.

        Returns (category, name) or (None, name) if unrecognized.
        Categories: production, logistics, power, defense, mining, research,
                    resource, enemy.
        """
        low = name.lower()
        for kw in _FACTORIO_PRODUCTION:
            if kw in low:
                return "production", name
        for kw in _FACTORIO_LOGISTICS:
            if kw in low:
                return "logistics", name
        for kw in _FACTORIO_POWER:
            if kw in low:
                return "power", name
        for kw in _FACTORIO_DEFENSE:
            if kw in low:
                return "defense", name
        for kw in _FACTORIO_MINING:
            if kw in low:
                return "mining", name
        for kw in _FACTORIO_RESEARCH:
            if kw in low:
                return "research", name
        for kw in _FACTORIO_RESOURCES:
            if kw in low:
                return "resource", name
        for kw in _FACTORIO_ENEMIES:
            if kw in low:
                return "enemy", name
        return None, name

    def _extract_factory_state(self, boxes: List[BoundingBox]) -> FactoryState:
        """Extract Factorio factory metrics from detections."""
        fs = FactoryState()
        category_map = {
            "production": fs.production_buildings,
            "logistics": fs.logistics_entities,
            "power": fs.power_entities,
            "defense": fs.defense_entities,
            "mining": fs.mining_entities,
            "research": fs.research_entities,
            "resource": fs.resource_patches,
            "enemy": fs.enemies,
        }

        building_boxes: List[BoundingBox] = []
        building_types: Set[str] = set()

        for box in boxes:
            cat, name = self._classify_entity(box.class_name)
            if cat and cat in category_map:
                bucket = category_map[cat]
                bucket[name] = bucket.get(name, 0) + 1
                if cat not in ("resource", "enemy"):
                    building_boxes.append(box)
                    building_types.add(name)

        fs.total_buildings = len(building_boxes)
        fs.unique_building_types = len(building_types)

        # Factory spatial spread: bounding rect area of all buildings
        if building_boxes:
            min_x = min(b.x1 for b in building_boxes)
            min_y = min(b.y1 for b in building_boxes)
            max_x = max(b.x2 for b in building_boxes)
            max_y = max(b.y2 for b in building_boxes)
            fs.factory_spread = (max_x - min_x) * (max_y - min_y)

        return fs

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

        # Factorio factory summary
        if state.factory and state.factory.total_buildings > 0:
            fs = state.factory
            parts = [f"Buildings: {fs.total_buildings} ({fs.unique_building_types} types)"]
            if fs.production_buildings:
                parts.append(f"Prod: {sum(fs.production_buildings.values())}")
            if fs.logistics_entities:
                parts.append(f"Logi: {sum(fs.logistics_entities.values())}")
            if fs.power_entities:
                parts.append(f"Power: {sum(fs.power_entities.values())}")
            if fs.defense_entities:
                parts.append(f"Def: {sum(fs.defense_entities.values())}")
            if fs.mining_entities:
                parts.append(f"Mine: {sum(fs.mining_entities.values())}")
            if fs.enemies:
                parts.append(f"Enemies: {sum(fs.enemies.values())}")
            desc += f" | Factory[{', '.join(parts)}]"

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
