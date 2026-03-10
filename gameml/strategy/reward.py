"""Reward calculation for RL training.

Supports game-specific reward shaping via profile reward_config.
"""

import logging
from typing import Dict, Optional, Set

from gameml.types import GameState, Reward

logger = logging.getLogger(__name__)


class RewardCalculator:
    """Computes reward signals from consecutive game states.

    Default config works for general games. Pass a reward_config dict
    from the game profile to customize for specific games.
    """

    def __init__(self, config: Optional[Dict[str, float]] = None):
        self.config = config or self._default_config()
        self._episode = 0
        self._step = 0
        self._visited_positions: Set[tuple] = set()

        # Factorio-specific tracking
        self._seen_entity_types: Set[str] = set()
        self._prev_inventory_total = 0
        self._prev_detection_count = 0
        self._idle_streak = 0
        self._prev_entity_set: Set[str] = set()

    @staticmethod
    def _default_config() -> Dict[str, float]:
        return {
            # --- Combat / Survival ---
            "hp_loss_penalty": -1.0,
            "hp_gain_reward": 0.5,
            "death_penalty": -50.0,

            # --- Tasks ---
            "task_complete_reward": 10.0,

            # --- Exploration ---
            "exploration_reward": 0.1,

            # --- Activity ---
            "idle_penalty": -0.01,

            # --- Building / Crafting (Factorio-focused) ---
            "new_item_type_reward": 2.0,       # First time seeing an item type
            "inventory_gain_reward": 0.3,       # Any inventory increase
            "inventory_loss_reward": 0.1,       # Placing/using items (consuming)
            "new_entity_type_reward": 1.5,      # New object type on screen
            "building_placed_reward": 1.0,      # Entity count increase (built something)
            "screen_activity_reward": 0.05,     # Detection count changed (things happening)

            # --- Factorio penalties ---
            "long_idle_penalty": -0.5,          # 30+ steps doing nothing
        }

    def calculate(
        self,
        prev_state: GameState,
        curr_state: GameState,
        task_completed: bool = False,
    ) -> Reward:
        """Calculate reward from state transition."""
        components = {}
        total = 0.0

        # --- HP change ---
        hp_delta = curr_state.hp_ratio - prev_state.hp_ratio
        if hp_delta < -0.01:
            r = hp_delta * abs(self.config.get("hp_loss_penalty", -1.0))
            components["hp_loss"] = r
            total += r
        elif hp_delta > 0.01:
            r = hp_delta * self.config.get("hp_gain_reward", 0.5)
            components["hp_gain"] = r
            total += r

        # --- Death ---
        if curr_state.hp_ratio <= 0 and prev_state.hp_ratio > 0:
            r = self.config.get("death_penalty", -50.0)
            components["death"] = r
            total += r

        # --- Task completion ---
        if task_completed:
            r = self.config.get("task_complete_reward", 10.0)
            components["task_complete"] = r
            total += r

        # --- Exploration (new grid cell visited) ---
        if curr_state.position:
            grid = self.config.get("exploration_grid", 50)
            pos_key = (int(curr_state.position[0] / grid),
                       int(curr_state.position[1] / grid))
            if pos_key not in self._visited_positions:
                self._visited_positions.add(pos_key)
                r = self.config.get("exploration_reward", 0.1)
                components["exploration"] = r
                total += r

        # --- Inventory changes (building/crafting games) ---
        curr_inv_total = sum(curr_state.inventory.values())
        prev_inv_total = sum(prev_state.inventory.values())
        curr_inv_types = set(curr_state.inventory.keys())
        prev_inv_types = set(prev_state.inventory.keys())

        # New item types (first time in inventory)
        new_types = curr_inv_types - prev_inv_types
        if new_types:
            r = len(new_types) * self.config.get("new_item_type_reward", 2.0)
            components["new_item_type"] = r
            total += r

        # Inventory gain (gathered/crafted)
        if curr_inv_total > prev_inv_total:
            r = min(curr_inv_total - prev_inv_total, 10) * self.config.get(
                "inventory_gain_reward", 0.3)
            components["inventory_gain"] = r
            total += r

        # Inventory decrease (placed/consumed items — good in building games)
        elif curr_inv_total < prev_inv_total and curr_inv_total > 0:
            r = min(prev_inv_total - curr_inv_total, 10) * self.config.get(
                "inventory_loss_reward", 0.1)
            components["inventory_use"] = r
            total += r

        # --- Screen entity changes (building/activity detection) ---
        curr_entities = set(curr_state.nearby_entities)
        new_entity_types = curr_entities - self._seen_entity_types
        if new_entity_types:
            self._seen_entity_types.update(new_entity_types)
            r = len(new_entity_types) * self.config.get("new_entity_type_reward", 1.5)
            components["new_entity_type"] = r
            total += r

        # More entities on screen than before (placed buildings, new objects)
        det_delta = len(curr_state.detections) - len(prev_state.detections)
        if det_delta > 0:
            r = min(det_delta, 5) * self.config.get("building_placed_reward", 1.0)
            components["building_placed"] = r
            total += r

        # Screen activity (any detection count change = something is happening)
        if abs(det_delta) > 0:
            r = self.config.get("screen_activity_reward", 0.05)
            components["screen_activity"] = r
            total += r

        # --- Idle tracking ---
        is_idle = (
            curr_state.position == prev_state.position
            and curr_state.inventory == prev_state.inventory
            and abs(det_delta) <= 1
        )

        if is_idle:
            self._idle_streak += 1
            r = self.config.get("idle_penalty", -0.01)
            components["idle"] = r
            total += r

            # Escalating penalty for prolonged idleness
            if self._idle_streak >= 30:
                r = self.config.get("long_idle_penalty", -0.5)
                components["long_idle"] = r
                total += r
        else:
            self._idle_streak = 0

        self._step += 1
        self._prev_inventory_total = curr_inv_total
        self._prev_detection_count = len(curr_state.detections)
        self._prev_entity_set = curr_entities

        return Reward(
            value=total,
            components=components,
            episode=self._episode,
            step=self._step,
            timestamp=curr_state.timestamp,
        )

    def new_episode(self):
        self._episode += 1
        self._step = 0
        self._visited_positions.clear()
        self._idle_streak = 0
        # Keep _seen_entity_types across episodes (cumulative knowledge)
