"""Reward calculation for RL training.

Supports game-specific reward shaping via profile reward_config.
Factorio-optimized: rewards factory growth, automation, research,
and penalizes idleness, death, factory stagnation.
"""

import logging
import time
import ctypes
from typing import Dict, Optional, Set

import numpy as np

from gameml.types import GameState, Reward, FactoryState

logger = logging.getLogger(__name__)


class RewardCalculator:
    """Computes reward signals from consecutive game states.

    Default config is tuned for Factorio. Pass a reward_config dict
    from the game profile to override individual weights.
    """

    # Rewards that are active during mining focus mode
    _MINING_KEYS = frozenset({
        # === Hard evidence of mining success ===
        "toolbar_change_while_mining_reward",   # toolbar pixels changed during right_hold
        "inventory_gain_reward",                # inventory count increased
        "new_item_type_reward",                 # new item type appeared
        # Keep death/hp so it doesn't suicide
        "death_penalty",
        "hp_loss_penalty",
        # Small time cost: forces RL to seek positive rewards
        "time_penalty",
        # Movement penalty — discourage wandering
        "movement_penalty",
        # Useless action penalty
        "useless_action_penalty",
        # Non-reward config keys (thresholds etc.)
        "exploration_grid",
        "object_visit_grid",
        "stagnation_threshold",
    })

    def __init__(self, config: Optional[Dict[str, float]] = None):
        self.config = {**self._default_config(), **(config or {})}
        # Mining focus mode: zero out all non-mining rewards
        if self.config.get("mining_focus"):
            for k in list(self.config.keys()):
                if k not in self._MINING_KEYS and k != "mining_focus":
                    self.config[k] = 0.0
            logger.info("Mining focus mode: non-mining rewards disabled")
        self._episode = 0
        self._step = 0

        # --- Exploration tracking ---
        self._visited_positions: Set[tuple] = set()

        # --- Entity / object memory ---
        self._seen_entity_types: Set[str] = set()
        self._seen_building_types: Set[str] = set()
        self._seen_research_types: Set[str] = set()

        # --- Previous-frame trackers ---
        self._prev_inventory_total = 0
        self._prev_detection_count = 0
        self._prev_entity_set: Set[str] = set()

        # --- Factorio factory trackers ---
        self._prev_total_buildings = 0
        self._prev_unique_buildings = 0
        self._prev_production_count = 0
        self._prev_logistics_count = 0
        self._prev_power_count = 0
        self._prev_defense_count = 0
        self._prev_mining_count = 0
        self._prev_research_count = 0
        self._prev_factory_spread = 0.0
        self._prev_enemy_count = 0

        # --- Peak tracking (factory should grow, not shrink) ---
        self._peak_buildings = 0
        self._peak_production = 0

        # --- Idle / stagnation ---
        self._idle_streak = 0
        self._stagnation_steps = 0  # no factory growth for N steps
        self._last_growth_step = 0

        # --- Milestones (one-time) ---
        self._awarded_milestones: Set[str] = set()

        # --- Cursor-object tracking ---
        self._prev_cursor_dist = 1.0    # normalized distance to nearest object
        self._cursor_on_object_frames = 0  # consecutive frames cursor is on object
        self._screen_w = float(ctypes.windll.user32.GetSystemMetrics(0))
        self._screen_h = float(ctypes.windll.user32.GetSystemMetrics(1))

        # --- Object exploration (RL-driven discovery) ---
        self._cell_visit_counts: Dict[tuple, int] = {}  # grid cell → visit count (for decay)
        self._interaction_snapshot = None  # state snapshot when cursor first lands on object
        self._interaction_frames = 0      # how many frames cursor has been on current object
        self._current_cell = None         # which grid cell cursor is currently on

        # --- Pixel-based visual tracking (YOLO-independent) ---
        self._prev_frame: Optional[np.ndarray] = None
        self._prev_cursor_crop: Optional[np.ndarray] = None
        self._prev_toolbar_crop: Optional[np.ndarray] = None
        self._visited_visual_cells: Dict[tuple, float] = {}

        # --- Temporal: timestamp of last significant event ---
        self._last_event_time = time.time()

        # --- Frame diff for visual idle detection ---
        self._last_frame_diff = 0.0

    @staticmethod
    def _default_config() -> Dict[str, float]:
        return {
            # ========== Survival / Combat ==========
            "hp_loss_penalty": -1.0,
            "hp_gain_reward": 0.3,
            "death_penalty": -5.0,

            # ========== Task ==========
            "task_complete_reward": 3.0,

            # ========== Exploration ==========
            "exploration_reward": 0.1,
            "exploration_grid": 50,            # grid cell size in pixels

            # ========== Inventory ==========
            "new_item_type_reward": 3.0,       # first time seeing an item type
            "inventory_gain_reward": 2.0,      # gathering / crafting — THE key signal
            "inventory_use_reward": 0.1,       # consuming / placing (intentional use)

            # ========== Factory Growth (core Factorio loop) ==========
            "building_placed_reward": 0.5,     # per new building on screen
            "new_building_type_reward": 1.0,   # first time placing a building type ever
            "factory_spread_reward": 0.3,      # factory spatial extent grew
            "unique_type_diversity_reward": 0.5,  # more unique building types in a frame

            # ========== Production Chain ==========
            "production_growth_reward": 0.5,   # more assemblers / furnaces
            "logistics_growth_reward": 0.3,    # more belts / inserters
            "power_growth_reward": 0.5,        # more power infrastructure
            "mining_growth_reward": 0.3,       # more mining drills

            # ========== Research / Tech ==========
            "research_entity_reward": 1.0,     # new lab / science entity appeared
            "new_research_type_reward": 2.0,   # first time seeing a research entity type

            # ========== Defense ==========
            "defense_growth_reward": 0.3,      # more turrets / walls
            "enemy_killed_reward": 0.5,        # enemies disappeared from screen
            "enemy_appeared_penalty": -0.1,    # new enemies showing up

            # ========== Cursor-Object Interaction ==========
            "cursor_on_object_reward": 0.3,    # cursor is inside a bounding box
            "cursor_approach_reward": 0.1,     # cursor moved closer to nearest object
            "cursor_hover_reward": 0.5,        # sustained cursor on object (2+ frames)
            "cursor_interact_reward": 1.0,     # clicked/held while on object

            # ========== Object Exploration (RL-driven discovery) ==========
            "object_visit_reward": 0.5,        # first time cursor visits a detection region
            "object_visit_grid": 32,           # grid cell size for visit tracking (pixels)
            "interaction_outcome_reward": 1.0, # state changed after interacting with object

            # ========== Screen Activity ==========
            "screen_activity_reward": 0.02,    # detection count changed at all
            "new_entity_type_reward": 0.3,     # new object class on screen

            # ========== Anti-stagnation ==========
            "idle_penalty": -0.005,            # per idle step (visual idle only)
            "long_idle_penalty": -0.1,         # 60+ visually idle steps
            "long_idle_threshold": 60,         # steps before long_idle triggers
            "stagnation_penalty": -0.02,       # factory not growing for 200+ steps
            "stagnation_threshold": 200,       # steps without growth before penalty
            "factory_shrink_penalty": -0.3,    # lost buildings (destruction / mistake)

            # ========== Pixel-Based Visual Signals (YOLO-independent) ==========
            "frame_change_reward": 1.5,         # screen changed visibly
            "cursor_crop_change_reward": 1.0,   # area under cursor changed
            "visual_exploration_reward": 0.4,   # visited new visual area
            "action_taken_reward": 0.02,        # any non-idle action (baseline positive)

            # ========== Mining Rewards (pixel-based, YOLO-independent) ==========
            "toolbar_change_while_mining_reward": 5.0,  # toolbar changed during right_hold = strong mining proof
            "cursor_resource_color_reward": 0.8,        # resource color under cursor while mining
            "floating_text_reward": 1.2,                # popup text detected near cursor
            "mining_out_of_range_penalty": -0.3,        # mining attempt with cursor far from character
            "mining_range_frac": 0.12,                  # character mining reach as fraction of screen
            "time_penalty": -0.02,                      # per step — forces RL to seek positive rewards
            "movement_penalty": -0.05,                  # per step holding WASD (discourages wandering)
            "useless_action_penalty": -0.08,            # tap keys / mining while moving

            # ========== Milestone bonuses (one-time) ==========
            "milestone_10_buildings": 2.0,
            "milestone_25_buildings": 3.0,
            "milestone_50_buildings": 5.0,
            "milestone_5_types": 2.0,
            "milestone_10_types": 3.0,
        }

    def calculate(
        self,
        prev_state: GameState,
        curr_state: GameState,
        task_completed: bool = False,
        action=None,
    ) -> Reward:
        """Calculate reward from state transition."""
        components = {}
        total = 0.0

        def _add(name: str, value: float):
            nonlocal total
            if abs(value) > 1e-6:
                components[name] = value
                total += value

        # ==================== Survival ====================
        hp_delta = curr_state.hp_ratio - prev_state.hp_ratio
        if hp_delta < -0.01:
            _add("hp_loss", hp_delta * abs(self.config["hp_loss_penalty"]))
        elif hp_delta > 0.01:
            _add("hp_gain", hp_delta * self.config["hp_gain_reward"])

        if curr_state.hp_ratio <= 0 and prev_state.hp_ratio > 0:
            _add("death", self.config["death_penalty"])

        # ==================== Task ====================
        if task_completed:
            _add("task_complete", self.config["task_complete_reward"])

        # ==================== Exploration ====================
        if curr_state.position:
            grid = self.config["exploration_grid"]
            pos_key = (int(curr_state.position[0] / grid),
                       int(curr_state.position[1] / grid))
            if pos_key not in self._visited_positions:
                self._visited_positions.add(pos_key)
                _add("exploration", self.config["exploration_reward"])

        # ==================== Inventory ====================
        curr_inv_total = sum(curr_state.inventory.values())
        prev_inv_total = sum(prev_state.inventory.values())
        curr_inv_types = set(curr_state.inventory.keys())
        prev_inv_types = set(prev_state.inventory.keys())

        new_types = curr_inv_types - prev_inv_types
        if new_types:
            _add("new_item_type", len(new_types) * self.config["new_item_type_reward"])

        if curr_inv_total > prev_inv_total:
            _add("inventory_gain",
                 min(curr_inv_total - prev_inv_total, 10) * self.config["inventory_gain_reward"])
        elif curr_inv_total < prev_inv_total and curr_inv_total > 0:
            _add("inventory_use",
                 min(prev_inv_total - curr_inv_total, 10) * self.config["inventory_use_reward"])

        # ==================== Factory State ====================
        curr_fs = curr_state.factory or FactoryState()
        prev_fs = prev_state.factory or FactoryState()

        curr_prod = sum(curr_fs.production_buildings.values())
        curr_logi = sum(curr_fs.logistics_entities.values())
        curr_power = sum(curr_fs.power_entities.values())
        curr_defense = sum(curr_fs.defense_entities.values())
        curr_mining = sum(curr_fs.mining_entities.values())
        curr_research = sum(curr_fs.research_entities.values())
        curr_enemies = sum(curr_fs.enemies.values())

        # --- Building placed (total buildings increased) ---
        bld_delta = curr_fs.total_buildings - self._prev_total_buildings
        if bld_delta > 0:
            _add("building_placed",
                 min(bld_delta, 5) * self.config["building_placed_reward"])
            self._last_growth_step = self._step
            self._stagnation_steps = 0

        # --- Factory shrink (buildings destroyed / lost) ---
        if bld_delta < -2:
            _add("factory_shrink",
                 max(bld_delta, -10) * abs(self.config["factory_shrink_penalty"]))

        # --- New building types (ever seen) ---
        all_building_types = set()
        for d in (curr_fs.production_buildings, curr_fs.logistics_entities,
                  curr_fs.power_entities, curr_fs.defense_entities,
                  curr_fs.mining_entities, curr_fs.research_entities):
            all_building_types.update(d.keys())

        new_building_types = all_building_types - self._seen_building_types
        if new_building_types:
            self._seen_building_types.update(new_building_types)
            _add("new_building_type",
                 len(new_building_types) * self.config["new_building_type_reward"])
            self._last_growth_step = self._step

        # --- Unique type diversity within frame ---
        type_delta = curr_fs.unique_building_types - self._prev_unique_buildings
        if type_delta > 0:
            _add("type_diversity",
                 min(type_delta, 3) * self.config["unique_type_diversity_reward"])

        # --- Factory spatial spread ---
        if curr_fs.factory_spread > self._prev_factory_spread * 1.1:
            _add("factory_spread", self.config["factory_spread_reward"])

        # --- Category growth ---
        if curr_prod > self._prev_production_count:
            _add("production_growth",
                 min(curr_prod - self._prev_production_count, 3) * self.config["production_growth_reward"])

        if curr_logi > self._prev_logistics_count:
            _add("logistics_growth",
                 min(curr_logi - self._prev_logistics_count, 5) * self.config["logistics_growth_reward"])

        if curr_power > self._prev_power_count:
            _add("power_growth",
                 min(curr_power - self._prev_power_count, 3) * self.config["power_growth_reward"])

        if curr_mining > self._prev_mining_count:
            _add("mining_growth",
                 min(curr_mining - self._prev_mining_count, 3) * self.config["mining_growth_reward"])

        if curr_defense > self._prev_defense_count:
            _add("defense_growth",
                 min(curr_defense - self._prev_defense_count, 3) * self.config["defense_growth_reward"])

        # --- Research ---
        if curr_research > self._prev_research_count:
            _add("research_entity",
                 min(curr_research - self._prev_research_count, 3) * self.config["research_entity_reward"])

        new_research = set(curr_fs.research_entities.keys()) - self._seen_research_types
        if new_research:
            self._seen_research_types.update(new_research)
            _add("new_research_type",
                 len(new_research) * self.config["new_research_type_reward"])

        # --- Enemies ---
        enemy_delta = curr_enemies - self._prev_enemy_count
        if enemy_delta < 0:
            _add("enemy_killed",
                 min(abs(enemy_delta), 5) * self.config["enemy_killed_reward"])
        elif enemy_delta > 0:
            _add("enemy_appeared",
                 min(enemy_delta, 5) * self.config["enemy_appeared_penalty"])

        # ==================== Cursor-Object Interaction ====================
        cursor_dist, cursor_on, cursor_cell = self._calc_cursor_object(curr_state)
        grid = int(self.config["object_visit_grid"])

        if cursor_on and cursor_cell is not None:
            # How many times have we visited this cell?
            visit_count = self._cell_visit_counts.get(cursor_cell, 0)

            # Decay factor: 1st visit = 1.0, 2nd = 0.5, 3rd = 0.25, ...
            # After 5+ visits the reward is negligible → agent must find new objects
            decay = 0.5 ** visit_count

            # Only count as new visit if cursor moved here from a different cell
            if cursor_cell != self._current_cell:
                self._cell_visit_counts[cursor_cell] = visit_count + 1
                self._current_cell = cursor_cell
                self._cursor_on_object_frames = 0
                self._interaction_snapshot = None
                self._interaction_frames = 0

                # First-visit bonus (only on truly new cells)
                if visit_count == 0:
                    _add("object_visit", self.config["object_visit_reward"])

            # Cursor-on-object reward (decays with visits)
            if decay > 0.05:
                _add("cursor_on_object", self.config["cursor_on_object_reward"] * decay)

            self._cursor_on_object_frames += 1

            # Hover bonus only on first 2 visits, then it's stale
            if self._cursor_on_object_frames >= 2 and visit_count < 2:
                _add("cursor_hover", self.config["cursor_hover_reward"] * decay)

            # --- Interaction outcome tracking ---
            self._interaction_frames += 1
            if self._interaction_snapshot is None:
                self._interaction_snapshot = {
                    "det_count": len(curr_state.detections),
                    "inv_total": sum(curr_state.inventory.values()),
                    "entities": set(curr_state.nearby_entities),
                }
            elif self._interaction_frames >= 5:
                snap = self._interaction_snapshot
                changed = (
                    abs(len(curr_state.detections) - snap["det_count"]) > 1
                    or sum(curr_state.inventory.values()) != snap["inv_total"]
                    or set(curr_state.nearby_entities) != snap["entities"]
                )
                if changed:
                    # Interaction that caused change = always rewarded (not decayed)
                    _add("interaction_outcome", self.config["interaction_outcome_reward"])
                self._interaction_snapshot = None
                self._interaction_frames = 0

            # Penalty: staying too long on same object with no result
            # Exempt mining: holding cursor on resource for a long time IS the point
            is_mining_now = action is not None and self._is_mining(action)
            if self._cursor_on_object_frames > 30 and visit_count >= 3 and not is_mining_now:
                _add("stale_hover", -0.1)

        else:
            self._current_cell = None
            self._cursor_on_object_frames = 0
            self._interaction_snapshot = None
            self._interaction_frames = 0

        # Reward for moving closer to nearest object (approach is always good)
        if cursor_dist < self._prev_cursor_dist - 0.02:
            _add("cursor_approach", self.config["cursor_approach_reward"])

        self._prev_cursor_dist = cursor_dist

        # ==================== Pixel-Based Visual Signals ====================
        self._calc_pixel_rewards(curr_state, _add, action=action)

        # ==================== Screen Activity ====================
        curr_entities = set(curr_state.nearby_entities)
        new_entity_types = curr_entities - self._seen_entity_types
        if new_entity_types:
            self._seen_entity_types.update(new_entity_types)
            _add("new_entity_type",
                 len(new_entity_types) * self.config["new_entity_type_reward"])

        det_delta = len(curr_state.detections) - len(prev_state.detections)
        if abs(det_delta) > 0:
            _add("screen_activity", self.config["screen_activity_reward"])

        # ==================== Milestones (one-time bonuses) ====================
        self._check_milestones(curr_fs, components)
        total += sum(v for k, v in components.items() if k.startswith("milestone_"))

        # ==================== Time penalty (every step) ====================
        _add("time", self.config["time_penalty"])

        # ==================== Anti-stagnation ====================
        # Use visual frame diff as primary idle signal (YOLO-independent)
        # Mining (right_hold) is NEVER idle — screen may not change much
        # but the player is actively doing something
        is_currently_mining = action is not None and self._is_mining(action)
        frame_diff = getattr(self, '_last_frame_diff', 0.0)
        is_visually_idle = frame_diff < 0.005 and not is_currently_mining

        if is_visually_idle:
            self._idle_streak += 1
            if self._idle_streak >= 5:  # only penalize after 5 consecutive idle frames
                _add("idle", self.config["idle_penalty"])
            if self._idle_streak >= self.config["long_idle_threshold"]:
                _add("long_idle", self.config["long_idle_penalty"])
        else:
            self._idle_streak = 0

        # Factory stagnation: no building growth for a long time
        # Only apply if YOLO is actually detecting things
        if bld_delta <= 0:
            self._stagnation_steps += 1
        else:
            self._stagnation_steps = 0
        if (self._stagnation_steps >= self.config["stagnation_threshold"]
                and self._prev_total_buildings > 0):
            _add("stagnation", self.config["stagnation_penalty"])

        # ==================== Update trackers ====================
        self._step += 1
        self._prev_inventory_total = curr_inv_total
        self._prev_detection_count = len(curr_state.detections)
        self._prev_entity_set = curr_entities
        self._prev_total_buildings = curr_fs.total_buildings
        self._prev_unique_buildings = curr_fs.unique_building_types
        self._prev_production_count = curr_prod
        self._prev_logistics_count = curr_logi
        self._prev_power_count = curr_power
        self._prev_defense_count = curr_defense
        self._prev_mining_count = curr_mining
        self._prev_research_count = curr_research
        self._prev_factory_spread = curr_fs.factory_spread
        self._prev_enemy_count = curr_enemies
        self._peak_buildings = max(self._peak_buildings, curr_fs.total_buildings)
        self._peak_production = max(self._peak_production, curr_prod)

        return Reward(
            value=total,
            components=components,
            episode=self._episode,
            step=self._step,
            timestamp=curr_state.timestamp,
        )

    def _check_milestones(self, fs: FactoryState, components: Dict[str, float]):
        """Award one-time bonuses when factory reaches milestones."""
        bld = fs.total_buildings
        types = len(self._seen_building_types)

        # Building count milestones (trigger once when crossing threshold)
        if bld >= 10 and self._peak_buildings < 10:
            components["milestone_10_bld"] = self.config["milestone_10_buildings"]
        if bld >= 25 and self._peak_buildings < 25:
            components["milestone_25_bld"] = self.config["milestone_25_buildings"]
        if bld >= 50 and self._peak_buildings < 50:
            components["milestone_50_bld"] = self.config["milestone_50_buildings"]

        # Building type diversity milestones
        if types >= 5 and "milestone_5_types" not in self._awarded_milestones:
            components["milestone_5_types"] = self.config["milestone_5_types"]
            self._awarded_milestones.add("milestone_5_types")
        if types >= 10 and "milestone_10_types" not in self._awarded_milestones:
            components["milestone_10_types"] = self.config["milestone_10_types"]
            self._awarded_milestones.add("milestone_10_types")

    @staticmethod
    def _compute_edge_density(crop: np.ndarray) -> float:
        """Edge density of a grayscale crop as visual complexity measure."""
        if crop.size == 0:
            return 0.0
        dx = np.abs(np.diff(crop, axis=1)).mean()
        dy = np.abs(np.diff(crop, axis=0)).mean()
        return float(min((dx + dy) * 4.0, 1.0))

    def _calc_pixel_rewards(self, curr_state: GameState, _add, action=None):
        """Pixel-based reward signals that work without YOLO detections."""
        frame_diff_val = 0.0

        # Frame difference: something happened on screen
        if curr_state.raw_frame is not None and self._prev_frame is not None:
            diff = np.abs(curr_state.raw_frame.astype(np.float32)
                          - self._prev_frame.astype(np.float32)).mean()
            frame_diff_val = diff
            if diff > 0.01:
                # Scale: 0.01→small, 0.05→medium, 0.15+→large change
                scaled = min(diff / 0.10, 1.0)  # normalize to [0,1]
                _add("frame_change",
                     scaled * self.config["frame_change_reward"])

        # Cursor crop change: interaction under cursor
        if curr_state.cursor_crop is not None and self._prev_cursor_crop is not None:
            crop_diff = np.abs(curr_state.cursor_crop.astype(np.float32)
                               - self._prev_cursor_crop.astype(np.float32)).mean()
            if crop_diff > 0.03:
                scaled = min(crop_diff / 0.10, 1.0)
                _add("cursor_crop_change",
                     scaled * self.config["cursor_crop_change_reward"])

        # Baseline reward for taking any action (encourages activity)
        if action is not None:
            hold_keys = action.params.get("hold_keys", [])
            hold_mouse = action.params.get("hold_mouse", [])
            mouse_act = action.params.get("mouse_action", "")
            if hold_keys or hold_mouse or mouse_act in ("click", "right_click"):
                _add("action_taken", self.config["action_taken_reward"])

        # Store frame diff for idle detection
        self._last_frame_diff = frame_diff_val

        # Visual exploration: visiting visually distinct screen regions
        if curr_state.raw_frame is not None:
            class POINT(ctypes.Structure):
                _fields_ = [("x", ctypes.c_long), ("y", ctypes.c_long)]
            pt = POINT()
            ctypes.windll.user32.GetCursorPos(ctypes.byref(pt))
            cell_x = min(int(pt.x / self._screen_w * 5), 4)
            cell_y = min(int(pt.y / self._screen_h * 5), 4)
            cell_key = (cell_x, cell_y)

            h, w = curr_state.raw_frame.shape[:2]
            gs = max(h // 5, 1)
            r0 = min(cell_y * gs, h - 1)
            c0 = min(cell_x * gs, w - 1)
            cell_pixels = curr_state.raw_frame[r0:r0 + gs, c0:c0 + gs]
            cell_sig = float(cell_pixels.mean()) if cell_pixels.size > 0 else 0.0

            if cell_key not in self._visited_visual_cells:
                self._visited_visual_cells[cell_key] = cell_sig
                _add("visual_exploration", self.config["visual_exploration_reward"])
            else:
                old_sig = self._visited_visual_cells[cell_key]
                if abs(cell_sig - old_sig) > 0.15:
                    self._visited_visual_cells[cell_key] = cell_sig
                    _add("visual_scene_change",
                         self.config["visual_exploration_reward"] * 0.5)

        # Mining-specific pixel rewards
        self._calc_toolbar_mining_reward(curr_state, action, _add)
        self._calc_cursor_resource_color_reward(curr_state, action, _add)
        self._calc_floating_text_reward(curr_state, action, _add)
        self._calc_mining_range_penalty(curr_state, action, _add)
        self._calc_movement_penalty(action, _add)


        # Update previous frame/crop references
        if curr_state.raw_frame is not None:
            self._prev_frame = curr_state.raw_frame.copy() if hasattr(
                curr_state.raw_frame, 'copy') else curr_state.raw_frame
        if curr_state.cursor_crop is not None:
            self._prev_cursor_crop = curr_state.cursor_crop.copy() if hasattr(
                curr_state.cursor_crop, 'copy') else curr_state.cursor_crop
        if getattr(curr_state, 'toolbar_crop', None) is not None:
            self._prev_toolbar_crop = curr_state.toolbar_crop.copy() if hasattr(
                curr_state.toolbar_crop, 'copy') else curr_state.toolbar_crop

    def _is_mining(self, action) -> bool:
        """Check if right_hold (mining in Factorio) is active."""
        if action is None:
            return False
        hold_mouse = action.params.get("hold_mouse", [])
        return "right_hold" in hold_mouse

    def _calc_toolbar_mining_reward(self, curr_state, action, _add):
        """Reward when toolbar pixels change while right_hold is active (= gathered resources)."""
        toolbar = getattr(curr_state, 'toolbar_crop', None)
        if toolbar is None or self._prev_toolbar_crop is None:
            return

        if not self._is_mining(action):
            return

        diff = np.abs(toolbar.astype(np.float32)
                       - self._prev_toolbar_crop.astype(np.float32)).mean()
        if diff > 0.03:
            _add("toolbar_mining",
                 min(diff * 3.0, 1.0) * self.config["toolbar_change_while_mining_reward"])

    def _calc_cursor_resource_color_reward(self, curr_state, action, _add):
        """Reward when cursor is over resource-colored area during mining."""
        if curr_state.cursor_crop is None or not self._is_mining(action):
            return

        crop = curr_state.cursor_crop
        if crop.ndim < 3 or crop.shape[-1] < 3:
            return

        r = float(crop[:, :, 0].mean())
        g = float(crop[:, :, 1].mean())
        b = float(crop[:, :, 2].mean())
        brightness = (r + g + b) / 3.0

        resource_detected = False

        # Copper ore: reddish/orange (R >> G > B)
        if r > 0.35 and r > g * 1.3 and r > b * 1.5 and brightness > 0.15:
            resource_detected = True
        # Iron ore: bluish (B > R, B > G)
        elif b > 0.3 and b > r * 1.1 and b > g * 1.1 and brightness > 0.15:
            resource_detected = True
        # Coal: uniformly dark
        elif brightness < 0.15 and max(r, g, b) - min(r, g, b) < 0.05:
            resource_detected = True
        # Stone: pale/tan (R ≈ G > B, medium brightness)
        elif brightness > 0.25 and abs(r - g) < 0.08 and r > b * 1.3:
            resource_detected = True

        if resource_detected:
            _add("cursor_resource_color", self.config["cursor_resource_color_reward"])

    def _calc_floating_text_reward(self, curr_state, action, _add):
        """Detect floating text/popup near cursor (item pickup indicators)."""
        if curr_state.cursor_crop is None or self._prev_cursor_crop is None:
            return
        if not self._is_mining(action):
            return

        diff = np.abs(curr_state.cursor_crop.astype(np.float32)
                       - self._prev_cursor_crop.astype(np.float32))

        # Convert to grayscale diff
        if diff.ndim == 3:
            gray_diff = diff.mean(axis=2)
        else:
            gray_diff = diff

        # Count high-change pixels (text is bright on dark background)
        high_change = (gray_diff > 0.15).sum()
        total = gray_diff.size
        change_ratio = high_change / total

        # Floating text: 2-35% of pixels changed with high contrast
        if 0.02 < change_ratio < 0.35:
            mean_changed = float(gray_diff[gray_diff > 0.15].mean())
            if mean_changed > 0.25:
                _add("floating_text",
                     min(change_ratio * 3.0, 1.0) * self.config["floating_text_reward"])

    _MOVEMENT_KEYS = {"w", "a", "s", "d"}

    def _calc_movement_penalty(self, action, _add):
        """Penalize non-mining actions. Only reward mining with actual evidence.

        Rules:
        - Moving (WASD) without mining → penalty
        - Mining (right_hold) while moving → penalty (can't mine while running)
        - Mining on empty ground → no reward (attempt reward removed)
        - Useless key taps → penalty
        """
        if action is None:
            return

        is_mining = self._is_mining(action)
        hold_keys = set(k.lower() for k in action.params.get("hold_keys", []))
        n_move = len(hold_keys & self._MOVEMENT_KEYS)

        if n_move > 0:
            # Moving = penalty, regardless of mining
            _add("movement", n_move * self.config["movement_penalty"])

        # Mining while moving = also penalize (can't mine while running in Factorio)
        if is_mining and n_move > 0:
            _add("mining_while_moving", self.config["useless_action_penalty"])

        # Penalize useless tap actions (UI keys, not mining-related)
        mouse_action = action.params.get("mouse_action", "")
        tap_key = action.params.get("tap_key", "")
        if mouse_action == "tap" and tap_key:
            if tap_key not in ("1", "2", "3", "4", "5"):
                _add("useless_action", self.config["useless_action_penalty"])

    def _calc_mining_range_penalty(self, curr_state, action, _add):
        """Penalize mining attempts when cursor is far from character.

        In Factorio the character must be near the target to mine.
        Character is always at screen center.
        """
        if not self._is_mining(action):
            return

        class _PT(ctypes.Structure):
            _fields_ = [("x", ctypes.c_long), ("y", ctypes.c_long)]
        pt = _PT()
        ctypes.windll.user32.GetCursorPos(ctypes.byref(pt))

        # Character is at screen center
        char_x = self._screen_w / 2
        char_y = self._screen_h / 2

        dx = (pt.x - char_x) / self._screen_w
        dy = (pt.y - char_y) / self._screen_h
        dist = (dx * dx + dy * dy) ** 0.5

        reach = self.config["mining_range_frac"]
        if reach <= 0 or dist <= reach:
            return
        # Penalty scales with how far outside range (capped at 1x)
        overshoot = min((dist - reach) / reach, 1.0)
        _add("mining_out_of_range",
             overshoot * self.config["mining_out_of_range_penalty"])

    def _calc_cursor_object(self, state: GameState) -> tuple:
        """Calculate cursor-to-nearest-object distance, on-object flag, and grid cell.

        Returns (normalized_distance, cursor_on_object_bool, grid_cell_or_None).
        """
        if not state.detections:
            # Pixel-based fallback: use edge density to detect visual structure
            if state.cursor_crop is not None:
                edge_density = self._compute_edge_density(state.cursor_crop)
                if edge_density > 0.15:
                    class _PT(ctypes.Structure):
                        _fields_ = [("x", ctypes.c_long), ("y", ctypes.c_long)]
                    _p = _PT()
                    ctypes.windll.user32.GetCursorPos(ctypes.byref(_p))
                    grid = int(self.config["object_visit_grid"])
                    pseudo_cell = (int(_p.x / grid), int(_p.y / grid))
                    return (1.0 - edge_density, edge_density > 0.2, pseudo_cell)
            return 1.0, False, None

        # Get cursor position
        class POINT(ctypes.Structure):
            _fields_ = [("x", ctypes.c_long), ("y", ctypes.c_long)]
        pt = POINT()
        ctypes.windll.user32.GetCursorPos(ctypes.byref(pt))
        cx, cy = float(pt.x), float(pt.y)

        grid = int(self.config["object_visit_grid"])
        best_dist = float('inf')
        on_object = False
        hit_cell = None

        for det in state.detections:
            obj_cx, obj_cy = det.center
            dx = (obj_cx - cx) / self._screen_w
            dy = (obj_cy - cy) / self._screen_h
            dist = (dx * dx + dy * dy) ** 0.5

            if dist < best_dist:
                best_dist = dist

            if det.x1 <= cx <= det.x2 and det.y1 <= cy <= det.y2:
                on_object = True
                hit_cell = (int(obj_cx / grid), int(obj_cy / grid))

        return min(best_dist, 1.0), on_object, hit_cell

    def new_episode(self):
        self._episode += 1
        self._step = 0
        self._visited_positions.clear()
        self._idle_streak = 0
        self._stagnation_steps = 0
        self._last_growth_step = 0

        # Reset per-episode factory trackers
        self._prev_total_buildings = 0
        self._prev_unique_buildings = 0
        self._prev_production_count = 0
        self._prev_logistics_count = 0
        self._prev_power_count = 0
        self._prev_defense_count = 0
        self._prev_mining_count = 0
        self._prev_research_count = 0
        self._prev_factory_spread = 0.0
        self._prev_enemy_count = 0
        self._peak_buildings = 0
        self._peak_production = 0

        self._prev_cursor_dist = 1.0
        self._cursor_on_object_frames = 0
        self._cell_visit_counts.clear()
        self._current_cell = None
        self._interaction_snapshot = None
        self._interaction_frames = 0

        # Reset pixel-based tracking
        self._prev_frame = None
        self._prev_cursor_crop = None
        self._prev_toolbar_crop = None
        self._visited_visual_cells.clear()
        self._last_frame_diff = 0.0

        # Keep cumulative knowledge across episodes
        # (_seen_entity_types, _seen_building_types, _seen_research_types persist)
