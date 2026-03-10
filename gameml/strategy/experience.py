"""Experience accumulator — builds rich context for LLM from RL gameplay."""

import time
import logging
from collections import deque
from typing import List, Dict, Optional, Tuple
from dataclasses import dataclass, field

from gameml.types import GameState, Action

logger = logging.getLogger(__name__)


@dataclass
class ActionEffect:
    """Records what happened when an action was taken."""
    action_desc: str
    screen_change: float  # 0-1, how much the screen changed
    hp_before: float
    hp_after: float
    new_objects: List[str]  # objects that appeared
    lost_objects: List[str]  # objects that disappeared
    inventory_change: Dict[str, int]  # item -> delta
    position_delta: Optional[Tuple[float, float]] = None
    timestamp: float = 0.0


@dataclass
class DeathEvent:
    """Records a death."""
    step: int
    recent_actions: List[str]
    nearby_objects: List[str]
    hp_timeline: List[float]  # last N hp values before death
    timestamp: float = 0.0


@dataclass
class Discovery:
    """Something new the agent learned."""
    what: str
    step: int
    timestamp: float = 0.0


class ExperienceAccumulator:
    """Accumulates gameplay experience into structured context for LLM planning.

    Tracks action effects, deaths, discoveries, and patterns over time.
    The LLM doesn't need to see the screen — it gets a rich narrative of
    what the RL agent has experienced.
    """

    def __init__(self, max_history: int = 200):
        # Recent action-effect pairs
        self.action_history: deque[ActionEffect] = deque(maxlen=max_history)

        # Significant events
        self.deaths: List[DeathEvent] = []
        self.discoveries: List[Discovery] = []

        # Running statistics
        self.total_steps = 0
        self.total_deaths = 0
        self.total_actions: Dict[str, int] = {}  # action_desc -> count
        self.effective_actions: Dict[str, float] = {}  # action_desc -> avg effect

        # Object tracking
        self.seen_objects: Dict[str, int] = {}  # object_name -> times seen
        self.object_cooccurrence: Dict[str, set] = {}  # object -> set of co-occurring objects

        # HP tracking
        self.hp_history: deque[float] = deque(maxlen=100)
        self.hp_recovery_actions: List[str] = []  # actions that increased HP
        self.hp_damage_actions: List[str] = []  # actions that decreased HP

        # Exploration
        self.visited_regions: set = set()  # (grid_x, grid_y) cells visited
        self.region_objects: Dict[tuple, set] = {}  # region -> objects found there

        # Session timing
        self._session_start = time.time()

    def record_step(
        self,
        action: Action,
        prev_state: GameState,
        curr_state: GameState,
        screen_change: float = 0.0,
    ):
        """Record a single step's action and its effects."""
        self.total_steps += 1

        # Track action counts
        desc = action.description or action.action_type.name
        self.total_actions[desc] = self.total_actions.get(desc, 0) + 1

        # Compute effects
        new_objects = []
        lost_objects = []
        prev_entities = set(prev_state.nearby_entities)
        curr_entities = set(curr_state.nearby_entities)
        new_objects = list(curr_entities - prev_entities)
        lost_objects = list(prev_entities - curr_entities)

        # Inventory changes
        inv_change = {}
        all_items = set(prev_state.inventory.keys()) | set(curr_state.inventory.keys())
        for item in all_items:
            delta = curr_state.inventory.get(item, 0) - prev_state.inventory.get(item, 0)
            if delta != 0:
                inv_change[item] = delta

        # Position delta
        pos_delta = None
        if prev_state.position and curr_state.position:
            dx = curr_state.position[0] - prev_state.position[0]
            dy = curr_state.position[1] - prev_state.position[1]
            pos_delta = (dx, dy)

        effect = ActionEffect(
            action_desc=desc,
            screen_change=screen_change,
            hp_before=prev_state.hp_ratio,
            hp_after=curr_state.hp_ratio,
            new_objects=new_objects,
            lost_objects=lost_objects,
            inventory_change=inv_change,
            position_delta=pos_delta,
            timestamp=time.time(),
        )
        self.action_history.append(effect)

        # Track HP changes
        self.hp_history.append(curr_state.hp_ratio)
        hp_delta = curr_state.hp_ratio - prev_state.hp_ratio
        if hp_delta > 0.05:
            self.hp_recovery_actions.append(desc)
        elif hp_delta < -0.05:
            self.hp_damage_actions.append(desc)

        # Track action effectiveness
        effect_score = (
            abs(hp_delta) * 2
            + len(new_objects) * 0.3
            + len(inv_change) * 0.5
            + min(screen_change, 1.0) * 0.2
        )
        prev_avg = self.effective_actions.get(desc, 0.0)
        count = self.total_actions[desc]
        self.effective_actions[desc] = prev_avg + (effect_score - prev_avg) / count

        # Track objects
        for obj in curr_state.nearby_entities:
            self.seen_objects[obj] = self.seen_objects.get(obj, 0) + 1
            if obj not in self.object_cooccurrence:
                self.object_cooccurrence[obj] = set()
            self.object_cooccurrence[obj].update(curr_entities - {obj})

        # Track exploration
        if curr_state.position:
            grid = (int(curr_state.position[0] // 100), int(curr_state.position[1] // 100))
            is_new_region = grid not in self.visited_regions
            self.visited_regions.add(grid)
            if grid not in self.region_objects:
                self.region_objects[grid] = set()
            self.region_objects[grid].update(curr_entities)

            if is_new_region and curr_entities:
                self.discoveries.append(Discovery(
                    what=f"New area ({grid[0]},{grid[1]}): found {', '.join(list(curr_entities)[:5])}",
                    step=self.total_steps,
                    timestamp=time.time(),
                ))

        # Log new discoveries
        for obj in new_objects:
            if self.seen_objects.get(obj, 0) <= 1:
                self.discoveries.append(Discovery(
                    what=f"First sighting of '{obj}'",
                    step=self.total_steps,
                    timestamp=time.time(),
                ))

    def record_death(self, state: GameState):
        """Record a death event with context."""
        self.total_deaths += 1

        recent = [e.action_desc for e in list(self.action_history)[-5:]]
        hp_timeline = list(self.hp_history)[-10:]

        event = DeathEvent(
            step=self.total_steps,
            recent_actions=recent,
            nearby_objects=list(state.nearby_entities),
            hp_timeline=hp_timeline,
            timestamp=time.time(),
        )
        self.deaths.append(event)

        logger.info(f"Death #{self.total_deaths} at step {self.total_steps}, "
                     f"nearby: {state.nearby_entities[:5]}")

    def get_llm_context(self) -> str:
        """Generate a rich text summary for the LLM strategic planner.

        This is the main output — a narrative of what the agent has learned.
        """
        elapsed = time.time() - self._session_start
        elapsed_min = elapsed / 60

        lines = []

        # --- Session overview ---
        lines.append(f"=== Agent Experience ({elapsed_min:.0f}min, {self.total_steps} steps, {self.total_deaths} deaths) ===")

        # --- Current situation ---
        if self.hp_history:
            lines.append(f"Current HP: {self.hp_history[-1]:.0%}")

        # --- Recent actions and effects ---
        recent = list(self.action_history)[-10:]
        if recent:
            lines.append("\n--- Recent Actions ---")
            for e in recent:
                parts = [e.action_desc]
                if e.hp_after != e.hp_before:
                    delta = e.hp_after - e.hp_before
                    parts.append(f"HP {delta:+.0%}")
                if e.new_objects:
                    parts.append(f"appeared: {','.join(e.new_objects[:3])}")
                if e.lost_objects:
                    parts.append(f"disappeared: {','.join(e.lost_objects[:3])}")
                if e.inventory_change:
                    changes = [f"{k}{v:+d}" for k, v in e.inventory_change.items()]
                    parts.append(f"inv: {','.join(changes)}")
                lines.append(f"  {' | '.join(parts)}")

        # --- Most effective actions ---
        if self.effective_actions:
            sorted_actions = sorted(self.effective_actions.items(), key=lambda x: -x[1])
            top = sorted_actions[:5]
            lines.append("\n--- Most Effective Actions ---")
            for desc, score in top:
                count = self.total_actions.get(desc, 0)
                lines.append(f"  {desc}: effect={score:.2f}, used {count}x")

        # --- HP patterns ---
        if self.hp_damage_actions:
            from collections import Counter
            damage_counts = Counter(self.hp_damage_actions).most_common(3)
            lines.append(f"\n--- Dangerous Actions (cause HP loss) ---")
            for act, cnt in damage_counts:
                lines.append(f"  {act}: caused damage {cnt}x")

        if self.hp_recovery_actions:
            from collections import Counter
            heal_counts = Counter(self.hp_recovery_actions).most_common(3)
            lines.append(f"\n--- Healing Actions (restore HP) ---")
            for act, cnt in heal_counts:
                lines.append(f"  {act}: healed {cnt}x")

        # --- Death analysis ---
        if self.deaths:
            lines.append(f"\n--- Deaths ({self.total_deaths} total) ---")
            for d in self.deaths[-3:]:  # Last 3 deaths
                lines.append(f"  Death at step {d.step}: "
                             f"nearby={d.nearby_objects[:3]}, "
                             f"last actions={d.recent_actions[-3:]}")

        # --- Known objects ---
        if self.seen_objects:
            sorted_objects = sorted(self.seen_objects.items(), key=lambda x: -x[1])
            lines.append(f"\n--- Known Objects ({len(self.seen_objects)} types) ---")
            for obj, count in sorted_objects[:10]:
                lines.append(f"  {obj}: seen {count}x")

        # --- Exploration ---
        lines.append(f"\n--- Exploration ---")
        lines.append(f"  Areas visited: {len(self.visited_regions)} regions")

        # --- Recent discoveries ---
        if self.discoveries:
            recent_disc = self.discoveries[-5:]
            lines.append(f"\n--- Recent Discoveries ---")
            for d in recent_disc:
                lines.append(f"  Step {d.step}: {d.what}")

        return "\n".join(lines)

    def reset_episode(self):
        """Reset per-episode state when a new game/episode starts.

        Keeps cumulative knowledge (object stats, effective actions, death patterns)
        but clears episode-specific tracking (HP timeline, recent actions, position).
        """
        logger.info(f"Episode reset at step {self.total_steps} "
                     f"(keeping {len(self.seen_objects)} object types, "
                     f"{len(self.effective_actions)} action patterns)")

        # Clear episode-specific state
        self.action_history.clear()
        self.hp_history.clear()
        self.visited_regions.clear()
        self.region_objects.clear()

        # Keep cumulative knowledge:
        # - seen_objects, object_cooccurrence (what exists in the game)
        # - effective_actions, total_actions (what actions do)
        # - deaths (death patterns to avoid)
        # - hp_recovery_actions, hp_damage_actions (what helps/hurts)
        # - discoveries (things learned)

    def detect_new_game(self, prev_state: GameState, curr_state: GameState) -> bool:
        """Heuristic: detect if a new game/episode started.

        Signs of a new game:
        - HP jumped from low/zero to full
        - Inventory completely reset
        - Large position teleport
        - Many objects changed at once
        """
        # HP reset: was dead/low, now full
        if prev_state.hp_ratio < 0.2 and curr_state.hp_ratio > 0.8:
            return True

        # Inventory wipe: had items, now empty
        if prev_state.inventory and not curr_state.inventory:
            return True

        # Massive position change (teleport/respawn)
        if prev_state.position and curr_state.position:
            dx = abs(curr_state.position[0] - prev_state.position[0])
            dy = abs(curr_state.position[1] - prev_state.position[1])
            if dx + dy > 500:  # large jump
                return True

        return False

    def get_stats(self) -> Dict:
        """Get summary stats for GUI display."""
        return {
            "total_steps": self.total_steps,
            "total_deaths": self.total_deaths,
            "unique_objects": len(self.seen_objects),
            "areas_explored": len(self.visited_regions),
            "discoveries": len(self.discoveries),
            "effective_actions": len([v for v in self.effective_actions.values() if v > 0.1]),
            "session_minutes": (time.time() - self._session_start) / 60,
        }
