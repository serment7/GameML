"""RL-based tactical action selection with simultaneous key support.

Uses a multi-binary policy: each hold-key has an independent on/off output,
plus a categorical head for mouse/tap actions. This enables combinations
like "hold W + hold Shift + click" (move + sprint + shoot).
"""

import os
import logging
import threading
from typing import Optional, List, Tuple, Set
from collections import deque
import random

import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.distributions import Categorical, Bernoulli

from gameml.types import GameState, Action, TaskNode
from gameml.constants import ActionType
from gameml.strategy.key_discovery import KeyDiscovery, KeyMap, BLOCKED_KEYS

logger = logging.getLogger(__name__)


class VisionEncoder(nn.Module):
    """CNN encoder for raw game frames (160x160 RGB).

    RGB input preserves color information critical for distinguishing
    resources (copper ore vs terrain have similar brightness but different hue).

    Extracts spatial features that YOLO bounding boxes cannot capture:
    terrain textures, resource colors, UI elements, scene context, etc.
    """

    FRAME_SIZE = 160
    CHANNELS = 3
    OUTPUT_DIM = 256

    def __init__(self):
        super().__init__()
        self.conv = nn.Sequential(
            nn.Conv2d(3, 32, kernel_size=8, stride=4),   # 160 → 39
            nn.ReLU(),
            nn.Conv2d(32, 64, kernel_size=4, stride=2),  # 39 → 18
            nn.ReLU(),
            nn.Conv2d(64, 64, kernel_size=3, stride=2),  # 18 → 8
            nn.ReLU(),
        )
        # 64 * 8 * 8 = 4096
        self.fc = nn.Linear(64 * 8 * 8, self.OUTPUT_DIM)

    def forward(self, x):
        """x: (batch, 3, 160, 160) float32 in [0,1]."""
        conv_out = self.conv(x)
        flat = conv_out.reshape(conv_out.size(0), -1)
        return torch.relu(self.fc(flat))


class CursorCropEncoder(nn.Module):
    """CNN encoder for the cursor-area crop (96x96 RGB, 1:1 scale).

    High-resolution view of what's directly under the cursor. With 1:1 pixel
    mapping (no downscale), objects as small as 10px retain full detail.
    RGB preserves color for resource type distinction (copper=red, iron=blue, coal=black).
    """

    CROP_SIZE = 96
    CHANNELS = 3
    OUTPUT_DIM = 128

    def __init__(self):
        super().__init__()
        self.conv = nn.Sequential(
            nn.Conv2d(3, 16, kernel_size=3, stride=2),   # 96 → 47
            nn.ReLU(),
            nn.Conv2d(16, 32, kernel_size=3, stride=2),  # 47 → 23
            nn.ReLU(),
            nn.Conv2d(32, 64, kernel_size=3, stride=2),  # 23 → 11
            nn.ReLU(),
            nn.Conv2d(64, 64, kernel_size=3, stride=2),  # 11 → 5
            nn.ReLU(),
        )
        # 64 * 5 * 5 = 1600
        self.fc = nn.Linear(64 * 5 * 5, self.OUTPUT_DIM)

    def forward(self, x):
        """x: (batch, 3, 96, 96) float32 in [0,1]."""
        conv_out = self.conv(x)
        flat = conv_out.reshape(conv_out.size(0), -1)
        return torch.relu(self.fc(flat))


    # Mouse target grid: RL picks which screen cell to target
MOUSE_GRID_W = 8
MOUSE_GRID_H = 6
MOUSE_GRID_SIZE = MOUSE_GRID_W * MOUSE_GRID_H  # 48 cells


class CompositePolicy(nn.Module):
    """Multi-head actor-critic for simultaneous actions.

    Four output heads:
    - hold_head: binary per holdable key (WASD, shift, mouse buttons)
    - mouse_head: categorical for action type (click, keypress, scroll, wait)
    - target_head: categorical over screen grid cells (WHERE to aim mouse)
    - critic: scalar value estimate

    The target_head gives RL fine spatial control over mouse position,
    replacing the old heuristic-based target selection.
    """

    def __init__(self, state_dim: int, n_hold_keys: int, n_mouse_actions: int,
                 hidden: int = 256, use_vision: bool = True):
        super().__init__()
        self.use_vision = use_vision

        # Scene encoder (CNN for full frame)
        self.vision_encoder = VisionEncoder() if use_vision else None
        vision_dim = VisionEncoder.OUTPUT_DIM if use_vision else 0

        # Cursor crop encoder (CNN for object-level detail)
        self.cursor_encoder = CursorCropEncoder() if use_vision else None
        cursor_dim = CursorCropEncoder.OUTPUT_DIM if use_vision else 0

        # Fusion layer: structured + scene + cursor → shared representation
        fused_dim = state_dim + vision_dim + cursor_dim
        self.shared = nn.Sequential(
            nn.Linear(fused_dim, hidden),
            nn.ReLU(),
            nn.Linear(hidden, hidden),
            nn.ReLU(),
        )
        # Binary output per holdable key (sigmoid → hold probability)
        self.hold_head = nn.Linear(hidden, n_hold_keys)
        # Categorical for mouse/tap actions (WHAT to do)
        self.mouse_head = nn.Linear(hidden, n_mouse_actions)
        # Categorical for mouse target grid cell (WHERE to aim)
        self.target_head = nn.Linear(hidden, MOUSE_GRID_SIZE)
        # Value head
        self.critic = nn.Linear(hidden, 1)

    def forward(self, structured_features, frame=None, cursor_crop=None):
        """Forward pass with optional vision inputs.

        Returns:
            hold_logits: (batch, n_hold_keys)
            mouse_logits: (batch, n_mouse_actions)
            target_logits: (batch, MOUSE_GRID_SIZE)
            value: (batch, 1)
        """
        parts = [structured_features]

        if self.use_vision and self.vision_encoder is not None:
            if frame is not None:
                parts.append(self.vision_encoder(frame))
            else:
                parts.append(torch.zeros(
                    structured_features.size(0), VisionEncoder.OUTPUT_DIM,
                    device=structured_features.device,
                ))

        if self.use_vision and self.cursor_encoder is not None:
            if cursor_crop is not None:
                parts.append(self.cursor_encoder(cursor_crop))
            else:
                parts.append(torch.zeros(
                    structured_features.size(0), CursorCropEncoder.OUTPUT_DIM,
                    device=structured_features.device,
                ))

        fused = torch.cat(parts, dim=-1)

        features = self.shared(fused)
        hold_logits = self.hold_head(features)
        mouse_logits = self.mouse_head(features)
        target_logits = self.target_head(features)
        value = self.critic(features)
        return hold_logits, mouse_logits, target_logits, value


class TacticalAgent:
    """PPO agent with simultaneous key hold + mouse action support."""

    def __init__(
        self,
        profile_name: str = "default",
        state_dim: int = 128,
        learning_rate: float = 3e-4,
        gamma: float = 0.99,
        epsilon_clip: float = 0.2,
        device: str = "cuda",
    ):
        self.profile_name = profile_name
        self.state_dim = state_dim
        self.gamma = gamma
        self.epsilon_clip = epsilon_clip
        self.device = torch.device(device if torch.cuda.is_available() else "cpu")

        # Dynamic screen dimensions for coordinate normalization
        import ctypes
        self._screen_w = float(ctypes.windll.user32.GetSystemMetrics(0))
        self._screen_h = float(ctypes.windll.user32.GetSystemMetrics(1))

        # Key discovery system
        self.key_discovery = KeyDiscovery(profile_name)

        # Action tables (built from keymap)
        self.hold_keys: List[str] = []      # Keys that can be held (WASD, shift, etc.)
        self.mouse_actions: List[Action] = []  # Tap keys, clicks, wait, etc.
        self.n_hold = 0
        self.n_mouse = 0

        # Experience buffers: RL samples + dedicated demo buffer (never overwritten by RL)
        self.buffer: deque = deque(maxlen=4096)
        self.demo_buffer: deque = deque(maxlen=8192)  # larger, persists across episodes

        # Lock must exist before _build_action_tables (it uses it on rebuild)
        self._swap_lock = threading.Lock()

        self._build_action_tables()

        # Policy network (double-buffer: train_policy trains, then swaps into policy)
        self.policy = CompositePolicy(
            state_dim, max(self.n_hold, 1), max(self.n_mouse, 2)
        ).to(self.device)
        self.train_policy = CompositePolicy(
            state_dim, max(self.n_hold, 1), max(self.n_mouse, 2)
        ).to(self.device)
        self.train_policy.load_state_dict(self.policy.state_dict())
        self.optimizer = optim.Adam(self.train_policy.parameters(), lr=learning_rate)

        self._prev_raw_frame = None  # for frame-diff features
        self._epsilon = 0.3
        self._exploration_phase = True
        self._explore_interval = 10
        self._step_counter = 0

        # Training stats (updated by train_step, read by process log)
        self._last_loss = 0.0
        self._last_policy_loss = 0.0
        self._last_value_loss = 0.0
        self._last_entropy = 0.0
        self._train_count = 0
        self._cumulative_loss = 0.0
        self._nan_count = 0
        self._learning_rate = learning_rate

    def initialize_keymap(self, knowledge_context: str = ""):
        """Initialize key mappings from knowledge (call once at start)."""
        if knowledge_context:
            self.key_discovery.infer_from_knowledge(knowledge_context)
        else:
            self.key_discovery._apply_defaults()
            self.key_discovery.keymap.save(self.key_discovery._keymap_path)

        self._build_action_tables()
        logger.info(f"Action table: {self.n_hold} hold keys, {self.n_mouse} mouse/tap actions")

    # Mouse button hold identifiers — mixed into hold_keys list
    # so the policy outputs independent binary hold decisions for them
    MOUSE_HOLD_LEFT = "left_hold"
    MOUSE_HOLD_RIGHT = "right_hold"
    _MOUSE_HOLDS = {MOUSE_HOLD_LEFT, MOUSE_HOLD_RIGHT}

    def _build_action_tables(self):
        """Split keymap into hold-keys and mouse/tap actions.

        hold_keys includes both keyboard keys (WASD, shift, ...) and
        mouse button holds (left_hold, right_hold). The executor
        separates them in _build_composite().
        """
        old_hold = self.n_hold
        old_mouse = self.n_mouse

        self.hold_keys = []
        self.mouse_actions = []

        for name, kb in self.key_discovery.keymap.bindings.items():
            key = kb.key.lower()
            if key in BLOCKED_KEYS:
                continue

            if kb.action_type == "hold":
                # Hold keys: WASD, shift, ctrl, etc.
                if key not in self.hold_keys:
                    self.hold_keys.append(key)
            else:
                # Tap keys, clicks, scrolls → mouse_actions
                mods = [m.lower() for m in kb.modifiers] if kb.modifiers else []
                if key in ("left_click", "right_click", "middle_click"):
                    atype = {
                        "left_click": ActionType.CLICK,
                        "right_click": ActionType.RIGHT_CLICK,
                        "middle_click": ActionType.CLICK,
                    }[key]
                    self.mouse_actions.append(Action(
                        action_type=atype,
                        params={"target": "nearest_entity", "modifiers": mods},
                        description=kb.description,
                    ))
                elif key in ("scroll_up", "scroll_down"):
                    amount = 1 if key == "scroll_up" else -1
                    self.mouse_actions.append(Action(
                        action_type=ActionType.SCROLL,
                        params={"amount": amount},
                        description=kb.description,
                    ))
                else:
                    self.mouse_actions.append(Action(
                        action_type=ActionType.KEYPRESS,
                        params={"key": key, "modifiers": mods},
                        description=kb.description,
                    ))

        # --- Mouse button holds (Factorio: right_hold = mine, left_hold = shoot/place) ---
        if self.MOUSE_HOLD_LEFT not in self.hold_keys:
            self.hold_keys.append(self.MOUSE_HOLD_LEFT)
        if self.MOUSE_HOLD_RIGHT not in self.hold_keys:
            self.hold_keys.append(self.MOUSE_HOLD_RIGHT)

        # Always include base mouse actions and wait
        base = [
            Action(ActionType.CLICK, {"target": "nearest_entity"},
                   description="Click nearest object"),
            Action(ActionType.CLICK, {"target": "random_detection"},
                   description="Click random object"),
            Action(ActionType.MOVE, {"target": "nearest_entity"},
                   description="Move cursor to nearest object"),
            Action(ActionType.WAIT, {"duration": 0.05},
                   description="No extra action"),
        ]
        seen = {a.description for a in self.mouse_actions}
        for ba in base:
            if ba.description not in seen:
                self.mouse_actions.append(ba)

        self.n_hold = len(self.hold_keys)
        self.n_mouse = len(self.mouse_actions)

        # Rebuild both policies if dimensions changed (skip on first init — __init__ builds them)
        if (self.n_hold != old_hold or self.n_mouse != old_mouse) and self.n_hold > 0 \
                and hasattr(self, 'policy'):
            with self._swap_lock:
                self.policy = CompositePolicy(
                    self.state_dim, self.n_hold, self.n_mouse
                ).to(self.device)
                self.train_policy = CompositePolicy(
                    self.state_dim, self.n_hold, self.n_mouse
                ).to(self.device)
                self.train_policy.load_state_dict(self.policy.state_dict())
                self.optimizer = optim.Adam(self.train_policy.parameters(), lr=3e-4)
            self.buffer.clear()
            logger.info(f"Policy rebuilt: {self.n_hold} hold keys, {self.n_mouse} mouse actions")

    def select_action(self, state: GameState, task: Optional[TaskNode] = None) -> Tuple[Action, int, float]:
        """Select composite action: which keys to hold + which mouse action.

        Returns (action, action_code, old_log_prob) for PPO training.
        """
        self._step_counter += 1

        # Exploration: periodically try unexplored keys
        if (self._exploration_phase and
                self._step_counter % self._explore_interval == 0):
            explore_action = self.key_discovery.get_exploration_action()
            if explore_action:
                return explore_action, -1, 0.0
            else:
                self._exploration_phase = False
                self._epsilon = 0.1
                self._build_action_tables()
                logger.info("Key exploration complete")

        if self.n_hold == 0 and self.n_mouse == 0:
            return Action(ActionType.WAIT, {"duration": 0.05}, description="Wait"), -1, 0.0

        structured, frame, cursor_crop = self.state_to_tensor(state, task)
        structured_batch = structured.unsqueeze(0)
        frame_batch = frame.unsqueeze(0) if frame is not None else None
        cursor_batch = cursor_crop.unsqueeze(0) if cursor_crop is not None else None

        with torch.no_grad():
            hold_logits, mouse_logits, target_logits, value = self.policy(
                structured_batch, frame_batch, cursor_batch)

        # Sample hold keys (independent Bernoulli per key)
        if random.random() < self._epsilon:
            # Random exploration: randomly toggle keys
            hold_decisions = torch.randint(0, 2, (1, self.n_hold), device=self.device).float()
            mouse_idx = random.randint(0, self.n_mouse - 1)
            target_idx = random.randint(0, MOUSE_GRID_SIZE - 1)
        else:
            hold_probs = torch.sigmoid(hold_logits)
            hold_decisions = torch.bernoulli(hold_probs)
            mouse_probs = torch.softmax(mouse_logits, dim=-1)
            mouse_idx = Categorical(mouse_probs).sample().item()
            target_probs = torch.softmax(target_logits, dim=-1)
            target_idx = Categorical(target_probs).sample().item()

        # Compute log_prob for PPO (must use policy output, not random)
        hold_probs = torch.sigmoid(hold_logits)
        hold_lp = (
            hold_decisions * torch.log(hold_probs + 1e-8) +
            (1 - hold_decisions) * torch.log(1 - hold_probs + 1e-8)
        ).sum(dim=-1)
        mouse_probs = torch.softmax(mouse_logits, dim=-1)
        mouse_lp = torch.log(mouse_probs[0, mouse_idx] + 1e-8)
        target_probs = torch.softmax(target_logits, dim=-1)
        target_lp = torch.log(target_probs[0, target_idx] + 1e-8)
        old_log_prob = (hold_lp + mouse_lp + target_lp).item()

        # Convert hold decisions to key names
        active_hold_keys = set()
        for i, key in enumerate(self.hold_keys):
            if hold_decisions[0, i].item() > 0.5:
                active_hold_keys.add(key)

        # Get mouse action
        mouse_action_obj = self.mouse_actions[mouse_idx]

        # Convert grid cell to screen coordinates
        target_x, target_y = self._grid_to_screen(target_idx, state)

        # Build composite action
        composite = self._build_composite(
            active_hold_keys, mouse_action_obj, state, target_x, target_y)

        # Encode action index for training
        action_code = self._encode_action(hold_decisions[0], mouse_idx, target_idx)

        return composite, action_code, old_log_prob

    @staticmethod
    def _compute_edge_density(crop: np.ndarray) -> float:
        """Edge density of a grayscale crop as visual complexity measure."""
        if crop.size == 0:
            return 0.0
        dx = np.abs(np.diff(crop, axis=1)).mean()
        dy = np.abs(np.diff(crop, axis=0)).mean()
        return float(min((dx + dy) * 4.0, 1.0))

    def _grid_to_screen(self, grid_idx: int, state: GameState) -> Tuple[int, int]:
        """Convert a grid cell index to screen (x, y) coordinates.

        Grid is MOUSE_GRID_W x MOUSE_GRID_H over the game window.
        Returns the center of the selected cell with small random jitter
        for sub-cell precision.
        """
        fw = float(getattr(state, '_frame_width', 0) or self._screen_w)
        fh = float(getattr(state, '_frame_height', 0) or self._screen_h)

        col = grid_idx % MOUSE_GRID_W
        row = grid_idx // MOUSE_GRID_W

        cell_w = fw / MOUSE_GRID_W
        cell_h = fh / MOUSE_GRID_H

        # Center of cell + random jitter within ±40% of cell for sub-cell precision
        x = (col + 0.5) * cell_w + random.uniform(-0.4, 0.4) * cell_w
        y = (row + 0.5) * cell_h + random.uniform(-0.4, 0.4) * cell_h

        return int(max(0, min(x, fw - 1))), int(max(0, min(y, fh - 1)))

    def _saliency_target(self, frame: np.ndarray, state: GameState) -> tuple:
        """Pick a click target based on pixel saliency when no YOLO detections.

        Uses edge density + color variance to prefer resource patches
        (colorful, textured) over empty terrain (uniform brown/green).
        Returns (x, y) in screen coordinates, or None if nothing interesting.
        """
        h, w = frame.shape[:2]
        grid = 32
        best_score = -1.0
        best_cx, best_cy = w // 2, h // 2

        for gy in range(0, h - grid + 1, grid):
            for gx in range(0, w - grid + 1, grid):
                cell = frame[gy:gy + grid, gx:gx + grid].astype(np.float32)

                # Edge density (texture complexity)
                dx = np.abs(np.diff(cell, axis=1)).mean()
                dy = np.abs(np.diff(cell, axis=0)).mean()
                edge_score = dx + dy

                # Color variance (resources are colorful, terrain is uniform)
                color_var = 0.0
                if cell.ndim == 3 and cell.shape[2] == 3:
                    r, g, b = cell[:,:,0].mean(), cell[:,:,1].mean(), cell[:,:,2].mean()
                    # High color variance = likely resource/object, not terrain
                    color_var = np.std([r, g, b])

                score = edge_score + color_var * 2.0 + random.random() * 0.005
                if score > best_score:
                    best_score = score
                    best_cx = gx + grid // 2
                    best_cy = gy + grid // 2

        # If nothing is visually interesting, return None
        if best_score < 0.03:
            return None

        fw = float(getattr(state, '_frame_width', 0) or self._screen_w)
        fh = float(getattr(state, '_frame_height', 0) or self._screen_h)
        return int(best_cx / w * fw), int(best_cy / h * fh)

    def _pick_click_target(self, state: GameState, target: str = "") -> tuple:
        """Pick a click coordinate in game-relative pixels.

        Priority: detection target > random detection > pixel saliency > screen center.
        """
        if target == "nearest_entity" and state.detections:
            best = max(state.detections, key=lambda d: d.confidence)
            return int(best.center[0]), int(best.center[1])
        if target == "random_detection" and state.detections:
            det = random.choice(state.detections)
            return int(det.center[0]), int(det.center[1])
        if state.detections:
            det = random.choice(state.detections)
            return int(det.center[0]), int(det.center[1])

        # No detections: pixel saliency fallback
        if state.raw_frame is not None:
            result = self._saliency_target(state.raw_frame, state)
            if result is not None:
                return result

        # Nothing interesting found: random screen position for exploration
        fw = float(getattr(state, '_frame_width', 0) or self._screen_w)
        fh = float(getattr(state, '_frame_height', 0) or self._screen_h)
        margin = 0.1
        rx = random.uniform(margin, 1.0 - margin) * fw
        ry = random.uniform(margin, 0.85) * fh  # avoid bottom toolbar
        return int(rx), int(ry)

    # Mining reach as fraction of screen size (~6 tiles in Factorio)
    MINING_REACH_FRAC = 0.12  # ~12% of screen width/height

    def _get_character_pos(self, state: GameState) -> Tuple[float, float]:
        """Get character position in screen coordinates.

        In Factorio the player character is always at screen center.
        Uses player detection if available, otherwise falls back to screen center.
        """
        if state.detections:
            for det in state.detections:
                if "player" in det.class_name.lower():
                    return det.center
        # Factorio: character is always at screen center
        fw = float(getattr(state, '_frame_width', 0) or self._screen_w)
        fh = float(getattr(state, '_frame_height', 0) or self._screen_h)
        return fw / 2, fh / 2

    def _constrain_to_mining_range(self, tx: float, ty: float,
                                    char_x: float, char_y: float,
                                    state: GameState) -> Tuple[int, int]:
        """Clamp target (tx, ty) to within mining reach of character."""
        fw = float(getattr(state, '_frame_width', 0) or self._screen_w)
        fh = float(getattr(state, '_frame_height', 0) or self._screen_h)
        reach_x = fw * self.MINING_REACH_FRAC
        reach_y = fh * self.MINING_REACH_FRAC

        dx = tx - char_x
        dy = ty - char_y
        dist = max((dx * dx + dy * dy) ** 0.5, 1e-6)
        max_dist = min(reach_x, reach_y)

        if dist > max_dist:
            # Clamp to edge of mining reach circle
            scale = max_dist / dist
            tx = char_x + dx * scale
            ty = char_y + dy * scale

        return int(tx), int(ty)

    def _build_composite(self, hold_keys: Set[str], mouse_action: Action,
                         state: GameState,
                         learned_x: int = 0, learned_y: int = 0) -> Action:
        """Build a COMPOSITE action from hold keys + mouse action.

        Uses learned_x/learned_y from the target_head as the primary mouse
        target, replacing heuristic-based target selection.

        When mining (right_hold), constrains cursor to within character's
        mining reach. If the target is far, adds movement keys toward it.
        """
        # Separate mouse button holds from keyboard holds
        kb_holds = {k for k in hold_keys if k not in self._MOUSE_HOLDS}
        mouse_holds = {k for k in hold_keys if k in self._MOUSE_HOLDS}

        # Use RL-learned target position as default
        target_x, target_y = learned_x, learned_y

        # --- Mining range constraint ---
        is_mining = self.MOUSE_HOLD_RIGHT in mouse_holds
        if is_mining:
            char_x, char_y = self._get_character_pos(state)
            fw = float(getattr(state, '_frame_width', 0) or self._screen_w)
            fh = float(getattr(state, '_frame_height', 0) or self._screen_h)

            dx = target_x - char_x
            dy = target_y - char_y
            dist_frac = ((dx / fw) ** 2 + (dy / fh) ** 2) ** 0.5

            if dist_frac > self.MINING_REACH_FRAC:
                target_x, target_y = self._constrain_to_mining_range(
                    target_x, target_y, char_x, char_y, state)

                # Add movement toward the original target to close the gap
                if dx > fw * 0.05:
                    kb_holds.add("d")
                elif dx < -fw * 0.05:
                    kb_holds.add("a")
                if dy > fh * 0.05:
                    kb_holds.add("s")
                elif dy < -fh * 0.05:
                    kb_holds.add("w")

        params = {
            "hold_keys": list(kb_holds),
            "hold_mouse": list(mouse_holds),
            "x": target_x,
            "y": target_y,
        }

        # Resolve one-shot mouse action type
        # If no detections, downgrade clicks to moves (don't click empty space)
        no_targets = not state.detections
        if mouse_action.action_type == ActionType.CLICK:
            params["mouse_action"] = "move" if no_targets else "click"
        elif mouse_action.action_type == ActionType.RIGHT_CLICK:
            params["mouse_action"] = "move" if no_targets else "right_click"
        elif mouse_action.action_type == ActionType.MOVE:
            params["mouse_action"] = "move"
        elif mouse_action.action_type == ActionType.SCROLL:
            params["mouse_action"] = "scroll"
            params["amount"] = mouse_action.params.get("amount", 1)
        elif mouse_action.action_type == ActionType.KEYPRESS:
            params["mouse_action"] = "tap"
            params["tap_key"] = mouse_action.params.get("key", "")
        elif mouse_action.action_type == ActionType.WAIT:
            params["mouse_action"] = None
        else:
            params["mouse_action"] = None

        desc_parts = []
        if kb_holds:
            desc_parts.append(f"Hold({'+'.join(sorted(kb_holds))})")
        if mouse_holds:
            labels = {"left_hold": "LMB", "right_hold": "RMB"}
            desc_parts.append(f"Hold({'+'.join(labels.get(m, m) for m in sorted(mouse_holds))})")
        if mouse_action.description and mouse_action.action_type != ActionType.WAIT:
            desc_parts.append(mouse_action.description)
        # Show grid cell for debugging
        fw = float(getattr(state, '_frame_width', 0) or self._screen_w)
        fh = float(getattr(state, '_frame_height', 0) or self._screen_h)
        col = int(target_x / fw * MOUSE_GRID_W)
        row = int(target_y / fh * MOUSE_GRID_H)
        desc_parts.append(f"@({col},{row})")
        description = " + ".join(desc_parts) if desc_parts else "Idle"

        return Action(
            action_type=ActionType.COMPOSITE,
            params=params,
            description=description,
        )

    def _encode_action(self, hold_bits: torch.Tensor, mouse_idx: int,
                       target_idx: int = 0) -> int:
        """Encode action as a single integer for buffer storage.

        Pack: target_idx * (n_mouse * 2^n_hold) + mouse_idx * 2^n_hold + hold_int
        """
        hold_int = 0
        for i in range(len(hold_bits)):
            if hold_bits[i].item() > 0.5:
                hold_int |= (1 << i)
        hold_space = 1 << self.n_hold
        return target_idx * (self.n_mouse * hold_space) + mouse_idx * hold_space + hold_int

    def _decode_action(self, code: int) -> Tuple[torch.Tensor, int, int]:
        """Decode action code back to hold_bits, mouse_idx, and target_idx."""
        hold_space = 1 << self.n_hold
        mouse_space = self.n_mouse * hold_space

        target_idx = code // mouse_space
        remainder = code % mouse_space
        mouse_idx = remainder // hold_space
        hold_int = remainder % hold_space

        hold_bits = torch.zeros(self.n_hold)
        for i in range(self.n_hold):
            if hold_int & (1 << i):
                hold_bits[i] = 1.0
        return hold_bits, mouse_idx, target_idx

    def compute_log_prob(self, state: GameState, hold_keys_set: set,
                         mouse_idx: int, target_idx: int,
                         task: Optional[TaskNode] = None) -> Tuple[int, float]:
        """Compute the policy's log_prob for an observed (demo) action.

        Used in demo mode: the human chose the action, but we need the
        current policy's probability of that action for PPO training.

        Returns:
            (action_code, log_prob)
        """
        structured, frame, cursor_crop = self.state_to_tensor(state, task)
        structured_batch = structured.unsqueeze(0)
        frame_batch = frame.unsqueeze(0) if frame is not None else None
        cursor_batch = cursor_crop.unsqueeze(0) if cursor_crop is not None else None

        with torch.no_grad():
            hold_logits, mouse_logits, target_logits, _ = self.policy(
                structured_batch, frame_batch, cursor_batch)

        # Build hold_bits from the human's held keys
        hold_bits = torch.zeros(1, self.n_hold, device=self.device)
        for i, key in enumerate(self.hold_keys):
            if key in hold_keys_set:
                hold_bits[0, i] = 1.0

        # Compute log_prob
        hold_probs = torch.sigmoid(hold_logits).clamp(0.01, 0.99)
        hold_lp = (
            hold_bits * torch.log(hold_probs) +
            (1 - hold_bits) * torch.log(1 - hold_probs)
        ).sum(dim=-1)

        mouse_idx_clamped = min(mouse_idx, self.n_mouse - 1)
        mouse_probs = torch.softmax(mouse_logits, dim=-1)
        mouse_lp = torch.log(mouse_probs[0, mouse_idx_clamped] + 1e-8)

        target_idx_clamped = min(target_idx, MOUSE_GRID_SIZE - 1)
        target_probs = torch.softmax(target_logits, dim=-1)
        target_lp = torch.log(target_probs[0, target_idx_clamped] + 1e-8)

        log_prob = (hold_lp + mouse_lp + target_lp).item()
        action_code = self._encode_action(hold_bits[0], mouse_idx_clamped, target_idx_clamped)

        return action_code, log_prob

    @staticmethod
    def _get_cursor_pos() -> Tuple[float, float]:
        """Get current mouse cursor position (screen coordinates)."""
        import ctypes
        class POINT(ctypes.Structure):
            _fields_ = [("x", ctypes.c_long), ("y", ctypes.c_long)]
        pt = POINT()
        ctypes.windll.user32.GetCursorPos(ctypes.byref(pt))
        return pt.x, pt.y

    def state_to_tensor(self, state: GameState, task: Optional[TaskNode] = None) -> Tuple[torch.Tensor, Optional[torch.Tensor], Optional[torch.Tensor]]:
        """Convert game state to structured features + optional frame tensor.

        Returns:
            (structured_features, frame_tensor):
                structured_features: (state_dim,) YOLO-derived feature vector
                frame_tensor: (1, 160, 160) grayscale frame, or None if unavailable
        """
        features = np.zeros(self.state_dim, dtype=np.float32)

        # Use actual frame dimensions for normalization (not hardcoded 1920x1080)
        frame_w = float(getattr(state, '_frame_width', 0) or self._screen_w)
        frame_h = float(getattr(state, '_frame_height', 0) or self._screen_h)

        features[0] = state.hp_ratio
        features[1] = min(len(state.detections) / 20.0, 1.0)

        if state.position:
            features[2] = state.position[0] / frame_w
            features[3] = state.position[1] / frame_h

        # Mouse cursor position (normalized to frame coords)
        cx, cy = self._get_cursor_pos()
        features[4] = cx / self._screen_w
        features[5] = cy / self._screen_h

        # --- Cursor-object relationship features (slots 6-11) ---
        nearest_dist = 1.0  # normalized distance to nearest object
        nearest_dx = 0.0    # direction to nearest object (normalized)
        nearest_dy = 0.0
        cursor_on_object = 0.0  # 1.0 if cursor is inside a bounding box
        nearest_class = 0.0
        n_objects_near_cursor = 0.0  # how many objects within 10% of screen

        if state.detections:
            best_dist = float('inf')
            for det in state.detections:
                obj_cx, obj_cy = det.center
                # Distance in normalized coords
                dx = (obj_cx / frame_w) - (cx / self._screen_w)
                dy = (obj_cy / frame_h) - (cy / self._screen_h)
                dist = (dx * dx + dy * dy) ** 0.5

                if dist < best_dist:
                    best_dist = dist
                    nearest_dx = dx
                    nearest_dy = dy
                    nearest_class = det.class_id / 100.0

                # Check if cursor is inside this box
                if det.x1 <= cx <= det.x2 and det.y1 <= cy <= det.y2:
                    cursor_on_object = 1.0

                # Count objects near cursor (within 10% of diagonal)
                if dist < 0.1:
                    n_objects_near_cursor += 1

            nearest_dist = min(best_dist, 1.0)
        elif state.cursor_crop is not None:
            # Pixel-based fallback: use cursor crop visual features
            crop = state.cursor_crop
            features[10] = float(crop.mean())  # brightness as scene proxy
            features[11] = self._compute_edge_density(crop)  # visual complexity

        features[6] = nearest_dist
        features[7] = nearest_dx
        features[8] = nearest_dy
        features[9] = cursor_on_object
        if state.detections:
            features[10] = nearest_class
            features[11] = min(n_objects_near_cursor / 5.0, 1.0)

        # --- Per-detection features (slots 12+) ---
        for i, det in enumerate(state.detections[:19]):
            base = 12 + i * 6
            if base + 5 < self.state_dim:
                features[base] = det.x1 / frame_w
                features[base + 1] = det.y1 / frame_h
                features[base + 2] = det.x2 / frame_w
                features[base + 3] = det.y2 / frame_h
                features[base + 4] = det.confidence
                features[base + 5] = det.class_id / 100.0

        # Slots 124-125: cursor-to-character distance (mining reach awareness)
        char_x, char_y = self._get_character_pos(state)
        cursor_char_dx = (cx / self._screen_w) - (char_x / frame_w)
        cursor_char_dy = (cy / self._screen_h) - (char_y / frame_h)
        features[124] = cursor_char_dx  # signed, so RL learns direction
        features[125] = cursor_char_dy

        # Slots 126-127: pixel-based features (always available, YOLO-independent)
        if state.raw_frame is not None:
            features[126] = float(state.raw_frame.mean())
            if self._prev_raw_frame is not None:
                features[127] = float(np.abs(
                    state.raw_frame.astype(np.float32)
                    - self._prev_raw_frame.astype(np.float32)
                ).mean())
            self._prev_raw_frame = state.raw_frame

        structured = torch.FloatTensor(features).to(self.device)

        # Frame tensor for scene vision encoder: (H,W,3) → (3,H,W)
        frame_tensor = None
        if state.raw_frame is not None:
            ft = torch.FloatTensor(state.raw_frame)
            if ft.dim() == 3 and ft.shape[-1] == 3:
                ft = ft.permute(2, 0, 1)  # HWC → CHW
            elif ft.dim() == 2:
                ft = ft.unsqueeze(0).expand(3, -1, -1)  # grayscale compat
            frame_tensor = ft.to(self.device)  # (3, 160, 160)

        # Cursor crop tensor for object-level encoder: (H,W,3) → (3,H,W)
        cursor_tensor = None
        if state.cursor_crop is not None:
            ct = torch.FloatTensor(state.cursor_crop)
            if ct.dim() == 3 and ct.shape[-1] == 3:
                ct = ct.permute(2, 0, 1)  # HWC → CHW
            elif ct.dim() == 2:
                ct = ct.unsqueeze(0).expand(3, -1, -1)  # grayscale compat
            cursor_tensor = ct.to(self.device)  # (3, 96, 96)

        return structured, frame_tensor, cursor_tensor

    def store_transition(self, state_tensors: tuple,
                         action_code: int, old_log_prob: float, reward: float,
                         next_state_tensors: tuple,
                         done: bool, is_demo: bool = False):
        if action_code < 0:
            return  # Skip exploration actions
        transition = (state_tensors, action_code, old_log_prob, reward, next_state_tensors, done)
        if is_demo:
            self.demo_buffer.append(transition)
        else:
            self.buffer.append(transition)

    def train_step(self, batch_size: int = 64) -> float:
        """Train on a batch using train_policy, then swap into policy.

        Uses stored old_log_probs for correct PPO importance sampling ratio.
        Called from a background thread — select_action() reads self.policy
        (never touched here).
        """
        if len(self.buffer) < batch_size:
            return 0.0

        batch = random.sample(list(self.buffer), batch_size)
        state_tuples, action_codes, old_log_probs, rewards, next_state_tuples, dones = zip(*batch)

        # Unpack structured features and frame tensors
        states_t = torch.stack([s[0] for s in state_tuples])
        rewards_t = torch.FloatTensor(rewards).to(self.device).clamp(-10.0, 10.0)
        next_states_t = torch.stack([s[0] for s in next_state_tuples])
        dones_t = torch.FloatTensor(dones).to(self.device)
        old_log_probs_t = torch.FloatTensor(old_log_probs).to(self.device)

        # Stack frame tensors if available (any sample has a frame → batch them)
        frames_t = None
        next_frames_t = None
        if any(s[1] is not None for s in state_tuples):
            dummy_frame = torch.zeros(VisionEncoder.CHANNELS, VisionEncoder.FRAME_SIZE,
                                      VisionEncoder.FRAME_SIZE, device=self.device)
            frames_t = torch.stack([
                s[1] if s[1] is not None else dummy_frame for s in state_tuples
            ])
            next_frames_t = torch.stack([
                s[1] if s[1] is not None else dummy_frame for s in next_state_tuples
            ])

        # Stack cursor crop tensors if available
        cursors_t = None
        next_cursors_t = None
        if any(len(s) > 2 and s[2] is not None for s in state_tuples):
            dummy_cursor = torch.zeros(CursorCropEncoder.CHANNELS, CursorCropEncoder.CROP_SIZE,
                                       CursorCropEncoder.CROP_SIZE, device=self.device)
            cursors_t = torch.stack([
                s[2] if len(s) > 2 and s[2] is not None else dummy_cursor for s in state_tuples
            ])
            next_cursors_t = torch.stack([
                s[2] if len(s) > 2 and s[2] is not None else dummy_cursor for s in next_state_tuples
            ])

        # Decode action codes
        hold_bits_list = []
        mouse_idx_list = []
        target_idx_list = []
        for code in action_codes:
            hb, mi, ti = self._decode_action(code)
            hold_bits_list.append(hb)
            mouse_idx_list.append(min(mi, self.n_mouse - 1))
            target_idx_list.append(min(ti, MOUSE_GRID_SIZE - 1))

        hold_bits_t = torch.stack(hold_bits_list).to(self.device)
        mouse_idx_t = torch.LongTensor(mouse_idx_list).to(self.device)
        target_idx_t = torch.LongTensor(target_idx_list).to(self.device)

        # Forward pass on TRAIN policy (not the inference policy)
        hold_logits, mouse_logits, target_logits, values = self.train_policy(
            states_t, frames_t, cursors_t)

        # Hold key log-probs (binary per key)
        hold_probs = torch.sigmoid(hold_logits)
        # Clamp to prevent log(0) and sigmoid saturation
        hold_probs = torch.clamp(hold_probs, 0.01, 0.99)
        hold_log_probs = (
            hold_bits_t * torch.log(hold_probs) +
            (1 - hold_bits_t) * torch.log(1 - hold_probs)
        ).sum(dim=-1)

        # Mouse action log-probs (categorical)
        mouse_probs = torch.softmax(mouse_logits, dim=-1)
        mouse_dist = Categorical(mouse_probs)
        mouse_log_probs = mouse_dist.log_prob(mouse_idx_t)

        # Target grid log-probs (categorical)
        target_probs = torch.softmax(target_logits, dim=-1)
        target_dist = Categorical(target_probs)
        target_log_probs = target_dist.log_prob(target_idx_t)

        # Current combined log-prob
        new_log_probs = hold_log_probs + mouse_log_probs + target_log_probs

        # Filter out stale samples where policy has diverged too far
        log_ratio_raw = new_log_probs - old_log_probs_t
        fresh_mask = log_ratio_raw.abs() < 5.0  # drop extremely stale samples
        if fresh_mask.sum() < 8:
            return 0.0  # too few fresh samples, skip update

        # Compute advantages using train_policy
        with torch.no_grad():
            _, _, _, next_values = self.train_policy(next_states_t, next_frames_t, next_cursors_t)
            targets = rewards_t + self.gamma * next_values.squeeze().clamp(-100.0, 100.0) * (1 - dones_t)
            targets = targets.clamp(-100.0, 100.0)
            advantages = targets - values.squeeze().detach()
            # Normalize advantages for stable training
            if advantages.numel() > 1:
                advantages = (advantages - advantages.mean()) / (advantages.std() + 1e-8)

        # PPO clipped loss — ratio uses OLD log-probs from collection time
        # Clamp log-ratio tightly: e^2 ≈ 7.4 is already extreme for PPO
        log_ratio = (new_log_probs - old_log_probs_t).clamp(-2.0, 2.0)
        ratio = torch.exp(log_ratio)
        clipped = torch.clamp(ratio, 1 - self.epsilon_clip, 1 + self.epsilon_clip)
        surr = torch.min(ratio * advantages, clipped * advantages)
        # Apply fresh mask: only learn from non-stale samples
        policy_loss = -(surr * fresh_mask.float()).sum() / fresh_mask.sum()
        # Huber loss instead of MSE to prevent value loss explosion
        value_loss = nn.functional.smooth_l1_loss(
            values.squeeze()[fresh_mask], targets[fresh_mask])

        # Entropy bonus — stronger coefficient to prevent collapse
        hold_entropy = -(hold_probs * torch.log(hold_probs) +
                         (1 - hold_probs) * torch.log(1 - hold_probs)).sum(dim=-1).mean()
        mouse_entropy = mouse_dist.entropy().mean()
        target_entropy = target_dist.entropy().mean()
        entropy = hold_entropy + mouse_entropy + target_entropy

        ppo_loss = policy_loss + 0.5 * value_loss - 0.005 * entropy

        # --- Behavioral Cloning loss from demo buffer ---
        bc_loss = torch.tensor(0.0, device=self.device)
        bc_weight = 2.0
        bc_batch_size = min(batch_size, len(self.demo_buffer))
        if bc_batch_size >= 8:
            bc_batch = random.sample(list(self.demo_buffer), bc_batch_size)
            bc_states, bc_actions, _, _, _, _ = zip(*bc_batch)

            bc_states_t = torch.stack([s[0] for s in bc_states])
            bc_frames_t = None
            if any(s[1] is not None for s in bc_states):
                dummy_frame = torch.zeros(VisionEncoder.CHANNELS, VisionEncoder.FRAME_SIZE,
                                          VisionEncoder.FRAME_SIZE, device=self.device)
                bc_frames_t = torch.stack([
                    s[1] if s[1] is not None else dummy_frame for s in bc_states
                ])
            bc_cursors_t = None
            if any(len(s) > 2 and s[2] is not None for s in bc_states):
                dummy_cursor = torch.zeros(CursorCropEncoder.CHANNELS, CursorCropEncoder.CROP_SIZE,
                                           CursorCropEncoder.CROP_SIZE, device=self.device)
                bc_cursors_t = torch.stack([
                    s[2] if len(s) > 2 and s[2] is not None else dummy_cursor for s in bc_states
                ])

            bc_hold_bits = []
            bc_mouse_idxs = []
            bc_target_idxs = []
            for code in bc_actions:
                hb, mi, ti = self._decode_action(code)
                bc_hold_bits.append(hb)
                bc_mouse_idxs.append(min(mi, self.n_mouse - 1))
                bc_target_idxs.append(min(ti, MOUSE_GRID_SIZE - 1))

            bc_hold_t = torch.stack(bc_hold_bits).to(self.device)
            bc_mouse_t = torch.LongTensor(bc_mouse_idxs).to(self.device)
            bc_target_t = torch.LongTensor(bc_target_idxs).to(self.device)

            bc_hold_log, bc_mouse_log, bc_target_log, _ = self.train_policy(
                bc_states_t, bc_frames_t, bc_cursors_t)

            # Supervised log-prob of demo actions
            bc_hp = torch.clamp(torch.sigmoid(bc_hold_log), 0.01, 0.99)
            bc_hold_lp = (bc_hold_t * torch.log(bc_hp) +
                          (1 - bc_hold_t) * torch.log(1 - bc_hp)).sum(dim=-1)
            bc_mouse_lp = Categorical(torch.softmax(bc_mouse_log, dim=-1)).log_prob(bc_mouse_t)
            bc_target_lp = Categorical(torch.softmax(bc_target_log, dim=-1)).log_prob(bc_target_t)

            bc_loss = -(bc_hold_lp + bc_mouse_lp + bc_target_lp).mean()

        loss = ppo_loss + bc_weight * bc_loss

        # Skip update if loss is NaN/Inf (network already corrupted)
        if not torch.isfinite(loss):
            logger.warning(f"Non-finite loss detected ({loss.item():.4f}), skipping update")
            self._nan_count = getattr(self, '_nan_count', 0) + 1
            if self._nan_count >= 5:
                logger.error("Too many non-finite losses, reinitializing network")
                self._reinit_network()
                self._nan_count = 0
            return 0.0

        self._nan_count = 0
        self.optimizer.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(self.train_policy.parameters(), 0.5)
        self.optimizer.step()

        # --- Hot-swap: copy trained weights into inference policy ---
        with self._swap_lock:
            self.policy.load_state_dict(self.train_policy.state_dict())

        # --- Update training stats ---
        loss_val = loss.item()
        self._last_loss = loss_val
        self._last_policy_loss = policy_loss.item()
        self._last_value_loss = value_loss.item()
        self._last_entropy = entropy.item()
        self._last_bc_loss = bc_loss.item()
        self._train_count += 1
        self._cumulative_loss += loss_val

        return loss_val

    def get_training_stats(self) -> dict:
        """Return current training statistics for logging."""
        lr = self.optimizer.param_groups[0]["lr"]
        avg_loss = (self._cumulative_loss / self._train_count) if self._train_count > 0 else 0.0
        return {
            "lr": lr,
            "loss": self._last_loss,
            "policy_loss": self._last_policy_loss,
            "value_loss": self._last_value_loss,
            "entropy": self._last_entropy,
            "bc_loss": getattr(self, '_last_bc_loss', 0.0),
            "avg_loss": avg_loss,
            "train_count": self._train_count,
            "epsilon": self._epsilon,
            "buffer_size": len(self.buffer),
            "demo_buffer_size": len(self.demo_buffer),
        }

    def _checkpoint_path(self) -> str:
        return os.path.join("data", self.profile_name, "tactical_agent.pt")

    def save_checkpoint(self):
        path = self._checkpoint_path()
        os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
        # Write to temp file first, then atomic rename to prevent corruption
        tmp_path = path + ".tmp"
        with self._swap_lock:
            torch.save({
                "policy": self.policy.state_dict(),
                "optimizer": self.optimizer.state_dict(),
                "n_hold": self.n_hold,
                "n_mouse": self.n_mouse,
                "hold_keys": self.hold_keys,
                "use_vision": True,
                "demo_buffer": list(self.demo_buffer),
            }, tmp_path)
        os.replace(tmp_path, path)
        logger.info(f"Checkpoint saved: {path}")

    def load_checkpoint(self):
        path = self._checkpoint_path()
        if not os.path.exists(path):
            return

        try:
            ckpt = torch.load(path, map_location=self.device, weights_only=False)
        except Exception as e:
            # Corrupted checkpoint — back it up and start fresh
            backup = path + ".corrupt"
            logger.error(f"Checkpoint corrupted, backing up to {backup}: {e}")
            try:
                os.replace(path, backup)
            except OSError:
                pass
            return

        saved_hold = ckpt.get("n_hold", 0)
        saved_mouse = ckpt.get("n_mouse", 0)
        saved_vision = ckpt.get("use_vision", False)

        if saved_hold != self.n_hold or saved_mouse != self.n_mouse:
            logger.warning(
                f"Checkpoint dims ({saved_hold}h/{saved_mouse}m) != "
                f"current ({self.n_hold}h/{self.n_mouse}m), starting fresh"
            )
        elif not saved_vision:
            # Old checkpoint without vision encoder — load compatible weights only
            logger.warning("Old checkpoint without vision encoder, loading partial weights")
            with self._swap_lock:
                self.policy.load_state_dict(ckpt["policy"], strict=False)
                self.train_policy.load_state_dict(ckpt["policy"], strict=False)
        else:
            try:
                with self._swap_lock:
                    self.policy.load_state_dict(ckpt["policy"])
                    self.train_policy.load_state_dict(ckpt["policy"])
                    self.optimizer.load_state_dict(ckpt["optimizer"])
                # Restore demo buffer if present
                if "demo_buffer" in ckpt:
                    self.demo_buffer = deque(ckpt["demo_buffer"], maxlen=8192)
                    logger.info(f"Restored {len(self.demo_buffer)} demo samples")
                logger.info(f"Checkpoint loaded: {path}")
            except RuntimeError as e:
                # Shape mismatch (e.g., grayscale→RGB upgrade) — reinit both
                logger.warning(f"Checkpoint incompatible, reinitializing: {e}")
                self._reinit_network()

    def _reinit_network(self):
        """Reinitialize network weights and optimizer after divergence."""
        logger.warning("Reinitializing policy network due to training divergence")
        with self._swap_lock:
            self.policy = CompositePolicy(
                self.state_dim, max(self.n_hold, 1), max(self.n_mouse, 2)
            ).to(self.device)
            self.train_policy = CompositePolicy(
                self.state_dim, max(self.n_hold, 1), max(self.n_mouse, 2)
            ).to(self.device)
            self.train_policy.load_state_dict(self.policy.state_dict())
        self.optimizer = optim.Adam(self.train_policy.parameters(), lr=self._learning_rate)
        self.buffer.clear()
        self._last_loss = 0.0
        self._cumulative_loss = 0.0
        self._train_count = 0

    def decay_epsilon(self, min_epsilon: float = 0.01, decay: float = 0.995):
        self._epsilon = max(min_epsilon, self._epsilon * decay)
