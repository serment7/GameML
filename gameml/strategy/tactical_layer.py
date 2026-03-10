"""RL-based tactical action selection with simultaneous key support.

Uses a multi-binary policy: each hold-key has an independent on/off output,
plus a categorical head for mouse/tap actions. This enables combinations
like "hold W + hold Shift + click" (move + sprint + shoot).
"""

import os
import logging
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


class CompositePolicy(nn.Module):
    """Multi-head actor-critic for simultaneous actions.

    Outputs:
    - hold_logits: per-key binary (hold or not), one per holdable key
    - mouse_logits: categorical (which mouse/tap action to do)
    - value: state value estimate
    """

    def __init__(self, state_dim: int, n_hold_keys: int, n_mouse_actions: int, hidden: int = 256):
        super().__init__()
        self.shared = nn.Sequential(
            nn.Linear(state_dim, hidden),
            nn.ReLU(),
            nn.Linear(hidden, hidden),
            nn.ReLU(),
        )
        # Binary output per holdable key (sigmoid → hold probability)
        self.hold_head = nn.Linear(hidden, n_hold_keys)
        # Categorical for mouse/tap actions
        self.mouse_head = nn.Linear(hidden, n_mouse_actions)
        # Value head
        self.critic = nn.Linear(hidden, 1)

    def forward(self, x):
        features = self.shared(x)
        hold_logits = self.hold_head(features)
        mouse_logits = self.mouse_head(features)
        value = self.critic(features)
        return hold_logits, mouse_logits, value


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

        # Key discovery system
        self.key_discovery = KeyDiscovery(profile_name)

        # Action tables (built from keymap)
        self.hold_keys: List[str] = []      # Keys that can be held (WASD, shift, etc.)
        self.mouse_actions: List[Action] = []  # Tap keys, clicks, wait, etc.
        self.n_hold = 0
        self.n_mouse = 0

        # Experience buffer
        self.buffer: deque = deque(maxlen=4096)

        self._build_action_tables()

        # Policy network
        self.policy = CompositePolicy(
            state_dim, max(self.n_hold, 1), max(self.n_mouse, 2)
        ).to(self.device)
        self.optimizer = optim.Adam(self.policy.parameters(), lr=learning_rate)

        self._epsilon = 0.3
        self._exploration_phase = True
        self._explore_interval = 10
        self._step_counter = 0

    def initialize_keymap(self, knowledge_context: str = ""):
        """Initialize key mappings from knowledge (call once at start)."""
        if knowledge_context:
            self.key_discovery.infer_from_knowledge(knowledge_context)
        else:
            self.key_discovery._apply_defaults()
            self.key_discovery.keymap.save(self.key_discovery._keymap_path)

        self._build_action_tables()
        logger.info(f"Action table: {self.n_hold} hold keys, {self.n_mouse} mouse/tap actions")

    def _build_action_tables(self):
        """Split keymap into hold-keys and mouse/tap actions."""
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

        # Always include base mouse actions and wait
        base = [
            Action(ActionType.CLICK, {"target": "random_detection"},
                   description="Click random object"),
            Action(ActionType.WAIT, {"duration": 0.05},
                   description="No extra action"),
        ]
        seen = {a.description for a in self.mouse_actions}
        for ba in base:
            if ba.description not in seen:
                self.mouse_actions.append(ba)

        self.n_hold = len(self.hold_keys)
        self.n_mouse = len(self.mouse_actions)

        # Rebuild policy if dimensions changed
        if (self.n_hold != old_hold or self.n_mouse != old_mouse) and self.n_hold > 0:
            self.policy = CompositePolicy(
                self.state_dim, self.n_hold, self.n_mouse
            ).to(self.device)
            self.optimizer = optim.Adam(self.policy.parameters(), lr=3e-4)
            self.buffer.clear()
            logger.info(f"Policy rebuilt: {self.n_hold} hold keys, {self.n_mouse} mouse actions")

    def select_action(self, state: GameState, task: Optional[TaskNode] = None) -> Tuple[Action, int]:
        """Select composite action: which keys to hold + which mouse action.

        Returns a COMPOSITE Action with hold_keys and mouse_action.
        """
        self._step_counter += 1

        # Exploration: periodically try unexplored keys
        if (self._exploration_phase and
                self._step_counter % self._explore_interval == 0):
            explore_action = self.key_discovery.get_exploration_action()
            if explore_action:
                return explore_action, -1
            else:
                self._exploration_phase = False
                self._epsilon = 0.1
                self._build_action_tables()
                logger.info("Key exploration complete")

        if self.n_hold == 0 and self.n_mouse == 0:
            return Action(ActionType.WAIT, {"duration": 0.05}, description="Wait"), -1

        state_tensor = self.state_to_tensor(state, task).unsqueeze(0)

        with torch.no_grad():
            hold_logits, mouse_logits, value = self.policy(state_tensor)

        # Sample hold keys (independent Bernoulli per key)
        if random.random() < self._epsilon:
            # Random exploration: randomly toggle keys
            hold_decisions = torch.randint(0, 2, (1, self.n_hold)).float()
            mouse_idx = random.randint(0, self.n_mouse - 1)
        else:
            hold_probs = torch.sigmoid(hold_logits)
            hold_decisions = torch.bernoulli(hold_probs)
            mouse_probs = torch.softmax(mouse_logits, dim=-1)
            mouse_idx = Categorical(mouse_probs).sample().item()

        # Convert hold decisions to key names
        active_hold_keys = set()
        for i, key in enumerate(self.hold_keys):
            if hold_decisions[0, i].item() > 0.5:
                active_hold_keys.add(key)

        # Get mouse action
        mouse_action_obj = self.mouse_actions[mouse_idx]

        # Build composite action
        composite = self._build_composite(active_hold_keys, mouse_action_obj, state)

        # Encode action index for training (pack hold bits + mouse idx)
        action_code = self._encode_action(hold_decisions[0], mouse_idx)

        return composite, action_code

    def _pick_click_target(self, state: GameState, target: str = "") -> tuple:
        """Pick a click coordinate in game-relative pixels.

        Priority: detection target > random detection > screen center.
        Screen center is derived from frame size, NOT hardcoded.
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

        # No detections: use frame center (not hardcoded 960x540)
        fw = getattr(state, '_frame_width', 0)
        fh = getattr(state, '_frame_height', 0)
        if fw > 0 and fh > 0:
            return fw // 2, fh // 2

        # Last resort: read from cursor position (stay put)
        cx, cy = self._get_cursor_pos()
        return int(cx), int(cy)

    def _build_composite(self, hold_keys: Set[str], mouse_action: Action, state: GameState) -> Action:
        """Build a COMPOSITE action from hold keys + mouse action."""
        params = {
            "hold_keys": list(hold_keys),
        }

        # Resolve mouse action details
        if mouse_action.action_type == ActionType.CLICK:
            params["mouse_action"] = "click"
            target = mouse_action.params.get("target", "")
            params["x"], params["y"] = self._pick_click_target(state, target)
        elif mouse_action.action_type == ActionType.RIGHT_CLICK:
            params["mouse_action"] = "right_click"
            target = mouse_action.params.get("target", "")
            params["x"], params["y"] = self._pick_click_target(state, target)
        elif mouse_action.action_type == ActionType.SCROLL:
            params["mouse_action"] = "scroll"
            params["amount"] = mouse_action.params.get("amount", 1)
        elif mouse_action.action_type == ActionType.KEYPRESS:
            # Tap key (not hold) — executed as a quick press
            params["mouse_action"] = "tap"
            params["tap_key"] = mouse_action.params.get("key", "")
        elif mouse_action.action_type == ActionType.WAIT:
            params["mouse_action"] = None
        else:
            params["mouse_action"] = None

        desc_parts = []
        if hold_keys:
            desc_parts.append(f"Hold({'+'.join(sorted(hold_keys))})")
        if mouse_action.description and mouse_action.action_type != ActionType.WAIT:
            desc_parts.append(mouse_action.description)
        description = " + ".join(desc_parts) if desc_parts else "Idle"

        return Action(
            action_type=ActionType.COMPOSITE,
            params=params,
            description=description,
        )

    def _encode_action(self, hold_bits: torch.Tensor, mouse_idx: int) -> int:
        """Encode action as a single integer for buffer storage."""
        # Pack: mouse_idx * 2^n_hold + hold_bits_as_int
        hold_int = 0
        for i in range(len(hold_bits)):
            if hold_bits[i].item() > 0.5:
                hold_int |= (1 << i)
        return mouse_idx * (1 << self.n_hold) + hold_int

    def _decode_action(self, code: int) -> Tuple[torch.Tensor, int]:
        """Decode action code back to hold_bits and mouse_idx."""
        divisor = 1 << self.n_hold
        mouse_idx = code // divisor
        hold_int = code % divisor
        hold_bits = torch.zeros(self.n_hold)
        for i in range(self.n_hold):
            if hold_int & (1 << i):
                hold_bits[i] = 1.0
        return hold_bits, mouse_idx

    @staticmethod
    def _get_cursor_pos() -> Tuple[float, float]:
        """Get current mouse cursor position (screen coordinates)."""
        import ctypes
        class POINT(ctypes.Structure):
            _fields_ = [("x", ctypes.c_long), ("y", ctypes.c_long)]
        pt = POINT()
        ctypes.windll.user32.GetCursorPos(ctypes.byref(pt))
        return pt.x, pt.y

    def state_to_tensor(self, state: GameState, task: Optional[TaskNode] = None) -> torch.Tensor:
        """Convert game state to a fixed-size feature vector."""
        features = np.zeros(self.state_dim, dtype=np.float32)

        features[0] = state.hp_ratio
        features[1] = min(len(state.detections) / 20.0, 1.0)

        if state.position:
            features[2] = state.position[0] / 1920.0
            features[3] = state.position[1] / 1080.0

        # Mouse cursor position
        cx, cy = self._get_cursor_pos()
        screen_w = 1920.0
        screen_h = 1080.0
        try:
            import ctypes
            screen_w = float(ctypes.windll.user32.GetSystemMetrics(0))
            screen_h = float(ctypes.windll.user32.GetSystemMetrics(1))
        except Exception:
            pass
        features[4] = cx / screen_w
        features[5] = cy / screen_h

        for i, det in enumerate(state.detections[:20]):
            base = 6 + i * 6
            if base + 5 < self.state_dim:
                features[base] = det.x1 / 1920.0
                features[base + 1] = det.y1 / 1080.0
                features[base + 2] = det.x2 / 1920.0
                features[base + 3] = det.y2 / 1080.0
                features[base + 4] = det.confidence
                features[base + 5] = det.class_id / 100.0

        return torch.FloatTensor(features).to(self.device)

    def store_transition(self, state_tensor: torch.Tensor, action_code: int,
                         reward: float, next_state_tensor: torch.Tensor, done: bool):
        if action_code < 0:
            return  # Skip exploration actions
        self.buffer.append((state_tensor, action_code, reward, next_state_tensor, done))

    def train_step(self, batch_size: int = 64) -> float:
        if len(self.buffer) < batch_size:
            return 0.0

        batch = random.sample(list(self.buffer), batch_size)
        states, action_codes, rewards, next_states, dones = zip(*batch)

        states_t = torch.stack(states)
        rewards_t = torch.FloatTensor(rewards).to(self.device)
        next_states_t = torch.stack(next_states)
        dones_t = torch.FloatTensor(dones).to(self.device)

        # Decode action codes
        hold_bits_list = []
        mouse_idx_list = []
        for code in action_codes:
            hb, mi = self._decode_action(code)
            hold_bits_list.append(hb)
            mouse_idx_list.append(min(mi, self.n_mouse - 1))

        hold_bits_t = torch.stack(hold_bits_list).to(self.device)
        mouse_idx_t = torch.LongTensor(mouse_idx_list).to(self.device)

        # Forward pass
        hold_logits, mouse_logits, values = self.policy(states_t)

        # Hold key loss (binary cross-entropy per key)
        hold_probs = torch.sigmoid(hold_logits)
        hold_log_probs = (
            hold_bits_t * torch.log(hold_probs + 1e-8) +
            (1 - hold_bits_t) * torch.log(1 - hold_probs + 1e-8)
        ).sum(dim=-1)

        # Mouse action loss (categorical)
        mouse_probs = torch.softmax(mouse_logits, dim=-1)
        mouse_dist = Categorical(mouse_probs)
        mouse_log_probs = mouse_dist.log_prob(mouse_idx_t)

        # Combined log prob
        log_probs = hold_log_probs + mouse_log_probs

        # Compute advantages
        with torch.no_grad():
            _, _, next_values = self.policy(next_states_t)
            targets = rewards_t + self.gamma * next_values.squeeze() * (1 - dones_t)
            advantages = targets - values.squeeze()

        # PPO clipped loss
        ratio = torch.exp(log_probs - log_probs.detach())
        clipped = torch.clamp(ratio, 1 - self.epsilon_clip, 1 + self.epsilon_clip)
        policy_loss = -torch.min(ratio * advantages, clipped * advantages).mean()
        value_loss = nn.functional.mse_loss(values.squeeze(), targets)

        # Entropy bonus (encourage exploration)
        hold_entropy = -(hold_probs * torch.log(hold_probs + 1e-8) +
                         (1 - hold_probs) * torch.log(1 - hold_probs + 1e-8)).sum(dim=-1).mean()
        mouse_entropy = mouse_dist.entropy().mean()
        entropy = hold_entropy + mouse_entropy

        loss = policy_loss + 0.5 * value_loss - 0.01 * entropy

        self.optimizer.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(self.policy.parameters(), 0.5)
        self.optimizer.step()

        return loss.item()

    def _checkpoint_path(self) -> str:
        return os.path.join("data", self.profile_name, "tactical_agent.pt")

    def save_checkpoint(self):
        path = self._checkpoint_path()
        os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
        torch.save({
            "policy": self.policy.state_dict(),
            "optimizer": self.optimizer.state_dict(),
            "n_hold": self.n_hold,
            "n_mouse": self.n_mouse,
            "hold_keys": self.hold_keys,
        }, path)
        logger.info(f"Checkpoint saved: {path}")

    def load_checkpoint(self):
        path = self._checkpoint_path()
        if os.path.exists(path):
            ckpt = torch.load(path, map_location=self.device, weights_only=False)
            saved_hold = ckpt.get("n_hold", 0)
            saved_mouse = ckpt.get("n_mouse", 0)
            if saved_hold == self.n_hold and saved_mouse == self.n_mouse:
                self.policy.load_state_dict(ckpt["policy"])
                self.optimizer.load_state_dict(ckpt["optimizer"])
                logger.info(f"Checkpoint loaded: {path}")
            else:
                logger.warning(
                    f"Checkpoint dims ({saved_hold}h/{saved_mouse}m) != "
                    f"current ({self.n_hold}h/{self.n_mouse}m), starting fresh"
                )

    def decay_epsilon(self, min_epsilon: float = 0.01, decay: float = 0.995):
        self._epsilon = max(min_epsilon, self._epsilon * decay)
