"""Human-like timing utilities for input simulation."""

import random
import math
import numpy as np
from typing import Tuple


class HumanTiming:
    """Generate human-like delays and jitter for input simulation."""

    def __init__(
        self,
        min_action_delay_ms: float = 50,
        max_action_delay_ms: float = 200,
        jitter_sigma_px: float = 3.0,
        key_hold_min_ms: float = 40,
        key_hold_max_ms: float = 120,
    ):
        self.min_action_delay = min_action_delay_ms / 1000.0
        self.max_action_delay = max_action_delay_ms / 1000.0
        self.jitter_sigma = jitter_sigma_px
        self.key_hold_min = key_hold_min_ms / 1000.0
        self.key_hold_max = key_hold_max_ms / 1000.0

    def action_delay(self) -> float:
        """Random delay between actions (seconds)."""
        mean = (self.min_action_delay + self.max_action_delay) / 2
        std = (self.max_action_delay - self.min_action_delay) / 4
        delay = random.gauss(mean, std)
        return max(self.min_action_delay, min(self.max_action_delay, delay))

    def reaction_delay(self) -> float:
        """Simulated human reaction time (200-400ms)."""
        return random.gauss(0.3, 0.05)

    def key_hold_duration(self) -> float:
        """Random key hold duration (seconds)."""
        return random.uniform(self.key_hold_min, self.key_hold_max)

    def movement_jitter(self) -> Tuple[int, int]:
        """Random pixel offset for mouse position."""
        dx = int(random.gauss(0, self.jitter_sigma))
        dy = int(random.gauss(0, self.jitter_sigma))
        return (dx, dy)

    @staticmethod
    def bezier_curve(
        start: Tuple[int, int],
        end: Tuple[int, int],
        steps: int = 20,
    ) -> list:
        """Generate a human-like Bezier curve path between two points."""
        sx, sy = start
        ex, ey = end

        # Random control points for natural curve
        dist = math.hypot(ex - sx, ey - sy)
        offset = dist * 0.3

        cx1 = sx + random.gauss(0, offset)
        cy1 = sy + random.gauss(0, offset)
        cx2 = ex + random.gauss(0, offset)
        cy2 = ey + random.gauss(0, offset)

        points = []
        for i in range(steps + 1):
            t = i / steps
            t2 = t * t
            t3 = t2 * t
            mt = 1 - t
            mt2 = mt * mt
            mt3 = mt2 * mt

            x = mt3 * sx + 3 * mt2 * t * cx1 + 3 * mt * t2 * cx2 + t3 * ex
            y = mt3 * sy + 3 * mt2 * t * cy1 + 3 * mt * t2 * cy2 + t3 * ey

            points.append((int(x), int(y)))

        return points
