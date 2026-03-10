"""Reward and training metrics visualization tab."""

from PySide6.QtWidgets import QWidget, QVBoxLayout
from PySide6.QtCore import QTimer

from matplotlib.backends.backend_qtagg import FigureCanvasQTAgg
from matplotlib.figure import Figure

from gameml.ipc import SharedBus
from gameml.types import Reward


class RewardTab(QWidget):
    """Plots reward curves and training metrics."""

    def __init__(self, shared_bus: SharedBus, parent=None):
        super().__init__(parent)
        self.bus = shared_bus

        self._rewards = []
        self._cumulative = []
        self._cum_total = 0.0

        self._setup_ui()

        self._timer = QTimer(self)
        self._timer.timeout.connect(self._update_plot)
        self._timer.start(1000)  # Update every second

    def _setup_ui(self):
        layout = QVBoxLayout(self)

        self.figure = Figure(figsize=(8, 5), facecolor="#2b2b2b")
        self.canvas = FigureCanvasQTAgg(self.figure)
        layout.addWidget(self.canvas)

        self.ax_reward = self.figure.add_subplot(211)
        self.ax_cumulative = self.figure.add_subplot(212)

        self._style_axes()

    def _style_axes(self):
        for ax in [self.ax_reward, self.ax_cumulative]:
            ax.set_facecolor("#1a1a1a")
            ax.tick_params(colors="white")
            ax.spines["bottom"].set_color("white")
            ax.spines["left"].set_color("white")

        self.ax_reward.set_title("Step Reward", color="white", fontsize=10)
        self.ax_cumulative.set_title("Cumulative Reward", color="white", fontsize=10)
        self.figure.tight_layout()

    def _update_plot(self):
        """Pull reward data and update plots."""
        new_data = False
        while not self.bus.gui_reward_queue.empty():
            try:
                reward: Reward = self.bus.gui_reward_queue.get_nowait()
                self._rewards.append(reward.value)
                self._cum_total += reward.value
                self._cumulative.append(self._cum_total)
                new_data = True
            except Exception:
                break

        if not new_data:
            return

        # Keep last 1000 points for display
        display_rewards = self._rewards[-1000:]
        display_cum = self._cumulative[-1000:]

        self.ax_reward.clear()
        self.ax_cumulative.clear()

        self.ax_reward.plot(display_rewards, color="#00ff88", linewidth=0.8)
        self.ax_cumulative.plot(display_cum, color="#00aaff", linewidth=0.8)

        self._style_axes()
        self.canvas.draw()
