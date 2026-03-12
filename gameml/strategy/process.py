"""Strategy/RL process: LLM planning + tactical action selection.

RL training runs in a background thread so the action loop never blocks.
"""

import multiprocessing as mp
import threading
import time
import logging
import traceback
from typing import Optional

from gameml.ipc import SharedBus
from gameml.types import DetectionResult, Action, Reward
from gameml.strategy.game_state import GameStateBuilder
from gameml.strategy.strategic_layer import StrategicPlanner
from gameml.strategy.tactical_layer import TacticalAgent, MOUSE_GRID_W, MOUSE_GRID_H
from gameml.strategy.reward import RewardCalculator
from gameml.strategy.memory import LongTermMemory
from gameml.strategy.experience import ExperienceAccumulator
from gameml.knowledge.rag import RAGEngine
from gameml.input.demo_capture import DemoCapture
from gameml.utils.logging import setup_process_logging

logger = logging.getLogger(__name__)


class StrategyProcess(mp.Process):
    """Main strategy loop integrating LLM planning, RL action, and memory."""

    def __init__(
        self,
        shared_bus: SharedBus,
        profile_name: str = "default",
        llm_interval: float = 5.0,
        learning_rate: float = 3e-4,
        gamma: float = 0.99,
        batch_size: int = 64,
        reward_config: Optional[dict] = None,
    ):
        super().__init__(daemon=True)
        self.bus = shared_bus
        self.profile_name = profile_name
        self.llm_interval = llm_interval
        self.learning_rate = learning_rate
        self.gamma = gamma
        self.batch_size = batch_size
        self.reward_config = reward_config

    def run(self):
        setup_process_logging("strategy", self.bus.gui_log_queue)
        logger.info("Strategy process started")

        try:
            self._run_inner()
        except Exception as e:
            logger.error(f"Strategy process crashed: {e}\n{traceback.format_exc()}")
        finally:
            logger.info("Strategy process exiting")

    def _run_inner(self):
        # Initialize components
        self.bus.update_heartbeat("strategy")

        state_builder = GameStateBuilder()
        logger.info("GameStateBuilder initialized")
        self.bus.update_heartbeat("strategy")

        rag = RAGEngine(self.profile_name)
        rag.load()
        logger.info("RAG engine loaded")
        self.bus.update_heartbeat("strategy")

        planner = StrategicPlanner(
            rag_engine=rag,
            call_interval=self.llm_interval,
        )
        logger.info("Strategic planner initialized")
        self.bus.update_heartbeat("strategy")

        agent = TacticalAgent(
            profile_name=self.profile_name,
            learning_rate=self.learning_rate,
            gamma=self.gamma,
        )
        logger.info("Tactical agent initialized")
        self.bus.update_heartbeat("strategy")

        # Initialize key mappings from knowledge base
        knowledge_ctx = rag.get_context_string("game controls keybindings keys")
        agent.initialize_keymap(knowledge_ctx)
        agent.load_checkpoint()
        logger.info("Keymap and checkpoint loaded")
        self.bus.update_heartbeat("strategy")

        reward_calc = RewardCalculator(self.reward_config)
        memory = LongTermMemory(f"data/{self.profile_name}/memory.db")
        experience = ExperienceAccumulator()

        # Demo mode: capture human input instead of RL action
        demo_capture = DemoCapture(
            hold_keys=agent.hold_keys,
            n_mouse=agent.n_mouse,
            grid_w=MOUSE_GRID_W,
            grid_h=MOUSE_GRID_H,
        )

        prev_state = None
        prev_action = None
        prev_state_tensors = None
        prev_action_idx = None
        prev_log_prob = 0.0
        step_count = 0
        demo_steps = 0

        # Lock for async RL training (non-blocking)
        train_lock = threading.Lock()

        logger.info("Strategy loop running")

        while not self.bus.emergency:
            # Always update heartbeat at top of loop
            self.bus.update_heartbeat("strategy")

            # Check pause
            if self.bus.pause_event.is_set():
                time.sleep(0.1)
                continue

            # Get detection from vision
            try:
                detection: DetectionResult = self.bus.vision_queue.get(timeout=0.5)
            except Exception:
                continue

            # Build game state
            state = state_builder.build(detection)

            # Record experience from previous action
            if prev_state is not None and prev_action is not None:
                experience.record_step(prev_action, prev_state, state)

                # Detect new game/episode start
                if experience.detect_new_game(prev_state, state):
                    experience.reset_episode()
                    reward_calc.new_episode()
                    logger.info("New game detected - episode reset")

            # Strategic planning with accumulated experience context
            state_desc = state_builder.get_state_description(state)
            experience_ctx = experience.get_llm_context()

            # Get memory context
            memory_items = []
            if state.position:
                nearby = memory.recall_nearby(state.position[0], state.position[1])
                memory_items = [f"{m['label']} at ({m['x']:.0f},{m['y']:.0f})" for m in nearby]
            memory_ctx = ", ".join(memory_items) if memory_items else ""

            self.bus.update_heartbeat("strategy")
            plan = planner.plan(state_desc, experience_ctx, memory_ctx)
            self.bus.update_heartbeat("strategy")
            current_task = planner.current_task

            # Tactical action selection (RL or demo mode)
            is_demo = self.bus.demo_mode
            if is_demo:
                # Human is playing — capture their input
                action, hold_set, mouse_idx, target_idx = demo_capture.capture(state)
                action_idx, log_prob = agent.compute_log_prob(
                    state, hold_set, mouse_idx, target_idx, current_task)
                demo_steps += 1
            else:
                action, action_idx, log_prob = agent.select_action(state, current_task)

            # Check task completion heuristics
            task_completed = False
            if current_task and prev_state is not None:
                task_completed = self._check_task_completion(
                    current_task, prev_state, state
                )
                if task_completed:
                    current_task.status = "completed"
                    logger.info(f"Task completed: {current_task.name}")

            # Detect death
            is_dead = state.hp_ratio <= 0
            if is_dead and prev_state and prev_state.hp_ratio > 0:
                experience.record_death(state)
                reward_calc.new_episode()
                logger.info("Death detected - new episode")

            # Calculate reward and store transition
            if prev_state is not None:
                reward = reward_calc.calculate(prev_state, state, task_completed,
                                               action=prev_action)

                state_tensors = agent.state_to_tensor(state, current_task)
                agent.store_transition(
                    prev_state_tensors, prev_action_idx, prev_log_prob,
                    reward.value, state_tensors, is_dead, is_demo=is_demo
                )

                # Send reward to GUI
                try:
                    self.bus.gui_reward_queue.put_nowait(reward)
                except Exception:
                    pass

            # Send action to execution (skip in demo mode — human is controlling)
            if not is_demo:
                try:
                    self.bus.action_queue.put_nowait(action)
                except Exception:
                    pass

            # Update memory
            if state.position:
                for entity in state.nearby_entities:
                    memory.remember_location(
                        state.position[0], state.position[1], entity
                    )

            # Save state for next iteration
            prev_state = state
            prev_action = action
            prev_state_tensors = agent.state_to_tensor(state, current_task)
            prev_action_idx = action_idx
            prev_log_prob = log_prob
            step_count += 1

            # --- Async RL training (non-blocking) ---
            if step_count % 10 == 0:
                self._maybe_train_async(agent, train_lock)

            # Periodic logging and checkpoint
            if step_count % 500 == 0:
                stats = experience.get_stats()
                ts = agent.get_training_stats()
                logger.info(
                    f"Step {step_count} | "
                    f"LR: {ts['lr']:.6f} | "
                    f"Loss: {ts['loss']:.4f} (P:{ts['policy_loss']:.4f} V:{ts['value_loss']:.4f}) | "
                    f"Entropy: {ts['entropy']:.3f} | "
                    f"AvgLoss: {ts['avg_loss']:.4f} | "
                    f"Trains: {ts['train_count']} | "
                    f"Eps: {ts['epsilon']:.3f} | "
                    f"Buf: {ts['buffer_size']} | "
                    f"Demo: {ts.get('demo_buffer_size', 0)} | "
                    f"BC: {ts.get('bc_loss', 0):.4f} | "
                    f"Deaths: {stats['total_deaths']} | "
                    f"Objects: {stats['unique_objects']} | "
                    f"Areas: {stats['areas_explored']}"
                    f"{f' | DEMO({demo_steps})' if demo_steps > 0 else ''}"
                )

            if step_count % 1000 == 0:
                agent.save_checkpoint()
                agent.decay_epsilon()

        # Cleanup
        agent.save_checkpoint()
        memory.close()
        logger.info("Strategy process stopped")

    def _maybe_train_async(self, agent: TacticalAgent, lock: threading.Lock):
        """Launch RL training in a background thread if not already running.

        The action loop never waits — if a training step is still running
        from the previous call, this simply skips.
        """
        if not lock.acquire(blocking=False):
            return  # previous train_step still running, skip

        def _train():
            try:
                agent.train_step(self.batch_size)
            except Exception as e:
                logger.error(f"Async train error: {e}")
            finally:
                lock.release()

        threading.Thread(target=_train, daemon=True).start()

    @staticmethod
    def _check_task_completion(task, prev_state, curr_state) -> bool:
        """Heuristic check if the current task is completed.

        Checks inventory changes, entity disappearance, HP recovery, etc.
        """
        name = task.name.lower()

        # Resource gathering: check if inventory increased
        if any(kw in name for kw in ["gather", "collect", "mine", "chop", "harvest"]):
            if curr_state.inventory != prev_state.inventory:
                for k, v in curr_state.inventory.items():
                    if v > prev_state.inventory.get(k, 0):
                        return True

        # Crafting: check if a new item appeared
        if any(kw in name for kw in ["craft", "build", "make", "smelt"]):
            new_items = set(curr_state.inventory.keys()) - set(prev_state.inventory.keys())
            if new_items:
                return True

        # Combat: check if target entity disappeared
        if any(kw in name for kw in ["kill", "fight", "defeat", "attack"]):
            prev_entities = set(prev_state.nearby_entities)
            curr_entities = set(curr_state.nearby_entities)
            if prev_entities - curr_entities:
                return True

        # Navigation: check if position changed significantly
        if any(kw in name for kw in ["go to", "move to", "navigate", "find"]):
            if curr_state.position and prev_state.position:
                dx = curr_state.position[0] - prev_state.position[0]
                dy = curr_state.position[1] - prev_state.position[1]
                if (dx * dx + dy * dy) > 10000:  # moved >100 pixels
                    return True

        return False
