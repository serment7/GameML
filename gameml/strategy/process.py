"""Strategy/RL process: LLM planning + tactical action selection."""

import multiprocessing as mp
import time
import logging
import traceback
from typing import Optional

from gameml.ipc import SharedBus
from gameml.types import DetectionResult, Action, Reward
from gameml.strategy.game_state import GameStateBuilder
from gameml.strategy.strategic_layer import StrategicPlanner
from gameml.strategy.tactical_layer import TacticalAgent
from gameml.strategy.reward import RewardCalculator
from gameml.strategy.memory import LongTermMemory
from gameml.strategy.experience import ExperienceAccumulator
from gameml.knowledge.rag import RAGEngine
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

        prev_state = None
        prev_action = None
        prev_state_tensor = None
        prev_action_idx = None
        step_count = 0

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

            # Tactical action selection
            action, action_idx = agent.select_action(state, current_task)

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

            # Calculate reward and train
            if prev_state is not None:
                reward = reward_calc.calculate(prev_state, state, task_completed)

                # Store transition and train
                state_tensor = agent.state_to_tensor(state, current_task)
                agent.store_transition(
                    prev_state_tensor, prev_action_idx,
                    reward.value, state_tensor, is_dead
                )

                if step_count % 10 == 0:
                    loss = agent.train_step(self.batch_size)

                # Send reward to GUI
                try:
                    self.bus.gui_reward_queue.put_nowait(reward)
                except Exception:
                    pass

            # Send action to execution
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
            prev_state_tensor = agent.state_to_tensor(state, current_task)
            prev_action_idx = action_idx
            step_count += 1

            # Periodic logging and checkpoint
            if step_count % 500 == 0:
                stats = experience.get_stats()
                logger.info(f"Step {step_count} | Deaths: {stats['total_deaths']} | "
                             f"Objects: {stats['unique_objects']} | "
                             f"Areas: {stats['areas_explored']} | "
                             f"Discoveries: {stats['discoveries']}")

            if step_count % 1000 == 0:
                agent.save_checkpoint()
                agent.decay_epsilon()

        # Cleanup
        agent.save_checkpoint()
        memory.close()
        logger.info("Strategy process stopped")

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
