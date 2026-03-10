"""LLM-based strategic planning layer via local claude CLI."""

import json
import time
import logging
import threading
from typing import List, Optional, Dict, Any

from gameml.types import TaskNode, GameState
from gameml.knowledge.rag import RAGEngine
from gameml.utils.llm import call_llm

logger = logging.getLogger(__name__)

SYSTEM_PROMPT = """You are an AI game agent strategic planner. Your role is to:
1. Analyze the current game state and available knowledge
2. Decompose the ultimate goal ("reach the ending") into actionable subtasks
3. Prioritize tasks based on current resources and game state
4. Adapt the plan when tasks fail or new information is discovered

Output your plan as a JSON object with this structure:
{
  "current_goal": "brief description of immediate goal",
  "reasoning": "why this goal was chosen",
  "tasks": [
    {
      "task_id": "unique_id",
      "name": "short name",
      "description": "what to do",
      "priority": 1-10,
      "prerequisites": ["other_task_ids"],
      "estimated_actions": ["action descriptions"]
    }
  ]
}
"""


class StrategicPlanner:
    """Uses LLM to decompose high-level goals into subtasks.

    LLM calls run in a background thread so the main loop is never blocked.
    """

    def __init__(
        self,
        rag_engine: Optional[RAGEngine] = None,
        call_interval: float = 30.0,
    ):
        self.rag = rag_engine
        self.call_interval = call_interval

        self._last_call_time = 0.0
        self._current_plan: List[TaskNode] = self._fallback_plan()
        self._consecutive_failures = 0
        self._lock = threading.Lock()
        self._llm_thread: Optional[threading.Thread] = None
        self._llm_busy = False

    def plan(
        self,
        state_description: str,
        temporal_context: str = "",
        memory_context: str = "",
        failed_task: Optional[str] = None,
    ) -> List[TaskNode]:
        """Return the current plan immediately. Kick off LLM update in background if needed.

        This method NEVER blocks — it returns the existing plan right away.
        """
        now = time.time()

        # Check if we should start a new LLM call
        should_call = (
            now - self._last_call_time >= self.call_interval
            and not self._llm_busy
        )

        if should_call or failed_task:
            self._last_call_time = now
            self._llm_busy = True

            # Launch LLM call in background thread
            self._llm_thread = threading.Thread(
                target=self._background_plan,
                args=(state_description, temporal_context, memory_context, failed_task),
                daemon=True,
            )
            self._llm_thread.start()

        with self._lock:
            return list(self._current_plan)

    def _background_plan(
        self,
        state_description: str,
        temporal_context: str,
        memory_context: str,
        failed_task: Optional[str],
    ):
        """Run LLM call in background thread, update plan when done."""
        try:
            # Build knowledge context via RAG
            knowledge = ""
            if self.rag:
                knowledge = self.rag.get_context_string(state_description)

            user_prompt = f"""Current Game State:
{state_description}

{temporal_context}

{knowledge}

{f'Previous Memory Context: {memory_context}' if memory_context else ''}

{f'FAILED TASK: {failed_task} - Please replan around this failure.' if failed_task else ''}

Analyze the situation and provide the next set of actionable tasks to progress toward the game ending.
"""

            response_text = call_llm(
                prompt=user_prompt,
                system_prompt=SYSTEM_PROMPT,
                max_tokens=2000,
                output_format="json",
            )
            tasks = self._parse_response(response_text)

            with self._lock:
                self._current_plan = tasks
                self._consecutive_failures = 0

            logger.info(f"Strategic plan updated: {len(tasks)} tasks")

        except Exception as e:
            self._consecutive_failures += 1
            logger.error(f"Strategic planning failed ({self._consecutive_failures}x): {e}")

            with self._lock:
                if not self._current_plan:
                    self._current_plan = self._fallback_plan()
                    logger.info("Using fallback exploration plan")

        finally:
            self._llm_busy = False

    def _parse_response(self, text: str) -> List[TaskNode]:
        """Parse LLM response JSON into TaskNode list."""
        try:
            data = json.loads(text)
        except json.JSONDecodeError:
            # Try to extract JSON from text
            start = text.find("{")
            end = text.rfind("}") + 1
            if start >= 0 and end > start:
                data = json.loads(text[start:end])
            else:
                logger.warning("Could not parse LLM response as JSON")
                with self._lock:
                    return list(self._current_plan)

        tasks = []
        for t in data.get("tasks", []):
            node = TaskNode(
                task_id=t.get("task_id", f"task_{len(tasks)}"),
                name=t.get("name", "Unknown"),
                description=t.get("description", ""),
                priority=t.get("priority", 5),
                metadata={
                    "prerequisites": t.get("prerequisites", []),
                    "estimated_actions": t.get("estimated_actions", []),
                    "reasoning": data.get("reasoning", ""),
                },
            )
            tasks.append(node)

        return tasks

    def replan(self, failure_reason: str) -> List[TaskNode]:
        """Trigger replanning due to task failure."""
        logger.warning(f"Replanning due to failure: {failure_reason}")
        self._last_call_time = 0  # Force immediate replan
        return self.plan(
            state_description="Replanning needed",
            failed_task=failure_reason,
        )

    @property
    def current_task(self) -> Optional[TaskNode]:
        """Get the highest-priority pending task."""
        with self._lock:
            pending = [t for t in self._current_plan if t.status == "pending"]
        if pending:
            return max(pending, key=lambda t: t.priority)
        return None

    @staticmethod
    def _fallback_plan() -> List[TaskNode]:
        """Default exploration plan when LLM is unavailable."""
        return [
            TaskNode(
                task_id="fallback_explore",
                name="Explore surroundings",
                description="Move around and interact with nearby objects to gather information",
                priority=5,
            ),
            TaskNode(
                task_id="fallback_gather",
                name="Gather resources",
                description="Collect any visible items or resources",
                priority=4,
            ),
            TaskNode(
                task_id="fallback_survive",
                name="Stay alive",
                description="Avoid enemies, maintain HP, find safe position",
                priority=8,
            ),
        ]
