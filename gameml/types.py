"""Shared data types used across all processes."""

from dataclasses import dataclass, field
from typing import List, Optional, Dict, Any
from enum import Enum


@dataclass
class BoundingBox:
    x1: float
    y1: float
    x2: float
    y2: float
    confidence: float
    class_id: int
    class_name: str

    @property
    def center(self) -> tuple:
        return ((self.x1 + self.x2) / 2, (self.y1 + self.y2) / 2)

    @property
    def width(self) -> float:
        return self.x2 - self.x1

    @property
    def height(self) -> float:
        return self.y2 - self.y1


@dataclass
class DetectionResult:
    frame_id: int
    timestamp: float
    boxes: List[BoundingBox]
    frame_width: int
    frame_height: int
    annotated_frame: Optional[Any] = None  # numpy array, optional for GUI


@dataclass
class GameState:
    frame_id: int
    timestamp: float
    detections: List[BoundingBox]
    hp_ratio: float = 1.0
    inventory: Dict[str, int] = field(default_factory=dict)
    position: Optional[tuple] = None
    nearby_entities: List[str] = field(default_factory=list)
    raw_frame: Optional[Any] = None


@dataclass
class Action:
    action_type: str  # ActionType value
    params: Dict[str, Any] = field(default_factory=dict)
    priority: int = 0
    description: str = ""


@dataclass
class TaskNode:
    task_id: str
    name: str
    description: str
    parent_id: Optional[str] = None
    children: List[str] = field(default_factory=list)
    status: str = "pending"  # pending, active, completed, failed
    priority: int = 0
    metadata: Dict[str, Any] = field(default_factory=dict)


@dataclass
class GameProfile:
    name: str
    window_title: str
    process_name: str = ""  # e.g. 'Minecraft.exe' - used to auto-detect window
    yolo_model_path: str = "models/yolov8n.pt"
    wiki_url: str = ""  # deprecated, use wiki_urls
    wiki_urls: List[str] = field(default_factory=list)
    youtube_urls: List[str] = field(default_factory=list)
    knowledge_base_path: str = ""
    reward_config: Dict[str, float] = field(default_factory=dict)
    input_config: Dict[str, Any] = field(default_factory=dict)


@dataclass
class Reward:
    value: float
    components: Dict[str, float] = field(default_factory=dict)
    episode: int = 0
    step: int = 0
    timestamp: float = 0.0
