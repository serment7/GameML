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
    thumbnail: Optional[Any] = None        # downscaled RGB frame for RL vision encoder
    cursor_crop: Optional[Any] = None      # 96x96 RGB crop around cursor for object-level RL
    toolbar_crop: Optional[Any] = None     # small RGB crop of bottom toolbar for inventory monitoring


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
    cursor_crop: Optional[Any] = None  # 96x96 RGB crop around cursor
    toolbar_crop: Optional[Any] = None  # toolbar pixel snapshot for inventory monitoring

    # Factorio-specific: populated by GameStateBuilder for building/automation games
    factory: Optional["FactoryState"] = None


@dataclass
class FactoryState:
    """Factorio-specific state extracted from YOLO detections."""
    # Entity counts by category
    production_buildings: Dict[str, int] = field(default_factory=dict)  # assembler, furnace, chem_plant, ...
    logistics_entities: Dict[str, int] = field(default_factory=dict)    # belt, inserter, splitter, pipe, ...
    power_entities: Dict[str, int] = field(default_factory=dict)        # steam_engine, solar, accumulator, ...
    defense_entities: Dict[str, int] = field(default_factory=dict)      # turret, wall, radar, ...
    mining_entities: Dict[str, int] = field(default_factory=dict)       # mining_drill, pumpjack, ...
    research_entities: Dict[str, int] = field(default_factory=dict)     # lab, science_pack, ...
    resource_patches: Dict[str, int] = field(default_factory=dict)      # iron_ore, copper_ore, coal, stone, oil, ...
    enemies: Dict[str, int] = field(default_factory=dict)               # biter, spitter, worm, nest, ...

    # Aggregate metrics
    total_buildings: int = 0
    unique_building_types: int = 0
    factory_spread: float = 0.0  # bounding area of all buildings (spatial extent)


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
