"""Class consolidation for YOLO datasets.

The VLM pseudo-labeler generates hundreds of class variants for the same
concept (e.g. "ore_patch", "resource_patch", "copper_ore", "iron_ore_patch"
are all resource patches). This module consolidates them into a small set
of core classes that YOLO can actually learn with limited data.

Each game profile can define its own consolidation map.
"""

import os
import json
import logging
from typing import Dict, List, Optional

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Factorio consolidation: ~20 core classes from 700+ VLM variants
# Keys are substrings matched against lowercased VLM class names.
# Order matters: first match wins. More specific patterns go first.
# ---------------------------------------------------------------------------
FACTORIO_CONSOLIDATION = {
    # --- Game World Objects ---
    "ore": "ore_patch",       # iron_ore, copper_ore, ore_patch, resource_patch, ore_deposit, ...
    "resource_patch": "ore_patch",
    "resource_deposit": "ore_patch",
    "coal_patch": "ore_patch",
    "stone_patch": "ore_patch",

    "player": "player",       # player, player_character, character, player_avatar, ...
    "character": "player",

    "biter": "enemy",         # biter, biter_nest, biter_spawner, ...
    "spitter": "enemy",
    "worm": "enemy",
    "enemy": "enemy",
    "nest": "enemy",
    "spawner": "enemy",

    "tree": "tree",           # tree, trees, tree_cluster, forest, ...
    "forest": "tree",
    "vegetation": "tree",

    "rock": "rock",           # rock, rocks, rock_cluster, rock_formation, ...
    "cliff": "rock",

    "water": "water",         # water, lake, river, water_body, ...
    "lake": "water",
    "river": "water",

    # --- Buildings & Machines ---
    "assembl": "assembler",   # assembling_machine, assembling_machine_gui, ...
    "furnace": "furnace",     # stone_furnace, electric_furnace, smelter, ...
    "smelter": "furnace",
    "mining_drill": "miner",  # mining_drill, electric_mining_drill, ...
    "drill": "miner",
    "inserter": "inserter",
    "belt": "belt",           # belt, conveyor_belt, transport_belt, ...
    "conveyor": "belt",
    "splitter": "belt",
    "underground": "belt",
    "pipe": "pipe",
    "pump": "pipe",
    "lab": "lab",
    "science": "lab",
    "beacon": "lab",
    "turret": "turret",
    "wall": "wall",
    "gate": "wall",
    "radar": "radar",
    "roboport": "roboport",
    "robot": "roboport",
    "power_pole": "power",
    "electric_pole": "power",
    "substation": "power",
    "solar": "power",
    "accumulator": "power",
    "boiler": "power",
    "steam_engine": "power",
    "nuclear": "power",
    "train": "rail",
    "rail": "rail",
    "locomotive": "rail",
    "station": "rail",
    "wagon": "rail",
    "chest": "chest",
    "tank": "tank",           # storage_tank, fluid_tank
    "refinery": "refinery",
    "chemical": "refinery",
    "lamp": "lamp",

    # --- UI Elements ---
    "minimap": "minimap",
    "toolbar": "toolbar",
    "hotbar": "toolbar",
    "quickbar": "toolbar",
    "inventory": "inventory",
    "crafting": "inventory",
    "recipe": "inventory",
    "research": "research_ui",
    "technology": "research_ui",
    "tooltip": "tooltip",
    "chat": "ui_misc",
    "settings": "ui_misc",
    "menu": "ui_misc",
    "panel": "ui_misc",
    "button": "ui_misc",
    "dialog": "ui_misc",
    "notification": "ui_misc",
    "achievement": "ui_misc",
    "status": "ui_misc",

    # --- Terrain (low priority, catch-all) ---
    "terrain": "terrain",
    "ground": "terrain",
    "grass": "terrain",
    "dirt": "terrain",
    "desert": "terrain",
    "land": "terrain",
    "concrete": "terrain",
    "path": "terrain",

    # --- Streamer/webcam junk (discard) ---
    "webcam": "_discard",
    "streamer": "_discard",
    "facecam": "_discard",
    "cam_overlay": "_discard",
}

# Core class list (order = class ID)
FACTORIO_CORE_CLASSES = [
    "ore_patch",    # 0
    "player",       # 1
    "enemy",        # 2
    "tree",         # 3
    "rock",         # 4
    "water",        # 5
    "assembler",    # 6
    "furnace",      # 7
    "miner",        # 8
    "inserter",     # 9
    "belt",         # 10
    "pipe",         # 11
    "lab",          # 12
    "turret",       # 13
    "wall",         # 14
    "radar",        # 15
    "roboport",     # 16
    "power",        # 17
    "rail",         # 18
    "chest",        # 19
    "tank",         # 20
    "refinery",     # 21
    "lamp",         # 22
    "minimap",      # 23
    "toolbar",      # 24
    "inventory",    # 25
    "research_ui",  # 26
    "tooltip",      # 27
    "terrain",      # 28
    "ui_misc",      # 29
]


def get_consolidation_map(profile_name: str) -> Dict[str, str]:
    """Get the consolidation map for a game profile."""
    # Currently only Factorio has a custom map
    if profile_name.lower() == "factorio":
        return FACTORIO_CONSOLIDATION
    return {}


def get_core_classes(profile_name: str) -> List[str]:
    """Get the ordered core class list for a game profile."""
    if profile_name.lower() == "factorio":
        return FACTORIO_CORE_CLASSES
    return []


def consolidate_class(class_name: str, consolidation_map: Dict[str, str]) -> Optional[str]:
    """Map a VLM class name to a core class.

    Returns the core class name, "_discard" for junk, or None if no match.
    """
    low = class_name.lower()
    for pattern, core_class in consolidation_map.items():
        if pattern in low:
            return core_class
    return None


def consolidate_dataset(dataset_dir: str, profile_name: str) -> Dict:
    """Rewrite an existing VLM-labeled dataset with consolidated classes.

    Reads all label files, remaps class IDs to core classes, and
    regenerates data.yaml. Returns stats about the consolidation.
    """
    consolidation_map = get_consolidation_map(profile_name)
    core_classes = get_core_classes(profile_name)

    if not consolidation_map or not core_classes:
        logger.warning(f"No consolidation map for profile: {profile_name}")
        return {"error": "no consolidation map"}

    core_id = {name: idx for idx, name in enumerate(core_classes)}

    # Load existing class registry
    yaml_path = os.path.join(dataset_dir, "data.yaml")
    registry_path = os.path.join(dataset_dir, "class_registry.json")

    old_id_to_name = {}
    if os.path.exists(registry_path):
        with open(registry_path, "r", encoding="utf-8") as f:
            name_to_id = json.load(f)
            old_id_to_name = {v: k for k, v in name_to_id.items()}
    elif os.path.exists(yaml_path):
        # Parse from data.yaml
        with open(yaml_path, "r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if ":" in line and line[0].isdigit():
                    parts = line.split(":", 1)
                    try:
                        old_id_to_name[int(parts[0].strip())] = parts[1].strip()
                    except ValueError:
                        pass

    if not old_id_to_name:
        logger.error("Cannot find class registry")
        return {"error": "no class registry"}

    # Build old_id → new_id mapping
    old_to_new = {}
    discard_classes = set()
    unmapped_classes = set()

    for old_id, old_name in old_id_to_name.items():
        core_name = consolidate_class(old_name, consolidation_map)
        if core_name == "_discard":
            discard_classes.add(old_name)
        elif core_name and core_name in core_id:
            old_to_new[old_id] = core_id[core_name]
        else:
            unmapped_classes.add(old_name)

    logger.info(f"Consolidation: {len(old_to_new)} mapped, "
                f"{len(discard_classes)} discarded, {len(unmapped_classes)} unmapped")

    if unmapped_classes:
        logger.info(f"Unmapped classes (dropped): {sorted(unmapped_classes)[:20]}...")

    # Rewrite all label files
    stats = {"files_processed": 0, "labels_kept": 0, "labels_dropped": 0}

    for split in ["train", "val"]:
        lbl_dir = os.path.join(dataset_dir, "labels", split)
        if not os.path.exists(lbl_dir):
            continue

        for fname in os.listdir(lbl_dir):
            if not fname.endswith(".txt"):
                continue

            fpath = os.path.join(lbl_dir, fname)
            new_lines = []

            with open(fpath, "r") as f:
                for line in f:
                    parts = line.strip().split()
                    if len(parts) < 5:
                        continue
                    old_id = int(parts[0])
                    if old_id in old_to_new:
                        new_id = old_to_new[old_id]
                        new_lines.append(f"{new_id} {' '.join(parts[1:])}")
                        stats["labels_kept"] += 1
                    else:
                        stats["labels_dropped"] += 1

            with open(fpath, "w") as f:
                f.write("\n".join(new_lines) + "\n" if new_lines else "")

            stats["files_processed"] += 1

    # Regenerate data.yaml
    yaml_lines = [
        f"path: {os.path.abspath(dataset_dir)}",
        "train: images/train",
        "val: images/val",
        "",
        "names:",
    ]
    for idx, name in enumerate(core_classes):
        yaml_lines.append(f"  {idx}: {name}")

    with open(yaml_path, "w") as f:
        f.write("\n".join(yaml_lines) + "\n")

    # Save new registry
    new_registry = {name: idx for idx, name in enumerate(core_classes)}
    with open(registry_path, "w") as f:
        json.dump(new_registry, f, indent=2)

    logger.info(f"Dataset consolidated: {stats['labels_kept']} labels kept, "
                f"{stats['labels_dropped']} dropped, {len(core_classes)} classes")

    stats["n_classes"] = len(core_classes)
    stats["core_classes"] = core_classes
    return stats
