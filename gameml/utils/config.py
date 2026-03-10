"""Configuration loader."""

import os
import json
import yaml
from typing import Any, Dict, Optional

from gameml.types import GameProfile


class Config:
    """Loads and provides access to configuration."""

    def __init__(self, config_path: str = "config.yaml"):
        self._data: Dict[str, Any] = {}
        self._config_path = config_path
        self.load()

    def load(self):
        if os.path.exists(self._config_path):
            with open(self._config_path, "r", encoding="utf-8") as f:
                self._data = yaml.safe_load(f) or {}

    def get(self, key_path: str, default: Any = None) -> Any:
        """Get a config value by dot-separated path. e.g. 'vision.target_fps'"""
        keys = key_path.split(".")
        val = self._data
        for k in keys:
            if isinstance(val, dict):
                val = val.get(k)
            else:
                return default
            if val is None:
                return default
        return val

    @property
    def vision(self) -> Dict[str, Any]:
        return self._data.get("vision", {})

    @property
    def input(self) -> Dict[str, Any]:
        return self._data.get("input", {})

    @property
    def strategy(self) -> Dict[str, Any]:
        return self._data.get("strategy", {})

    @property
    def knowledge(self) -> Dict[str, Any]:
        return self._data.get("knowledge", {})

    @property
    def emergency(self) -> Dict[str, Any]:
        return self._data.get("emergency", {})

    def load_profile(self, profile_name: str) -> Optional[GameProfile]:
        """Load a game profile from profiles/ directory."""
        path = os.path.join("profiles", f"{profile_name}.json")
        if not os.path.exists(path):
            return None
        with open(path, "r", encoding="utf-8") as f:
            data = json.load(f)
        return GameProfile(**data)

    def save_profile(self, profile: GameProfile):
        """Save a game profile to profiles/ directory and create data dir."""
        os.makedirs("profiles", exist_ok=True)
        os.makedirs(os.path.join("data", profile.name), exist_ok=True)
        path = os.path.join("profiles", f"{profile.name}.json")
        from dataclasses import asdict
        with open(path, "w", encoding="utf-8") as f:
            json.dump(asdict(profile), f, indent=2, ensure_ascii=False)

    def list_profiles(self) -> list:
        """List all saved profile names."""
        profiles_dir = "profiles"
        if not os.path.exists(profiles_dir):
            return []
        return [
            f[:-5] for f in os.listdir(profiles_dir)
            if f.endswith(".json")
        ]
