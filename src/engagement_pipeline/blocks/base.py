import re
from abc import ABC, abstractmethod
from typing import ClassVar

import yaml
from pathlib import Path


def _camel_to_snake(name: str) -> str:
    """Convert CamelCase to snake_case (e.g. 'MacroAction' -> 'macro_action')."""
    s1 = re.sub(r"(.)([A-Z][a-z]+)", r"\1_\2", name)
    return re.sub(r"([a-z0-9])([A-Z])", r"\1_\2", s1).lower()


class Block(ABC):
    """
    Base class for rPPG / MER / macro-action blocks.
    Subclasses declare REQUIRED_FIELDS and implement process().
    They receive the FULL FrameRecord regardless of what they declare —
    REQUIRED_FIELDS only controls what select_features() extracts for them.
    """

    REQUIRED_FIELDS: ClassVar[list[str]] = []

    def __init__(self, config_path: str | Path | None = None):
        if config_path is not None:
            self._load_config(config_path)

    def _load_config(self, config_path: str | Path) -> None:
        with open(config_path) as f:
            cfg = yaml.safe_load(f)
        block_name = _camel_to_snake(self.__class__.__name__.replace("Block", "")) + "_block"
        fields = cfg.get(block_name, {}).get("required_fields")
        if fields is not None:
            self.__class__.REQUIRED_FIELDS = fields

    def select_features(self, record) -> dict:
        """Pull only REQUIRED_FIELDS off the full record."""
        return {name: getattr(record, name) for name in self.REQUIRED_FIELDS}

    @abstractmethod
    def process(self, record, selected: dict):
        """Subclasses implement their real (or stub) logic here."""
