from dataclasses import dataclass, asdict
from typing import Any


@dataclass
class FusionState:
    timestamp_s: float
    current: dict
    history_summary: dict
    context: dict

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)
