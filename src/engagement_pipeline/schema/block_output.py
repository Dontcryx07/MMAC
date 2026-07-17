from dataclasses import dataclass, asdict
from typing import Any


@dataclass
class RPPGOutput:
    hr: float
    lf: float
    hf: float
    lf_hf: float
    confidence: float
    timestamp_s: float

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class MEROutput:
    emotion_probs: dict[str, float]
    valence: float
    arousal: float
    confidence: float
    timestamp_s: float

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class MacroActionOutput:
    action_label: str
    action_confidence: float
    timestamp_s: float

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)
