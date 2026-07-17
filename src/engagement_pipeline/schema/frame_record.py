from dataclasses import dataclass, field
from typing import Optional


@dataclass
class FrameRecord:
    frame_index: int
    timestamp_s: float
    confidence: float
    success: bool

    landmarks_2d: list[tuple[float, float]]
    landmarks_3d: Optional[list[tuple[float, float, float]]] = None

    pose_translation: tuple[float, float, float] = (0.0, 0.0, 0.0)
    pose_rotation: tuple[float, float, float] = (0.0, 0.0, 0.0)

    gaze_0: tuple[float, float, float] = (0.0, 0.0, 0.0)
    gaze_1: tuple[float, float, float] = (0.0, 0.0, 0.0)
    gaze_angle: tuple[float, float] = (0.0, 0.0)

    au_intensity: dict[str, float] = field(default_factory=dict)
    au_presence: dict[str, int] = field(default_factory=dict)

    LANDMARK_KEYS = [str(i) for i in range(68)]

    @classmethod
    def from_row(cls, row: dict) -> "FrameRecord":
        frame_index = int(row["frame"])
        timestamp_s = float(row["timestamp"])
        confidence = float(row.get("confidence", 0.0))
        success = bool(int(row.get("success", 0)))

        landmarks_2d = [
            (float(row.get(f"x_{i}", 0.0)), float(row.get(f"y_{i}", 0.0)))
            for i in range(68)
        ]

        has_3d = all(f"{c}_{i}" in row for c in ("X", "Y", "Z") for i in range(68))
        landmarks_3d = None
        if has_3d:
            landmarks_3d = [
                (float(row.get(f"X_{i}", 0.0)),
                 float(row.get(f"Y_{i}", 0.0)),
                 float(row.get(f"Z_{i}", 0.0)))
                for i in range(68)
            ]

        pose_translation = (
            float(row.get("pose_Tx", 0.0)),
            float(row.get("pose_Ty", 0.0)),
            float(row.get("pose_Tz", 0.0)),
        )
        pose_rotation = (
            float(row.get("pose_Rx", 0.0)),
            float(row.get("pose_Ry", 0.0)),
            float(row.get("pose_Rz", 0.0)),
        )

        gaze_0 = (
            float(row.get("gaze_0_x", 0.0)),
            float(row.get("gaze_0_y", 0.0)),
            float(row.get("gaze_0_z", 0.0)),
        )
        gaze_1 = (
            float(row.get("gaze_1_x", 0.0)),
            float(row.get("gaze_1_y", 0.0)),
            float(row.get("gaze_1_z", 0.0)),
        )
        gaze_angle = (
            float(row.get("gaze_angle_x", 0.0)),
            float(row.get("gaze_angle_y", 0.0)),
        )

        au_intensity = {}
        au_presence = {}
        for key, val in row.items():
            if key.endswith("_r") and key.startswith("AU"):
                au_intensity[key] = float(val)
            elif key.endswith("_c") and key.startswith("AU"):
                au_presence[key] = int(float(val))

        return cls(
            frame_index=frame_index,
            timestamp_s=timestamp_s,
            confidence=confidence,
            success=success,
            landmarks_2d=landmarks_2d,
            landmarks_3d=landmarks_3d,
            pose_translation=pose_translation,
            pose_rotation=pose_rotation,
            gaze_0=gaze_0,
            gaze_1=gaze_1,
            gaze_angle=gaze_angle,
            au_intensity=au_intensity,
            au_presence=au_presence,
        )
