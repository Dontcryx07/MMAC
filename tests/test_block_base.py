from engagement_pipeline.blocks.base import Block
from engagement_pipeline.schema.frame_record import FrameRecord


class FakeBlock(Block):
    REQUIRED_FIELDS = ["landmarks_2d", "pose_rotation"]

    def process(self, record, selected):
        return selected


def test_select_features_returns_declared_fields():
    raw = {
        "frame": 0,
        "timestamp": 0.0,
        "confidence": 0.9,
        "success": 1,
    }
    for i in range(68):
        raw[f"x_{i}"] = 0.0
        raw[f"y_{i}"] = 0.0

    record = FrameRecord.from_row(raw)
    block = FakeBlock()
    selected = block.select_features(record)

    assert "landmarks_2d" in selected
    assert "pose_rotation" in selected
    assert "pose_translation" not in selected
    assert "au_intensity" not in selected
    assert len(selected) == 2


def test_select_features_excludes_undeclared():
    block = FakeBlock()
    raw = {
        "frame": 0,
        "timestamp": 0.0,
        "confidence": 0.9,
        "success": 1,
    }
    for i in range(68):
        raw[f"x_{i}"] = 0.0
        raw[f"y_{i}"] = 0.0

    record = FrameRecord.from_row(raw)
    selected = block.select_features(record)

    assert "gaze_0" not in selected
    assert "gaze_angle" not in selected
    assert "au_presence" not in selected


def test_block_must_implement_process():
    class IncompleteBlock(Block):
        REQUIRED_FIELDS = []

    try:
        IncompleteBlock()
    except TypeError:
        pass
    else:
        assert False, "Should not be able to instantiate abstract Block"
