from engagement_pipeline.blocks.rppg_block import RPPGBlock
from engagement_pipeline.blocks.mer_block import MERBlock
from engagement_pipeline.blocks.macro_action_block import MacroActionBlock
from engagement_pipeline.schema.frame_record import FrameRecord
from engagement_pipeline.schema.block_output import RPPGOutput, MEROutput, MacroActionOutput


def _make_fake_record(frame: int = 0, ts: float = 0.0) -> FrameRecord:
    raw = {
        "frame": frame,
        "timestamp": ts,
        "confidence": 0.9,
        "success": 1,
    }
    for i in range(68):
        raw[f"x_{i}"] = 0.0
        raw[f"y_{i}"] = 0.0
    return FrameRecord.from_row(raw)


def test_rppg_block_returns_typed_output():
    block = RPPGBlock()
    record = _make_fake_record()
    selected = block.select_features(record)
    output = block.process(record, selected)
    assert isinstance(output, RPPGOutput)
    assert output.hr == 0.0
    assert output.timestamp_s == 0.0


def test_mer_block_returns_typed_output():
    block = MERBlock()
    record = _make_fake_record()
    selected = block.select_features(record)
    output = block.process(record, selected)
    assert isinstance(output, MEROutput)
    assert "neutral" in output.emotion_probs
    assert output.timestamp_s == 0.0


def test_macro_action_block_returns_typed_output():
    block = MacroActionBlock()
    record = _make_fake_record()
    selected = block.select_features(record)
    output = block.process(record, selected)
    assert isinstance(output, MacroActionOutput)
    assert output.action_label == "none"
    assert output.timestamp_s == 0.0
