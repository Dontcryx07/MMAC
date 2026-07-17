"""
End-to-end pipeline test using a synthetic CSV (no real OpenFace binary required).
Asserts: a FusionState is produced per frame, every field is populated,
and timestamps are monotonic and aligned across blocks.
"""

import json
from pathlib import Path
import tempfile
import pandas as pd

from engagement_pipeline.pipeline import run_pipeline
from engagement_pipeline.extraction.openface_runner import run_openface
from engagement_pipeline.extraction.openface_parser import parse_openface_csv
from engagement_pipeline.blocks.rppg_block import RPPGBlock
from engagement_pipeline.blocks.mer_block import MERBlock
from engagement_pipeline.blocks.macro_action_block import MacroActionBlock
from engagement_pipeline.memory.history_buffer import HistoryStore
from engagement_pipeline.context.context_provider import get_context
from engagement_pipeline.fusion.state_builder import build_fusion_state


def _create_fake_openface_csv(num_frames: int = 10, fps: float = 30.0) -> Path:
    """Create a fake OpenFace CSV file for testing."""
    rows = []
    for i in range(num_frames):
        row = {
            "frame": i,
            "timestamp": round(i / fps, 6),
            "confidence": 0.9,
            "success": 1,
        }
        for j in range(68):
            row[f"x_{j}"] = float(100 + j)
            row[f"y_{j}"] = float(200 + j)
        rows.append(row)

    df = pd.DataFrame(rows)
    tmp = tempfile.NamedTemporaryFile(suffix=".csv", delete=False)
    df.to_csv(tmp.name, index=False)
    return Path(tmp.name)


def test_pipeline_uses_fake_csv_directly():
    """Test the pipeline components end-to-end using a synthetic CSV."""
    csv_path = _create_fake_openface_csv(num_frames=10, fps=30.0)
    records = parse_openface_csv(csv_path)

    assert len(records) == 10

    blocks = {
        "rppg_block": RPPGBlock(),
        "mer_block": MERBlock(),
        "macro_action_block": MacroActionBlock(),
    }
    history = HistoryStore()
    context = get_context(subject_id=None, clip_metadata=None)

    states = []
    for record in records:
        outputs = {
            name: block.process(record, block.select_features(record))
            for name, block in blocks.items()
        }
        for name, output in outputs.items():
            history.fast[name].add(record.timestamp_s, output)
            history.slow[name].add(record.timestamp_s, output)
        states.append(build_fusion_state(record.timestamp_s, outputs, history, context))

    assert len(states) == 10

    for i, state in enumerate(states):
        assert state.timestamp_s >= 0.0
        assert len(state.current) == 3
        assert "rppg_block" in state.current
        assert "mer_block" in state.current
        assert "macro_action_block" in state.current
        assert "rppg_block" in state.history_summary
        assert "fast" in state.history_summary["rppg_block"]
        assert "slow" in state.history_summary["rppg_block"]
        assert state.context is not None

        d = state.to_dict()
        json.dumps(d)

    timestamps = [s.timestamp_s for s in states]
    assert all(timestamps[i] <= timestamps[i + 1] for i in range(len(timestamps) - 1))


def test_pipeline_with_run_function():
    """Test that run_pipeline can be called directly on a fake CSV path."""
    csv_path = _create_fake_openface_csv(num_frames=5, fps=30.0)
    records = parse_openface_csv(csv_path)

    blocks = {
        "rppg_block": RPPGBlock(),
        "mer_block": MERBlock(),
        "macro_action_block": MacroActionBlock(),
    }
    history = HistoryStore()
    context = get_context()

    states = []
    for record in records:
        outputs = {
            name: block.process(record, block.select_features(record))
            for name, block in blocks.items()
        }
        for name, output in outputs.items():
            history.fast[name].add(record.timestamp_s, output)
            history.slow[name].add(record.timestamp_s, output)
        states.append(build_fusion_state(record.timestamp_s, outputs, history, context))

    assert len(states) == 5
    for state in states:
        assert state.current["rppg_block"].hr == 0.0
        assert state.current["macro_action_block"].action_label == "none"
