import json
from dataclasses import asdict

from engagement_pipeline.schema.fusion_state import FusionState
from engagement_pipeline.schema.block_output import RPPGOutput, MEROutput, MacroActionOutput
from engagement_pipeline.memory.history_buffer import HistoryStore
from engagement_pipeline.fusion.state_builder import build_fusion_state


def test_fusion_state_all_fields_populated():
    ts = 1.0
    outputs = {
        "rppg_block": RPPGOutput(hr=72.0, lf=0.5, hf=0.3, lf_hf=1.67, confidence=0.8, timestamp_s=ts),
        "mer_block": MEROutput(emotion_probs={"neutral": 0.5}, valence=0.0, arousal=0.0, confidence=0.5, timestamp_s=ts),
        "macro_action_block": MacroActionOutput(action_label="none", action_confidence=0.5, timestamp_s=ts),
    }
    history = HistoryStore()
    for name, out in outputs.items():
        history.fast[name].add(ts, out)
        history.slow[name].add(ts, out)

    context = {"time_of_day": None, "subject_age": None, "activity": None}
    state = build_fusion_state(ts, outputs, history, context)

    assert isinstance(state, FusionState)
    assert state.timestamp_s == ts
    assert len(state.current) == 3
    assert "rppg_block" in state.history_summary
    assert "fast" in state.history_summary["rppg_block"]
    assert "slow" in state.history_summary["rppg_block"]
    assert state.context == context


def test_fusion_state_json_serializable():
    ts = 2.0
    outputs = {
        "rppg_block": RPPGOutput(hr=72.0, lf=0.0, hf=0.0, lf_hf=0.0, confidence=0.5, timestamp_s=ts),
        "mer_block": MEROutput(emotion_probs={}, valence=0.0, arousal=0.0, confidence=0.0, timestamp_s=ts),
        "macro_action_block": MacroActionOutput(action_label="none", action_confidence=0.0, timestamp_s=ts),
    }
    history = HistoryStore()
    for name, out in outputs.items():
        history.fast[name].add(ts, out)
        history.slow[name].add(ts, out)

    context = {"time_of_day": None, "subject_age": None, "activity": None}
    state = build_fusion_state(ts, outputs, history, context)

    d = asdict(state)
    json_str = json.dumps(d)
    assert isinstance(json_str, str)


def test_fusion_state_timestamps_monotonic():
    history = HistoryStore()
    context = {"time_of_day": None, "subject_age": None, "activity": None}
    prev_ts = -1.0
    for i in range(5):
        ts = float(i) * 0.033
        outputs = {
            "rppg_block": RPPGOutput(hr=72.0, lf=0.0, hf=0.0, lf_hf=0.0, confidence=0.5, timestamp_s=ts),
            "mer_block": MEROutput(emotion_probs={}, valence=0.0, arousal=0.0, confidence=0.0, timestamp_s=ts),
            "macro_action_block": MacroActionOutput(action_label="none", action_confidence=0.0, timestamp_s=ts),
        }
        for name, out in outputs.items():
            history.fast[name].add(ts, out)
            history.slow[name].add(ts, out)

        state = build_fusion_state(ts, outputs, history, context)
        assert state.timestamp_s > prev_ts
        prev_ts = state.timestamp_s
