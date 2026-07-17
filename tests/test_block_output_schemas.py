import json
from dataclasses import asdict

from engagement_pipeline.schema.block_output import RPPGOutput, MEROutput, MacroActionOutput


def test_rppg_output_roundtrip():
    out = RPPGOutput(hr=72.0, lf=0.5, hf=0.3, lf_hf=1.67, confidence=0.8, timestamp_s=1.0)
    d = asdict(out)
    assert d["hr"] == 72.0
    assert d["lf_hf"] == 1.67
    json.dumps(d)


def test_mer_output_roundtrip():
    out = MEROutput(
        emotion_probs={"happy": 0.6, "sad": 0.4},
        valence=0.2,
        arousal=0.8,
        confidence=0.7,
        timestamp_s=2.0,
    )
    d = asdict(out)
    assert d["emotion_probs"]["happy"] == 0.6
    json.dumps(d)


def test_macro_action_output_roundtrip():
    out = MacroActionOutput(action_label="head_nod", action_confidence=0.9, timestamp_s=3.0)
    d = asdict(out)
    assert d["action_label"] == "head_nod"
    json.dumps(d)


def test_to_dict_method():
    out = RPPGOutput(hr=72.0, lf=0.5, hf=0.3, lf_hf=1.67, confidence=0.8, timestamp_s=1.0)
    assert out.to_dict()["hr"] == 72.0

    out2 = MEROutput(emotion_probs={}, valence=0.0, arousal=0.0, confidence=0.0, timestamp_s=0.0)
    assert "emotion_probs" in out2.to_dict()
