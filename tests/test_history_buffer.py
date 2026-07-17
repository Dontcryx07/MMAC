from engagement_pipeline.memory.history_buffer import RollingBuffer, HistoryStore
from engagement_pipeline.schema.block_output import RPPGOutput


def test_rolling_buffer_evicts_old_entries():
    buf = RollingBuffer(window_seconds=1.0)
    for i in range(100):
        out = RPPGOutput(hr=72.0 + i, lf=0.0, hf=0.0, lf_hf=0.0, confidence=0.5, timestamp_s=float(i) * 0.033)
        buf.add(float(i) * 0.033, out)

    assert len(buf) < 50


def test_rolling_buffer_summarize():
    buf = RollingBuffer(window_seconds=10.0)
    for i in range(10):
        out = RPPGOutput(hr=70.0 + i, lf=0.0, hf=0.0, lf_hf=0.0, confidence=0.5, timestamp_s=float(i))
        buf.add(float(i), out)

    summary = buf.summarize()
    assert "hr" in summary
    assert summary["hr"]["min"] == 70.0
    assert summary["hr"]["max"] == 79.0
    assert summary["hr"]["mean"] == 74.5
    assert summary["hr"]["count"] == 10


def test_rolling_buffer_empty_summary():
    buf = RollingBuffer(window_seconds=1.0)
    assert buf.summarize() == {}


def test_history_store_has_fast_and_slow():
    store = HistoryStore(fast_seconds=10.0, slow_seconds=240.0)
    assert "rppg_block" in store.fast
    assert "mer_block" in store.fast
    assert "macro_action_block" in store.fast
    assert "rppg_block" in store.slow
    assert store.fast_seconds == 10.0
    assert store.slow_seconds == 240.0


def test_history_store_window_boundaries():
    store = HistoryStore(fast_seconds=0.05, slow_seconds=0.1)
    for i in range(200):
        ts = float(i) * 0.001
        out = RPPGOutput(hr=72.0, lf=0.0, hf=0.0, lf_hf=0.0, confidence=0.5, timestamp_s=ts)
        store.fast["rppg_block"].add(ts, out)
        store.slow["rppg_block"].add(ts, out)

    assert len(store.fast["rppg_block"]) < 100
    assert len(store.slow["rppg_block"]) < 200
