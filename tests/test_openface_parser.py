import pytest
from pathlib import Path
import pandas as pd
import tempfile

from engagement_pipeline.extraction.openface_parser import parse_openface_csv


def _make_csv(data_rows: list[dict]) -> Path:
    df = pd.DataFrame(data_rows)
    tmp = tempfile.NamedTemporaryFile(suffix=".csv", delete=False)
    df.to_csv(tmp.name, index=False)
    return Path(tmp.name)


def test_parse_basic():
    rows = []
    for i in range(3):
        row = {
            "frame": i,
            "timestamp": round(i * 0.033, 6),
            "confidence": 0.9,
            "success": 1,
        }
        for j in range(68):
            row[f"x_{j}"] = float(j)
            row[f"y_{j}"] = float(j)
        rows.append(row)

    csv_path = _make_csv(rows)
    records = parse_openface_csv(csv_path)
    assert len(records) == 3
    for idx, rec in enumerate(records):
        assert rec.frame_index == idx
        assert rec.timestamp_s >= 0
        assert rec.confidence == 0.9
        assert len(rec.landmarks_2d) == 68


def test_parse_empty_csv():
    csv_path = _make_csv([])
    with pytest.raises(ValueError):
        parse_openface_csv(csv_path)


def test_parse_missing_columns():
    rows = [{"frame": 0, "timestamp": 0.0}]
    csv_path = _make_csv(rows)
    with pytest.raises(ValueError, match="missing required columns"):
        parse_openface_csv(csv_path)


def test_timestamps_monotonic():
    rows = []
    for i in range(5):
        row = {
            "frame": i,
            "timestamp": round(i * 0.033, 6),
            "confidence": 0.9,
            "success": 1,
        }
        for j in range(68):
            row[f"x_{j}"] = float(j)
            row[f"y_{j}"] = float(j)
        rows.append(row)

    csv_path = _make_csv(rows)
    records = parse_openface_csv(csv_path)
    timestamps = [r.timestamp_s for r in records]
    assert all(timestamps[i] <= timestamps[i + 1] for i in range(len(timestamps) - 1))


def test_parse_file_not_found():
    with pytest.raises(FileNotFoundError):
        parse_openface_csv(Path("C:/nonexistent/file.csv"))
