from engagement_pipeline.schema.frame_record import FrameRecord


def test_from_row_basic():
    raw = {
        "frame": 0,
        "timestamp": 0.033,
        "confidence": 0.95,
        "success": 1,
    }
    for i in range(68):
        raw[f"x_{i}"] = 100.0 + i
        raw[f"y_{i}"] = 200.0 + i

    record = FrameRecord.from_row(raw)

    assert record.frame_index == 0
    assert record.timestamp_s == 0.033
    assert record.confidence == 0.95
    assert record.success is True
    assert len(record.landmarks_2d) == 68
    assert record.landmarks_2d[0] == (100.0, 200.0)
    assert record.landmarks_3d is None
    assert record.pose_translation == (0.0, 0.0, 0.0)
    assert record.au_intensity == {}
    assert record.au_presence == {}


def test_from_row_with_aus():
    raw = {
        "frame": 1,
        "timestamp": 0.067,
        "confidence": 0.90,
        "success": 1,
        "AU01_r": 1.5,
        "AU02_r": 0.0,
        "AU01_c": 1,
        "AU02_c": 0,
    }
    for i in range(68):
        raw[f"x_{i}"] = 0.0
        raw[f"y_{i}"] = 0.0

    record = FrameRecord.from_row(raw)
    assert record.au_intensity == {"AU01_r": 1.5, "AU02_r": 0.0}
    assert record.au_presence == {"AU01_c": 1, "AU02_c": 0}


def test_from_row_with_3d_landmarks():
    raw = {
        "frame": 2,
        "timestamp": 0.100,
        "confidence": 0.85,
        "success": 1,
    }
    for i in range(68):
        raw[f"x_{i}"] = 0.0
        raw[f"y_{i}"] = 0.0
        raw[f"X_{i}"] = float(i)
        raw[f"Y_{i}"] = float(i + 100)
        raw[f"Z_{i}"] = float(i + 200)

    record = FrameRecord.from_row(raw)
    assert record.landmarks_3d is not None
    assert len(record.landmarks_3d) == 68
    assert record.landmarks_3d[0] == (0.0, 100.0, 200.0)


def test_from_row_unsuccessful_frame():
    raw = {
        "frame": 3,
        "timestamp": 0.133,
        "confidence": 0.0,
        "success": 0,
    }
    for i in range(68):
        raw[f"x_{i}"] = 0.0
        raw[f"y_{i}"] = 0.0

    record = FrameRecord.from_row(raw)
    assert record.success is False
    assert record.confidence == 0.0
