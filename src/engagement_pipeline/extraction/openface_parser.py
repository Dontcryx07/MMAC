import logging
from pathlib import Path

import pandas as pd

from engagement_pipeline.schema.frame_record import FrameRecord

logger = logging.getLogger(__name__)


def parse_openface_csv(csv_path: Path) -> list[FrameRecord]:
    """
    Reads the CSV via pandas and returns one FrameRecord per row/frame.
    Logs a warning if confidence is 0 for any frame (no face detected).
    """
    if not csv_path.exists():
        raise FileNotFoundError(f"CSV file not found: {csv_path}")

    df = pd.read_csv(csv_path)
    df.columns = df.columns.str.strip()
    if df.empty:
        raise ValueError(f"CSV file is empty: {csv_path}")

    required_cols = {"frame", "timestamp", "confidence", "success"}
    missing = required_cols - set(df.columns)
    if missing:
        raise ValueError(
            f"CSV missing required columns: {missing}. "
            f"Found columns: {list(df.columns)}"
        )

    records: list[FrameRecord] = []
    for _, row in df.iterrows():
        row_dict = row.to_dict()
        record = FrameRecord.from_row(row_dict)

        if record.confidence == 0.0:
            logger.warning(
                "Frame %d: confidence=0 (no face detected). "
                "Downstream blocks should handle this.",
                record.frame_index,
            )

        records.append(record)

    timestamps = [r.timestamp_s for r in records]
    for i in range(1, len(timestamps)):
        if timestamps[i] < timestamps[i - 1]:
            logger.warning(
                "Timestamps are not monotonic at frame %d: "
                "%f < %f",
                records[i].frame_index,
                timestamps[i],
                timestamps[i - 1],
            )

    return records
