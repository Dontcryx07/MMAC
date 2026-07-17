"""
Script to run the V1 pipeline on a single DAiSEE sample clip.
Usage:
    python scripts/run_on_daisee_sample.py --video data/daisee_sample/sample_clip.mp4 --openface C:/OpenFace/FeatureExtraction.exe
"""

import argparse
import json
import logging
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

from engagement_pipeline.pipeline import run_pipeline

logging.basicConfig(level=logging.INFO, format="%(levelname)s | %(message)s")
logger = logging.getLogger(__name__)


def main():
    parser = argparse.ArgumentParser(description="Run V1 pipeline on a DAiSEE sample clip.")
    parser.add_argument("--video", type=Path, required=True, help="Path to input video")
    parser.add_argument("--openface", type=Path, required=True, help="Path to OpenFace FeatureExtraction binary")
    parser.add_argument("--out-dir", type=Path, default=None, help="Output directory for OpenFace CSV and pipeline results")
    parser.add_argument("--save-json", action="store_true", help="Save FusionState list as JSON")
    args = parser.parse_args()

    states = run_pipeline(
        video_path=args.video,
        openface_binary=args.openface,
        out_dir=args.out_dir,
    )

    logger.info("Generated %d FusionState objects", len(states))

    if states:
        logger.info(
            "First frame: %s",
            states[0].current["rppg_block"],
        )
        logger.info(
            "Last frame:  timestamp=%.4f, history_rppg_hr_mean=%.2f",
            states[-1].timestamp_s,
            states[-1].history_summary["rppg_block"]["fast"].get("hr", {}).get("mean", 0.0),
        )

    if args.save_json and states:
        from dataclasses import asdict
        out_path = (args.out_dir or args.video.parent) / "fusion_states.json"
        with open(out_path, "w") as f:
            json.dump([s.to_dict() for s in states], f, indent=2)
        logger.info("Saved FusionStates to %s", out_path)


if __name__ == "__main__":
    main()
