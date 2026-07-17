import logging
from pathlib import Path

import yaml

from engagement_pipeline.extraction.openface_runner import run_openface
from engagement_pipeline.extraction.openface_parser import parse_openface_csv
from engagement_pipeline.blocks.rppg_block import RPPGBlock
from engagement_pipeline.blocks.mer_block import MERBlock
from engagement_pipeline.blocks.macro_action_block import MacroActionBlock
from engagement_pipeline.memory.history_buffer import HistoryStore
from engagement_pipeline.context.context_provider import get_context
from engagement_pipeline.fusion.state_builder import build_fusion_state

logger = logging.getLogger(__name__)

_HERE = Path(__file__).resolve().parent
_PROJECT_ROOT = _HERE.parent.parent
_DEFAULT_CONFIG_DIR = _PROJECT_ROOT / "config"
_DEFAULT_BLOCK_FEATURES = _DEFAULT_CONFIG_DIR / "block_features.yaml"


def _load_pipeline_config(config_dir: Path) -> dict:
    """Load pipeline.yaml; return empty dict if missing."""
    path = config_dir / "pipeline.yaml"
    if not path.exists():
        logger.warning("Config not found at %s, using defaults", path)
        return {}
    with open(path) as f:
        return yaml.safe_load(f) or {}


def run_pipeline(
    video_path: Path,
    openface_binary: Path,
    out_dir: Path | None = None,
    fast_seconds: float | None = None,
    slow_seconds: float | None = None,
    config_dir: Path | None = None,
) -> list:
    """
    Runs the full V1 engagement pipeline on a video:
      1. Extract OpenFace features
      2. Parse CSV to FrameRecords
      3. Run each block (rPPG, MER, macro-action) on every frame
      4. Maintain fast + slow history buffers
      5. Package each frame into a FusionState

    Returns a list of FusionState objects, one per frame.
    """
    if config_dir is None:
        config_dir = _DEFAULT_CONFIG_DIR

    cfg = _load_pipeline_config(config_dir)
    buffer_cfg = cfg.get("buffer", {})

    if fast_seconds is None:
        fast_seconds = buffer_cfg.get("fast_seconds", 10.0)
    if slow_seconds is None:
        slow_seconds = buffer_cfg.get("slow_seconds", 240.0)

    if out_dir is None:
        out_dir = video_path.parent / "openface_output"

    csv_path = run_openface(video_path, out_dir=out_dir, binary_path=openface_binary)
    records = parse_openface_csv(csv_path)

    if not records:
        logger.warning("No frame records parsed from %s", csv_path)
        return []

    block_features_path = config_dir / "block_features.yaml"
    if not block_features_path.exists():
        block_features_path = None

    mer_model_path = None
    models_cfg = cfg.get("models", {})
    raw = models_cfg.get("mer_model")
    if raw:
        p = Path(raw)
        if p.is_absolute():
            mer_model_path = p
        else:
            mer_model_path = (config_dir.parent / p).resolve()

    blocks = {
        "rppg_block": RPPGBlock(config_path=block_features_path, video_path=video_path),
        "mer_block": MERBlock(
            config_path=block_features_path,
            model_path=mer_model_path,
            video_path=video_path,
        ),
        "macro_action_block": MacroActionBlock(config_path=block_features_path),
    }
    history = HistoryStore(fast_seconds=fast_seconds, slow_seconds=slow_seconds)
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

        states.append(
            build_fusion_state(record.timestamp_s, outputs, history, context)
        )

    logger.info(
        "Pipeline finished: %d frames processed, %d FusionStates produced.",
        len(records),
        len(states),
    )
    return states
