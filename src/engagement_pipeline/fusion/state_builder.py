from engagement_pipeline.schema.fusion_state import FusionState
from engagement_pipeline.memory.history_buffer import HistoryStore


def build_fusion_state(
    timestamp_s: float,
    block_outputs: dict,
    history: HistoryStore,
    context: dict,
) -> FusionState:
    """
    Packages current block outputs, history summaries, and context
    into a single FusionState object.
    """
    history_summary = {
        name: {
            "fast": history.fast[name].summarize(),
            "slow": history.slow[name].summarize(),
        }
        for name in block_outputs
    }
    return FusionState(
        timestamp_s=timestamp_s,
        current=block_outputs,
        history_summary=history_summary,
        context=context,
    )
