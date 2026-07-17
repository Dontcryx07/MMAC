from engagement_pipeline.blocks.base import Block
from engagement_pipeline.schema.block_output import MacroActionOutput


class MacroActionBlock(Block):
    REQUIRED_FIELDS = ["pose_rotation", "pose_translation", "landmarks_2d"]

    def process(self, record, selected: dict) -> MacroActionOutput:
        # STUB: replace with real model call
        # TODO: confirm exact fields with the teammate building this block
        return MacroActionOutput(
            action_label="none",
            action_confidence=0.5,
            timestamp_s=record.timestamp_s,
        )
