import logging
from collections import deque
from pathlib import Path

import cv2
import numpy as np
import torch
import torch.nn.functional as F

from engagement_pipeline.blocks.base import Block
from engagement_pipeline.schema.block_output import MEROutput

logger = logging.getLogger(__name__)


class MERBlock(Block):
    REQUIRED_FIELDS = ["landmarks_2d", "au_intensity", "au_presence"]

    def __init__(self, config_path=None, model_path=None, video_path=None):
        super().__init__(config_path)
        self.video_path = Path(video_path) if video_path else None
        self.model_path = Path(model_path) if model_path else None
        self.model = None
        self.cap = None
        self.frame_buffer = deque(maxlen=5)
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self._init_model()
        self._init_video()

    def _init_model(self):
        if self.model_path and self.model_path.exists():
            try:
                from .causalnet_model import CausalNet
                self.model = CausalNet(
                    image_size=28, patch_size=7, dim=256,
                    heads=3, num_hierarchies=3,
                    block_repeats=(3, 3, 9), num_classes=3, gamma=0.5,
                )
                state = torch.load(str(self.model_path), map_location=self.device)
                self.model.load_state_dict(state)
                self.model.to(self.device)
                self.model.eval()
                logger.info("MERBlock: loaded CausalNet from %s", self.model_path)
            except Exception as e:
                logger.warning("MERBlock: failed to load CausalNet (%s). Using stub.", e)

    def _init_video(self):
        if self.video_path and self.video_path.exists():
            self.cap = cv2.VideoCapture(str(self.video_path))
            logger.info("MERBlock: opened video %s", self.video_path)

    # --- stub fallback ---

    def _stub_output(self, record):
        return MEROutput(
            emotion_probs={"neutral": 0.5, "happy": 0.3, "sad": 0.1, "angry": 0.1},
            valence=0.0, arousal=0.0, confidence=0.5,
            timestamp_s=record.timestamp_s,
        )

    # --- TV-L1 optical flow ---

    @staticmethod
    def _compute_flow(prev_frame, curr_frame):
        prev_gray = cv2.cvtColor(prev_frame, cv2.COLOR_BGR2GRAY)
        curr_gray = cv2.cvtColor(curr_frame, cv2.COLOR_BGR2GRAY)
        tvl1 = cv2.optflow.DualTVL1OpticalFlow_create()
        flow = tvl1.calc(prev_gray, curr_gray, None)
        return flow

    @staticmethod
    def _compute_strain(flow):
        u = flow[..., 0].astype(np.float64)
        v = flow[..., 1].astype(np.float64)
        du_dx = cv2.Sobel(u, cv2.CV_64F, 1, 0, ksize=3)
        du_dy = cv2.Sobel(u, cv2.CV_64F, 0, 1, ksize=3)
        dv_dx = cv2.Sobel(v, cv2.CV_64F, 1, 0, ksize=3)
        dv_dy = cv2.Sobel(v, cv2.CV_64F, 0, 1, ksize=3)
        strain = np.sqrt(du_dx ** 2 + du_dy ** 2 + dv_dx ** 2 + dv_dy ** 2)
        return strain

    # --- face-block cropping ---

    @staticmethod
    def _normalize_channel(ch):
        mn, mx = ch.min(), ch.max()
        if mx - mn < 1e-8:
            return np.zeros_like(ch, dtype=np.uint8)
        return ((ch - mn) / (mx - mn) * 255).astype(np.uint8)

    def _extract_face_blocks(self, flow_img, landmarks):
        h, w = flow_img.shape[:2]

        # centre of each facial region from OpenFace 68-point landmarks
        l_eye = np.mean([landmarks[i] for i in range(36, 42)], axis=0)
        r_eye = np.mean([landmarks[i] for i in range(42, 48)], axis=0)
        l_mouth = np.array(landmarks[48])
        r_mouth = np.array(landmarks[54])

        # block radius proportional to inter-eye distance
        eye_dist = np.linalg.norm(l_eye - r_eye)
        radius = max(int(eye_dist / 4), 7)

        centres = [l_eye, l_mouth, r_eye, r_mouth]
        blocks = []
        for cx, cy in centres:
            cx, cy = int(round(cx)), int(round(cy))
            x1 = max(0, cx - radius)
            x2 = min(w, cx + radius)
            y1 = max(0, cy - radius)
            y2 = min(h, cy + radius)
            patch = flow_img[y1:y2, x1:x2]
            patch = cv2.resize(patch, (14, 14), interpolation=cv2.INTER_LINEAR)
            blocks.append(patch)
        return blocks

    @staticmethod
    def _assemble_blocks(blocks):
        top = np.concatenate([blocks[0], blocks[1]], axis=1)
        bottom = np.concatenate([blocks[2], blocks[3]], axis=1)
        return np.concatenate([top, bottom], axis=0)

    # --- build the 4-channel CausalNet input ---

    def _build_causalnet_input(self, prev_frame, curr_frame, landmarks):
        flow = self._compute_flow(prev_frame, curr_frame)
        u, v = flow[..., 0], flow[..., 1]
        strain = self._compute_strain(flow)

        u_norm = self._normalize_channel(u)
        v_norm = self._normalize_channel(v)
        s_norm = self._normalize_channel(strain)

        flow_3ch = np.stack([u_norm, v_norm, s_norm], axis=-1)  # (H, W, 3)
        blocks = self._extract_face_blocks(flow_3ch, landmarks)
        assembled = self._assemble_blocks(blocks)  # (28, 28, 3)

        # single frame → replicate across 4 temporal channels
        tensor = torch.from_numpy(assembled).float().permute(2, 0, 1) / 255.0
        tensor = tensor.unsqueeze(0).unsqueeze(0)  # (1, 1, 3, 28, 28)
        tensor = tensor.repeat(1, 4, 1, 1, 1)  # (1, 4, 3, 28, 28)
        return tensor

    # --- main process() ---

    def process(self, record, selected):
        if self.model is None or self.cap is None:
            return self._stub_output(record)

        # read current video frame
        self.cap.set(cv2.CAP_PROP_POS_FRAMES, record.frame_index)
        ret, frame = self.cap.read()
        if not ret:
            return self._stub_output(record)
        landmarks = selected.get("landmarks_2d", [])
        self.frame_buffer.append((frame, landmarks))

        if len(self.frame_buffer) < 2:
            return self._stub_output(record)

        if len(landmarks) < 68:
            return self._stub_output(record)

        prev_frame = self.frame_buffer[-2][0]
        curr_frame = self.frame_buffer[-1][0]

        try:
            inp = self._build_causalnet_input(prev_frame, curr_frame, landmarks)
            with torch.no_grad():
                logits = self.model(inp.to(self.device))
                probs = F.softmax(logits, dim=1)[0]

            return MEROutput(
                emotion_probs={
                    "negative": float(probs[0]),
                    "positive": float(probs[1]),
                    "surprise": float(probs[2]),
                },
                valence=float(probs[1] - probs[0]),
                arousal=float(probs[2]),
                confidence=float(probs.max().item()),
                timestamp_s=record.timestamp_s,
            )
        except Exception as e:
            logger.warning("MERBlock: inference error at frame %d (%s). Falling back to stub.",
                           record.frame_index, e)
            return self._stub_output(record)
