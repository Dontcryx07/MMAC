import logging
from collections import deque
from pathlib import Path

import cv2
import numpy as np
from scipy.signal import butter, detrend, filtfilt

from engagement_pipeline.blocks.base import Block
from engagement_pipeline.schema.block_output import RPPGOutput

logger = logging.getLogger(__name__)

# Physiological constants (from HeartVision / POS algorithm)
HR_LOW_HZ = 0.75
HR_HIGH_HZ = 3.33
WINDOW_SEC = 10.0
MIN_BUFFER_SEC = 3.0       # allow first HR estimate after this many seconds
HR_UPDATE_EVERY_SEC = 0.5
SNR_THRESHOLD = 3.5


def bandpass_filter(signal: np.ndarray, fps: float) -> np.ndarray:
    """4th-order Butterworth bandpass clamped to the physiological HR band."""
    nyq = fps / 2.0
    low_n = max(HR_LOW_HZ / nyq, 1e-4)
    high_n = min(HR_HIGH_HZ / nyq, 1 - 1e-4)
    b, a = butter(4, [low_n, high_n], btype="band")
    return filtfilt(b, a, signal)


def pos_wang(rgb_signal: np.ndarray, fps: float) -> np.ndarray:
    """
    Plane-Orthogonal-to-Skin (POS) algorithm.
    Wang, W. et al. (2017). IEEE Transactions on Biomedical Engineering.
    Adapted from HeartVision (main.py).

    Args:
        rgb_signal: (N, 3) — mean RGB value per frame
        fps: frames per second
    Returns:
        Detrended and bandpass-filtered rPPG waveform, shape (N,)
    """
    C = rgb_signal.T.astype(float)
    mean_C = np.mean(C, axis=1, keepdims=True)
    mean_C[mean_C == 0] = 1e-9
    C_n = C / mean_C - 1.0

    X = C_n[1] - C_n[2]
    Y = C_n[1] + C_n[2] - 2.0 * C_n[0]
    std_y = np.std(Y)
    alpha = np.std(X) / (std_y if std_y > 1e-9 else 1e-9)
    h = detrend(X + alpha * Y)

    if len(h) >= int(fps * 2):
        h = bandpass_filter(h, fps)
    return h


def estimate_hr_and_snr(waveform: np.ndarray, fps: float) -> tuple[float, float]:
    """
    FFT-based HR estimation with spectral SNR.
    SNR = peak_magnitude / mean_magnitude in the HR band.
    Adapted from HeartVision (main.py).

    Returns:
        (heart_rate_bpm, snr)
    """
    n = len(waveform)
    if n < 3:
        return 0.0, 0.0
    freqs = np.fft.rfftfreq(n, d=1.0 / fps)
    fft_mag = np.abs(np.fft.rfft(waveform * np.hanning(n)))

    mask = (freqs >= HR_LOW_HZ) & (freqs <= HR_HIGH_HZ)
    if not np.any(mask):
        return 0.0, 0.0

    mag_band = fft_mag[mask]
    peak_idx = np.argmax(mag_band)
    peak_freq = freqs[mask][peak_idx]
    snr = mag_band[peak_idx] / (np.mean(mag_band) + 1e-9)
    return round(peak_freq * 60.0, 1), round(float(snr), 2)


def _landmarks_to_forehead_bbox(
    landmarks: list[tuple[float, float]], frame_w: int
) -> tuple[int, int, int, int]:
    """
    Converts 68-point OpenFace landmarks to a forehead bounding box.
    Landmarks 17–26 are eyebrow arcs; forehead sits above them.
    Adapted from HeartVision (main.py).

    Returns (y1, y2, x1, x2) where y1 is top, y2 is brow line.
    """
    xs = np.array([p[0] for p in landmarks])
    ys = np.array([p[1] for p in landmarks])
    brow_y = int(np.min(ys[17:27]))
    brow_x_min = int(np.min(xs[17:27]))
    brow_x_max = int(np.max(xs[17:27]))
    fh_h = int((brow_x_max - brow_x_min) * 0.4)

    y1 = max(0, brow_y - fh_h)
    x1 = max(0, brow_x_min)
    x2 = min(frame_w, brow_x_max)
    return y1, brow_y, x1, x2


def extract_mean_rgb_from_landmarks(
    frame: np.ndarray, landmarks: list
) -> np.ndarray | None:
    """
    Given a video frame and 68-point landmarks (list of (x,y) tuples),
    extracts the forehead ROI and returns mean (R, G, B).
    Returns None if landmarks are insufficient or frame is invalid.
    """
    if len(landmarks) < 68 or frame is None or frame.size == 0:
        return None
    try:
        y1, y2, x1, x2 = _landmarks_to_forehead_bbox(landmarks, frame.shape[1])
        roi = frame[y1:y2, x1:x2]
        if roi.size == 0:
            return None
        roi_rgb = cv2.cvtColor(cv2.resize(roi, (64, 64)), cv2.COLOR_BGR2RGB)
        mean_rgb = np.mean(roi_rgb.reshape(-1, 3), axis=0)
        return mean_rgb
    except Exception:
        return None


class RPPGBlock(Block):
    """
    Real rPPG estimation block using the POS algorithm (Wang et al., 2017).
    Adapted from HeartVision.

    Accumulates mean RGB from the forehead ROI (computed via OpenFace 68-point
    landmarks) across frames and estimates HR (+ spectral SNR) via FFT on the
    POS-projected waveform.

    REQUIRED_FIELDS: ["landmarks_2d"]

    Stub/fallback: returns zero-valued RPPGOutput when no video_path is provided
    or when landmarks / frames are unavailable.
    """

    REQUIRED_FIELDS = ["landmarks_2d"]

    def __init__(self, config_path=None, video_path=None):
        super().__init__(config_path)
        self.video_path = Path(video_path) if video_path else None
        self.cap = None
        self.fps = 30.0
        self._init_video()

        window_size = int(WINDOW_SEC * self.fps)
        self.rgb_buffer: deque[np.ndarray] = deque(maxlen=window_size)
        self.min_buffer = int(MIN_BUFFER_SEC * self.fps)
        self.update_every = max(1, int(HR_UPDATE_EVERY_SEC * self.fps))

        self._hr_bpm = 0.0
        self._snr = 0.0
        self._frame_count = 0
        self._last_hr_frame = -int(self.update_every)

    def _init_video(self):
        if self.video_path and self.video_path.exists():
            self.cap = cv2.VideoCapture(str(self.video_path))
            self.fps = self.cap.get(cv2.CAP_PROP_FPS) or 30.0
            logger.info(
                "RPPGBlock: opened video %s (fps=%.1f)", self.video_path, self.fps
            )
        else:
            logger.warning(
                "RPPGBlock: no video path provided — block will produce fallback output"
            )

    def process(self, record, selected: dict) -> RPPGOutput:
        if self.cap is None:
            return RPPGOutput(
                hr=0.0, lf=0.0, hf=0.0, lf_hf=0.0,
                confidence=0.0, timestamp_s=record.timestamp_s,
            )

        landmarks = selected.get("landmarks_2d", [])

        # OpenFace CSV uses 1-based frame indexing; VideoCapture uses 0-based
        target = max(0, record.frame_index - 1)
        self.cap.set(cv2.CAP_PROP_POS_FRAMES, target)
        ret, frame = self.cap.read()
        if not ret or frame is None:
            return RPPGOutput(
                hr=self._hr_bpm, lf=0.0, hf=0.0, lf_hf=0.0,
                confidence=0.0, timestamp_s=record.timestamp_s,
            )

        mean_rgb = extract_mean_rgb_from_landmarks(frame, landmarks)
        if mean_rgb is not None:
            self.rgb_buffer.append(mean_rgb)

        self._frame_count += 1

        if (
            len(self.rgb_buffer) >= self.min_buffer
            and (self._frame_count - self._last_hr_frame) >= self.update_every
        ):
            waveform = pos_wang(np.array(self.rgb_buffer), self.fps)
            hr_bpm, snr = estimate_hr_and_snr(waveform, self.fps)
            if hr_bpm > 0:
                self._hr_bpm = hr_bpm
                self._snr = snr
            self._last_hr_frame = self._frame_count

        confidence = min(max((self._snr - 1.0) / 4.0, 0.0), 1.0) if self._snr > 0 else 0.0

        # TODO: proper LF/HF computation requires Welch PSD on minutes of HR data
        # (slow buffer, not the 10 s POS window). Leaving as 0.0 for V1.
        return RPPGOutput(
            hr=self._hr_bpm,
            lf=0.0,
            hf=0.0,
            lf_hf=0.0,
            confidence=confidence,
            timestamp_s=record.timestamp_s,
        )
