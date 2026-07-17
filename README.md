# Multimodal Engagement Detection Pipeline — V1

## Overview

Fusion pipeline for **remote photoplethysmography (rPPG)**, **facial action unit / emotion recognition (MER)**, and **macro-action features** from a face video. Designed for the DAiSEE dataset (10-second clips). Built by the Multimodal Affective Computing Group / Affective & Cognitive AI Lab, IIT Ropar.

Current scope: data plumbing that runs OpenFace → parses per-frame features → feeds three block processors (rPPG, MER, macro-action) → maintains rolling history buffers → packages a `FusionState` per frame.

---

## Repository Structure

```
engagement-pipeline/
├── AGENTS.md              # Design principles and architecture
├── V1.md                  # Step-by-step build instructions
├── config/
│   ├── pipeline.yaml      # Buffer sizes, model paths
│   └── block_features.yaml# Per-block required OpenFace fields
├── src/engagement_pipeline/
│   ├── pipeline.py        # Orchestrator: OpenFace → parse → blocks → memory → fusion
│   ├── extraction/        # OpenFace runner + CSV parser
│   ├── schema/            # FrameRecord, BlockOutput variants, FusionState
│   ├── blocks/            # Block interface + rPPG/MER/macro-action implementations
│   ├── memory/            # Fast (10s) + slow (240s) rolling history buffers
│   ├── context/           # Context stub (time of day, subject metadata)
│   └── fusion/            # Fusion state builder
├── scripts/
│   ├── run_on_daisee_sample.py   # Run the full pipeline on a video
│   ├── run_openface_vis.cmd      # Visualize OpenFace output
│   └── visualize_openface.py     # Face landmark overlay script
├── tests/                 # 34 tests, pytest
├── HeartVision/           # Reference rPPG implementation (POS algorithm)
├── models/
│   └── causalnet_weights.pth  # [1.1 GB] Pre-trained CausalNet for MER (not tracked)
├── data/                  # [~32 GB] DAiSEE sample clips (not tracked)
├── output/                # Generated CSVs, fusion states (not tracked)
└── OpenFace_2.2.0_win_x64/ # OpenFace binary (not tracked)
```

---

## Requirements

| Dependency | Version | Used By |
|---|---|---|
| Python | ≥ 3.11 | — |
| OpenFace 2.2 | separate binary | Face feature extraction |
| opencv-contrib-python | ≥ 4.8.0 | Video I/O, optical flow |
| numpy | ≥ 1.24.0 | Signal processing |
| scipy | ≥ 1.11.0 | Bandpass filter, FFT, detrend |
| pandas | ≥ 2.0.0 | CSV parsing |
| pyyaml | ≥ 6.0 | Config files |
| torch | ≥ 2.0.0 | CausalNet inference |
| einops | ≥ 0.6.0 | Tensor operations (CausalNet) |
| pytest | ≥ 7.0 | Tests |

---

## Setup

### 1. Clone

```bash
git clone <repo-url> engagement-pipeline
cd engagement-pipeline
```

### 2. Install OpenFace 2.2

Download from [OpenFace GitHub](https://github.com/TadasBaltrusaitis/OpenFace) and place the `FeatureExtraction` binary in `OpenFace_2.2.0_win_x64/` (or set your own path at runtime).

### 3. Python environment

```bash
# Create virtual environment
python -m venv venv
# or: python3 -m venv venv

# Activate (Windows)
venv\Scripts\activate
# Activate (Linux/Mac)
source venv/bin/activate

# Install dependencies
pip install -r requirements.txt

# Install package in editable mode
pip install -e .
```

### 4. Download the CausalNet model weights

Place `causalnet_weights.pth` (1.1 GB, 3-class emotion classifier) in `models/`. This file is not tracked in git — obtain from your teammate or train your own.

The CausalNet expects a 4-channel (4 temporal frames, 3 color channels, 28×28) input and outputs `[negative, positive, surprise]` softmax probabilities.

---

## Running the Pipeline

### Full pipeline on a single video

```bash
python scripts/run_on_daisee_sample.py \
    --video data/daisee_sample/4100322055.avi \
    --openface OpenFace_2.2.0_win_x64/FeatureExtraction.exe \
    --out-dir output \
    --save-json
```

This will:
1. Run OpenFace `FeatureExtraction` on the video → `output/<video_name>.csv`
2. Parse the CSV into `FrameRecord` objects
3. Run all three blocks on each frame
4. Maintain fast (10s) + slow (240s) rolling history buffers
5. Build a `FusionState` object per frame
6. Optionally save as JSON to `output/fusion_states.json`

### Running tests

```bash
pytest tests/ -v
```

Expected output: **34 passed**.

---

## Pipeline Architecture

```
Input Video
    │
    ▼
┌─────────────────────────┐
│  OpenFace FeatureExtract │  →  CSV (470 cols: landmarks, gaze, pose, AUs)
└─────────┬───────────────┘
          │
          ▼
┌─────────────────────────┐
│  parse_openface_csv()    │  →  list[FrameRecord]
└─────────┬───────────────┘
          │
          ▼
     ┌────┴────┬────┬────┐
     │         │    │    │
     ▼         ▼    ▼    ▼
┌────────┐ ┌────┐ ┌────┐ ┌─────────┐
│rPPG     │ │MER │ │... │ │Context  │
│Block    │ │Blk │ │    │ │Provider │
└───┬────┘ └──┬─┘ └──┬─┘ └───┬─────┘
    │         │      │       │
    ▼         ▼      ▼       ▼
┌──────────────────────────────────┐
│  HistoryStore (fast + slow per   │
│  block: 10s / 240s windows)      │
└──────────────┬───────────────────┘
               │
               ▼
┌──────────────────────────────────┐
│  build_fusion_state()            │
│  → FusionState{ current,         │
│       history_summary, context } │
└──────────────────────────────────┘
```

### Blocks

| Block | Algorithm | Required OpenFace Fields | Output |
|---|---|---|---|
| **rPPG** | POS (Wang et al. 2017) — forehead ROI mean RGB → POS projection → Butterworth BPF → FFT → HR + SNR | `landmarks_2d` | `hr, lf, hf, lf_hf, confidence` |
| **MER** | CausalNet — TV-L1 optical flow → 4 face blocks (eyes/mouth) → 4-channel 28×28 input → 3-class softmax | `landmarks_2d`, `au_intensity`, `au_presence` | `emotion_probs`, `valence`, `arousal` |
| **Macro-Action** | Stub — returns `none` always | `pose_rotation`, `pose_translation`, `landmarks_2d` | `action_label`, `action_confidence` |

### History Buffers

- **Fast buffer** (10 seconds): instantaneous values like HR, confidence
- **Slow buffer** (240 seconds / 4 minutes): frequency-domain values like LF/HF ratio (currently a TODO)

---

## Schema

### FrameRecord (per frame from OpenFace CSV)

| Field | Type | Source |
|---|---|---|
| `frame_index` | `int` | CSV `frame` |
| `timestamp_s` | `float` | CSV `timestamp` |
| `confidence` | `float` | CSV `confidence` |
| `success` | `bool` | CSV `success` |
| `landmarks_2d` | `list[tuple[float,float]]` (68) | CSV `x_0..67, y_0..67` |
| `landmarks_3d` | `list[tuple[float,float,float]]` (68) or `None` | CSV `X/Y/Z_0..67` (if enabled) |
| `pose_translation` | `tuple[float,float,float]` | CSV `pose_Tx/Ty/Tz` |
| `pose_rotation` | `tuple[float,float,float]` | CSV `pose_Rx/Ry/Rz` |
| `gaze_0, gaze_1` | `tuple[float,float,float]` | CSV `gaze_0/1_x/y/z` |
| `gaze_angle` | `tuple[float,float]` | CSV `gaze_angle_x/y` |
| `au_intensity` | `dict[str, float]` | CSV `AU01_r..AU45_r` (17 AUs) |
| `au_presence` | `dict[str, int]` | CSV `AU01_c..AU45_c` (18 AUs) |

### FusionState (output per frame)

```python
@dataclass
class FusionState:
    timestamp_s: float
    current: dict           # {"rppg_block": RPPGOutput, "mer_block": MEROutput, ...}
    history_summary: dict   # {"rppg_block": {"fast": {...}, "slow": {...}}, ...}
    context: dict           # {"time_of_day": null, "subject_age": null, "activity": null}
```

---

## Config Files

### `config/pipeline.yaml`

```yaml
buffer:
  fast_seconds: 10.0
  slow_seconds: 240.0
models:
  mer_model: models/causalnet_weights.pth   # path relative to project root
```

### `config/block_features.yaml`

Controls which `FrameRecord` fields each block receives. Edit this to change what a block sees without touching code:

```yaml
rppg_block:
  required_fields: [landmarks_2d]
mer_block:
  required_fields: [landmarks_2d, au_intensity, au_presence]
macro_action_block:
  required_fields: [pose_rotation, pose_translation, landmarks_2d]
```

---

## Currently Ignored by Git (heavy files)

| Path | Size | Why Ignored |
|---|---|---|
| `venv/` | ~1 GB | Python virtual environment — recreate via `pip install -r requirements.txt` |
| `models/causalnet_weights.pth` | ~1.1 GB | Pre-trained MER model weights — obtain from teammate |
| `OpenFace_2.2.0_win_x64/` | ~493 MB | OpenFace binary — download from [GitHub](https://github.com/TadasBaltrusaitis/OpenFace) |
| `data/` | ~32 GB | DAiSEE dataset — not committed |
| `output/` | ~31 MB | Generated CSVs, aligned faces, fusion state JSON — regenerated by pipeline |
| `__pycache__/` | varies | Python bytecode — auto-generated |
| `*.pth` | varies | Any PyTorch checkpoint files |
| `HeartVision/` | 28 KB | Separate reference project (algorithm already extracted into `rppg_block.py`) |

---

## Known Issues & TODOs

- **rPPG confidence** resets to 0.0 when video frames are exhausted (early-return path in `rppg_block.py`)
- **LF/HF** values are stubbed as 0.0 — proper HRV computation needs Welch PSD on minutes of HR data
- **MER frame index** may be off-by-one (OpenFace uses 1-based, OpenCV uses 0-based)
- **CausalNet temporal channels** are 4 identical copies of a single flow pair (not truly temporal)
- **280 OpenFace eye landmark columns** (`eye_lmk_x/y/X/Y/Z_0..55`) are parsed but unused by any block
- **3D landmarks config mismatch** — `pipeline.yaml` requests `landmarks_3d: true` but `openface_runner.py` passes `-no3Dfp`

---

## Project Status

**V1 complete** — plumbing works. 34 tests pass. Ready for Phase 2 (model-selection router) and Phase 3 (reasoning engine). See `AGENTS.md` for what NOT to build yet.
