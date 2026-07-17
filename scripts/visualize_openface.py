"""
Visualize OpenFace output overlays on a video.
Reads the already-extracted CSV and displays frame-by-frame.

Usage:
    python scripts/visualize_openface.py --video data/daisee_sample/4100292088.avi --csv output/4100292088.csv
    python scripts/visualize_openface.py --video data/daisee_sample/4100322055.avi --csv output/4100322055.csv
"""

import argparse
import sys
from pathlib import Path

import cv2
import numpy as np


def parse_args():
    parser = argparse.ArgumentParser(description="Visualize OpenFace output overlays on video")
    parser.add_argument("--video", type=Path, required=True)
    parser.add_argument("--csv", type=Path, required=True)
    return parser.parse_args()


def read_csv(csv_path):
    import pandas as pd
    df = pd.read_csv(csv_path, skipinitialspace=True)
    df.columns = df.columns.str.strip()
    return df


def get_pts(row, prefix, n):
    xs = [float(row.get(f"{prefix}_{i}", 0.0)) for i in range(n)]
    ys = [float(row.get(f"y_{i}", 0.0)) if prefix == "x" else float(row.get(f"{prefix}_{i}", 0.0)) for i in range(n)]
    return np.column_stack([xs, ys]).astype(np.int32)


def get_landmarks_2d(row):
    xs = np.array([float(row.get(f"x_{i}", 0.0)) for i in range(68)])
    ys = np.array([float(row.get(f"y_{i}", 0.0)) for i in range(68)])
    return np.column_stack([xs, ys]).astype(np.int32)


def get_nose_tip(pts):
    return tuple(pts[30].tolist())


def get_eye_centers(pts):
    left_eye = pts[36:42].mean(axis=0).astype(int)
    right_eye = pts[42:48].mean(axis=0).astype(int)
    return tuple(left_eye.tolist()), tuple(right_eye.tolist())


def draw_landmarks(frame, pts):
    FACIAL_SECTIONS = [
        list(range(0, 17)),
        list(range(17, 22)),
        list(range(22, 27)),
        list(range(27, 31)),
        list(range(31, 36)),
        list(range(36, 42)),
        list(range(42, 48)),
        list(range(48, 60)),
        list(range(60, 68)),
    ]
    for section in FACIAL_SECTIONS:
        for i in range(len(section) - 1):
            p1 = tuple(pts[section[i]].tolist())
            p2 = tuple(pts[section[i + 1]].tolist())
            cv2.line(frame, p1, p2, (0, 255, 0), 1)
    for p in pts:
        cv2.circle(frame, tuple(p.tolist()), 2, (0, 255, 0), -1)

    cv2.circle(frame, tuple(pts[30].tolist()), 4, (0, 255, 255), -1)


def draw_pose_axes(frame, row, origin):
    """Draw head pose axes from rotation angles (in radians)."""
    rx = float(row.get("pose_Rx", 0.0))  # pitch
    ry = float(row.get("pose_Ry", 0.0))  # yaw
    rz = float(row.get("pose_Rz", 0.0))  # roll

    sin_p, cos_p = np.sin(rx), np.cos(rx)
    sin_y, cos_y = np.sin(ry), np.cos(ry)
    sin_r, cos_r = np.sin(rz), np.cos(rz)

    R = np.array([
        [cos_y * cos_p, cos_y * sin_p * sin_r - sin_y * cos_r, cos_y * sin_p * cos_r + sin_y * sin_r],
        [sin_y * cos_p, sin_y * sin_p * sin_r + cos_y * cos_r, sin_y * sin_p * cos_r - cos_y * sin_r],
        [-sin_p, cos_p * sin_r, cos_p * cos_r],
    ])

    length = 40
    axes = np.array([[length, 0, 0], [0, -length, 0], [0, 0, length]])
    axes_2d = axes @ R.T

    ox, oy = origin
    colors = [(0, 0, 255), (0, 255, 0), (255, 0, 0)]
    labels = ["X", "Y", "Z"]
    for i in range(3):
        ep = (int(ox + axes_2d[i, 0]), int(oy + axes_2d[i, 1]))
        cv2.arrowedLine(frame, (ox, oy), ep, colors[i], 2, tipLength=0.2)
        cv2.putText(frame, labels[i], (ep[0] + 5, ep[1] + 5), cv2.FONT_HERSHEY_SIMPLEX, 0.5, colors[i], 1)


def draw_gaze(frame, row, left_eye, right_eye):
    """Draw gaze direction vectors from each eye center."""
    for eye_center, gx_key, gy_key, gz_key, color in [
        (left_eye, "gaze_0_x", "gaze_0_y", "gaze_0_z", (255, 255, 0)),
        (right_eye, "gaze_1_x", "gaze_1_y", "gaze_1_z", (255, 0, 255)),
    ]:
        gx = float(row.get(gx_key, 0.0))
        gy = float(row.get(gy_key, 0.0))
        gz = float(row.get(gz_key, 0.0))
        norm = np.sqrt(gx * gx + gy * gy + gz * gz)
        if norm > 0:
            length = 40
            dx, dy = gx / norm * length, gy / norm * length
            ep = (int(eye_center[0] + dx), int(eye_center[1] + dy))
            cv2.arrowedLine(frame, eye_center, ep, color, 2, tipLength=0.2)


def draw_au_panel(frame, row):
    aus = [(k, float(v)) for k, v in row.items() if k.startswith("AU") and k.endswith("_r")]
    active = [(k, v) for k, v in aus if v > 0.3]
    lines = []
    if active:
        lines.append("AU int.: " + ", ".join(f"{k}={v:.2f}" for k, v in active[:6]))
    for k in ["AU01_c", "AU02_c", "AU04_c", "AU05_c", "AU06_c", "AU07_c",
              "AU09_c", "AU10_c", "AU12_c", "AU14_c", "AU15_c", "AU17_c",
              "AU20_c", "AU23_c", "AU25_c", "AU26_c", "AU28_c", "AU45_c"]:
        val = int(float(row.get(k, 0)))
        if val:
            lines.append(f"{k}={val}")
    for i, line in enumerate(lines[:4]):
        cv2.putText(frame, line, (10, 25 + i * 20), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 255, 255), 1)


def main():
    args = parse_args()
    if not args.video.exists():
        print(f"ERROR: Video not found: {args.video}")
        sys.exit(1)
    if not args.csv.exists():
        print(f"ERROR: CSV not found: {args.csv}")
        sys.exit(1)

    df = read_csv(args.csv)
    cap = cv2.VideoCapture(str(args.video))
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

    print(f"Video: {args.video.name} ({total} frames @ {fps:.1f} fps)")
    print(f"CSV:   {args.csv.name} ({len(df)} rows)")
    print("Controls: ESC/q=quit  SPACE=pause  f=fast-forward  r=rewind")

    paused = True
    fi = 0
    looping = True
    while looping:
        cap.set(cv2.CAP_PROP_POS_FRAMES, fi)
        ret, frame = cap.read()
        if not ret:
            fi = 0
            continue

        row = df.iloc[fi]
        h, w = frame.shape[:2]

        pts = get_landmarks_2d(row)
        draw_landmarks(frame, pts)

        nose = get_nose_tip(pts)
        draw_pose_axes(frame, row, nose)

        left_eye, right_eye = get_eye_centers(pts)
        draw_gaze(frame, row, left_eye, right_eye)

        draw_au_panel(frame, row)

        conf = float(row.get("confidence", 0.0))
        suc = int(row.get("success", 0))
        cv2.putText(frame, f"Frame {fi}/{total}  conf={conf:.2f}  face={'Y' if suc else 'N'}",
                    (10, h - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
        if paused:
            cv2.putText(frame, "PAUSED (SPACE=play)", (w // 2 - 100, 30),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2)

        cv2.imshow("OpenFace Visualization — ESC/q=quit  SPACE=play/pause  f=fast-forward  r=rewind", frame)
        key = cv2.waitKey(1 if not paused else 0) & 0xFF

        if key in (27, ord("q")):
            looping = False
            break
        elif key == ord(" "):
            paused = not paused
        elif key == ord("f"):
            fi = min(fi + 30, total - 1)
        elif key == ord("r"):
            fi = max(fi - 30, 0)

        if not paused:
            fi += 1
            if fi >= total:
                fi = 0

    cap.release()
    cv2.destroyAllWindows()
    print("Done.")


if __name__ == "__main__":
    main()
