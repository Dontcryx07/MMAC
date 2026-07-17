import subprocess
from pathlib import Path


def run_openface(video_path: Path, out_dir: Path, binary_path: Path) -> Path:
    """
    Runs OpenFace FeatureExtraction on video_path, writing output to out_dir.
    Returns the path to the produced CSV.
    Raises FileNotFoundError with a clear message if binary_path doesn't exist.
    """
    if not binary_path.exists():
        raise FileNotFoundError(
            f"OpenFace binary not found at expected path: {binary_path}. "
            "Please install OpenFace 2.2 and set the correct binary_path."
        )

    if not video_path.exists():
        raise FileNotFoundError(f"Input video not found: {video_path}")

    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    video_stem = video_path.stem
    expected_csv = out_dir / f"{video_stem}.csv"
    if expected_csv.exists():
        return expected_csv

    cmd = [
        str(binary_path),
        "-f", str(video_path),
        "-out_dir", str(out_dir),
        "-2Dfp", "-pose", "-gaze", "-aus",
        "-no3Dfp",
        "-noMug",
        "-noGazeAngle",
        "-noPDM",
    ]

    result = subprocess.run(cmd, capture_output=True, text=True)
    if result.returncode != 0:
        raise RuntimeError(
            f"OpenFace FeatureExtraction failed with return code {result.returncode}.\n"
            f"stderr: {result.stderr}"
        )

    if not expected_csv.exists():
        raise RuntimeError(
            f"OpenFace finished but no CSV was produced at {expected_csv}. "
            f"stdout: {result.stdout}\nstderr: {result.stderr}"
        )

    return expected_csv
