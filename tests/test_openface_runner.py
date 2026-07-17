import pytest
from pathlib import Path
from engagement_pipeline.extraction.openface_runner import run_openface


def test_raises_on_missing_binary():
    fake_binary = Path("C:/nonexistent/FeatureExtraction.exe")
    fake_video = Path("C:/nonexistent/video.avi")
    with pytest.raises(FileNotFoundError, match="OpenFace binary not found"):
        run_openface(fake_video, Path("out"), fake_binary)


def test_raises_on_missing_video(tmp_path):
    fake_binary = tmp_path / "FeatureExtraction.exe"
    fake_binary.write_text("")
    fake_video = Path("C:/nonexistent/video.avi")
    with pytest.raises(FileNotFoundError, match="Input video not found"):
        run_openface(fake_video, tmp_path, fake_binary)
