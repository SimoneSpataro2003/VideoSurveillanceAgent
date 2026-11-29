from __future__ import annotations

import cv2
import numpy as np


def read_source_frame(*, video_path: str, frame_id: int) -> np.ndarray:
    if frame_id < 0:
        raise ValueError("Frame ID cannot be negative")
    capture = cv2.VideoCapture(video_path)
    if not capture.isOpened():
        capture.release()
        raise RuntimeError(f"OpenCV cannot reopen video: {video_path}")
    try:
        if not capture.set(cv2.CAP_PROP_POS_FRAMES, frame_id):
            raise RuntimeError(f"OpenCV cannot seek to frame_id={frame_id} in {video_path}")
        ok, frame = capture.read()
        if not ok:
            raise RuntimeError(f"OpenCV cannot read frame_id={frame_id} from {video_path}")
    finally:
        capture.release()
    return frame


def save_source_frame(*, video_path: str, frame_id: int, output_path: str) -> None:
    frame = read_source_frame(video_path=video_path, frame_id=frame_id)
    if not cv2.imwrite(output_path, frame):
        raise OSError(f"Could not write video frame to {output_path}")
