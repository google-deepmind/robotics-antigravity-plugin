# Copyright 2026 Google LLC
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     https://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
"""Reads and writes short RGB videos with OpenCV, or mediapy as a fallback.

Writes H.264 (`avc1`) first so clips play in QuickTime, Safari, and
Chromium/Electron players, falling back to `mp4v` and then `mediapy` (which
needs `ffmpeg` on the PATH) when a codec is unavailable.
"""

from __future__ import annotations

from collections.abc import Sequence
import os
import tempfile

import cv2
import numpy as np


def _has_cv2_video() -> bool:
  return hasattr(cv2, "VideoWriter") and hasattr(cv2, "VideoCapture")


def read_video(path: str) -> tuple[list[np.ndarray], float]:
  """Returns the RGB frames and the frame rate of a video file."""
  if _has_cv2_video():
    cap = cv2.VideoCapture(path)
    if not cap.isOpened():
      raise ValueError(f"cannot open video {path}")
    fps = cap.get(cv2.CAP_PROP_FPS) or 24.0
    frames = []
    while True:
      ok, frame = cap.read()
      if not ok:
        break
      frames.append(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
    cap.release()
  else:
    import mediapy  # pylint: disable=g-import-not-at-top

    video = mediapy.read_video(path)
    fps = float(video.metadata.fps or 24.0)
    frames = [np.asarray(f) for f in video]
  if not frames:
    raise ValueError(f"video {path} has no frames")
  return frames, float(fps)


def write_video(path: str, frames: Sequence[np.ndarray], fps: float) -> None:
  """Writes RGB frames (even width and height) to an .mp4 file."""
  h, w = frames[0].shape[:2]
  if _has_cv2_video():
    out_dir = os.path.dirname(os.path.abspath(path))
    suffix = os.path.splitext(path)[1] or ".mp4"
    for codec in ("avc1", "mp4v"):
      # AVAssetWriter on macOS fails if the target path already exists; stage in
      # a private temporary directory so the path is fresh without a TOCTOU race
      # in shared output directories.
      with tempfile.TemporaryDirectory(dir=out_dir) as tmp_dir:
        tmp_path = os.path.join(tmp_dir, f"out{suffix}")
        writer = cv2.VideoWriter(
            tmp_path, cv2.VideoWriter_fourcc(*codec), float(fps), (w, h)
        )
        ok = writer.isOpened()
        if ok:
          for frame in frames:
            if writer.write(cv2.cvtColor(frame, cv2.COLOR_RGB2BGR)) is False:
              ok = False
              break
        writer.release()
        if ok and os.path.exists(tmp_path) and os.path.getsize(tmp_path) > 0:
          os.replace(tmp_path, path)
          return
  import mediapy  # pylint: disable=g-import-not-at-top

  mediapy.write_video(path, np.asarray(frames), fps=float(fps))


def write_image(path: str, image: np.ndarray) -> None:
  """Writes an RGB image to a .png or .jpg file."""
  if not cv2.imwrite(path, cv2.cvtColor(image, cv2.COLOR_RGB2BGR)):
    raise ValueError(f"cannot write image {path}")
