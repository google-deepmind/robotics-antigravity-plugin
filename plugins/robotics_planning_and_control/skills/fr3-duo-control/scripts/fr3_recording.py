# Copyright 2026 Google LLC
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Thread-safe 2x2 mosaic video and JSONL episode recorder for FR3 Duo."""

from __future__ import annotations

from collections.abc import Mapping
import contextlib
import dataclasses
import importlib
import json
import math
import pathlib
import shutil
import subprocess
import threading
import time
from typing import Any
import warnings

import fr3_camera_controller
import numpy as np

try:
  cv2: Any = importlib.import_module("cv2")
except ImportError:
  cv2 = None

__all__ = [
    "EpisodeRecorder",
    "EpisodeSummary",
    "MosaicVideoSummary",
    "MosaicVideoWriter",
    "open_mp4_writer",
    "save_rgb_png",
]


def _require_cv2() -> Any:
  if cv2 is None:
    raise ImportError("opencv-python (cv2) is required for video/PNG I/O.")
  return cv2


def save_rgb_png(rgb: np.ndarray, out_path: str | pathlib.Path) -> None:
  """Saves an `(H, W, 3)` uint8 RGB image to `out_path` via OpenCV."""
  cv2_mod = _require_cv2()
  target = pathlib.Path(out_path)
  target.parent.mkdir(parents=True, exist_ok=True)
  bgr = cv2_mod.cvtColor(
      np.ascontiguousarray(rgb, dtype=np.uint8), cv2_mod.COLOR_RGB2BGR
  )
  if not cv2_mod.imwrite(str(target), bgr):
    raise RuntimeError(f"cv2.imwrite failed for {target}")


class _FfmpegPipeVideoWriter:
  """Minimal `cv2.VideoWriter`-compatible MP4 writer backed by `ffmpeg`."""

  def __init__(
      self,
      ffmpeg_bin: str,
      mp4_path: pathlib.Path,
      width: int,
      height: int,
      fps: float,
  ) -> None:
    self._width = int(width)
    self._height = int(height)
    self._proc: subprocess.Popen[bytes] | None = subprocess.Popen(
        [
            ffmpeg_bin,
            "-y",
            "-loglevel",
            "error",
            "-f",
            "rawvideo",
            "-vcodec",
            "rawvideo",
            "-pix_fmt",
            "bgr24",
            "-s",
            f"{self._width}x{self._height}",
            "-r",
            f"{float(fps):g}",
            "-i",
            "-",
            "-an",
            "-vcodec",
            "mpeg4",
            "-pix_fmt",
            "yuv420p",
            str(mp4_path),
        ],
        stdin=subprocess.PIPE,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )

  def isOpened(self) -> bool:  # pylint: disable=invalid-name
    """Returns whether the backing `ffmpeg` subprocess is still running."""
    return self._proc is not None and self._proc.poll() is None

  def write(self, bgr: np.ndarray) -> None:
    """Writes one `(H, W, 3)` uint8 BGR frame to `ffmpeg` stdin."""
    if not self.isOpened() or self._proc is None or self._proc.stdin is None:
      raise RuntimeError("ffmpeg MP4 writer is closed")
    arr = np.ascontiguousarray(bgr, dtype=np.uint8)
    if arr.shape != (self._height, self._width, 3):
      raise ValueError(
          f"Expected BGR frame {(self._height, self._width, 3)}, got"
          f" {arr.shape}"
      )
    self._proc.stdin.write(arr.tobytes())

  def release(self) -> None:
    """Closes `ffmpeg` stdin and waits for MP4 finalization."""
    proc = self._proc
    self._proc = None
    if proc is None:
      return
    if proc.stdin is not None:
      with contextlib.suppress(OSError):
        proc.stdin.close()
    try:
      proc.wait(timeout=10.0)
    except subprocess.TimeoutExpired:
      proc.kill()
      proc.wait(timeout=5.0)


def open_mp4_writer(
    mp4_path: str | pathlib.Path, width: int, height: int, fps: float
) -> Any:
  """Opens an MP4 writer via `cv2.VideoWriter`, falling back to `ffmpeg`."""
  w, h = int(width), int(height)
  fps_val = _validate_fps(fps)
  if w <= 0 or h <= 0:
    raise ValueError(f"MP4 resolution must be positive, got {(w, h)}")
  target = pathlib.Path(mp4_path)
  target.parent.mkdir(parents=True, exist_ok=True)
  if (
      cv2 is not None
      and hasattr(cv2, "VideoWriter")
      and hasattr(cv2, "VideoWriter_fourcc")
  ):
    for fourcc in ("mp4v", "avc1"):
      writer = cv2.VideoWriter(
          str(target),
          cv2.VideoWriter_fourcc(*fourcc),
          fps_val,
          (w, h),
      )
      if writer.isOpened():
        return writer
      writer.release()
  ffmpeg_bin = shutil.which("ffmpeg")
  if ffmpeg_bin:
    writer = _FfmpegPipeVideoWriter(ffmpeg_bin, target, w, h, fps_val)
    if writer.isOpened():
      return writer
    writer.release()
  raise RuntimeError(
      f"Failed to open MP4 writer for {target} "
      "(cv2.VideoWriter unavailable/failed and ffmpeg not found)"
  )


@dataclasses.dataclass(frozen=True)
class MosaicVideoSummary:
  """Summary of an encoded 2x2 contact-sheet MP4."""

  mp4_path: str | None
  frame_count: int
  resolution: tuple[int, int]


@dataclasses.dataclass(frozen=True)
class EpisodeSummary:
  """Manifest written to `episode_summary.json` when recording stops."""

  mode: str
  dry_run: bool
  fps: float
  resolution: tuple[int, int]
  frame_count: int
  state_sample_count: int
  duration_s: float
  phases: tuple[str, ...]
  z_table_m: float
  mp4_path: str | None
  jsonl_path: str
  error: str | None = None


def _validate_fps(fps: float) -> float:
  val = float(fps)
  if not math.isfinite(val) or val <= 0.0:
    raise ValueError(f"fps must be finite and > 0, got {fps!r}")
  return val


class MosaicVideoWriter:
  """Lazily initialized 2x2 contact-sheet MP4 writer."""

  def __init__(
      self, mp4_path: str | pathlib.Path, *, fps: float = 10.0
  ) -> None:
    """Configures MP4 output path and FPS without opening the codec yet."""
    self.fps = _validate_fps(fps)
    self.mp4_path = pathlib.Path(mp4_path)
    self._writer: Any = None
    self.frame_count = 0
    self.resolution: tuple[int, int] = (0, 0)

  def write_batch(
      self,
      frames: Mapping[str, fr3_camera_controller.CameraFrame | np.ndarray],
  ) -> tuple[int, np.ndarray]:
    """Renders a 2x2 RGB mosaic from `frames` and appends it to the MP4."""
    mosaic_rgb = fr3_camera_controller.render_contact_sheet(frames)
    h, w = int(mosaic_rgb.shape[0]), int(mosaic_rgb.shape[1])
    if self._writer is None:
      self._writer = open_mp4_writer(self.mp4_path, w, h, self.fps)
      self.resolution = (w, h)
    self._writer.write(np.ascontiguousarray(mosaic_rgb[:, :, ::-1]))
    idx = self.frame_count
    self.frame_count += 1
    return idx, mosaic_rgb

  def close(self) -> MosaicVideoSummary:
    """Releases the underlying MP4 writer and returns its summary."""
    if self._writer is not None:
      try:
        self._writer.release()
      finally:
        self._writer = None
    return MosaicVideoSummary(
        mp4_path=str(self.mp4_path) if self.frame_count > 0 else None,
        frame_count=self.frame_count,
        resolution=self.resolution,
    )


class EpisodeRecorder:
  """Thread-safe background/event-driven episode recorder for `Fr3DuoRobot`.

  Background ticks read `robot.get_latest_state_snapshot()` (lock-free atomic
  reference) and acquire only the robot's camera lock, never touching FCI arm
  workers or Robotiq serial handles off the main thread.
  """

  def __init__(
      self,
      robot: Any,
      output_dir: str | pathlib.Path,
      *,
      fps: float = 10.0,
      width: int = 1280,
      height: int = 720,
      phase: str = "episode",
  ) -> None:
    """Initializes recorder configuration without opening output files."""
    self._fps = _validate_fps(fps)
    self._robot = robot
    self._output_dir = pathlib.Path(output_dir)
    self._width, self._height = int(width), int(height)
    self._phase = str(phase)
    self._mp4_path = self._output_dir / "episode_mosaic.mp4"
    self._jsonl_path = self._output_dir / "episode_frames.jsonl"
    self._summary_path = self._output_dir / "episode_summary.json"
    self._lock = threading.Lock()
    self._stop_event = threading.Event()
    self._thread: threading.Thread | None = None
    self._mosaic_writer: MosaicVideoWriter | None = None
    self._jsonl_file: Any = None
    self._started = False
    self._stopped = False
    self._start_mono_s = 0.0
    self._state_samples = 0
    self._phases: list[str] = []
    self._error: str | None = None
    self._summary: EpisodeSummary | None = None

  @property
  def output_dir(self) -> pathlib.Path:
    """Episode output directory."""
    return self._output_dir

  @property
  def is_recording(self) -> bool:
    """True while the recorder is active and not yet stopped."""
    with self._lock:
      return self._started and not self._stopped

  @property
  def summary(self) -> EpisodeSummary | None:
    """Finalized `EpisodeSummary` after `stop()`, or `None` before stopping."""
    with self._lock:
      return self._summary

  def start(self) -> EpisodeRecorder:
    """Starts the background capture thread and opens episode output files."""
    with self._lock:
      if self._stopped:
        raise RuntimeError("Cannot restart a stopped EpisodeRecorder.")
      if self._started:
        return self
    self._robot._register_active_recorder(self)  # pylint: disable=protected-access
    try:
      if (
          self._robot._connected  # pylint: disable=protected-access
          or self._robot.mode == "sim"
          or self._robot.dry_run
      ):
        self._robot.read_state()
      with self._lock:
        self._output_dir.mkdir(parents=True, exist_ok=True)
        self._jsonl_file = self._jsonl_path.open("w", encoding="utf-8")
        self._mosaic_writer = MosaicVideoWriter(self._mp4_path, fps=self._fps)
        self._start_mono_s = time.monotonic()
        self._phases = [self._phase]
        self._stop_event.clear()
        self._started = True
        self._thread = threading.Thread(
            target=self._worker_loop, name="fr3_episode_recorder", daemon=True
        )
        self._thread.start()
    except Exception:
      self._cleanup_failed_start()
      raise
    return self

  def _cleanup_failed_start(self) -> None:
    """Releases handles and unregisters the recorder after a failed start."""
    self._stop_event.set()
    with self._lock:
      thread = self._thread
    if thread is not None and thread.is_alive():
      thread.join(timeout=5.0)
    self._robot._unregister_active_recorder(self)  # pylint: disable=protected-access
    with self._lock:
      self._thread = None
      self._started = False
      for handle in (self._mosaic_writer, self._jsonl_file):
        if handle is not None:
          with contextlib.suppress(Exception):
            handle.close()
      self._mosaic_writer, self._jsonl_file = None, None

  def __enter__(self) -> EpisodeRecorder:
    return self.start()

  def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
    self.stop()

  def set_phase(self, phase: str) -> None:
    """Updates the active episode phase label for subsequent samples."""
    name = str(phase)
    with self._lock:
      self._phase = name
      if name not in self._phases:
        self._phases.append(name)

  def _write_row_unlocked(
      self,
      frame_index: int | None,
      event: str,
      phase_name: str,
      snapshot: Any,
      cam_timestamps: Mapping[str, float],
      now_s: float,
  ) -> dict[str, Any]:
    """Serializes and flushes one JSONL row while holding `self._lock`."""
    if phase_name not in self._phases:
      self._phases.append(phase_name)
    row = {
        "frame_index": frame_index,
        "elapsed_s": round(max(0.0, now_s - self._start_mono_s), 6),
        "timestamp_s": float(now_s),
        "phase": phase_name,
        "event": str(event),
        "state_16d": [float(x) for x in snapshot.state_16d],
        "camera_timestamps": {
            str(k): float(v) for k, v in cam_timestamps.items()
        },
    }
    self._jsonl_file.write(json.dumps(row) + "\n")
    self._jsonl_file.flush()
    self._state_samples += 1
    return row

  def log_state(
      self, event: str = "state", phase: str | None = None
  ) -> dict[str, Any] | None:
    """Logs one synchronized state event row using the latest robot snapshot."""
    snap = self._robot.get_latest_state_snapshot()
    now_s = time.monotonic()
    with self._lock:
      if not self._started or self._stopped or self._jsonl_file is None:
        return None
      p_name = self._phase if phase is None else str(phase)
      return self._write_row_unlocked(None, event, p_name, snap, {}, now_s)

  def _capture_and_log_tick(self) -> None:
    """Captures one camera batch and appends a synchronized MP4 + JSONL tick."""
    # pylint: disable-next=protected-access
    frames, cam_ts = self._robot._capture_recording_frames(
        width=self._width, height=self._height
    )
    snap = self._robot.get_latest_state_snapshot()
    now_s = time.monotonic()
    with self._lock:
      if not self._started or self._stopped or self._jsonl_file is None:
        return
      frame_idx: int | None = None
      if self._mosaic_writer is not None:
        frame_idx, _ = self._mosaic_writer.write_batch(frames)
      self._write_row_unlocked(
          frame_idx, "tick", self._phase, snap, cam_ts, now_s
      )

  def _worker_loop(self) -> None:
    """Runs background frame capture until stopped, closing thread GL on exit."""
    period_s = 1.0 / self._fps
    try:
      while not self._stop_event.is_set():
        t0 = time.monotonic()
        try:
          self._capture_and_log_tick()
        except Exception as exc:  # pylint: disable=broad-exception-caught
          err_msg = f"{type(exc).__name__}: {exc}"
          emit = False
          with self._lock:
            if self._error is None:
              self._error = err_msg
              emit = True
          if emit:
            warnings.warn(
                f"EpisodeRecorder background loop stopped: {err_msg}",
                RuntimeWarning,
                stacklevel=2,
            )
          break
        if self._stop_event.wait(max(0.0, period_s - (time.monotonic() - t0))):
          break
    finally:
      close_fn = getattr(self._robot, "close_thread_renderer", None)
      if callable(close_fn):
        close_fn()

  def stop(self) -> EpisodeSummary:
    """Stops recording, finalizes MP4/JSONL/summary, and returns summary."""
    with self._lock:
      if self._stopped and self._summary is not None:
        return self._summary
      if not self._started:
        raise RuntimeError("EpisodeRecorder was never started.")
      self._stop_event.set()
      thread = self._thread
    if (
        thread is not None
        and thread.is_alive()
        and thread is not threading.current_thread()
    ):
      thread.join(timeout=5.0)
    try:
      with self._lock:
        need_final = (
            self._error is None
            and self._mosaic_writer is not None
            and self._mosaic_writer.frame_count == 0
        )
      if need_final:
        try:
          self._capture_and_log_tick()
        except Exception as exc:  # pylint: disable=broad-exception-caught
          with self._lock:
            self._error = self._error or f"{type(exc).__name__}: {exc}"
      with self._lock:
        self._stopped = True
        video = MosaicVideoSummary(None, 0, (0, 0))
        try:
          if self._mosaic_writer is not None:
            try:
              video = self._mosaic_writer.close()
            except Exception as exc:  # pylint: disable=broad-exception-caught
              self._error = self._error or f"{type(exc).__name__}: {exc}"
            finally:
              self._mosaic_writer = None
        finally:
          if self._jsonl_file is not None:
            try:
              self._jsonl_file.close()
            finally:
              self._jsonl_file = None
        dur_s = round(max(0.0, time.monotonic() - self._start_mono_s), 6)
        summary = EpisodeSummary(
            mode=str(self._robot.mode),
            dry_run=bool(self._robot.dry_run),
            fps=self._fps,
            resolution=video.resolution,
            frame_count=video.frame_count,
            state_sample_count=self._state_samples,
            duration_s=dur_s,
            phases=tuple(self._phases) if self._phases else (self._phase,),
            z_table_m=float(self._robot.config.z_table_m),
            mp4_path=video.mp4_path,
            jsonl_path=str(self._jsonl_path),
            error=self._error,
        )
        payload = dataclasses.asdict(summary)
        if summary.error is None:
          payload.pop("error", None)
        self._summary_path.write_text(
            json.dumps(payload, indent=2) + "\n", encoding="utf-8"
        )
        self._summary = summary
        return summary
    finally:
      self._robot._unregister_active_recorder(self)  # pylint: disable=protected-access
