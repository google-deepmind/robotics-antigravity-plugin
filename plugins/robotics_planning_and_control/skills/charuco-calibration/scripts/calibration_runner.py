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
"""Embodiment-agnostic ChArUco calibration runner (`discover`, `wave`, `sweep`)."""

from __future__ import annotations

import argparse
from collections import deque
from collections.abc import Callable, Mapping, Sequence
import math
import os
import pathlib
import queue
import signal
import sys
import threading
import time
from typing import Any, Protocol, runtime_checkable

import cv2
import numpy as np

_SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
if _SCRIPT_DIR not in sys.path:
  sys.path.insert(0, _SCRIPT_DIR)

import charuco_lib as clib  # pylint: disable=g-import-not-at-top

DEFAULT_MAX_VEL_RAD_S = 0.50
HARD_MAX_VEL_RAD_S = 0.80
JOINT_MARGIN_RAD = 0.25
TABLE_CLEARANCE_M = 0.16
DEFAULT_MAX_TILT_DEG = 48.0
HARD_MAX_TILT_DEG = 55.0
BASE_KEEPOUT_RADIUS_M = 0.10
DEFAULT_CAM_TIMEOUT_S = 3.0
DEFAULT_WAVE_TARGET_VIEWS = 12
DEFAULT_WAVE_MIN_CONVERGE_VIEWS = 10
DEFAULT_WAVE_MIN_COVERAGE = 0.90
DEFAULT_WAVE_MAX_RMSE_PX = 1.0
DEFAULT_WAVE_MIN_SHARPNESS = 40.0
DEFAULT_WAVE_MIN_CENTER_SHIFT_PX = 35.0
DEFAULT_WAVE_MAX_DURATION_S = 120.0
DEFAULT_DASHBOARD_MAX_DURATION_S = 600.0


def _log(msg: str) -> None:
  print(msg, flush=True)


# --- 3 Minimal Embodiment-Agnostic Protocols ---


@runtime_checkable
class CameraStream(Protocol):
  name: str
  mount: str  # "world" | "link"
  intrinsics: dict[str, Any] | None
  has_depth: bool

  def open(self) -> None:
    ...

  def close(self) -> None:
    ...

  def read(self) -> tuple[np.ndarray, float]:
    ...

  def flush(self, n: int = 4) -> None:
    ...


@runtime_checkable
class KinematicsBackend(Protocol):
  arm_dof: int

  def joint_limits(self) -> tuple[np.ndarray, np.ndarray]:
    ...

  def fk(self, q_arm: np.ndarray) -> np.ndarray:
    ...

  def solve_ik(
      self, t_base_ee: np.ndarray, q_seed: np.ndarray
  ) -> np.ndarray | None:
    ...

  def t_ee_cam_prior(self) -> np.ndarray | None:
    ...


@runtime_checkable
class ArmBackend(Protocol):
  arm_dof: int

  def open(self) -> None:
    ...

  def close(self) -> None:
    ...

  def get_joint_pos(self) -> np.ndarray:
    ...

  def command_joint_pos(self, q_full: np.ndarray) -> None:
    ...

  def park_pose(self) -> np.ndarray:
    ...


# --- Camera Wrappers (V4L2 + Optional RealSense) ---


class _BaseCamera:

  def __init__(
      self,
      name: str,
      mount: str,
      width: int,
      height: int,
      fps: int,
      intrinsics: dict[str, Any] | None = None,
      t_base_cam_prior: np.ndarray | None = None,
      has_depth: bool = False,
      timeout_s: float = DEFAULT_CAM_TIMEOUT_S,
  ) -> None:
    self.name = clib.validate_safe_id(name, "camera name")
    if mount not in ("world", "link"):
      raise ValueError(f"mount must be 'world' or 'link', got {mount!r}")
    if not (math.isfinite(timeout_s) and timeout_s > 0.0):
      raise ValueError(f"timeout_s must be positive finite, got {timeout_s!r}")
    self.mount, self.width, self.height, self.fps = (
        mount,
        int(width),
        int(height),
        int(fps),
    )
    self.intrinsics, self.t_base_cam_prior, self.has_depth = (
        intrinsics,
        t_base_cam_prior,
        bool(has_depth),
    )
    self.timeout_s = float(timeout_s)


class _V4L2Worker:
  """Serializes VideoCapture calls on one daemon thread to enforce wall-clock timeouts."""

  def __init__(self) -> None:
    self._req_q: queue.Queue[
        tuple[Callable[[], Any], queue.Queue[tuple[bool, Any]]] | None
    ] = queue.Queue()
    self._cancelled = threading.Event()
    self.cap: Any = None
    self._thread = threading.Thread(target=self._run, daemon=True)
    self._thread.start()

  def _run(self) -> None:
    try:
      while True:
        item = self._req_q.get()
        if item is None:
          break
        fn, resp_q = item
        try:
          resp_q.put((True, fn()))
        except Exception as exc:  # pylint: disable=broad-exception-caught
          resp_q.put((False, exc))
        if self._cancelled.is_set():
          break
    finally:
      if self.cap is not None:
        try:
          self.cap.release()
        except Exception:  # pylint: disable=broad-exception-caught
          pass
        self.cap = None

  def call(self, fn: Callable[[], Any], timeout_s: float, desc: str) -> Any:
    resp_q: queue.Queue[tuple[bool, Any]] = queue.Queue(maxsize=1)
    self._req_q.put((fn, resp_q))
    try:
      ok, payload = resp_q.get(timeout=timeout_s)
    except queue.Empty as exc:
      self._cancelled.set()
      self._req_q.put(None)
      raise TimeoutError(f"{desc} timed out after {timeout_s:.1f}s.") from exc
    if not ok:
      raise payload
    return payload

  def stop(self, timeout_s: float = 1.0) -> None:
    self._cancelled.set()
    self._req_q.put(None)
    self._thread.join(timeout=timeout_s)


class V4L2CameraStream(_BaseCamera):
  """OpenCV VideoCapture wrapper (`MJPG` or native pixel format + eager timeout)."""

  def __init__(
      self,
      name: str,
      source: int | str,
      *,
      mount: str = "link",
      width: int = 640,
      height: int = 480,
      fps: int = 30,
      intrinsics: dict[str, Any] | None = None,
      t_base_cam_prior: np.ndarray | None = None,
      fourcc: str | None = "MJPG",
      timeout_s: float = DEFAULT_CAM_TIMEOUT_S,
  ) -> None:
    super().__init__(
        name,
        mount,
        width,
        height,
        fps,
        intrinsics,
        t_base_cam_prior,
        timeout_s=timeout_s,
    )
    self.source, self.fourcc = source, fourcc
    self._worker: _V4L2Worker | None = None

  def open(self) -> None:
    if self._worker is not None:
      return
    worker = _V4L2Worker()
    timeout_ms = max(100, int(round(self.timeout_s * 1000)))

    def _open() -> None:
      use_v4l2 = (
          isinstance(self.source, str)
          and self.source.startswith("/dev/video")
          and hasattr(cv2, "CAP_V4L2")
      )
      cap = (
          cv2.VideoCapture(self.source, cv2.CAP_V4L2)
          if use_v4l2
          else cv2.VideoCapture(self.source)
      )
      if not cap.isOpened():
        cap.release()
        raise RuntimeError(
            f"Failed to open camera {self.name!r} at {self.source!r}"
        )
      props: list[tuple[int, Any]] = []
      for attr in ("CAP_PROP_OPEN_TIMEOUT_MSEC", "CAP_PROP_READ_TIMEOUT_MSEC"):
        if hasattr(cv2, attr):
          props.append((getattr(cv2, attr), timeout_ms))
      if (
          self.fourcc
          and hasattr(cv2, "CAP_PROP_FOURCC")
          and hasattr(cv2, "VideoWriter_fourcc")
      ):
        props.append(
            (cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*self.fourcc))
        )
      for attr, val in (
          ("CAP_PROP_FRAME_WIDTH", self.width),
          ("CAP_PROP_FRAME_HEIGHT", self.height),
          ("CAP_PROP_FPS", self.fps),
          ("CAP_PROP_BUFFERSIZE", 1),
      ):
        if hasattr(cv2, attr):
          props.append((getattr(cv2, attr), val))
      for prop, val in props:
        cap.set(prop, val)
      worker.cap = cap

    try:
      worker.call(
          _open,
          self.timeout_s,
          f"Opening camera {self.name!r} ({self.source!r})",
      )
    except TimeoutError:
      worker.stop(timeout_s=0.0)
      raise
    except Exception:
      worker.stop(timeout_s=min(self.timeout_s, 1.0))
      raise
    self._worker = worker

  def close(self) -> None:
    if self._worker is not None:
      worker = self._worker
      self._worker = None
      worker.stop(timeout_s=min(self.timeout_s, 1.0))

  def read(self) -> tuple[np.ndarray, float]:
    worker = self._worker
    if worker is None:
      raise RuntimeError(f"Camera {self.name!r} is not open.")

    def _read() -> tuple[np.ndarray, float]:
      ok, frame = worker.cap.read()
      ts = time.monotonic()
      if not ok or frame is None:
        raise RuntimeError(
            f"Failed to read frame from {self.name!r} ({self.source!r})."
        )
      return frame, ts

    try:
      return worker.call(
          _read,
          self.timeout_s,
          f"Reading camera {self.name!r} ({self.source!r})",
      )
    except TimeoutError:
      worker.stop(timeout_s=0.0)
      self._worker = None
      raise

  def flush(self, n: int = 4) -> None:
    count = max(0, int(n))
    worker = self._worker
    if worker is None or count == 0:
      return

    def _flush() -> None:
      deadline = time.monotonic() + self.timeout_s
      for _ in range(count):
        if time.monotonic() > deadline:
          raise TimeoutError(
              f"Flushing camera {self.name!r} ({self.source!r}) timed out after"
              f" {self.timeout_s:.1f}s."
          )
        if not worker.cap.grab():
          raise RuntimeError(
              f"Failed to grab frame while flushing {self.name!r}"
              f" ({self.source!r})."
          )

    try:
      worker.call(
          _flush,
          self.timeout_s,
          f"Flushing camera {self.name!r} ({self.source!r})",
      )
    except TimeoutError:
      worker.stop(timeout_s=0.0)
      self._worker = None
      raise


class RealSenseCameraStream(_BaseCamera):
  """Optional pyrealsense2 RGB(+Depth) wrapper reading factory EEPROM `(K, D)`."""

  def __init__(
      self,
      name: str,
      *,
      serial: str | None = None,
      mount: str = "link",
      width: int = 640,
      height: int = 480,
      fps: int = 30,
      enable_depth: bool = False,
      t_base_cam_prior: np.ndarray | None = None,
      timeout_s: float = DEFAULT_CAM_TIMEOUT_S,
  ) -> None:
    super().__init__(
        name,
        mount,
        width,
        height,
        fps,
        None,
        t_base_cam_prior,
        enable_depth,
        timeout_s=timeout_s,
    )
    self.serial, self._pipe, self._align, self._depth_scale = (
        serial,
        None,
        None,
        1e-3,
    )

  def open(self) -> None:
    if self._pipe is not None:
      return
    try:
      import pyrealsense2 as rs  # pylint: disable=g-import-not-at-top
    except ImportError as exc:
      raise RuntimeError(
          "Install `pyrealsense2` for RealSenseCameraStream."
      ) from exc
    pipe, cfg = rs.pipeline(), rs.config()
    if self.serial:
      cfg.enable_device(self.serial)
    cfg.enable_stream(
        rs.stream.color, self.width, self.height, rs.format.bgr8, self.fps
    )
    if self.has_depth:
      cfg.enable_stream(
          rs.stream.depth, self.width, self.height, rs.format.z16, self.fps
      )
    prof = pipe.start(cfg)
    intr = (
        prof.get_stream(rs.stream.color)
        .as_video_stream_profile()
        .get_intrinsics()
    )
    self.intrinsics = {
        "K": np.array(
            [
                [intr.fx, 0.0, intr.ppx],
                [0.0, intr.fy, intr.ppy],
                [0.0, 0.0, 1.0],
            ],
            np.float64,
        ),
        "D": np.asarray(intr.coeffs[:5], np.float64),
        "width": int(intr.width),
        "height": int(intr.height),
        "source": "realsense_eeprom",
    }
    if self.has_depth:
      self._align = rs.align(rs.stream.color)
      self._depth_scale = float(
          prof.get_device().first_depth_sensor().get_depth_scale()
      )
    self._pipe = pipe

  def close(self) -> None:
    if self._pipe is not None:
      self._pipe.stop()
      self._pipe = None

  def read(self) -> tuple[np.ndarray, float]:
    """Reads an RGB frame (depth calibration is library-only via `solve_depth_calibration`)."""
    if self._pipe is None:
      raise RuntimeError(f"RealSense {self.name!r} is not open.")
    timeout_ms = max(100, int(round(self.timeout_s * 1000)))
    frames = self._pipe.wait_for_frames(timeout_ms)
    ts = time.monotonic()
    return np.asanyarray(frames.get_color_frame().get_data()).copy(), ts

  def flush(self, n: int = 4) -> None:
    if self._pipe is not None:
      deadline = time.monotonic() + self.timeout_s
      for _ in range(max(0, int(n))):
        rem_ms = max(100, int(round((deadline - time.monotonic()) * 1000)))
        self._pipe.wait_for_frames(rem_ms)


def add_camera_args(
    parser: argparse.ArgumentParser,
    *,
    default_width: int | None = 640,
    default_height: int | None = 480,
    default_world_width: int | None = 1280,
    default_world_height: int | None = 720,
    default_fps: int = 30,
    default_timeout_s: float = DEFAULT_CAM_TIMEOUT_S,
) -> None:
  g = parser.add_argument_group("Camera stream")
  g.add_argument("--cam-width", type=int, default=default_width)
  g.add_argument("--cam-height", type=int, default=default_height)
  g.add_argument("--world-cam-width", type=int, default=default_world_width)
  g.add_argument("--world-cam-height", type=int, default=default_world_height)
  g.add_argument("--cam-fps", type=int, default=default_fps)
  g.add_argument("--cam-timeout-s", type=float, default=default_timeout_s)


def add_dashboard_args(
    parser: argparse.ArgumentParser,
    *,
    default_enabled: bool = True,
    default_host: str = "127.0.0.1",
    default_port: int = 8765,
    default_linger_s: float = 0.0,
) -> None:
  g = parser.add_argument_group("Live wave-calibrate dashboard")
  g.add_argument(
      "--dashboard",
      action=argparse.BooleanOptionalAction,
      default=default_enabled,
      help="Serve live browser dashboard during wave-calibrate.",
  )
  g.add_argument("--dashboard-host", default=default_host)
  g.add_argument("--dashboard-port", type=int, default=default_port)
  g.add_argument("--dashboard-linger-s", type=float, default=default_linger_s)


def add_wave_calibrate_args(
    parser: argparse.ArgumentParser,
    *,
    default_target_views: int = DEFAULT_WAVE_TARGET_VIEWS,
    default_min_coverage: float = DEFAULT_WAVE_MIN_COVERAGE,
    default_max_rmse_px: float = DEFAULT_WAVE_MAX_RMSE_PX,
    default_max_duration_s: float | None = None,
    default_min_center_shift_px: float = DEFAULT_WAVE_MIN_CENTER_SHIFT_PX,
    default_min_sharpness: float = DEFAULT_WAVE_MIN_SHARPNESS,
) -> None:
  g = parser.add_argument_group("Wave calibration capture")
  g.add_argument(
      "--target-views",
      type=int,
      default=default_target_views,
      help=(
          "Target captured views (default 12; guided mode auto-stops as early"
          " as 10 views once coverage, diversity, RMSE, and K stabilize)."
      ),
  )
  g.add_argument(
      "--min-coverage",
      type=float,
      default=default_min_coverage,
      help="Minimum 6x4 image grid coverage fraction required to auto-stop.",
  )
  g.add_argument(
      "--max-rmse-px",
      type=float,
      default=default_max_rmse_px,
      help="Maximum reprojection RMSE (px) required to auto-stop.",
  )
  g.add_argument(
      "--max-duration-s",
      type=float,
      default=default_max_duration_s,
      help=(
          "Maximum capture duration in seconds before solving (default 600 s"
          " with live dashboard, 120 s with --no-dashboard)."
      ),
  )
  g.add_argument(
      "--min-center-shift-px",
      type=float,
      default=default_min_center_shift_px,
      help="Minimum pixel shift between accepted board centers.",
  )
  g.add_argument(
      "--min-sharpness",
      type=float,
      default=default_min_sharpness,
      help="Minimum sharpness score to reject motion-blurred frames.",
  )


# --- Stall-Clamped Quintic Minimum-Jerk Motion & Settle Dwell ---


def _with_arm_joints(
    q_read: np.ndarray, q_arm: np.ndarray, dof: int
) -> np.ndarray:
  q_full = np.asarray(q_read, dtype=np.float64).copy()
  q_full[:dof] = np.asarray(q_arm, dtype=np.float64)[:dof]
  return q_full


def move_arm_smooth(
    arm: ArmBackend,
    q_target_arm: np.ndarray,
    *,
    joint_limits: tuple[np.ndarray, np.ndarray] | None = None,
    max_vel_rad_s: float = DEFAULT_MAX_VEL_RAD_S,
    dt_s: float = 0.02,
    max_step_s: float = 0.03,
    min_yield_s: float = 0.002,
    clock_fn: Callable[[], float] = time.monotonic,
    sleep_fn: Callable[[float], None] = time.sleep,
    abort_check: Callable[[], bool] | None = None,
) -> np.ndarray:
  """Executes native `arm.move_to` or stall-clamped quintic move, preserving gripper."""
  dof = int(arm.arm_dof)
  q_goal = clib.validate_finite_array(
      q_target_arm, "q_target_arm", ndim=1, length=dof
  )
  if not (math.isfinite(max_vel_rad_s) and max_vel_rad_s > 0.0):
    raise ValueError(
        f"max_vel_rad_s must be positive finite, got {max_vel_rad_s!r}"
    )
  vel = min(float(max_vel_rad_s), HARD_MAX_VEL_RAD_S)
  if joint_limits is not None:
    q_goal = np.clip(q_goal, joint_limits[0][:dof], joint_limits[1][:dof])

  q_read = clib.validate_finite_array(arm.get_joint_pos(), "q_read", ndim=1)
  q0 = q_read[:dof].copy()
  if abort_check is not None and abort_check():
    raise InterruptedError("Motion aborted by signal.")
  if hasattr(arm, "move_to") and callable(getattr(arm, "move_to")):
    getattr(arm, "move_to")(_with_arm_joints(q_read, q_goal, dof), vel)
    return q_goal

  max_dq = float(np.max(np.abs(q_goal - q0)))
  if max_dq < 1e-4:
    arm.command_joint_pos(_with_arm_joints(q_read, q_goal, dof))
    return q_goal
  dur_s = max(0.35, 1.875 * max_dq / vel)
  t_el, t_prev = 0.0, clock_fn()
  while t_el < dur_s:
    if abort_check is not None and abort_check():
      raise InterruptedError("Motion aborted by signal.")
    now = clock_fn()
    t_el = min(dur_s, t_el + min(max(now - t_prev, 0.0), max_step_s))
    t_prev = now
    u = t_el / dur_s
    s = u * u * u * (10.0 + u * (-15.0 + 6.0 * u))
    arm.command_joint_pos(_with_arm_joints(q_read, q0 + s * (q_goal - q0), dof))
    if t_el >= dur_s:
      break
    sleep_fn(max(min_yield_s, dt_s))
  arm.command_joint_pos(_with_arm_joints(q_read, q_goal, dof))
  return q_goal


def wait_settled(
    arm: ArmBackend,
    *,
    min_wait_s: float = 0.35,
    max_wait_s: float = 2.0,
    window_s: float = 0.20,
    max_excursion_rad: float = 0.002,
    poll_s: float = 0.02,
    clock_fn: Callable[[], float] = time.monotonic,
    sleep_fn: Callable[[float], None] = time.sleep,
    abort_check: Callable[[], bool] | None = None,
) -> np.ndarray:
  dof, t0 = int(arm.arm_dof), clock_fn()
  buf: deque[tuple[float, np.ndarray]] = deque()
  while True:
    if abort_check is not None and abort_check():
      raise InterruptedError("Motion aborted by signal.")
    now = clock_fn()
    q_last = np.asarray(arm.get_joint_pos(), dtype=np.float64)[:dof].copy()
    buf.append((now, q_last))
    while len(buf) > 2 and (now - buf[0][0]) > window_s:
      buf.popleft()
    if now - t0 >= max_wait_s:
      return q_last
    if (
        now - t0 >= min_wait_s
        and len(buf) >= 3
        and (now - buf[0][0]) >= 0.8 * window_s
    ):
      arr = np.vstack([x[1] for x in buf])
      if (
          float(np.max(np.max(arr, axis=0) - np.min(arr, axis=0)))
          <= max_excursion_rad
      ):
        return q_last
    sleep_fn(poll_s)


# --- Zero-Motion `discover` & Offline Submodular Sweep Planner ---


def _look_at_camera_pose(
    p_cam: np.ndarray,
    p_target: np.ndarray,
    ref_up: np.ndarray,
    yaw_rad: float = 0.0,
    pitch_rad: float = 0.0,
    roll_rad: float = 0.0,
) -> np.ndarray:
  z_a = (p_target - p_cam) / max(float(np.linalg.norm(p_target - p_cam)), 1e-12)
  up = ref_up - float(np.dot(ref_up, z_a)) * z_a
  if float(np.linalg.norm(up)) < 1e-5:
    alt = (
        np.array([1.0, 0.0, 0.0])
        if abs(z_a[0]) < 0.9
        else np.array([0.0, 1.0, 0.0])
    )
    up = alt - float(np.dot(alt, z_a)) * z_a
  y_a = -up / float(np.linalg.norm(up))
  x_a = np.cross(y_a, z_a)
  x_a /= max(float(np.linalg.norm(x_a)), 1e-12)
  r_c = np.column_stack([x_a, np.cross(z_a, x_a), z_a])
  if abs(roll_rad) > 1e-6:
    r_c = r_c @ cv2.Rodrigues(np.array([0.0, 0.0, roll_rad]))[0]
  if abs(yaw_rad) > 1e-6 or abs(pitch_rad) > 1e-6:
    r_c = (
        r_c
        @ cv2.Rodrigues(np.array([0.0, yaw_rad, 0.0]))[0]
        @ cv2.Rodrigues(np.array([pitch_rad, 0.0, 0.0]))[0]
    )
  return clib.make_se3(r_c, p_cam)


def plan_verified_sweep(
    kinematics: KinematicsBackend,
    t_base_board: np.ndarray,
    t_base_cam_ref: np.ndarray,
    spec: clib.CharucoBoardSpec,
    k_mat: np.ndarray,
    dist: np.ndarray,
    img_wh: tuple[int, int],
    q_park: np.ndarray,
    *,
    target_poses: int = 16,
    radii_m: Sequence[float] | None = None,
    heights_m: Sequence[float] | None = None,
    wrist_roll_joint: int | None = -1,
    max_wrist_roll_deg: float = 60.0,
    max_tilt_deg: float = DEFAULT_MAX_TILT_DEG,
    joint_margin_rad: float = JOINT_MARGIN_RAD,
    table_clearance_m: float = TABLE_CLEARANCE_M,
) -> dict[str, Any]:
  dof = int(kinematics.arm_dof)
  t_base_board = clib.validate_finite_array(
      t_base_board, "t_base_board", ndim=2
  )
  if t_base_board.shape != (4, 4):
    raise ValueError(
        f"t_base_board must have shape (4, 4), got {t_base_board.shape}."
    )
  t_ec = kinematics.t_ee_cam_prior()
  if t_ec is None:
    raise ValueError(
        "KinematicsBackend must provide `t_ee_cam_prior()` for sweep planning."
    )
  if not (math.isfinite(max_tilt_deg) and max_tilt_deg > 0.0):
    raise ValueError(
        f"max_tilt_deg must be positive finite, got {max_tilt_deg!r}"
    )
  tilt_cap = min(float(max_tilt_deg), HARD_MAX_TILT_DEG)
  cos_max_tilt = math.cos(math.radians(tilt_cap))
  t_ce = clib.invert_se3(t_ec)
  lo, hi = kinematics.joint_limits()
  lo, hi = lo[:dof], hi[:dof]
  q_sp = clib.validate_finite_array(q_park, "q_park", ndim=1, length=dof)

  bw, bh = spec.physical_size_m
  bc = t_base_board[:3, 3] + t_base_board[:3, :3] @ np.array(
      [0.5 * bw, 0.5 * bh, 0.0]
  )
  z_b, ref_up = float(bc[2]), -np.asarray(t_base_cam_ref[:3, 1], np.float64)
  check_base_keepout = math.hypot(float(bc[0]), float(bc[1])) >= 0.18
  w, h = float(img_wh[0]), float(img_wh[1])
  fov_x = 2.0 * math.atan(0.5 * w / max(float(k_mat[0, 0]), 1.0))
  fov_y = 2.0 * math.atan(0.5 * h / max(float(k_mat[1, 1]), 1.0))
  d_nom = max(
      0.28,
      math.hypot(bw, bh) / max(2.0 * math.tan(0.32 * min(fov_x, fov_y)), 0.15),
  )

  h_list = (
      list(heights_m)
      if heights_m
      else [0.75 * d_nom, 0.98 * d_nom, 1.22 * d_nom]
  )
  r_list = list(radii_m) if radii_m else [0.0, 0.42 * d_nom, 0.85 * d_nom]
  az_in = math.atan2(-float(bc[1]), -float(bc[0]))
  all_obj, m_px = spec.corner_obj_points(), 0.04 * min(w, h)
  r_idx = (
      (wrist_roll_joint if wrist_roll_joint >= 0 else dof + wrist_roll_joint)
      if wrist_roll_joint is not None
      else None
  )
  if r_idx is not None and not (0 <= r_idx < dof):
    r_idx = None
  max_r = math.radians(float(max_wrist_roll_deg))

  def _pose_safe(t_be_m: np.ndarray, t_bc_m: np.ndarray) -> bool:
    if (
        t_be_m[2, 3] < z_b + table_clearance_m
        or t_bc_m[2, 3] < z_b + table_clearance_m
    ):
      return False
    if check_base_keepout:
      for t_m in (t_be_m, t_bc_m):
        if (
            math.hypot(float(t_m[0, 3]), float(t_m[1, 3]))
            < BASE_KEEPOUT_RADIUS_M
            and t_m[2, 3] < z_b + 0.30
        ):
          return False
    return True

  roll_step = (
      min(math.radians(35.0), 0.75 * max_r)
      if max_r > math.radians(10.0)
      else 0.0
  )
  verified: list[tuple[np.ndarray, np.ndarray, np.ndarray, float, float]] = []
  for h_m in h_list:
    for r_m in r_list:
      for daz in (
          [0.0] if r_m < 1e-4 else [0.0, -0.7, 0.7, -1.45, 1.45, math.pi]
      ):
        p_c = np.array([
            bc[0] + r_m * math.cos(az_in + daz),
            bc[1] + r_m * math.sin(az_in + daz),
            z_b + max(h_m, table_clearance_m + 0.04),
        ])
        for gy in (0.0, -0.18 * fov_x, 0.18 * fov_x, -0.32 * fov_x, 0.32 * fov_x):
          for gp in (0.0, -0.15 * fov_y, 0.15 * fov_y, -0.28 * fov_y, 0.28 * fov_y):
            if r_m > 0.0 and abs(gy) > 0 and abs(gp) > 0:
              continue
            rolls = (
                (0.0, -roll_step, roll_step)
                if (roll_step > 0.0 and abs(gy) < 1e-6 and abs(gp) < 1e-6)
                else (0.0,)
            )
            for g_roll in rolls:
              t_bc = _look_at_camera_pose(p_c, bc, ref_up, gy, gp, g_roll)
              t_be = t_bc @ t_ce
              if not _pose_safe(t_be, t_bc):
                continue
              t_cb_tgt = clib.invert_se3(t_bc) @ t_base_board
              if abs(float(t_cb_tgt[2, 2])) < cos_max_tilt:
                continue
              q_s = kinematics.solve_ik(t_be, q_sp)
              if q_s is None:
                continue
              q_s = np.asarray(q_s, np.float64)[:dof]
              if (
                  not np.all(np.isfinite(q_s))
                  or np.any(q_s < lo + joint_margin_rad)
                  or np.any(q_s > hi - joint_margin_rad)
              ):
                continue
              if (
                  r_idx is not None
                  and abs(float(q_s[r_idx] - q_sp[r_idx])) > max_r
              ):
                continue
              t_be_a = kinematics.fk(q_s)
              t_bc_a = t_be_a @ t_ec
              if not _pose_safe(t_be_a, t_bc_a):
                continue
              t_cb_a = clib.invert_se3(t_bc_a) @ t_base_board
              cos_tilt = abs(float(t_cb_a[2, 2]))
              if cos_tilt < cos_max_tilt:
                continue
              if np.any(
                  ((t_cb_a[:3, :3] @ all_obj.T).T + t_cb_a[:3, 3])[:, 2] <= 0.05
              ):
                continue
              rv, tv = clib.rvec_tvec_from_se3(t_cb_a)
              uv = cv2.projectPoints(all_obj, rv, tv, k_mat, dist)[0].reshape(
                  -1, 2
              )
              in_v = (
                  (uv[:, 0] >= m_px)
                  & (uv[:, 0] <= w - m_px)
                  & (uv[:, 1] >= m_px)
                  & (uv[:, 1] <= h - m_px)
              )
              if int(np.sum(in_v)) >= max(8, int(0.50 * len(all_obj))):
                n_cam = t_cb_a[:3, 2] * (1.0 if t_cb_a[2, 2] >= 0.0 else -1.0)
                tilt_deg = math.degrees(
                    math.acos(float(np.clip(cos_tilt, 0.0, 1.0)))
                )
                verified.append(
                    (q_s, uv[in_v], n_cam, tilt_deg, math.degrees(g_roll))
                )
  if not verified:
    raise RuntimeError("No IK-verified sweep candidates found.")

  gx, gy = 6, 4
  s_max = max(math.sin(math.radians(tilt_cap)), 0.25)
  hists, t_hists, r_hists = [], [], []
  for _, uv, n_cam, _, roll_d in verified:
    hm = np.zeros((gy, gx), np.float64)
    np.add.at(
        hm,
        (
            np.clip((uv[:, 1] / h * gy).astype(int), 0, gy - 1),
            np.clip((uv[:, 0] / w * gx).astype(int), 0, gx - 1),
        ),
        1.0,
    )
    hists.append(hm)
    tm = np.zeros((3, 3), np.float64)
    tx = int(np.clip((float(n_cam[0]) / s_max + 1.0) * 1.5, 0, 2))
    ty = int(np.clip((float(n_cam[1]) / s_max + 1.0) * 1.5, 0, 2))
    tm[ty, tx] = 1.0
    t_hists.append(tm)
    rm = np.zeros(3, np.float64)
    rm[0 if roll_d < -5.0 else (2 if roll_d > 5.0 else 1)] = 1.0
    r_hists.append(rm)
  sel, used = [], set()
  acc, acc_t, acc_r = (
      np.zeros((gy, gx), np.float64),
      np.zeros((3, 3), np.float64),
      np.zeros(3, np.float64),
  )
  for _ in range(min(max(1, int(target_poses)), len(verified))):
    cur_i, cur_t, cur_r = (
        float(np.sum(np.log1p(acc))),
        float(np.sum(np.log1p(acc_t))),
        float(np.sum(np.log1p(acc_r))),
    )
    best_i, best_g = -1, -1.0
    for i, (hm, tm, rm) in enumerate(zip(hists, t_hists, r_hists)):
      if i in used:
        continue
      g = (
          (float(np.sum(np.log1p(acc + hm))) - cur_i)
          + 2.5 * (float(np.sum(np.log1p(acc_t + tm))) - cur_t)
          + 3.0 * (float(np.sum(np.log1p(acc_r + rm))) - cur_r)
      )
      g += 0.5 * (verified[i][3] / max(tilt_cap, 1.0))
      if sel:
        g += 0.20 * min(
            min(
                float(np.linalg.norm(verified[i][0] - verified[j][0]))
                for j in sel
            ),
            1.5,
        )
      if g > best_g:
        best_g, best_i = g, i
    if best_i < 0:
      break
    used.add(best_i)
    sel.append(best_i)
    acc += hists[best_i]
    acc_t += t_hists[best_i]
    acc_r += r_hists[best_i]

  def _transition_clear(q_a: np.ndarray, q_b: np.ndarray) -> bool:
    for alpha in (0.25, 0.5, 0.75):
      t_be_m = kinematics.fk((1.0 - alpha) * q_a + alpha * q_b)
      if not _pose_safe(t_be_m, t_be_m @ t_ec):
        return False
    return True

  adj: dict[tuple[int, int], bool] = {}

  def _edge_clear(i_a: int, i_b: int) -> bool:
    key = (i_a, i_b) if i_a <= i_b else (i_b, i_a)
    if key not in adj:
      adj[key] = _transition_clear(verified[i_a][0], verified[i_b][0])
    return adj[key]

  # Try greedy nearest-neighbor ordering from each selected pose, strongly
  # preferring orders whose entry (q_park -> first) and exit (last -> q_park)
  # transitions stay keepout-clear, so a middle start never strands one side of
  # the sweep across the base keepout.
  sel_set = list(sel)
  best_order: list[int] = []
  best_key: tuple[int, int, int, int, float] = (-1, -1, -1, -1, -float("inf"))
  best_entry_ok = False
  best_exit_ok = False
  for start_i in sel_set:
    rem = [i for i in sel_set if i != start_i]
    order_try = [start_i]
    cur_i = start_i
    while rem:
      safe_rem = [i for i in rem if _edge_clear(cur_i, i)]
      if not safe_rem:
        break
      nxt = min(
          safe_rem,
          key=lambda i, c=cur_i: float(
              np.max(np.abs(verified[i][0] - verified[c][0]))
          ),
      )
      rem.remove(nxt)
      order_try.append(nxt)
      cur_i = nxt
    entry_ok = _transition_clear(q_sp, verified[start_i][0])
    exit_ok = _transition_clear(verified[order_try[-1]][0], q_sp)
    park_dist = float(np.max(np.abs(verified[start_i][0] - q_sp)))
    key = (
        int(len(order_try) >= 4),
        int(entry_ok),
        int(exit_ok),
        len(order_try),
        -park_dist,
    )
    if key > best_key:
      best_key = key
      best_order = order_try
      best_entry_ok = entry_ok
      best_exit_ok = exit_ok
  ordered_idx = best_order
  if len(ordered_idx) < 4:
    raise RuntimeError(
        f"Only {len(ordered_idx)} transition-safe sweep poses reachable (need"
        " >= 4)."
    )
  q_sel_arr = np.vstack([verified[i][0] for i in ordered_idx])
  q_cand_arr = np.vstack([v[0] for v in verified])
  sel_spans_deg = np.rad2deg(
      np.max(q_sel_arr, axis=0) - np.min(q_sel_arr, axis=0)
  )
  cand_spans_deg = np.rad2deg(
      np.max(q_cand_arr, axis=0) - np.min(q_cand_arr, axis=0)
  )
  warnings: list[str] = []
  if not best_entry_ok:
    warnings.append(
        "No selected sweep start pose has a keepout-clear straight transition"
        " from q_park; inspect the first move before confirming motion."
    )
  if not best_exit_ok:
    warnings.append(
        "No selected sweep end pose has a keepout-clear straight transition"
        " back to q_park; inspect the return move before confirming motion."
    )
  req_poses = max(1, int(target_poses))
  if len(ordered_idx) < req_poses:
    if len(sel) < req_poses:
      warnings.append(
          f"Only {len(ordered_idx)}/{req_poses} sweep poses reachable"
          f" ({len(verified)} verified candidates); move the board closer"
          " (e.g. 240-320 mm from base)."
      )
    else:
      warnings.append(
          f"Only {len(ordered_idx)}/{req_poses} sweep poses stayed"
          f" transition-safe ({len(sel) - len(ordered_idx)} dropped across"
          " base keepout/table clearance)."
      )
  narrowed = [
      f"J{j} ({sel_spans_deg[j]:.0f} vs {cand_spans_deg[j]:.0f} deg)"
      for j in range(dof)
      if cand_spans_deg[j] >= 20.0
      and sel_spans_deg[j] < 0.75 * cand_spans_deg[j]
  ]
  if narrowed:
    warnings.append(
        "Sweep lost joint span on "
        + ", ".join(narrowed)
        + "; consider repositioning the board or raising --target-poses."
    )
  sel_tilts = np.array([verified[i][3] for i in ordered_idx], dtype=np.float64)
  sel_rolls = np.array([verified[i][4] for i in ordered_idx], dtype=np.float64)
  return {
      "q_poses": q_sel_arr,
      "target_poses": req_poses,
      "n_candidates_verified": len(verified),
      "grid_coverage": float(np.mean(sum(hists[i] for i in ordered_idx) > 0)),
      "tilt_deg": sel_tilts,
      "max_tilt_deg": float(np.max(sel_tilts)),
      "roll_deg": sel_rolls,
      "roll_span_deg": float(np.max(sel_rolls) - np.min(sel_rolls)),
      "joint_spans_deg": [float(x) for x in sel_spans_deg],
      "candidate_joint_spans_deg": [float(x) for x in cand_spans_deg],
      "warnings": warnings,
      "t_base_board_init": t_base_board,
  }


def _error_overview_tile(cam_name: str, mount: str, err: str) -> np.ndarray:
  tile = np.full((240, 320, 3), (20, 20, 75), dtype=np.uint8)
  cv2.putText(
      tile,
      f"{cam_name} ({mount}) SKIPPED",
      (6, 22),
      cv2.FONT_HERSHEY_SIMPLEX,
      0.48,
      (80, 220, 255),
      1,
      cv2.LINE_AA,
  )
  msg = err.replace("\n", " ").strip()
  for row, start in enumerate(range(0, min(len(msg), 120), 40)):
    cv2.putText(
        tile,
        msg[start : start + 40],
        (6, 54 + 22 * row),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.4,
        (220, 220, 220),
        1,
        cv2.LINE_AA,
    )
  return tile


def format_discover_summary(
    out: dict[str, Any], session_dir: str | pathlib.Path
) -> str:
  sp = out.get("sweep_plan")
  diags = out.get("diagnostics") or []
  if sp:
    lines = [
        f"Discover complete ({len(sp['q_poses'])} poses, max tilt"
        f" {sp['max_tilt_deg']:.1f} deg, grid coverage"
        f" {sp['grid_coverage'] * 100:.0f}%) -> {session_dir}"
    ]
  else:
    lines = [f"Discover complete (0 poses) -> {session_dir}"]
  for d in diags:
    lines.append(f"  - {d}")
  return "\n".join(lines)


def run_discover(
    cameras: Sequence[CameraStream],
    kinematics: KinematicsBackend,
    spec: clib.CharucoBoardSpec,
    session_dir: str | pathlib.Path,
    q_park: np.ndarray,
    *,
    base_type: str = "fixed",
    target_poses: int = 16,
    radii_m: Sequence[float] | None = None,
    heights_m: Sequence[float] | None = None,
    wrist_roll_joint: int | None = -1,
    max_wrist_roll_deg: float = 60.0,
    max_tilt_deg: float = DEFAULT_MAX_TILT_DEG,
    board_hint_xyz: Sequence[float] | None = None,
) -> dict[str, Any]:
  clib.check_cv2_aruco()
  pf = {"ok": True, "cv2_version": getattr(cv2, "__version__", "unknown")}
  clib.validate_unique_camera_names([c.name for c in cameras])
  for cam in cameras:
    if cam.mount not in ("world", "link"):
      raise ValueError(
          f"Camera {cam.name!r}: mount must be 'world' or 'link', got"
          f" {cam.mount!r}"
      )
  sdir = pathlib.Path(session_dir)
  sdir.mkdir(parents=True, exist_ok=True)
  ordered = [c for c in cameras if c.mount == "world"] + [
      c for c in cameras if c.mount == "link"
  ]
  tiles, link_info, world_seed = [], None, None
  camera_reports: list[dict[str, Any]] = []
  skipped_world_cameras: list[dict[str, str]] = []
  for cam in ordered:
    try:
      cam.open()
      try:
        cam.flush(2)
        img, _ = cam.read()
      finally:
        cam.close()
    except (TimeoutError, RuntimeError, OSError) as exc:
      if cam.mount == "world":
        _log(
            "[discover] WARNING: skipping unresponsive world camera"
            f" '{cam.name}': {exc}"
        )
        skipped_world_cameras.append({"name": cam.name, "error": str(exc)})
        camera_reports.append({
            "name": cam.name,
            "mount": cam.mount,
            "status": "skipped",
            "error": str(exc),
        })
        tiles.append(_error_overview_tile(cam.name, cam.mount, str(exc)))
        continue
      raise
    k = (
        np.asarray(cam.intrinsics["K"], np.float64)
        if (cam.intrinsics and "K" in cam.intrinsics)
        else None
    )
    d = (
        np.asarray(cam.intrinsics.get("D", np.zeros(5)), np.float64)
        if cam.intrinsics
        else None
    )
    det = clib.detect_charuco(img, spec, k, d)
    w_img, h_img = int(img.shape[1]), int(img.shape[0])
    has_prior = getattr(cam, "t_base_cam_prior", None) is not None
    camera_reports.append({
        "name": cam.name,
        "mount": cam.mount,
        "status": "ok",
        "resolution": [w_img, h_img],
        "n_corners": int(det.n_corners),
        "has_intrinsics": k is not None,
        "has_pose": det.t_cam_board is not None,
        "has_base_prior": has_prior,
    })
    _log(
        f"[discover] {cam.name} ({cam.mount}, {w_img}x{h_img}): {det.n_corners}"
        f" corners, intrinsics={'yes' if k is not None else 'no'}"
    )
    vis = cv2.resize(img, (320, 240))
    cv2.putText(
        vis,
        f"{cam.name} ({cam.mount}) {det.n_corners}c",
        (6, 20),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.5,
        (0, 255, 255),
        1,
        cv2.LINE_AA,
    )
    tiles.append(vis)
    if cam.mount == "link" and link_info is None:
      link_info = (cam, det, (w_img, h_img), img)
    if (
        cam.mount == "world"
        and det.t_cam_board is not None
        and has_prior
        and world_seed is None
    ):
      world_seed = (
          np.asarray(getattr(cam, "t_base_cam_prior"), np.float64)
          @ det.t_cam_board
      )
  ov_p = clib.atomic_write_image(
      sdir / "discover_overview.png",
      np.hstack(tiles) if tiles else np.zeros((240, 320, 3), np.uint8),
  )
  skipped_names = {s["name"] for s in skipped_world_cameras}
  cap_plan = clib.plan_capabilities(
      [
          {
              "name": c.name,
              "mount": c.mount,
              "has_intrinsics": bool(c.intrinsics and "K" in c.intrinsics),
              "has_depth": False,
          }
          for c in cameras
          if c.name not in skipped_names
      ],
      arms=["arm0"],
      base_type=base_type,
  )

  sweep_plan = None
  diagnostics: list[str] = []
  for r in camera_reports:
    if (
        r.get("mount") == "world"
        and r.get("status") == "ok"
        and not r.get("has_intrinsics")
    ):
      diagnostics.append(
          f"World camera '{r['name']}' lacks verified intrinsics (K, D); its 3D"
          " pose will be skipped unless you run wave-calibrate first for"
          f" '{r['name']}' (or pass a prior intrinsics JSON)."
      )
  if link_info is None:
    diagnostics.append(
        "No link (wrist) camera captured; cannot plan arm sweep."
    )
  elif kinematics.t_ee_cam_prior() is None:
    diagnostics.append(
        "Kinematics backend has no nominal wrist camera mount (t_ee_cam_prior);"
        " cannot plan arm sweep."
    )
  else:
    lcam, ldet, lwh, limg = link_info
    t_bc_park = kinematics.fk(q_park) @ kinematics.t_ee_cam_prior()
    has_k = bool(lcam.intrinsics and "K" in lcam.intrinsics)
    if has_k:
      k_plan = np.asarray(lcam.intrinsics["K"], np.float64)
      d_plan = np.asarray(lcam.intrinsics.get("D", np.zeros(5)), np.float64)
      t_bb_init = (
          (t_bc_park @ ldet.t_cam_board)
          if (ldet.t_cam_board is not None and ldet.n_corners >= 6)
          else world_seed
      )
      if t_bb_init is None and board_hint_xyz is not None:
        hc = clib.validate_finite_array(
            board_hint_xyz, "board_hint_xyz", ndim=1, length=3
        )
        bw, bh = spec.physical_size_m
        r_up = np.diag([1.0, -1.0, -1.0])
        t_bb_init = clib.make_se3(
            r_up, hc - r_up @ np.array([0.5 * bw, 0.5 * bh, 0.0])
        )
    else:
      # Planning-only nominal FOV (~60 deg horizontal) so arm sweep can run
      # without handheld wave-calibrate; solve_session fits real (K, D) from
      # the multi-view arm sweep. Prefer authoritative world_seed or
      # board_hint_xyz over uncalibrated PnP, and clamp fallback board z >= 0
      # so wide-angle lenses cannot push the tabletop safety floor below z=0.
      f_nom = 0.85 * float(lwh[0])
      k_plan = np.array(
          [
              [f_nom, 0.0, 0.5 * lwh[0]],
              [0.0, f_nom, 0.5 * lwh[1]],
              [0.0, 0.0, 1.0],
          ],
          dtype=np.float64,
      )
      d_plan = np.zeros(5, dtype=np.float64)
      t_bb_init = world_seed
      if t_bb_init is None and board_hint_xyz is not None:
        hc = clib.validate_finite_array(
            board_hint_xyz, "board_hint_xyz", ndim=1, length=3
        )
        bw, bh = spec.physical_size_m
        r_up = np.diag([1.0, -1.0, -1.0])
        t_bb_init = clib.make_se3(
            r_up, hc - r_up @ np.array([0.5 * bw, 0.5 * bh, 0.0])
        )
      if t_bb_init is None and ldet.n_corners >= 6:
        ldet_pose = clib.detect_charuco(limg, spec, k_plan, d_plan).t_cam_board
        if ldet_pose is not None:
          t_bb_init = np.array(
              t_bc_park @ ldet_pose, dtype=np.float64, copy=True
          )
          bw, bh = spec.physical_size_m
          bc = t_bb_init[:3, 3] + t_bb_init[:3, :3] @ np.array(
              [0.5 * bw, 0.5 * bh, 0.0]
          )
          if float(bc[2]) < 0.0:
            t_bb_init[2, 3] -= float(bc[2])
    if t_bb_init is None:
      diagnostics.append(
          f"Link camera '{lcam.name}' detected {ldet.n_corners} corners at park"
          " (need >= 6 to locate the board automatically)."
      )
      world_saw = [
          r["name"]
          for r in camera_reports
          if r.get("mount") == "world"
          and r.get("status") == "ok"
          and r.get("n_corners", 0) >= 6
      ]
      if world_saw:
        diagnostics.append(
            f"World camera(s) ({', '.join(world_saw)}) saw the board but have"
            " no prior T_base_cam; re-run with --board-hint-xyz X Y Z"
            " (approximate board center in robot base frame, e.g."
            " --board-hint-xyz 0.41 0.0 0.0)."
        )
      else:
        max_w = max(
            (
                r["resolution"][0]
                for r in camera_reports
                if r.get("status") == "ok"
            ),
            default=0,
        )
        if 0 < max_w < 1280:
          diagnostics.append(
              f"No camera detected >= 6 corners at {lwh[0]}x{lwh[1]}; try"
              " higher resolution (--cam-width 1280 --cam-height 720), check"
              " board lighting/placement, or pass --board-hint-xyz X Y Z."
          )
        else:
          diagnostics.append(
              "No camera detected >= 6 corners; check board lighting/placement"
              " or pass --board-hint-xyz X Y Z."
          )
    if t_bb_init is not None:
      sweep_plan = plan_verified_sweep(
          kinematics,
          t_bb_init,
          t_bc_park,
          spec,
          k_plan,
          d_plan,
          lwh,
          q_park,
          target_poses=target_poses,
          radii_m=radii_m,
          heights_m=heights_m,
          wrist_roll_joint=wrist_roll_joint,
          max_wrist_roll_deg=max_wrist_roll_deg,
          max_tilt_deg=max_tilt_deg,
      )
      clib.atomic_write_npz(
          sdir / "verified_sweep.npz",
          q_poses=sweep_plan["q_poses"],
          q_park=np.asarray(q_park, np.float64),
          t_base_board_init=t_bb_init,
          grid_coverage=np.array([sweep_plan["grid_coverage"]]),
          tilt_deg=sweep_plan["tilt_deg"],
      )
      if sweep_plan.get("warnings"):
        for w_msg in sweep_plan["warnings"]:
          diagnostics.append(f"WARN: {w_msg}")
      if not has_k:
        diagnostics.append(
            f"Link camera '{lcam.name}' has no prior intrinsics; planned sweep"
            " with nominal FOV and will calibrate (K, D) automatically from the"
            " arm sweep (no wave-calibrate needed)."
        )

  s_info = {
      "board_spec": spec.to_dict(),
      "base_type": base_type,
      "q_park": np.asarray(q_park, np.float64),
      "capabilities": cap_plan,
      "preflight": pf,
      "overview_image": str(ov_p),
      "link_camera": link_info[0].name if link_info else None,
      "camera_reports": camera_reports,
      "skipped_world_cameras": skipped_world_cameras,
      "diagnostics": diagnostics,
      "sweep_warnings": (
          list(sweep_plan.get("warnings") or []) if sweep_plan else []
      ),
      "sweep_joint_spans_deg": (
          list(sweep_plan.get("joint_spans_deg") or []) if sweep_plan else []
      ),
  }
  clib.atomic_write_json(sdir / "session_info.json", s_info)
  return {
      "session_info": s_info,
      "sweep_plan": sweep_plan,
      "camera_reports": camera_reports,
      "skipped_world_cameras": skipped_world_cameras,
      "diagnostics": diagnostics,
  }


# --- Setup 1 (`wave-calibrate`) & Setup 2 (`sweep-capture`) ---

_WAVE_FLAT_BOARD_REMINDER = (
    "Keep the ChArUco board completely FLAT and RIGID — do NOT fold or bend it"
    " (mount paper on a clipboard, book, or foam board)."
)


def _render_wave_intrinsics_overlay(
    raw_bgr: np.ndarray,
    accepted: Sequence[clib.DetectionResult],
    cal: Mapping[str, Any],
) -> np.ndarray:
  """Renders a side-by-side raw+coverage vs.

  undistorted+grid verification image.
  """
  k_mat = np.asarray(cal["K"], dtype=np.float64)
  dist = np.asarray(cal["D"], dtype=np.float64)
  base_bgr = (
      cv2.cvtColor(raw_bgr, cv2.COLOR_GRAY2BGR)
      if raw_bgr.ndim == 2
      else raw_bgr.copy()
  )
  h, w = base_bgr.shape[:2]
  left = base_bgr.copy()
  for det in accepted:
    for pt in np.asarray(det.corners_px, dtype=np.float64).reshape(-1, 2):
      cv2.circle(
          left,
          (int(round(pt[0])), int(round(pt[1]))),
          3,
          (0, 215, 255),
          -1,
          cv2.LINE_AA,
      )
  right = cv2.undistort(base_bgr, k_mat, dist, None, k_mat)
  step_x, step_y = max(40, w // 8), max(40, h // 6)
  for y in range(step_y, h, step_y):
    cv2.line(left, (0, y), (w, y), (255, 255, 0), 1, cv2.LINE_AA)
    cv2.line(right, (0, y), (w, y), (255, 255, 0), 1, cv2.LINE_AA)
  for x in range(step_x, w, step_x):
    cv2.line(left, (x, 0), (x, h), (255, 255, 0), 1, cv2.LINE_AA)
    cv2.line(right, (x, 0), (x, h), (255, 255, 0), 1, cv2.LINE_AA)
  tile_w = min(w, 640)
  tile_h = max(1, int(round(h * (tile_w / float(w)))))
  left_s = cv2.resize(left, (tile_w, tile_h))
  right_s = cv2.resize(right, (tile_w, tile_h))
  n_views = int(cal.get("n_views", len(accepted)))
  cov_pct = float(cal.get("grid_coverage", 0.0)) * 100.0
  rmse_px = float(cal.get("reproj_rmse_px", 0.0))
  cv2.rectangle(left_s, (8, 8), (min(tile_w - 8, 460), 42), (0, 0, 0), -1)
  cv2.putText(
      left_s,
      f"RAW + {n_views} views ({cov_pct:.0f}% cov)",
      (14, 31),
      cv2.FONT_HERSHEY_SIMPLEX,
      0.58,
      (0, 180, 255),
      2,
      cv2.LINE_AA,
  )
  cv2.rectangle(right_s, (8, 8), (min(tile_w - 8, 520), 42), (0, 0, 0), -1)
  cv2.putText(
      right_s,
      f"UNDIST (fx={k_mat[0, 0]:.1f}, fy={k_mat[1, 1]:.1f},"
      f" RMSE={rmse_px:.2f}px)",
      (14, 31),
      cv2.FONT_HERSHEY_SIMPLEX,
      0.55,
      (80, 255, 80),
      2,
      cv2.LINE_AA,
  )
  return np.hstack([left_s, right_s])


def run_wave_calibrate(
    camera: CameraStream,
    spec: clib.CharucoBoardSpec,
    output_dir: str | pathlib.Path,
    *,
    target_views: int = DEFAULT_WAVE_TARGET_VIEWS,
    min_coverage: float = DEFAULT_WAVE_MIN_COVERAGE,
    max_rmse_px: float = DEFAULT_WAVE_MAX_RMSE_PX,
    min_sharpness: float = DEFAULT_WAVE_MIN_SHARPNESS,
    min_center_shift_px: float = DEFAULT_WAVE_MIN_CENTER_SHIFT_PX,
    max_duration_s: float | None = None,
    max_frames: int | None = None,
    clock_fn: Callable[[], float] = time.monotonic,
    dashboard: bool = False,
    dashboard_host: str = "127.0.0.1",
    dashboard_port: int = 8765,
    dashboard_linger_s: float = 0.0,
    guided: bool | None = None,
    guided_dwell_s: float = 0.30,
    guided_min_steady_frames: int = 3,
) -> dict[str, Any]:
  clib.check_cv2_aruco()
  cname = clib.validate_safe_id(camera.name, "camera name")
  odir = pathlib.Path(output_dir)
  odir.mkdir(parents=True, exist_ok=True)
  resolved_max_duration_s = (
      float(max_duration_s)
      if max_duration_s is not None
      else (
          DEFAULT_DASHBOARD_MAX_DURATION_S
          if dashboard
          else DEFAULT_WAVE_MAX_DURATION_S
      )
  )
  accepted, centers, wh, cal, prev_cal, t0 = [], [], None, None, None, clock_fn()
  cal_fresh = False
  active_elapsed_s = 0.0
  last_tick_s = t0
  board_seen_once = False
  best_img, best_corners = None, -1
  wdash: Any = None
  dash_state: Any = None
  dash_server: Any = None
  dash_url: str | None = None
  gate: Any = None
  guided_enabled = bool(dashboard) if guided is None else bool(guided)
  if dashboard:
    import wave_dashboard as wdash_mod  # pylint: disable=g-import-not-at-top

    wdash = wdash_mod
    dash_state = wdash.WaveDashboardState(
        cname,
        getattr(camera, "mount", "world"),
        spec,
        target_views=target_views,
        min_coverage=min_coverage,
        max_rmse_px=max_rmse_px,
        min_sharpness=min_sharpness,
        min_center_shift_px=min_center_shift_px,
        max_duration_s=resolved_max_duration_s,
        guided=guided_enabled,
    )
    dash_server = wdash.WaveDashboardServer(
        dash_state, host=dashboard_host, port=dashboard_port
    )
    try:
      dash_url = dash_server.start()
      _log(f"[wave] Live dashboard: {dash_url}")
      gate = wdash.GuidedCaptureGate(
          dwell_s=guided_dwell_s,
          min_steady_frames=guided_min_steady_frames,
      )
    except OSError as exc:
      _log(
          f"[wave] Live dashboard unavailable ({exc}); continuing without"
          " browser dashboard."
      )
      dash_state = None
      dash_server = None
      dash_url = None
      gate = None

  _log(
      f"[wave] Capturing intrinsics views for '{cname}' (target {target_views}"
      " views)..."
  )
  _log(f"[wave] IMPORTANT: {_WAVE_FLAT_BOARD_REMINDER}")
  converged = False
  cam_opened = False

  def _solve_live_cal(tilted_count: int | None = None) -> dict[str, Any] | None:
    if wh is None:
      return None
    pk = (
        np.asarray(camera.intrinsics["K"])
        if (camera.intrinsics and "K" in camera.intrinsics)
        else None
    )
    if wdash is not None:
      return wdash.try_solve_live_intrinsics(
          accepted, spec, wh, prior_k=pk, tilted_view_count=tilted_count
      )
    if len(accepted) < 5:
      return None
    try:
      return clib.calibrate_intrinsics_from_detections(
          accepted, spec, wh, prior_k=pk
      )
    except Exception:  # pylint: disable=broad-exception-caught
      return None

  def _drain_removed_views() -> bool:
    nonlocal cal, prev_cal, cal_fresh
    if dash_state is None:
      return False
    removed_any = False
    for rem_idx in dash_state.pop_removed_indices():
      if 0 <= rem_idx < len(accepted):
        accepted.pop(rem_idx)
        centers.pop(rem_idx)
        removed_any = True
    if removed_any:
      prev_cal = None
      cal = _solve_live_cal(tilted_count=dash_state.tilted_view_count())
      cal_fresh = cal is not None
    return removed_any

  def _is_converged() -> bool:
    if cal is None or not cal_fresh:
      return False
    n_valid = int(cal.get("n_views", len(accepted)))
    if dash_state is not None:
      return bool(
          dash_state.check_convergence(cal, prev_cal, n_valid)["converged"]
      )
    return bool(
        n_valid >= target_views
        and cal["grid_coverage"] >= min_coverage
        and cal["reproj_rmse_px"] <= max_rmse_px
    )

  try:
    camera.open()
    cam_opened = True
    frame_idx = 0
    while True:
      now_s = clock_fn()
      dt_tick = max(0.0, now_s - last_tick_s)
      last_tick_s = now_s
      if dash_state is not None:
        if board_seen_once and not dash_state.is_paused():
          active_elapsed_s += dt_tick
        elapsed = active_elapsed_s
      else:
        elapsed = now_s - t0
      eff_max_s = (
          dash_state.effective_max_duration_s()
          if dash_state is not None
          else resolved_max_duration_s
      )
      if elapsed > eff_max_s:
        break
      if max_frames is not None:
        if (
            dash_state is None or not dash_state.is_paused()
        ) and frame_idx >= max_frames:
          break
      elif dash_state is None and frame_idx >= max(400, int(eff_max_s * 35)):
        break
      if dash_state is not None:
        _drain_removed_views()
        if dash_state.should_finish_early() and len(accepted) >= 4:
          break

      img, _ = camera.read()
      wh = (img.shape[1], img.shape[0])
      det = clib.detect_charuco(img, spec, multiscale=False)
      if det.n_corners > 0:
        board_seen_once = True

      if dash_state is not None and dash_state.is_paused():
        if gate is not None:
          gate.reset()
        dash_state.update_live_frame(
            img,
            det,
            elapsed_s=elapsed,
            gate_status="paused",
            gate_reason="Capture paused. Click Resume to continue.",
        )
        time.sleep(0.05)
        continue

      frame_idx += 1
      manual_cap = (
          dash_state.consume_manual_capture()
          if dash_state is not None
          else False
      )
      if det.n_corners < 6:
        if gate is not None:
          gate.reset()
        if dash_state is not None:
          dash_state.update_live_frame(
              img,
              det,
              elapsed_s=elapsed,
              gate_status="no_board" if det.n_corners == 0 else "few_corners",
              gate_reason=(
                  "No ChArUco board detected in frame."
                  if det.n_corners == 0
                  else f"Show more of the board ({det.n_corners}/6 corners)."
              ),
          )
        continue
      if not manual_cap and det.sharpness < min_sharpness:
        if gate is not None:
          gate.reset()
        if dash_state is not None:
          dash_state.update_live_frame(
              img,
              det,
              elapsed_s=elapsed,
              gate_status="blurry",
              gate_reason=(
                  f"Too blurry (sharpness {det.sharpness:.0f} <"
                  f" {min_sharpness:.0f}). Hold steadier."
              ),
          )
        continue
      ctr = np.mean(det.corners_px, axis=0)
      min_dist = (
          min(float(np.linalg.norm(ctr - c)) for c in centers)
          if centers
          else None
      )
      if (
          not manual_cap
          and min_dist is not None
          and min_dist < min_center_shift_px
      ):
        if gate is not None:
          gate.reset()
        if dash_state is not None:
          dash_state.update_live_frame(
              img,
              det,
              elapsed_s=elapsed,
              gate_status="too_close",
              gate_reason=(
                  f"Too close to a previous view ({min_dist:.0f} px <"
                  f" {min_center_shift_px:.0f} px). Move to the target."
              ),
              min_dist_to_prev_px=min_dist,
          )
        continue

      align_eval: dict[str, Any] | None = None
      hold_progress = 0.0
      tilted_inc = 0
      if dash_state is not None and wdash is not None:
        ev = wdash.evaluate_frame_for_capture(
            dash_state, gate, det, ctr, wh, now_s=now_s
        )
        align_eval = ev["alignment"]
        hold_progress = 1.0 if manual_cap else float(ev["hold_progress"])
        tilted_inc = int(ev["tilted_inc"])
        if not manual_cap and not ev["capture"]:
          dash_state.update_live_frame(
              img,
              det,
              elapsed_s=elapsed,
              gate_status=str(ev["gate_status"]),
              gate_reason=str(ev["gate_reason"]),
              min_dist_to_prev_px=min_dist,
              alignment=align_eval,
              hold_progress=hold_progress,
          )
          continue
        if manual_cap and gate is not None:
          gate.reset()

      accepted.append(det)
      centers.append(ctr)
      if det.n_corners > best_corners:
        best_img, best_corners = img.copy(), int(det.n_corners)
      tilted_now = (
          (dash_state.tilted_view_count() + tilted_inc)
          if dash_state is not None
          else None
      )
      cal_new = _solve_live_cal(tilted_count=tilted_now)
      if cal_new is not None:
        if cal is not None and cal.get("n_views") != cal_new.get("n_views"):
          prev_cal = cal
        cal = cal_new
        cal_fresh = True
      else:
        cal_fresh = False
      if dash_state is not None:
        dash_state.update_live_frame(
            img,
            det,
            elapsed_s=elapsed,
            gate_status="captured",
            gate_reason=f"Captured View #{len(accepted)}!",
            min_dist_to_prev_px=min_dist,
            captured_view=True,
            cal=cal_new,
            alignment=align_eval,
            hold_progress=hold_progress,
        )
      stat = (
          f" (coverage={cal['grid_coverage'] * 100:.0f}%,"
          f" rmse={cal['reproj_rmse_px']:.2f}px)"
          if cal
          else ""
      )
      _log(f"[wave] Accepted view {len(accepted)}/{target_views}{stat}")
      _drain_removed_views()
      if _is_converged():
        converged = True
        break
  except BaseException as exc:
    if dash_state is not None and isinstance(exc, Exception):
      dash_state.set_error(str(exc))
    if dash_server is not None:
      dash_server.stop()
      dash_server = None
    raise
  finally:
    if cam_opened:
      camera.close()
  try:
    if _drain_removed_views():
      converged = _is_converged()
    if cal is None or not cal_fresh:
      if len(accepted) >= 4 and wh is not None:
        pk = (
            np.asarray(camera.intrinsics["K"])
            if (camera.intrinsics and "K" in camera.intrinsics)
            else None
        )
        cal = clib.calibrate_intrinsics_from_detections(
            accepted, spec, wh, prior_k=pk
        )
        cal_fresh = True
      elif cal is None:
        err = (
            f"wave-calibrate collected only {len(accepted)} usable views (need"
            " >= 4)."
        )
        if dash_state is not None:
          dash_state.set_error(err)
        raise RuntimeError(err)
    cal["camera"], cal["board_spec"] = cname, spec.to_dict()
    vis = None
    if best_img is not None:
      vis = _render_wave_intrinsics_overlay(best_img, accepted, cal)
      cal["overlay_path"] = str(
          clib.atomic_write_image(odir / f"wave_intrinsics_{cname}.png", vis)
      )
    cal["saved_path"] = str(
        clib.atomic_write_json(odir / f"intrinsics_{cname}.json", cal)
    )
    if dash_url is not None:
      cal["dashboard_url"] = dash_url
    if dash_state is not None:
      dash_state.set_final_result(cal, overlay_img=vis, converged=converged)
      if dashboard_linger_s > 0.0:
        time.sleep(float(dashboard_linger_s))
    return cal
  finally:
    if dash_server is not None:
      dash_server.stop()


def run_sweep_capture(
    arm: ArmBackend,
    kinematics: KinematicsBackend,
    link_camera: CameraStream,
    world_cameras: Sequence[CameraStream],
    spec: clib.CharucoBoardSpec,
    session_dir: str | pathlib.Path,
    *,
    base_type: str | None = None,
    confirm_motion: bool = False,
    max_vel_rad_s: float = DEFAULT_MAX_VEL_RAD_S,
    world_frames: int = 5,
    latency_duration_s: float = 3.5,
    wave_joints: Sequence[int] | None = None,
    with_repeatability: bool = False,
    open_end_effector: bool = True,
    robot_cal_path: str | pathlib.Path | None = None,
    clock_fn: Callable[[], float] = time.monotonic,
    sleep_fn: Callable[[float], None] = time.sleep,
) -> dict[str, Any]:
  if base_type is not None and base_type not in ("fixed", "floating"):
    raise ValueError(
        f"base_type must be 'fixed' or 'floating', got {base_type!r}"
    )
  if (
      not confirm_motion
      and input(
          "Type YES to execute hands-free robot calibration sweep: "
      ).strip()
      != "YES"
  ):
    raise RuntimeError(
        "Robot motion cancelled (explicit YES confirmation required)."
    )
  clib.validate_unique_camera_names(
      [link_camera.name] + [c.name for c in world_cameras]
  )
  sdir = pathlib.Path(session_dir)
  sdir.mkdir(parents=True, exist_ok=True)
  sweep_npz = clib.load_npz_safe(sdir / "verified_sweep.npz")
  q_poses = clib.validate_finite_array(sweep_npz["q_poses"], "q_poses", ndim=2)
  dof = int(arm.arm_dof)
  q_park = clib.validate_finite_array(
      arm.park_pose(), "q_park", ndim=1, length=dof
  )
  lo, hi = kinematics.joint_limits()
  if q_poses.shape[0] == 0 or q_poses.shape[1] != dof:
    raise ValueError(
        f"verified_sweep.npz q_poses shape {q_poses.shape} incompatible with"
        f" arm_dof={dof}."
    )
  if np.any(q_poses < lo[:dof]) or np.any(q_poses > hi[:dof]):
    raise ValueError("verified_sweep.npz contains poses outside joint limits.")
  if "t_base_board_init" in sweep_npz:
    t_bb_chk = clib.validate_finite_array(
        sweep_npz["t_base_board_init"], "t_base_board_init", ndim=2
    )
    if t_bb_chk.shape != (4, 4):
      raise ValueError(
          "verified_sweep.npz t_base_board_init has invalid shape"
          f" {t_bb_chk.shape}."
      )
    bw_chk, bh_chk = spec.physical_size_m
    bc_chk = t_bb_chk[:3, 3] + t_bb_chk[:3, :3] @ np.array(
        [0.5 * bw_chk, 0.5 * bh_chk, 0.0]
    )
    z_board = float(bc_chk[2])
    t_ec_chk = kinematics.t_ee_cam_prior()

    def _below_table(q_v: np.ndarray) -> bool:
      t_be_v = kinematics.fk(q_v)
      if float(t_be_v[2, 3]) < z_board + TABLE_CLEARANCE_M:
        return True
      return (
          t_ec_chk is not None
          and float((t_be_v @ t_ec_chk)[2, 3]) < z_board + TABLE_CLEARANCE_M
      )

    if any(_below_table(q) for q in q_poses):
      raise ValueError(
          "verified_sweep.npz violates tabletop clearance under current"
          " kinematics."
      )
    for idx_t in range(len(q_poses) - 1):
      if any(
          _below_table((1.0 - a) * q_poses[idx_t] + a * q_poses[idx_t + 1])
          for a in (0.25, 0.5, 0.75)
      ):
        raise ValueError(
            "verified_sweep.npz transition violates tabletop clearance under"
            " current kinematics."
        )

  # [1/4] World static captures BEFORE arm bus open.
  world_meta: list[dict[str, Any]] = []
  skipped_world_cameras: list[dict[str, str]] = []
  if world_cameras:
    _log(
        f"[1/4] Capturing {max(1, int(world_frames))} static frames from"
        f" {len(world_cameras)} world camera(s)..."
    )
  else:
    _log("[1/4] No world cameras configured; skipping static world capture.")
  for wcam in world_cameras:
    wdir, imgs_saved = sdir / f"world_{wcam.name}", []
    wdir.mkdir(parents=True, exist_ok=True)
    try:
      wcam.open()
      try:
        # Flush enough initial frames for UVC auto-exposure to settle.
        wcam.flush(10)
        for k_i in range(max(1, int(world_frames))):
          frame, _ = wcam.read()
          fn = f"frame_{k_i:03d}.png"
          clib.atomic_write_image(wdir / fn, frame)
          imgs_saved.append(fn)
      finally:
        wcam.close()
    except (TimeoutError, RuntimeError, OSError) as exc:
      _log(
          f"[1/4] WARNING: skipping unresponsive world camera '{wcam.name}':"
          f" {exc}"
      )
      skipped_world_cameras.append({"name": wcam.name, "error": str(exc)})
      continue
    _log(
        f"[1/4] Captured {len(imgs_saved)} frame(s) from world camera"
        f" '{wcam.name}'."
    )
    world_meta.append({
        "name": wcam.name,
        "intrinsics": wcam.intrinsics,
        "T_base_cam_prior": getattr(wcam, "t_base_cam_prior", None),
        "images": imgs_saved,
    })

  abort_flag = False

  def _sig(_s: int, _f: Any) -> None:
    nonlocal abort_flag
    abort_flag = True

  old_int, old_term = signal.getsignal(signal.SIGINT), signal.getsignal(
      signal.SIGTERM
  )
  try:
    signal.signal(signal.SIGINT, _sig)
    signal.signal(signal.SIGTERM, _sig)
  except ValueError:
    old_int = old_term = None

  arm_opened = cam_opened = False
  tp_l: list[float] = []
  qp_l: list[np.ndarray] = []
  raw_frames: list[tuple[float, np.ndarray]] = []
  try:
    n_poses = len(q_poses)
    _log(
        f"[2/4] Opening arm and link camera '{link_camera.name}'"
        f" ({n_poses}-pose sweep)..."
    )
    arm.open()
    arm_opened = True
    if open_end_effector and callable(getattr(arm, "open_end_effector", None)):
      _log("[2/4] Opening end-effector for silhouette/edge visibility...")
      try:
        getattr(arm, "open_end_effector")()
        sleep_fn(0.4)
      except Exception as exc:  # pylint: disable=broad-exception-caught
        _log(f"[2/4] WARNING: could not open end-effector: {exc}")
    link_camera.open()
    cam_opened = True
    # [2/4] Ordered sweep on ONE live camera stream.
    # Capture a zero-motion park anchor first: when the board is visible from
    # park, its steeper oblique pitch relative to top-down sweep views breaks
    # the t_ee_cam.z <-> t_base_board.z translation degeneracy.
    sw_dir, samples = sdir / "sweep", []
    sw_dir.mkdir(parents=True, exist_ok=True)
    link_camera.flush(2)
    qbf_p = np.asarray(arm.get_joint_pos(), np.float64)
    qb_p = qbf_p[:dof]
    img_p, ts_p = link_camera.read()
    qaf_p = np.asarray(arm.get_joint_pos(), np.float64)
    qa_p = qaf_p[:dof]
    qm_p = 0.5 * (qb_p + qa_p)
    qfm_p = 0.5 * (qbf_p + qaf_p) if qbf_p.shape == qaf_p.shape else qaf_p
    fn_p = "pose_park.png"
    clib.atomic_write_image(sw_dir / fn_p, img_p)
    samples.append({
        "index": -1,
        "stage": "park",
        "image": fn_p,
        "timestamp": ts_p,
        "q_before": qb_p,
        "q_after": qa_p,
        "q_mid": qm_p,
        "q_full": qfm_p,
        "T_base_ee": kinematics.fk(qm_p),
    })
    clib.atomic_write_json(
        sw_dir / "samples.json",
        {
            "camera": link_camera.name,
            "intrinsics": link_camera.intrinsics,
            "T_ee_cam_prior": kinematics.t_ee_cam_prior(),
            "samples": samples,
        },
    )
    for idx, q_tgt in enumerate(q_poses):
      if abort_flag:
        raise InterruptedError("Motion aborted by signal.")
      _log(f"[2/4] Pose {idx + 1}/{n_poses}: moving & settling...")
      move_arm_smooth(
          arm,
          q_tgt,
          joint_limits=(lo, hi),
          max_vel_rad_s=max_vel_rad_s,
          clock_fn=clock_fn,
          sleep_fn=sleep_fn,
          abort_check=lambda: abort_flag,
      )
      wait_settled(
          arm,
          clock_fn=clock_fn,
          sleep_fn=sleep_fn,
          abort_check=lambda: abort_flag,
      )
      link_camera.flush(2)
      qbf = np.asarray(arm.get_joint_pos(), np.float64)
      qb = qbf[:dof]
      img, ts = link_camera.read()
      qaf = np.asarray(arm.get_joint_pos(), np.float64)
      qa = qaf[:dof]
      qm = 0.5 * (qb + qa)
      qfm = 0.5 * (qbf + qaf) if qbf.shape == qaf.shape else qaf
      fn = f"pose_{idx:03d}.png"
      clib.atomic_write_image(sw_dir / fn, img)
      samples.append({
          "index": idx,
          "stage": "sweep",
          "image": fn,
          "timestamp": ts,
          "q_before": qb,
          "q_after": qa,
          "q_mid": qm,
          "q_full": qfm,
          "T_base_ee": kinematics.fk(qm),
      })
      clib.atomic_write_json(
          sw_dir / "samples.json",
          {
              "camera": link_camera.name,
              "intrinsics": link_camera.intrinsics,
              "T_ee_cam_prior": kinematics.t_ee_cam_prior(),
              "samples": samples,
          },
      )

    # [3/4] Smooth latency excitation from the already-settled final sweep pose
    # (avoids an extra transit back to mid_q; frame tracking runs after parking).
    if abort_flag:
      raise InterruptedError("Motion aborted by signal.")
    wave_q = q_poses[-1].copy()
    wj = list(
        dict.fromkeys(
            int(j)
            for j in (wave_joints if wave_joints else [0, max(1, dof - 2)])
        )
    )
    if any(j < 0 or j >= dof for j in wj):
      raise ValueError(f"wave_joints {wj!r} out of range [0, {dof}).")
    _log(
        f"[3/4] Running ~{latency_duration_s:.1f}s latency wave on joints"
        f" {wj}..."
    )
    amps = [
        max(
            0.0,
            min(
                a,
                0.6
                * max(
                    min(float(wave_q[j] - lo[j]), float(hi[j] - wave_q[j]))
                    - 0.05,
                    0.0,
                ),
            ),
        )
        for j, a in zip(wj, (0.14, 0.09))
    ]

    def _record_latency_sample() -> None:
      qm = np.asarray(arm.get_joint_pos(), np.float64)[:dof]
      tp_l.append(clock_fn())  # Timestamp proprio AFTER encoder read.
      qp_l.append(qm)
      fr, tsc = link_camera.read()
      gray = cv2.cvtColor(fr, cv2.COLOR_BGR2GRAY) if fr.ndim == 3 else fr.copy()
      raw_frames.append((tsc, gray))

    if hasattr(arm, "start_move_to") and callable(
        getattr(arm, "start_move_to")
    ):
      vel = min(float(max_vel_rad_s), HARD_MAX_VEL_RAD_S)
      q_plus, q_minus = wave_q.copy(), wave_q.copy()
      for j, a in zip(wj, amps):
        q_plus[j] = float(np.clip(wave_q[j] + a, lo[j], hi[j]))
        q_minus[j] = float(np.clip(wave_q[j] - a, lo[j], hi[j]))
      start_fn = getattr(arm, "start_move_to")
      t_wave0 = clock_fn()
      if latency_duration_s > 0.0 and any(a > 1e-4 for a in amps):
        leg_idx = 0
        while not abort_flag and (
            leg_idx < 2
            or (clock_fn() - t_wave0) < max(latency_duration_s - 0.8, 0.5)
        ):
          q_tgt = q_plus if leg_idx % 2 == 0 else q_minus
          dur = float(
              start_fn(_with_arm_joints(arm.get_joint_pos(), q_tgt, dof), vel)
          )
          if not (math.isfinite(dur) and dur > 0.0):
            break
          t_leg0 = clock_fn()
          while not abort_flag and (clock_fn() - t_leg0) < dur:
            _record_latency_sample()
            sleep_fn(0.001)
          leg_idx += 1
        if not abort_flag:
          dur = float(
              start_fn(_with_arm_joints(arm.get_joint_pos(), wave_q, dof), vel)
          )
          dur = dur if (math.isfinite(dur) and dur > 0.0) else 0.0
          t_leg0 = clock_fn()
          while not abort_flag and (clock_fn() - t_leg0) < (dur + 0.2):
            _record_latency_sample()
            sleep_fn(0.001)
    else:
      vel_cap = min(float(max_vel_rad_s), HARD_MAX_VEL_RAD_S)
      max_amp = max(amps) if amps else 0.0
      freq_hz = (
          min(0.5, vel_cap / (2.0 * math.pi * max_amp))
          if max_amp > 1e-6
          else 0.5
      )
      q_wave_read = clib.validate_finite_array(
          arm.get_joint_pos(), "q_wave_read", ndim=1
      )
      tr, t_prev = 0.0, clock_fn()
      while tr < latency_duration_s and not abort_flag:
        now = clock_fn()
        tr = min(latency_duration_s, tr + min(max(now - t_prev, 0.0), 0.03))
        t_prev = now
        env = 0.5 * (1.0 - math.cos(2.0 * math.pi * tr / latency_duration_s))
        qc = wave_q.copy()
        for j, a in zip(wj, amps):
          qc[j] += a * env * math.sin(2.0 * math.pi * freq_hz * tr)
        qc = np.clip(qc, lo[:dof], hi[:dof])
        arm.command_joint_pos(_with_arm_joints(q_wave_read, qc, dof))
        _record_latency_sample()
        sleep_fn(0.005)
    if tp_l:
      qm_end = np.asarray(arm.get_joint_pos(), np.float64)[:dof]
      tp_l.append(clock_fn())
      qp_l.append(qm_end)

    if with_repeatability and not abort_flag:
      _log("[3/4] Running 4-direction repeatability check...")
      rdir, r_s = sdir / "repeatability", []
      rdir.mkdir(parents=True, exist_ok=True)
      for si, sgn in enumerate((-1.0, 1.0, -1.0, 1.0)):
        qo = wave_q.copy()
        qo[0] = float(np.clip(wave_q[0] + sgn * 0.12, lo[0] + 0.1, hi[0] - 0.1))
        if dof >= 3:
          qo[1] = float(
              np.clip(wave_q[1] + sgn * 0.08, lo[1] + 0.1, hi[1] - 0.1)
          )
          qo[2] = float(
              np.clip(wave_q[2] - sgn * 0.08, lo[2] + 0.1, hi[2] - 0.1)
          )
        move_arm_smooth(
            arm,
            qo,
            joint_limits=(lo, hi),
            max_vel_rad_s=max_vel_rad_s,
            clock_fn=clock_fn,
            sleep_fn=sleep_fn,
            abort_check=lambda: abort_flag,
        )
        move_arm_smooth(
            arm,
            wave_q,
            joint_limits=(lo, hi),
            max_vel_rad_s=max_vel_rad_s,
            clock_fn=clock_fn,
            sleep_fn=sleep_fn,
            abort_check=lambda: abort_flag,
        )
        wait_settled(
            arm,
            clock_fn=clock_fn,
            sleep_fn=sleep_fn,
            abort_check=lambda: abort_flag,
        )
        link_camera.flush(2)
        qb_r = np.asarray(arm.get_joint_pos(), np.float64)[:dof]
        im, ts = link_camera.read()
        qa_r = np.asarray(arm.get_joint_pos(), np.float64)[:dof]
        qm_r = 0.5 * (qb_r + qa_r)
        fn = f"rep_{si:02d}.png"
        clib.atomic_write_image(rdir / fn, im)
        r_s.append({
            "image": fn,
            "direction": sgn,
            "timestamp": ts,
            "q_before": qb_r,
            "q_after": qa_r,
            "q_mid": qm_r,
            "T_base_ee": kinematics.fk(qm_r),
        })
      clib.atomic_write_json(
          rdir / "samples.json",
          {"intrinsics": link_camera.intrinsics, "samples": r_s},
      )
  finally:
    # [4/4] Always return smoothly to park pose before closing hardware.
    try:
      if arm_opened:
        _log("[4/4] Returning arm to park pose & closing hardware...")
        move_arm_smooth(
            arm,
            q_park,
            joint_limits=(lo, hi),
            max_vel_rad_s=min(max_vel_rad_s, DEFAULT_MAX_VEL_RAD_S),
            clock_fn=clock_fn,
            sleep_fn=sleep_fn,
        )
    finally:
      try:
        if cam_opened:
          link_camera.close()
      finally:
        try:
          if arm_opened:
            arm.close()
        finally:
          if old_int is not None:
            signal.signal(signal.SIGINT, old_int)
          if old_term is not None:
            signal.signal(signal.SIGTERM, old_term)

  if abort_flag:
    raise InterruptedError("Motion aborted by signal.")

  # Track cumulative common-corner displacement AFTER parking (no elevated-arm CPU stall),
  # using max_dim=640 for ~4x faster detection on HD frames while preserving exact corner IDs.
  if raw_frames:
    tv_l, vs_l = [], []
    prev_ids: np.ndarray | None = None
    prev_px: np.ndarray | None = None
    acc_uv = np.zeros(2, dtype=np.float64)
    for tsc, gray in raw_frames:
      det = clib.detect_charuco(gray, spec, multiscale=False, max_dim=640)
      if det.n_corners < 6 and max(gray.shape[:2]) > 640:
        det = clib.detect_charuco(gray, spec, multiscale=False)
      if det.n_corners < 6 or det.corner_ids is None or det.corners_px is None:
        continue
      cur_ids = np.asarray(det.corner_ids, dtype=np.int32).reshape(-1)
      cur_px = np.asarray(det.corners_px, dtype=np.float64).reshape(-1, 2)
      if prev_ids is None:
        acc_uv = np.mean(cur_px, axis=0)
      else:
        _, i_prev, i_cur = np.intersect1d(
            prev_ids, cur_ids, return_indices=True
        )
        if i_cur.size < 3:
          prev_ids, prev_px = cur_ids, cur_px
          continue
        acc_uv = acc_uv + np.mean(cur_px[i_cur] - prev_px[i_prev], axis=0)
      prev_ids, prev_px = cur_ids, cur_px
      tv_l.append(tsc)
      vs_l.append(acc_uv.copy())
    _log(f"[3/4] Latency wave tracked ({len(tv_l)}/{len(raw_frames)} frames).")
    if tp_l and tv_l:
      clib.atomic_write_npz(
          sdir / "latency_wave.npz",
          t_proprio=np.asarray(tp_l),
          q_proprio=np.vstack(qp_l),
          t_vis=np.asarray(tv_l),
          vis_signal=np.vstack(vs_l),
      )

  _log("[4/4] Arm parked; solving calibration & rendering overlays...")
  info_p = sdir / "session_info.json"
  s_info = clib.read_json_safe(info_p) if info_p.is_file() else {}
  resolved_base_type = (
      base_type
      if base_type is not None
      else str(s_info.get("base_type") or "fixed")
  )
  s_info.update({
      "board_spec": spec.to_dict(),
      "base_type": resolved_base_type,
      "q_park": q_park,
      "link_camera": link_camera.name,
      "world_cameras": world_meta,
      "skipped_world_cameras": skipped_world_cameras,
  })
  if getattr(kinematics, "xml_path", None):
    s_info["xml_path"] = str(getattr(kinematics, "xml_path"))
  if getattr(kinematics, "ee_site", None):
    s_info["ee_site"] = str(getattr(kinematics, "ee_site"))
  priors_fn = getattr(kinematics, "calibration_priors", None)
  eff_priors = priors_fn() if callable(priors_fn) else None
  if eff_priors is not None:
    s_info["priors"] = eff_priors.to_dict()
  clib.atomic_write_json(info_p, s_info)
  return clib.solve_session(
      sdir,
      robot_cal_path=robot_cal_path,
      fk_fn=kinematics.fk,
      xml_path=s_info.get("xml_path"),
      priors=eff_priors,
  )
