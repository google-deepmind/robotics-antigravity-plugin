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

"""Unified hardware and MuJoCo simulation controller for Franka FR3 Duo."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
import contextlib
import copy
import dataclasses
import json
import math
import pathlib
import threading
import time
import types
from typing import Any, Literal
import warnings
import weakref

import fr3_arm_controller
import fr3_camera_controller
import fr3_config
import fr3_model
import fr3_recording
import fr3_safety
import mujoco
import numpy as np
import robotiq_gripper_controller

__all__ = [
    "ArmPoseState",
    "CameraMeta",
    "ContactMoveResult",
    "Fr3DuoRobot",
    "MotionResult",
    "RobotState",
    "SceneObservation",
    "draw_fk_crosshairs",
    "save_observation_outputs",
]


_SAFETY_ROBOT_BODIES = frozenset({
    "franka_spine",
    "base",
    "head_link",
    "table",
})
_SIM_LOCK_CHUNK_S = 0.02
_SIM_GRIPPER_CHUNK_S = 0.01
_SIM_GRIPPER_STALL_RAW = 12
_SIM_GRIPPER_MAX_STEP_S = 1.5
_SIM_GRIPPER_MIN_MOVE_S = 0.12
_SIM_CONTACT_CHUNK_S = 0.01
_SIM_CONTACT_DEBOUNCE_STEPS = 2
# Intentionally held for process lifetime so foreign GL contexts never GC.
_DETACHED_FOREIGN_GL_HANDLES: list[tuple[Any, Any]] = []


def _safe_close(obj: Any) -> None:
  fn = getattr(obj, "close", None)
  if callable(fn):
    with contextlib.suppress(Exception):
      fn()


def _detach_foreign_renderer(renderer: Any) -> None:
  """Detaches GL handles so cross-thread GC avoids `EGL_BAD_ACCESS`."""
  mjr_ctx = getattr(renderer, "_mjr_context", None)
  gl_ctx = getattr(renderer, "_gl_context", None)
  if mjr_ctx is None and gl_ctx is None:
    return
  _DETACHED_FOREIGN_GL_HANDLES.append((mjr_ctx, gl_ctx))
  if hasattr(renderer, "_mjr_context"):
    with contextlib.suppress(Exception):
      renderer._mjr_context = None  # pylint: disable=protected-access
  if hasattr(renderer, "_gl_context"):
    with contextlib.suppress(Exception):
      renderer._gl_context = None  # pylint: disable=protected-access


def _build_safety_model(mj_model: Any) -> Any:
  """Returns an `MjModel` copy keeping only robot and tabletop colliders."""
  safety_model = copy.copy(mj_model)
  body_type = mujoco.mjtObj.mjOBJ_BODY
  geom_type = mujoco.mjtObj.mjOBJ_GEOM
  for gid in range(int(safety_model.ngeom)):
    if (
        int(safety_model.geom_contype[gid]) == 0
        and int(safety_model.geom_conaffinity[gid]) == 0
    ):
      continue
    bid = int(safety_model.geom_bodyid[gid])
    if bid == 0:
      gname = mujoco.mj_id2name(safety_model, geom_type, gid) or ""
      keep = gname == "table"
    else:
      bname = mujoco.mj_id2name(safety_model, body_type, bid) or ""
      keep = bname in _SAFETY_ROBOT_BODIES or bname.startswith(
          ("left/", "right/")
      )
    if not keep:
      safety_model.geom_contype[gid] = 0
      safety_model.geom_conaffinity[gid] = 0
  return safety_model


def _clear_dynamic_robot_margins(mj_model: Any) -> None:
  """Zeroes baked safety `geom_gap`/`geom_margin` on dynamic robot geoms.

  Full inter-arm clearance margins remain active on `Fr3DuoSafetyChecker`'s
  separate `safety_model` copy, while `mj_model` gets crisp surface contact so
  thin `< 30 mm` props do not suffer a 15 mm per-pad penetration dead-zone.

  Args:
    mj_model: Compiled dynamic physics `mujoco.MjModel` to update in place.
  """
  body_type = mujoco.mjtObj.mjOBJ_BODY
  for gid in range(int(mj_model.ngeom)):
    if (
        int(mj_model.geom_contype[gid]) == 0
        and int(mj_model.geom_conaffinity[gid]) == 0
    ):
      continue
    bid = int(mj_model.geom_bodyid[gid])
    bname = mujoco.mj_id2name(mj_model, body_type, bid) or ""
    if bname.startswith(("left/", "right/")):
      mj_model.geom_gap[gid] = 0.0
      mj_model.geom_margin[gid] = 0.0


def _json_default(obj: Any) -> Any:
  if isinstance(obj, np.ndarray):
    return obj.tolist()
  if isinstance(obj, np.generic):
    return obj.item()
  if isinstance(obj, pathlib.Path):
    return str(obj)
  if dataclasses.is_dataclass(obj) and not isinstance(obj, type):
    return dataclasses.asdict(obj)
  raise TypeError(f"Type {type(obj).__name__} is not JSON serializable")


@dataclasses.dataclass(frozen=True)
class ArmPoseState:
  """Full joint, TCP, wrench, gripper, and safety state for one FR3 arm."""

  q_rad: list[float]
  dq_rad: list[float]
  tau_j: list[float]
  tau_ext_base_6d: list[float]
  tcp_pos_base: list[float]
  tcp_rot_base: list[list[float]]
  o_t_ee_4x4: list[list[float]]
  fk_pos_error_m: float
  gripper_ratio: float
  gripper_status: robotiq_gripper_controller.RobotiqStatus
  current_errors: list[str]
  desk_audit: fr3_arm_controller.DeskAuditResult | None = None


@dataclasses.dataclass(frozen=True)
class RobotState:
  """Immutable synchronized bimanual state from `Fr3DuoRobot.read_state()`."""

  timestamp_s: float
  left: ArmPoseState
  right: ArmPoseState
  state_16d: list[float]

  def arm(self, side: fr3_config.ArmSide) -> ArmPoseState:
    """Returns `ArmPoseState` for `'left'` or `'right'`."""
    return (
        self.left
        if fr3_config.validate_arm_side(side) == "left"
        else self.right
    )


@dataclasses.dataclass
class CameraMeta:
  """Per-stream metadata attached to a `SceneObservation`."""

  backend: str
  width: int
  height: int
  timestamp_s: float | None = None
  age_s: float | None = None
  rectified: bool = False
  factory_calibrated: bool = False
  has_depth: bool = False


@dataclasses.dataclass
class SceneObservation:
  """Synchronized state, 4 RGB views, optional depths, and calibration."""

  timestamp_s: float
  mode: str
  dry_run: bool
  state: RobotState
  state_16d: list[float]
  frames: dict[str, np.ndarray]
  camera_meta: dict[str, CameraMeta]
  calibration: dict[str, fr3_camera_controller.CameraCalibration]
  z_table_m: float
  table_box_bounds: fr3_config.TableBounds
  saved_paths: dict[str, str] = dataclasses.field(default_factory=dict)
  depths: dict[str, np.ndarray] = dataclasses.field(default_factory=dict)


@dataclasses.dataclass
class MotionResult:
  """Result returned by `move_arm_waypoints` / `move_bimanual_waypoints`."""

  ok: bool
  aborted: bool
  dry_run: bool
  reason: str
  unwound_to_start: bool
  steps_executed: int
  final_left_q_rad: list[float]
  final_right_q_rad: list[float]
  final_q_rad: list[float] | None = None


@dataclasses.dataclass
class ContactMoveResult:
  """Result returned by `Fr3DuoRobot.move_cartesian_until_contact()`."""

  ok: bool
  contact_detected: bool
  aborted: bool
  dry_run: bool
  side: fr3_config.ArmSide
  reason: str
  steps_executed: int
  distance_moved_m: float
  final_force_n: float
  max_force_n: float
  final_tcp_pos_base: list[float]
  final_q_rad: list[float]
  max_opposing_force_n: float = 0.0
  max_delta_force_n: float = 0.0
  baseline_force_n: float = 0.0
  trigger_source: str = ""


def _compute_contact_startup_blank_ticks(
    traj_side: np.ndarray, *, settle_ticks: int = 20
) -> int:
  """Computes tared startup blanking ticks covering `traj_side`'s ramp-up."""
  n_ticks = int(traj_side.shape[0])
  if n_ticks < 2:
    return 0
  speeds = np.linalg.norm(np.diff(traj_side, axis=0), axis=1)
  peak = float(np.max(speeds))
  if peak <= 1e-12:
    return 0
  cruise = np.flatnonzero(speeds >= 0.95 * peak)
  if cruise.size == 0:
    return 0
  return min(int(cruise[0]) + 1 + max(0, int(settle_ticks)), n_ticks // 2)


def _build_bimanual_unwind_trajs(
    left_wps: Sequence[Sequence[float]],
    right_wps: Sequence[Sequence[float]],
    max_vel: float,
    max_acc: float,
) -> tuple[np.ndarray, np.ndarray]:
  """Builds smooth quintic unwind trajectories from recorded path samples."""
  return tuple(
      fr3_safety.generate_quintic_trajectory(
          fr3_safety.simplify_joint_polyline(wps),
          dt_s=0.001,
          max_vel_rad_s=max_vel,
          max_acc_rad_s2=max_acc,
      )
      for wps in (left_wps, right_wps)
  )


def _resolve_sides(
    side: fr3_config.ArmSide | None,
) -> tuple[fr3_config.ArmSide, ...]:
  if side is None:
    return fr3_config.ARM_SIDES
  return (fr3_config.validate_arm_side(side),)


def _abort_and_drain_workers(
    workers_to_drain: Sequence[fr3_arm_controller.ArmWorkerProcess],
    timeout_s: float = 1.5,
) -> None:
  """Signals abort on in-flight workers and drains replies within timeout."""
  pending = list(workers_to_drain)
  if not pending:
    return
  for worker in pending:
    with contextlib.suppress(Exception):
      worker.signal_abort()
  deadline = time.monotonic() + max(0.0, float(timeout_s))
  while pending and time.monotonic() < deadline:
    remaining: list[fr3_arm_controller.ArmWorkerProcess] = []
    for worker in pending:
      with contextlib.suppress(Exception):
        if worker.poll_done(0.01) is None:
          remaining.append(worker)
    pending = remaining


def _classify_sim_gripper_status(
    requested_raw: int,
    measured_raw: int,
    *,
    settled: bool,
    max_vel: float,
    force: float = 0.5,
    wait: bool = True,
    aborted: bool = False,
) -> tuple[int, bool, float]:
  """Classifies `(obj_status, goto_active, current_ma)` for physics sim."""
  idle_ma = 20.0 if measured_raw > 0 else 0.0
  if aborted or not wait:
    return 0, (not wait and not aborted), idle_ma
  if abs(requested_raw - measured_raw) < _SIM_GRIPPER_STALL_RAW:
    return 3, False, idle_ma
  if not settled and max_vel >= 0.05:
    return 0, True, idle_ma
  if requested_raw > measured_raw:
    clamped_f = min(1.0, max(0.2, float(force)))
    return 2, False, round(80.0 + 170.0 * clamped_f, 1)
  return 1, False, 120.0


_MIN_FK_OVERLAY_DEPTH_M = 0.02
_ARM_OVERLAY_STYLE: Mapping[
    fr3_config.ArmSide, tuple[tuple[int, int, int], str]
] = types.MappingProxyType({
    "left": ((0, 255, 255), "L"),
    "right": ((255, 128, 0), "R"),
})
_FK_GRID_OFFSETS = np.array(
    [
        [1.0, 0.0, 0.0],
        [-1.0, 0.0, 0.0],
        [0.0, 1.0, 0.0],
        [0.0, -1.0, 0.0],
        [2.0, 0.0, 0.0],
        [-2.0, 0.0, 0.0],
        [0.0, 2.0, 0.0],
        [0.0, -2.0, 0.0],
    ],
    dtype=np.float64,
)
_FK_GRID_OFFSETS.setflags(write=False)


def draw_fk_crosshairs(
    rgb: np.ndarray,
    cam_cal: fr3_camera_controller.CameraCalibration | None,
    tcp_positions: Mapping[fr3_config.ArmSide, Sequence[float] | np.ndarray],
    *,
    show_grid: bool = False,
    grid_step_m: float = 0.01,
) -> tuple[np.ndarray, dict[fr3_config.ArmSide, dict[str, float]]]:
  """Draws FK pinch crosshairs (cyan L / orange R) and optional planar ticks."""
  tile = np.ascontiguousarray(rgb, dtype=np.uint8).copy()
  tile_h, tile_w = int(tile.shape[0]), int(tile.shape[1])
  projected: dict[fr3_config.ArmSide, dict[str, float]] = {}
  if cam_cal is None or not tcp_positions:
    return tile, projected

  cv2_mod = fr3_camera_controller._require_cv2()  # pylint: disable=protected-access
  cal_scaled = copy.deepcopy(cam_cal)
  fr3_camera_controller.scale_camera_calibration(cal_scaled, tile_w, tile_h)
  k_mat = np.asarray(cal_scaled.K, dtype=np.float64)
  t_base_cam = np.asarray(cal_scaled.T_base_cam, dtype=np.float64)
  rad = max(6, min(18, int(round(min(tile_w, tile_h) * 0.025))))
  thick = 2 if min(tile_w, tile_h) >= 360 else 1

  for side, raw_pos in tcp_positions.items():
    tcp_pos = np.asarray(raw_pos, dtype=np.float64)
    uv, z_cam = fr3_model.project_base_points_opencv(tcp_pos, k_mat, t_base_cam)
    u_px, v_px, z_val = float(uv[0]), float(uv[1]), float(z_cam)
    if not (
        math.isfinite(u_px)
        and math.isfinite(v_px)
        and z_val > _MIN_FK_OVERLAY_DEPTH_M
        and 0.0 <= u_px < tile_w
        and 0.0 <= v_px < tile_h
    ):
      continue
    projected[side] = {
        "u": round(u_px, 1),
        "v": round(v_px, 1),
        "z_cam_m": round(z_val, 4),
    }
    col, tag = _ARM_OVERLAY_STYLE[side]
    ui, vi = int(round(u_px)), int(round(v_px))
    if show_grid and grid_step_m > 0.0:
      tick_col = (int(col[0] * 0.75), int(col[1] * 0.75), int(col[2] * 0.75))
      t_uv, t_z = fr3_model.project_base_points_opencv(
          tcp_pos[None, :] + _FK_GRID_OFFSETS * grid_step_m, k_mat, t_base_cam
      )
      for uv_row, tz_val in zip(t_uv, t_z, strict=True):
        tu, tv = float(uv_row[0]), float(uv_row[1])
        if (
            float(tz_val) > _MIN_FK_OVERLAY_DEPTH_M
            and 0.0 <= tu < tile_w
            and 0.0 <= tv < tile_h
        ):
          pt = (int(round(tu)), int(round(tv)))
          cv2_mod.line(tile, (ui, vi), pt, tick_col, 1, cv2_mod.LINE_AA)
          cv2_mod.circle(tile, pt, thick, col, -1, cv2_mod.LINE_AA)
    for pad_t, pad_r, draw_col in (
        (thick + 1, rad + 1, (0, 0, 0)),
        (thick, rad, col),
    ):
      cv2_mod.line(
          tile, (ui - pad_r, vi), (ui + pad_r, vi), draw_col, pad_t * 2
      )
      cv2_mod.line(
          tile, (ui, vi - pad_r), (ui, vi + pad_r), draw_col, pad_t * 2
      )
    tx = min(max(4, ui + rad + 4), max(4, tile_w - 18))
    ty = min(max(16, vi - 4), max(16, tile_h - 6))
    cv2_mod.putText(
        tile, tag, (tx, ty), cv2_mod.FONT_HERSHEY_SIMPLEX, 0.55, (0, 0, 0), 3
    )
    cv2_mod.putText(
        tile, tag, (tx, ty), cv2_mod.FONT_HERSHEY_SIMPLEX, 0.55, col, 1
    )
  return tile, projected


def save_observation_outputs(
    output_dir: str | pathlib.Path,
    observation: SceneObservation,
    contact_frames: Mapping[str, fr3_camera_controller.CameraFrame] | None = (
        None
    ),
) -> dict[str, str]:
  """Writes stream PNGs, optional depth NPYs, 2x2 sheet, and JSON summary."""
  out_dir = pathlib.Path(output_dir)
  out_dir.mkdir(parents=True, exist_ok=True)
  saved: dict[str, str] = {}
  cams = fr3_camera_controller.CANONICAL_CAMERAS
  for cam in cams:
    if cam in observation.frames:
      p = out_dir / f"{cam}.png"
      fr3_recording.save_rgb_png(observation.frames[cam], p)
      saved[cam] = str(p)
  for cam in sorted(observation.depths):
    p = out_dir / f"{cam}_depth_m.npy"
    np.save(p, np.ascontiguousarray(observation.depths[cam], dtype=np.float32))
    saved[f"{cam}_depth_m"] = str(p)
  sheet_src: Mapping[str, Any] = (
      contact_frames if contact_frames is not None else observation.frames
  )
  if all(cam in sheet_src for cam in cams):
    p = out_dir / "contact_sheet_2x2.png"
    fr3_recording.save_rgb_png(
        fr3_camera_controller.render_contact_sheet(sheet_src), p
    )
    saved["contact_sheet_2x2"] = str(p)
  json_path = out_dir / "observation.json"
  saved["observation_json"] = str(json_path)
  summary = {
      f.name: getattr(observation, f.name)
      for f in dataclasses.fields(observation)
      if f.name not in ("frames", "depths", "saved_paths")
  }
  summary["depth_cameras"] = sorted(observation.depths.keys())
  summary["saved_paths"] = dict(saved)
  json_path.write_text(
      json.dumps(summary, indent=2, default=_json_default) + "\n",
      encoding="utf-8",
  )
  return saved


class _HardwareHandles:
  """Owns live FCI workers, Robotiq grippers, and camera controller handles."""

  def __init__(self) -> None:
    self.workers: dict[
        fr3_config.ArmSide, fr3_arm_controller.ArmWorkerProcess
    ] = {}
    self.grippers: dict[
        fr3_config.ArmSide, robotiq_gripper_controller.RobotiqGripper
    ] = {}
    self.camera_ctrl: fr3_camera_controller.Fr3DuoCameraController | None = None

  def close(self) -> None:
    """Fault-isolated cleanup safe for `weakref.finalize`."""
    try:
      for worker in list(self.workers.values()):
        with contextlib.suppress(Exception):
          worker.stop()
      for gripper in list(self.grippers.values()):
        _safe_close(gripper)
      if self.camera_ctrl is not None:
        _safe_close(self.camera_ctrl)
    finally:
      self.workers.clear()
      self.grippers.clear()
      self.camera_ctrl = None


class Fr3DuoRobot:
  """Unified live hardware and MuJoCo simulation controller for FR3 Duo."""

  def __init__(
      self,
      config: fr3_config.RobotConfig | Mapping[str, Any] | None = None,
      *,
      mode: str = "hardware",
      dry_run: bool = False,
      read_only: bool = False,
      enable_depth: bool = False,
      realtime_mode: str = "auto",
      menagerie_dir: str | pathlib.Path | None = None,
      custom_spec: Any | None = None,
      sim_physics: bool = False,
  ) -> None:
    """Builds MJCF safety/sim models and configures hardware or sim mode.

    Args:
      config: Optional `RobotConfig` or dict; defaults to `default_sim_config()`
        in sim/dry-run mode or `RobotConfig()` in hardware mode.
      mode: `"sim"` or `"hardware"`.
      dry_run: When True, skips live FCI/serial actuation and validates offline.
      read_only: When True, disables all actuation methods.
      enable_depth: Enables depth capture by default in `observe_scene()`.
      realtime_mode: `"auto"`, `"enforce"`, or `"ignore"`.
      menagerie_dir: Optional override path to `mujoco_menagerie`.
      custom_spec: Optional `mujoco.MjSpec` (only valid in `mode="sim"`), e.g.,
        from `fr3_model.build_fr3_duo_spec()` with user-added `<freejoint/>`
        objects. When `None`, builds the canonical Duo MJCF.
      sim_physics: When True (only valid in `mode="sim"`), executes trajectories
        and grippers via MuJoCo position actuators + `mj_step`, computes
        contact-based external EE wrenches, and detects physical jaw stalls.

    Raises:
      ValueError: If `mode` is invalid or sim-only flags (`custom_spec`,
        `sim_physics=True`) are passed outside `mode="sim"`.
      TypeError: If `config` is neither `None`, `RobotConfig`, nor `Mapping`.
    """
    norm_mode = mode.strip().lower()
    if norm_mode not in ("sim", "hardware"):
      raise ValueError(
          f"Invalid robot mode={mode!r}; expected 'sim' or 'hardware'"
      )
    if norm_mode != "sim":
      if custom_spec is not None:
        raise ValueError(
            "custom_spec is only supported in mode='sim' "
            f"(got mode={mode!r})"
        )
      if sim_physics:
        raise ValueError(
            "sim_physics=True is only supported in mode='sim' "
            f"(got mode={mode!r})"
        )
    self.mode = norm_mode
    self.dry_run = bool(dry_run)
    self.read_only = bool(read_only)
    self.enable_depth = bool(enable_depth)
    self.sim_physics = bool(sim_physics)
    if config is None:
      self.config = (
          fr3_config.default_sim_config()
          if (norm_mode == "sim" or self.dry_run)
          else fr3_config.RobotConfig()
      )
    elif isinstance(config, fr3_config.RobotConfig):
      self.config = config
    elif isinstance(config, Mapping):
      self.config = fr3_config.RobotConfig.from_dict(config)
    else:
      raise TypeError(f"Expected RobotConfig or Mapping, got {type(config)!r}")

    is_live_hw = self.mode == "hardware" and not self.dry_run
    if is_live_hw:
      missing = fr3_config.validate_robot_config_complete(self.config)
      if missing:
        warnings.warn(
            "Incomplete/unconfirmed RobotConfig for live hardware mode "
            f"(missing: {', '.join(missing)}). Run `bringup.py` first.",
            UserWarning,
            stacklevel=2,
        )
    self.realtime_mode = str(realtime_mode or "auto")
    eff_rt = (
        self.realtime_mode
        if is_live_hw or self.realtime_mode != "enforce"
        else "ignore"
    )
    self.realtime_info = fr3_config.resolve_realtime_config(eff_rt)

    # Single lock guarding camera reads, per-thread mj.Renderer, mj_data, and
    # active recorder registration; _latest_state swaps atomically under GIL.
    self._camera_lock = threading.RLock()
    self._renderers: dict[int, tuple[Any, tuple[int, int], Any]] = {}
    self._active_recorder: fr3_recording.EpisodeRecorder | None = None

    if custom_spec is not None:
      self._mj_model, self._mjcf_xml = fr3_model.compile_fr3_duo_spec(
          custom_spec, add_gravcomp=self.sim_physics
      )
      safety_model = _build_safety_model(self._mj_model)
    else:
      self._mj_model, self._mjcf_xml = fr3_model.build_fr3_duo_mjcf(
          self.config,
          menagerie_dir=menagerie_dir,
          add_gravcomp=self.sim_physics,
      )
      safety_model = (
          copy.copy(self._mj_model) if self.sim_physics else self._mj_model
      )
    if self.sim_physics:
      _clear_dynamic_robot_margins(self._mj_model)
    self._mj_data = mujoco.MjData(self._mj_model)
    self._safety = fr3_safety.Fr3DuoSafetyChecker(
        self.config, mj_model=safety_model
    )
    self._arm_qpos_addrs: dict[fr3_config.ArmSide, list[int]] = {}
    self._arm_dof_addrs: dict[fr3_config.ArmSide, list[int]] = {}
    self._arm_act_ids: dict[fr3_config.ArmSide, list[int]] = {}
    self._gripper_act_id: dict[fr3_config.ArmSide, int] = {}
    self._gripper_driver_joints: dict[
        fr3_config.ArmSide, list[tuple[int, int, float, float]]
    ] = {}
    self._arm_body_ids: dict[fr3_config.ArmSide, frozenset[int]] = {}
    self._hand_body_ids: dict[fr3_config.ArmSide, frozenset[int]] = {}
    self._sim_gripper_status: dict[
        fr3_config.ArmSide, robotiq_gripper_controller.RobotiqStatus
    ] = {}
    self._sim_gripper_force: dict[fr3_config.ArmSide, float] = {
        side: 0.5 for side in fr3_config.ARM_SIDES
    }
    self._ee_site_ids: dict[fr3_config.ArmSide, int] = {}
    self._link0_in_base: dict[fr3_config.ArmSide, np.ndarray] = {}
    self._link0_inv: dict[fr3_config.ArmSide, np.ndarray] = {}

    self._mj_data.qpos[:] = self._mj_model.qpos0
    act_type = mujoco.mjtObj.mjOBJ_ACTUATOR
    for side in fr3_config.ARM_SIDES:
      q_addrs, d_addrs = fr3_model.arm_joint_qpos_and_dof_addrs(
          self._mj_model, side
      )
      self._arm_qpos_addrs[side], self._arm_dof_addrs[side] = q_addrs, d_addrs
      self._arm_act_ids[side] = [
          int(
              mujoco.mj_name2id(
                  self._mj_model, act_type, f"{side}/fr3_joint{i}"
              )
          )
          for i in range(1, 8)
      ]
      self._gripper_act_id[side] = int(
          mujoco.mj_name2id(
              self._mj_model, act_type, fr3_model.gripper_actuator_name(side)
          )
      )
      self._ee_site_ids[side] = fr3_model.resolve_ee_site_id(
          self._mj_model, side
      )
      arm_cfg = self.config.arms.arm(side)
      self._sim_gripper_status[side] = robotiq_gripper_controller.RobotiqStatus(
          True,
          False,
          3,
          0,
          0,
          0,
          0.0,
          calibrated_open_ratio=arm_cfg.gripper_open_ratio,
          calibrated_closed_ratio=arm_cfg.gripper_closed_ratio,
      )
      for qadr, val in zip(q_addrs, fr3_config.DEFAULT_REST_POSE_RAD[side]):
        self._mj_data.qpos[qadr] = float(val)
    if self.sim_physics:
      self._init_sim_physics_indices()
    self._sync_sim_ctrl_to_qpos()
    for side in fr3_config.ARM_SIDES:
      t_bl = fr3_arm_controller.compute_link0_in_base_transform_for_model(
          self._mj_model, side, self._mj_data
      )
      self._link0_in_base[side] = t_bl
      self._link0_inv[side] = np.linalg.inv(t_bl)

    self._ik_scratch = mujoco.MjData(self._mj_model)
    self._ik_jacp = np.zeros((3, int(self._mj_model.nv)), dtype=np.float64)
    self._ik_jacr = np.zeros((3, int(self._mj_model.nv)), dtype=np.float64)
    self._hw: _HardwareHandles | None = (
        _HardwareHandles() if is_live_hw else None
    )
    self._hw_finalizer: weakref.finalize | None = (
        weakref.finalize(self, self._hw.close)
        if self._hw is not None
        else None
    )
    self._connected = False
    self._latest_state: RobotState = self._build_sim_state()

  def _init_sim_physics_indices(self) -> None:
    """Indexes gripper driver joints and arm/hand bodies for dynamic sim."""
    jnt_type = mujoco.mjtObj.mjOBJ_JOINT
    body_type = mujoco.mjtObj.mjOBJ_BODY
    for side in fr3_config.ARM_SIDES:
      g_prefix = fr3_model.gripper_prefix(side)
      drivers: list[tuple[int, int, float, float]] = []
      for drv_name in (
          f"{g_prefix}right_driver_joint",
          f"{g_prefix}left_driver_joint",
      ):
        jid = int(mujoco.mj_name2id(self._mj_model, jnt_type, drv_name))
        if jid >= 0:
          j_lo = float(self._mj_model.jnt_range[jid, 0])
          j_hi = float(self._mj_model.jnt_range[jid, 1])
          if j_hi <= j_lo + 1e-6:
            j_lo, j_hi = 0.0, 0.8
          drivers.append((
              int(self._mj_model.jnt_qposadr[jid]),
              int(self._mj_model.jnt_dofadr[jid]),
              j_lo,
              j_hi,
          ))
      self._gripper_driver_joints[side] = drivers
      side_prefix = f"{side}/"
      arm_bodies = {
          bid
          for bid in range(int(self._mj_model.nbody))
          if (mujoco.mj_id2name(self._mj_model, body_type, bid) or "")
          .startswith(side_prefix)
      }
      self._arm_body_ids[side] = frozenset(arm_bodies)
      hand_root = int(
          mujoco.mj_name2id(self._mj_model, body_type, f"{side}/fr3_link7")
      )
      if hand_root < 0:
        hand_root = int(self._mj_model.site_bodyid[self._ee_site_ids[side]])
      hand_bodies: set[int] = set()
      for bid in arm_bodies:
        cur = bid
        while cur > 0:
          if cur == hand_root:
            hand_bodies.add(bid)
            break
          cur = int(self._mj_model.body_parentid[cur])
      self._hand_body_ids[side] = frozenset(hand_bodies)

  @property
  def mj_model(self) -> Any:
    """Compiled MuJoCo `MjModel` for the Duo cell."""
    return self._mj_model

  @property
  def mj_data(self) -> Any:
    """Active MuJoCo `MjData` state."""
    return self._mj_data

  @property
  def mjcf_xml(self) -> str:
    """Resolved MJCF XML string for the Duo cell."""
    return self._mjcf_xml

  @property
  def safety(self) -> fr3_safety.Fr3DuoSafetyChecker:
    """Configured `Fr3DuoSafetyChecker` used for motion pre-validation."""
    return self._safety

  def check_trajectory_safety(
      self,
      arm: fr3_config.ArmSide,
      waypoints: Sequence[Sequence[float]] | Sequence[float] | np.ndarray,
      *,
      other_arm_waypoints: (
          Sequence[Sequence[float]] | Sequence[float] | np.ndarray | None
      ) = None,
      z_table_m: float | None = None,
      min_clearance_m: float | None = None,
      allow_initial_table_lift: bool = False,
  ) -> tuple[bool, str]:
    """Pre-checks waypoints against limits, tabletop, and inter-arm clearance.

    Runs the same `Fr3DuoSafetyChecker` verification used by
    `move_arm_waypoints` / `move_bimanual_waypoints` without actuating hardware
    or stepping sim, checking linear chords between supplied waypoints (include
    live `q_now` as the first knot to check motion from the current state).

    Args:
      arm: Target arm (`"left"` or `"right"`).
      waypoints: Single 7-DOF joint vector or `(N, 7)` sequence of waypoints.
      other_arm_waypoints: Optional single 7-DOF pose or `(M, 7)` waypoint
        sequence for the other arm. When `None`, holds the other arm at its
        current `read_state()` joint configuration.
      z_table_m: Optional tabletop Z override (defaults to `config.z_table_m`).
      min_clearance_m: Optional inter-arm clearance override (defaults to
        `config.min_inter_arm_clearance_m`).
      allow_initial_table_lift: Allows initial tabletop lift-off tolerance.

    Returns:
      `(True, "")` when every waypoint and interpolated segment passes all
      safety checks, else `(False, reason)`.

    Raises:
      ValueError: If `arm` is invalid or any waypoint array has invalid shape
        or non-finite entries.
    """
    arm = fr3_config.validate_arm_side(arm)

    def _as_2d(raw: Any, label: str) -> np.ndarray:
      arr = np.asarray(raw, dtype=np.float64)
      if arr.ndim == 1:
        arr = arr.reshape(1, -1)
      if arr.ndim != 2 or arr.shape[0] == 0 or arr.shape[1] != 7:
        raise ValueError(
            f"{label} must have shape (7,) or (N, 7), got {arr.shape}"
        )
      if not np.all(np.isfinite(arr)):
        raise ValueError(f"{label} contains non-finite joint values")
      return arr

    wps_arm = _as_2d(waypoints, f"{arm} waypoints")
    other_side = fr3_config.other_arm_side(arm)
    stationary_sides: tuple[fr3_config.ArmSide, ...] = ()
    if other_arm_waypoints is None:
      other_q = fr3_safety.clamp_q_to_padded_limits(
          self.read_state().arm(other_side).q_rad
      ).reshape(1, 7)
      wps_other = other_q
      stationary_sides = (other_side,)
    else:
      wps_other = _as_2d(other_arm_waypoints, f"{other_side} waypoints")
      if wps_other.shape[0] == 1:
        stationary_sides = (other_side,)

    try:
      fr3_safety.validate_joint_waypoints(wps_arm)
      fr3_safety.validate_joint_waypoints(wps_other)
      max_vel, max_acc = self._resolve_speed_caps(None)

      def _to_traj(arr: np.ndarray) -> np.ndarray:
        if arr.shape[0] <= 1:
          return arr
        return fr3_safety.generate_quintic_trajectory(
            arr, dt_s=0.001, max_vel_rad_s=max_vel, max_acc_rad_s2=max_acc
        )

      traj_arm = _to_traj(wps_arm)
      traj_other = _to_traj(wps_other)
      traj_l = traj_arm if arm == "left" else traj_other
      traj_r = traj_other if arm == "left" else traj_arm
      self._safety.verify_bimanual_trajectory(
          traj_l,
          traj_r,
          z_table_m=z_table_m,
          min_clearance_m=min_clearance_m,
          allow_initial_table_lift=bool(allow_initial_table_lift),
          stationary_sides=stationary_sides,
      )
    except ValueError as exc:
      return False, str(exc)
    return True, ""

  # --- Live EpisodeRecorder seam (~45 LOC: 1 lock + GIL-atomic state swap) ---

  def get_latest_state_snapshot(self) -> RobotState:
    """Returns the latest immutable `RobotState` via GIL-atomic read."""
    return self._latest_state

  def _register_active_recorder(
      self, recorder: fr3_recording.EpisodeRecorder
  ) -> None:
    with self._camera_lock:
      if (
          self._active_recorder is not None
          and self._active_recorder is not recorder
      ):
        raise RuntimeError(
            "An episode recording is already active on this Fr3DuoRobot."
        )
      self._active_recorder = recorder

  def _unregister_active_recorder(
      self, recorder: fr3_recording.EpisodeRecorder
  ) -> None:
    with self._camera_lock:
      if self._active_recorder is recorder:
        self._active_recorder = None

  def _notify_recorder(self, event: str) -> None:
    rec = self._active_recorder
    if rec is not None and rec.is_recording:
      rec.log_state(event=event)

  def _capture_recording_frames(
      self, *, width: int = 1280, height: int = 720
  ) -> tuple[dict[str, fr3_camera_controller.CameraFrame], dict[str, float]]:
    _, _, _, contact, _, _ = self._capture_canonical_batch(
        width=width, height=height, include_depth=False
    )
    return contact, {k: float(v.timestamp_s) for k, v in contact.items()}

  def close_thread_renderer(self) -> None:
    """Closes only the calling thread's offscreen MuJoCo GL renderer."""
    with self._camera_lock:
      entry = self._renderers.pop(threading.get_ident(), None)
    if entry is not None:
      _safe_close(entry[0])

  def record_episode(
      self,
      output_dir: str | pathlib.Path,
      *,
      fps: float = 10.0,
      width: int = 1280,
      height: int = 720,
      phase: str = "episode",
  ) -> fr3_recording.EpisodeRecorder:
    """Starts and returns a context-managed `EpisodeRecorder` for this robot."""
    return fr3_recording.EpisodeRecorder(
        self, output_dir, fps=fps, width=width, height=height, phase=phase
    ).start()

  def stop_recording(self) -> fr3_recording.EpisodeSummary | None:
    """Stops any active `EpisodeRecorder` and returns its `EpisodeSummary`."""
    rec = self._active_recorder
    return rec.stop() if rec is not None else None

  # --- Connection & lifecycle ---

  @property
  def is_connected(self) -> bool:
    """Whether the robot session is currently connected."""
    return self._connected

  def connect(self) -> None:
    """Connects hardware workers and grippers when `mode == 'hardware'`."""
    if self._connected:
      return
    if self.dry_run or self._hw is None:
      self._connected = True
      return
    if self._hw_finalizer is None or not self._hw_finalizer.alive:
      self._hw_finalizer = weakref.finalize(self, self._hw.close)
    self.realtime_info = fr3_config.resolve_realtime_config(self.realtime_mode)
    rt_name = self.realtime_info.realtime_config
    try:
      for side in fr3_config.ARM_SIDES:
        arm_cfg = self.config.arms.arm(side)
        if not arm_cfg.ip:
          continue
        worker = fr3_arm_controller.ArmWorkerProcess(side, arm_cfg.ip, rt_name)
        worker.start()
        self._hw.workers[side] = worker
        if arm_cfg.gripper_port:
          gripper = robotiq_gripper_controller.RobotiqGripper(
              port=arm_cfg.gripper_port,
              open_ratio=arm_cfg.gripper_open_ratio,
              closed_ratio=arm_cfg.gripper_closed_ratio,
          )
          gripper.connect()
          self._hw.grippers[side] = gripper
        if not self.read_only:
          rec = worker.recover_errors()
          if rec.had_errors and not rec.recovered:
            warnings.warn(
                f"FR3 {side} arm has unrecovered FCI errors on connect: "
                f"errors_after={list(rec.errors_after)}, error={rec.error}",
                RuntimeWarning,
                stacklevel=2,
            )
          else:
            self._require_arm_idle(side, context="connect")
    except Exception:
      self._hw.close()
      raise
    self._connected = True

  def close(self) -> None:
    """Cleanly shuts down recordings, worker processes, grippers, and GL."""
    try:
      self.stop_recording()
    finally:
      if self._hw_finalizer is not None:
        self._hw_finalizer.detach()
        self._hw_finalizer = None
      try:
        if self._hw is not None:
          self._hw.close()
      finally:
        caller_tid = threading.get_ident()
        with self._camera_lock:
          entries = list(self._renderers.items())
          self._renderers.clear()
        for tid, entry in entries:
          if tid == caller_tid:
            _safe_close(entry[0])
          else:
            _detach_foreign_renderer(entry[0])
        self._connected = False

  def __enter__(self) -> Fr3DuoRobot:
    self.connect()
    return self

  def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
    self.close()

  def _ensure_connected(self) -> None:
    if not self._connected:
      self.connect()

  def _require_writable(self) -> None:
    if self.read_only:
      raise RuntimeError(
          "Fr3DuoRobot is in read_only=True mode; actuation is disabled"
      )

  def _require_arm_idle(
      self, side: fr3_config.ArmSide, *, context: str
  ) -> None:
    assert self._hw is not None
    mode = str(self._hw.workers[side].read_state().get("robot_mode") or "")
    mode = mode.strip()
    if mode and not fr3_arm_controller.is_idle_robot_mode(mode):
      arm_ip = self.config.arms.arm(side).ip
      raise RuntimeError(
          f"FR3 {side} arm ({arm_ip}) is in robot_mode={mode!r} (expected "
          f"Idle) during {context}; release E-stop / unlock joints / enable "
          "FCI, or pass read_only=True."
      )

  def _prepare_workers_for_motion(
      self, sides: Sequence[fr3_config.ArmSide], *, context: str
  ) -> None:
    """Recovers FCI errors and enforces Idle mode before live motion."""
    assert self._hw is not None
    for side in sides:
      rec = self._hw.workers[side].recover_errors()
      if rec.had_errors and not rec.recovered:
        raise RuntimeError(
            f"FR3 {side} arm has unrecoverable FCI errors before {context}: "
            f"errors_after={list(rec.errors_after)}, error={rec.error}"
        )
      self._require_arm_idle(side, context=context)

  def recover_errors(
      self, side: fr3_config.ArmSide | None = None
  ) -> dict[fr3_config.ArmSide, fr3_arm_controller.ErrorRecoveryResult]:
    """Checks for FCI errors/reflex and runs automatic recovery if needed."""
    self._require_writable()
    sides = _resolve_sides(side)
    if self.dry_run or self._hw is None:
      return {s: fr3_arm_controller.ErrorRecoveryResult() for s in sides}
    self._ensure_connected()
    return {
        s: self._hw.workers[s].recover_errors()
        for s in sides
        if s in self._hw.workers
    }

  # --- Sim helpers ---

  def _sim_timestep(self) -> float:
    return max(1e-5, float(self._mj_model.opt.timestep))

  def _sync_sim_ctrl_to_qpos(self) -> None:
    for side in fr3_config.ARM_SIDES:
      for qadr, aid in zip(
          self._arm_qpos_addrs[side], self._arm_act_ids[side]
      ):
        if aid >= 0:
          self._mj_data.ctrl[aid] = float(self._mj_data.qpos[qadr])
    mujoco.mj_forward(self._mj_model, self._mj_data)

  def _read_sim_q_locked(self, side: fr3_config.ArmSide) -> np.ndarray:
    """Reads `side`'s 7-DOF joint positions from `mj_data` under lock."""
    return np.array(
        [self._mj_data.qpos[i] for i in self._arm_qpos_addrs[side]],
        dtype=np.float64,
    )

  def _set_arm_ctrl_locked(
      self, q_left: np.ndarray, q_right: np.ndarray
  ) -> None:
    for side, q_vec in zip(fr3_config.ARM_SIDES, (q_left, q_right)):
      for val, aid in zip(q_vec, self._arm_act_ids[side]):
        if aid >= 0:
          self._mj_data.ctrl[aid] = float(val)

  def _step_sim_targets(
      self, q_left: np.ndarray, q_right: np.ndarray
  ) -> None:
    """Teleports bimanual joints kinematically (`sim_physics=False`)."""
    with self._camera_lock:
      for side, q_vec in zip(fr3_config.ARM_SIDES, (q_left, q_right)):
        for val, qadr, dadr, aid in zip(
            q_vec,
            self._arm_qpos_addrs[side],
            self._arm_dof_addrs[side],
            self._arm_act_ids[side],
        ):
          if aid >= 0:
            self._mj_data.ctrl[aid] = float(val)
          self._mj_data.qpos[qadr] = float(val)
          self._mj_data.qvel[dadr] = 0.0
      mujoco.mj_forward(self._mj_model, self._mj_data)
    if self._active_recorder is not None:
      self._latest_state = self._build_sim_state()

  def _settle_sim_arms(
      self,
      q_left: np.ndarray,
      q_right: np.ndarray,
      *,
      max_duration_s: float = 0.15,
      min_duration_s: float = 0.04,
  ) -> None:
    """Holds arm actuator targets briefly so dynamic motion settles smoothly."""
    model_dt = self._sim_timestep()
    max_steps = max(1, int(round(max_duration_s / model_dt)))
    min_steps = max(1, int(round(min_duration_s / model_dt)))
    chunk_steps = max(1, int(round(_SIM_LOCK_CHUNK_S / model_dt)))
    done = 0
    while done < max_steps:
      n_sub = min(chunk_steps, max_steps - done)
      with self._camera_lock:
        self._set_arm_ctrl_locked(q_left, q_right)
        for _ in range(n_sub):
          mujoco.mj_step(self._mj_model, self._mj_data)
        max_dq = 0.0
        for side in fr3_config.ARM_SIDES:
          for dadr in self._arm_dof_addrs[side]:
            max_dq = max(max_dq, abs(float(self._mj_data.qvel[dadr])))
      done += n_sub
      if self._active_recorder is not None:
        self._latest_state = self._build_sim_state()
      if done >= min_steps and max_dq < 5e-3:
        break

  def _read_sim_gripper_driver_locked(
      self, arm: fr3_config.ArmSide
  ) -> tuple[int, float, float] | None:
    """Returns `(measured_raw, mean_rad, max_abs_vel)` for `arm`'s drivers."""
    drivers = self._gripper_driver_joints.get(arm)
    if not drivers:
      return None
    fracs: list[float] = []
    angles: list[float] = []
    vels: list[float] = []
    for qadr, dadr, j_lo, j_hi in drivers:
      ang = float(self._mj_data.qpos[qadr])
      angles.append(ang)
      fracs.append(max(0.0, min(1.0, (ang - j_lo) / (j_hi - j_lo))))
      vels.append(abs(float(self._mj_data.qvel[dadr])))
    measured_raw = int(round((sum(fracs) / len(fracs)) * 255.0))
    return measured_raw, sum(angles) / len(angles), max(vels)

  def _compute_sim_ee_wrench_locked(
      self, side: fr3_config.ArmSide
  ) -> np.ndarray:
    """Computes net 6-D `+w_env_on_robot` contact wrench on `side`'s hand."""
    hand_bodies = self._hand_body_ids[side]
    arm_bodies = self._arm_body_ids[side]
    site_id = self._ee_site_ids[side]
    p_ee = np.asarray(self._mj_data.site_xpos[site_id], dtype=np.float64)
    net_f = np.zeros(3, dtype=np.float64)
    net_t = np.zeros(3, dtype=np.float64)
    c_wrench = np.zeros(6, dtype=np.float64)
    geom_bodyid = self._mj_model.geom_bodyid
    for con_i in range(int(self._mj_data.ncon)):
      con = self._mj_data.contact[con_i]
      if int(con.efc_address) < 0:
        continue
      g1, g2 = int(con.geom1), int(con.geom2)
      if g1 < 0 or g2 < 0:
        continue
      b1 = int(geom_bodyid[g1])
      b2 = int(geom_bodyid[g2])
      b1_hand, b2_hand = b1 in hand_bodies, b2 in hand_bodies
      if b1_hand == b2_hand:
        continue
      if (b1_hand and b2 in arm_bodies) or (b2_hand and b1 in arm_bodies):
        continue
      mujoco.mj_contactForce(self._mj_model, self._mj_data, con_i, c_wrench)
      frame = np.asarray(con.frame, dtype=np.float64).reshape(3, 3)
      # con.frame rows are [normal, t1, t2] with normal from geom1 -> geom2,
      # so frame.T @ c_wrench[:3] is force exerted by geom1 on geom2.
      sign = 1.0 if b2_hand else -1.0
      f_world = sign * (frame.T @ c_wrench[:3])
      t_world = sign * (frame.T @ c_wrench[3:6])
      net_f += f_world
      net_t += t_world + np.cross(
          np.asarray(con.pos, dtype=np.float64) - p_ee, f_world
      )
    return np.concatenate([net_f, net_t]).astype(np.float64)

  def step_sim(self, duration_s: float = 0.2) -> RobotState:
    """Advances MuJoCo physics by `duration_s` seconds and returns `RobotState`.

    Only valid in `mode="sim"`. Steps `mj_step` in short `_camera_lock` chunks
    so background `EpisodeRecorder` threads are not starved, letting released
    or placed `<freejoint/>` objects settle under gravity.

    Args:
      duration_s: Simulation duration to advance in seconds (must be finite
        and `>= 0.0`).

    Returns:
      Updated bimanual `RobotState` after stepping.

    Raises:
      RuntimeError: If `read_only=True` or called when `self.mode != "sim"`.
      ValueError: If `duration_s` is negative or non-finite.
    """
    self._require_writable()
    if self.mode != "sim":
      raise RuntimeError(
          f"step_sim() is only valid in mode='sim' (got mode={self.mode!r})"
      )
    dur = float(duration_s)
    if not math.isfinite(dur) or dur < 0.0:
      raise ValueError(
          f"duration_s must be finite and >= 0, got {duration_s!r}"
      )
    if dur > 0.0:
      model_dt = self._sim_timestep()
      total_steps = max(1, int(round(dur / model_dt)))
      chunk_steps = max(1, int(round(_SIM_LOCK_CHUNK_S / model_dt)))
      remaining = total_steps
      while remaining > 0:
        n_sub = min(chunk_steps, remaining)
        with self._camera_lock:
          for _ in range(n_sub):
            mujoco.mj_step(self._mj_model, self._mj_data)
        remaining -= n_sub
        if self._active_recorder is not None:
          self._latest_state = self._build_sim_state()
    return self.read_state()

  def _sync_sim_qpos_no_actuators(
      self, side: fr3_config.ArmSide, q_rad: Sequence[float]
  ) -> None:
    with self._camera_lock:
      for val, qadr in zip(q_rad, self._arm_qpos_addrs[side]):
        self._mj_data.qpos[qadr] = float(val)
      mujoco.mj_forward(self._mj_model, self._mj_data)

  def _prepare_renderer(self, width: int, height: int) -> tuple[Any, Any]:
    """Returns calling thread's offscreen `mj.Renderer` synced to `mj_data`."""
    w, h = int(width), int(height)
    tid = threading.get_ident()
    old_renderer = None
    with self._camera_lock:
      entry = self._renderers.get(tid)
      if entry is not None and entry[1] != (h, w):
        old_renderer = self._renderers.pop(tid)[0]
        entry = None
    if old_renderer is not None:
      _safe_close(old_renderer)
    if entry is None:
      renderer = mujoco.Renderer(self._mj_model, height=h, width=w)
      scratch = mujoco.MjData(self._mj_model)
      with self._camera_lock:
        self._renderers[tid] = (renderer, (h, w), scratch)
    else:
      renderer, _, scratch = entry
    with self._camera_lock:
      scratch.qpos[:] = self._mj_data.qpos
    mujoco.mj_forward(self._mj_model, scratch)
    return renderer, scratch

  def _render_sim_views(
      self, width: int, height: int, *, include_depth: bool
  ) -> tuple[dict[str, np.ndarray], dict[str, np.ndarray] | None]:
    """Renders 4 canonical sim RGB views (and optional wrist-only depth)."""
    # Match live FR3 Duo sensing: ZED head cameras are RGB-only; D405 wrists
    # provide aligned metric depth when include_depth=True.
    renderer, data = self._prepare_renderer(width, height)
    frames: dict[str, np.ndarray] = {}
    depths: dict[str, np.ndarray] | None = {} if include_depth else None
    zfar = float(self._mj_model.stat.extent * self._mj_model.vis.map.zfar)
    has_zfar = math.isfinite(zfar) and zfar > 0.0
    if include_depth:
      renderer.disable_depth_rendering()
    for cam in fr3_camera_controller.CANONICAL_CAMERAS:
      mj_cam = fr3_model.resolve_mjcf_camera_name(self._mj_model, cam)
      renderer.update_scene(data, camera=mj_cam)
      frames[cam] = np.ascontiguousarray(renderer.render(), dtype=np.uint8)
      if depths is not None and cam.startswith("wrist_camera_"):
        renderer.enable_depth_rendering()
        try:
          raw_d = np.asarray(renderer.render(), dtype=np.float32)
        finally:
          renderer.disable_depth_rendering()
        valid = np.isfinite(raw_d) & (raw_d > 0.0)
        if has_zfar:
          valid &= raw_d < (0.99 * zfar)
        depths[cam] = np.ascontiguousarray(
            np.where(valid, raw_d, 0.0), dtype=np.float32
        )
    return frames, depths

  # --- State & observation ---

  def _build_arm_pose(
      self,
      side: fr3_config.ArmSide,
      q_rad: np.ndarray,
      g_status: robotiq_gripper_controller.RobotiqStatus,
      *,
      dq_rad: Sequence[float] = (0.0,) * 7,
      tau_j: Sequence[float] = (0.0,) * 7,
      wrench_6d: Sequence[float] = (0.0,) * 6,
      fk_pos_error_m: float = 0.0,
      o_t_ee_4x4: np.ndarray | None = None,
      tcp_fk: tuple[np.ndarray, np.ndarray] | None = None,
      current_errors: Sequence[str] = (),
      desk_audit: fr3_arm_controller.DeskAuditResult | None = None,
  ) -> ArmPoseState:
    """Assembles an immutable `ArmPoseState` with TCP FK and `O_T_EE`."""
    if o_t_ee_4x4 is None or tcp_fk is None:
      tcp_pos, tcp_rot = fr3_model.compute_arm_fk(self._mj_model, side, q_rad)
      t_base_tcp = np.eye(4, dtype=np.float64)
      t_base_tcp[:3, :3], t_base_tcp[:3, 3] = tcp_rot, tcp_pos
      o_t_ee_4x4 = self._link0_inv[side] @ t_base_tcp
    else:
      tcp_pos, tcp_rot = tcp_fk
    return ArmPoseState(
        q_rad=[float(x) for x in q_rad],
        dq_rad=[float(x) for x in dq_rad],
        tau_j=[float(x) for x in tau_j],
        tau_ext_base_6d=[float(x) for x in wrench_6d],
        tcp_pos_base=[float(x) for x in tcp_pos],
        tcp_rot_base=[[float(v) for v in row] for row in tcp_rot.tolist()],
        o_t_ee_4x4=[[float(v) for v in row] for row in o_t_ee_4x4.tolist()],
        fk_pos_error_m=float(fk_pos_error_m),
        gripper_ratio=float(g_status.position_ratio),
        gripper_status=g_status,
        current_errors=list(current_errors),
        desk_audit=desk_audit,
    )

  def _read_sim_arm_pose(self, side: fr3_config.ArmSide) -> ArmPoseState:
    """Reads one arm's state from MuJoCo `mj_data`."""
    phys_wrench: np.ndarray | None = None
    with self._camera_lock:
      q = self._read_sim_q_locked(side)
      dq = np.array(
          [self._mj_data.qvel[i] for i in self._arm_dof_addrs[side]],
          dtype=np.float64,
      )
      tau = np.array(
          [self._mj_data.qfrc_bias[i] for i in self._arm_dof_addrs[side]],
          dtype=np.float64,
      )
      g_st = self._sim_gripper_status[side]
      if self.sim_physics:
        phys_wrench = self._compute_sim_ee_wrench_locked(side)
        drv = self._read_sim_gripper_driver_locked(side)
        if drv is not None:
          meas_raw, _, max_vel = drv
          obj_status, goto_active, current_ma = (
              g_st.obj_status,
              g_st.goto_active,
              g_st.current_ma,
          )
          slipped_to_target = (
              meas_raw != g_st.measured_pos_raw
              and obj_status == 2
              and abs(g_st.requested_pos_raw - meas_raw)
              < _SIM_GRIPPER_STALL_RAW
          )
          if (goto_active and max_vel < 0.05) or slipped_to_target:
            obj_status, goto_active, current_ma = _classify_sim_gripper_status(
                g_st.requested_pos_raw,
                meas_raw,
                settled=True,
                max_vel=max_vel,
                force=self._sim_gripper_force[side],
            )
          if (meas_raw, obj_status, goto_active, current_ma) != (
              g_st.measured_pos_raw,
              g_st.obj_status,
              g_st.goto_active,
              g_st.current_ma,
          ):
            g_st = dataclasses.replace(
                g_st,
                measured_pos_raw=meas_raw,
                obj_status=obj_status,
                goto_active=goto_active,
                current_ma=current_ma,
            )
            self._sim_gripper_status[side] = g_st
    if phys_wrench is not None:
      wrench = phys_wrench
    else:
      r_bl = self._link0_in_base[side][:3, :3]
      wrench = fr3_arm_controller.compute_ext_wrench_base_6d(
          None, self._mj_model, side, q, tau, r_bl
      )
    return self._build_arm_pose(
        side, q, g_st, dq_rad=dq, tau_j=tau, wrench_6d=wrench
    )

  def _build_sim_state(self) -> RobotState:
    """Constructs a full bimanual `RobotState` from MuJoCo `mj_data`."""
    left = self._read_sim_arm_pose("left")
    right = self._read_sim_arm_pose("right")
    s16 = [
        *left.q_rad,
        left.gripper_ratio,
        *right.q_rad,
        right.gripper_ratio,
    ]
    return RobotState(time.monotonic(), left, right, s16)

  def read_state(self) -> RobotState:
    """Reads dual-arm joints, TCP, external wrench, gripper, and 16-D state."""
    if not self._connected and self._hw is not None:
      self.connect()
    if self._hw is None:
      state = self._build_sim_state()
      self._latest_state = state
      return state
    entries: dict[fr3_config.ArmSide, ArmPoseState] = {}
    for side in fr3_config.ARM_SIDES:
      if side not in self._hw.workers:
        entries[side] = self._read_sim_arm_pose(side)
        continue
      t_bl = self._link0_in_base[side]
      r_bl = t_bl[:3, :3]
      hw = self._hw.workers[side].read_state()
      q = np.asarray(hw["q"], dtype=np.float64)
      dq = np.asarray(hw["dq"], dtype=np.float64)
      tau = np.asarray(hw["tau_j"], dtype=np.float64)
      o_t_ee = fr3_safety.unpack_o_t_ee(hw["o_t_ee"])
      self._sync_sim_qpos_no_actuators(side, q)
      g_st = (
          self._hw.grippers[side].read_status()
          if side in self._hw.grippers
          else self._sim_gripper_status[side]
      )
      tcp_pos, tcp_rot = fr3_model.compute_arm_fk(self._mj_model, side, q)
      fk_err = fr3_arm_controller.compute_fk_pos_error_m(
          tcp_pos, t_bl, o_t_ee, hw.get("f_t_ee")
      )
      wrench = fr3_arm_controller.compute_ext_wrench_base_6d(
          hw, self._mj_model, side, q, tau, r_bl
      )
      audit = fr3_arm_controller.audit_arm_desk_config(
          side,
          hw,
          r_bl,
          fk_pos_error_m=fk_err,
          free_air_force_norm_n=float(np.linalg.norm(wrench[:3])),
      )
      entries[side] = self._build_arm_pose(
          side,
          q,
          g_st,
          dq_rad=dq,
          tau_j=tau,
          wrench_6d=wrench,
          fk_pos_error_m=fk_err,
          o_t_ee_4x4=o_t_ee,
          tcp_fk=(tcp_pos, tcp_rot),
          current_errors=audit.current_errors,
          desk_audit=audit,
      )
    left, right = entries["left"], entries["right"]
    s16 = [
        *left.q_rad,
        left.gripper_ratio,
        *right.q_rad,
        right.gripper_ratio,
    ]
    state = RobotState(time.monotonic(), left, right, s16)
    self._latest_state = state
    return state

  def _capture_hw_cameras(
      self, *, include_depth: bool
  ) -> tuple[
      dict[str, fr3_camera_controller.CameraFrame],
      dict[str, fr3_camera_controller.CameraCalibration],
  ]:
    """Lazily opens hardware cameras under `_camera_lock` and reads frames."""
    assert self._hw is not None
    want_depth = bool(self.enable_depth or include_depth)
    with self._camera_lock:
      if self._hw.camera_ctrl is None:
        ctrl = fr3_camera_controller.Fr3DuoCameraController(
            self.config.cameras, enable_depth=want_depth
        )
        try:
          ctrl.open()
        except Exception:
          _safe_close(ctrl)
          raise
        self._hw.camera_ctrl = ctrl
      elif want_depth and not self._hw.camera_ctrl.enable_depth:
        self._hw.camera_ctrl.set_depth_enabled(True)
      return (
          self._hw.camera_ctrl.capture_all(),
          self._hw.camera_ctrl.get_hardware_calibration(),
      )

  def _capture_canonical_batch(
      self,
      *,
      width: int = 1280,
      height: int = 720,
      timestamp_s: float | None = None,
      include_depth: bool = False,
  ) -> tuple[
      dict[str, np.ndarray],
      dict[str, np.ndarray],
      dict[str, CameraMeta],
      dict[str, fr3_camera_controller.CameraFrame],
      dict[str, fr3_camera_controller.CameraCalibration],
      bool,
  ]:
    """Captures all 4 canonical views from live hardware or MuJoCo sim."""
    is_live_hw = self._hw is not None
    if is_live_hw:
      raw_batch, hw_cal = self._capture_hw_cameras(include_depth=include_depth)
      now_s = time.monotonic()
    else:
      now_s = time.monotonic() if timestamp_s is None else float(timestamp_s)
      rendered, sim_depths = self._render_sim_views(
          width, height, include_depth=include_depth
      )
      raw_batch = fr3_camera_controller.build_sim_camera_frames(
          rendered, now_s, sim_depths
      )
      hw_cal = {}
    frames, depths, meta, contact = {}, {}, {}, {}
    for cam in fr3_camera_controller.CANONICAL_CAMERAS:
      if cam not in raw_batch:
        raise RuntimeError(f"Missing canonical camera frame {cam!r}.")
      item = raw_batch[cam]
      rgb = np.ascontiguousarray(item.rgb, dtype=np.uint8)
      raw_d = item.depth_m if include_depth else None
      if raw_d is not None:
        depths[cam] = np.ascontiguousarray(raw_d, dtype=np.float32)
      frames[cam] = rgb
      meta[cam] = CameraMeta(
          backend=str(item.backend),
          width=int(rgb.shape[1]),
          height=int(rgb.shape[0]),
          timestamp_s=float(item.timestamp_s) if is_live_hw else None,
          age_s=float(item.age_s(now_s)) if is_live_hw else None,
          has_depth=raw_d is not None,
      )
      contact[cam] = item
    return frames, depths, meta, contact, hw_cal, is_live_hw

  def observe_scene(
      self,
      *,
      output_dir: str | pathlib.Path | None = None,
      width: int = 1280,
      height: int = 720,
      include_depth: bool | None = None,
  ) -> SceneObservation:
    """Returns synchronized state, 4 RGB views, optional depth, and cal."""
    use_depth = bool(
        self.enable_depth if include_depth is None else include_depth
    )
    state = self.read_state()
    ts = float(state.timestamp_s)
    frames, depths, meta, contact, hw_cal, is_live_hw = (
        self._capture_canonical_batch(
            width=width, height=height, timestamp_s=ts, include_depth=use_depth
        )
    )
    res_wh = None if is_live_hw else (int(width), int(height))
    calibration = fr3_model.get_camera_calibration_opencv(
        self._mj_model,
        state.left.q_rad,
        state.right.q_rad,
        resolution_wh=res_wh,
    )
    for cam, c_cal in calibration.items():
      c_cal.extrinsics_calibrated = cam in self.config.cameras.extrinsics
    if is_live_hw:
      fr3_camera_controller.apply_rectified_camera_calibration(
          calibration, hw_cal
      )
      for cam, c_cal in calibration.items():
        if cam in meta:
          meta[cam].rectified = bool(c_cal.rectified)
          meta[cam].factory_calibrated = bool(c_cal.factory_calibrated)
        if not (c_cal.rectified or c_cal.factory_calibrated) and cam in frames:
          rgb = frames[cam]
          fr3_camera_controller.scale_camera_calibration(
              c_cal, int(rgb.shape[1]), int(rgb.shape[0])
          )
    obs = SceneObservation(
        timestamp_s=ts,
        mode=self.mode,
        dry_run=self.dry_run,
        state=state,
        state_16d=list(state.state_16d),
        frames=frames,
        camera_meta=meta,
        calibration=calibration,
        z_table_m=float(self.config.z_table_m),
        table_box_bounds=self.config.table_box_bounds,
        depths=depths,
    )
    if output_dir is not None:
      obs.saved_paths = save_observation_outputs(output_dir, obs, contact)
    self._notify_recorder("observe")
    return obs

  # --- Gripper control ---

  def _update_latest_state_gripper(
      self,
      arm: fr3_config.ArmSide,
      g_status: robotiq_gripper_controller.RobotiqStatus,
  ) -> None:
    """Atomically publishes updated gripper ratio into `_latest_state`."""
    snap = self._latest_state
    g_ratio = float(g_status.position_ratio)
    upd = dataclasses.replace(
        snap.arm(arm), gripper_ratio=g_ratio, gripper_status=g_status
    )
    s16 = list(snap.state_16d)
    if len(s16) == 16:
      s16[7 if arm == "left" else 15] = g_ratio
    self._latest_state = dataclasses.replace(
        snap,
        timestamp_s=time.monotonic(),
        left=upd if arm == "left" else snap.left,
        right=upd if arm == "right" else snap.right,
        state_16d=s16,
    )

  def activate_grippers(
      self,
  ) -> dict[fr3_config.ArmSide, robotiq_gripper_controller.RobotiqStatus]:
    """Activates both Robotiq grippers (no-op on HW when `dry_run=True`)."""
    self._require_writable()
    self._ensure_connected()
    if self.dry_run:
      with self._camera_lock:
        return dict(self._sim_gripper_status)
    if self._hw is None:
      with self._camera_lock:
        for side in fr3_config.ARM_SIDES:
          self._sim_gripper_status[side] = dataclasses.replace(
              self._sim_gripper_status[side], activated=True, current_ma=10.0
          )
        return dict(self._sim_gripper_status)
    if not self._hw.grippers:
      raise RuntimeError(
          "No hardware Robotiq grippers configured/connected in "
          "mode='hardware'."
      )
    return {s: g.activate() for s, g in sorted(self._hw.grippers.items())}

  def _move_sim_gripper_physics(
      self,
      arm: fr3_config.ArmSide,
      raw: int,
      *,
      force: float,
      wait: bool,
      abort_watcher: fr3_safety.AbortWatcher | None,
  ) -> robotiq_gripper_controller.RobotiqStatus:
    """Steps Robotiq actuator via `mj_step` with jaw stall detection."""
    arm_cfg = self.config.arms.arm(arm)
    aid = self._gripper_act_id[arm]
    self._sim_gripper_force[arm] = float(force)
    with self._camera_lock:
      drv0 = self._read_sim_gripper_driver_locked(arm)
      start_raw = (
          drv0[0]
          if drv0 is not None
          else self._sim_gripper_status[arm].measured_pos_raw
      )
      if aid >= 0:
        self._mj_data.ctrl[aid] = float(raw)

    model_dt = self._sim_timestep()
    chunk_steps = max(1, int(round(_SIM_GRIPPER_CHUNK_S / model_dt)))
    max_steps = (
        max(1, int(round(_SIM_GRIPPER_MAX_STEP_S / model_dt)))
        if wait
        else chunk_steps
    )
    min_move_steps = (
        max(chunk_steps, int(round(_SIM_GRIPPER_MIN_MOVE_S / model_dt)))
        if abs(raw - start_raw) > 3
        else chunk_steps
    )

    prev_angle: float | None = drv0[1] if drv0 is not None else None
    last_max_vel = drv0[2] if drv0 is not None else 0.0
    stable_chunks = 0
    steps_run = 0
    settled = False
    aborted = False
    measured_raw = start_raw

    while steps_run < max_steps:
      if abort_watcher is not None and abort_watcher.poll():
        aborted = True
        with self._camera_lock:
          drv_ab = self._read_sim_gripper_driver_locked(arm)
          if drv_ab is not None:
            measured_raw = drv_ab[0]
            if aid >= 0:
              self._mj_data.ctrl[aid] = float(measured_raw)
        break
      n_sub = min(chunk_steps, max_steps - steps_run)
      with self._camera_lock:
        for _ in range(n_sub):
          mujoco.mj_step(self._mj_model, self._mj_data)
        drv = self._read_sim_gripper_driver_locked(arm)
      steps_run += n_sub
      if self._active_recorder is not None:
        self._latest_state = self._build_sim_state()
      if drv is None:
        if steps_run >= max(80, chunk_steps):
          measured_raw = raw
          settled = True
          break
        continue
      measured_raw, mean_ang, max_vel = drv
      last_max_vel = max_vel
      ang_delta = (
          abs(mean_ang - prev_angle) if prev_angle is not None else float("inf")
      )
      prev_angle = mean_ang
      if steps_run >= min_move_steps and max_vel < 0.03 and ang_delta < 1e-3:
        stable_chunks += 1
        if stable_chunks >= 2:
          settled = True
          break
      elif abs(measured_raw - raw) <= 2 and max_vel < 0.05:
        settled = True
        break
      else:
        stable_chunks = 0

    if not settled and wait and not aborted:
      settled = prev_angle is not None and stable_chunks >= 1

    obj_status, goto_active, current_ma = _classify_sim_gripper_status(
        raw,
        measured_raw,
        settled=settled,
        max_vel=last_max_vel,
        force=force,
        wait=wait,
        aborted=aborted,
    )

    return robotiq_gripper_controller.RobotiqStatus(
        activated=True,
        goto_active=goto_active,
        obj_status=obj_status,
        fault=0,
        requested_pos_raw=raw,
        measured_pos_raw=measured_raw,
        current_ma=current_ma,
        calibrated_open_ratio=arm_cfg.gripper_open_ratio,
        calibrated_closed_ratio=arm_cfg.gripper_closed_ratio,
    )

  def move_gripper(
      self,
      arm: fr3_config.ArmSide,
      closure_0_to_1: float,
      *,
      speed: float = 0.5,
      force: float = 0.5,
      wait: bool = True,
      abort_watcher: fr3_safety.AbortWatcher | None = None,
  ) -> robotiq_gripper_controller.RobotiqStatus:
    """Moves `arm`'s Robotiq gripper to normalized closure `[0.0, 1.0]`."""
    self._require_writable()
    arm = fr3_config.validate_arm_side(arm)
    self._ensure_connected()
    if self._hw is not None and arm not in self._hw.grippers:
      raise RuntimeError(
          f"Hardware Robotiq gripper for '{arm}' is not configured/connected."
      )
    if abort_watcher is not None and abort_watcher.poll():
      if self._hw is not None:
        g_st = self._hw.grippers[arm].read_status()
      else:
        with self._camera_lock:
          g_st = self._sim_gripper_status[arm]
      self._update_latest_state_gripper(arm, g_st)
      return g_st
    if self._hw is not None:
      g_st = self._hw.grippers[arm].move_normalized(
          closure_0_to_1, speed=speed, force=force, wait=wait
      )
    elif self.sim_physics and not self.dry_run:
      raw = robotiq_gripper_controller.closure_to_raw(closure_0_to_1)
      g_st = self._move_sim_gripper_physics(
          arm, raw, force=force, wait=wait, abort_watcher=abort_watcher
      )
      with self._camera_lock:
        self._sim_gripper_status[arm] = g_st
    else:
      raw = robotiq_gripper_controller.closure_to_raw(closure_0_to_1)
      arm_cfg = self.config.arms.arm(arm)
      g_st = robotiq_gripper_controller.RobotiqStatus(
          True,
          False,
          3,
          0,
          raw,
          raw,
          20.0 if raw > 0 else 0.0,
          calibrated_open_ratio=arm_cfg.gripper_open_ratio,
          calibrated_closed_ratio=arm_cfg.gripper_closed_ratio,
      )
      with self._camera_lock:
        aid = self._gripper_act_id[arm]
        if aid >= 0:
          self._mj_data.ctrl[aid] = float(raw)
          for _ in range(80):
            mujoco.mj_step(self._mj_model, self._mj_data)
        self._sim_gripper_status[arm] = g_st
    self._update_latest_state_gripper(arm, g_st)
    self._notify_recorder("gripper")
    return g_st

  # --- Joint-space motion ---

  def _resolve_speed_caps(
      self, speed_deg_s: float | None
  ) -> tuple[float, float]:
    if speed_deg_s is not None:
      raw_deg = float(speed_deg_s)
    elif self.config.max_joint_speed_deg_s is not None:
      raw_deg = float(self.config.max_joint_speed_deg_s)
    else:
      raw_deg = float(self.realtime_info.max_joint_speed_deg_s)
    return (
        math.radians(min(max(raw_deg, 1.0), 45.0)),
        float(self.realtime_info.max_joint_acc_rad_s2),
    )

  def _run_worker_trajectories(
      self,
      trajs: Mapping[fr3_config.ArmSide, np.ndarray],
      *,
      poll_timeout_s: float,
      abort_watcher: fr3_safety.AbortWatcher | None,
      error_prefix: str,
  ) -> tuple[dict[fr3_config.ArmSide, dict[str, Any]], bool]:
    """Dispatches splines to live workers and handles coordinated abort."""
    assert self._hw is not None
    workers = self._hw.workers
    dispatched: list[fr3_config.ArmSide] = []
    replies: dict[fr3_config.ArmSide, dict[str, Any]] = {}
    aborted = False
    try:
      for side, traj in trajs.items():
        if side in workers:
          workers[side].send_trajectory_async(traj)
          dispatched.append(side)
      while len(replies) < len(dispatched):
        if not aborted and abort_watcher is not None and abort_watcher.poll():
          aborted = True
          for side in dispatched:
            if side not in replies:
              workers[side].signal_abort()
        for side in dispatched:
          if side in replies:
            continue
          rep = workers[side].poll_done(poll_timeout_s)
          if rep is None:
            continue
          replies[side] = rep
          if not rep.get("ok") and not aborted:
            aborted = True
            for other in dispatched:
              if other != side and other not in replies:
                workers[other].signal_abort()
    except BaseException:
      _abort_and_drain_workers(
          [workers[s] for s in dispatched if s not in replies]
      )
      raise
    for side, rep in replies.items():
      if not rep.get("ok"):
        raise RuntimeError(f"{error_prefix} on {side} arm: {rep.get('error')}")
    return replies, aborted

  def _execute_hw_bimanual(
      self,
      traj_l: np.ndarray,
      traj_r: np.ndarray,
      q_l0: np.ndarray,
      q_r0: np.ndarray,
      *,
      max_vel: float,
      max_acc: float,
      abort_watcher: fr3_safety.AbortWatcher | None,
  ) -> bool:
    """Executes bimanual splines on live workers with smooth abort unwind."""
    assert self._hw is not None
    self._prepare_workers_for_motion(
        tuple(self._hw.workers.keys()), context="trajectory execution"
    )
    replies, aborted = self._run_worker_trajectories(
        {"left": traj_l, "right": traj_r},
        poll_timeout_s=0.005,
        abort_watcher=abort_watcher,
        error_prefix="Hardware trajectory error",
    )
    if aborted:
      raw_wps: dict[fr3_config.ArmSide, list[Any]] = {}
      for side, q0 in zip(fr3_config.ARM_SIDES, (q_l0, q_r0)):
        rep = replies.get(side, {})
        qd = (rep.get("state") or {}).get("q_d")
        raw_wps[side] = (
            ([qd] if qd else [])
            + list(rep.get("travelled", []))[::-1]
            + [q0.tolist()]
        )
      u_l, u_r = _build_bimanual_unwind_trajs(
          raw_wps["left"], raw_wps["right"], max_vel, max_acc
      )
      self._run_worker_trajectories(
          {"left": u_l, "right": u_r},
          poll_timeout_s=0.01,
          abort_watcher=None,
          error_prefix="Hardware unwind trajectory error",
      )
    return aborted

  def _run_sim_spline_physics(
      self,
      traj_l: np.ndarray,
      traj_r: np.ndarray,
      *,
      abort_watcher: fr3_safety.AbortWatcher | None,
      trav_l: list[list[float]] | None = None,
      trav_r: list[list[float]] | None = None,
  ) -> tuple[bool, int]:
    """Drives bimanual position actuators along a spline via `mj_step`."""
    n_l, n_r = int(traj_l.shape[0]), int(traj_r.shape[0])
    n_max = max(n_l, n_r)
    model_dt = self._sim_timestep()
    total_t = max(0.0, float(n_max - 1) * 0.001)
    total_steps = max(1, int(math.ceil(total_t / model_dt)))
    chunk_steps = max(1, int(round(_SIM_LOCK_CHUNK_S / model_dt)))

    aborted = False
    steps_done = 0
    step_idx = 0
    chunk_idx = 0
    while step_idx < total_steps:
      if abort_watcher is not None and abort_watcher.poll():
        aborted = True
        break
      end_step = min(total_steps, step_idx + chunk_steps)
      last_traj_idx = 0
      with self._camera_lock:
        for s_i in range(step_idx, end_step):
          t_cur = min(total_t, float(s_i + 1) * model_dt)
          last_traj_idx = min(n_max - 1, int(round(t_cur / 0.001)))
          self._set_arm_ctrl_locked(
              traj_l[min(last_traj_idx, n_l - 1)],
              traj_r[min(last_traj_idx, n_r - 1)],
          )
          mujoco.mj_step(self._mj_model, self._mj_data)
        if trav_l is not None and trav_r is not None:
          trav_l.append(self._read_sim_q_locked("left").tolist())
          trav_r.append(self._read_sim_q_locked("right").tolist())
      step_idx = end_step
      steps_done = last_traj_idx + 1
      chunk_idx += 1
      if self._active_recorder is not None:
        self._latest_state = self._build_sim_state()
        if chunk_idx % 4 == 0:
          self._notify_recorder("motion_step")
    if not aborted and abort_watcher is not None and abort_watcher.poll():
      aborted = True
    return aborted, steps_done

  def _execute_sim_bimanual_physics(
      self,
      traj_l: np.ndarray,
      traj_r: np.ndarray,
      q_l0: np.ndarray,
      q_r0: np.ndarray,
      *,
      max_vel: float,
      max_acc: float,
      abort_watcher: fr3_safety.AbortWatcher | None,
  ) -> tuple[bool, int]:
    """Steps bimanual splines dynamically with settling and abort unwind."""
    trav_l, trav_r = [q_l0.tolist()], [q_r0.tolist()]
    aborted, steps_done = self._run_sim_spline_physics(
        traj_l,
        traj_r,
        abort_watcher=abort_watcher,
        trav_l=trav_l,
        trav_r=trav_r,
    )
    if aborted:
      u_l, u_r = _build_bimanual_unwind_trajs(
          trav_l[::-1] + [q_l0.tolist()],
          trav_r[::-1] + [q_r0.tolist()],
          max_vel,
          max_acc,
      )
      self._run_sim_spline_physics(u_l, u_r, abort_watcher=None)
      self._settle_sim_arms(u_l[-1], u_r[-1])
    else:
      self._settle_sim_arms(traj_l[-1], traj_r[-1])
    return aborted, steps_done

  def _execute_sim_bimanual(
      self,
      traj_l: np.ndarray,
      traj_r: np.ndarray,
      q_l0: np.ndarray,
      q_r0: np.ndarray,
      *,
      max_vel: float,
      max_acc: float,
      abort_watcher: fr3_safety.AbortWatcher | None,
  ) -> tuple[bool, int]:
    """Steps bimanual splines in MuJoCo (kinematically or dynamically)."""
    if self.sim_physics:
      return self._execute_sim_bimanual_physics(
          traj_l,
          traj_r,
          q_l0,
          q_r0,
          max_vel=max_vel,
          max_acc=max_acc,
          abort_watcher=abort_watcher,
      )
    n_max = int(traj_l.shape[0])
    indices = np.unique(
        np.linspace(0, n_max - 1, min(40, n_max), dtype=np.intp)
    )
    trav_l, trav_r = [q_l0.tolist()], [q_r0.tolist()]
    aborted, steps_done = False, 0
    for step_i, c_idx in enumerate(indices):
      if abort_watcher is not None and abort_watcher.poll():
        aborted = True
        break
      ql, qr = traj_l[c_idx], traj_r[c_idx]
      self._step_sim_targets(ql, qr)
      if step_i > 0 and step_i % 4 == 0:
        self._notify_recorder("motion_step")
      trav_l.append(ql.tolist())
      trav_r.append(qr.tolist())
      steps_done = int(c_idx) + 1
      if abort_watcher is not None:
        time.sleep(0.004)
    if not aborted and abort_watcher is not None and abort_watcher.poll():
      aborted = True
    if aborted:
      u_l, u_r = _build_bimanual_unwind_trajs(
          trav_l[::-1] + [q_l0.tolist()],
          trav_r[::-1] + [q_r0.tolist()],
          max_vel,
          max_acc,
      )
      u_max = max(len(u_l), len(u_r))
      for u_i in np.unique(
          np.linspace(0, u_max - 1, min(16, u_max), dtype=np.intp)
      ):
        self._step_sim_targets(
            u_l[min(u_i, len(u_l) - 1)], u_r[min(u_i, len(u_r) - 1)]
        )
    return aborted, steps_done

  def move_arm_waypoints(
      self,
      arm: fr3_config.ArmSide,
      waypoints_rad: Sequence[Sequence[float]],
      *,
      abort_watcher: fr3_safety.AbortWatcher | None = None,
      speed_deg_s: float | None = None,
      allow_initial_table_lift: bool = False,
      continuous: bool = True,
  ) -> MotionResult:
    """Executes a safety-checked single-arm trajectory with abort unwind."""
    self._require_writable()
    arm = fr3_config.validate_arm_side(arm)
    self._ensure_connected()
    if self._hw is not None and arm not in self._hw.workers:
      raise RuntimeError(
          f"Hardware arm worker for '{arm}' is not configured/connected."
      )
    state_now = self.read_state()
    other = state_now.arm(fr3_config.other_arm_side(arm))
    hold = [fr3_safety.clamp_q_to_padded_limits(other.q_rad).tolist()]
    if arm == "left":
      l_wps, r_wps = waypoints_rad, hold
    else:
      l_wps, r_wps = hold, waypoints_rad
    res = self._move_bimanual_impl(
        l_wps,
        r_wps,
        abort_watcher=abort_watcher,
        speed_deg_s=speed_deg_s,
        required_arms=(arm,),
        allow_initial_table_lift=allow_initial_table_lift,
        continuous=continuous,
    )
    res.final_q_rad = list(
        res.final_left_q_rad if arm == "left" else res.final_right_q_rad
    )
    return res

  def move_bimanual_waypoints(
      self,
      left_waypoints_rad: Sequence[Sequence[float]],
      right_waypoints_rad: Sequence[Sequence[float]],
      *,
      abort_watcher: fr3_safety.AbortWatcher | None = None,
      speed_deg_s: float | None = None,
      allow_initial_table_lift: bool = False,
      continuous: bool = True,
  ) -> MotionResult:
    """Executes synchronized dual-arm splines with safety & abort unwind."""
    self._require_writable()
    return self._move_bimanual_impl(
        left_waypoints_rad,
        right_waypoints_rad,
        abort_watcher=abort_watcher,
        speed_deg_s=speed_deg_s,
        required_arms=fr3_config.ARM_SIDES,
        allow_initial_table_lift=allow_initial_table_lift,
        continuous=continuous,
    )

  def _move_bimanual_impl(
      self,
      left_wps: Sequence[Sequence[float]],
      right_wps: Sequence[Sequence[float]],
      *,
      abort_watcher: fr3_safety.AbortWatcher | None,
      speed_deg_s: float | None,
      required_arms: tuple[fr3_config.ArmSide, ...],
      allow_initial_table_lift: bool,
      continuous: bool = True,
  ) -> MotionResult:
    """Plans, safety-checks, and executes synchronized bimanual splines."""
    self._require_writable()
    self._ensure_connected()
    before = self.read_state()
    q_l0 = fr3_safety.clamp_q_to_padded_limits(before.left.q_rad)
    q_r0 = fr3_safety.clamp_q_to_padded_limits(before.right.q_rad)
    l_wps = [list(map(float, wp)) for wp in left_wps]
    r_wps = [list(map(float, wp)) for wp in right_wps]
    if not l_wps or not r_wps:
      raise ValueError("Waypoints for both arms must be non-empty")
    for wps, q0 in ((l_wps, q_l0), (r_wps, q_r0)):
      start_err = float(np.max(np.abs(np.asarray(wps[0]) - q0)))
      if start_err > 5e-3 or (len(wps) == 1 and start_err > 1e-4):
        wps.insert(0, q0.tolist())
      elif start_err > 1e-4:
        wps[0] = q0.tolist()

    max_vel, max_acc = self._resolve_speed_caps(speed_deg_s)
    gen_fn = (
        fr3_safety.generate_continuous_spline_trajectory
        if continuous
        else fr3_safety.generate_quintic_trajectory
    )
    traj_l = gen_fn(
        l_wps, dt_s=0.001, max_vel_rad_s=max_vel, max_acc_rad_s2=max_acc
    )
    traj_r = gen_fn(
        r_wps, dt_s=0.001, max_vel_rad_s=max_vel, max_acc_rad_s2=max_acc
    )
    n_max = max(int(traj_l.shape[0]), int(traj_r.shape[0]))
    if traj_l.shape[0] < n_max:
      traj_l = np.vstack(
          [traj_l, np.repeat(traj_l[-1:], n_max - traj_l.shape[0], axis=0)]
      )
    if traj_r.shape[0] < n_max:
      traj_r = np.vstack(
          [traj_r, np.repeat(traj_r[-1:], n_max - traj_r.shape[0], axis=0)]
      )
    stationary = tuple(
        s for s in fr3_config.ARM_SIDES if s not in required_arms
    )
    self._safety.verify_bimanual_trajectory(
        traj_l,
        traj_r,
        z_table_m=float(self.config.z_table_m),
        min_clearance_m=float(self.config.min_inter_arm_clearance_m),
        allow_initial_table_lift=bool(allow_initial_table_lift),
        stationary_sides=stationary,
    )

    if self.dry_run:
      self._step_sim_targets(traj_l[-1], traj_r[-1])
      self._latest_state = self._build_sim_state()
      self._notify_recorder("motion_start")
      self._notify_recorder("motion_end")
      return MotionResult(
          True,
          False,
          True,
          "",
          False,
          0,
          traj_l[-1].tolist(),
          traj_r[-1].tolist(),
      )

    self._notify_recorder("motion_start")
    if self._hw is not None:
      missing = [s for s in required_arms if s not in self._hw.workers]
      if missing:
        raise RuntimeError(
            f"Hardware arm worker(s) {missing} not configured/connected in "
            "mode='hardware'."
        )
      aborted = self._execute_hw_bimanual(
          traj_l, traj_r, q_l0, q_r0,
          max_vel=max_vel, max_acc=max_acc, abort_watcher=abort_watcher,
      )
      steps_done = n_max
    else:
      aborted, steps_done = self._execute_sim_bimanual(
          traj_l, traj_r, q_l0, q_r0,
          max_vel=max_vel, max_acc=max_acc, abort_watcher=abort_watcher,
      )
    after = self.read_state()
    self._notify_recorder("motion_end")
    reason = abort_watcher.reason if (aborted and abort_watcher) else ""
    return MotionResult(
        not aborted,
        aborted,
        False,
        reason,
        aborted,
        steps_done,
        list(after.left.q_rad),
        list(after.right.q_rad),
    )

  # --- Home & Cartesian IK / guarded contact ---

  def solve_cartesian_step_ik(
      self,
      side: fr3_config.ArmSide,
      q_start: np.ndarray,
      target_pos_base: np.ndarray,
      target_rot_base: np.ndarray,
  ) -> np.ndarray:
    """Computes a damped-least-squares IK step from `q_start` to target."""
    side = fr3_config.validate_arm_side(side)
    site_id = self._ee_site_ids[side]
    q_addrs, dof_addrs = self._arm_qpos_addrs[side], self._arm_dof_addrs[side]
    q_work = fr3_safety.clamp_q_to_padded_limits(q_start)
    damp_eye = (0.05**2) * np.eye(6, dtype=np.float64)
    with self._camera_lock:
      scratch = self._ik_scratch
      scratch.qpos[:] = self._mj_data.qpos
      for _ in range(20):
        for qadr, val in zip(q_addrs, q_work):
          scratch.qpos[qadr] = float(val)
        mujoco.mj_kinematics(self._mj_model, scratch)
        mujoco.mj_comPos(self._mj_model, scratch)
        pos_err = target_pos_base - np.asarray(
            scratch.site_xpos[site_id], dtype=np.float64
        )
        rot_c = np.asarray(
            scratch.site_xmat[site_id], dtype=np.float64
        ).reshape(3, 3)
        rot_trace = float(np.trace(target_rot_base @ rot_c.T))
        ori_err = math.acos(max(-1.0, min(1.0, 0.5 * (rot_trace - 1.0))))
        if float(np.linalg.norm(pos_err)) < 1e-4 and ori_err < 1e-3:
          break
        rot_err = 0.5 * sum(
            np.cross(rot_c[:, i], target_rot_base[:, i]) for i in range(3)
        )
        self._ik_jacp.fill(0.0)
        self._ik_jacr.fill(0.0)
        mujoco.mj_jacSite(
            self._mj_model, scratch, self._ik_jacp, self._ik_jacr, site_id
        )
        jac = np.vstack(
            [self._ik_jacp[:, dof_addrs], self._ik_jacr[:, dof_addrs]]
        )
        err_6d = np.concatenate([pos_err, 0.5 * rot_err])
        dq = jac.T @ np.linalg.solve(jac @ jac.T + damp_eye, err_6d)
        max_dq = float(np.max(np.abs(dq)))
        if max_dq > 0.15:
          dq = dq * (0.15 / max_dq)
        q_work = fr3_safety.clamp_q_to_padded_limits(q_work + dq)
    return q_work

  def _lifted_waypoint(
      self,
      side: fr3_config.ArmSide,
      q_now: np.ndarray,
      lift_m: float,
      q_other: np.ndarray | None = None,
      *,
      allow_initial_table_lift: bool = True,
  ) -> list[float]:
    """Computes a safe table-clearing lift waypoint toward rest pose."""
    tcp_pos, tcp_rot = fr3_model.compute_arm_fk(self._mj_model, side, q_now)
    other = fr3_config.other_arm_side(side)
    if q_other is None:
      other_q = fr3_safety.clamp_q_to_padded_limits(
          fr3_config.DEFAULT_REST_POSE_RAD[other]
      )
    else:
      other_q = q_other
    q_home = fr3_safety.clamp_q_to_padded_limits(
        fr3_config.DEFAULT_REST_POSE_RAD[side]
    )
    offsets = (
        (0.0, 0.0), (0.08, 0.0), (0.14, 0.0), (0.20, 0.0),
        (0.0, 0.04), (0.08, 0.04), (0.14, 0.04), (0.20, 0.04),
        (0.0, 0.08), (0.08, 0.08), (0.14, 0.08), (0.20, 0.08),
    )
    for dx, dz_extra in offsets:
      target = tcp_pos.copy()
      if dx > 0.0:
        target[0] = max(target[0] + dx, 0.44)
      target[2] += float(lift_m) + dz_extra
      q_cand = self.solve_cartesian_step_ik(side, q_now, target, tcp_rot)
      if self.check_trajectory_safety(
          side,
          [q_now.tolist(), q_cand.tolist(), q_home.tolist()],
          other_arm_waypoints=other_q,
          allow_initial_table_lift=allow_initial_table_lift,
      )[0]:
        return q_cand.tolist()
    return q_home.tolist()

  def home(
      self,
      arm: fr3_config.ArmSide | Literal["both"] = "both",
      *,
      abort_watcher: fr3_safety.AbortWatcher | None = None,
      speed_deg_s: float | None = None,
      allow_initial_table_lift: bool = False,
      lift_first_m: float = 0.0,
  ) -> MotionResult:
    """Moves `left`, `right`, or `both` arms to `DEFAULT_REST_POSE_RAD`."""
    self._require_writable()
    if arm not in (*fr3_config.ARM_SIDES, "both"):
      raise ValueError(f"Invalid arm={arm!r}; expected 'left', 'right', 'both'")
    lift_m = float(lift_first_m)
    if not math.isfinite(lift_m) or lift_m < 0.0:
      raise ValueError(f"lift_first_m must be finite and >= 0, got {lift_m!r}")
    self._ensure_connected()
    state_now = self.read_state()
    allow_lift = bool(allow_initial_table_lift or lift_m > 0.0)
    j4_floor = float(fr3_safety.FR3_ELBOW_SELF_COLLISION_J4_FLOOR_RAD)

    def _wps(side: fr3_config.ArmSide) -> list[list[float]]:
      arm_st = state_now.arm(side)
      other = fr3_config.other_arm_side(side)
      q_now = fr3_safety.clamp_q_to_padded_limits(arm_st.q_rad)
      q_other = fr3_safety.clamp_q_to_padded_limits(state_now.arm(other).q_rad)
      q_home_arr = fr3_safety.clamp_q_to_padded_limits(
          fr3_config.DEFAULT_REST_POSE_RAD[side]
      )
      q_home = q_home_arr.tolist()
      wps = [q_now.tolist()]
      eff_lift = lift_m
      if eff_lift <= 0.0:
        near_table = (
            allow_initial_table_lift
            and float(arm_st.tcp_pos_base[2])
            <= float(self.config.z_table_m) + 0.05
        )
        folded_blocked = (
            float(q_now[3]) < j4_floor
            and not self.check_trajectory_safety(
                side,
                [q_now.tolist(), q_home],
                other_arm_waypoints=q_other,
            )[0]
        )
        if near_table or folded_blocked:
          eff_lift = 0.08
      if eff_lift > 0.0:
        q_lift = self._lifted_waypoint(
            side,
            q_now,
            eff_lift,
            q_other,
            allow_initial_table_lift=allow_lift,
        )
        if not np.allclose(q_lift, q_home_arr, atol=1e-4):
          wps.append(q_lift)
      wps.append(q_home)
      return wps

    if arm == "both":
      return self.move_bimanual_waypoints(
          _wps("left"), _wps("right"),
          abort_watcher=abort_watcher,
          speed_deg_s=speed_deg_s,
          allow_initial_table_lift=allow_lift,
          continuous=False,
      )
    return self.move_arm_waypoints(
        arm, _wps(arm),
        abort_watcher=abort_watcher,
        speed_deg_s=speed_deg_s,
        allow_initial_table_lift=allow_lift,
        continuous=False,
    )

  def _execute_hw_contact(
      self,
      side: fr3_config.ArmSide,
      traj: np.ndarray,
      contact_guard: Mapping[str, Any],
      *,
      abort_watcher: fr3_safety.AbortWatcher | None,
  ) -> tuple[dict[str, Any], bool]:
    """Streams one contact-guarded spline on a live arm worker."""
    assert self._hw is not None
    worker = self._hw.workers[side]
    worker.send_trajectory_async(traj, contact_guard=contact_guard)
    aborted = False
    rep: dict[str, Any] | None = None
    try:
      while rep is None:
        if not aborted and abort_watcher is not None and abort_watcher.poll():
          aborted = True
          worker.signal_abort()
        rep = worker.poll_done(0.005)
    except BaseException:
      if rep is None:
        _abort_and_drain_workers([worker])
      raise
    if not rep.get("ok"):
      raise RuntimeError(
          f"Hardware contact error on {side} arm: {rep.get('error')}"
      )
    return rep, bool(aborted or rep.get("aborted", False))

  def _execute_sim_contact_physics(
      self,
      side: fr3_config.ArmSide,
      traj_l: np.ndarray,
      traj_r: np.ndarray,
      unit_dir: np.ndarray,
      f0_base: np.ndarray,
      *,
      use_tare: bool,
      eff_abs: float,
      eff_contact: float,
      abort_watcher: fr3_safety.AbortWatcher | None,
  ) -> dict[str, Any]:
    """Runs dynamic actuator stroke monitoring contact force each `mj_step`."""
    n_total = int(traj_l.shape[0])
    model_dt = self._sim_timestep()
    total_t = max(0.0, float(n_total - 1) * 0.001)
    total_steps = max(1, int(math.ceil(total_t / model_dt)))
    chunk_steps = max(1, int(round(_SIM_CONTACT_CHUNK_S / model_dt)))

    max_f = float(np.linalg.norm(f0_base))
    max_opp = 0.0
    max_delta = 0.0
    last_f = max_f
    abs_hits = 0
    tared_hits = 0
    trigger = ""
    aborted = False

    def _freeze_current_arms_locked() -> tuple[np.ndarray, np.ndarray]:
      q_l_cur = self._read_sim_q_locked("left")
      q_r_cur = self._read_sim_q_locked("right")
      self._set_arm_ctrl_locked(q_l_cur, q_r_cur)
      return q_l_cur, q_r_cur

    step_idx = 0
    while step_idx < total_steps:
      if abort_watcher is not None and abort_watcher.poll():
        aborted = True
        with self._camera_lock:
          q_l_hold, q_r_hold = _freeze_current_arms_locked()
        self._settle_sim_arms(
            q_l_hold, q_r_hold, max_duration_s=0.04, min_duration_s=0.02
        )
        break
      end_step = min(total_steps, step_idx + chunk_steps)
      hold_pair: tuple[np.ndarray, np.ndarray] | None = None
      with self._camera_lock:
        for s_i in range(step_idx, end_step):
          t_cur = min(total_t, float(s_i + 1) * model_dt)
          t_idx = min(n_total - 1, int(round(t_cur / 0.001)))
          self._set_arm_ctrl_locked(traj_l[t_idx], traj_r[t_idx])
          mujoco.mj_step(self._mj_model, self._mj_data)
          f_base = self._compute_sim_ee_wrench_locked(side)[:3]
          f_abs = float(np.linalg.norm(f_base))
          delta_f = f_base - f0_base
          f_opp = float(-np.dot(delta_f, unit_dir))
          f_delta = float(np.linalg.norm(delta_f))
          last_f = f_abs
          max_f = max(max_f, f_abs)
          max_opp = max(max_opp, f_opp)
          max_delta = max(max_delta, f_delta)
          abs_hits = abs_hits + 1 if f_abs >= eff_abs else 0
          if use_tare:
            t_hit = f_opp >= eff_contact or f_delta >= 1.5 * eff_contact
            tared_hits = tared_hits + 1 if t_hit else 0
          if abs_hits >= _SIM_CONTACT_DEBOUNCE_STEPS:
            trigger = "abs_limit"
          elif use_tare and tared_hits >= _SIM_CONTACT_DEBOUNCE_STEPS:
            trigger = (
                "tared_opposing" if f_opp >= eff_contact else "tared_delta"
            )
          if trigger:
            hold_pair = _freeze_current_arms_locked()
            break
      step_idx = end_step
      if self._active_recorder is not None:
        self._latest_state = self._build_sim_state()
      if hold_pair is not None:
        self._settle_sim_arms(
            hold_pair[0], hold_pair[1], max_duration_s=0.04, min_duration_s=0.02
        )
        break

    if not aborted and not trigger:
      self._settle_sim_arms(
          traj_l[-1], traj_r[-1], max_duration_s=0.08, min_duration_s=0.02
      )

    return {
        "aborted": aborted,
        "contact_detected": bool(trigger),
        "trigger_source": trigger,
        "final_force_n": last_f,
        "max_force_n": max_f,
        "max_opposing_force_n": max_opp,
        "max_delta_force_n": max_delta,
    }

  def move_cartesian_until_contact(
      self,
      side: fr3_config.ArmSide,
      direction: Sequence[float] = (0.0, 0.0, -1.0),
      max_distance_m: float = 0.05,
      step_m: float = 0.005,
      max_tau_ext_n: float = 9.0,
      *,
      contact_force_n: float | None = None,
      tare: bool = True,
      linear_speed_m_s: float = 0.05,
      speed_deg_s: float | None = None,
      abort_watcher: fr3_safety.AbortWatcher | None = None,
  ) -> ContactMoveResult:
    """Streams one continuous C^2 Cartesian stroke with 1 kHz force guard."""
    self._require_writable()
    side = fr3_config.validate_arm_side(side)
    dir_arr = np.asarray(direction, dtype=np.float64).reshape(-1)
    if dir_arr.shape != (3,) or not np.all(np.isfinite(dir_arr)):
      raise ValueError(f"direction must be finite 3-vector, got {direction!r}")
    dir_norm = float(np.linalg.norm(dir_arr))
    if dir_norm <= 1e-9:
      raise ValueError("direction must be non-zero")
    unit_dir = dir_arr / dir_norm

    max_dist, inc_step = float(max_distance_m), float(step_m)
    force_lim, lin_speed = float(max_tau_ext_n), float(linear_speed_m_s)
    eff_contact = (
        float(contact_force_n) if contact_force_n is not None else force_lim
    )
    for name, val in (
        ("max_distance_m", max_dist),
        ("step_m", inc_step),
        ("max_tau_ext_n", force_lim),
        ("linear_speed_m_s", lin_speed),
        ("contact_force_n", eff_contact),
    ):
      if not (math.isfinite(val) and val > 0.0):
        raise ValueError(f"{name} must be finite and > 0")

    eff_lin_speed = min(max(lin_speed, 0.005), 0.12)
    use_tare = bool(tare)
    if self._hw is not None and use_tare and eff_contact < 4.5:
      warnings.warn(
          f"contact_force_n={eff_contact:.2f} N with tare=True on live HW is "
          "below the 4.5 N R6 floor (drift can false-trigger); use >= 4.5 N.",
          UserWarning,
          stacklevel=2,
      )
    self._ensure_connected()
    if self._hw is not None:
      if side not in self._hw.workers:
        raise RuntimeError(
            f"Hardware arm worker for '{side}' is not configured/connected."
        )
      self._prepare_workers_for_motion(
          (side,), context="contact trajectory execution"
      )

    state0 = self.read_state()
    arm0 = state0.arm(side)
    other = fr3_config.other_arm_side(side)
    q_other = fr3_safety.clamp_q_to_padded_limits(state0.arm(other).q_rad)
    f_ext = float(np.linalg.norm(arm0.tau_ext_base_6d[:3]))
    base_f, max_f, max_opp, max_delta = f_ext, f_ext, 0.0, 0.0
    start_tcp = np.asarray(arm0.tcp_pos_base, dtype=np.float64)
    start_rot = np.asarray(arm0.tcp_rot_base, dtype=np.float64).reshape(3, 3)
    q_start = fr3_safety.clamp_q_to_padded_limits(arm0.q_rad)

    def _mk(
        ok: bool,
        contact: bool,
        aborted: bool,
        reason: str,
        steps: int,
        dist_m: float,
        arm_st: ArmPoseState,
        trigger: str = "",
    ) -> ContactMoveResult:
      return ContactMoveResult(
          ok, contact, aborted, self.dry_run, side, reason, steps, dist_m,
          f_ext, max_f, list(arm_st.tcp_pos_base), list(arm_st.q_rad),
          max_opp, max_delta, base_f, trigger,
      )

    eff_abs = force_lim if use_tare else min(force_lim, eff_contact)
    if f_ext >= eff_abs:
      return _mk(
          True,
          True,
          False,
          "contact_threshold_reached",
          0,
          0.0,
          arm0,
          "abs_limit",
      )

    n_knots = max(1, int(math.ceil(max_dist / inc_step)))
    knots, q_prev = [q_start.tolist()], q_start
    prev_prog = 0.0
    max_lat_err_m = 0.003
    max_pos_err_m = 0.004
    max_ori_err_rad = math.radians(2.5)
    max_joint_jump_rad = 0.35
    for k_i in range(1, n_knots + 1):
      target_pos = start_tcp + unit_dir * min(max_dist, k_i * inc_step)
      q_next = self.solve_cartesian_step_ik(
          side, q_prev, target_pos, start_rot
      )
      fk_pos, fk_rot = fr3_model.compute_arm_fk(self._mj_model, side, q_next)
      disp_k = fk_pos - start_tcp
      prog_k = float(np.dot(disp_k, unit_dir))
      lat_err_m = float(np.linalg.norm(disp_k - prog_k * unit_dir))
      pos_err_m = float(np.linalg.norm(fk_pos - target_pos))
      rot_trace = float(np.trace(start_rot @ fk_rot.T))
      ori_err_rad = math.acos(max(-1.0, min(1.0, 0.5 * (rot_trace - 1.0))))
      joint_jump = float(np.max(np.abs(q_next - q_prev)))
      if (
          lat_err_m > max_lat_err_m
          or pos_err_m > max_pos_err_m
          or ori_err_rad > max_ori_err_rad
          or prog_k < prev_prog - 0.001
          or joint_jump > max_joint_jump_rad
      ):
        raise ValueError(
            f"move_cartesian_until_contact IK diverged on '{side}' arm at "
            f"knot {k_i}/{n_knots} (lat_err={lat_err_m * 1e3:.1f} mm, "
            f"pos_err={pos_err_m * 1e3:.1f} mm, "
            f"ori_err={math.degrees(ori_err_rad):.1f} deg, "
            f"progress={prog_k * 1e3:.1f} mm vs prev={prev_prog * 1e3:.1f} mm, "
            f"dq_max={joint_jump:.3f} rad); target is likely near a reach "
            "boundary or singularity -- use the nearer arm or shorten stroke."
        )
      prev_prog = prog_k
      q_prev = q_next
      knots.append(q_prev.tolist())
    max_vel, max_acc = self._resolve_speed_caps(speed_deg_s)
    traj_side = fr3_safety.generate_continuous_spline_trajectory(
        knots,
        dt_s=0.001,
        max_vel_rad_s=max_vel,
        max_acc_rad_s2=max_acc,
        min_duration_s=max_dist / eff_lin_speed,
    )
    traj_other = np.repeat(q_other[None, :], int(traj_side.shape[0]), axis=0)
    traj_l, traj_r = (
        (traj_side, traj_other) if side == "left" else (traj_other, traj_side)
    )
    self._safety.verify_bimanual_trajectory(
        traj_l,
        traj_r,
        z_table_m=float(self.config.z_table_m),
        min_clearance_m=float(self.config.min_inter_arm_clearance_m),
        stationary_sides=(other,),
    )

    if self.dry_run:
      self._step_sim_targets(traj_l[-1], traj_r[-1])
      self._latest_state = self._build_sim_state()
      self._notify_recorder("motion_start")
      self._notify_recorder("motion_end")
      arm_after = self.read_state().arm(side)
      disp_dry = np.asarray(arm_after.tcp_pos_base) - start_tcp
      dist = max(0.0, float(np.dot(disp_dry, unit_dir)))
      return _mk(True, False, False, "dry_run", 0, dist, arm_after)

    if abort_watcher is not None and abort_watcher.poll():
      return _mk(False, False, True, abort_watcher.reason, 0, 0.0, arm0)

    self._notify_recorder("motion_start")
    if self._hw is not None or self.sim_physics:
      if self._hw is not None:
        blank_t = _compute_contact_startup_blank_ticks(traj_side)
        guard = {
            "r_base_link0": self._link0_in_base[side][:3, :3].tolist(),
            "unit_dir": unit_dir.tolist(),
            "tare": use_tare,
            "contact_force_n": eff_contact,
            "max_tau_ext_n": force_lim,
            "startup_blank_ticks": blank_t,
            "debounce_ticks": 6,
            "abs_debounce_ticks": 3,
            "stop_steps": 80,
            "j_pinv_force_knots": [
                fr3_model.compute_wrench_pinv_base(self._mj_model, side, q_k)[
                    :3, :
                ].tolist()
                for q_k in knots
            ],
        }
        rep, aborted = self._execute_hw_contact(
            side, traj_side, guard, abort_watcher=abort_watcher
        )
      else:
        f0_base = np.asarray(arm0.tau_ext_base_6d[:3], dtype=np.float64)
        rep = self._execute_sim_contact_physics(
            side,
            traj_l,
            traj_r,
            unit_dir,
            f0_base,
            use_tare=use_tare,
            eff_abs=eff_abs,
            eff_contact=eff_contact,
            abort_watcher=abort_watcher,
        )
        aborted = bool(rep.get("aborted"))
      after = self.read_state().arm(side)
      self._notify_recorder("motion_end")
      disp = np.asarray(after.tcp_pos_base) - start_tcp
      dist = max(0.0, float(np.dot(disp, unit_dir)))
      live_f = float(np.linalg.norm(after.tau_ext_base_6d[:3]))
      f_ext = max(float(rep.get("final_force_n", 0.0)), live_f)
      max_f = max(max_f, float(rep.get("max_force_n", 0.0)), f_ext)
      max_opp = float(rep.get("max_opposing_force_n", 0.0))
      max_delta = float(rep.get("max_delta_force_n", 0.0))
      raw_f0 = rep.get("baseline_force_base_n")
      if raw_f0 is not None and len(raw_f0) >= 3:
        base_f = float(np.linalg.norm(np.asarray(raw_f0[:3], dtype=np.float64)))
      if aborted:
        steps = max(1, int(round(dist / inc_step))) if dist > 1e-6 else 0
        reason = abort_watcher.reason if abort_watcher else "aborted"
        return _mk(False, False, True, reason, steps, dist, after)
      if rep.get("contact_detected"):
        steps = max(1, int(round(dist / inc_step)))
        return _mk(
            True,
            True,
            False,
            "contact_threshold_reached",
            steps,
            dist,
            after,
            str(rep.get("trigger_source") or ""),
        )
      return _mk(
          True, False, False, "max_distance_reached", n_knots, dist, after
      )

    ckpts = np.linspace(
        0, int(traj_side.shape[0]) - 1, n_knots + 1, dtype=np.intp
    )[1:]
    steps_done, dist = 0, 0.0
    for step_i, c_idx in enumerate(ckpts, start=1):
      if abort_watcher is not None and abort_watcher.poll():
        after = self.read_state().arm(side)
        self._notify_recorder("motion_end")
        return _mk(
            False, False, True, abort_watcher.reason, steps_done, dist, after
        )
      self._step_sim_targets(traj_l[int(c_idx)], traj_r[int(c_idx)])
      steps_done, dist = step_i, min(max_dist, step_i * inc_step)
    after = self.read_state().arm(side)
    self._notify_recorder("motion_end")
    return _mk(
        True, False, False, "max_distance_reached", steps_done, dist, after
    )
