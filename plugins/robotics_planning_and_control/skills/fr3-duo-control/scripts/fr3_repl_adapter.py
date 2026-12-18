#!/usr/bin/env python3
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
"""`robot-repl` adapter layered on `Fr3Session` for the bimanual FR3 Duo."""

from __future__ import annotations

from collections.abc import Callable, Iterator, Sequence
from concurrent import futures
import contextlib
import math
import os
import pathlib
import sys
import threading
import time
from typing import Any

import cv2

_THIS_DIR = pathlib.Path(os.path.abspath(__file__)).parent
_SKILLS_DIR = _THIS_DIR.parent.parent
_SIBLING_SKILLS = (
    "robot-repl",
    "motion-planning",
    "rgb-object-localization",
    "visual-servoing",
)
for _path in (
    _THIS_DIR,
    *(_SKILLS_DIR / skill / "scripts" for skill in _SIBLING_SKILLS),
):
  if _path.is_dir() and str(_path) not in sys.path:
    sys.path.insert(0, str(_path))

# pylint: disable=g-import-not-at-top,g-importing-member
from fr3_camera_controller import CANONICAL_CAMERAS  # noqa: E402
from fr3_camera_controller import render_labeled_tile  # noqa: E402
from fr3_config import ARM_SIDES  # noqa: E402
from fr3_config import ArmSide  # noqa: E402
from fr3_config import DEFAULT_REST_POSE_RAD  # noqa: E402
from fr3_config import default_sim_config  # noqa: E402
from fr3_config import load_robot_config  # noqa: E402
from fr3_config import validate_arm_side  # noqa: E402
from fr3_config import validate_robot_config_complete  # noqa: E402
from fr3_duo_robot import draw_fk_crosshairs  # noqa: E402
from fr3_duo_robot import Fr3DuoRobot  # noqa: E402
from fr3_model import compute_arm_fk  # noqa: E402
from fr3_safety import AbortWatcher  # noqa: E402
from fr3_safety import clamp_q_to_padded_limits  # noqa: E402
from fr3_session import Fr3Session  # noqa: E402
import numpy as np  # noqa: E402
from robot_repl import ArmAdapter  # noqa: E402
from robot_repl import ReplConfig  # noqa: E402
# pylint: enable=g-import-not-at-top,g-importing-member

DEFAULT_MAX_VEL_RAD_S = min(0.75, math.radians(45.0))
DEFAULT_DT_S = 0.05
DEFAULT_WIDTH = 1280
DEFAULT_HEIGHT = 720


def _normalize_arms(arms: Sequence[str]) -> tuple[ArmSide, ...]:
  """Validates and deduplicates requested FR3 arm side names."""
  selected: list[ArmSide] = []
  for side in arms:
    key = validate_arm_side(str(side).strip().lower())
    if key not in selected:
      selected.append(key)
  if not selected:
    raise ValueError("arms must include at least one of 'left' or 'right'.")
  return tuple(selected)


def _tile_and_save_jpeg(
    tiles: Sequence[np.ndarray], dest: pathlib.Path, quality: int
) -> tuple[int, int]:
  """Tiles RGB frames into a 1xN or 2-column mosaic and writes a JPEG."""
  if len(tiles) == 1:
    canvas = tiles[0]
  else:
    target_h = max(int(img.shape[0]) for img in tiles)
    target_w = max(int(img.shape[1]) for img in tiles)
    cols = 2 if len(tiles) >= 4 else len(tiles)
    rows = int(math.ceil(len(tiles) / cols))
    canvas = np.zeros((rows * target_h, cols * target_w, 3), dtype=np.uint8)
    for idx, cell in enumerate(tiles):
      if (cell.shape[1], cell.shape[0]) != (target_w, target_h):
        cell = cv2.resize(
            cell, (target_w, target_h), interpolation=cv2.INTER_AREA
        )
      row_i, col_i = divmod(idx, cols)
      y0, x0 = row_i * target_h, col_i * target_w
      canvas[y0 : y0 + target_h, x0 : x0 + target_w] = cell
  dest.parent.mkdir(parents=True, exist_ok=True)
  bgr = cv2.cvtColor(
      np.ascontiguousarray(canvas, dtype=np.uint8), cv2.COLOR_RGB2BGR
  )
  if not cv2.imwrite(str(dest), bgr, [cv2.IMWRITE_JPEG_QUALITY, int(quality)]):
    raise RuntimeError(f"Failed to write JPEG image to {dest}")
  return int(canvas.shape[1]), int(canvas.shape[0])


def _resolve_rt_cap_deg_s(cfg: Any, robot: Any) -> float:
  """Resolves finite per-joint speed ceiling (deg/s) from config/RT profile."""
  if cfg.max_joint_speed_deg_s is not None:
    rt_raw = cfg.max_joint_speed_deg_s
  else:
    rt_info = getattr(robot, "realtime_info", None)
    rt_raw = getattr(rt_info, "max_joint_speed_deg_s", 15.0)
  rt_raw_f = float(rt_raw)
  if not math.isfinite(rt_raw_f):
    raise ValueError(f"Non-finite max_joint_speed_deg_s: {rt_raw!r}")
  return max(1.0, min(45.0, rt_raw_f))


def _resolve_record_dir(
    record_dir: str | pathlib.Path | None,
    *,
    norm_mode: str,
    dry_run: bool,
) -> pathlib.Path | None:
  """Defaults `R7` MP4 recording on live HW; `""` disables explicitly."""
  if record_dir is not None:
    text = str(record_dir).strip()
    return pathlib.Path(text) if text else None
  if norm_mode == "hardware" and not dry_run:
    stamp = time.strftime("%Y%m%d_%H%M%S")
    return pathlib.Path("logs") / f"repl_{stamp}"
  return None


def _check_motion_result(label: str, result: Any) -> None:
  if hasattr(result, "ok") and not result.ok:
    raise RuntimeError(
        f"FR3 {label} failed: {getattr(result, 'reason', result)}"
    )


def build_repl_config(
    *,
    mode: str = "sim",
    config_path: str | pathlib.Path | None = None,
    dry_run: bool = False,
    arms: Sequence[ArmSide] = ARM_SIDES,
    width: int = DEFAULT_WIDTH,
    height: int = DEFAULT_HEIGHT,
    cache_ttl_s: float = 0.15,
    enable_depth: bool = False,
    watch_stdin: bool = False,
    record_dir: str | pathlib.Path | None = None,
    record_fps: float = 10.0,
    custom_spec: Any | None = None,
    sim_physics: bool = False,
) -> ReplConfig:
  """Connects `Fr3Session(Fr3DuoRobot)` and returns a `ReplConfig`.

  Args:
    mode: `"sim"` or `"hardware"`.
    config_path: Optional path to `config/robot_config.json`.
    dry_run: When True in `"hardware"` mode, validates offline without live FCI.
    arms: Arm sides to expose (`"left"`, `"right"`, or both).
    width: Camera render width in sim (defaults to canonical `1280`).
    height: Camera render height in sim (defaults to canonical `720`).
    cache_ttl_s: Coalescing TTL so 4-camera `snap()` calls `observe_scene` once.
    enable_depth: Enables aligned wrist D405 / sim depth on `observe()`.
    watch_stdin: Enables `AbortWatcher` `q`+Enter polling when run interactively
      in `tmux` session `robot` (still keeps `SIGINT` owned by `robot-repl`).
    record_dir: Directory for session-wide 4-cam MP4 recording (`R7`). When
      `None` on live hardware (`mode="hardware", dry_run=False`), defaults to
      `logs/repl_<timestamp>`; pass `""` to disable explicitly.
    record_fps: Recording frame rate in Hz.
    custom_spec: Optional `mujoco.MjSpec` (valid only in `mode="sim"`) with
      custom `<freejoint/>` props; when `None`, uses the canonical Duo MJCF.
    sim_physics: When True (valid only in `mode="sim"`), enables dynamic MuJoCo
      physics execution (`mj_step`, jaw stall detection, contact wrenches).

  Returns:
    Configured `ReplConfig` wrapping the live `Fr3Session`.
  """
  selected_arms = _normalize_arms(arms)
  norm_mode = str(mode).strip().lower()
  cfg = (
      load_robot_config(config_path)
      if (config_path is not None or norm_mode == "hardware")
      else default_sim_config()
  )
  if norm_mode == "hardware" and not dry_run:
    missing = validate_robot_config_complete(cfg)
    if missing:
      raise ValueError(
          "Incomplete or unconfirmed RobotConfig for live hardware: "
          + ", ".join(missing)
      )
  eff_record_dir = _resolve_record_dir(
      record_dir, norm_mode=norm_mode, dry_run=bool(dry_run)
  )
  robot = Fr3DuoRobot(
      cfg,
      mode=mode,
      dry_run=dry_run,
      enable_depth=bool(enable_depth),
      custom_spec=custom_spec,
      sim_physics=bool(sim_physics),
  )
  was_connected = bool(getattr(robot, "is_connected", False))
  try:
    session = Fr3Session(
        robot,
        abort_watcher=AbortWatcher(watch_stdin=bool(watch_stdin)),
        record_dir=eff_record_dir,
        record_fps=record_fps,
    )
    session.connect()
  except BaseException:
    try:
      robot.close()
    except Exception:  # pylint: disable=broad-exception-caught
      pass
    raise

  obs_pool = futures.ThreadPoolExecutor(
      max_workers=1, thread_name_prefix="fr3_repl_obs"
  )
  motion_active = threading.Event()
  closed = False

  def _abort(reason: str = "repl_abort", *, force: bool = False) -> None:
    """Aborts any in-flight motion (`R3`); idle shutdown still parks cleanly."""
    if force or motion_active.is_set():
      session.abort_watcher.trigger(reason)

  def _close_session() -> None:
    nonlocal closed
    if closed:
      return
    closed = True
    _abort("repl_close", force=True)
    try:
      close_renderer = getattr(robot, "close_thread_renderer", None)
      if callable(close_renderer):
        try:
          obs_pool.submit(close_renderer).result(timeout=5.0)
        except Exception:  # pylint: disable=broad-exception-caught
          pass
    finally:
      obs_pool.shutdown(wait=True)
    try:
      session.close()
    finally:
      if was_connected:
        robot.close()

  try:
    rt_cap_deg = _resolve_rt_cap_deg_s(cfg, robot)
    arm_max_vel_rad_s = min(DEFAULT_MAX_VEL_RAD_S, math.radians(rt_cap_deg))

    motion_lock = threading.RLock()
    cam_lock = threading.Lock()
    cam_cache: dict[str, Any] = {"ts": -1.0, "frames": {}}
    last_grip_status: dict[ArmSide, Any] = {}

    def _invalidate_cam_cache() -> None:
      with cam_lock:
        cam_cache["ts"] = -1.0
        cam_cache["frames"] = {}

    @contextlib.contextmanager
    def _motion_section() -> Iterator[None]:
      """Guards actuation under `motion_lock` and invalidates camera cache."""
      try:
        with motion_lock:
          motion_active.set()
          try:
            yield
          finally:
            motion_active.clear()
      finally:
        _invalidate_cam_cache()

    def _clamp_speed_deg(speed_deg_s: float | None) -> float | None:
      """Validates and clamps optional joint speed ceiling in deg/s."""
      if speed_deg_s is None:
        return None
      speed_f = float(speed_deg_s)
      if not math.isfinite(speed_f):
        raise ValueError(f"Non-finite speed_deg_s: {speed_deg_s!r}")
      return max(1.0, min(rt_cap_deg, speed_f))

    def _run_observe_locked(
        *,
        output_dir: str | pathlib.Path | None = None,
        include_depth: bool | None = None,
    ) -> Any:
      kwargs: dict[str, Any] = {"width": int(width), "height": int(height)}
      if output_dir is not None:
        kwargs["output_dir"] = output_dir
      if include_depth is not None:
        kwargs["include_depth"] = bool(include_depth)
      obs = obs_pool.submit(robot.observe_scene, **kwargs).result()
      cam_cache["frames"] = {
          k: np.ascontiguousarray(v, dtype=np.uint8)
          for k, v in obs.frames.items()
      }
      cam_cache["ts"] = time.monotonic()
      return obs

    def _set_phase(name: str) -> None:
      """Updates active `EpisodeRecorder` phase (no-op if not recording)."""
      if session.recorder is not None:
        session.recorder.set_phase(str(name))

    def _observe(
        *,
        output_dir: str | pathlib.Path | None = None,
        include_depth: bool | None = None,
    ) -> Any:
      """Returns a full `SceneObservation` (`calibration`, `depths`, bounds)."""
      with motion_lock:
        with cam_lock:
          return _run_observe_locked(
              output_dir=output_dir, include_depth=include_depth
          )

    def _snap_fk(
        out_path: str | pathlib.Path = "snap_fk.jpg",
        *,
        cams: str | Sequence[str] | None = None,
        quality: int = 85,
        show_grid: bool = True,
        grid_step_m: float = 0.01,
    ) -> dict[str, Any]:
      """Saves a tiled JPEG with FK pinch crosshairs and pixel coordinates."""
      quality_i = int(quality)
      if isinstance(quality, bool) or not 1 <= quality_i <= 100:
        raise ValueError(f"quality must be in [1, 100], got {quality!r}.")
      step_f = float(grid_step_m)
      if not math.isfinite(step_f) or step_f < 0.0:
        raise ValueError(
            f"grid_step_m must be finite and >= 0, got {grid_step_m!r}."
        )
      if cams is None:
        selected_cams: tuple[str, ...] = CANONICAL_CAMERAS
      elif isinstance(cams, str):
        selected_cams = (cams,)
      else:
        selected_cams = tuple(str(cam) for cam in cams)
      if not selected_cams:
        raise ValueError("cams must select at least one camera.")

      with motion_lock:
        with cam_lock:
          obs = _run_observe_locked()
        for cam_name in selected_cams:
          if cam_name not in obs.frames:
            raise KeyError(
                f"Unknown camera {cam_name!r}; available:"
                f" {sorted(obs.frames.keys())}"
            )
        tcp_positions: dict[ArmSide, np.ndarray] = {}
        if obs.calibration:
          tcp_positions = {
              side: np.asarray(
                  obs.state.arm(side).tcp_pos_base, dtype=np.float64
              )
              for side in selected_arms
          }

      tiles: list[np.ndarray] = []
      projected: dict[str, dict[ArmSide, dict[str, float]]] = {}
      for cam_name in selected_cams:
        tile, cam_proj = draw_fk_crosshairs(
            obs.frames[cam_name],
            obs.calibration.get(cam_name),
            tcp_positions,
            show_grid=bool(show_grid),
            grid_step_m=step_f,
        )
        tiles.append(
            render_labeled_tile(
                tile, cam_name, tile_w=tile.shape[1], tile_h=tile.shape[0]
            )
        )
        projected[cam_name] = cam_proj

      dest = pathlib.Path(out_path)
      out_w, out_h = _tile_and_save_jpeg(tiles, dest, quality_i)
      return {
          "path": str(dest),
          "size": [out_w, out_h],
          "cams": list(selected_cams),
          "projected": projected,
      }

    def _move_arm(
        side: ArmSide,
        waypoints: Sequence[Sequence[float]],
        *,
        speed_deg_s: float | None = None,
        allow_initial_table_lift: bool = False,
        continuous: bool = True,
    ) -> Any:
      """Executes single-arm waypoints under `motion_lock` with abort."""
      side = validate_arm_side(side)
      eff_speed = _clamp_speed_deg(speed_deg_s)
      wps = [clamp_q_to_padded_limits(wp).tolist() for wp in waypoints]
      with _motion_section():
        res = robot.move_arm_waypoints(
            side,
            wps,
            abort_watcher=session.abort_watcher,
            speed_deg_s=eff_speed,
            allow_initial_table_lift=allow_initial_table_lift,
            continuous=bool(continuous),
        )
      _check_motion_result(f"{side} arm move", res)
      return res

    def _move_bimanual(
        left_waypoints: Sequence[Sequence[float]],
        right_waypoints: Sequence[Sequence[float]],
        *,
        speed_deg_s: float | None = None,
        allow_initial_table_lift: bool = False,
        continuous: bool = True,
    ) -> Any:
      """Executes synchronized dual-arm waypoints under `motion_lock`."""
      eff_speed = _clamp_speed_deg(speed_deg_s)
      l_wps = [clamp_q_to_padded_limits(wp).tolist() for wp in left_waypoints]
      r_wps = [clamp_q_to_padded_limits(wp).tolist() for wp in right_waypoints]
      with _motion_section():
        res = robot.move_bimanual_waypoints(
            l_wps,
            r_wps,
            abort_watcher=session.abort_watcher,
            speed_deg_s=eff_speed,
            allow_initial_table_lift=allow_initial_table_lift,
            continuous=bool(continuous),
        )
      _check_motion_result("bimanual move", res)
      return res

    def _contact_move(
        side: ArmSide,
        direction: Sequence[float] = (0.0, 0.0, -1.0),
        *,
        max_distance_m: float = 0.05,
        step_m: float = 0.005,
        max_tau_ext_n: float = 9.0,
        contact_force_n: float | None = 5.0,
        tare: bool = True,
        linear_speed_m_s: float = 0.05,
        speed_deg_s: float | None = None,
    ) -> Any:
      """Runs a `R6` force-guarded Cartesian move under `motion_lock`."""
      arm_side = validate_arm_side(side)
      eff_speed = _clamp_speed_deg(speed_deg_s)
      with _motion_section():
        return robot.move_cartesian_until_contact(
            arm_side,
            direction=direction,
            max_distance_m=max_distance_m,
            step_m=step_m,
            max_tau_ext_n=max_tau_ext_n,
            contact_force_n=contact_force_n,
            tare=tare,
            linear_speed_m_s=linear_speed_m_s,
            speed_deg_s=eff_speed,
            abort_watcher=session.abort_watcher,
        )

    def _grip_status(
        side: ArmSide,
        closure_0_to_1: float,
        *,
        speed: float = 0.5,
        force: float = 0.5,
        wait: bool = True,
    ) -> Any:
      """Moves gripper (`0.0`=open, `1.0`=closed) and returns `RobotiqStatus`."""
      arm_side = validate_arm_side(side)
      val_f = float(closure_0_to_1)
      if not math.isfinite(val_f):
        raise ValueError(f"Non-finite gripper closure: {closure_0_to_1!r}")
      with _motion_section():
        status = robot.move_gripper(
            arm_side,
            val_f,
            speed=speed,
            force=force,
            wait=wait,
            abort_watcher=session.abort_watcher,
        )
      last_grip_status[arm_side] = status
      return status

    def _make_arm(side: ArmSide) -> ArmAdapter:
      def _read_q() -> np.ndarray:
        with motion_lock:
          state = robot.read_state()
        return np.asarray(state.arm(side).q_rad, dtype=np.float64).reshape(-1)

      def _move_q(q_target: np.ndarray, speed_rad_s: float) -> None:
        q_arr = np.asarray(q_target, dtype=np.float64).reshape(-1)
        speed_f = float(speed_rad_s)
        if not np.all(np.isfinite(q_arr)) or not math.isfinite(speed_f):
          raise ValueError("FR3 move_q target and speed must be finite.")
        q_clamped = clamp_q_to_padded_limits(q_arr)
        speed_deg = _clamp_speed_deg(math.degrees(speed_f))
        with _motion_section():
          q_now = clamp_q_to_padded_limits(
              robot.read_state().arm(side).q_rad
          )
          res = robot.move_arm_waypoints(
              side,
              [q_now.tolist(), q_clamped.tolist()],
              abort_watcher=session.abort_watcher,
              speed_deg_s=speed_deg,
          )
        _check_motion_result(f"{side} move", res)

      def _cmd_q(q_target: np.ndarray) -> None:
        _move_q(q_target, arm_max_vel_rad_s)

      def _fk(q_arm: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        return compute_arm_fk(robot.mj_model, side, q_arm)

      def _ik(
          pos: Sequence[float] | np.ndarray,
          rot: Sequence[Sequence[float]] | np.ndarray,
          q_seed: Sequence[float] | np.ndarray,
          *,
          max_outer: int = 10,
          pos_tol_m: float = 1e-3,
          ori_tol_rad: float = 2e-2,
      ) -> np.ndarray:
        target_pos = np.asarray(pos, dtype=np.float64).reshape(3)
        target_rot = np.asarray(rot, dtype=np.float64).reshape(3, 3)
        seed_arr = np.asarray(q_seed, dtype=np.float64).reshape(-1)
        if not (
            np.all(np.isfinite(target_pos))
            and np.all(np.isfinite(target_rot))
            and np.all(np.isfinite(seed_arr))
        ):
          raise ValueError(
              "FR3 IK inputs (pos, rot, q_seed) must be finite."
          )
        q_cur = clamp_q_to_padded_limits(seed_arr)
        pos_err = float("inf")
        ori_err = float("inf")
        for _ in range(max(1, int(max_outer))):
          q_cur = np.asarray(
              robot.solve_cartesian_step_ik(
                  side, q_cur, target_pos, target_rot
              ),
              dtype=np.float64,
          ).reshape(-1)
          fk_pos, fk_rot = compute_arm_fk(robot.mj_model, side, q_cur)
          pos_err = float(np.linalg.norm(target_pos - fk_pos))
          rot_trace = float(np.trace(target_rot @ fk_rot.T))
          ori_err = math.acos(max(-1.0, min(1.0, 0.5 * (rot_trace - 1.0))))
          if pos_err <= float(pos_tol_m) and ori_err <= float(ori_tol_rad):
            break
        max_allowed = max(0.015, float(pos_tol_m) * 5.0)
        max_ori_allowed = max(0.15, float(ori_tol_rad) * 5.0)
        if not (pos_err <= max_allowed and ori_err <= max_ori_allowed):
          raise ValueError(
              f"FR3 {side} IK residual pos={pos_err:.4f} m (max"
              f" {max_allowed:.4f} m), ori={ori_err:.4f} rad (max"
              f" {max_ori_allowed:.4f} rad)."
          )
        return clamp_q_to_padded_limits(q_cur)

      def _read_grip() -> float:
        with motion_lock:
          return float(robot.read_state().arm(side).gripper_ratio)

      def _cmd_grip(val: float) -> None:
        _grip_status(side, val)

      def _read_eff() -> np.ndarray:
        with motion_lock:
          tau = robot.read_state().arm(side).tau_j
        return np.asarray(tau, dtype=np.float64).reshape(-1)

      def _park() -> None:
        if session.abort_watcher.aborted:
          return
        with _motion_section():
          res = robot.home(
              arm=side,
              abort_watcher=session.abort_watcher,
              lift_first_m=0.05,
          )
        _check_motion_result(f"{side} park", res)

      return ArmAdapter(
          read_q=_read_q,
          cmd_q=_cmd_q,
          move_q=_move_q,
          fk=_fk,
          ik=_ik,
          read_grip=_read_grip,
          cmd_grip=_cmd_grip,
          read_eff=_read_eff,
          park=_park,
          close=None,
          max_vel_rad_s=arm_max_vel_rad_s,
          dt_s=DEFAULT_DT_S,
          home_q=clamp_q_to_padded_limits(DEFAULT_REST_POSE_RAD[side]),
          grip_wait_s=0.0,
          grip_open_value=0.0,
          grip_closed_value=1.0,
      )

    def _make_cam(cam_name: str) -> Callable[[], np.ndarray]:
      def _grab() -> np.ndarray:
        with motion_lock:
          with cam_lock:
            now = time.monotonic()
            frames = cam_cache["frames"]
            if cam_name not in frames or (now - cam_cache["ts"]) > float(
                cache_ttl_s
            ):
              _run_observe_locked()
              frames = cam_cache["frames"]
            if cam_name not in frames:
              raise KeyError(
                  f"Camera {cam_name!r} missing from observe_scene(): "
                  f"{sorted(frames.keys())}"
              )
            return frames[cam_name].copy()

      return _grab

    def _step_sim(duration_s: float = 0.2) -> Any:
      """Advances MuJoCo physics by `duration_s` under `motion_lock`."""
      with _motion_section():
        return robot.step_sim(duration_s)

    return ReplConfig(
        arms={side: _make_arm(side) for side in selected_arms},
        cameras={cam: _make_cam(cam) for cam in CANONICAL_CAMERAS},
        extra_ns={
            "robot": robot,
            "session": session,
            "planner": session.planner,
            "run_phase": session.run_phase,
            "config": cfg,
            "motion_lock": motion_lock,
            "abort": lambda reason="repl_abort": _abort(reason, force=True),
            "move_arm": _move_arm,
            "move_bimanual": _move_bimanual,
            "contact_move": _contact_move,
            "grip_status": _grip_status,
            "last_grip_status": last_grip_status,
            "observe": _observe,
            "snap_fk": _snap_fk,
            "set_phase": _set_phase,
            "step_sim": _step_sim,
        },
        close=_close_session,
        abort=_abort,
    )
  except BaseException:
    try:
      _close_session()
    except Exception:  # pylint: disable=broad-exception-caught
      pass
    raise
