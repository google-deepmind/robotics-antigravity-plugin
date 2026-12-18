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
"""Thin I2RT YAM adapter wiring stock `i2rt` and `yam_ik` onto `calibration_runner`."""

from __future__ import annotations

import argparse
from collections.abc import Callable, Sequence
import importlib
import json
import os
import sys
import time
from typing import Any

import numpy as np

_SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
for _p in (
    _SCRIPT_DIR,
    os.path.abspath(
        os.path.join(_SCRIPT_DIR, "..", "..", "i2rt-yam-ik", "scripts")
    ),
    os.path.abspath(
        os.path.join(_SCRIPT_DIR, "..", "..", "i2rt-yam-bringup", "scripts")
    ),
):
  if _p not in sys.path and os.path.isdir(_p):
    sys.path.insert(0, _p)

import calibration_runner as cr  # pylint: disable=g-import-not-at-top
import charuco_lib as clib  # pylint: disable=g-import-not-at-top

YAM_DEFAULT_PARK = np.array(
    [-0.02, 0.01, 0.01, -0.07, -0.02, 0.0], dtype=np.float64
)


class YamKinematicsBackend:
  """Wraps sibling `i2rt-yam-ik` `YamIk` onto `KinematicsBackend`."""

  def __init__(
      self,
      *,
      xml_path: str | None = None,
      arm_type: str = "yam",
      gripper_type: str = "linear_4310",
  ) -> None:
    try:
      yam_ik = importlib.import_module("yam_ik")
    except ImportError as exc:
      raise RuntimeError(
          "Could not import `yam_ik` from `i2rt-yam-ik`; install `mujoco`."
      ) from exc
    self._ik = yam_ik.YamIk(
        xml_path=xml_path, arm_type=arm_type, gripper_type=gripper_type
    )
    self.arm_dof = int(self._ik.arm_dof)
    self.xml_path: str | None = (
        str(getattr(self._ik, "xml_path", None) or xml_path)
        if (getattr(self._ik, "xml_path", None) or xml_path)
        else None
    )
    self.ee_site: str | None = getattr(self._ik, "site_name", None)

  def joint_limits(self) -> tuple[np.ndarray, np.ndarray]:
    rng = self._ik.model.jnt_range[: self.arm_dof]
    return (
        np.asarray(rng[:, 0], np.float64).copy(),
        np.asarray(rng[:, 1], np.float64).copy(),
    )

  def fk(self, q_arm: np.ndarray) -> np.ndarray:
    return self._ik.fk(q_arm)

  def solve_ik(
      self, t_base_ee: np.ndarray, q_seed: np.ndarray
  ) -> np.ndarray | None:
    try:
      return self._ik.solve(t_base_ee, q_seed=q_seed)
    except ValueError:
      return None

  def t_ee_cam_prior(self) -> np.ndarray | None:
    return self._ik.wrist_cam_extrinsic()


class YamArmBackend:
  """Wraps stock public `i2rt.robots.get_robot.get_yam_robot` onto `ArmBackend`."""

  def __init__(
      self,
      *,
      channel: str = "can0",
      arm_type: str = "yam",
      gripper_type: str = "no_gripper",
      park_pose: Sequence[float] | np.ndarray = YAM_DEFAULT_PARK,
      sim: bool = False,
  ) -> None:
    self.channel, self.arm_type, self.gripper_type, self.sim = (
        channel,
        arm_type,
        gripper_type,
        bool(sim),
    )
    self._park = clib.validate_finite_array(park_pose, "park_pose", ndim=1)
    self.arm_dof = int(self._park.size)
    self._robot: Any = None

  def open(self) -> None:
    if self._robot is not None:
      return
    try:
      get_mod = importlib.import_module("i2rt.robots.get_robot")
      utils_mod = importlib.import_module("i2rt.robots.utils")
    except ImportError as exc:
      raise RuntimeError(
          "Install stock `i2rt` package for YAM hardware control."
      ) from exc
    if not self.sim:
      try:
        importlib.import_module("macos_can").install_mac_can()
      except ImportError:
        pass

    def _enum(cls: Any, val: str) -> Any:
      k = val.strip().lower()
      for m in cls:
        if k in (m.name.lower(), str(m.value).lower()):
          return m
      raise ValueError(f"Unsupported {cls.__name__}: {val!r}")

    arm_e, grip_e = _enum(utils_mod.ArmType, self.arm_type), _enum(
        utils_mod.GripperType, self.gripper_type
    )
    self._robot = (
        get_mod.get_yam_robot(arm_type=arm_e, gripper_type=grip_e, sim=True)
        if self.sim
        else get_mod.get_yam_robot(
            channel=self.channel,
            arm_type=arm_e,
            gripper_type=grip_e,
            zero_gravity_mode=False,
        )
    )

  def close(self) -> None:
    if self._robot is not None:
      try:
        mc = getattr(self._robot, "motor_chain", None)
        if mc is not None and getattr(mc, "running", False):
          mc.running = False
          time.sleep(0.05)
        self._robot.close()
      finally:
        self._robot = None

  def get_joint_pos(self) -> np.ndarray:
    if self._robot is None:
      raise RuntimeError("YAM arm is not open.")
    return np.asarray(self._robot.get_joint_pos(), dtype=np.float64)

  def command_joint_pos(self, q_full: np.ndarray) -> None:
    if self._robot is None:
      raise RuntimeError("YAM arm is not open.")
    if (
        not self.sim
        and hasattr(self._robot, "motor_chain")
        and not self._robot.motor_chain.running
    ):
      raise RuntimeError("YAM motor_chain stopped unexpectedly.")
    self._robot.command_joint_pos(np.asarray(q_full, dtype=np.float64))

  def park_pose(self) -> np.ndarray:
    return self._park.copy()

  def open_end_effector(
      self,
      target_open: float = 0.9,
      duration_s: float = 1.0,
      sleep_fn: Callable[[float], None] = time.sleep,
  ) -> None:
    """Smoothly ramps the trailing YAM gripper joint (0.0=closed, 1.0=open)."""
    if self._robot is None:
      return
    if not np.isfinite(target_open):
      raise ValueError(f"target_open must be finite, got {target_open!r}")
    if not (np.isfinite(duration_s) and duration_s > 0.0):
      raise ValueError(
          f"duration_s must be finite and positive, got {duration_s!r}"
      )
    q_full = clib.validate_finite_array(
        self.get_joint_pos(), "q_full", ndim=1
    ).copy()
    if q_full.size <= self.arm_dof:
      return
    g_start = float(q_full[self.arm_dof])
    g_target = float(np.clip(target_open, 0.0, 1.0))
    if abs(g_target - g_start) <= 1e-4:
      q_full[self.arm_dof] = g_target
      self.command_joint_pos(q_full)
      return
    dt = 0.02
    steps = max(1, int(round(max(float(duration_s), dt) / dt)))
    q_cmd = q_full.copy()
    for i in range(1, steps + 1):
      u = i / float(steps)
      s = u * u * u * (10.0 + u * (-15.0 + 6.0 * u))
      q_cmd[self.arm_dof] = g_start + s * (g_target - g_start)
      self.command_joint_pos(q_cmd)
      if i < steps:
        sleep_fn(dt)


def _parse_cam_spec(
    spec_str: str, mount: str, args: argparse.Namespace
) -> cr.CameraStream:
  name, rest = spec_str.split("=", 1)
  parts = rest.split(":", 1) if not rest.startswith("rs://") else [rest]
  src_raw = parts[0]
  intr = clib.read_json_safe(parts[1]) if len(parts) == 2 and parts[1] else None
  timeout_s = float(getattr(args, "cam_timeout_s", cr.DEFAULT_CAM_TIMEOUT_S))
  w_world = getattr(args, "world_cam_width", None)
  h_world = getattr(args, "world_cam_height", None)
  if mount == "world":
    if w_world is not None or h_world is not None:
      width = int(w_world) if w_world is not None else 1280
      height = int(h_world) if h_world is not None else 720
    elif getattr(args, "cmd", None) == "wave-calibrate" and (
        args.cam_width is not None or args.cam_height is not None
    ):
      width = int(args.cam_width) if args.cam_width is not None else 1280
      height = int(args.cam_height) if args.cam_height is not None else 720
    else:
      width, height = 1280, 720
  else:
    width = int(args.cam_width) if args.cam_width is not None else 640
    height = int(args.cam_height) if args.cam_height is not None else 480
  if src_raw.startswith("rs://"):
    return cr.RealSenseCameraStream(
        name,
        serial=src_raw[5:] or None,
        mount=mount,
        width=width,
        height=height,
        fps=args.cam_fps,
        timeout_s=timeout_s,
    )
  src: int | str = int(src_raw) if src_raw.isdigit() else src_raw
  return cr.V4L2CameraStream(
      name,
      src,
      mount=mount,
      width=width,
      height=height,
      fps=args.cam_fps,
      intrinsics=intr,
      timeout_s=timeout_s,
  )


def main(argv: Sequence[str] | None = None) -> int:
  parser = argparse.ArgumentParser(
      description="I2RT YAM ChArUco calibration runner."
  )
  sub = parser.add_subparsers(dest="cmd", required=True)

  def _add_flags(
      p: argparse.ArgumentParser, *, default_base_type: str | None = "fixed"
  ) -> None:
    p.add_argument("--channel", default="can0")
    p.add_argument("--arm-type", default="yam")
    p.add_argument("--gripper-type", default="linear_4310")
    p.add_argument("--xml-path", default=None)
    p.add_argument("--session-dir", default="charuco_session")
    p.add_argument("--wrist-cam", default="wrist=rs://")
    p.add_argument("--world-cam", action="append", default=[])
    p.add_argument(
        "--base-type", choices=("fixed", "floating"), default=default_base_type
    )
    clib.add_board_args(p)
    cr.add_camera_args(p)

  p_d = sub.add_parser("discover")
  _add_flags(p_d)
  p_d.add_argument("--target-poses", type=int, default=16)
  p_d.add_argument("--sweep-radii-m", type=float, nargs="+", default=None)
  p_d.add_argument("--sweep-heights-m", type=float, nargs="+", default=None)
  p_d.add_argument("--wrist-roll-joint", type=int, default=-1)
  p_d.add_argument("--max-wrist-roll-deg", type=float, default=60.0)
  p_d.add_argument(
      "--max-tilt-deg", type=float, default=cr.DEFAULT_MAX_TILT_DEG
  )
  p_d.add_argument("--board-hint-xyz", type=float, nargs=3, default=None)

  p_w = sub.add_parser("wave-calibrate")
  clib.add_board_args(p_w)
  cr.add_camera_args(
      p_w,
      default_width=None,
      default_height=None,
      default_world_width=None,
      default_world_height=None,
  )
  p_w.add_argument("--camera", required=True)
  p_w.add_argument("--mount", choices=("world", "link"), default="world")
  p_w.add_argument("--output-dir", default="charuco_session")
  cr.add_wave_calibrate_args(p_w)
  cr.add_dashboard_args(p_w)

  p_s = sub.add_parser("sweep-capture")
  _add_flags(p_s, default_base_type=None)
  p_s.add_argument("--confirm-motion", action="store_true")
  p_s.add_argument(
      "--max-vel-rad-s", type=float, default=cr.DEFAULT_MAX_VEL_RAD_S
  )
  p_s.add_argument("--wave-joint", type=int, nargs=2, default=None)
  p_s.add_argument("--with-repeatability", action="store_true")
  p_s.add_argument("--robot-cal", default=".robot_calibration.json")
  p_s.add_argument("--sim", action="store_true")

  args = parser.parse_args(argv)
  spec = clib.board_spec_from_args(args)
  if args.cmd == "wave-calibrate":
    res = cr.run_wave_calibrate(
        _parse_cam_spec(args.camera, args.mount, args),
        spec,
        args.output_dir,
        target_views=args.target_views,
        min_coverage=args.min_coverage,
        max_rmse_px=args.max_rmse_px,
        min_sharpness=args.min_sharpness,
        min_center_shift_px=args.min_center_shift_px,
        max_duration_s=args.max_duration_s,
        dashboard=args.dashboard,
        dashboard_host=args.dashboard_host,
        dashboard_port=args.dashboard_port,
        dashboard_linger_s=args.dashboard_linger_s,
    )
    print(
        json.dumps(
            {
                "saved_path": res["saved_path"],
                "overlay_path": res.get("overlay_path"),
                "reproj_rmse_px": res["reproj_rmse_px"],
            },
            indent=2,
        )
    )
    return 0

  kin = YamKinematicsBackend(
      xml_path=args.xml_path,
      arm_type=args.arm_type,
      gripper_type=args.gripper_type,
  )
  wrist_cam = _parse_cam_spec(args.wrist_cam, "link", args)
  world_cams = [_parse_cam_spec(w, "world", args) for w in args.world_cam]
  if args.cmd == "discover":
    out = cr.run_discover(
        [wrist_cam, *world_cams],
        kin,
        spec,
        args.session_dir,
        YAM_DEFAULT_PARK,
        base_type=args.base_type,
        target_poses=args.target_poses,
        radii_m=args.sweep_radii_m,
        heights_m=args.sweep_heights_m,
        wrist_roll_joint=args.wrist_roll_joint,
        max_wrist_roll_deg=args.max_wrist_roll_deg,
        max_tilt_deg=args.max_tilt_deg,
        board_hint_xyz=args.board_hint_xyz,
    )
    print(cr.format_discover_summary(out, args.session_dir), flush=True)
  elif args.cmd == "sweep-capture":
    arm = YamArmBackend(
        channel=args.channel,
        arm_type=args.arm_type,
        gripper_type=args.gripper_type,
        sim=args.sim,
    )
    print(
        clib.format_plain_english_report(
            cr.run_sweep_capture(
                arm,
                kin,
                wrist_cam,
                world_cams,
                spec,
                args.session_dir,
                base_type=args.base_type,
                confirm_motion=args.confirm_motion,
                max_vel_rad_s=args.max_vel_rad_s,
                wave_joints=args.wave_joint,
                with_repeatability=args.with_repeatability,
                robot_cal_path=args.robot_cal,
            )
        )
    )
  return 0


if __name__ == "__main__":
  sys.exit(main())
