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
"""Thin `robot-repl` adapter for I2RT YAM / YAM Pro 6-DoF arms."""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
import importlib.util
import math
import os
import pathlib
import sys
import threading
from typing import Any

import numpy as np

_THIS_DIR = pathlib.Path(os.path.abspath(__file__)).parent
_SKILLS_DIR = _THIS_DIR.parent.parent
for _path in (
    _SKILLS_DIR / "i2rt-yam-ik" / "scripts",
    _SKILLS_DIR / "robot-repl" / "scripts",
):
  if str(_path) not in sys.path:
    sys.path.append(str(_path))


def _load_macos_can() -> Any:
  """Loads sibling `macos_can.py` without putting its dir on `sys.path`."""
  mod_name = "_i2rt_macos_can"
  if mod_name in sys.modules:
    return sys.modules[mod_name]
  can_path = _THIS_DIR / "macos_can.py"
  spec = importlib.util.spec_from_file_location(mod_name, can_path)
  if spec is None or spec.loader is None:
    return None
  mod = importlib.util.module_from_spec(spec)
  sys.modules[mod_name] = mod
  try:
    spec.loader.exec_module(mod)
  except ImportError:
    sys.modules.pop(mod_name, None)
    return None
  return mod


macos_can = _load_macos_can()

from robot_repl import ArmAdapter, ReplConfig, open_camera_callbacks
from yam_ik import YamIk

try:
  from i2rt.robots.get_robot import (  # pytype: disable=import-error
      get_yam_robot,
  )
  from i2rt.robots.motor_chain_robot import (  # pytype: disable=import-error
      ArmType,
      GripperType,
  )
except ImportError:
  get_yam_robot = None
  ArmType = None
  GripperType = None

DEFAULT_MAX_VEL_RAD_S = 0.75
DEFAULT_DT_S = 0.02
DEFAULT_TEMP_WARN_C = 65.0
DEFAULT_TEMP_MAX_C = 80.0


def _resolve_enum(enum_cls: Any, value: Any) -> Any:
  if enum_cls is None or isinstance(value, enum_cls):
    return value
  text = str(value).strip()
  try:
    return enum_cls(text.lower())
  except ValueError:
    return enum_cls[text.upper()]


def _extract_yam_temps(obs: Any, dof: int) -> dict[str, float] | None:
  """Extracts per-motor Damiao temperatures (deg C) from observations."""
  if not isinstance(obs, Mapping):
    return None
  t_mos = obs.get("temp_mos")
  t_rot = obs.get("temp_rotor")
  mos_arr = (
      np.asarray(t_mos, dtype=np.float64).reshape(-1)
      if t_mos is not None
      else None
  )
  rot_arr = (
      np.asarray(t_rot, dtype=np.float64).reshape(-1)
      if t_rot is not None
      else None
  )
  if mos_arr is not None and mos_arr.size == 0:
    mos_arr = None
  if rot_arr is not None and rot_arr.size == 0:
    rot_arr = None
  if mos_arr is None and rot_arr is None:
    return None
  if mos_arr is not None and rot_arr is not None:
    if mos_arr.shape == rot_arr.shape:
      vals = np.maximum(mos_arr, rot_arr)
    else:
      vals = (
          rot_arr
          if float(np.max(rot_arr)) >= float(np.max(mos_arr))
          else mos_arr
      )
  else:
    vals = mos_arr if mos_arr is not None else rot_arr
  assert vals is not None
  n_vals = int(vals.size)
  out: dict[str, float] = {}
  for idx in range(n_vals):
    label = "gripper" if (n_vals == dof + 1 and idx == dof) else f"j{idx + 1}"
    out[label] = float(vals[idx])
  return out


def _connect_yam_arm(
    *,
    channel: str,
    arm_type: str,
    gripper_type: str,
    arm_arg: Any,
    grip_arg: Any,
    sim: bool,
    xml_path: str | None,
    temp_warn_c: float | None,
    temp_max_c: float | None,
    factory: Callable[..., Any],
    ik_cls: Callable[..., Any],
) -> tuple[ArmAdapter, Any, Any]:
  """Connects one YAM arm + YamIk solver and returns `(adapter, robot, ik)`."""
  ik_solver = ik_cls(
      arm_type=arm_type, gripper_type=gripper_type, xml_path=xml_path
  )
  if sim:
    robot = factory(arm_type=arm_arg, gripper_type=grip_arg, sim=True)
  else:
    robot = factory(
        channel=channel,
        arm_type=arm_arg,
        gripper_type=grip_arg,
        zero_gravity_mode=False,
    )
  try:
    if hasattr(robot, "temp_record_flag"):
      try:
        robot.temp_record_flag = True
      except Exception:  # pylint: disable=broad-exception-caught
        pass

    dof = int(ik_solver.arm_dof)
    q_init = np.asarray(robot.get_joint_pos(), dtype=np.float64).reshape(-1)
    if q_init.size < dof:
      raise ValueError(
          f"Expected at least {dof} joints from YAM robot, got {q_init.size}."
      )
    has_gripper = q_init.size > dof
    jnt_lo = np.full(dof, -math.pi, dtype=np.float64)
    jnt_hi = np.full(dof, math.pi, dtype=np.float64)
    mj_model = getattr(ik_solver, "model", None)
    if mj_model is not None and hasattr(mj_model, "jnt_range"):
      for j_id in range(int(getattr(mj_model, "njnt", 0))):
        q_adr = int(mj_model.jnt_qposadr[j_id])
        if 0 <= q_adr < dof and bool(mj_model.jnt_limited[j_id]):
          jnt_lo[q_adr] = float(mj_model.jnt_range[j_id, 0])
          jnt_hi[q_adr] = float(mj_model.jnt_range[j_id, 1])
  except BaseException:
    try:
      robot.close()
    except Exception:  # pylint: disable=broad-exception-caught
      pass
    raise
  cmd_lock = threading.Lock()
  target_full = q_init.copy()

  def _read_q() -> np.ndarray:
    return np.asarray(robot.get_joint_pos(), dtype=np.float64).reshape(-1)[:dof]

  def _cmd_q(q_arm: np.ndarray) -> None:
    arr = np.asarray(q_arm, dtype=np.float64).reshape(dof)
    if not np.all(np.isfinite(arr)):
      raise ValueError(f"Non-finite YAM joint target: {arr.tolist()}")
    clipped = np.clip(arr, jnt_lo, jnt_hi)
    with cmd_lock:
      target_full[:dof] = clipped
      robot.command_joint_pos(target_full.copy())

  def _fk(q_arm: np.ndarray) -> np.ndarray:
    return ik_solver.fk(np.asarray(q_arm, dtype=np.float64).reshape(dof))

  def _ik(
      pos: Sequence[float] | np.ndarray,
      rot: Sequence[Sequence[float]] | np.ndarray,
      q_seed: Sequence[float] | np.ndarray,
      **ik_kwargs: Any,
  ) -> np.ndarray:
    pose = np.eye(4, dtype=np.float64)
    pose[:3, :3] = np.asarray(rot, dtype=np.float64).reshape(3, 3)
    pose[:3, 3] = np.asarray(pos, dtype=np.float64).reshape(3)
    seed = np.asarray(q_seed, dtype=np.float64).reshape(dof)
    return np.asarray(
        ik_solver.solve(pose, q_seed=seed, **ik_kwargs), dtype=np.float64
    ).reshape(dof)

  def _read_grip() -> float:
    return float(
        np.asarray(robot.get_joint_pos(), dtype=np.float64).reshape(-1)[dof]
    )

  def _cmd_grip(val: float) -> None:
    fval = float(val)
    if not math.isfinite(fval):
      raise ValueError(f"Non-finite YAM gripper value: {val!r}")
    clipped_val = float(np.clip(fval, 0.0, 1.0))
    with cmd_lock:
      target_full[dof] = clipped_val
      robot.command_joint_pos(target_full.copy())

  def _read_eff() -> np.ndarray:
    obs = robot.get_observations()
    eff = obs.get("joint_eff") if isinstance(obs, Mapping) else None
    if eff is None:
      return np.zeros(dof, dtype=np.float64)
    return np.asarray(eff, dtype=np.float64).reshape(-1)[:dof]

  def _read_temp() -> dict[str, float] | None:
    obs = (
        robot.get_observations() if hasattr(robot, "get_observations") else None
    )
    parsed = _extract_yam_temps(obs, dof)
    if parsed is not None:
      return parsed
    joint_state = getattr(robot, "_joint_state", None)
    if joint_state is None:
      return None
    return _extract_yam_temps(
        {
            "temp_mos": getattr(joint_state, "temp_mos", None),
            "temp_rotor": getattr(joint_state, "temp_rotor", None),
        },
        dof,
    )

  has_temp_source = hasattr(robot, "get_observations") or hasattr(
      robot, "_joint_state"
  )
  adapter = ArmAdapter(
      read_q=_read_q,
      cmd_q=_cmd_q,
      fk=_fk,
      ik=_ik,
      read_grip=_read_grip if has_gripper else None,
      cmd_grip=_cmd_grip if has_gripper else None,
      read_eff=_read_eff if hasattr(robot, "get_observations") else None,
      close=robot.close,
      max_vel_rad_s=DEFAULT_MAX_VEL_RAD_S,
      dt_s=DEFAULT_DT_S,
      home_q=q_init[:dof].copy(),
      grip_open_value=1.0 if has_gripper else None,
      grip_closed_value=0.0 if has_gripper else None,
      read_temp=_read_temp if has_temp_source else None,
      temp_warn_c=temp_warn_c,
      temp_max_c=temp_max_c,
  )
  return adapter, robot, ik_solver


def build_repl_config(
    *,
    channel: str = "can0",
    channels: Mapping[str, str] | None = None,
    arm_type: str = "yam",
    gripper_type: str = "linear_4310",
    arm_name: str = "yam",
    sim: bool = False,
    interface: str | None = None,
    backend_channel: str | int | None = None,
    xml_path: str | None = None,
    cameras: Sequence[str] | Mapping[str, Any] | None = None,
    temp_warn_c: float | None = DEFAULT_TEMP_WARN_C,
    temp_max_c: float | None = DEFAULT_TEMP_MAX_C,
    robot_factory: Callable[..., Any] | None = None,
    ik_factory: Callable[..., Any] | None = None,
    camera_factory: Callable[..., Any] | None = None,
) -> ReplConfig:
  """Connects single or bimanual YAM arm(s) + IK + cameras for `robot-repl`."""
  factory = robot_factory or get_yam_robot
  if factory is None:
    raise RuntimeError(
        "i2rt is not installed; install i2rt or pass robot_factory."
    )
  if channels is not None:
    if not isinstance(channels, Mapping) or not channels:
      raise ValueError("channels must be a non-empty {arm_name: can} mapping.")
    channel_map = {str(k).strip(): str(v).strip() for k, v in channels.items()}
    if any(not k or not v for k, v in channel_map.items()):
      raise ValueError(f"Invalid empty arm or channel in {channels!r}.")
    if not sim and len(set(channel_map.values())) != len(channel_map):
      raise ValueError(f"Duplicate CAN channel in {channels!r}.")
    bimanual_mode = True
  else:
    channel_map = {arm_name: channel}
    bimanual_mode = False

  if not sim and robot_factory is None:
    if macos_can is not None:
      macos_can.install_mac_can(
          interface=interface, backend_channel=backend_channel
      )
    elif sys.platform in ("darwin", "win32"):
      raise RuntimeError(f"python-can is required for YAM CAN on {sys.platform}.")

  arm_arg = _resolve_enum(ArmType, arm_type)
  grip_arg = _resolve_enum(GripperType, gripper_type)
  ik_cls = ik_factory or YamIk

  arms_map: dict[str, ArmAdapter] = {}
  robots_map: dict[str, Any] = {}
  ik_map: dict[str, Any] = {}
  opened_robots: list[Any] = []
  try:
    for name, chan in channel_map.items():
      adapter, robot, ik_solver = _connect_yam_arm(
          channel=chan,
          arm_type=arm_type,
          gripper_type=gripper_type,
          arm_arg=arm_arg,
          grip_arg=grip_arg,
          sim=sim,
          xml_path=xml_path,
          temp_warn_c=temp_warn_c,
          temp_max_c=temp_max_c,
          factory=factory,
          ik_cls=ik_cls,
      )
      arms_map[name] = adapter
      robots_map[name] = robot
      ik_map[name] = ik_solver
      opened_robots.append(robot)

    cam_builder = camera_factory or open_camera_callbacks
    cam_map, close_cams = cam_builder(cameras)
  except BaseException:
    for robot in reversed(opened_robots):
      try:
        robot.close()
      except Exception:  # pylint: disable=broad-exception-caught
        pass
    raise

  if not bimanual_mode:
    sole_name = arm_name
    sole_robot = robots_map[sole_name]
    sole_ik = ik_map[sole_name]

    def _close_single() -> None:
      try:
        sole_robot.close()
      finally:
        close_cams()

    arms_map[sole_name].close = _close_single
    return ReplConfig(
        arms=arms_map,
        cameras=cam_map,
        extra_ns={
            "robot": sole_robot,
            "ik_solver": sole_ik,
            "make_topdown": sole_ik.make_topdown_grasp_pose,
            "make_grasp": sole_ik.make_grasp_pose,
            "solve_topdown": sole_ik.solve_topdown,
        },
    )

  first_ik = next(iter(ik_map.values()))
  extra_ns: dict[str, Any] = {
      "robots": robots_map,
      "ik_solvers": ik_map,
      "make_topdown": first_ik.make_topdown_grasp_pose,
      "make_grasp": first_ik.make_grasp_pose,
  }
  if len(robots_map) == 1:
    extra_ns["robot"] = next(iter(robots_map.values()))
    extra_ns["ik_solver"] = first_ik
    extra_ns["solve_topdown"] = first_ik.solve_topdown

  return ReplConfig(
      arms=arms_map,
      cameras=cam_map,
      extra_ns=extra_ns,
      close=close_cams,
  )
