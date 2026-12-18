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
"""Thin `robot-repl` adapter for the SO-101 6-DoF follower arm."""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
import importlib.util
import json
import math
import os
import pathlib
import sys
import threading
import time
from typing import Any

import numpy as np

_THIS_DIR = pathlib.Path(os.path.abspath(__file__)).parent
_SKILLS_DIR = _THIS_DIR.parent.parent
_ROBOT_REPL_SCRIPTS = _SKILLS_DIR / "robot-repl" / "scripts"
if str(_ROBOT_REPL_SCRIPTS) not in sys.path:
  sys.path.insert(0, str(_ROBOT_REPL_SCRIPTS))

from robot_repl import ArmAdapter, ReplConfig, open_camera_callbacks


def _load_so101_wave() -> Any:
  """Loads sibling `wave.py` without colliding with stdlib `wave`."""
  mod_name = "_so101_bringup_wave"
  if mod_name in sys.modules:
    return sys.modules[mod_name]
  wave_path = _THIS_DIR / "wave.py"
  spec = importlib.util.spec_from_file_location(mod_name, wave_path)
  if spec is None or spec.loader is None:
    raise ImportError(f"Could not load SO-101 wave module from {wave_path}")
  mod = importlib.util.module_from_spec(spec)
  sys.modules[mod_name] = mod
  spec.loader.exec_module(mod)
  return mod


_so101_wave = _load_so101_wave()

DEFAULT_TEMP_WARN_C = 55.0
DEFAULT_TEMP_MAX_C = 70.0


def _resolve_robot_id(
    robot_id: str | None, cfg_path: pathlib.Path | None
) -> str:
  if robot_id:
    return str(robot_id)
  if cfg_path is not None and cfg_path.is_file():
    raw = json.loads(cfg_path.read_text(encoding="utf-8"))
    if isinstance(raw, Mapping) and raw.get("robot_id"):
      return str(raw["robot_id"])
  return "my_follower"


def build_repl_config(
    *,
    port: str | None = None,
    config_path: str | pathlib.Path | None = None,
    robot_id: str | None = None,
    arm_name: str = "so101",
    hz: float = 25.0,
    cameras: Sequence[str] | Mapping[str, Any] | None = None,
    temp_warn_c: float | None = DEFAULT_TEMP_WARN_C,
    temp_max_c: float | None = DEFAULT_TEMP_MAX_C,
    driver_factory: Callable[..., Any] | None = None,
    camera_factory: Callable[..., Any] | None = None,
    sleep_fn: Callable[[float], None] = time.sleep,
) -> ReplConfig:
  """Connects an SO-101 arm and optional cameras, returning `ReplConfig`."""
  hz_val = max(10.0, min(float(hz), 50.0))
  cfg_path = pathlib.Path(config_path) if config_path else None
  resolved_id = _resolve_robot_id(robot_id, cfg_path)
  if port is not None:
    resolved_port = str(port)
  elif driver_factory is not None:
    resolved_port = "mock"
  else:
    resolved_port = _so101_wave._detect_serial_port(cfg_path)

  driver = (driver_factory or _so101_wave._create_driver)(
      port=resolved_port, robot_id=resolved_id
  )
  driver.connect()

  close_cams: Callable[[], None] | None = None
  try:
    cam_builder = camera_factory or open_camera_callbacks
    cam_map, close_cams = cam_builder(cameras)
    body_joints = tuple(_so101_wave.BODY_JOINTS)
    all_motors = tuple(_so101_wave.ALL_MOTORS)
    max_vel_rad_s = float(_so101_wave.DEFAULT_MAX_SPEED_RAD_S)
    rest_pose = {k: float(v) for k, v in driver.read_pose().items()}
    home_q = np.array(
        [math.radians(float(rest_pose[j])) for j in body_joints],
        dtype=np.float64,
    )
  except BaseException:
    try:
      driver.disconnect(disable_torque=False)
    except Exception:  # pylint: disable=broad-exception-caught
      pass
    if close_cams is not None:
      try:
        close_cams()
      except Exception:  # pylint: disable=broad-exception-caught
        pass
    raise

  cmd_lock = threading.Lock()
  target_pose = dict(rest_pose)

  def _pose_to_rad(pose: Mapping[str, float]) -> np.ndarray:
    return np.array(
        [math.radians(float(pose[j])) for j in body_joints], dtype=np.float64
    )

  def _read_q() -> np.ndarray:
    with cmd_lock:
      return _pose_to_rad(driver.read_pose())

  def _cmd_q(q_arm: np.ndarray) -> None:
    arr = np.asarray(q_arm, dtype=np.float64).reshape(len(body_joints))
    if not np.all(np.isfinite(arr)):
      raise ValueError(f"Non-finite SO-101 joint target: {arr.tolist()}")
    with cmd_lock:
      for joint_name, rad_val in zip(body_joints, arr):
        target_pose[joint_name] = math.degrees(float(rad_val))
      clamped = _so101_wave._clamp_pose(target_pose, driver.bounds)
      target_pose.update(clamped)
      driver.send_pose(clamped)

  def _read_grip() -> float:
    with cmd_lock:
      return float(driver.read_pose()["gripper"])

  def _cmd_grip(val: float) -> None:
    fval = float(val)
    if not math.isfinite(fval):
      raise ValueError(f"Non-finite SO-101 gripper value: {val!r}")
    with cmd_lock:
      cur_grip = float(driver.read_pose()["gripper"])
      goal_pose = _so101_wave._clamp_pose(
          {**target_pose, "gripper": fval}, driver.bounds, margin=0.0
      )
      goal_grip = float(goal_pose["gripper"])
      max_step = max(1.0, float(_so101_wave.DEFAULT_MAX_STEP_DEG) * 0.9)
      delta = goal_grip - cur_grip
      n_steps = max(1, int(math.ceil(abs(delta) / max_step)))
      dt_s = 1.0 / hz_val
      for step_idx in range(1, n_steps + 1):
        step_pose = dict(goal_pose)
        step_pose["gripper"] = (
            goal_grip
            if step_idx == n_steps
            else cur_grip + delta * (step_idx / n_steps)
        )
        driver.send_pose(step_pose)
        target_pose.update(step_pose)
        if step_idx < n_steps:
          sleep_fn(dt_s)

  def _read_temp() -> dict[str, float]:
    with cmd_lock:
      return {k: float(v) for k, v in driver.read_temperatures().items()}

  def _park() -> None:
    with cmd_lock:
      cur_pose = {k: float(v) for k, v in driver.read_pose().items()}
      body_diff = max(abs(cur_pose[j] - rest_pose[j]) for j in body_joints)
      max_diff = max(abs(cur_pose[m] - rest_pose[m]) for m in all_motors)
      if max_diff <= 1.0:
        clamped = _so101_wave._clamp_pose(rest_pose, driver.bounds, margin=0.0)
        driver.send_pose(clamped)
        target_pose.update(clamped)
        return
      park_speed_deg_s = math.degrees(min(0.50, max_vel_rad_s))
      if body_diff <= float(_so101_wave.REST_TOLERANCE_DEG):
        steps = _so101_wave._cosine_segment(
            cur_pose, rest_pose, park_speed_deg_s, hz_val, min_duration=0.3
        )
      else:
        pre_park = _so101_wave._pre_park_pose(rest_pose, driver.bounds)
        steps = _so101_wave._cosine_segment(
            cur_pose, pre_park, park_speed_deg_s, hz_val, min_duration=1.0
        )
        tail = _so101_wave._cosine_segment(
            pre_park, rest_pose, park_speed_deg_s, hz_val, min_duration=0.8
        )
        steps.extend(tail[1:] if len(tail) > 1 else tail)
      dt_s = 1.0 / hz_val
      last_sent = dict(cur_pose)
      for wp in steps:
        last_sent = _so101_wave._clamp_pose(wp, driver.bounds, margin=0.0)
        driver.send_pose(last_sent)
        sleep_fn(dt_s)
      target_pose.update(last_sent)

  def _close() -> None:
    try:
      with cmd_lock:
        disable_torque = False
        try:
          final_pose = driver.read_pose()
          final_err = max(
              abs(float(final_pose[j]) - rest_pose[j]) for j in body_joints
          )
          disable_torque = final_err <= float(_so101_wave.REST_TOLERANCE_DEG)
        except Exception:  # pylint: disable=broad-exception-caught
          disable_torque = False
        driver.disconnect(disable_torque=disable_torque)
    finally:
      close_cams()

  adapter = ArmAdapter(
      read_q=_read_q,
      cmd_q=_cmd_q,
      read_grip=_read_grip,
      cmd_grip=_cmd_grip,
      park=_park,
      close=_close,
      max_vel_rad_s=max_vel_rad_s,
      dt_s=1.0 / hz_val,
      home_q=home_q,
      grip_open_value=100.0,
      grip_closed_value=0.0,
      read_temp=_read_temp if hasattr(driver, "read_temperatures") else None,
      temp_warn_c=temp_warn_c,
      temp_max_c=temp_max_c,
  )
  return ReplConfig(
      arms={arm_name: adapter},
      cameras=cam_map,
      extra_ns={
          "driver": driver,
          "joint_names": list(body_joints),
          "rest_pose_deg": dict(rest_pose),
      },
  )
