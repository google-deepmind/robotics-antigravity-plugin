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
#
# /// script
# requires-python = ">=3.10,<3.13"
# dependencies = [
#     "mujoco",
#     "numpy",
#     "opencv-contrib-python-headless>=4.7",
#     "trossen-arm",
# ]
# ///
"""Thin Trossen WidowX AI (`wxai_v0`) adapter onto `calibration_runner`."""

from __future__ import annotations

import argparse
from collections.abc import Sequence
import glob
import importlib
import json
import math
import os
import pathlib
import re
import shutil
import subprocess
import sys
import tempfile
from typing import Any

import cv2
import numpy as np

_SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
if _SCRIPT_DIR not in sys.path:
  sys.path.insert(0, _SCRIPT_DIR)

import calibration_runner as cr  # pylint: disable=g-import-not-at-top
import charuco_lib as clib  # pylint: disable=g-import-not-at-top

TROSSEN_SLEEP_POSE = np.zeros(6, dtype=np.float64)
TROSSEN_HOME_POSE = np.array(
    [0.0, math.pi / 4.0, math.pi / 4.0, 0.0, 0.0, 0.0], dtype=np.float64
)
_GL_TO_CV = np.diag([1.0, -1.0, -1.0])
DEFAULT_RS_V4L2_WIDTH = 1280
DEFAULT_RS_V4L2_HEIGHT = 720
_RS_ENUM_TIMEOUT_S = 5.0
_RS_ENUM_CACHE: dict[bool, str] = {}


def _find_default_wxai_xml() -> pathlib.Path:
  candidates = [
      pathlib.Path(os.getcwd()) / "wxai_follower.xml",
      pathlib.Path(os.getcwd()) / "trossen_wxai" / "wxai_follower.xml",
      pathlib.Path(_SCRIPT_DIR) / "trossen_wxai" / "wxai_follower.xml",
  ]
  for c in candidates:
    if c.is_file():
      return c
  raise FileNotFoundError(
      "Could not locate `wxai_follower.xml`; pass `--xml-path"
      " /path/to/wxai_follower.xml`."
  )


class TrossenKinematicsBackend:
  """MuJoCo FK + damped-LS Jacobian IK for Trossen WidowX AI (`wxai_v0`)."""

  def __init__(
      self,
      *,
      xml_path: str | pathlib.Path | None = None,
      ee_site: str = "ee_gripper_link",
      cam_name: str = "wrist_cam",
  ) -> None:
    try:
      mujoco = importlib.import_module("mujoco")
    except ImportError as exc:
      raise RuntimeError(
          "Install `mujoco` for Trossen WidowX AI kinematics."
      ) from exc
    self._mj = mujoco
    xml_p = pathlib.Path(xml_path) if xml_path else _find_default_wxai_xml()
    if not xml_p.is_file():
      raise FileNotFoundError(f"Trossen MJCF XML not found: {xml_p}")
    self.xml_path = str(xml_p)
    self.ee_site = ee_site
    self._model = mujoco.MjModel.from_xml_path(str(xml_p))
    self._data = mujoco.MjData(self._model)
    self._jnt_ids: list[int] = []
    for ji in range(self._model.njnt):
      jname = (
          mujoco.mj_id2name(self._model, mujoco.mjtObj.mjOBJ_JOINT, ji) or ""
      )
      if (
          self._model.jnt_type[ji] == mujoco.mjtJoint.mjJNT_HINGE
          and "carriage" not in jname
      ):
        self._jnt_ids.append(ji)
    if not self._jnt_ids:
      raise ValueError(f"No hinge arm joints found in {xml_p}")
    self.arm_dof = len(self._jnt_ids)
    self._qpos_addrs = np.array(
        [int(self._model.jnt_qposadr[j]) for j in self._jnt_ids], dtype=np.int32
    )
    self._dof_addrs = np.array(
        [int(self._model.jnt_dofadr[j]) for j in self._jnt_ids], dtype=np.int32
    )
    self._ee_site_id = int(
        mujoco.mj_name2id(self._model, mujoco.mjtObj.mjOBJ_SITE, ee_site)
    )
    if self._ee_site_id < 0:
      raise ValueError(f"EE site {ee_site!r} not found in {xml_p}")
    self._cam_id = int(
        mujoco.mj_name2id(self._model, mujoco.mjtObj.mjOBJ_CAMERA, cam_name)
    )

  def joint_limits(self) -> tuple[np.ndarray, np.ndarray]:
    rng = self._model.jnt_range[self._jnt_ids]
    return (
        np.asarray(rng[:, 0], np.float64).copy(),
        np.asarray(rng[:, 1], np.float64).copy(),
    )

  def fk(self, q_arm: np.ndarray) -> np.ndarray:
    q = clib.validate_finite_array(q_arm, "q_arm", ndim=1, length=self.arm_dof)
    self._data.qpos[:] = 0.0
    self._data.qpos[self._qpos_addrs] = q
    self._mj.mj_fwdPosition(self._model, self._data)
    r = self._data.site_xmat[self._ee_site_id].reshape(3, 3)
    p = self._data.site_xpos[self._ee_site_id]
    return clib.make_se3(r, p)

  def solve_ik(
      self, t_base_ee: np.ndarray, q_seed: np.ndarray
  ) -> np.ndarray | None:
    tgt = clib.validate_finite_array(t_base_ee, "t_base_ee", ndim=2)
    p_tgt, r_tgt = tgt[:3, 3], tgt[:3, :3]
    lo, hi = self.joint_limits()
    seed0 = np.clip(
        clib.validate_finite_array(
            q_seed, "q_seed", ndim=1, length=self.arm_dof
        ),
        lo,
        hi,
    )
    seeds = [seed0]
    if self.arm_dof == TROSSEN_HOME_POSE.size:
      seeds.append(np.clip(TROSSEN_HOME_POSE, lo, hi))
    jacp = np.zeros((3, self._model.nv), dtype=np.float64)
    jacr = np.zeros((3, self._model.nv), dtype=np.float64)
    for seed in seeds:
      q = seed.copy()
      for it in range(120):
        self._data.qpos[:] = 0.0
        self._data.qpos[self._qpos_addrs] = q
        self._mj.mj_fwdPosition(self._model, self._data)
        p_cur = self._data.site_xpos[self._ee_site_id]
        r_cur = self._data.site_xmat[self._ee_site_id].reshape(3, 3)
        p_err = p_tgt - p_cur
        w_err = cv2.Rodrigues(r_tgt @ r_cur.T)[0].reshape(3)
        if (
            float(np.linalg.norm(p_err)) < 1e-4
            and float(np.linalg.norm(w_err)) < 1e-3
        ):
          return q
        self._mj.mj_jacSite(
            self._model, self._data, jacp, jacr, self._ee_site_id
        )
        jac = np.vstack([jacp[:, self._dof_addrs], jacr[:, self._dof_addrs]])
        dq = jac.T @ np.linalg.solve(
            jac @ jac.T + 1e-4 * np.eye(6), np.concatenate([p_err, w_err])
        )
        step = float(np.max(np.abs(dq)))
        if step > 0.25:
          dq *= 0.25 / step
        q_next = np.clip(q + dq, lo, hi)
        if it >= 20 and float(np.max(np.abs(q_next - q))) < 1e-4:
          break
        q = q_next
      t_chk = self.fk(q)
      p_mm, r_deg = clib.pose_delta_mm_deg(t_chk, tgt)
      if p_mm < 2.0 and r_deg < 1.0:
        return q
    return None

  def t_ee_cam_prior(self) -> np.ndarray | None:
    if self._cam_id < 0:
      return None
    q_ref = (
        TROSSEN_HOME_POSE
        if self.arm_dof == TROSSEN_HOME_POSE.size
        else np.zeros(self.arm_dof)
    )
    t_be = self.fk(q_ref)
    r_bc = self._data.cam_xmat[self._cam_id].reshape(3, 3) @ _GL_TO_CV
    t_bc = clib.make_se3(r_bc, self._data.cam_xpos[self._cam_id])
    return clib.invert_se3(t_be) @ t_bc


_FW_MINOR_RE = re.compile(
    r"controller\s+firmware\s+version:\s*['\"]?v?(\d+\.\d+)(?:\.\d+)?['\"]?",
    re.IGNORECASE,
)
_REEXEC_ENV = "_CHARUCO_TROSSEN_REEXEC"
_MIN_REEXEC_FW_VERSION = (1, 8)


def _parse_controller_firmware_minor(text: str) -> str | None:
  """Extracts `<major>.<minor>` from trossen_arm controller firmware logs."""
  m = _FW_MINOR_RE.search(text)
  return m.group(1) if m else None


def _fw_minor_at_least(
    fw_minor: str, min_version: tuple[int, int] = _MIN_REEXEC_FW_VERSION
) -> bool:
  """Returns True if `<major>.<minor>` meets the minimum supported floor."""
  parts = fw_minor.split(".")
  if len(parts) != 2 or not all(p.isdigit() for p in parts):
    return False
  return (int(parts[0]), int(parts[1])) >= min_version


def _resolved_self_script() -> str | None:
  """Returns resolved `__file__` if `sys.argv[0]` points to this script."""
  if not sys.argv or not sys.argv[0] or sys.argv[0].startswith("-"):
    return None
  try:
    self_path = pathlib.Path(__file__).resolve()
    if pathlib.Path(sys.argv[0]).resolve() == self_path:
      return str(self_path)
  except OSError:
    return None
  return None


def _configure_capturing_stderr(
    drv: Any, *args: Any
) -> tuple[str, Exception | None]:
  """Runs `drv.configure(*args)` while capturing C++ stderr for version parsing."""
  captured = ""
  err: Exception | None = None
  saved_fd: int | None = None
  try:
    sys.stderr.flush()
    saved_fd = os.dup(2)
  except OSError:
    saved_fd = None
  if saved_fd is None:
    try:
      drv.configure(*args)
    except Exception as exc:  # pylint: disable=broad-exception-caught
      err = exc
    return "", err
  with tempfile.TemporaryFile(mode="w+b") as tmp:
    try:
      os.dup2(tmp.fileno(), 2)
      drv.configure(*args)
    except Exception as exc:  # pylint: disable=broad-exception-caught
      err = exc
    finally:
      try:
        sys.stderr.flush()
      except OSError:
        pass
      os.dup2(saved_fd, 2)
      os.close(saved_fd)
      tmp.seek(0)
      captured = tmp.read().decode("utf-8", errors="replace")
      if captured:
        sys.stderr.write(captured)
        sys.stderr.flush()
  return captured, err


class TrossenArmBackend:
  """Wraps `trossen_arm.TrossenArmDriver` onto `ArmBackend` with native `move_to`."""

  def __init__(
      self,
      *,
      arm_ip: str,
      model_name: str = "wxai_v0",
      end_effector: str = "wxai_v0_follower",
      park_pose: Sequence[float] | np.ndarray = TROSSEN_SLEEP_POSE,
      timeout_s: float = 20.0,
      auto_reexec: bool = True,
  ) -> None:
    if not arm_ip or any(c.isspace() for c in arm_ip):
      raise ValueError(f"Invalid Trossen arm IP: {arm_ip!r}")
    self.arm_ip = arm_ip
    self.model_name = model_name
    self.end_effector = end_effector
    self.timeout_s = float(timeout_s)
    self.auto_reexec = bool(auto_reexec)
    self._park = clib.validate_finite_array(park_pose, "park_pose", ndim=1)
    self.arm_dof = int(self._park.size)
    self._driver: Any = None
    self._trossen: Any = None

  def open(self) -> None:
    if self._driver is not None:
      return
    try:
      ta = importlib.import_module("trossen_arm")
    except ImportError as exc:
      raise RuntimeError(
          "Install `trossen_arm` for Trossen WidowX AI hardware control."
      ) from exc
    self._trossen = ta
    model_e = getattr(ta.Model, self.model_name)
    ee_e = getattr(ta.StandardEndEffector, self.end_effector)
    drv = ta.TrossenArmDriver()
    captured, exc = _configure_capturing_stderr(
        drv, model_e, ee_e, self.arm_ip, True, self.timeout_s
    )
    if isinstance(exc, TypeError):
      captured, exc = _configure_capturing_stderr(
          drv, model_e, ee_e, self.arm_ip, True
      )
    if exc is not None:
      msg = str(exc)
      if "major and minor versions" in msg.lower() or "firmware" in msg.lower():
        fw_minor = _parse_controller_firmware_minor(f"{captured}\n{msg}")
        uv_bin = shutil.which("uv") if self.auto_reexec else None
        script_path = _resolved_self_script() if self.auto_reexec else None
        if (
            fw_minor
            and _fw_minor_at_least(fw_minor)
            and uv_bin
            and script_path
            and os.environ.get(_REEXEC_ENV) != "1"
        ):
          print(
              f"[trossen] Controller firmware is v{fw_minor}.x on"
              f" {self.arm_ip}; "
              "auto-restarting with `uv run --with"
              f' "trossen-arm=={fw_minor}.*"`...',
              flush=True,
          )
          env = dict(os.environ)
          env[_REEXEC_ENV] = "1"
          os.execvpe(
              uv_bin,
              [
                  uv_bin,
                  "run",
                  "--with",
                  f"trossen-arm=={fw_minor}.*",
                  script_path,
                  *sys.argv[1:],
              ],
              env,
          )
        pin = f"{fw_minor}.*" if fw_minor else "<major>.<minor>.*"
        raise RuntimeError(
            f"Trossen driver/firmware mismatch on {self.arm_ip}: {msg}\n"
            f"Re-run with the matching driver minor version, e.g.: "
            f'uv run --with "trossen-arm=={pin}" ...'
        ) from exc
      raise exc
    drv.set_arm_modes(ta.Mode.position)
    self._driver = drv

  def close(self) -> None:
    if self._driver is not None:
      drv = self._driver
      self._driver = None
      try:
        drv.set_arm_modes(self._trossen.Mode.idle)
      finally:
        drv.cleanup()

  def get_joint_pos(self) -> np.ndarray:
    if self._driver is None:
      raise RuntimeError("Trossen arm is not open.")
    return np.asarray(self._driver.get_all_positions(), dtype=np.float64)

  def move_to(
      self, q_full: np.ndarray, max_vel_rad_s: float, *, blocking: bool = True
  ) -> float:
    if self._driver is None:
      raise RuntimeError("Trossen arm is not open.")
    if not (math.isfinite(max_vel_rad_s) and max_vel_rad_s > 0.0):
      raise ValueError(
          f"max_vel_rad_s must be positive finite, got {max_vel_rad_s!r}"
      )
    q_arm = clib.validate_finite_array(q_full, "q_full", ndim=1)[: self.arm_dof]
    q_cur = self.get_joint_pos()[: self.arm_dof]
    delta = float(np.max(np.abs(q_arm - q_cur)))
    if delta < 1e-4:
      return 0.0
    vel = min(float(max_vel_rad_s), cr.HARD_MAX_VEL_RAD_S)
    # Quintic peak velocity is 1.875 * delta / T; keep >= 0.5 s for smooth ramps.
    goal_time = max(0.5, (delta / max(vel, 0.05)) * 1.875)
    self._driver.set_arm_positions(
        q_arm.tolist(), goal_time=goal_time, blocking=blocking
    )
    return goal_time

  def start_move_to(self, q_full: np.ndarray, max_vel_rad_s: float) -> float:
    """Starts a non-blocking native quintic move and returns its duration (s)."""
    return self.move_to(q_full, max_vel_rad_s, blocking=False)

  def command_joint_pos(self, q_full: np.ndarray) -> None:
    if self._driver is None:
      raise RuntimeError("Trossen arm is not open.")
    q_arm = clib.validate_finite_array(q_full, "q_full", ndim=1)[: self.arm_dof]
    self._driver.set_arm_positions(
        q_arm.tolist(), goal_time=0.12, blocking=False
    )

  def park_pose(self) -> np.ndarray:
    return self._park.copy()

  def open_end_effector(self, target_m: float = 0.040) -> None:
    """Opens the Trossen WidowX AI gripper to `target_m` (meters)."""
    if self._driver is None or self._trossen is None:
      return
    if not math.isfinite(target_m):
      raise ValueError(f"target_m must be finite, got {target_m!r}")
    safe_target_m = float(np.clip(target_m, 0.0, 0.045))
    self._driver.set_gripper_mode(self._trossen.Mode.position)
    self._driver.set_gripper_position(
        safe_target_m, goal_time=1.0, blocking=True
    )


def parse_rs_enumerate_intrinsics(
    text: str, serial: str, width: int, height: int
) -> dict[str, Any] | None:
  """Parses factory Color `(K, D)` for `serial` from `rs-enumerate-devices -c` output."""
  cur_sn: str | None = None
  in_block = False
  vals: dict[str, str] = {}
  hdr = f'Intrinsic of "Color" / {int(width)}x{int(height)}'
  for line in text.splitlines():
    m = re.search(r"Serial Number\s*:\s*(\S+)", line)
    if m and "Asic" not in line:
      cur_sn = m.group(1).strip()
      in_block = False
    elif cur_sn == serial and hdr in line:
      in_block = True
      vals = {}
    elif in_block and (
        line.startswith(" Intrinsic")
        or line.startswith("Intrinsic")
        or line.startswith("Extrinsic")
    ):
      break
    elif in_block:
      for k in ("Fx", "Fy", "PPX", "PPY", "Coeffs"):
        if line.strip().startswith(k + ":"):
          vals[k] = line.split(":", 1)[1].strip()
  if not all(k in vals for k in ("Fx", "Fy", "PPX", "PPY")):
    return None
  k_mat = np.array(
      [
          [float(vals["Fx"]), 0.0, float(vals["PPX"])],
          [0.0, float(vals["Fy"]), float(vals["PPY"])],
          [0.0, 0.0, 1.0],
      ],
      dtype=np.float64,
  )
  coeffs = [float(x) for x in vals.get("Coeffs", "0 0 0 0 0").split()[:5]]
  while len(coeffs) < 5:
    coeffs.append(0.0)
  return {
      "K": k_mat,
      "D": np.asarray(coeffs, dtype=np.float64),
      "width": int(width),
      "height": int(height),
      "source": f"realsense_eeprom:{serial}",
  }


def _run_rs_enumerate(
    *, calibration: bool = False, use_cache: bool = True
) -> str:
  if use_cache and calibration in _RS_ENUM_CACHE:
    return _RS_ENUM_CACHE[calibration]
  cmd = (
      ["rs-enumerate-devices", "-c"]
      if calibration
      else ["rs-enumerate-devices"]
  )
  out = subprocess.check_output(cmd, text=True, timeout=_RS_ENUM_TIMEOUT_S)
  if use_cache:
    _RS_ENUM_CACHE[calibration] = out
  return out


def resolve_realsense_v4l2(
    serial: str, width: int, height: int, *, fallback_640: bool = False
) -> tuple[str, dict[str, Any]]:
  """Resolves a RealSense serial to its color `/dev/video*` node and EEPROM `(K, D)`."""
  enum_txt = _run_rs_enumerate(calibration=False)
  cur_sn, usb_port = None, None
  found_sns: list[str] = []
  for line in enum_txt.splitlines():
    m = re.search(r"Serial Number\s*:\s*(\S+)", line)
    if m and "Asic" not in line:
      cur_sn = m.group(1).strip()
      if cur_sn not in found_sns:
        found_sns.append(cur_sn)
    elif cur_sn == serial and "Physical Port" in line:
      raw_port = line.split(":", 1)[1].strip()
      if "/" in raw_port:
        m_port = re.search(r"/([^/:]+):\d+\.\d+(?:/|$)", raw_port)
        usb_port = m_port.group(1) if m_port else None
      else:
        usb_port = raw_port.rsplit("-", 1)[0]
      break
  if not usb_port:
    avail = ", ".join(found_sns) if found_sns else "none"
    raise RuntimeError(
        f"RealSense serial {serial!r} not found by `rs-enumerate-devices`"
        f" (available: {avail}; run `rs-enumerate-devices -s`, not"
        " `/dev/v4l/by-id/`)."
    )
  cal_txt = _run_rs_enumerate(calibration=True)
  intr = parse_rs_enumerate_intrinsics(cal_txt, serial, width, height)
  if intr is None and fallback_640 and (width, height) != (640, 480):
    intr = parse_rs_enumerate_intrinsics(cal_txt, serial, 640, 480)
  if intr is None:
    raise RuntimeError(
        f"No {width}x{height} Color EEPROM intrinsics for RealSense {serial!r}."
    )
  devs = []
  for p in sorted(
      glob.glob("/sys/class/video4linux/video*"),
      key=lambda s: int(s.split("video")[-1]),
  ):
    if not os.path.basename(
        os.path.realpath(os.path.join(p, "device"))
    ).startswith(usb_port + ":"):
      continue
    idx_p = os.path.join(p, "index")
    if os.path.isfile(idx_p):
      idx_txt = pathlib.Path(idx_p).read_text(encoding="utf-8").strip()
      if idx_txt.isdigit() and int(idx_txt) % 2 == 1:
        continue
    devs.append("/dev/" + os.path.basename(p))
  if not devs:
    raise RuntimeError(
        f"No color V4L2 capture node found for RealSense {serial!r}"
        f" ({usb_port})."
    )
  # On RealSense D400/D405 UVC devices, the highest even-index node (idx=4) is Color.
  return devs[-1], intr


def _parse_cam_spec(
    spec_str: str, mount: str, args: argparse.Namespace
) -> cr.CameraStream:
  name, rest = spec_str.split("=", 1)
  parts = (
      rest.split(":", 1)
      if not rest.startswith(("rs://", "rs-v4l2://"))
      else [rest]
  )
  src_raw = parts[0]
  timeout_s = float(getattr(args, "cam_timeout_s", cr.DEFAULT_CAM_TIMEOUT_S))
  w_world = getattr(args, "world_cam_width", None)
  h_world = getattr(args, "world_cam_height", None)
  if mount == "world":
    if w_world is not None or h_world is not None:
      req_w, req_h = w_world, h_world
    elif (
        not hasattr(args, "world_cam_width")
        or getattr(args, "cmd", None) == "wave-calibrate"
    ):
      req_w, req_h = getattr(args, "cam_width", None), getattr(
          args, "cam_height", None
      )
    else:
      req_w, req_h = None, None
  else:
    req_w, req_h = getattr(args, "cam_width", None), getattr(
        args, "cam_height", None
    )
  if src_raw.startswith("rs-v4l2://"):
    auto_res = req_w is None and req_h is None
    w = int(req_w) if req_w is not None else DEFAULT_RS_V4L2_WIDTH
    h = int(req_h) if req_h is not None else DEFAULT_RS_V4L2_HEIGHT
    dev, intr = resolve_realsense_v4l2(
        src_raw[10:], w, h, fallback_640=auto_res
    )
    return cr.V4L2CameraStream(
        name,
        dev,
        mount=mount,
        width=int(intr["width"]),
        height=int(intr["height"]),
        fps=args.cam_fps,
        intrinsics=intr,
        fourcc=None,
        timeout_s=timeout_s,
    )
  def_w, def_h = (1280, 720) if mount == "world" else (640, 480)
  w = int(req_w) if req_w is not None else def_w
  h = int(req_h) if req_h is not None else def_h
  if src_raw.startswith("rs://"):
    return cr.RealSenseCameraStream(
        name,
        serial=src_raw[5:] or None,
        mount=mount,
        width=w,
        height=h,
        fps=args.cam_fps,
        timeout_s=timeout_s,
    )
  intr = clib.read_json_safe(parts[1]) if len(parts) == 2 and parts[1] else None
  src: int | str = int(src_raw) if src_raw.isdigit() else src_raw
  return cr.V4L2CameraStream(
      name,
      src,
      mount=mount,
      width=w,
      height=h,
      fps=args.cam_fps,
      intrinsics=intr,
      timeout_s=timeout_s,
  )


def main(argv: Sequence[str] | None = None) -> int:
  parser = argparse.ArgumentParser(
      description="Trossen WidowX AI ChArUco calibration runner."
  )
  sub = parser.add_subparsers(dest="cmd", required=True)

  def _add_flags(
      p: argparse.ArgumentParser, *, default_base_type: str | None = "fixed"
  ) -> None:
    p.add_argument("--arm-ip", default="192.168.1.2")
    p.add_argument("--model-name", default="wxai_v0")
    p.add_argument("--end-effector", default="wxai_v0_follower")
    p.add_argument("--xml-path", default=None)
    p.add_argument("--session-dir", default="charuco_session")
    p.add_argument("--wrist-cam", required=True)
    p.add_argument("--world-cam", action="append", default=[])
    p.add_argument(
        "--base-type", choices=("fixed", "floating"), default=default_base_type
    )
    clib.add_board_args(p)
    cr.add_camera_args(
        p,
        default_width=None,
        default_height=None,
        default_world_width=None,
        default_world_height=None,
    )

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

  p_b = sub.add_parser("bimanual-solve")
  p_b.add_argument("--left-session", required=True)
  p_b.add_argument("--right-session", required=True)
  p_b.add_argument("--output", default=None)
  p_b.add_argument("--robot-cal", default=None)

  args = parser.parse_args(argv)
  if args.cmd == "bimanual-solve":
    l_res = clib.read_json_safe(
        pathlib.Path(args.left_session) / "calibration_result.json"
    )
    r_res = clib.read_json_safe(
        pathlib.Path(args.right_session) / "calibration_result.json"
    )
    t_lb = np.asarray(l_res["eye_in_hand"]["T_base_board"], dtype=np.float64)
    t_rb = np.asarray(r_res["eye_in_hand"]["T_base_board"], dtype=np.float64)
    t_lr = clib.solve_bimanual_base_transform(t_lb, t_rb)
    bi = {
        "T_left_base_right_base": t_lr,
        "baseline_m": float(np.linalg.norm(t_lr[:3, 3])),
    }
    if args.output:
      clib.atomic_write_json(args.output, bi)
    if args.robot_cal:
      clib.merge_robot_calibration(args.robot_cal, {"bimanual": bi})
    print(
        json.dumps(
            {
                "baseline_m": bi["baseline_m"],
                "T_left_base_right_base": t_lr.tolist(),
            },
            indent=2,
        )
    )
    return 0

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

  kin = TrossenKinematicsBackend(xml_path=args.xml_path)
  wrist_cam = _parse_cam_spec(args.wrist_cam, "link", args)
  world_cams: list[cr.CameraStream] = []
  for w in args.world_cam:
    try:
      world_cams.append(_parse_cam_spec(w, "world", args))
    except (
        RuntimeError,
        TimeoutError,
        OSError,
        subprocess.SubprocessError,
    ) as exc:
      print(
          f"[warn] Skipping unavailable world camera {w!r}: {exc}", flush=True
      )
  if args.cmd == "discover":
    out = cr.run_discover(
        [wrist_cam, *world_cams],
        kin,
        spec,
        args.session_dir,
        TROSSEN_SLEEP_POSE,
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
    arm = TrossenArmBackend(
        arm_ip=args.arm_ip,
        model_name=args.model_name,
        end_effector=args.end_effector,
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
