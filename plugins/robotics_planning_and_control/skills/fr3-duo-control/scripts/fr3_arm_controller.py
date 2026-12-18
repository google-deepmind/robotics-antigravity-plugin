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

"""1 kHz FR3 FCI arm controller, Desk/FK readiness audit, and worker IPC."""

from __future__ import annotations

import collections
from collections.abc import Mapping, Sequence
import contextlib
import dataclasses
import gc
import importlib
import math
import multiprocessing as mp
import socket
import threading
from typing import Any

import fr3_config
import fr3_model
import fr3_safety
import mujoco
import numpy as np

__all__ = [
    "ArmProbeResult",
    "ArmWorkerProcess",
    "DeskAuditResult",
    "ErrorRecoveryResult",
    "audit_arm_desk_config",
    "compute_ext_wrench_base_6d",
    "compute_fk_pos_error_m",
    "compute_link0_in_base_transform_for_model",
    "disconnect_pylibfranka_robot",
    "is_idle_robot_mode",
    "probe_arm_readonly",
    "read_pylibfranka_state",
    "recover_pylibfranka_errors",
    "tcp_port_reachable",
]

_DESK_EXPECTED_MASS_RANGE_KG = (0.70, 2.50)
_DESK_GRAVITY_TOL_DEG = 8.0
_DESK_FORCE_TOL_N = 6.5
_DESK_TAU_TOL_NM = 4.5
_FK_POS_ERROR_TOL_M = 0.005
_IDLE_ROBOT_MODES = frozenset({"idle", "kidle"})
_REFLEX_ROBOT_MODES = frozenset({"reflex", "kreflex"})
_EYE4_COL_MAJOR = (
    1.0, 0.0, 0.0, 0.0,
    0.0, 1.0, 0.0, 0.0,
    0.0, 0.0, 1.0, 0.0,
    0.0, 0.0, 0.0, 1.0,
)
_FLANGE_TO_PINCH_HOMOG = np.array(
    (*fr3_model.FLANGE_TO_PINCH_POS_M, 1.0), dtype=np.float64
)


@dataclasses.dataclass(frozen=True)
class ErrorRecoveryResult:
  """Outcome of checking/clearing FCI `current_errors` or reflex mode."""

  had_errors: bool = False
  errors_before: tuple[str, ...] = ()
  recovered: bool = True
  errors_after: tuple[str, ...] = ()
  error: str | None = None


@dataclasses.dataclass(frozen=True)
class DeskAuditResult:
  """Consolidated Franka Desk, wrench, FK, and FCI error audit for one arm."""

  ok: bool
  robot_mode: str = ""
  m_ee_kg: float | None = None
  m_total_kg: float | None = None
  f_x_cee_m: list[float] | None = None
  i_ee_trace_kgm2: float | None = None
  o_ddp_o: list[float] | None = None
  expected_o_ddp_o: list[float] = dataclasses.field(default_factory=list)
  expected_mount_tilt_deg: float = 0.0
  gravity_angle_err_deg: float | None = None
  fci_ext_force_norm_n: float | None = None
  fci_tau_ext_norm_nm: float | None = None
  fk_pos_error_m: float = 0.0
  current_errors: list[str] = dataclasses.field(default_factory=list)
  warnings: list[str] = dataclasses.field(default_factory=list)
  advisories: list[str] = dataclasses.field(default_factory=list)


@dataclasses.dataclass(frozen=True)
class ArmProbeResult:
  """Read-only FCI probe outcome (falls back to rest-pose FK if offline)."""

  connected: bool
  q_rad: list[float]
  tcp_pos_base_m: list[float]
  fk_pos_error_m: float | None = None
  free_air_force_norm_n: float | None = None
  current_errors: list[str] = dataclasses.field(default_factory=list)
  desk_audit: DeskAuditResult | None = None
  warnings: list[str] = dataclasses.field(default_factory=list)
  advisories: list[str] = dataclasses.field(default_factory=list)
  connection_error: str | None = None


def _safe_close(obj: Any) -> None:
  fn = getattr(obj, "close", None)
  if callable(fn):
    with contextlib.suppress(Exception):
      fn()


def is_idle_robot_mode(robot_mode: Any) -> bool:
  """Returns True iff `robot_mode` represents FCI `Idle` / `kIdle`."""
  return str(robot_mode or "").strip().lower() in _IDLE_ROBOT_MODES


def _require_pylibfranka() -> Any:
  return importlib.import_module("pylibfranka")


def _open_pylibfranka_robot(ip: str, realtime_cfg_name: str = "kIgnore") -> Any:
  pylibfranka = _require_pylibfranka()
  rt_enum = getattr(pylibfranka, "RealtimeConfig", None)
  if rt_enum is not None and hasattr(rt_enum, realtime_cfg_name):
    return pylibfranka.Robot(ip, getattr(rt_enum, realtime_cfg_name))
  return pylibfranka.Robot(ip)


def tcp_port_reachable(
    ip: str, port: int = 1337, timeout_s: float = 0.25
) -> bool:
  """Returns True if `ip:port` accepts a TCP connection within `timeout_s`."""
  try:
    with socket.create_connection((ip, int(port)), timeout=float(timeout_s)):
      return True
  except OSError:
    return False


def disconnect_pylibfranka_robot(robot: Any) -> None:
  """Fault-isolated teardown calling `stop`/`close`/`disconnect` if present."""
  if robot is None:
    return
  for method in ("stop", "close", "disconnect"):
    fn = getattr(robot, method, None)
    if callable(fn):
      with contextlib.suppress(Exception):
        fn()


def _extract_pylibfranka_errors(raw_errors: Any) -> list[str]:
  """Extracts active error names from FCI `RobotState.current_errors`."""
  if not raw_errors:
    return []
  if isinstance(raw_errors, bool):
    return ["unknown_error"]
  if isinstance(raw_errors, str):
    return [raw_errors.strip()] if raw_errors.strip() else []
  if isinstance(raw_errors, Mapping):
    return [
        str(k).strip() for k, v in raw_errors.items() if v and str(k).strip()
    ]
  if isinstance(raw_errors, (Sequence, set)) and not isinstance(
      raw_errors, bytes
  ):
    return [str(x).strip() for x in raw_errors if str(x).strip()]
  return [
      a
      for a in dir(raw_errors)
      if not a.startswith("_")
      and isinstance(v := getattr(raw_errors, a, None), (bool, int))
      and not callable(v)
      and v
  ]


def _state_has_errors(state: Mapping[str, Any]) -> tuple[bool, list[str]]:
  errs = list(state.get("current_errors") or ())
  mode = str(state.get("robot_mode") or "").strip().lower()
  return bool(errs or mode in _REFLEX_ROBOT_MODES), errs


def _opt_floats(
    state: Any, attr: str, limit: int | None = None
) -> list[float] | None:
  val = getattr(state, attr, None)
  if val is None:
    return None
  return [float(x) for x in (list(val)[:limit] if limit is not None else val)]


def read_pylibfranka_state(robot: Any) -> dict[str, Any]:
  """Reads one FCI state packet from a connected `pylibfranka.Robot`."""
  st = robot.read_once()
  q = [float(x) for x in st.q]
  dq = [float(x) for x in getattr(st, "dq", (0.0,) * 7)]
  raw_mode = getattr(st, "robot_mode", None)
  if hasattr(raw_mode, "name"):
    robot_mode = str(raw_mode.name)
  elif raw_mode is not None:
    robot_mode = str(raw_mode).split(".")[-1]
  else:
    robot_mode = ""
  m_ee = getattr(st, "m_ee", None)
  m_load = getattr(st, "m_load", None)
  m_total = getattr(st, "m_total", None)
  m_ee_f = float(m_ee) if m_ee is not None else None
  m_load_f = float(m_load) if m_load is not None else None
  if m_total is not None:
    m_total_f: float | None = float(m_total)
  elif m_ee_f is not None:
    m_total_f = float(m_ee_f + (m_load_f or 0.0))
  else:
    m_total_f = None
  return {
      "q": q,
      "q_d": [float(x) for x in getattr(st, "q_d", q)],
      "dq": dq,
      "dq_d": [float(x) for x in getattr(st, "dq_d", dq)],
      "ddq_d": [float(x) for x in getattr(st, "ddq_d", (0.0,) * 7)],
      "tau_j": [float(x) for x in getattr(st, "tau_J", (0.0,) * 7)],
      "o_t_ee": [float(x) for x in getattr(st, "O_T_EE", _EYE4_COL_MAJOR)],
      "robot_mode": robot_mode,
      "current_errors": _extract_pylibfranka_errors(
          getattr(st, "current_errors", None)
      ),
      "m_ee": m_ee_f,
      "m_load": m_load_f,
      "m_total": m_total_f,
      "f_x_cee": _opt_floats(st, "F_x_Cee"),
      "i_ee": _opt_floats(st, "I_ee"),
      "f_t_ee": _opt_floats(st, "F_T_EE"),
      "o_ddp_o": _opt_floats(st, "O_ddP_O", limit=3),
      "o_f_ext_hat_k": _opt_floats(st, "O_F_ext_hat_K"),
      "tau_ext_hat_filtered": _opt_floats(st, "tau_ext_hat_filtered"),
  }


def recover_pylibfranka_errors(robot: Any) -> ErrorRecoveryResult:
  """Checks FCI `current_errors`/reflex and runs `automatic_error_recovery`."""
  has_err_before, before_errs = _state_has_errors(read_pylibfranka_state(robot))
  if not has_err_before:
    return ErrorRecoveryResult()
  recovery_fn = getattr(robot, "automatic_error_recovery", None)
  if not callable(recovery_fn):
    return ErrorRecoveryResult(
        True,
        tuple(before_errs),
        False,
        tuple(before_errs),
        "robot.automatic_error_recovery() is unavailable",
    )
  err_msg: str | None = None
  try:
    recovery_fn()
  except Exception as exc:  # pylint: disable=broad-exception-caught
    err_msg = str(exc)
  try:
    has_err_after, after_errs = _state_has_errors(read_pylibfranka_state(robot))
  except Exception as exc:  # pylint: disable=broad-exception-caught
    return ErrorRecoveryResult(
        True,
        tuple(before_errs),
        False,
        tuple(before_errs),
        f"{err_msg}; {exc}" if err_msg else str(exc),
    )
  return ErrorRecoveryResult(
      True,
      tuple(before_errs),
      err_msg is None and not has_err_after,
      tuple(after_errs),
      err_msg,
  )


def _audit_desk_gravity(
    arm: fr3_config.ArmSide,
    o_ddp_o: Sequence[float] | None,
    exp_g_arr: np.ndarray,
    tilt_deg: float,
    eff_force_n: float | None,
    tau_norm_nm: float | None,
    warnings: list[str],
    advisories: list[str],
) -> float | None:
  """Checks Desk `O_ddP_O` against tilted mount gravity and wrench health."""
  if o_ddp_o is None or len(o_ddp_o) < 3:
    return None
  v_meas = np.asarray(o_ddp_o[:3], dtype=np.float64)
  n_meas = float(np.linalg.norm(v_meas))
  n_exp = float(np.linalg.norm(exp_g_arr))
  if n_meas <= 1e-3 or n_exp <= 1e-3:
    return None
  cos_a = float(np.dot(v_meas, exp_g_arr) / (n_meas * n_exp))
  err_deg = math.degrees(math.acos(np.clip(cos_a, -1.0, 1.0)))
  if err_deg <= _DESK_GRAVITY_TOL_DEG:
    return err_deg
  z_down_deg = math.degrees(
      math.acos(np.clip(float(-v_meas[2] / n_meas), -1.0, 1.0))
  )
  wrench_ok = (
      eff_force_n is not None
      and eff_force_n <= _DESK_FORCE_TOL_N
      and (tau_norm_nm is None or tau_norm_nm <= _DESK_TAU_TOL_NM)
  )
  meas_r = [round(float(x), 4) for x in v_meas]
  exp_r = [round(float(x), 3) for x in exp_g_arr]
  prefix = (
      f"{arm}: RobotState.O_ddP_O={meas_r} differs by {err_deg:.1f} deg from "
      f"expected tilted mount gravity {exp_r} (tilt={tilt_deg:.1f} deg)"
  )
  if z_down_deg <= 2.0 and wrench_ok:
    advisories.append(
        f"{prefix}, but ||O_F_ext_hat_K[:3]|| = {eff_force_n:.2f} N <= "
        f"{_DESK_FORCE_TOL_N:.2f} N (firmware reports nominal [0, 0, -9.81] "
        "while Desk gravity compensation appears active)."
    )
  else:
    warnings.append(
        f"{prefix}. Verify tilted shoulder mounting angle in Franka Desk "
        "(older libfranka may report static [0, 0, -9.81]; check "
        "fci_ext_force_norm_n)."
    )
  return err_deg


def audit_arm_desk_config(
    arm: fr3_config.ArmSide,
    hw_state: Mapping[str, Any],
    r_base_link0: np.ndarray,
    *,
    fk_pos_error_m: float = 0.0,
    free_air_force_norm_n: float | None = None,
) -> DeskAuditResult:
  """Audits Franka Desk mode, payload, gravity, wrench, FK, and FCI errors."""
  r_mat = np.asarray(r_base_link0, dtype=np.float64)
  exp_g = r_mat.T @ np.array([0.0, 0.0, -9.81], dtype=np.float64)
  tilt_deg = math.degrees(math.acos(np.clip(float(r_mat[2, 2]), -1.0, 1.0)))
  warnings: list[str] = []
  advisories: list[str] = []

  robot_mode = str(hw_state.get("robot_mode") or "").strip()
  if robot_mode and not is_idle_robot_mode(robot_mode):
    warnings.append(
        f"{arm}: FCI RobotState.robot_mode is {robot_mode!r} (expected "
        "'Idle'/'kIdle' with joints unlocked and E-stop released)."
    )
  m_ee, m_total = hw_state.get("m_ee"), hw_state.get("m_total")
  lo, hi = _DESK_EXPECTED_MASS_RANGE_KG
  if m_total is not None and not lo <= float(m_total) <= hi:
    warnings.append(
        f"{arm}: Franka Desk m_total={float(m_total):.3f} kg outside expected "
        f"[{lo:.2f}, {hi:.2f}] kg for Robotiq 2F-85 + coupling + wrist camera."
    )
  f_x_cee = hw_state.get("f_x_cee")
  if f_x_cee is not None and float(np.linalg.norm(f_x_cee)) < 0.005:
    warnings.append(
        f"{arm}: Franka Desk F_x_Cee={list(f_x_cee)} m is near zero "
        "(configure Robotiq + wrist camera CoM in Desk)."
    )
  i_ee = hw_state.get("i_ee")
  i_trace: float | None = None
  if i_ee is not None and len(i_ee) == 9:
    i_trace = float(abs(i_ee[0]) + abs(i_ee[4]) + abs(i_ee[8]))
    if i_trace <= 1e-5:
      warnings.append(
          f"{arm}: Franka Desk rotational inertia I_ee trace is ~0 kg*m^2."
      )
  o_f_ext = hw_state.get("o_f_ext_hat_k")
  fci_f = (
      float(np.linalg.norm(np.asarray(o_f_ext[:3], dtype=np.float64)))
      if o_f_ext is not None and len(o_f_ext) >= 3
      else None
  )
  eff_f: float | None
  if fci_f is None:
    eff_f = free_air_force_norm_n
  elif free_air_force_norm_n is not None:
    eff_f = max(fci_f, float(free_air_force_norm_n))
  else:
    eff_f = fci_f
  if eff_f is not None and eff_f > _DESK_FORCE_TOL_N:
    warnings.append(
        f"{arm}: external force residual ||O_F_ext_hat_K[:3]|| = {eff_f:.2f} N "
        f"exceeds tolerance {_DESK_FORCE_TOL_N:.2f} N."
    )
  raw_tau = hw_state.get("tau_ext_hat_filtered")
  tau_nm: float | None = None
  if raw_tau is not None and len(raw_tau) >= 7:
    tau_nm = float(np.linalg.norm(np.asarray(raw_tau, dtype=np.float64)))
    if tau_nm > _DESK_TAU_TOL_NM:
      warnings.append(
          f"{arm}: external torque residual ||tau_ext_hat_filtered|| = "
          f"{tau_nm:.2f} Nm exceeds tolerance {_DESK_TAU_TOL_NM:.2f} Nm."
      )
  o_ddp_o = hw_state.get("o_ddp_o")
  grav_err = _audit_desk_gravity(
      arm, o_ddp_o, exp_g, tilt_deg, eff_f, tau_nm, warnings, advisories
  )
  fk_err = float(fk_pos_error_m)
  if fk_err > _FK_POS_ERROR_TOL_M:
    warnings.append(
        f"{arm}: O_T_EE vs MJCF FK discrepancy {fk_err * 1000.0:.2f} mm > "
        "5.0 mm."
    )
  cur_errs = [str(e) for e in (hw_state.get("current_errors") or ())]
  if cur_errs:
    warnings.append(f"{arm}: active FCI current_errors: {', '.join(cur_errs)}.")
  return DeskAuditResult(
      ok=not warnings,
      robot_mode=robot_mode,
      m_ee_kg=float(m_ee) if m_ee is not None else None,
      m_total_kg=float(m_total) if m_total is not None else None,
      f_x_cee_m=[float(x) for x in f_x_cee] if f_x_cee is not None else None,
      i_ee_trace_kgm2=round(i_trace, 6) if i_trace is not None else None,
      o_ddp_o=(
          [round(float(x), 4) for x in o_ddp_o[:3]]
          if o_ddp_o is not None
          else None
      ),
      expected_o_ddp_o=[round(float(x), 4) for x in exp_g],
      expected_mount_tilt_deg=round(tilt_deg, 2),
      gravity_angle_err_deg=(
          round(grav_err, 2) if grav_err is not None else None
      ),
      fci_ext_force_norm_n=round(eff_f, 3) if eff_f is not None else None,
      fci_tau_ext_norm_nm=round(tau_nm, 3) if tau_nm is not None else None,
      fk_pos_error_m=round(fk_err, 6),
      current_errors=cur_errs,
      warnings=warnings,
      advisories=advisories,
  )


def compute_link0_in_base_transform_for_model(
    mj_model: Any, side: fr3_config.ArmSide, mj_data: Any = None
) -> np.ndarray:
  """Computes `T_base_link0` 4x4 transform for `side` from an MjModel."""
  data = mj_data if mj_data is not None else mujoco.MjData(mj_model)
  if mj_data is None:
    data.qpos[:] = mj_model.qpos0
    mujoco.mj_forward(mj_model, data)
  body_id = int(
      mujoco.mj_name2id(mj_model, mujoco.mjtObj.mjOBJ_BODY, f"{side}/fr3_link0")
  )
  t_bl = np.eye(4, dtype=np.float64)
  if body_id >= 0:
    t_bl[:3, :3] = np.asarray(data.xmat[body_id], dtype=np.float64).reshape(
        3, 3
    )
    t_bl[:3, 3] = np.asarray(data.xpos[body_id], dtype=np.float64)
  return t_bl


def compute_fk_pos_error_m(
    tcp_pos_base: np.ndarray,
    t_base_link0: np.ndarray,
    o_t_ee_4x4: np.ndarray,
    raw_f_t_ee: Sequence[float] | None = None,
) -> float:
  """Returns min Euclidean discrepancy (m) between MuJoCo FK and FCI O_T_EE."""
  base_ee = t_base_link0 @ o_t_ee_4x4
  errs = [
      float(np.linalg.norm(tcp_pos_base - base_ee[:3, 3])),
      float(
          np.linalg.norm(tcp_pos_base - (base_ee @ _FLANGE_TO_PINCH_HOMOG)[:3])
      ),
  ]
  if raw_f_t_ee is not None and len(raw_f_t_ee) == 16:
    with contextlib.suppress(np.linalg.LinAlgError):
      o_t_f = o_t_ee_4x4 @ np.linalg.inv(fr3_safety.unpack_o_t_ee(raw_f_t_ee))
      p_flange = (t_base_link0 @ o_t_f @ _FLANGE_TO_PINCH_HOMOG)[:3]
      errs.append(float(np.linalg.norm(tcp_pos_base - p_flange)))
  return min(errs)


def compute_ext_wrench_base_6d(
    hw: Mapping[str, Any] | None,
    mj_model: Any,
    side: fr3_config.ArmSide,
    q_rad: np.ndarray,
    tau_j: np.ndarray,
    r_base_link0: np.ndarray,
) -> np.ndarray:
  """Resolves 6-D external wrench in Duo `base` frame with SVD fallback."""
  raw_f = hw.get("o_f_ext_hat_k") if hw is not None else None
  raw_tau = hw.get("tau_ext_hat_filtered") if hw is not None else None
  tau_ext: np.ndarray | None = None
  if raw_tau is not None and len(raw_tau) >= 7:
    cand_t = np.asarray(raw_tau[:7], dtype=np.float64)
    if np.all(np.isfinite(cand_t)):
      tau_ext = cand_t
  if raw_f is not None and len(raw_f) >= 6:
    w_o = -np.asarray(raw_f[:6], dtype=np.float64)
    if np.all(np.isfinite(w_o)):
      clamped = (
          float(np.linalg.norm(w_o)) <= 1e-6
          and tau_ext is not None
          and float(np.linalg.norm(tau_ext)) > 1e-6
      )
      if not clamped:
        return np.concatenate(
            [r_base_link0 @ w_o[:3], r_base_link0 @ w_o[3:6]]
        ).astype(np.float64)
  return fr3_model.estimate_external_wrench_base(
      mj_model,
      side,
      q_rad,
      tau_j,
      tau_ext_override=(-tau_ext if tau_ext is not None else None),
  )


def probe_arm_readonly(
    side: fr3_config.ArmSide,
    ip: str,
    mj_model: Any | None = None,
    *,
    rest_pose_rad: Sequence[float] | None = None,
    realtime_cfg_name: str = "kIgnore",
    timeout_s: float = 0.25,
    tcp_reachable: bool | None = None,
) -> ArmProbeResult:
  """Probes one FR3 arm read-only via pylibfranka, falling back to rest FK."""
  q_fb = np.asarray(
      rest_pose_rad
      if rest_pose_rad is not None
      else fr3_model.DEFAULT_REST_POSE_RAD[side],
      dtype=np.float64,
  )

  def _offline(err: str) -> ArmProbeResult:
    tcp: list[float] = []
    if mj_model is not None:
      pos, _ = fr3_model.compute_arm_fk(mj_model, side, q_fb)
      tcp = [round(float(x), 5) for x in pos]
    return ArmProbeResult(
        False,
        [round(float(x), 6) for x in q_fb],
        tcp,
        warnings=[err],
        connection_error=err,
    )

  if not str(ip or "").strip():
    return _offline(f"FR3 {side} arm: no IP configured.")
  reachable = (
      tcp_port_reachable(ip, timeout_s=timeout_s)
      if tcp_reachable is None
      else bool(tcp_reachable)
  )
  if not reachable:
    return _offline(f"FR3 {side} arm ({ip}): TCP port 1337 unreachable.")

  robot: Any = None
  try:
    robot = _open_pylibfranka_robot(ip, realtime_cfg_name)
    hw = read_pylibfranka_state(robot)
    q_rad = np.asarray(hw["q"], dtype=np.float64)
    if mj_model is None:
      return ArmProbeResult(
          True,
          [round(float(x), 6) for x in q_rad],
          [],
          current_errors=list(hw.get("current_errors") or ()),
      )
    t_bl = compute_link0_in_base_transform_for_model(mj_model, side)
    r_bl = t_bl[:3, :3]
    tcp_pos, _ = fr3_model.compute_arm_fk(mj_model, side, q_rad)
    fk_err = compute_fk_pos_error_m(
        tcp_pos, t_bl, fr3_safety.unpack_o_t_ee(hw["o_t_ee"]), hw.get("f_t_ee")
    )
    tau_j = np.asarray(hw["tau_j"], dtype=np.float64)
    wrench = compute_ext_wrench_base_6d(hw, mj_model, side, q_rad, tau_j, r_bl)
    f_norm = float(np.linalg.norm(wrench[:3]))
    audit = audit_arm_desk_config(
        side, hw, r_bl, fk_pos_error_m=fk_err, free_air_force_norm_n=f_norm
    )
    return ArmProbeResult(
        connected=True,
        q_rad=[round(float(x), 6) for x in q_rad],
        tcp_pos_base_m=[round(float(x), 5) for x in tcp_pos],
        fk_pos_error_m=round(fk_err, 6),
        free_air_force_norm_n=round(f_norm, 3),
        current_errors=list(audit.current_errors),
        desk_audit=audit,
        warnings=list(audit.warnings),
        advisories=list(audit.advisories),
    )
  except Exception as exc:  # pylint: disable=broad-exception-caught
    return _offline(str(exc))
  finally:
    disconnect_pylibfranka_robot(robot)


def _read_ctrl_state(
    st: Any, fb_q: np.ndarray, fb_dq: np.ndarray, fb_ddq: np.ndarray
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
  return (
      np.asarray(getattr(st, "q_d", fb_q), dtype=np.float64),
      np.asarray(getattr(st, "dq_d", fb_dq), dtype=np.float64),
      np.asarray(getattr(st, "ddq_d", fb_ddq), dtype=np.float64),
  )


def _handle_worker_abort(
    ctrl: Any,
    pylibfranka: Any,
    ref_q: np.ndarray,
    ref_dq: np.ndarray,
    ref_ddq: np.ndarray,
    *,
    stop_steps: int = 250,
    settle_steps: int = 250,
) -> np.ndarray:
  """Executes Hermite deceleration (`stop_steps` ms) and settles to zero."""
  n_stop, n_settle = max(1, int(stop_steps)), max(1, int(settle_steps))
  herm_q, dq0 = ref_q.copy(), ref_dq.copy()
  cur_q, cur_dq, cur_ddq = ref_q.copy(), ref_dq.copy(), ref_ddq.copy()
  for s_idx in range(1, n_stop + 1):
    if s_idx > 1:
      st, _ = ctrl.readOnce()
      cur_q, cur_dq, cur_ddq = _read_ctrl_state(st, cur_q, cur_dq, cur_ddq)
    herm_q, herm_dq = fr3_safety.compute_abort_deceleration_step(
        herm_q, dq0, s_idx, stop_steps=n_stop, dt_s=0.001
    )
    cur_q, cur_dq, cur_ddq = fr3_safety.limit_rate_joint_positions(
        herm_q, cur_q, cur_dq, cur_ddq, dq_ff=herm_dq, dt_s=0.001
    )
    ctrl.writeOnce(pylibfranka.JointPositions(cur_q.tolist()))

  q_hold = cur_q.copy()
  zeros7 = np.zeros(7, dtype=np.float64)
  for s_idx in range(n_settle):
    st, _ = ctrl.readOnce()
    cur_q, cur_dq, cur_ddq = _read_ctrl_state(st, cur_q, cur_dq, cur_ddq)
    if (
        float(np.max(np.abs(cur_dq))) <= 3e-3
        and float(np.max(np.abs(cur_ddq))) <= 0.5
    ):
      jp = pylibfranka.JointPositions(cur_q.tolist())
      jp.motion_finished = True
      ctrl.writeOnce(jp)
      break
    cur_q, cur_dq, cur_ddq = fr3_safety.limit_rate_joint_positions(
        q_hold, cur_q, cur_dq, cur_ddq, dq_ff=zeros7, dt_s=0.001
    )
    jp = pylibfranka.JointPositions(cur_q.tolist())
    if s_idx == n_settle - 1:
      jp.motion_finished = True
    ctrl.writeOnce(jp)
  return cur_q


@dataclasses.dataclass
class _ContactGuardTracker:
  """1 kHz contact-guard state machine with singularity SVD fallback."""

  r_bl: np.ndarray
  u_dir: np.ndarray
  use_tare: bool
  abs_limit_n: float
  contact_thresh_n: float
  blank_ticks: int
  debounce_ticks: int
  abs_debounce_ticks: int
  stop_steps: int
  j_pinv_knots: np.ndarray | None
  f0_base: np.ndarray | None = None
  f0_svd_base: np.ndarray | None = None
  tau0_ext: np.ndarray | None = None
  last_delta_vec: np.ndarray = dataclasses.field(
      default_factory=lambda: np.zeros(3, dtype=np.float64)
  )
  singularity_ticks: int = 0
  max_abs_n: float = 0.0
  max_delta_n: float = 0.0
  max_opp_n: float = 0.0
  last_abs_n: float = 0.0
  last_delta_n: float = 0.0
  abs_hits: int = 0
  tared_hits: int = 0

  @classmethod
  def from_mapping(cls, cfg: Mapping[str, Any]) -> _ContactGuardTracker:
    """Constructs a tracker from the worker IPC `contact_guard` dict."""
    abs_lim = float(cfg["max_tau_ext_n"])
    raw_pinv = cfg.get("j_pinv_force_knots")
    knots = (
        np.asarray(raw_pinv, dtype=np.float64).reshape(-1, 3, 7)
        if raw_pinv is not None and len(raw_pinv) > 0
        else None
    )
    return cls(
        r_bl=np.asarray(cfg["r_base_link0"], dtype=np.float64).reshape(3, 3),
        u_dir=np.asarray(cfg["unit_dir"], dtype=np.float64).reshape(3),
        use_tare=bool(cfg.get("tare", True)),
        abs_limit_n=abs_lim,
        contact_thresh_n=float(cfg.get("contact_force_n", abs_lim)),
        blank_ticks=max(0, int(cfg.get("startup_blank_ticks", 30))),
        debounce_ticks=max(1, int(cfg.get("debounce_ticks", 6))),
        abs_debounce_ticks=max(1, int(cfg.get("abs_debounce_ticks", 3))),
        stop_steps=max(20, int(cfg.get("stop_steps", 80))),
        j_pinv_knots=knots,
    )

  def step(
      self, state: Any, *, tick_num: int, idx: int, n_total: int
  ) -> str | None:
    """Updates force guard on one 1 kHz tick; returns trigger source or None."""
    raw_f = getattr(state, "O_F_ext_hat_K", None)
    raw_tau = getattr(state, "tau_ext_hat_filtered", None)
    tau_ext: np.ndarray | None = None
    if raw_tau is not None and len(raw_tau) >= 7:
      cand_t = np.asarray(raw_tau[:7], dtype=np.float64)
      if np.all(np.isfinite(cand_t)):
        tau_ext = cand_t
        if self.tau0_ext is None:
          self.tau0_ext = tau_ext.copy()

    f_fci: np.ndarray | None = None
    if raw_f is not None and len(raw_f) >= 3:
      cand_f = np.asarray(raw_f[:3], dtype=np.float64)
      if np.all(np.isfinite(cand_f)):
        f_fci = -(self.r_bl @ cand_f)

    clamped = f_fci is None or (
        float(np.linalg.norm(f_fci)) <= 1e-6
        and tau_ext is not None
        and float(np.linalg.norm(tau_ext)) > 1e-6
    )
    f_base: np.ndarray | None = None
    delta_f: np.ndarray | None = None
    if clamped and self.j_pinv_knots is not None and tau_ext is not None:
      self.singularity_ticks += 1
      n_k = int(self.j_pinv_knots.shape[0])
      p_mat = self.j_pinv_knots[min(n_k - 1, (idx * n_k) // max(1, n_total))]
      f_base = -(p_mat @ tau_ext)
      if self.f0_svd_base is None:
        self.f0_svd_base = f_base.copy()
      delta_f = -(p_mat @ (tau_ext - self.tau0_ext))
    elif f_fci is not None:
      f_base = f_fci
      if self.f0_base is None:
        self.f0_base = f_base - self.last_delta_vec
      delta_f = f_base - self.f0_base

    if f_base is None or delta_f is None:
      return None
    self.last_delta_vec = delta_f.copy()
    f_abs = float(np.linalg.norm(f_base))
    f_opp = float(-np.dot(delta_f, self.u_dir))
    f_delta = float(np.linalg.norm(delta_f))
    self.last_abs_n, self.last_delta_n = f_abs, f_delta
    self.max_abs_n = max(self.max_abs_n, f_abs)
    self.max_delta_n = max(self.max_delta_n, f_delta)
    self.max_opp_n = max(self.max_opp_n, f_opp)

    eff_abs = (
        self.abs_limit_n
        if self.use_tare
        else min(self.abs_limit_n, self.contact_thresh_n)
    )
    self.abs_hits = self.abs_hits + 1 if f_abs >= eff_abs else 0
    if self.use_tare and tick_num > self.blank_ticks:
      hit = (
          f_opp >= self.contact_thresh_n
          or f_delta >= 1.5 * self.contact_thresh_n
      )
      self.tared_hits = self.tared_hits + 1 if hit else 0
    req_abs = self.abs_debounce_ticks if self.use_tare else self.debounce_ticks
    if self.abs_hits >= req_abs:
      return "abs_limit"
    if self.use_tare and self.tared_hits >= self.debounce_ticks:
      if f_opp >= self.contact_thresh_n:
        return "tared_opposing"
      return "tared_delta"
    return None

  def telemetry(
      self, *, detected: bool, stop_idx: int | None, trigger: str
  ) -> dict[str, Any]:
    """Returns worker reply telemetry dict for contact-guarded motions."""
    f0 = self.f0_base if self.f0_base is not None else self.f0_svd_base
    return {
        "contact_detected": detected,
        "stop_index": stop_idx,
        "final_force_n": self.last_abs_n,
        "max_force_n": self.max_abs_n,
        "final_delta_force_n": self.last_delta_n,
        "max_delta_force_n": self.max_delta_n,
        "max_opposing_force_n": self.max_opp_n,
        "baseline_force_base_n": (
            f0.tolist() if f0 is not None else [0.0, 0.0, 0.0]
        ),
        "singularity_fallback_ticks": self.singularity_ticks,
        "trigger_source": trigger,
    }


def _run_worker_trajectory(
    robot: Any,
    pylibfranka: Any,
    traj_raw: np.ndarray,
    abort_event: Any,
    *,
    contact_guard: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
  """Streams one `(N, 7)` spline over 1 kHz FCI with abort & contact guard."""
  travelled: list[list[float]] = []
  aborted, contact_detected = False, False
  contact_stop_idx: int | None = None
  trigger_source = ""
  tick_trace: collections.deque[str] = collections.deque(maxlen=8)
  guard = (
      _ContactGuardTracker.from_mapping(contact_guard)
      if contact_guard is not None
      else None
  )

  gc.disable()
  try:
    coll_fn = getattr(robot, "set_collision_behavior", None)
    if callable(coll_fn):
      coll_fn([20.0] * 7, [20.0] * 7, [20.0] * 6, [20.0] * 6)
    ctrl = robot.start_joint_position_control(
        pylibfranka.ControllerMode.JointImpedance
    )
    n_total = int(traj_raw.shape[0])
    traj_exec = traj_raw
    elapsed_s, is_first, tick_num = 0.0, True, 0
    prev_q = traj_raw[0].copy()
    prev_dq = np.zeros(7, dtype=np.float64)
    prev_ddq = np.zeros(7, dtype=np.float64)
    zeros7 = np.zeros(7, dtype=np.float64)

    while True:
      state, duration = ctrl.readOnce()
      tick_num += 1
      if hasattr(duration, "to_sec"):
        dur_ms = float(duration.to_sec()) * 1000.0
      else:
        dur_ms = 1.0
      if is_first:
        q_anc = getattr(state, "q_d", getattr(state, "q", traj_raw[0]))
        traj_exec = fr3_safety.blend_start_pose_offset(traj_raw, q_anc)
        prev_q = np.asarray(q_anc, dtype=np.float64).copy()
        prev_dq = np.asarray(getattr(state, "dq_d", zeros7), dtype=np.float64)
        prev_ddq = np.asarray(getattr(state, "ddq_d", zeros7), dtype=np.float64)
      elapsed_s, idx = fr3_safety.step_realtime_trajectory_index(
          elapsed_s, is_first_tick=is_first, n_total=n_total, dt_s=0.001
      )
      is_first = False
      if idx % 25 == 0 or idx == n_total - 1:
        travelled.append(fr3_safety.clamp_q_to_padded_limits(prev_q).tolist())
      ref_q, ref_dq, ref_ddq = _read_ctrl_state(
          state, prev_q, prev_dq, prev_ddq
      )

      if abort_event.is_set():
        aborted = True
        prev_q = _handle_worker_abort(ctrl, pylibfranka, ref_q, ref_dq, ref_ddq)
        travelled.append(fr3_safety.clamp_q_to_padded_limits(prev_q).tolist())
        break
      if guard is not None:
        trig = guard.step(state, tick_num=tick_num, idx=idx, n_total=n_total)
        if trig is not None:
          contact_detected, contact_stop_idx, trigger_source = True, idx, trig
          prev_q = _handle_worker_abort(
              ctrl,
              pylibfranka,
              ref_q,
              ref_dq,
              ref_ddq,
              stop_steps=guard.stop_steps,
              settle_steps=100,
          )
          travelled.append(fr3_safety.clamp_q_to_padded_limits(prev_q).tolist())
          break

      dq_ff = (
          (traj_exec[idx] - traj_exec[idx - 1]) / 0.001
          if 0 < idx < n_total - 1
          else zeros7
      )
      cmd_q, prev_dq, prev_ddq = fr3_safety.limit_rate_joint_positions(
          traj_exec[idx], ref_q, ref_dq, ref_ddq, dq_ff=dq_ff, dt_s=0.001
      )
      prev_q = cmd_q
      at_goal = (
          idx >= n_total - 1
          and float(np.max(np.abs(ref_q - traj_exec[-1]))) <= 1e-4
          and float(np.max(np.abs(ref_dq))) <= 3e-3
          and float(np.max(np.abs(prev_dq))) <= 3e-3
          and float(np.max(np.abs(ref_ddq))) <= 0.5
      )
      d_q = float(np.max(np.abs(cmd_q - ref_q)))
      r_dq = float(np.max(np.abs(ref_dq)))
      r_ddq = float(np.max(np.abs(ref_ddq)))
      if at_goal or elapsed_s >= (n_total * 0.001 + 1.0):
        jp = pylibfranka.JointPositions(ref_q.tolist())
        jp.motion_finished = True
        tick_trace.append(
            f"t={tick_num} idx={idx}/{n_total} dur={dur_ms:.2f}ms FIN "
            f"d_q={d_q:.2e} ref_dq={r_dq:.2e} ref_ddq={r_ddq:.2e}"
        )
        ctrl.writeOnce(jp)
        break
      tick_trace.append(
          f"t={tick_num} idx={idx}/{n_total} dur={dur_ms:.2f}ms "
          f"d_q={d_q:.2e} ref_dq={r_dq:.2e} "
          f"cmd_dq={float(np.max(np.abs(prev_dq))):.2e} ref_ddq={r_ddq:.2e} "
          f"cmd_ddq={float(np.max(np.abs(prev_ddq))):.2e}"
      )
      ctrl.writeOnce(pylibfranka.JointPositions(cmd_q.tolist()))

    result: dict[str, Any] = {
        "ok": True,
        "aborted": aborted,
        "travelled": travelled,
        "state": read_pylibfranka_state(robot),
    }
    if guard is not None:
      result.update(
          guard.telemetry(
              detected=contact_detected,
              stop_idx=contact_stop_idx,
              trigger=trigger_source,
          )
      )
    return result
  except Exception as exc:  # pylint: disable=broad-exception-caught
    tail = " | ".join(tick_trace)
    return {
        "ok": False,
        "error": f"{exc} [trace: {tail}]" if tail else str(exc),
        "travelled": travelled,
    }
  finally:
    gc.enable()
    gc.collect()


def _arm_worker_loop(
    ip: str, realtime_cfg_name: str, cmd_conn: Any, abort_event: Any
) -> None:
  """Dedicated 1 kHz `pylibfranka` child process avoiding GIL contention."""
  robot: Any = None
  try:
    pylibfranka = _require_pylibfranka()
    robot = _open_pylibfranka_robot(ip, realtime_cfg_name)
    cmd_conn.send({"ok": True})
  except Exception as exc:  # pylint: disable=broad-exception-caught
    disconnect_pylibfranka_robot(robot)
    cmd_conn.send({"ok": False, "error": str(exc)})
    return
  try:
    while True:
      msg = cmd_conn.recv()
      op = msg.get("op")
      if op == "close":
        disconnect_pylibfranka_robot(robot)
        robot = None
        cmd_conn.send({"ok": True})
        break
      if op in ("read", "recover"):
        try:
          if op == "read":
            cmd_conn.send({"ok": True, "state": read_pylibfranka_state(robot)})
          else:
            cmd_conn.send(
                {"ok": True, "result": recover_pylibfranka_errors(robot)}
            )
        except Exception as exc:  # pylint: disable=broad-exception-caught
          cmd_conn.send({"ok": False, "error": str(exc)})
      elif op == "trajectory":
        cmd_conn.send(
            _run_worker_trajectory(
                robot,
                pylibfranka,
                np.asarray(msg["traj"], dtype=np.float64),
                abort_event,
                contact_guard=msg.get("contact_guard"),
            )
        )
  finally:
    disconnect_pylibfranka_robot(robot)


class ArmWorkerProcess:
  """Parent-side handle to a dedicated 1 kHz per-arm child process."""

  def __init__(
      self, arm: fr3_config.ArmSide, ip: str, realtime_cfg_name: str
  ) -> None:
    """Configures IPC pipe and abort event for one arm worker process."""
    self.arm, self.ip, self.realtime_cfg_name = arm, ip, realtime_cfg_name
    self._ctx = mp.get_context("spawn")
    self._parent_conn: Any = None
    self._proc: Any = None
    self._abort_event = self._ctx.Event()
    self._ipc_lock = threading.Lock()
    self._trajectory_active = False

  def start(self, timeout_s: float = 10.0) -> None:
    """Spawns the 1 kHz child process and waits for FCI connection."""
    parent_conn, child_conn = self._ctx.Pipe()
    self._parent_conn = parent_conn
    self._proc = self._ctx.Process(
        target=_arm_worker_loop,
        args=(self.ip, self.realtime_cfg_name, child_conn, self._abort_event),
        daemon=True,
    )
    self._proc.start()
    if not parent_conn.poll(timeout_s):
      self.stop()
      raise TimeoutError(f"Timed out connecting to FR3 {self.arm} at {self.ip}")
    reply = parent_conn.recv()
    if not reply.get("ok"):
      self.stop()
      raise RuntimeError(
          f"Failed to init FR3 {self.arm} ({self.ip}): {reply.get('error')}"
      )

  def _send_rpc(self, op: str, action: str) -> dict[str, Any]:
    """Sends one serialized IPC request and validates the worker reply."""
    with self._ipc_lock:
      if self._parent_conn is None:
        raise RuntimeError(f"FR3 {self.arm} worker is not connected")
      if self._trajectory_active:
        raise RuntimeError(
            f"FR3 {self.arm} {action} rejected while a trajectory is in flight"
        )
      self._parent_conn.send({"op": op})
      reply = self._parent_conn.recv()
    if not reply.get("ok"):
      raise RuntimeError(
          f"FR3 {self.arm} {action} failed: {reply.get('error')}"
      )
    return reply

  def read_state(self) -> dict[str, Any]:
    """Requests one read-only FCI state snapshot from the worker."""
    return self._send_rpc("read", "state read")["state"]

  def recover_errors(self) -> ErrorRecoveryResult:
    """Checks FCI errors/reflex and runs automatic recovery if needed."""
    return self._send_rpc("recover", "error recovery")["result"]

  def send_trajectory_async(
      self, traj: np.ndarray, *, contact_guard: Mapping[str, Any] | None = None
  ) -> None:
    """Clears the abort flag and sends a 1 kHz joint spline to execute."""
    payload: dict[str, Any] = {"op": "trajectory", "traj": traj}
    if contact_guard is not None:
      payload["contact_guard"] = dict(contact_guard)
    with self._ipc_lock:
      if self._parent_conn is None:
        raise RuntimeError(f"FR3 {self.arm} worker is not connected")
      if self._trajectory_active:
        raise RuntimeError(
            f"FR3 {self.arm} already has a trajectory in flight"
        )
      self._abort_event.clear()
      self._parent_conn.send(payload)
      self._trajectory_active = True

  def signal_abort(self) -> None:
    """Signals the active worker loop to decelerate smoothly and stop."""
    self._abort_event.set()

  def poll_done(self, timeout_s: float = 0.005) -> dict[str, Any] | None:
    """Polls for trajectory completion and returns the worker reply if ready."""
    with self._ipc_lock:
      if self._parent_conn is None:
        raise RuntimeError(f"FR3 {self.arm} worker is not connected")
      try:
        if not self._parent_conn.poll(timeout_s):
          return None
        reply = self._parent_conn.recv()
      except BaseException:
        self._trajectory_active = False
        raise
      self._trajectory_active = False
      return reply

  def stop(self) -> None:
    """Aborts any motion, closes the worker process, and cleans up IPC."""
    self._abort_event.set()
    with self._ipc_lock:
      try:
        if self._proc is not None and self._proc.is_alive():
          with contextlib.suppress(OSError, EOFError):
            if self._parent_conn is not None:
              if self._trajectory_active:
                if self._parent_conn.poll(1.0):
                  self._parent_conn.recv()
                self._trajectory_active = False
              self._parent_conn.send({"op": "close"})
              if self._parent_conn.poll(1.0):
                self._parent_conn.recv()
          self._proc.join(timeout=1.5)
          if self._proc.is_alive():
            self._proc.terminate()
            self._proc.join(timeout=0.5)
      finally:
        self._trajectory_active = False
        _safe_close(self._parent_conn)
        self._parent_conn = None
        _safe_close(self._proc)
        self._proc = None
