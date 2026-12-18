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

"""Trajectory planning, rate limiting, abort watching, and collision checks."""

from __future__ import annotations

from collections.abc import Collection, Mapping, Sequence
import math
import select
import signal
import sys
import threading
from typing import Any

import fr3_config
import fr3_model
import mujoco
import numpy as np
from scipy import interpolate

FR3_HW_MAX_VEL_RAD_S = np.array(
    [2.62, 2.62, 2.62, 2.62, 5.26, 4.18, 5.26], dtype=np.float64
)
# J1-J2 capped at 7.5 rad/s^2 to prevent communication_constraints_violation.
FR3_HW_MAX_ACC_RAD_S2 = np.array(
    [7.5, 7.5, 9.5, 9.5, 9.5, 9.5, 9.5], dtype=np.float64
)
FR3_HW_MAX_JERK_RAD_S3 = np.array(
    [3500.0, 3500.0, 4500.0, 4500.0, 4500.0, 4500.0, 4500.0], dtype=np.float64
)
INITIAL_TABLE_LIFT_TOLERANCE_M = 0.015
# Franka firmware trips self_collision_avoidance_violation around J4 <= -2.90
# rad (especially with high J6); keep >= 0.10 rad margin during normal motion
# while still permitting close front-table top-down grasps (~-2.70 rad).
FR3_ELBOW_SELF_COLLISION_J4_FLOOR_RAD = -2.80
_IK_MARGINS_RAD = np.asarray(fr3_model.FR3_IK_MARGINS_RAD, dtype=np.float64)
_PADDED_Q_MIN = fr3_model.FR3_JOINT_LIMITS_RAD[:, 0] + _IK_MARGINS_RAD
_PADDED_Q_MAX = fr3_model.FR3_JOINT_LIMITS_RAD[:, 1] - _IK_MARGINS_RAD
_QUINTIC_VEL_FACTOR = 1.875 * 1.02
_QUINTIC_ACC_FACTOR = (10.0 / math.sqrt(3.0)) * 1.02
_SPLINE_INTERIOR_KNOT_TOL_RAD = 2e-3


def unpack_o_t_ee(o_t_ee_col_major_16: Sequence[float]) -> np.ndarray:
  """Unpacks Franka's 16-element column-major `O_T_EE` to `(4, 4)`."""
  arr = np.asarray(o_t_ee_col_major_16, dtype=np.float64).reshape(-1)
  if arr.shape != (16,):
    raise ValueError(
        f"Expected 16 elements for column-major O_T_EE, got {arr.shape}"
    )
  return np.ascontiguousarray(arr.reshape((4, 4), order="F"))


def _broadcast_7d_positive(
    val: float | Sequence[float], name: str
) -> np.ndarray:
  """Broadcasts scalar or 7-D sequence to strictly positive finite array."""
  arr = np.asarray(val, dtype=np.float64)
  out = (
      np.full(7, float(arr), dtype=np.float64)
      if arr.ndim == 0
      else arr.reshape(-1)
  )
  if out.shape != (7,):
    raise ValueError(f"{name} must be a scalar or 7-element sequence")
  if np.any(out <= 0.0) or not np.all(np.isfinite(out)):
    raise ValueError(f"{name} values must be finite and strictly positive")
  return out


def validate_joint_waypoints(waypoints_rad: np.ndarray) -> None:
  """Verifies all `(M, 7)` waypoints lie inside padded FR3 joint limits."""
  arr = np.asarray(waypoints_rad, dtype=np.float64)
  if arr.size == 0:
    return
  non_finite = np.argwhere(~np.all(np.isfinite(arr), axis=1))
  if non_finite.size > 0:
    wp_idx = int(non_finite[0, 0])
    raise ValueError(
        f"Non-finite joint angle at waypoint {wp_idx}: {arr[wp_idx]}"
    )
  bad = np.argwhere(
      (arr < _PADDED_Q_MIN - 1e-9) | (arr > _PADDED_Q_MAX + 1e-9)
  )
  if bad.size > 0:
    wp_idx, j_idx = int(bad[0, 0]), int(bad[0, 1])
    raise ValueError(
        f"Waypoint {wp_idx} joint J{j_idx + 1}={arr[wp_idx, j_idx]:.4f} rad "
        f"violates safe FR3 margin bounds [{_PADDED_Q_MIN[j_idx]:.4f}, "
        f"{_PADDED_Q_MAX[j_idx]:.4f}] rad"
    )


def clamp_q_to_padded_limits(
    q_vec: Sequence[float] | np.ndarray,
) -> np.ndarray:
  """Clamps a 7-DOF joint vector into FR3's padded IK margin bounds."""
  arr = np.asarray(q_vec, dtype=np.float64).reshape(7)
  if not np.all(np.isfinite(arr)):
    raise ValueError(f"Joint vector contains non-finite values: {arr.tolist()}")
  return np.clip(arr, _PADDED_Q_MIN, _PADDED_Q_MAX)


def _prepare_trajectory_inputs(
    waypoints_rad: Sequence[Sequence[float]],
    *,
    dt_s: float,
    max_vel_rad_s: float | Sequence[float],
    max_acc_rad_s2: float | Sequence[float],
) -> tuple[float, np.ndarray, np.ndarray, np.ndarray]:
  """Validates `dt_s`, `(M, 7)` waypoints, and velocity/acceleration caps."""
  dt = float(dt_s)
  if dt <= 0.0 or not math.isfinite(dt):
    raise ValueError(f"dt_s must be positive and finite, got {dt_s}")
  wps = np.asarray(waypoints_rad, dtype=np.float64)
  if wps.ndim != 2 or wps.shape[0] < 1 or wps.shape[1] != 7:
    raise ValueError(
        f"Expected (M, 7) waypoints array with M >= 1, got shape {wps.shape}"
    )
  validate_joint_waypoints(wps)
  v_cap = np.minimum(
      _broadcast_7d_positive(max_vel_rad_s, "max_vel_rad_s"),
      FR3_HW_MAX_VEL_RAD_S,
  )
  a_cap = np.minimum(
      _broadcast_7d_positive(max_acc_rad_s2, "max_acc_rad_s2"),
      FR3_HW_MAX_ACC_RAD_S2,
  )
  return dt, wps, v_cap, a_cap


def _quintic_segment_duration_s(
    abs_dq: np.ndarray, v_cap: np.ndarray, a_cap: np.ndarray, dt: float
) -> float:
  """Computes rest-to-rest quintic duration for one joint displacement."""
  return max(
      float(np.max(_QUINTIC_VEL_FACTOR * abs_dq / v_cap)),
      float(np.max(np.sqrt(_QUINTIC_ACC_FACTOR * abs_dq / a_cap))),
      4.0 * dt,
  )


def _quintic_path_duration_s(
    knots: np.ndarray, v_cap: np.ndarray, a_cap: np.ndarray, dt: float
) -> float:
  """Sums rest-to-rest quintic segment durations along `(K, 7)` knots."""
  total = 0.0
  for seg_idx in range(knots.shape[0] - 1):
    abs_dq = np.abs(knots[seg_idx + 1] - knots[seg_idx])
    if float(np.max(abs_dq)) < 1e-9:
      continue
    total += _quintic_segment_duration_s(abs_dq, v_cap, a_cap, dt)
  return total


def _validate_min_duration_s(min_duration_s: float) -> float:
  """Validates `min_duration_s` is finite and non-negative."""
  min_dur = float(min_duration_s)
  if min_dur < 0.0 or not math.isfinite(min_dur):
    raise ValueError(
        f"min_duration_s must be finite and >= 0, got {min_duration_s}"
    )
  return min_dur


def generate_quintic_trajectory(
    waypoints_rad: Sequence[Sequence[float]],
    *,
    dt_s: float = 0.001,
    max_vel_rad_s: float | Sequence[float] = 0.26,
    max_acc_rad_s2: float | Sequence[float] = 2.0,
    min_duration_s: float = 0.0,
) -> np.ndarray:
  """Generates a `C^2`-continuous `(N, 7)` rest-to-rest quintic trajectory."""
  min_dur = _validate_min_duration_s(min_duration_s)
  dt, wps, v_cap, a_cap = _prepare_trajectory_inputs(
      waypoints_rad,
      dt_s=dt_s,
      max_vel_rad_s=max_vel_rad_s,
      max_acc_rad_s2=max_acc_rad_s2,
  )
  if wps.shape[0] == 1:
    return np.repeat(wps[:1], 5, axis=0)

  quintic_dur = _quintic_path_duration_s(wps, v_cap, a_cap, dt)
  scale = 1.0
  if min_dur > quintic_dur and quintic_dur > 0.0:
    scale = min_dur / quintic_dur

  segments: list[np.ndarray] = [wps[0:1], wps[0:1]]
  for seg_idx in range(wps.shape[0] - 1):
    q0, q1 = wps[seg_idx], wps[seg_idx + 1]
    dq = q1 - q0
    abs_dq = np.abs(dq)
    if float(np.max(abs_dq)) < 1e-9:
      continue
    duration_s = _quintic_segment_duration_s(abs_dq, v_cap, a_cap, dt) * scale
    num_steps = max(4, int(math.ceil(duration_s / dt)))
    tau = np.linspace(0.0, 1.0, num_steps + 1, dtype=np.float64)[1:]
    s = (tau**3) * (10.0 + tau * (-15.0 + 6.0 * tau))
    segments.append(q0[None, :] + s[:, None] * dq[None, :])

  segments.extend((wps[-1:], wps[-1:]))
  traj = np.vstack(segments)
  validate_joint_waypoints(traj)
  return traj


def _eval_scurve_trapezoid_u(
    t_arr: np.ndarray, total_t: float, ramp_t: float
) -> np.ndarray:
  """Evaluates C^3 quintic-ramped trapezoidal path parameter `u(t)` in [0,1]."""
  denom = max(total_t - ramp_t, 1e-9)
  u_out = np.empty_like(t_arr, dtype=np.float64)
  m_up = t_arr <= ramp_t
  m_dn = t_arr >= (total_t - ramp_t)
  m_mid = (~m_up) & (~m_dn)
  if np.any(m_up):
    s = np.clip(t_arr[m_up] / max(ramp_t, 1e-9), 0.0, 1.0)
    u_out[m_up] = (ramp_t * (s**4) * (2.5 - 3.0 * s + s * s)) / denom
  if np.any(m_mid):
    u_out[m_mid] = (0.5 * ramp_t + (t_arr[m_mid] - ramp_t)) / denom
  if np.any(m_dn):
    s = np.clip((total_t - t_arr[m_dn]) / max(ramp_t, 1e-9), 0.0, 1.0)
    u_out[m_dn] = (denom - ramp_t * (s**4) * (2.5 - 3.0 * s + s * s)) / denom
  return np.clip(u_out, 0.0, 1.0)


def generate_continuous_spline_trajectory(
    waypoints_rad: Sequence[Sequence[float]],
    *,
    dt_s: float = 0.001,
    max_vel_rad_s: float | Sequence[float] = 0.35,
    max_acc_rad_s2: float | Sequence[float] = 2.0,
    min_duration_s: float = 0.0,
) -> np.ndarray:
  """Generates one continuous non-stop `C^2` `(N, 7)` spline through knots."""
  min_dur = _validate_min_duration_s(min_duration_s)
  dt, wps_raw, v_cap, a_cap = _prepare_trajectory_inputs(
      waypoints_rad,
      dt_s=dt_s,
      max_vel_rad_s=max_vel_rad_s,
      max_acc_rad_s2=max_acc_rad_s2,
  )

  if float(np.max(np.abs(wps_raw - wps_raw[0]))) <= 1e-9:
    return np.repeat(wps_raw[:1], 5, axis=0)

  dedup: list[np.ndarray] = [wps_raw[0]]
  for row in wps_raw[1:-1]:
    if float(np.max(np.abs(row - dedup[-1]))) >= _SPLINE_INTERIOR_KNOT_TOL_RAD:
      dedup.append(row)
  while (
      len(dedup) > 1
      and float(np.max(np.abs(wps_raw[-1] - dedup[-1])))
      < _SPLINE_INTERIOR_KNOT_TOL_RAD
  ):
    dedup.pop()
  if float(np.max(np.abs(wps_raw[-1] - dedup[-1]))) > 1e-9:
    dedup.append(wps_raw[-1])
  if len(dedup) < 2:
    return np.repeat(wps_raw[:1], 5, axis=0)

  knots = np.vstack(dedup)
  seg_lens = np.linalg.norm(np.diff(knots, axis=0), axis=1)
  total_len = float(np.sum(seg_lens))
  if total_len <= 1e-9:
    return np.repeat(knots[:1], 5, axis=0)
  u_knots = np.concatenate([[0.0], np.cumsum(seg_lens) / total_len])
  u_knots[-1] = 1.0

  if knots.shape[0] == 2:
    dq_lin = knots[1] - knots[0]
    m1, m2 = np.abs(dq_lin), np.zeros(7, dtype=np.float64)
    eval_fn = lambda u_arr: knots[0][None, :] + u_arr[:, None] * dq_lin[None, :]
  else:
    s_local = np.linspace(1e-6, 1.0 - 1e-6, 17, dtype=np.float64)
    u_probe = np.concatenate([
        u0 + s_local * (u1 - u0)
        for u0, u1 in zip(u_knots[:-1], u_knots[1:])
    ])
    spline: Any = interpolate.CubicSpline(
        u_knots, knots, axis=0, bc_type="natural"
    )
    q_p = spline(u_probe)
    j4_floor = float(FR3_ELBOW_SELF_COLLISION_J4_FLOOR_RAD)
    j4_overshoot = (
        bool(np.all(knots[:, 3] >= j4_floor - 1e-9))
        and bool(np.any(q_p[:, 3] < j4_floor - 1e-9))
    ) or bool(np.min(q_p[:, 3]) < float(np.min(knots[:, 3])) - 0.004)
    if (
        np.any(q_p < _PADDED_Q_MIN - 1e-9)
        or np.any(q_p > _PADDED_Q_MAX + 1e-9)
        or j4_overshoot
    ):
      spline = interpolate.PchipInterpolator(u_knots, knots, axis=0)
    m1 = np.max(np.abs(spline(u_probe, 1)), axis=0)
    m2 = np.max(np.abs(spline(u_probe, 2)), axis=0)
    eval_fn = spline

  v_u = float(np.min(0.95 * v_cap / np.maximum(m1, 1e-12)))
  if float(np.max(m2)) > 1e-9:
    v_u = min(v_u, float(np.min(np.sqrt(0.45 * a_cap / np.maximum(m2, 1e-12)))))
  if min_dur > 0.0:
    v_u = min(v_u, 1.0 / max(min_dur, 1e-6))
  v_u = max(v_u, 1e-6)

  ramp_t = max(0.06, float(np.max(1.875 * v_u * m1 / (0.50 * a_cap))))
  if 1.0 / v_u >= ramp_t:
    total_t = ramp_t + 1.0 / v_u
  else:
    ramp_t = max(
        0.04, 1.0 / v_u, float(np.max(np.sqrt(1.875 * m1 / (0.50 * a_cap))))
    )
    total_t = 2.0 * ramp_t

  total_t = max(total_t, 4.0 * dt)
  quintic_dur_s = _quintic_path_duration_s(knots, v_cap, a_cap, dt)
  if total_t > max(2.5 * quintic_dur_s, 1.5 * min_dur + 1.0):
    return generate_quintic_trajectory(
        knots,
        dt_s=dt,
        max_vel_rad_s=v_cap,
        max_acc_rad_s2=a_cap,
        min_duration_s=min_dur,
    )
  ramp_t = min(ramp_t, 0.5 * total_t)
  num_steps = max(4, int(math.ceil(total_t / dt)))
  t_grid = np.linspace(0.0, total_t, num_steps + 1, dtype=np.float64)[1:]
  body = np.asarray(
      eval_fn(_eval_scurve_trapezoid_u(t_grid, total_t, ramp_t)),
      dtype=np.float64,
  )
  body[-1] = knots[-1]
  traj = np.vstack([knots[0:1], knots[0:1], body, knots[-1:], knots[-1:]])
  validate_joint_waypoints(traj)
  return traj


class AbortWatcher:
  """Monitors `SIGINT` and non-blocking `stdin` (`q`+Enter) for user abort."""

  def __init__(self, *, watch_stdin: bool = True) -> None:
    """Initializes the abort watcher state and optional stdin polling."""
    self._watch_stdin = bool(watch_stdin)
    self._aborted = False
    self._reason = ""
    self._lock = threading.Lock()
    self._prev_sigint: Any = None
    self._installed_sigint = False

  @property
  def aborted(self) -> bool:
    """True once an abort signal or `q` input has been triggered."""
    with self._lock:
      return self._aborted

  @property
  def reason(self) -> str:
    """Human-readable reason string for the triggered abort."""
    with self._lock:
      return self._reason

  def trigger(self, reason: str = "manual") -> None:
    """Marks the watcher aborted so active motion loops unwind cleanly."""
    with self._lock:
      if not self._aborted:
        self._aborted = True
        self._reason = str(reason or "manual")

  def poll(self) -> bool:
    """Checks abort flag and non-blocking stdin for `q`+`Enter`."""
    if self.aborted or not self._watch_stdin or sys.stdin is None:
      return self.aborted
    try:
      ready, _, _ = select.select([sys.stdin.fileno()], [], [], 0.0)
      if ready:
        line = sys.stdin.readline()
        if line and line.strip().lower().startswith("q"):
          self.trigger("stdin_q")
          return True
    except (OSError, ValueError, AttributeError):
      pass  # Non-file stdin (e.g. redirected StringIO in tests) has no fileno.
    return self.aborted

  def __enter__(self) -> AbortWatcher:
    if threading.current_thread() is threading.main_thread():
      try:
        self._prev_sigint = signal.getsignal(signal.SIGINT)
        signal.signal(signal.SIGINT, lambda _s, _f: self.trigger("SIGINT"))
        self._installed_sigint = True
      except (OSError, ValueError):
        self._installed_sigint = False
    return self

  def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
    if self._installed_sigint and self._prev_sigint is not None:
      try:
        signal.signal(signal.SIGINT, self._prev_sigint)
      except (OSError, ValueError):
        pass  # Ignore signal restoration errors on teardown.
      self._installed_sigint = False


def blend_start_pose_offset(
    traj: np.ndarray,
    q_d_initial: Sequence[float],
    *,
    max_offset_rad: float = 0.10,
) -> np.ndarray:
  """Blends q_d initial offset to zero over the first 250 ms of trajectory."""
  traj_arr = np.asarray(traj, dtype=np.float64)
  if traj_arr.ndim != 2 or traj_arr.shape[1] != 7:
    raise ValueError(
        f"Expected trajectory of shape (N, 7), got {traj_arr.shape}"
    )
  if len(traj_arr) == 0:
    return traj_arr
  if len(traj_arr) == 1:
    return np.asarray(q_d_initial, dtype=np.float64).reshape(1, 7)

  delta0 = np.asarray(q_d_initial, dtype=np.float64).reshape(7) - traj_arr[0]
  max_err = float(np.max(np.abs(delta0)))
  if max_err <= 1e-6:
    return traj_arr
  if max_err > max_offset_rad:
    raise RuntimeError(
        f"Initial robot q_d differs from trajectory start by {max_err:.4f} rad"
        f" > {max_offset_rad:.4f} rad"
    )
  blend_steps = min(max(1, len(traj_arr) - 1), 250)
  s = np.clip(
      np.arange(len(traj_arr), dtype=np.float64) / float(blend_steps), 0.0, 1.0
  )
  w = 1.0 - 10.0 * s**3 + 15.0 * s**4 - 6.0 * s**5
  return traj_arr + w[:, None] * delta0[None, :]


def _rdp(seq: list[np.ndarray], tol_rad: float) -> list[np.ndarray]:
  """Recursive Ramer-Douglas-Peucker simplification for 7-D joint points."""
  if len(seq) <= 2:
    return seq
  a, b = seq[0], seq[-1]
  ab = b - a
  ab_norm_sq = float(np.dot(ab, ab))
  max_dist, split_idx = -1.0, 0
  for idx in range(1, len(seq) - 1):
    ap = seq[idx] - a
    if ab_norm_sq <= 1e-12:
      dist = float(np.linalg.norm(ap))
    else:
      t = min(1.0, max(0.0, float(np.dot(ap, ab)) / ab_norm_sq))
      dist = float(np.linalg.norm(ap - t * ab))
    if dist > max_dist:
      max_dist, split_idx = dist, idx
  if max_dist > tol_rad:
    return _rdp(seq[: split_idx + 1], tol_rad)[:-1] + _rdp(
        seq[split_idx:], tol_rad
    )
  return [a, b]


def simplify_joint_polyline(
    waypoints_rad: Sequence[Sequence[float]], *, tol_rad: float = 2e-3
) -> list[list[float]]:
  """Simplifies dense 25 ms abort-unwind samples via RDP and clamps margins."""
  pts = [clamp_q_to_padded_limits(wp) for wp in waypoints_rad]
  if not pts:
    return []
  deduped: list[np.ndarray] = [pts[0]]
  for pt in pts[1:]:
    if float(np.linalg.norm(pt - deduped[-1])) > 1e-6:
      deduped.append(pt)
  if len(deduped) <= 2:
    return [pt.tolist() for pt in deduped]
  return [pt.tolist() for pt in _rdp(deduped, tol_rad)]


def limit_rate_joint_positions(
    q_target: np.ndarray,
    q_last: np.ndarray,
    dq_last: np.ndarray,
    ddq_last: np.ndarray,
    *,
    dq_ff: np.ndarray | None = None,
    dt_s: float = 0.001,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
  """Critically-damped per-tick joint position rate limiter."""
  err = q_target - q_last
  v_brake = np.sqrt(2.0 * (0.5 * FR3_HW_MAX_ACC_RAD_S2) * np.abs(err))
  v_fb = np.sign(err) * np.minimum(np.abs(err) / 0.025, v_brake)
  dq_cmd = v_fb if dq_ff is None else (dq_ff + v_fb)

  jerk_raw = ((dq_cmd - dq_last) / dt_s - ddq_last) / dt_s
  jerk_lim = np.clip(jerk_raw, -FR3_HW_MAX_JERK_RAD_S3, FR3_HW_MAX_JERK_RAD_S3)
  acc_cmd = ddq_last + jerk_lim * dt_s

  ratio = FR3_HW_MAX_JERK_RAD_S3 / FR3_HW_MAX_ACC_RAD_S2
  safe_max_acc = np.minimum(
      ratio * (FR3_HW_MAX_VEL_RAD_S - dq_last), FR3_HW_MAX_ACC_RAD_S2
  )
  safe_min_acc = np.maximum(
      ratio * (-FR3_HW_MAX_VEL_RAD_S - dq_last), -FR3_HW_MAX_ACC_RAD_S2
  )
  acc_lim = np.clip(acc_cmd, safe_min_acc, safe_max_acc)
  dq_lim = dq_last + acc_lim * dt_s
  return q_last + dq_lim * dt_s, dq_lim, acc_lim


def step_realtime_trajectory_index(
    time_elapsed_s: float,
    *,
    is_first_tick: bool,
    n_total: int,
    dt_s: float = 0.001,
) -> tuple[float, int]:
  """Advances monotonically by 1 sample per closed-loop FCI packet."""
  if is_first_tick:
    return 0.0, 0
  new_elapsed = time_elapsed_s + dt_s
  return new_elapsed, min(max(0, n_total - 1), int(round(new_elapsed / dt_s)))


def compute_abort_deceleration_step(
    q_prev: np.ndarray,
    dq_at_abort: np.ndarray,
    step_idx: int,
    stop_steps: int = 250,
    dt_s: float = 0.001,
) -> tuple[np.ndarray, np.ndarray]:
  """Computes smooth C1/C2 Hermite velocity decay from `dq_at_abort`."""
  tau = min(1.0, max(0.0, float(step_idx) / float(max(1, stop_steps))))
  cmd_dq = dq_at_abort * (1.0 - 3.0 * tau * tau + 2.0 * tau * tau * tau)
  return clamp_q_to_padded_limits(q_prev + cmd_dq * dt_s), cmd_dq


class Fr3DuoSafetyChecker:
  """Offline and pre-execution MuJoCo tabletop/inter-arm collision checker."""

  def __init__(
      self,
      config: fr3_config.RobotConfig | None = None,
      *,
      mj_model: Any | None = None,
  ) -> None:
    """Initializes the collision checker with build-time clearance margins."""
    self.config = fr3_config.default_sim_config() if config is None else config
    self.mj_model = (
        fr3_model.build_fr3_duo_mjcf(self.config)[0]
        if mj_model is None
        else mj_model
    )
    self._lock = threading.RLock()
    self._safety_scratch_data = mujoco.MjData(self.mj_model)
    self._table_gid = int(
        mujoco.mj_name2id(self.mj_model, mujoco.mjtObj.mjOBJ_GEOM, "table")
    )
    self._site_ids: dict[fr3_config.ArmSide, int] = {
        side: fr3_model.resolve_ee_site_id(self.mj_model, side)
        for side in fr3_config.ARM_SIDES
    }
    self._arm_qpos_addrs: dict[fr3_config.ArmSide, list[int]] = {
        side: fr3_model.arm_joint_qpos_and_dof_addrs(self.mj_model, side)[0]
        for side in fr3_config.ARM_SIDES
    }

    nbody = int(self.mj_model.nbody)
    body_side: list[fr3_config.ArmSide | None] = [None] * nbody
    moving = [False] * nbody
    arm_body_geoms: list[tuple[int, np.ndarray]] = []
    for bid in range(nbody):
      bname = self._body_name(bid, default="")
      if bname.startswith("left/"):
        side_tag: fr3_config.ArmSide = "left"
      elif bname.startswith("right/"):
        side_tag = "right"
      else:
        continue
      body_side[bid] = side_tag
      moving[bid] = bname not in ("left/fr3_link0", "right/fr3_link0")
      g0 = int(self.mj_model.body_geomadr[bid])
      g_end = g0 + int(self.mj_model.body_geomnum[bid])
      gids = [
          g
          for g in range(g0, g_end)
          if int(self.mj_model.geom_contype[g]) != 0
          or int(self.mj_model.geom_conaffinity[g]) != 0
      ]
      if gids:
        arm_body_geoms.append((bid, np.asarray(gids, dtype=np.int32)))

    self._body_arm_side = tuple(body_side)
    self._is_moving_arm_body = tuple(moving)
    self._arm_body_geoms = tuple(arm_body_geoms)
    scale, additive_mode = fr3_model.clearance_mode()
    arm_gids = (
        self.collect_arm_collision_geom_ids("left")
        + self.collect_arm_collision_geom_ids("right")
    )
    arm_pads = [
        float(self.mj_model.geom_margin[g])
        + (float(self.mj_model.geom_gap[g]) if additive_mode else 0.0)
        for g in arm_gids
    ]
    self._baked_clearance_m = (min(arm_pads) / scale) if arm_pads else 0.0

  def collect_arm_collision_geom_ids(
      self, side: fr3_config.ArmSide
  ) -> list[int]:
    """Collects moving collision geom IDs (`contype > 0`, no `fr3_link0`)."""
    out: list[int] = []
    for bid, gids in self._arm_body_geoms:
      if self._body_arm_side[bid] == side and self._is_moving_arm_body[bid]:
        out.extend(int(g) for g in gids)
    return out

  def _body_name(self, bid: int, default: str | None = None) -> str:
    name = mujoco.mj_id2name(self.mj_model, mujoco.mjtObj.mjOBJ_BODY, bid)
    return name or (f"body_{bid}" if default is None else default)

  def _geom_name(self, gid: int) -> str:
    return (
        mujoco.mj_id2name(self.mj_model, mujoco.mjtObj.mjOBJ_GEOM, gid)
        or f"geom_{gid}"
    )

  def _check_elbow_self_collision_envelope(
      self,
      trajs: Mapping[fr3_config.ArmSide, np.ndarray],
      n_total: int,
      *,
      stationary_sides: frozenset[fr3_config.ArmSide] = frozenset(),
  ) -> None:
    """Rejects trajectories entering Franka's folded-J4 self-collision zone."""
    floor = float(FR3_ELBOW_SELF_COLLISION_J4_FLOOR_RAD)
    for side in fr3_config.ARM_SIDES:
      traj = np.asarray(trajs[side], dtype=np.float64)
      if traj.shape[0] == 0:
        continue
      max_disp = float(np.max(np.abs(traj - traj[0:1])))
      if side in stationary_sides and max_disp <= 1e-3:
        continue
      j4 = traj[:, 3]
      j4_start = float(j4[0])
      if n_total == 1:
        if j4_start < floor - 1e-9:
          raise ValueError(
              f"{side.capitalize()} arm J4={j4_start:.4f} rad enters FR3 "
              f"self-collision envelope (< {floor:.4f} rad)"
          )
        continue
      if j4_start < floor - 1e-9 and max_disp <= 1e-9:
        # Stationary held arm (e.g., idle other arm while moving active arm).
        continue
      if j4_start >= floor - 1e-9:
        bad = np.flatnonzero(j4 < floor - 1e-9)
        if bad.size > 0:
          idx = int(bad[0])
          raise ValueError(
              f"{side.capitalize()} arm J4={float(j4[idx]):.4f} rad enters FR3 "
              f"self-collision envelope (< {floor:.4f} rad) at sample {idx}"
          )
        continue

      # Started below floor (e.g., cuff-touch): require monotonic unfold out.
      exits = np.flatnonzero(j4 >= floor - 1e-9)
      j4_pre = j4[: int(exits[0])] if exits.size > 0 else j4
      running_max = np.maximum.accumulate(j4_pre)
      dips = np.flatnonzero(j4_pre < running_max - 0.005)
      if dips.size > 0:
        idx = int(dips[0])
        raise ValueError(
            f"{side.capitalize()} arm folded deeper into FR3 "
            f"self-collision envelope (J4={float(j4_pre[idx]):.4f} < "
            f"{float(running_max[idx]):.4f} rad) at sample {idx}"
        )
      if exits.size == 0:
        raise ValueError(
            f"{side.capitalize()} arm remained in FR3 self-collision "
            f"envelope (final J4={float(j4[-1]):.4f} < {floor:.4f} rad); "
            "unfold J4 first"
        )
      exit_i = int(exits[0])
      j4_post = j4[exit_i:]
      reenter = np.flatnonzero(j4_post < floor - 1e-9)
      if reenter.size > 0:
        idx = exit_i + int(reenter[0])
        raise ValueError(
            f"{side.capitalize()} arm J4={float(j4[idx]):.4f} rad enters FR3 "
            f"self-collision envelope (< {floor:.4f} rad) at sample {idx}"
        )

  def _check_sample_contacts(
      self,
      scratch: Any,
      idx: int,
      eff_clearance: float,
      *,
      allow_table_tolerance_m: float = 0.0,
  ) -> set[fr3_config.ArmSide]:
    mujoco.mj_collision(self.mj_model, scratch)
    table_hits: set[fr3_config.ArmSide] = set()
    best_dist = float("inf")
    best_pair: tuple[int, int, int, int] | None = None

    for con_i in range(int(scratch.ncon)):
      con = scratch.contact[con_i]
      dist = float(con.dist)
      if dist >= eff_clearance and dist >= 0.0:
        continue
      g1, g2 = int(con.geom1), int(con.geom2)
      if g1 < 0 or g2 < 0:
        continue
      b1 = int(self.mj_model.geom_bodyid[g1])
      b2 = int(self.mj_model.geom_bodyid[g2])
      s1, s2 = self._body_arm_side[b1], self._body_arm_side[b2]
      if s1 and s2 and s1 != s2:
        if dist < best_dist:
          best_dist, best_pair = dist, (g1, g2, b1, b2)
        continue

      m1, m2 = self._is_moving_arm_body[b1], self._is_moving_arm_body[b2]
      if dist < 0.0 and (m1 or m2):
        moving_bid, other_bid = (b1, b2) if (m1 and not m2) else (b2, b1)
        is_table = self._table_gid >= 0 and (
            g1 == self._table_gid or g2 == self._table_gid
        )
        side = self._body_arm_side[moving_bid]
        if (
            is_table
            and allow_table_tolerance_m > 0.0
            and dist >= -allow_table_tolerance_m - 1e-6
            and side is not None
        ):
          table_hits.add(side)
          continue
        other = "tabletop" if is_table else self._body_name(other_bid)
        raise ValueError(
            f"Arm link {self._body_name(moving_bid)!r} collides with "
            f"{other!r} (dist={dist:.4f} m) at sample {idx}"
        )

    if best_pair is not None and best_dist < eff_clearance:
      g1, g2, b1, b2 = best_pair
      if best_dist < 0.0:
        raise ValueError(
            f"Inter-arm collision between {self._body_name(b1)!r} and "
            f"{self._body_name(b2)!r} (dist={best_dist:.4f} m < "
            f"{eff_clearance:.4f} m) at sample {idx}"
        )
      raise ValueError(
          f"Inter-arm clearance violation: {best_dist:.4f} m < "
          f"{eff_clearance:.4f} m at sample {idx} "
          f"({self._geom_name(g1)} <-> {self._geom_name(g2)})"
      )
    return table_hits

  def verify_bimanual_trajectory(
      self,
      traj_left: np.ndarray,
      traj_right: np.ndarray,
      *,
      z_table_m: float | None = None,
      min_clearance_m: float | None = None,
      allow_initial_table_lift: bool = False,
      stationary_sides: Collection[fr3_config.ArmSide] = (),
  ) -> None:
    """Verifies `z >= z_table_m`, table collision, and arm clearance."""
    eff_z_table = (
        float(self.config.z_table_m) if z_table_m is None else float(z_table_m)
    )
    eff_clearance = max(
        0.0,
        float(self.config.min_inter_arm_clearance_m)
        if min_clearance_m is None
        else float(min_clearance_m),
    )
    if eff_clearance > self._baked_clearance_m + 1e-9:
      raise ValueError(
          f"Requested min_clearance_m={eff_clearance:.4f} m exceeds build-time "
          f"clearance {self._baked_clearance_m:.4f} m; rebuild checker with a "
          "larger config.min_inter_arm_clearance_m."
      )

    n_total = max(int(traj_left.shape[0]), int(traj_right.shape[0]))
    sample_count = min(n_total, max(25, n_total // 25))
    indices = np.unique(
        np.linspace(0, n_total - 1, sample_count, dtype=np.intp)
    )
    table_tol = (
        INITIAL_TABLE_LIFT_TOLERANCE_M if allow_initial_table_lift else 0.0
    )
    trajs: dict[fr3_config.ArmSide, np.ndarray] = {
        "left": traj_left,
        "right": traj_right,
    }
    self._check_elbow_self_collision_envelope(
        trajs, n_total, stationary_sides=frozenset(stationary_sides)
    )

    with self._lock:
      scratch = self._safety_scratch_data
      scratch.qpos[:] = self.mj_model.qpos0
      lift_z: dict[fr3_config.ArmSide, tuple[float, float]] = {}

      for sample_pos, raw_idx in enumerate(indices):
        idx = int(raw_idx)
        for side in fr3_config.ARM_SIDES:
          q_cur = trajs[side][min(idx, len(trajs[side]) - 1)]
          for qadr, val in zip(self._arm_qpos_addrs[side], q_cur):
            scratch.qpos[qadr] = float(val)
        mujoco.mj_kinematics(self.mj_model, scratch)

        z_by_side = {
            side: float(scratch.site_xpos[sid, 2])
            for side, sid in self._site_ids.items()
            if sid >= 0
        }
        for side, p_z in z_by_side.items():
          if p_z < eff_z_table - table_tol - 1e-4:
            raise ValueError(
                f"{side.capitalize()} TCP violates tabletop floor "
                f"z={p_z:.4f} m < z_table_m={eff_z_table:.4f} m at sample {idx}"
            )

        table_hits = self._check_sample_contacts(
            scratch, idx, eff_clearance, allow_table_tolerance_m=table_tol
        )
        if not allow_initial_table_lift:
          continue

        for side in fr3_config.ARM_SIDES:
          p_z = z_by_side.get(side)
          floor_viol = p_z is not None and p_z < eff_z_table - 1e-4
          has_viol = floor_viol or (side in table_hits)
          if sample_pos == 0:
            if has_viol:
              if p_z is None:
                raise ValueError(
                    f"{side.capitalize()} tabletop violation without TCP site"
                )
              lift_z[side] = (p_z, p_z)
          elif has_viol:
            if side not in lift_z:
              if floor_viol:
                msg = (
                    f"{side.capitalize()} TCP violates tabletop floor "
                    f"z={p_z:.4f} m < z_table_m={eff_z_table:.4f} m"
                )
              else:
                msg = f"{side.capitalize()} arm collides with 'tabletop'"
              raise ValueError(f"{msg} at sample {idx}")
            z0, z_prev = lift_z[side]
            q_cur = trajs[side][min(idx, len(trajs[side]) - 1)]
            dup_start = idx == 1 and np.allclose(
                q_cur, trajs[side][0], atol=1e-9
            )
            if (
                p_z is None
                or p_z < z_prev - 1e-9
                or (p_z <= z_prev + 1e-9 and not dup_start)
            ):
              raise ValueError(
                  f"{side.capitalize()} TCP failed to lift strictly away from "
                  f"tabletop (z={p_z} m <= prev={z_prev:.4f} m) at sample {idx}"
              )
            lift_z[side] = (z0, p_z)
          elif side in lift_z:
            z0, _ = lift_z.pop(side)
            if p_z is not None and p_z <= z0 + 1e-9:
              raise ValueError(
                  f"{side.capitalize()} TCP failed to lift strictly away from "
                  f"tabletop at sample {idx}"
              )

      for side in lift_z:
        raise ValueError(
            f"{side.capitalize()} TCP remained in tabletop violation "
            "without clearing by end of trajectory"
        )
