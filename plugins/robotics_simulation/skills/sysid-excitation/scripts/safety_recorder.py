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
"""Real-time safety envelope, C2 smooth stop/park, and telemetry recording.

Safety checks enforced every control tick during both homing and playback:
  1. Command and measured q inside trajectory box & hardware limits.
  2. 30 ms lookahead (q + 0.03 * dq) inside trajectory box & limits.
  3. Speed <= 1.1 * dq_max.
  4. Tracking error <= 0.25 rad (stiff servo) / <= 0.30 rad (compliant),
     widened slightly in simulation when configured.
  5. Velocity divergence |dq_meas - dq_cmd| within threshold.
  6. Torque cap <= 0.85 * tau_max, debounced over 2 consecutive ticks.
  7. Ringing guard: 6 reversals >= 0.015 rad within a 0.40 s rolling window.

Any violation or SIGINT/SIGTERM triggers a C2 smooth stop followed by a
drop-proof safe park before torque disable / driver close.
"""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass, field
import json
import math
import os
from pathlib import Path
import select
import signal
import sys
import time
from typing import Any

from excitation import ExcitationPlan, SegmentSpec, quintic_blend
import numpy as np
from specs import ArmSpec, RobotSpec


@dataclass(frozen=True)
class SafetyConfig:
  """Thresholds for real-time safety monitoring.

  Attributes:
    lookahead_s: Lookahead horizon for position-box check (default 0.03 s).
    speed_factor: Multiplier on arm.dq_max for measured speed cap (1.1).
    track_err_stiff: Max tracking error in rad for stiff servos (0.25).
    track_err_compliant: Max tracking error in rad for compliant arms (0.30).
    track_err_sim_scale: Multiplier when running in simulation (default 1.5).
    vel_div_floor: Minimum velocity-divergence bound in rad/s.
    vel_div_factor: Multiplier on arm.dq_max for velocity divergence.
    torque_factor: Fraction of arm.tau_max allowed (0.85).
    torque_debounce_ticks: Consecutive ticks above torque cap before abort (2).
    ring_reversals: Reversal count in window triggering ringing abort (6).
    ring_amp_rad: Minimum peak-to-peak excursion per reversal (0.015 rad).
    ring_window_s: Rolling window length for ringing guard (0.40 s).
    box_pad_stiff: Extra padding around trajectory box for stiff arms (rad).
    box_pad_compliant: Extra padding around trajectory box for compliant arms.
  """

  lookahead_s: float = 0.030
  speed_factor: float = 1.10
  track_err_stiff: float = 0.25
  track_err_compliant: float = 0.30
  track_err_sim_scale: float = 1.50
  vel_div_floor: float = 0.80
  vel_div_factor: float = 0.85
  torque_factor: float = 0.85
  torque_debounce_ticks: int = 2
  ring_reversals: int = 6
  ring_amp_rad: float = 0.015
  ring_window_s: float = 0.40
  box_pad_stiff: float = 0.08
  box_pad_compliant: float = 0.16


class SafetyViolation(RuntimeError):
  """Raised internally when a real-time safety check trips."""


class SafetyMonitor:
  """Stateful per-arm real-time safety checker (homing and playback)."""

  def __init__(
      self,
      arm: ArmSpec,
      *,
      compliant: bool,
      use_sim: bool = False,
      traj_q_min: np.ndarray | None = None,
      traj_q_max: np.ndarray | None = None,
      config: SafetyConfig | None = None,
  ) -> None:
    self.arm = arm
    self.cfg = config or SafetyConfig()
    self.compliant = compliant
    self.use_sim = use_sim

    base_err = (
        self.cfg.track_err_compliant if compliant else self.cfg.track_err_stiff
    )
    self.max_track_err = base_err * (
        self.cfg.track_err_sim_scale if use_sim else 1.0
    )
    box_pad = (
        self.cfg.box_pad_compliant if compliant else self.cfg.box_pad_stiff
    )
    if traj_q_min is None or traj_q_max is None:
      self.box_min = arm.q_min.copy()
      self.box_max = arm.q_max.copy()
    else:
      self.box_min = np.maximum(arm.q_min, traj_q_min - box_pad)
      self.box_max = np.minimum(arm.q_max, traj_q_max + box_pad)

    self.vel_div_max = np.maximum(
        self.cfg.vel_div_floor, self.cfg.vel_div_factor * arm.dq_max
    )
    self.torque_over_count = np.zeros(arm.dof, dtype=np.int64)

    # Per-joint reversal tracking for the ringing guard.
    self._dir = np.zeros(arm.dof, dtype=np.int8)
    self._extrema = np.full(arm.dof, np.nan, dtype=np.float64)
    self._rev_times: list[deque[float]] = [deque() for _ in range(arm.dof)]

  def update_box(
      self,
      q_min: np.ndarray,
      q_max: np.ndarray,
      *,
      allow_cradle_pad: float = 0.0,
  ) -> None:
    """Updates trajectory box bounds (e.g. transitioning homing -> playback)."""
    box_pad = (
        self.cfg.box_pad_compliant if self.compliant else self.cfg.box_pad_stiff
    )
    hw_min = self.arm.q_min - allow_cradle_pad
    hw_max = self.arm.q_max + allow_cradle_pad
    self.box_min = np.maximum(hw_min, q_min - box_pad)
    self.box_max = np.minimum(hw_max, q_max + box_pad)

  def check(
      self,
      t_s: float,
      q_cmd: np.ndarray,
      dq_cmd: np.ndarray,
      q_meas: np.ndarray,
      dq_meas: np.ndarray,
      tau_j: np.ndarray | None = None,
  ) -> str | None:
    """Checks all 7 safety invariants; returns violation message or None."""
    if not (
        np.all(np.isfinite(q_cmd))
        and np.all(np.isfinite(dq_cmd))
        and np.all(np.isfinite(q_meas))
        and np.all(np.isfinite(dq_meas))
    ):
      return f"{self.arm.name}: non-finite command or state"

    # 1. Command & measured q inside trajectory box and hardware limits.
    eps = 1e-3
    if np.any(q_cmd < self.box_min - eps) or np.any(q_cmd > self.box_max + eps):
      return f"{self.arm.name}: q_cmd outside trajectory box"
    if np.any(q_meas < self.box_min - eps) or np.any(
        q_meas > self.box_max + eps
    ):
      return f"{self.arm.name}: q_meas outside trajectory box"

    # 2. 30 ms lookahead q + 0.03 * dq inside trajectory box.
    q_la = q_meas + self.cfg.lookahead_s * dq_meas
    if np.any(q_la < self.box_min - eps) or np.any(q_la > self.box_max + eps):
      return f"{self.arm.name}: 30ms lookahead outside trajectory box"

    # 3. Measured speed <= 1.1 * dq_max.
    speed_lim = self.cfg.speed_factor * self.arm.dq_max
    if np.any(np.abs(dq_meas) > speed_lim):
      j = int(np.argmax(np.abs(dq_meas) - speed_lim))
      return (
          f"{self.arm.name}: speed limit exceeded on joint {j} "
          f"({abs(dq_meas[j]):.3f} > {speed_lim[j]:.3f} rad/s)"
      )

    # 4. Tracking error bound.
    err = np.abs(q_cmd - q_meas)
    if float(np.max(err)) > self.max_track_err:
      j = int(np.argmax(err))
      return (
          f"{self.arm.name}: tracking error on joint {j} "
          f"({err[j]:.3f} > {self.max_track_err:.3f} rad)"
      )

    # 5. Velocity divergence bound.
    v_err = np.abs(dq_meas - dq_cmd)
    if np.any(v_err > self.vel_div_max):
      j = int(np.argmax(v_err - self.vel_div_max))
      return (
          f"{self.arm.name}: velocity divergence on joint {j} "
          f"({v_err[j]:.3f} > {self.vel_div_max[j]:.3f} rad/s)"
      )

    # 6. Torque cap (0.85 * tau_max, debounced over 2 consecutive ticks).
    if tau_j is not None:
      if not np.all(np.isfinite(tau_j)):
        return f"{self.arm.name}: non-finite torque telemetry"
      tau_lim = self.cfg.torque_factor * self.arm.tau_max
      over = np.abs(tau_j) > tau_lim
      self.torque_over_count = np.where(over, self.torque_over_count + 1, 0)
      if np.any(self.torque_over_count >= self.cfg.torque_debounce_ticks):
        j = int(np.argmax(self.torque_over_count))
        return (
            f"{self.arm.name}: torque limit exceeded on joint {j} "
            f"({abs(tau_j[j]):.2f} > {tau_lim[j]:.2f} Nm for "
            f"{self.torque_over_count[j]} ticks)"
        )

    # 7. Ringing guard: 6 reversals >= 0.015 rad within 0.40 s.
    for j in range(self.arm.dof):
      qj = float(q_meas[j])
      if math.isnan(self._extrema[j]):
        self._extrema[j] = qj
        continue
      d = int(self._dir[j])
      ext = float(self._extrema[j])
      if d == 0:
        if qj - ext >= self.cfg.ring_amp_rad:
          self._dir[j] = 1
          self._extrema[j] = qj
        elif ext - qj >= self.cfg.ring_amp_rad:
          self._dir[j] = -1
          self._extrema[j] = qj
      elif d == 1:
        if qj > ext:
          self._extrema[j] = qj
        elif ext - qj >= self.cfg.ring_amp_rad:
          self._dir[j] = -1
          self._extrema[j] = qj
          self._rev_times[j].append(t_s)
      else:
        if qj < ext:
          self._extrema[j] = qj
        elif qj - ext >= self.cfg.ring_amp_rad:
          self._dir[j] = 1
          self._extrema[j] = qj
          self._rev_times[j].append(t_s)

      win = self._rev_times[j]
      while win and (t_s - win[0]) > self.cfg.ring_window_s:
        win.popleft()
      if len(win) >= self.cfg.ring_reversals:
        return (
            f"{self.arm.name}: ringing detected on joint {j} "
            f"({len(win)} reversals >= {self.cfg.ring_amp_rad:.3f} rad "
            f"in {self.cfg.ring_window_s:.2f} s)"
        )

    return None


def smooth_stop_profile(
    q0: np.ndarray,
    dq0: np.ndarray,
    dt: float,
    arm: ArmSpec,
    ddq_stop: float = 2.5,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
  """Builds a C2 deceleration spline from (q0, dq0) to rest (dq=0, ddq=0).

  Uses a quartic polynomial p(u) with p(0)=0, p'(0)=v0*T, p'(1)=0, p''(1)=0:
    p(u) = v0 * T * (u - u^3 + 0.5 * u^4)  -> displacement = 0.5 * v0 * T,
    peak |ddq| = 1.5 * |v0| / T.
  Clamped strictly inside [arm.q_min, arm.q_max].
  """
  q0 = np.asarray(q0, dtype=np.float64)
  dq0 = np.asarray(dq0, dtype=np.float64)
  v_max = float(np.max(np.abs(dq0)))
  if v_max < 1e-4:
    z = np.zeros((2, q0.size), dtype=np.float64)
    return (
        np.repeat(np.clip(q0, arm.q_min, arm.q_max)[None, :], 2, axis=0),
        z,
        z.copy(),
    )

  dur = max(0.15, min(1.0, 1.5 * v_max / max(ddq_stop, 0.5)))
  n = max(2, int(math.ceil(dur / dt)))
  t_real = n * dt
  u = np.linspace(0.0, 1.0, n + 1)
  pos_scale = t_real * (u - u**3 + 0.5 * u**4)
  vel_scale = 1.0 - 3.0 * u**2 + 2.0 * u**3
  acc_scale = (-6.0 * u + 6.0 * u**2) / t_real

  q = np.clip(
      q0[None, :] + pos_scale[:, None] * dq0[None, :],
      arm.q_min[None, :],
      arm.q_max[None, :],
  )
  dq = vel_scale[:, None] * dq0[None, :]
  ddq = acc_scale[:, None] * dq0[None, :]
  dq[-1] = 0.0
  ddq[-1] = 0.0
  return q, dq, ddq


@dataclass
class ArmRecorder:
  """In-memory buffer for one arm's recorded telemetry."""

  arm: str
  dof: int
  t: list[float] = field(default_factory=list)
  q_cmd: list[np.ndarray] = field(default_factory=list)
  q_meas: list[np.ndarray] = field(default_factory=list)
  dq_meas: list[np.ndarray] = field(default_factory=list)
  tau_j: list[np.ndarray] = field(default_factory=list)
  tau_j_d: list[np.ndarray] = field(default_factory=list)
  q_ref: list[np.ndarray] = field(default_factory=list)
  dq_ref: list[np.ndarray] = field(default_factory=list)
  t_obs_ns: list[int] = field(default_factory=list)
  t_cmd_ns: list[int] = field(default_factory=list)
  ft_wrench: list[np.ndarray] = field(default_factory=list)
  _has_tau_j_d: bool = False
  _has_ft_wrench: bool = False

  def append(
      self,
      *,
      t_s: float,
      q_cmd: np.ndarray,
      q_meas: np.ndarray,
      dq_meas: np.ndarray,
      tau_j: np.ndarray | None,
      t_obs_ns: int,
      t_cmd_ns: int,
      tau_j_d: np.ndarray | None = None,
      q_ref: np.ndarray | None = None,
      dq_ref: np.ndarray | None = None,
      ft_wrench: np.ndarray | None = None,
  ) -> None:
    self.t.append(float(t_s))
    self.q_cmd.append(np.asarray(q_cmd, dtype=np.float64).copy())
    self.q_meas.append(np.asarray(q_meas, dtype=np.float64).copy())
    self.dq_meas.append(np.asarray(dq_meas, dtype=np.float64).copy())
    self.tau_j.append(
        np.full(self.dof, np.nan, dtype=np.float64)
        if tau_j is None
        else np.asarray(tau_j, dtype=np.float64).copy()
    )
    self.t_obs_ns.append(int(t_obs_ns))
    self.t_cmd_ns.append(int(t_cmd_ns))
    if tau_j_d is not None:
      self._has_tau_j_d = True
      self.tau_j_d.append(np.asarray(tau_j_d, dtype=np.float64).copy())
    else:
      self.tau_j_d.append(np.full(self.dof, np.nan, dtype=np.float64))
    if q_ref is not None:
      self.q_ref.append(np.asarray(q_ref, dtype=np.float64).copy())
    if dq_ref is not None:
      self.dq_ref.append(np.asarray(dq_ref, dtype=np.float64).copy())
    if ft_wrench is not None:
      self._has_ft_wrench = True
      self.ft_wrench.append(np.asarray(ft_wrench, dtype=np.float64).copy())
    else:
      self.ft_wrench.append(np.full(6, np.nan, dtype=np.float64))

  def save_npz(
      self,
      path: Path,
      *,
      metadata: dict[str, Any],
      aborted: bool,
      seam_indices: np.ndarray | None = None,
  ) -> Path:
    """Saves allow_pickle=False telemetry archive atomically."""
    n = len(self.t)
    empty_2d = np.zeros((0, self.dof), dtype=np.float64)
    payload: dict[str, np.ndarray] = {
        "t": np.asarray(self.t, dtype=np.float64),
        "q_cmd": np.stack(self.q_cmd) if n else empty_2d,
        "q_meas": np.stack(self.q_meas) if n else empty_2d,
        "dq_meas": np.stack(self.dq_meas) if n else empty_2d,
        "tau_j": np.stack(self.tau_j) if n else empty_2d,
        "t_obs_ns": np.asarray(self.t_obs_ns, dtype=np.int64),
        "t_cmd_ns": np.asarray(self.t_cmd_ns, dtype=np.int64),
        "metadata_json": np.array(json.dumps(metadata, sort_keys=True)),
        "aborted": np.array(bool(aborted), dtype=bool),
    }
    if self._has_tau_j_d and n > 0:
      payload["tau_j_d"] = np.stack(self.tau_j_d)
    if len(self.q_ref) == n and n > 0:
      payload["q_ref"] = np.stack(self.q_ref)
    if len(self.dq_ref) == n and n > 0:
      payload["dq_ref"] = np.stack(self.dq_ref)
    if self._has_ft_wrench and n > 0:
      payload["ft_wrench"] = np.stack(self.ft_wrench)
    if seam_indices is not None:
      payload["seam_indices"] = np.asarray(seam_indices, dtype=np.int64)

    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp.npz")
    np.savez(tmp, **payload)
    os.replace(tmp, path)
    return path


def save_segments_json(
    path: Path,
    segments_by_arm: dict[str, list[SegmentSpec]],
    *,
    robot: str,
    aborted: bool,
    abort_reason: str = "",
) -> Path:
  """Writes labeled stage windows to segments.json atomically."""
  flat = [seg.to_dict() for segs in segments_by_arm.values() for seg in segs]
  doc = {
      "robot": robot,
      "aborted": bool(aborted),
      "abort_reason": abort_reason,
      "arms": {
          arm: [s.to_dict() for s in segs]
          for arm, segs in segments_by_arm.items()
      },
      "segments": flat,
  }
  path.parent.mkdir(parents=True, exist_ok=True)
  tmp = path.with_suffix(".tmp.json")
  tmp.write_text(json.dumps(doc, indent=2, sort_keys=False) + "\n")
  os.replace(tmp, path)
  return path


def load_telemetry(
    output_dir: Path, arm: str
) -> tuple[dict[str, np.ndarray], dict[str, Any], dict[str, Any]]:
  """Loads <arm>_telemetry.npz (allow_pickle=False) and segments.json."""
  npz_path = output_dir / f"{arm}_telemetry.npz"
  with np.load(npz_path, allow_pickle=False) as z:
    arrays = {k: z[k] for k in z.files}
  meta = json.loads(str(arrays["metadata_json"].item()))
  seg_doc = json.loads((output_dir / "segments.json").read_text())
  return arrays, meta, seg_doc


@dataclass
class RunResult:
  """Summary of a completed or safely-aborted recording session."""

  aborted: bool
  abort_reason: str
  output_dir: Path | None
  npz_paths: dict[str, Path]
  segments_path: Path | None
  samples_per_arm: dict[str, int]
  metadata: dict[str, Any]
  fault_abort: bool = False
  held_on_fault: bool = False


def _is_settled(q_hist: deque[np.ndarray], dq_meas: np.ndarray) -> bool:
  """Hold settling test: |dq| <= 0.015 rad/s AND ptp(q) <= 0.0015 rad (200 ms)."""
  if float(np.max(np.abs(dq_meas))) > 0.015:
    return False
  if len(q_hist) < 2:
    return False
  arr = np.stack(q_hist)
  return float(np.max(np.ptp(arr, axis=0))) <= 0.0015


def _steps_converged(
    rec: ArmRecorder, segs: list[SegmentSpec], tol_rad: float = 0.002
) -> bool:
  """Returns True when step cycles 0 and 1 agree within `tol_rad` RMS."""
  by_cyc: dict[int, list[np.ndarray]] = {0: [], 1: []}
  for s in segs:
    if s.kind == "step" and s.cycle in by_cyc:
      by_cyc[s.cycle].append(np.asarray(rec.q_meas[s.idx0 : s.idx1]))
  if len(by_cyc[0]) < 2 or len(by_cyc[1]) < 2:
    return False
  q0 = np.concatenate(by_cyc[0], axis=0)
  q1 = np.concatenate(by_cyc[1], axis=0)
  n = min(len(q0), len(q1))
  return n >= 4 and float(np.sqrt(np.mean((q1[:n] - q0[:n]) ** 2))) <= tol_rad


def _dynamic_converged(
    rec: ArmRecorder, segs: list[SegmentSpec], dt: float
) -> bool:
  """Returns True when dynamic cycle 1 is well-posed with <5% info gain."""
  dyns = [s for s in segs if s.kind == "dynamic" and s.cycle in (0, 1)]
  if len(dyns) < 2:
    return False

  def _info(slices: list[SegmentSpec]) -> tuple[float, float, float]:
    phis, errs = [], []
    for s in slices:
      qm = np.asarray(rec.q_meas[s.idx0 : s.idx1], dtype=np.float64)
      qc = np.asarray(rec.q_cmd[s.idx0 : s.idx1], dtype=np.float64)
      dq = np.asarray(rec.dq_meas[s.idx0 : s.idx1], dtype=np.float64)
      if len(dq) < 4:
        return (0.0, float("inf"), float("inf"))
      ddq = np.gradient(dq, dt, axis=0)
      phis.append(np.hstack([dq, ddq, np.tanh(dq / 0.02)]))
      errs.append(qm - qc)
    phi = np.vstack(phis)
    phi_n = phi / np.maximum(np.std(phi, axis=0), 1e-6)
    gram = (phi_n.T @ phi_n) / len(phi_n) + 1e-6 * np.eye(phi_n.shape[1])
    _, logdet = np.linalg.slogdet(gram)
    return (
        float(logdet),
        float(np.linalg.cond(gram)),
        float(np.sqrt(np.mean(np.vstack(errs) ** 2))),
    )

  ld0, _, e0 = _info([dyns[0]])
  ld01, cond01, e01 = _info([dyns[0], dyns[1]])
  rel_gain = (ld01 - ld0) / max(abs(ld0), 1.0)
  return cond01 < 1e4 and rel_gain < 0.05 and e01 <= 1.2 * max(e0, 1e-4)


def execute_plan(
    spec: RobotSpec,
    driver: Any,
    plan: ExcitationPlan,
    *,
    output_dir: Path | None = None,
    use_sim: bool = False,
    auto_fold: bool = False,
    safety_config: SafetyConfig | None = None,
    realtime_pacing: bool = True,
    probe_metadata: dict[str, Any] | None = None,
    inject_fault_tick: int | None = None,
) -> RunResult:
  """Executes homing, full excitation recording, and drop-proof park/teardown.

  Handles SIGINT/SIGTERM and any SafetyViolation by issuing a C2 smooth stop
  and returning smoothly to park/folded pose before disabling torque.
  """
  dt = 1.0 / spec.cmd_hz
  active_arms = list(plan.trajectories.keys())
  stop_flag = {"requested": False, "count": 0, "reason": ""}

  def _sig_handler(signum: int, unused_frame: Any) -> None:
    del unused_frame
    stop_flag["requested"] = True
    stop_flag["count"] += 1
    stop_flag["reason"] = f"signal {signum}"

  prev_int = signal.getsignal(signal.SIGINT)
  prev_term = signal.getsignal(signal.SIGTERM)
  try:
    signal.signal(signal.SIGINT, _sig_handler)
    signal.signal(signal.SIGTERM, _sig_handler)
  except ValueError:
    # Non-main thread (e.g. unit test thread).
    prev_int = prev_term = None

  monitors: dict[str, SafetyMonitor] = {}
  recorders: dict[str, ArmRecorder] = {}
  for name in active_arms:
    traj = plan.trajectories[name]
    monitors[name] = SafetyMonitor(
        spec.arms[name],
        compliant=spec.compliant,
        use_sim=use_sim,
        traj_q_min=np.min(traj.q, axis=0),
        traj_q_max=np.max(traj.q, axis=0),
        config=safety_config,
    )
    recorders[name] = ArmRecorder(arm=name, dof=spec.arms[name].dof)

  aborted = False
  abort_reason = ""
  fault_abort = False
  held_on_fault = False
  adaptive_skips: list[str] = []
  t_sim = 0.0
  recorded_segments: dict[str, list[SegmentSpec]] = {
      name: [] for name in active_arms
  }
  recorded_seams: dict[str, list[int]] = {name: [0] for name in active_arms}
  parked = False
  activated = False

  def _pace(t_next_ns: int) -> int:
    t_next_ns += int(round(dt * 1e9))
    if realtime_pacing and not use_sim:
      now_ns = time.perf_counter_ns()
      rem = (t_next_ns - now_ns) * 1e-9
      if rem > 0:
        time.sleep(rem)
      else:
        t_next_ns = now_ns
    return t_next_ns

  def _step_all(
      cmds: dict[str, tuple[np.ndarray, np.ndarray, np.ndarray, bool]],
      *,
      check_safety: bool,
      record: bool,
  ) -> dict[str, Any]:
    nonlocal t_sim
    unpaced_sim = use_sim or not realtime_pacing
    t_obs_ns = int(round(t_sim * 1e9)) if unpaced_sim else time.time_ns()
    states = driver.read_states(active_arms)
    if check_safety:
      for name in active_arms:
        st = states[name]
        q_c, dq_c, _, _ = cmds[name]
        msg = monitors[name].check(t_sim, q_c, dq_c, st.q, st.dq, st.tau_j)
        if msg is not None:
          raise SafetyViolation(msg)
    t_cmd_ns = t_obs_ns if unpaced_sim else time.time_ns()
    driver.send_commands(cmds)
    if record:
      for name in active_arms:
        st = states[name]
        q_c, dq_c, _, _ = cmds[name]
        recorders[name].append(
            t_s=t_sim,
            q_cmd=q_c,
            q_meas=st.q,
            dq_meas=st.dq,
            tau_j=st.tau_j,
            tau_j_d=st.tau_j_d,
            q_ref=q_c,
            dq_ref=dq_c,
            t_obs_ns=t_obs_ns,
            t_cmd_ns=t_cmd_ns,
            ft_wrench=st.ft_wrench,
        )
    t_sim += dt
    return states

  def _blend_arms(
      targets: dict[str, np.ndarray],
      *,
      max_speed: float = 0.35,
      check_safety: bool = True,
      allow_first_interrupt: bool = True,
  ) -> None:
    states = driver.read_states(active_arms)
    blends: dict[str, tuple[np.ndarray, np.ndarray, np.ndarray]] = {}
    max_len = 0
    for name in active_arms:
      arm = spec.arms[name]
      q0 = states[name].q
      q1 = targets[name]
      if check_safety:
        # Real arms resting in a folded cradle can read ~0.01 rad past q_min.
        monitors[name].update_box(
            np.minimum(q0, q1),
            np.maximum(q0, q1),
            allow_cradle_pad=0.03,
        )
      q_b, dq_b, ddq_b = quintic_blend(
          q0,
          q1,
          dt,
          np.minimum(arm.dq_max, max_speed),
          np.minimum(arm.ddq_max, 1.5),
          min_dur=0.40,
      )
      blends[name] = (q_b, dq_b, ddq_b)
      max_len = max(max_len, len(q_b))
    t_next = time.perf_counter_ns()
    for k in range(max_len):
      if allow_first_interrupt and stop_flag["requested"]:
        raise SafetyViolation(
            f"Interrupted during blend: {stop_flag['reason']}"
        )
      if not allow_first_interrupt and stop_flag["count"] >= 2:
        raise SafetyViolation(
            f"Hard interrupt during park: {stop_flag['reason']}"
        )
      cmds = {}
      for name in active_arms:
        q_b, dq_b, ddq_b = blends[name]
        idx = min(k, len(q_b) - 1)
        cmds[name] = (q_b[idx], dq_b[idx], ddq_b[idx], True)
      _step_all(cmds, check_safety=check_safety, record=False)
      t_next = _pace(t_next)

  def _hold_until_released(
      hold_cmds: dict[str, tuple[np.ndarray, np.ndarray, np.ndarray, bool]],
  ) -> bool:
    """Holds stopped pose under torque until operator confirms release.

    Returns True if caller should skip `driver.idle()` (simulation / mock
    non-blocking fault test), False if operator signaled release and teardown
    should now idle/close cleanly.
    """
    nonlocal parked, held_on_fault
    if use_sim:
      held_on_fault = True
      parked = True
      return True
    entry_sig = stop_flag["count"]
    is_tty = (
        os.name != "nt"
        and sys.stdin is not None
        and hasattr(sys.stdin, "isatty")
        and sys.stdin.isatty()
    )
    if is_tty:
      print(
          "\nSAFETY FAULT ABORT: holding stopped pose under torque. "
          "Physically support/secure the arm, then press Enter to release "
          "torque...",
          file=sys.stderr,
          flush=True,
      )
    else:
      print(
          "\nSAFETY FAULT ABORT (non-interactive): holding stopped pose under "
          "torque in-process to prevent process exit from dropping the arm. "
          "Secure the arm, then send SIGINT/SIGTERM to release torque.",
          file=sys.stderr,
          flush=True,
      )
    t_hold = time.perf_counter_ns()
    while stop_flag["count"] <= entry_sig and stop_flag["count"] < 2:
      _step_all(hold_cmds, check_safety=False, record=False)
      if is_tty:
        ready, _, _ = select.select([sys.stdin], [], [], 0.0)
        if ready:
          sys.stdin.readline()
          break
      t_hold = _pace(t_hold)
    held_on_fault = True
    parked = True
    return False

  def _smooth_stop_and_park() -> None:
    nonlocal aborted, abort_reason, fault_abort, parked, held_on_fault
    if parked:
      return
    hold_torque = False
    try:
      if not activated:
        return
      states = driver.read_states(active_arms)
      for name in active_arms:
        st = states[name]
        if not (np.all(np.isfinite(st.q)) and np.all(np.isfinite(st.dq))):
          raise SafetyViolation(
              f"{name}: non-finite state during teardown; skipping motion"
          )
      stops = {
          name: smooth_stop_profile(
              states[name].q, states[name].dq, dt, spec.arms[name]
          )
          for name in active_arms
      }
      n_stop = max(len(v[0]) for v in stops.values())
      t_next = time.perf_counter_ns()
      for k in range(n_stop):
        if stop_flag["count"] >= 2:
          raise SafetyViolation("Second signal received during smooth stop")
        cmds = {}
        for name in active_arms:
          q_s, dq_s, ddq_s = stops[name]
          idx = min(k, len(q_s) - 1)
          cmds[name] = (q_s[idx], dq_s[idx], ddq_s[idx], False)
        _step_all(cmds, check_safety=False, record=False)
        t_next = _pace(t_next)

      # After a safety/hardware fault (torque, collision, tracking, ringing),
      # stop and hold in place under torque rather than driving blind back to
      # park_q OR releasing torque mid-air via driver.idle()/close().
      if fault_abort:
        hold_cmds = {
            name: (
                stops[name][0][-1].copy(),
                np.zeros(spec.arms[name].dof, dtype=np.float64),
                np.zeros(spec.arms[name].dof, dtype=np.float64),
                False,
            )
            for name in active_arms
        }
        hold_torque = _hold_until_released(hold_cmds)
        return

      park_targets = {}
      for name in active_arms:
        arm = spec.arms[name]
        if auto_fold and arm.folded_q is not None:
          park_targets[name] = arm.folded_q
        else:
          park_targets[name] = arm.park_q
      # Keep torque/tracking/speed/ringing safety guards active during park.
      try:
        _blend_arms(
            park_targets,
            max_speed=0.30,
            check_safety=True,
            allow_first_interrupt=False,
        )
        parked = True
      except SafetyViolation as park_exc:
        aborted = True
        fault_abort = True
        msg = str(park_exc) or park_exc.__class__.__name__
        abort_reason = (
            f"{abort_reason}; mid-park: {msg}" if abort_reason else msg
        )
        try:
          cur_states = driver.read_states(active_arms)
          if all(
              np.all(np.isfinite(cur_states[n].q))
              and np.all(np.isfinite(cur_states[n].dq))
              for n in active_arms
          ):
            park_stops = {
                name: smooth_stop_profile(
                    cur_states[name].q, cur_states[name].dq, dt, spec.arms[name]
                )
                for name in active_arms
            }
            n_pstop = max(len(v[0]) for v in park_stops.values())
            t_ps = time.perf_counter_ns()
            for k in range(n_pstop):
              if stop_flag["count"] >= 2:
                break
              p_cmds = {
                  name: (
                      park_stops[name][0][min(k, len(park_stops[name][0]) - 1)],
                      park_stops[name][1][min(k, len(park_stops[name][1]) - 1)],
                      park_stops[name][2][min(k, len(park_stops[name][2]) - 1)],
                      False,
                  )
                  for name in active_arms
              }
              _step_all(p_cmds, check_safety=False, record=False)
              t_ps = _pace(t_ps)
            hold_cmds = {
                name: (
                    park_stops[name][0][-1].copy(),
                    np.zeros(spec.arms[name].dof, dtype=np.float64),
                    np.zeros(spec.arms[name].dof, dtype=np.float64),
                    False,
                )
                for name in active_arms
            }
          else:
            hold_cmds = {
                name: (
                    stops[name][0][-1].copy(),
                    np.zeros(spec.arms[name].dof, dtype=np.float64),
                    np.zeros(spec.arms[name].dof, dtype=np.float64),
                    False,
                )
                for name in active_arms
            }
        except Exception:  # pylint: disable=broad-exception-caught
          hold_cmds = {
              name: (
                  stops[name][0][-1].copy(),
                  np.zeros(spec.arms[name].dof, dtype=np.float64),
                  np.zeros(spec.arms[name].dof, dtype=np.float64),
                  False,
              )
              for name in active_arms
          }
        hold_torque = _hold_until_released(hold_cmds)
        return
    except Exception as exc:  # pylint: disable=broad-exception-caught
      aborted = True
      msg = str(exc) or exc.__class__.__name__
      abort_reason = f"{abort_reason}; teardown: {msg}" if abort_reason else msg
    finally:
      if not hold_torque:
        driver.idle()

  try:
    driver.activate(active_arms, plan.folded_arms)
    activated = True

    # Homing to home_q with real-time safety envelope active.
    home_targets = {name: spec.arms[name].home_q for name in active_arms}
    _blend_arms(home_targets, max_speed=0.35, check_safety=True)

    # First-command jump guard (critical on position-only CAN arms like YAM).
    states0 = driver.read_states(active_arms)
    for name in active_arms:
      q0_cmd = plan.trajectories[name].q[0]
      jump = float(np.max(np.abs(q0_cmd - states0[name].q)))
      if jump > max(spec.max_first_cmd_jump_rad, 0.08 if use_sim else 0.05):
        raise SafetyViolation(
            f"{name}: first command jump {jump:.3f} rad exceeds guard"
        )
      # Restore full excitation trajectory box for playback.
      traj = plan.trajectories[name]
      monitors[name].update_box(np.min(traj.q, axis=0), np.max(traj.q, axis=0))

    if hasattr(driver, "set_clearance_monitoring"):
      driver.set_clearance_monitoring(True)

    # Build lookup of hold-segment end indices so we can verify settling live.
    primary = active_arms[0]
    n_ticks = len(plan.trajectories[primary].t)
    seg_by_start: dict[int, list[SegmentSpec]] = {}
    seg_by_end: dict[int, list[SegmentSpec]] = {}
    for seg in plan.trajectories[primary].segments:
      seg_by_start.setdefault(seg.idx0, []).append(seg)
      seg_by_end.setdefault(seg.idx1 - 1, []).append(seg)

    settle_win_ticks = max(2, int(round(0.20 / dt)))
    q_hist: dict[str, deque[np.ndarray]] = {
        name: deque(maxlen=settle_win_ticks) for name in active_arms
    }
    active_seg_start_rec: dict[int, int] = {}
    seam_set = set(int(x) for x in plan.trajectories[primary].seam_indices)
    next_stage_start: dict[str, int] = {}
    all_primary_segs = plan.trajectories[primary].segments
    for idx_seg, seg in enumerate(all_primary_segs):
      if (
          idx_seg + 1 < len(all_primary_segs)
          and all_primary_segs[idx_seg + 1].kind != seg.kind
      ):
        next_stage_start[seg.kind] = all_primary_segs[idx_seg + 1].idx0
    t_next = time.perf_counter_ns()

    k = 0
    while k < n_ticks:
      if stop_flag["requested"]:
        raise SafetyViolation(f"Interrupted: {stop_flag['reason']}")

      if k in seg_by_start:
        for seg in seg_by_start[k]:
          active_seg_start_rec[id(seg)] = len(recorders[primary].t)

      cmds = {}
      for name in active_arms:
        traj = plan.trajectories[name]
        q_c = traj.q[k].copy()
        dq_c = traj.dq[k].copy()
        ddq_c = traj.ddq[k].copy()
        if inject_fault_tick is not None and k == inject_fault_tick:
          # Deterministic fault injection hook for safety-abort verification.
          q_c = q_c + 0.50
        cmds[name] = (q_c, dq_c, ddq_c, bool(traj.feedforward[k]))

      states = _step_all(cmds, check_safety=True, record=True)
      for name in active_arms:
        q_hist[name].append(states[name].q.copy())
      t_next = _pace(t_next)

      jump_to: int | None = None
      # At the end of a hold segment, extend up to 1.5 s if not yet settled.
      if k in seg_by_end:
        for seg in seg_by_end[k]:
          if id(seg) not in active_seg_start_rec:
            # Skip segments whose start was bypassed by an adaptive seam jump.
            continue
          if seg.kind == "hold":
            max_extra = int(round(1.5 / dt))
            extra = 0
            while extra < max_extra and not all(
                _is_settled(q_hist[n], states[n].dq) for n in active_arms
            ):
              if stop_flag["requested"]:
                raise SafetyViolation(f"Interrupted: {stop_flag['reason']}")
              hold_cmds = {
                  n: (
                      plan.trajectories[n].q[k],
                      np.zeros(spec.arms[n].dof),
                      np.zeros(spec.arms[n].dof),
                      bool(plan.trajectories[n].feedforward[k]),
                  )
                  for n in active_arms
              }
              states = _step_all(hold_cmds, check_safety=True, record=True)
              for n in active_arms:
                q_hist[n].append(states[n].q.copy())
              extra += 1
              t_next = _pace(t_next)

          rec_i0 = active_seg_start_rec.pop(id(seg), 0)
          rec_i1 = len(recorders[primary].t)
          t0 = recorders[primary].t[rec_i0]
          t1 = recorders[primary].t[rec_i1 - 1]
          for name in active_arms:
            recorded_segments[name].append(
                SegmentSpec(
                    arm=name,
                    kind=seg.kind,
                    idx0=rec_i0,
                    idx1=rec_i1,
                    t0=t0,
                    t1=t1,
                    pose=seg.pose,
                    speed=seg.speed,
                    direction=seg.direction,
                    after_dwell=seg.after_dwell,
                    cycle=seg.cycle,
                    feedforward=seg.feedforward,
                )
            )

          # Adaptive early-exit at rest seams after 2 converged cycles.
          skip_kind: str | None = None
          if (
              seg.kind == "step"
              and seg.direction == "-"
              and seg.cycle == 1
              and all(
                  _steps_converged(recorders[n], recorded_segments[n])
                  for n in active_arms
              )
          ):
            skip_kind = "step"
          elif (
              seg.kind == "dynamic"
              and seg.cycle == 1
              and all(
                  _dynamic_converged(recorders[n], recorded_segments[n], dt)
                  for n in active_arms
              )
          ):
            skip_kind = "dynamic"

          if skip_kind is not None:
            cand = next_stage_start.get(skip_kind, n_ticks)
            if k + 1 < cand < n_ticks and all(
                np.max(
                    np.abs(
                        plan.trajectories[n].q[cand] - plan.trajectories[n].q[k]
                    )
                )
                <= 1e-3
                and np.max(np.abs(plan.trajectories[n].dq[cand])) <= 1e-3
                for n in active_arms
            ):
              jump_to = cand
              adaptive_skips.append(f"{skip_kind}:cycle>=2")

      if k in seam_set:
        rec_idx = len(recorders[primary].t) - 1
        for name in active_arms:
          recorded_seams[name].append(rec_idx)

      if jump_to is not None:
        # Discard any skipped-cycle segments that started at the seam tick k.
        active_seg_start_rec.clear()
        k = jump_to
      else:
        k += 1

  except (SafetyViolation, KeyboardInterrupt, Exception) as exc:
    aborted = True
    abort_reason = str(exc) or exc.__class__.__name__
    is_clean_signal = isinstance(exc, KeyboardInterrupt) or (
        stop_flag["requested"] and abort_reason.startswith("Interrupted")
    )
    fault_abort = not is_clean_signal
  finally:
    if hasattr(driver, "set_clearance_monitoring"):
      driver.set_clearance_monitoring(False)
    _smooth_stop_and_park()
    if prev_int is not None:
      signal.signal(signal.SIGINT, prev_int)
    if prev_term is not None:
      signal.signal(signal.SIGTERM, prev_term)

  meta: dict[str, Any] = {
      "spec": spec.to_metadata(),
      "probe": probe_metadata or {},
      "plan": {
          "cmd_hz": plan.cmd_hz,
          "speed_scale": plan.speed_scale,
          "acc_cap": plan.acc_cap,
          "active_arms": active_arms,
          "folded_arms": {k: v.tolist() for k, v in plan.folded_arms.items()},
      },
      "use_sim": bool(use_sim),
      "auto_fold": bool(auto_fold),
      "aborted": bool(aborted),
      "abort_reason": abort_reason,
      "fault_abort": bool(fault_abort),
      "held_on_fault": bool(held_on_fault),
      "adaptive_skips": adaptive_skips,
  }

  npz_paths: dict[str, Path] = {}
  seg_path: Path | None = None
  if output_dir is not None:
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    for name in active_arms:
      arm_meta = dict(meta)
      arm_meta["arm"] = name
      npz_paths[name] = recorders[name].save_npz(
          output_dir / f"{name}_telemetry.npz",
          metadata=arm_meta,
          aborted=aborted,
          seam_indices=np.array(
              sorted(set(recorded_seams[name])), dtype=np.int64
          ),
      )
    seg_path = save_segments_json(
        output_dir / "segments.json",
        recorded_segments,
        robot=spec.name,
        aborted=aborted,
        abort_reason=abort_reason,
    )

  return RunResult(
      aborted=aborted,
      abort_reason=abort_reason,
      output_dir=output_dir,
      npz_paths=npz_paths,
      segments_path=seg_path,
      samples_per_arm={n: len(recorders[n].t) for n in active_arms},
      metadata=meta,
      fault_abort=bool(fault_abort),
      held_on_fault=bool(held_on_fault),
  )
