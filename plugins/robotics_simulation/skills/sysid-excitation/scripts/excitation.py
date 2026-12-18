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
"""Five-stage orthogonal rest-to-rest SysID excitation generator.

Stages (all rest-to-rest, C2 quintic-connected, inside padded limits):
  1. hold: 3 compact neutral wrist-tilt poses + 1 loaded excursion pose,
     each approached from + and - (+/-0.03 rad nudge) and held 1.0 s to clear
     structural flex settling.
  2. pass: all-joint out-and-back line passes at 3 nominal speeds
     (0.03, 0.15, 0.55 rad/s) centered on pose 0 (neutral), plus 1 gentle
     loaded excursion (pose 1, medium speed). Slowest pass starts after a
     >= 0.55 s dwell with extra breakaway travel (2 * 0.8 Nm / kp). Uses
     C2 S-curve speed ramps (>= 0.35 s, lengthened for soft joints).
  3. step: simultaneous acceleration-limited quintic step (0.03 rad away
     from nearer limit), 0.6 s hold, step back, 3 cycles.
  4. dynamic: rest-to-rest C2 flat-top windowed disjoint odd-harmonic
     multi-sine (~6 s) with velocity-balanced weights and minimum inter-joint
     velocity correlation phases plus a bounded ~1.8 s up-chirp tail (to
     2.2 Hz), 3 cycles with rotated phases.
  5. validation + repeat: distinct held-out periodic multi-sine (~5 s)
     played identically twice back-to-back.
  6. feedback_only (optional, feed-forward arms): gentle ~4 s multi-sine with
     feed-forward disabled.
"""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Any

import numpy as np
from specs import ArmSpec, RobotSpec

# Peak derivatives of C2 quintic s(u) = 10u^3 - 15u^4 + 6u^5 on [0, 1].
_QUINTIC_MAX_VEL = 1.875
_QUINTIC_MAX_ACC = 10.0 / math.sqrt(3.0)  # ~5.77350269

# Nominal pass speeds in rad/s (clamped per-robot by dq_cap).
PASS_SPEEDS_RAD_S = (0.03, 0.15, 0.55)


@dataclass
class SegmentSpec:
  """Metadata label for one excitation segment window.

  Attributes:
    arm: Arm name ('left', 'right', 'arm').
    kind: Stage name ('hold', 'pass', 'step', 'dynamic', 'validation', 'repeat',
      'feedback_only').
    idx0: Inclusive start sample index in the command trajectory.
    idx1: Exclusive end sample index in the command trajectory.
    t0: Start time in seconds.
    t1: End time in seconds.
    pose: Pose index (0=neutral, 1=loaded excursion).
    speed: Nominal speed in rad/s (nonzero for 'pass', else 0.0).
    direction: Motion or approach direction ('+', '-', or 'none').
    after_dwell: True when preceded by a >= 0.55 s rest dwell (breakaway).
    cycle: Cycle / pose-variant index (0-based).
    feedforward: Whether vel/acc feed-forward is enabled during this segment.
  """

  arm: str
  kind: str
  idx0: int
  idx1: int
  t0: float
  t1: float
  pose: int = 0
  speed: float = 0.0
  direction: str = "none"
  after_dwell: bool = False
  cycle: int = 0
  feedforward: bool = True

  def to_dict(self) -> dict[str, Any]:
    return {
        "arm": self.arm,
        "kind": self.kind,
        "idx0": int(self.idx0),
        "idx1": int(self.idx1),
        "t0": round(float(self.t0), 6),
        "t1": round(float(self.t1), 6),
        "pose": int(self.pose),
        "speed": round(float(self.speed), 6),
        "direction": self.direction,
        "after_dwell": bool(self.after_dwell),
        "cycle": int(self.cycle),
        "feedforward": bool(self.feedforward),
    }


@dataclass
class ArmTrajectory:
  """Full rest-to-rest excitation trajectory for one arm.

  Attributes:
    arm: Arm name.
    dt: Command period in seconds.
    t: Time vector in seconds, shape (N,).
    q: Command joint positions in rad, shape (N, D).
    dq: Reference joint velocities in rad/s, shape (N, D).
    ddq: Reference joint accelerations in rad/s^2, shape (N, D).
    feedforward: Per-tick boolean enabling vel/acc feed-forward, shape (N,).
    segments: Labeled stage/sub-stage windows.
    seam_indices: Sample indices where rest-to-rest blocks join.
  """

  arm: str
  dt: float
  t: np.ndarray
  q: np.ndarray
  dq: np.ndarray
  ddq: np.ndarray
  feedforward: np.ndarray
  segments: list[SegmentSpec]
  seam_indices: np.ndarray

  @property
  def duration_s(self) -> float:
    return float(self.t[-1] - self.t[0]) if self.t.size else 0.0


@dataclass
class ExcitationPlan:
  """Complete multi-arm SysID excitation plan.

  Attributes:
    robot: Platform name.
    cmd_hz: Command rate in Hz.
    speed_scale: Applied speed multiplier.
    acc_cap: Optional global acceleration cap override in rad/s^2 (None uses
      each arm's per-joint ddq_max).
    trajectories: Mapping of active arm name -> ArmTrajectory.
    folded_arms: Mapping of inactive arm name -> folded joint pose.
  """

  robot: str
  cmd_hz: float
  speed_scale: float
  acc_cap: float | None
  trajectories: dict[str, ArmTrajectory]
  folded_arms: dict[str, np.ndarray]

  def summary_lines(self, spec: RobotSpec) -> list[str]:
    """Formats a human-readable stage plan and peak % limit summary."""
    acc_str = (
        f"{self.acc_cap:.2f} rad/s^2"
        if self.acc_cap is not None
        else "per-joint ddq_max"
    )
    lines = [
        f"SysID Plan: robot={self.robot} arms={list(self.trajectories)} "
        f"cmd_hz={self.cmd_hz:.1f} speed_scale={self.speed_scale:.2f} "
        f"acc_cap={acc_str}"
    ]
    if self.folded_arms:
      lines.append(f"  Folded inactive arms: {list(self.folded_arms)}")
    for arm_name, traj in self.trajectories.items():
      arm = spec.arms[arm_name]
      span = np.maximum(arm.q_max - arm.q_min, 1e-6)
      margin_min = float(
          np.min(np.minimum(traj.q - arm.q_min, arm.q_max - traj.q))
      )
      range_pct = 100.0 * float(
          np.max((np.max(traj.q, axis=0) - np.min(traj.q, axis=0)) / span)
      )
      dq_pct = 100.0 * float(np.max(np.abs(traj.dq) / arm.dq_max))
      ddq_cap = (
          arm.ddq_max
          if self.acc_cap is None
          else np.minimum(arm.ddq_max, self.acc_cap)
      )
      ddq_pct = 100.0 * float(np.max(np.abs(traj.ddq) / ddq_cap))
      lines.append(
          f"  Arm '{arm_name}': {traj.duration_s:.1f} s ({len(traj.t)} ticks, "
          f"{len(traj.segments)} labeled segments) | "
          f"peak range={range_pct:.1f}%, vel={dq_pct:.1f}%, "
          f"acc={ddq_pct:.1f}%, min_limit_margin={margin_min:.3f} rad"
      )
      stage_counts: dict[str, tuple[int, float, float, float]] = {}
      for seg in traj.segments:
        seg_q = traj.q[seg.idx0 : seg.idx1]
        seg_dq = traj.dq[seg.idx0 : seg.idx1]
        min_ptp = float(np.min(np.ptp(seg_q, axis=0))) if seg_q.size else 0.0
        min_dq = (
            float(np.min(np.max(np.abs(seg_dq), axis=0)))
            if seg_dq.size
            else 0.0
        )
        cnt, dur, prev_ptp, prev_dq = stage_counts.get(
            seg.kind, (0, 0.0, 0.0, 0.0)
        )
        stage_counts[seg.kind] = (
            cnt + 1,
            dur + (seg.t1 - seg.t0),
            max(prev_ptp, min_ptp),
            max(prev_dq, min_dq),
        )
      for kind, (cnt, dur, min_ptp, min_dq) in stage_counts.items():
        lines.append(
            f"    - {kind:10s}: {cnt:2d} windows, {dur:5.2f} s"
            f" (min_joint_ptp={min_ptp:.3f} rad, min_joint_dq={min_dq:.2f}"
            " rad/s)"
        )
    return lines


def quintic_blend(
    q0: np.ndarray,
    q1: np.ndarray,
    dt: float,
    dq_cap: np.ndarray,
    ddq_cap: np.ndarray,
    min_dur: float = 0.25,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
  """Generates a C2 rest-to-rest quintic blend from q0 to q1."""
  q0 = np.asarray(q0, dtype=np.float64)
  q1 = np.asarray(q1, dtype=np.float64)
  diff = q1 - q0
  abs_diff = np.abs(diff)
  if float(np.max(abs_diff)) < 1e-12:
    n = max(2, int(round(min_dur / dt))) + 1
    z = np.zeros((n, q0.size), dtype=np.float64)
    return np.repeat(q0[None, :], n, axis=0), z, z.copy()

  # 5% headroom ensures discrete finite differences stay strictly under caps.
  t_vel = float(np.max(_QUINTIC_MAX_VEL * abs_diff / np.maximum(dq_cap, 1e-6)))
  t_acc = float(
      np.max(np.sqrt(_QUINTIC_MAX_ACC * abs_diff / np.maximum(ddq_cap, 1e-6)))
  )
  dur = max(min_dur, 1.05 * t_vel, 1.05 * t_acc)
  n = max(2, int(math.ceil(dur / dt)))
  t_real = n * dt
  u = np.linspace(0.0, 1.0, n + 1)
  s = 10.0 * u**3 - 15.0 * u**4 + 6.0 * u**5
  ds = (30.0 * u**2 - 60.0 * u**3 + 30.0 * u**4) / t_real
  dds = (60.0 * u - 180.0 * u**2 + 120.0 * u**3) / (t_real**2)
  q = q0[None, :] + s[:, None] * diff[None, :]
  dq = ds[:, None] * diff[None, :]
  ddq = dds[:, None] * diff[None, :]
  dq[0] = dq[-1] = 0.0
  ddq[0] = ddq[-1] = 0.0
  return q, dq, ddq


def _hold_block(
    q_pose: np.ndarray, dur_s: float, dt: float
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
  n = max(2, int(round(dur_s / dt))) + 1
  z = np.zeros((n, q_pose.size), dtype=np.float64)
  return np.repeat(q_pose[None, :], n, axis=0), z, z.copy()


def _scurve_1d(
    dist: float,
    speed: float,
    t_ramp: float,
    dt: float,
    ddq_cap_j: float,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, float]:
  """1-DOF C2 S-curve from 0 to dist >= 0 at target speed."""
  if dist < 1e-9:
    n_min = max(2, int(round(0.2 / dt))) + 1
    z = np.zeros(n_min, dtype=np.float64)
    return z, z.copy(), z.copy(), 0.0

  tr = max(t_ramp, 1.05 * _QUINTIC_MAX_VEL * speed / max(ddq_cap_j, 1e-6))
  v_eff = min(speed, dist / (tr + 0.15))
  d_ramps = v_eff * tr
  t_cruise = max(0.0, (dist - d_ramps) / max(v_eff, 1e-9))

  n_ramp = max(2, int(math.ceil(tr / dt)))
  t_r = n_ramp * dt
  n_cruise = max(1, int(math.ceil(t_cruise / dt)))
  t_c = n_cruise * dt
  v_eff = dist / (t_r + t_c)

  u = np.linspace(0.0, 1.0, n_ramp + 1)
  p_up = v_eff * t_r * (2.5 * u**4 - 3.0 * u**5 + 1.0 * u**6)
  v_up = v_eff * (10.0 * u**3 - 15.0 * u**4 + 6.0 * u**5)
  a_up = (v_eff / t_r) * (30.0 * u**2 - 60.0 * u**3 + 30.0 * u**4)

  tc_grid = np.arange(1, n_cruise + 1) * dt
  p_cr = p_up[-1] + v_eff * tc_grid
  v_cr = np.full(n_cruise, v_eff)
  a_cr = np.zeros(n_cruise)

  u_dn = u[1:]
  p_dn = p_cr[-1] + v_eff * t_r * (
      u_dn - 2.5 * u_dn**4 + 3.0 * u_dn**5 - 1.0 * u_dn**6
  )
  v_dn = v_eff * (1.0 - (10.0 * u_dn**3 - 15.0 * u_dn**4 + 6.0 * u_dn**5))
  a_dn = -(v_eff / t_r) * (30.0 * u_dn**2 - 60.0 * u_dn**3 + 30.0 * u_dn**4)

  p = np.concatenate([p_up, p_cr, p_dn])
  v = np.concatenate([v_up, v_cr, v_dn])
  a = np.concatenate([a_up, a_cr, a_dn])
  p[-1] = dist
  v[0] = v[-1] = 0.0
  a[0] = a[-1] = 0.0
  return p, v, a, float(v_eff)


def scurve_pass(
    q_start: np.ndarray,
    q_end: np.ndarray,
    speed: float,
    t_ramp: float,
    dt: float,
    ddq_cap: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, float]:
  """Independent per-joint C2 S-curve pass at target joint speed.

  Each joint executes its own C2 quintic-ramped S-curve at `speed` (subject to
  its own `ddq_cap[j]` and travel distance) so shorter-travel joints are not
  artificially slowed down by longer-travel joints; joints that finish early
  hold smoothly at rest at `q_end[j]` until the longest joint completes.
  """
  diff = q_end - q_start
  if float(np.max(np.abs(diff))) < 1e-9:
    q, dq, ddq = _hold_block(q_start, 0.2, dt)
    return q, dq, ddq, 0.0

  dof = q_start.size
  profiles = []
  v_effs = []
  for j in range(dof):
    dist_j = abs(float(diff[j]))
    sgn_j = 1.0 if diff[j] >= 0.0 else -1.0
    p_j, v_j, a_j, ve_j = _scurve_1d(
        dist_j, speed, t_ramp, dt, float(ddq_cap[j])
    )
    profiles.append((sgn_j, p_j, v_j, a_j))
    if dist_j >= 1e-9:
      v_effs.append(ve_j)

  n_max = max(len(p_j) for _, p_j, _, _ in profiles)
  q = np.empty((n_max, dof), dtype=np.float64)
  dq = np.zeros((n_max, dof), dtype=np.float64)
  ddq = np.zeros((n_max, dof), dtype=np.float64)
  for j, (sgn_j, p_j, v_j, a_j) in enumerate(profiles):
    nj = len(p_j)
    q[:nj, j] = q_start[j] + sgn_j * p_j
    q[nj:, j] = q_end[j]
    dq[:nj, j] = sgn_j * v_j
    ddq[:nj, j] = sgn_j * a_j
  return q, dq, ddq, float(max(v_effs) if v_effs else 0.0)


def _flat_top_c2_window(
    t: np.ndarray, dur: float, ramp_frac: float = 0.15
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
  """C2-zero quintic-tapered flat-top window and its exact 1st/2nd derivatives.

  Ramps smoothly from 0 -> 1 over the first `tr` seconds, holds 1.0 across the
  middle plateau (giving ~1.6x higher RMS velocity/acceleration at the same
  peak angle than sin^3), and ramps smoothly back 1 -> 0 over the last `tr` s.
  """
  tr = max(0.35, min(0.30 * dur, ramp_frac * dur))
  w = np.ones_like(t, dtype=np.float64)
  dw = np.zeros_like(t, dtype=np.float64)
  ddw = np.zeros_like(t, dtype=np.float64)

  m_up = t < tr
  u = t[m_up] / tr
  w[m_up] = 10.0 * u**3 - 15.0 * u**4 + 6.0 * u**5
  dw[m_up] = (30.0 * u**2 - 60.0 * u**3 + 30.0 * u**4) / tr
  ddw[m_up] = (60.0 * u - 180.0 * u**2 + 120.0 * u**3) / (tr**2)

  m_dn = t > (dur - tr)
  u2 = (dur - t[m_dn]) / tr
  w[m_dn] = 10.0 * u2**3 - 15.0 * u2**4 + 6.0 * u2**5
  dw[m_dn] = -(30.0 * u2**2 - 60.0 * u2**3 + 30.0 * u2**4) / tr
  ddw[m_dn] = (60.0 * u2 - 180.0 * u2**2 + 120.0 * u2**3) / (tr**2)

  w[0] = w[-1] = 0.0
  dw[0] = dw[-1] = 0.0
  ddw[0] = ddw[-1] = 0.0
  return w, dw, ddw


def _eval_windowed_multisine(
    t: np.ndarray,
    dur: float,
    harmonics: np.ndarray,
    phases: np.ndarray,
    weights: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
  """Evaluates C2 flat-top-windowed per-joint multi-sine and exact dq, ddq."""
  w, dw, ddw = _flat_top_c2_window(t, dur)
  dof = harmonics.shape[0]
  raw = np.zeros((t.size, dof), dtype=np.float64)
  draw = np.zeros_like(raw)
  ddraw = np.zeros_like(raw)
  om0 = 2.0 * math.pi / dur
  for j in range(dof):
    for m in range(harmonics.shape[1]):
      om = om0 * float(harmonics[j, m])
      amp = float(weights[j, m])
      ang = om * t + float(phases[j, m])
      sn = np.sin(ang)
      cs = np.cos(ang)
      raw[:, j] += amp * sn
      draw[:, j] += amp * om * cs
      ddraw[:, j] -= amp * (om**2) * sn

  q = w[:, None] * raw
  dq = dw[:, None] * raw + w[:, None] * draw
  ddq = ddw[:, None] * raw + 2.0 * dw[:, None] * draw + w[:, None] * ddraw
  q[0] = q[-1] = 0.0
  dq[0] = dq[-1] = 0.0
  ddq[0] = ddq[-1] = 0.0
  return q, dq, ddq


def _select_low_corr_phases(
    t: np.ndarray,
    dur: float,
    harmonics: np.ndarray,
    weights: np.ndarray,
    seed: int = 42,
    trials: int = 48,
) -> np.ndarray:
  """Selects phases minimizing max inter-joint velocity correlation + crest."""
  rng = np.random.default_rng(seed)
  dof, n_h = harmonics.shape
  best_score = float("inf")
  best_phi = np.zeros((dof, n_h), dtype=np.float64)
  # Subsample time grid for fast phase search.
  step = max(1, t.size // 200)
  ts = t[::step]
  if ts[-1] != t[-1]:
    ts = np.append(ts, t[-1])

  for _ in range(trials):
    phi = rng.uniform(0.0, 2.0 * math.pi, size=(dof, n_h))
    q, dq, _ = _eval_windowed_multisine(ts, dur, harmonics, phi, weights)
    if dof > 1:
      std = np.std(dq, axis=0)
      if np.any(std < 1e-9):
        continue
      corr = np.corrcoef(dq.T)
      np.fill_diagonal(corr, 0.0)
      max_corr = float(np.max(np.abs(corr)))
    else:
      max_corr = 0.0
    rms = np.sqrt(np.mean(q**2, axis=0)) + 1e-9
    crest = float(np.mean(np.max(np.abs(q), axis=0) / rms))
    score = max_corr + 0.05 * crest
    if score < best_score:
      best_score = score
      best_phi = phi
  return best_phi


def _scale_to_limits(
    q_delta: np.ndarray,
    dq: np.ndarray,
    ddq: np.ndarray,
    room_lo: np.ndarray,
    room_hi: np.ndarray,
    amp_cap: np.ndarray,
    dq_cap: np.ndarray,
    ddq_cap: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
  """Scales each joint's delta trajectory strictly inside pos/vel/acc caps."""
  dof = q_delta.shape[1]
  scales = np.ones(dof, dtype=np.float64)
  for j in range(dof):
    pos_max = float(np.max(q_delta[:, j]))
    neg_max = float(np.max(-q_delta[:, j]))
    abs_max = max(pos_max, neg_max)
    # Allow scaling UP as well as down so joints with smaller raw weights still
    # fill their safe position/velocity/acceleration envelope.
    s = float("inf")
    if abs_max > 1e-12:
      s = min(s, float(amp_cap[j]) / abs_max)
    if pos_max > 1e-12:
      s = min(s, 0.96 * float(room_hi[j]) / pos_max)
    if neg_max > 1e-12:
      s = min(s, 0.96 * float(room_lo[j]) / neg_max)
    v_max = float(np.max(np.abs(dq[:, j])))
    if v_max > 1e-12:
      s = min(s, 0.92 * float(dq_cap[j]) / v_max)
    a_max = float(np.max(np.abs(ddq[:, j])))
    if a_max > 1e-12:
      s = min(s, 0.92 * float(ddq_cap[j]) / a_max)
    scales[j] = 0.0 if not math.isfinite(s) else max(0.0, s)
  return (
      q_delta * scales[None, :],
      dq * scales[None, :],
      ddq * scales[None, :],
  )


def _windowed_up_chirp(
    dur: float,
    dt: float,
    dof: int,
    f0: float,
    f1: float,
    phase_offset: float,
    room_lo: np.ndarray,
    room_hi: np.ndarray,
    amp_cap: np.ndarray,
    dq_cap: np.ndarray,
    ddq_cap: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
  """Bounded C2 flat-top-windowed multi-joint up-chirp tail."""
  n = max(4, int(round(dur / dt)))
  t = np.linspace(0.0, n * dt, n + 1)
  t_end = t[-1]
  w, dw, ddw = _flat_top_c2_window(t, t_end, ramp_frac=0.20)
  slope = (f1 - f0) / t_end
  # Instantaneous phase: phi(t) = 2*pi*(f0*t + 0.5*slope*t^2) + phi_j.
  base_phi = 2.0 * math.pi * (f0 * t + 0.5 * slope * t**2)
  dphi = 2.0 * math.pi * (f0 + slope * t)
  ddphi = 2.0 * math.pi * slope

  q = np.zeros((t.size, dof), dtype=np.float64)
  dq = np.zeros_like(q)
  ddq = np.zeros_like(q)
  for j in range(dof):
    ang = base_phi + phase_offset + 2.0 * math.pi * j / max(dof, 1)
    sn = np.sin(ang)
    cs = np.cos(ang)
    draw = cs * dphi
    ddraw = -sn * (dphi**2) + cs * ddphi
    q[:, j] = w * sn
    dq[:, j] = dw * sn + w * draw
    ddq[:, j] = ddw * sn + 2.0 * dw * draw + w * ddraw
  q[0] = q[-1] = 0.0
  dq[0] = dq[-1] = 0.0
  ddq[0] = ddq[-1] = 0.0
  return _scale_to_limits(
      q, dq, ddq, room_lo, room_hi, 0.8 * amp_cap, dq_cap, ddq_cap
  )


class _TrackBuilder:
  """Accumulates C2-joined trajectory blocks and segment windows."""

  def __init__(self, arm_name: str, q_init: np.ndarray, dt: float) -> None:
    self.arm = arm_name
    self.dt = dt
    self.qs: list[np.ndarray] = [q_init[None, :].copy()]
    self.dqs: list[np.ndarray] = [np.zeros((1, q_init.size), dtype=np.float64)]
    self.ddqs: list[np.ndarray] = [np.zeros((1, q_init.size), dtype=np.float64)]
    self.ffs: list[np.ndarray] = [np.array([True], dtype=bool)]
    self.segments: list[SegmentSpec] = []
    self.seams: list[int] = [0]
    self.length = 1

  @property
  def q_last(self) -> np.ndarray:
    return self.qs[-1][-1]

  def append(
      self,
      q: np.ndarray,
      dq: np.ndarray,
      ddq: np.ndarray,
      *,
      feedforward: bool = True,
      label: dict[str, Any] | None = None,
      mark_seam: bool = False,
  ) -> None:
    """Appends block (dropping duplicate first sample) and optionally labels."""
    idx0 = self.length - 1
    q_add = q[1:]
    if q_add.size == 0:
      return
    self.qs.append(q_add)
    self.dqs.append(dq[1:])
    self.ddqs.append(ddq[1:])
    self.ffs.append(np.full(len(q_add), feedforward, dtype=bool))
    self.length += len(q_add)
    idx1 = self.length
    if mark_seam:
      self.seams.append(idx1 - 1)
    if label is not None:
      self.segments.append(
          SegmentSpec(
              arm=self.arm,
              kind=label["kind"],
              idx0=idx0,
              idx1=idx1,
              t0=idx0 * self.dt,
              t1=(idx1 - 1) * self.dt,
              pose=label.get("pose", 0),
              speed=label.get("speed", 0.0),
              direction=label.get("direction", "none"),
              after_dwell=label.get("after_dwell", False),
              cycle=label.get("cycle", 0),
              feedforward=feedforward,
          )
      )

  def build(self) -> ArmTrajectory:
    q = np.concatenate(self.qs, axis=0)
    dq = np.concatenate(self.dqs, axis=0)
    ddq = np.concatenate(self.ddqs, axis=0)
    ff = np.concatenate(self.ffs, axis=0)
    t = np.arange(len(q), dtype=np.float64) * self.dt
    return ArmTrajectory(
        arm=self.arm,
        dt=self.dt,
        t=t,
        q=q,
        dq=dq,
        ddq=ddq,
        feedforward=ff,
        segments=self.segments,
        seam_indices=np.array(sorted(set(self.seams)), dtype=np.int64),
    )


def _intersect_bimanual_bounds(
    primary: ArmSpec, others: list[ArmSpec]
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
  """Computes joint-delta room & caps valid for primary AND mirrored peers."""
  room_lo = primary.home_q - primary.padded_min
  room_hi = primary.padded_max - primary.home_q
  dq_cap = primary.dq_max.copy()
  ddq_cap = primary.ddq_max.copy()
  amp_cap = primary.amp_max.copy()

  for peer in others:
    s = peer.mirror_signs
    peer_lo = peer.home_q - peer.padded_min
    peer_hi = peer.padded_max - peer.home_q
    # When s_j == -1, positive delta on primary consumes peer_lo!
    mapped_hi = np.where(s >= 0, peer_hi, peer_lo)
    mapped_lo = np.where(s >= 0, peer_lo, peer_hi)
    room_lo = np.minimum(room_lo, mapped_lo)
    room_hi = np.minimum(room_hi, mapped_hi)
    dq_cap = np.minimum(dq_cap, peer.dq_max)
    ddq_cap = np.minimum(ddq_cap, peer.ddq_max)
    amp_cap = np.minimum(amp_cap, peer.amp_max)

  return (
      np.maximum(room_lo, 0.0),
      np.maximum(room_hi, 0.0),
      dq_cap,
      ddq_cap,
      amp_cap,
  )


def build_excitation_plan(
    spec: RobotSpec,
    *,
    arm_arg: str = "all",
    speed_scale: float = 1.0,
    acc_cap: float | None = None,
    include_feedback_only: bool | None = None,
    include_plain: bool | None = None,
    seed: int = 42,
) -> ExcitationPlan:
  """Builds the full 5 (+optional feedback_only) rest-to-rest excitation plan."""
  if include_feedback_only is None and include_plain is not None:
    include_feedback_only = include_plain
  if not (math.isfinite(speed_scale) and 0.05 <= speed_scale <= 2.0):
    raise ValueError(f"speed_scale must be in [0.05, 2.0], got {speed_scale}")
  if acc_cap is not None and not (math.isfinite(acc_cap) and acc_cap > 0.1):
    raise ValueError(f"acc_cap must be finite and > 0.1 rad/s^2, got {acc_cap}")

  selected = spec.select_arms(arm_arg)
  dt = 1.0 / spec.cmd_hz
  do_feedback_only = (
      spec.supports_feedforward
      if include_feedback_only is None
      else bool(include_feedback_only)
  )

  primary = spec.arms[selected[0]]
  peers = [spec.arms[name] for name in selected[1:]]
  dof = primary.dof
  room_lo, room_hi, base_dq, base_ddq, amp_cap = _intersect_bimanual_bounds(
      primary, peers
  )
  dq_cap = np.minimum(base_dq * speed_scale, base_dq)
  ddq_cap = (
      base_ddq.copy() if acc_cap is None else np.minimum(base_ddq, acc_cap)
  )
  pmin = primary.home_q - room_lo
  pmax = primary.home_q + room_hi

  def _clamp(q: np.ndarray) -> np.ndarray:
    return np.clip(q, pmin, pmax)

  tb = _TrackBuilder(primary.name, primary.home_q, dt)

  # ---- Stage 1: hold (2 static poses: neutral + loaded for gravity/hysteresis) ----
  pose1_q = _clamp(primary.home_q + primary.pose1_delta)
  loaded_hold_q = (
      _clamp(primary.home_q + primary.hold_deltas[-1])
      if primary.hold_deltas
      else pose1_q
  )
  hold_poses = [
      (0, 0, primary.home_q.copy()),
      (1, 0, loaded_hold_q),
  ]
  # Order hold poses (starting at home_q and returning to home_q) to minimize
  # total joint-space transit travel across all poses.
  if len(hold_poses) > 2:
    import itertools  # pylint: disable=g-import-not-at-top

    def _hold_path_cost(order: tuple[int, ...]) -> float:
      seq = (
          [primary.home_q]
          + [hold_poses[i][2] for i in order]
          + [primary.home_q]
      )
      return sum(
          float(np.max(np.abs(seq[k + 1] - seq[k])))
          for k in range(len(seq) - 1)
      )

    best_order = min(
        itertools.permutations(range(len(hold_poses))), key=_hold_path_cost
    )
    hold_poses = [hold_poses[i] for i in best_order]
  # Smooth, brisk caps for all unlabeled repositioning blends so transit moves
  # stay quick without exceeding calibration-stage harshness.
  blend_dq_cap = np.minimum(dq_cap, 0.90)
  blend_ddq_cap = np.minimum(ddq_cap, 2.5)
  # Gentle caps for the final ±0.03 rad static-pose approach so the arm settles
  # cleanly into each hold without exciting overshoot or structural ringing.
  hold_dq_cap = np.minimum(dq_cap, 0.35)
  hold_ddq_cap = np.minimum(ddq_cap, 1.0)
  for pose_id, cyc, q_pose in hold_poses:
    nudge = np.minimum(
        0.03,
        np.minimum(q_pose - pmin, pmax - q_pose),
    )
    for direction, sign in (("+", -1.0), ("-", 1.0)):
      q_pre = _clamp(q_pose + sign * nudge)
      tb.append(
          *quintic_blend(
              tb.q_last, q_pre, dt, blend_dq_cap, blend_ddq_cap, 0.25
          )
      )
      tb.append(*_hold_block(q_pre, 0.10, dt))
      tb.append(
          *quintic_blend(q_pre, q_pose, dt, hold_dq_cap, hold_ddq_cap, 0.25)
      )
      tb.append(
          *_hold_block(q_pose, 1.00, dt),
          label={
              "kind": "hold",
              "pose": pose_id,
              "direction": direction,
              "cycle": cyc,
          },
          mark_seam=True,
      )
  tb.append(
      *quintic_blend(
          tb.q_last, primary.home_q, dt, blend_dq_cap, blend_ddq_cap, 0.25
      ),
      mark_seam=True,
  )

  # ---- Stage 2: pass (3 speeds at pose 0 + medium speed at pose 1) ----
  # All joints move simultaneously along one line centered on the midpoint.
  raw_u = np.array([1.0 if (j % 2 == 0) else -1.0 for j in range(dof)])
  # Half-span vector keeping midpoint symmetric in [pmin, pmax] and amp_cap.
  pass_margin = np.minimum(room_lo, room_hi)
  half_span_vec = np.minimum(0.85 * amp_cap, 0.70 * pass_margin)
  # Ensure a common scalar line direction where all joints move cleanly.
  line_span = float(np.max(half_span_vec))
  u_dir = raw_u * (half_span_vec / max(line_span, 1e-6))
  # S-curve ramp >= 0.35 s, lengthened for soft/underdamped joints.
  min_kp = float(np.min(primary.kp))
  t_ramp_base = min(0.75, max(0.35, 0.35 * math.sqrt(40.0 / max(min_kp, 4.0))))
  # Extra breakaway travel 2 * 0.8 Nm / kp for slowest pass (clamped safely).
  breakaway_vec = np.clip(
      2.0 * 0.8 / np.maximum(primary.kp, 1.0),
      0.0,
      np.minimum(0.10, 0.25 * pass_margin),
  )

  pass_jobs: list[tuple[int, np.ndarray, float, bool]] = []
  for idx_s, nom_v in enumerate(PASS_SPEEDS_RAD_S):
    v_scaled = min(nom_v * speed_scale, float(np.min(dq_cap)))
    pass_jobs.append((0, primary.home_q, v_scaled, idx_s == 0))
  # Loaded excursion pose 1 at medium speed only.
  v_med = min(PASS_SPEEDS_RAD_S[1] * speed_scale, float(np.min(dq_cap)))
  pass_jobs.append((1, pose1_q, v_med, False))

  for pose_id, q_mid, v_target, is_slowest in pass_jobs:
    # Keep a uniform symmetric span across all joints around q_mid within
    # padded limits so every joint rotates the same angle at the same speed and
    # finishes together (no proximal joints sitting idle waiting for the wrist).
    mid_room = np.minimum(q_mid - pmin, pmax - q_mid)
    eff_span = min(line_span, 0.06) if is_slowest else line_span
    local_half = np.minimum(np.abs(u_dir) * eff_span, 0.85 * mid_room)
    uniform_half = float(np.min(local_half))
    delta = np.sign(raw_u) * uniform_half
    q_lo = q_mid - delta
    q_hi = q_mid + delta

    if is_slowest:
      # Add uniform breakaway travel at the start of each direction after dwell.
      brk = np.minimum(
          breakaway_vec,
          np.minimum(
              np.minimum(q_lo, q_hi) - pmin,
              pmax - np.maximum(q_lo, q_hi),
          ),
      )
      brk_scalar = min(float(np.min(np.maximum(brk, 0.0))), 0.02)
      brk_signed = np.sign(raw_u) * brk_scalar
      q_start_pos = _clamp(q_lo - brk_signed)
      q_start_neg = _clamp(q_hi + brk_signed)
    else:
      q_start_pos = q_lo
      q_start_neg = q_hi

    # Outbound (+): q_start_pos -> q_hi
    if float(np.max(np.abs(tb.q_last - q_start_pos))) > 1e-6:
      tb.append(
          *quintic_blend(
              tb.q_last, q_start_pos, dt, blend_dq_cap, blend_ddq_cap, 0.30
          )
      )
    if is_slowest:
      tb.append(*_hold_block(q_start_pos, 0.60, dt))
    q_p, dq_p, ddq_p, v_eff = scurve_pass(
        q_start_pos, q_hi, v_target, t_ramp_base, dt, ddq_cap
    )
    tb.append(
        q_p,
        dq_p,
        ddq_p,
        label={
            "kind": "pass",
            "pose": pose_id,
            "speed": v_eff,
            "direction": "+",
            "after_dwell": is_slowest,
            "cycle": 0,
        },
        mark_seam=True,
    )

    # Return (-): q_start_neg -> q_lo
    if is_slowest:
      tb.append(
          *quintic_blend(
              tb.q_last, q_start_neg, dt, blend_dq_cap, blend_ddq_cap, 0.30
          )
      )
      tb.append(*_hold_block(q_start_neg, 0.60, dt))
    q_n, dq_n, ddq_n, v_eff_n = scurve_pass(
        q_start_neg, q_lo, v_target, t_ramp_base, dt, ddq_cap
    )
    tb.append(
        q_n,
        dq_n,
        ddq_n,
        label={
            "kind": "pass",
            "pose": pose_id,
            "speed": v_eff_n,
            "direction": "-",
            "after_dwell": is_slowest,
            "cycle": 0,
        },
        mark_seam=True,
    )

  tb.append(
      *quintic_blend(
          tb.q_last, primary.home_q, dt, blend_dq_cap, blend_ddq_cap, 0.30
      ),
      mark_seam=True,
  )

  # ---- Stage 3: step (0.03 rad away from nearer limit, 0.6 s hold, 3x) ----
  step_sign = np.where(room_hi >= room_lo, 1.0, -1.0)
  step_amp = np.minimum(0.03, np.where(step_sign > 0, room_hi, room_lo))
  q_step_hi = _clamp(primary.home_q + step_sign * step_amp)
  for cyc in range(3):
    q_up, dq_up, ddq_up = quintic_blend(
        primary.home_q, q_step_hi, dt, dq_cap, ddq_cap, min_dur=0.12
    )
    q_h1, dq_h1, ddq_h1 = _hold_block(q_step_hi, 0.60, dt)
    tb.append(
        np.concatenate([q_up, q_h1[1:]], axis=0),
        np.concatenate([dq_up, dq_h1[1:]], axis=0),
        np.concatenate([ddq_up, ddq_h1[1:]], axis=0),
        label={"kind": "step", "pose": 0, "direction": "+", "cycle": cyc},
        mark_seam=True,
    )
    q_dn, dq_dn, ddq_dn = quintic_blend(
        q_step_hi, primary.home_q, dt, dq_cap, ddq_cap, min_dur=0.12
    )
    q_h2, dq_h2, ddq_h2 = _hold_block(primary.home_q, 0.60, dt)
    tb.append(
        np.concatenate([q_dn, q_h2[1:]], axis=0),
        np.concatenate([dq_dn, dq_h2[1:]], axis=0),
        np.concatenate([ddq_dn, ddq_h2[1:]], axis=0),
        label={"kind": "step", "pose": 0, "direction": "-", "cycle": cyc},
        mark_seam=True,
    )

  # ---- Stage 4: dynamic (6.0 s odd-harmonic multi-sine + 1.5 s chirp, 1x) ----
  dur_ms = 6.0
  n_ms = int(round(dur_ms / dt))
  t_ms = np.linspace(0.0, n_ms * dt, n_ms + 1)
  # Pair odd base harmonics ({3,5}, {1,5}, {3,7} -> 0.17-1.17 Hz) with a unique
  # disjoint higher odd harmonic (9 + 2*j) using velocity-balanced weights so
  # every joint gets broad bandwidth and strong acceleration at compact angles.
  odd_pairs = ((3, 5), (1, 5), (3, 7))
  dyn_harm = np.array(
      [
          [odd_pairs[j % 3][0], odd_pairs[j % 3][1], 9 + 2 * j]
          for j in range(dof)
      ],
      dtype=np.float64,
  )
  dyn_weights = np.column_stack([
      1.0 / dyn_harm[:, 0],
      1.0 / dyn_harm[:, 1],
      1.2 / np.power(dyn_harm[:, 2], 1.25),
  ])
  base_phi = _select_low_corr_phases(
      t_ms, t_ms[-1], dyn_harm, dyn_weights, seed=seed, trials=96
  )
  for cyc in range(1):
    phi_c = base_phi
    qd, dqd, ddqd = _eval_windowed_multisine(
        t_ms, t_ms[-1], dyn_harm, phi_c, dyn_weights
    )
    qd, dqd, ddqd = _scale_to_limits(
        qd, dqd, ddqd, room_lo, room_hi, amp_cap, dq_cap, ddq_cap
    )
    qc, dqc, ddqc = _windowed_up_chirp(
        dur=1.5,
        dt=dt,
        dof=dof,
        f0=0.30,
        f1=2.20,
        phase_offset=2.0 * math.pi * cyc / 3.0,
        room_lo=room_lo,
        room_hi=room_hi,
        amp_cap=amp_cap,
        dq_cap=dq_cap,
        ddq_cap=ddq_cap,
    )
    q_blk = np.concatenate(
        [primary.home_q[None, :] + qd, primary.home_q[None, :] + qc[1:]], axis=0
    )
    dq_blk = np.concatenate([dqd, dqc[1:]], axis=0)
    ddq_blk = np.concatenate([ddqd, ddqc[1:]], axis=0)
    tb.append(
        q_blk,
        dq_blk,
        ddq_blk,
        label={"kind": "dynamic", "pose": 0, "direction": "none", "cycle": cyc},
        mark_seam=True,
    )

  # ---- Stage 5: validation + repeat (2.5 s distinct harmonics, 2x) ----
  dur_val = 2.5
  n_val = int(round(dur_val / dt))
  t_val = np.linspace(0.0, n_val * dt, n_val + 1)
  # Held-out frequencies (0.4, 0.8, 1.2, 1.6+ Hz) strictly disjoint from
  # dynamic's odd harmonics on 6.0 s, with one full period (no repetition).
  val_pairs = ((1, 2), (1, 3), (1, 2))
  val_harm = np.array(
      [[val_pairs[j % 3][0], val_pairs[j % 3][1], 4 + j] for j in range(dof)],
      dtype=np.float64,
  )
  val_weights = np.column_stack([
      1.0 / val_harm[:, 0],
      1.0 / val_harm[:, 1],
      1.0 / np.power(val_harm[:, 2], 2.0),
  ])
  val_phi = _select_low_corr_phases(
      t_val, t_val[-1], val_harm, val_weights, seed=seed + 101, trials=96
  )
  qv, dqv, ddqv = _eval_windowed_multisine(
      t_val, t_val[-1], val_harm, val_phi, val_weights
  )
  qv, dqv, ddqv = _scale_to_limits(
      qv, dqv, ddqv, room_lo, room_hi, 0.90 * amp_cap, dq_cap, ddq_cap
  )
  q_val_abs = primary.home_q[None, :] + qv
  tb.append(
      q_val_abs,
      dqv,
      ddqv,
      label={"kind": "validation", "pose": 0, "direction": "none", "cycle": 0},
      mark_seam=True,
  )
  # Exact bit-identical repeat immediately back-to-back.
  tb.append(
      q_val_abs.copy(),
      dqv.copy(),
      ddqv.copy(),
      label={"kind": "repeat", "pose": 0, "direction": "none", "cycle": 1},
      mark_seam=True,
  )

  # ---- Optional Stage 6: feedback_only (4.0 s multi-sine, FF disabled) ----
  if do_feedback_only:
    dur_pl = 4.0
    n_pl = int(round(dur_pl / dt))
    t_pl = np.linspace(0.0, n_pl * dt, n_pl + 1)
    pl_harm = np.array(
        [[1 + (j % 2), 3 + j] for j in range(dof)],
        dtype=np.float64,
    )
    pl_weights = np.column_stack([
        1.0 / pl_harm[:, 0],
        1.5 / np.power(pl_harm[:, 1], 1.25),
    ])
    pl_phi = _select_low_corr_phases(
        t_pl, t_pl[-1], pl_harm, pl_weights, seed=seed + 202, trials=96
    )
    qp, dqp, ddqp = _eval_windowed_multisine(
        t_pl, t_pl[-1], pl_harm, pl_phi, pl_weights
    )
    qp, dqp, ddqp = _scale_to_limits(
        qp,
        dqp,
        ddqp,
        room_lo,
        room_hi,
        0.60 * amp_cap,
        0.60 * dq_cap,
        0.60 * ddq_cap,
    )
    tb.append(
        primary.home_q[None, :] + qp,
        dqp,
        ddqp,
        feedforward=False,
        label={
            "kind": "feedback_only",
            "pose": 0,
            "direction": "none",
            "cycle": 0,
        },
        mark_seam=True,
    )

  primary_traj = tb.build()
  trajectories: dict[str, ArmTrajectory] = {primary.name: primary_traj}

  # Mirror left -> right (or primary -> peer) for simultaneous bimanual arms.
  delta_q = primary_traj.q - primary.home_q[None, :]
  for peer in peers:
    s = peer.mirror_signs[None, :]
    peer_segs = [
        SegmentSpec(
            arm=peer.name,
            kind=seg.kind,
            idx0=seg.idx0,
            idx1=seg.idx1,
            t0=seg.t0,
            t1=seg.t1,
            pose=seg.pose,
            speed=seg.speed,
            direction=seg.direction,
            after_dwell=seg.after_dwell,
            cycle=seg.cycle,
            feedforward=seg.feedforward,
        )
        for seg in primary_traj.segments
    ]
    trajectories[peer.name] = ArmTrajectory(
        arm=peer.name,
        dt=dt,
        t=primary_traj.t.copy(),
        q=peer.home_q[None, :] + s * delta_q,
        dq=s * primary_traj.dq,
        ddq=s * primary_traj.ddq,
        feedforward=primary_traj.feedforward.copy(),
        segments=peer_segs,
        seam_indices=primary_traj.seam_indices.copy(),
    )

  folded_arms: dict[str, np.ndarray] = {}
  for name, arm_spec in spec.arms.items():
    if name not in trajectories:
      folded_arms[name] = (
          arm_spec.folded_q.copy()
          if arm_spec.folded_q is not None
          else arm_spec.park_q.copy()
      )

  return ExcitationPlan(
      robot=spec.name,
      cmd_hz=spec.cmd_hz,
      speed_scale=speed_scale,
      acc_cap=acc_cap,
      trajectories=trajectories,
      folded_arms=folded_arms,
  )


def validate_plan(spec: RobotSpec, plan: ExcitationPlan) -> list[str]:
  """Checks joint limits, velocity/acc caps, and rest endpoints."""
  errors: list[str] = []
  for arm_name, traj in plan.trajectories.items():
    arm = spec.arms[arm_name]
    dq_cap = np.minimum(arm.dq_max * plan.speed_scale, arm.dq_max)
    ddq_cap = (
        arm.ddq_max
        if plan.acc_cap is None
        else np.minimum(arm.ddq_max, plan.acc_cap)
    )

    if np.any(traj.q < arm.padded_min - 1e-6) or np.any(
        traj.q > arm.padded_max + 1e-6
    ):
      errors.append(f"{arm_name}: command exceeds padded joint limits")
    if float(np.max(np.abs(traj.dq) - dq_cap[None, :])) > 1e-3:
      errors.append(f"{arm_name}: analytic velocity exceeds cap")
    if float(np.max(np.abs(traj.ddq) - ddq_cap[None, :])) > 1e-2:
      errors.append(f"{arm_name}: analytic acceleration exceeds cap")

    # Discrete finite-diff verification.
    fd_dq = np.diff(traj.q, axis=0) / traj.dt
    if float(np.max(np.abs(fd_dq) - (dq_cap[None, :] + 1e-2))) > 0.0:
      errors.append(f"{arm_name}: finite-diff velocity exceeds cap")

    # Rest endpoints at start, end, and every labeled segment boundary.
    if float(np.max(np.abs(traj.dq[0]))) > 1e-6:
      errors.append(f"{arm_name}: nonzero start velocity")
    if float(np.max(np.abs(traj.dq[-1]))) > 1e-6:
      errors.append(f"{arm_name}: nonzero end velocity")
    for seg in traj.segments:
      if float(np.max(np.abs(traj.dq[seg.idx0]))) > 1e-5:
        errors.append(f"{arm_name}: {seg.kind} start not at rest")
      if float(np.max(np.abs(traj.dq[seg.idx1 - 1]))) > 1e-5:
        errors.append(f"{arm_name}: {seg.kind} end not at rest")
  return errors
