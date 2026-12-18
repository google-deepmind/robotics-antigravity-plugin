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
"""Embodiment-agnostic gripper closing, grasp verification, and wrist-yaw helpers."""

from __future__ import annotations

from collections.abc import Callable
import math
import time
from typing import Any

import numpy as np


def _require_nonneg_finite(val: float, name: str) -> float:
  fval = float(val)
  if not math.isfinite(fval) or fval < 0.0:
    raise ValueError(f"{name} must be finite and >= 0, got {val!r}.")
  return fval


def verify_grasp(
    read_grip_fn: Callable[[], float],
    empty_closed: float,
    open_cmd: float,
    *,
    g_cmd: float | None = None,
    tol_frac: float = 0.015,
    hold_tol_frac: float = 0.01,
) -> dict[str, Any]:
  """Polarity-agnostic empty-close and hold-lag grasp check.

  Works whether `open_cmd > empty_closed` or `open_cmd < empty_closed`.
  When `g_cmd` (e.g. `res["g_hold"]` from `close_until_contact`) is provided,
  also verifies that the jaws remain resisted away from `g_cmd` toward
  `open_cmd`, catching objects that slipped out of a mid-span `g_hold`.

  Args:
    read_grip_fn: Callback returning current measured gripper position.
    empty_closed: Measured gripper reading when fully closed on empty air.
    open_cmd: Gripper command/reading at full open.
    g_cmd: Optional active gripper command (such as `g_hold`). When provided,
      requires `hold_lag > hold_tol_frac * abs(open_cmd - empty_closed)`.
    tol_frac: Minimum fraction of full stroke away from `empty_closed` toward
      `open_cmd` required to report a grasp (default `0.015` = 1.5%, small
      enough for thin shafts like pens or hex keys).
    hold_tol_frac: Minimum fraction of full stroke that `q_grip` must lag behind
      `g_cmd` toward `open_cmd` when `g_cmd` is provided (default `0.01` = 1%).

  Returns:
    Dict with `grasped` (bool), `status` (`"held"`, `"unresisted"`, or
    `"empty"`), `q_grip` (float), `margin` (float, positive toward open),
    `margin_frac` (float), `hold_lag` (float or None when `g_cmd` is omitted),
    and `hold_lag_frac` (float or None when `g_cmd` is omitted).
  """
  q_grip = float(read_grip_fn())
  open_val = float(open_cmd)
  empty_val = float(empty_closed)
  tol_val = _require_nonneg_finite(tol_frac, "tol_frac")
  hold_tol_val = _require_nonneg_finite(hold_tol_frac, "hold_tol_frac")
  span = open_val - empty_val
  abs_span = abs(span)
  if (
      not (math.isfinite(open_val) and math.isfinite(empty_val))
      or abs_span < 1e-9
  ):
    raise ValueError("open_cmd and empty_closed must be finite and distinct.")
  g_cmd_val: float | None = None
  if g_cmd is not None:
    g_cmd_val = float(g_cmd)
    if not math.isfinite(g_cmd_val):
      raise ValueError(f"g_cmd must be finite when provided, got {g_cmd!r}.")

  direction = 1.0 if span > 0.0 else -1.0
  margin = direction * (q_grip - empty_val)
  margin_frac = margin / abs_span
  hold_lag: float | None = None
  hold_lag_frac: float | None = None
  if g_cmd_val is not None:
    hold_lag = direction * (q_grip - g_cmd_val)
    hold_lag_frac = hold_lag / abs_span

  if not math.isfinite(margin_frac) or margin_frac <= tol_val:
    status = "empty"
    grasped = False
  elif hold_lag_frac is not None and (
      not math.isfinite(hold_lag_frac) or hold_lag_frac <= hold_tol_val
  ):
    status = "unresisted"
    grasped = False
  else:
    status = "held"
    grasped = True

  return {
      "grasped": bool(grasped),
      "status": status,
      "q_grip": q_grip,
      "margin": margin,
      "margin_frac": margin_frac,
      "hold_lag": hold_lag,
      "hold_lag_frac": hold_lag_frac,
  }


def close_until_contact(
    cmd_grip_fn: Callable[[float], None],
    read_grip_fn: Callable[[], float],
    open_cmd: float,
    closed_cmd: float,
    empty_closed: float,
    *,
    n_steps: int = 20,
    settle_s: float = 0.04,
    stall_steps: int = 2,
    stall_frac: float = 0.008,
    hold_extra_frac: float = 0.08,
    tol_frac: float = 0.015,
    hold_tol_frac: float = 0.01,
    read_force_fn: Callable[[], float] | None = None,
    force_threshold: float | None = None,
) -> dict[str, Any]:
  """Closes a gripper smoothly until contact stall or force threshold.

  Polarity-agnostic: works identically whether closing decreases or increases
  the gripper command. Holds `g_hold` slightly past `g_contact` instead of
  slamming to `closed_cmd`.
  """
  open_val = float(open_cmd)
  empty_val = float(empty_closed)
  target = float(closed_cmd)
  full_span = abs(open_val - empty_val)
  if (
      not (math.isfinite(open_val) and math.isfinite(empty_val))
      or full_span < 1e-9
  ):
    raise ValueError("open_cmd and empty_closed must be finite and distinct.")
  if not math.isfinite(target):
    raise ValueError(f"closed_cmd must be finite, got {closed_cmd!r}.")
  hold_extra = _require_nonneg_finite(hold_extra_frac, "hold_extra_frac")
  _require_nonneg_finite(tol_frac, "tol_frac")
  _require_nonneg_finite(hold_tol_frac, "hold_tol_frac")
  start = float(read_grip_fn())

  close_dir = 1.0 if target > start else -1.0
  stall_eps = float(stall_frac) * full_span
  cmds = np.linspace(start, target, max(2, int(n_steps)) + 1)[1:]

  prev_q = start
  stalls = 0
  g_contact = target
  stalled = False

  for cmd in cmds:
    cmd_val = float(cmd)
    cmd_grip_fn(cmd_val)
    if settle_s > 0.0:
      time.sleep(float(settle_s))
    q_now = float(read_grip_fn())

    if (
        read_force_fn is not None
        and force_threshold is not None
        and float(read_force_fn()) >= float(force_threshold)
    ):
      g_contact = q_now
      stalled = True
      break

    progress = close_dir * (q_now - prev_q)
    lag = close_dir * (cmd_val - q_now)
    if progress <= stall_eps and lag > stall_eps:
      stalls += 1
    else:
      stalls = 0

    if stalls >= max(1, int(stall_steps)):
      g_contact = q_now
      stalled = True
      break
    prev_q = q_now

  if not stalled:
    q_final = float(read_grip_fn())
    final_margin = (1.0 if float(open_cmd) > float(empty_closed) else -1.0) * (
        q_final - float(empty_closed)
    )
    if final_margin > float(tol_frac) * full_span:
      g_contact = q_final
      stalled = True

  if stalled:
    raw_hold = g_contact + close_dir * hold_extra * full_span
    lo, hi = min(open_val, target), max(open_val, target)
    g_hold = float(np.clip(raw_hold, lo, hi))
  else:
    g_hold = target
  cmd_grip_fn(g_hold)
  if settle_s > 0.0:
    time.sleep(float(settle_s))

  check = verify_grasp(
      read_grip_fn,
      empty_val,
      open_val,
      g_cmd=g_hold if hold_extra > 0.0 else None,
      tol_frac=tol_frac,
      hold_tol_frac=hold_tol_frac,
  )
  return {
      "grasped": check["grasped"],
      "status": check["status"],
      "g_contact": float(g_contact),
      "g_hold": float(g_hold),
      "g_actual": check["q_grip"],
      "margin": check["margin"],
      "margin_frac": check["margin_frac"],
      "hold_lag": check["hold_lag"],
      "hold_lag_frac": check["hold_lag_frac"],
      "stalled": stalled,
  }


def plan_wrist_yaw(
    q_wrist_grasp: float,
    delta_yaw: float,
    q_min: float,
    q_max: float,
    *,
    symmetric_jaw: bool = True,
    margin: float = 0.05,
) -> dict[str, Any]:
  """Checks wrist roll limits for a pick-and-rotate, using `+-pi` pre-wind.

  Note: pre-winding by `+-pi` flips a wrist-mounted camera image 180 degrees;
  finish visual servoing before applying the pre-wind, or compute `T_world_cam`
  from live FK so the rotation is accounted for automatically.

  Args:
    q_wrist_grasp: Nominal wrist joint angle at grasp (rad).
    delta_yaw: Desired rotation from grasp to place (rad).
    q_min: Lower wrist joint limit (rad).
    q_max: Upper wrist joint limit (rad).
    symmetric_jaw: If True, tests `q_wrist_grasp + {0, +pi, -pi}` so symmetric
      parallel jaws can pre-wind to avoid saturating the wrist.
    margin: Safety margin inside `[q_min, q_max]` (rad).

  Returns:
    Dict with `q_grasp`, `q_place`, `prewind_rad`, and `needs_regrasp`.
  """
  lo = float(q_min) + float(margin)
  hi = float(q_max) - float(margin)
  offsets = (0.0, math.pi, -math.pi) if symmetric_jaw else (0.0,)

  best: dict[str, Any] | None = None
  best_score = float("inf")
  for off in offsets:
    qg = float(q_wrist_grasp) + off
    qp = qg + float(delta_yaw)
    if lo <= qg <= hi and lo <= qp <= hi:
      score = abs(qg) + abs(qp)
      if score < best_score:
        best_score = score
        best = {
            "q_grasp": qg,
            "q_place": qp,
            "prewind_rad": off,
            "needs_regrasp": False,
        }

  if best is not None:
    return best
  return {
      "q_grasp": float(q_wrist_grasp),
      "q_place": float(q_wrist_grasp) + float(delta_yaw),
      "prewind_rad": 0.0,
      "needs_regrasp": True,
  }
