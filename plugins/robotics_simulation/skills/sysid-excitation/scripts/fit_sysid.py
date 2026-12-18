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
#
# /// script
# requires-python = ">=3.10"
# dependencies = [
#   "mujoco[sysid]",
#   "numpy",
# ]
# ///
"""Fits MuJoCo dynamics and actuator parameters with `mujoco.sysid`.

Consumes `<arm>_telemetry.npz` (`allow_pickle=False`) and `segments.json`
produced by `run_sysid.py`, fits `armature`, `frictionloss`, `damping`, and
optional position-actuator `(kp, kv)` gains on training stages (`hold`, `pass`,
`step`, `dynamic`, `feedback_only`), and evaluates tracking RMSE against
held-out
`validation`/`repeat` windows and the raw hardware repeatability floor.

Requires optional `mujoco` and `mujoco[sysid]` (`pip install "mujoco[sysid]"`).
"""

from __future__ import annotations

import argparse
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
import inspect
import json
from pathlib import Path
from typing import Any

import drivers
import numpy as np
import report_html
import specs

DEFAULT_TRAIN_KINDS = (
    "pass",
    "step",
    "dynamic",
    "feedback_only",
    "plain",
)
DEFAULT_VAL_KINDS = ("validation", "repeat")
WIDE_INTERVAL_RATIO = 0.5
DEFAULT_TORQUE_WEIGHT = 0.05
NOT_ESTIMATED_SCOPE: tuple[str, ...] = (
    (
        "Torque/current, velocity, and jerk limits (forcerange, speed caps,"
        " back-EMF torque drop-off) — set from datasheets/firmware."
    ),
    (
        "Link masses, CoM, and inertia tensors — kept at CAD values (unmodeled"
        " payloads/cables are not refit)."
    ),
    (
        "Actuator/comms transport delay, internal controller filters, and PID"
        " integral (I-term) wind-up (MuJoCo <position> actuators are PD-only)."
    ),
    (
        "Nonlinear/high-acceleration effects: static vs. sliding friction"
        " (Stribeck), gearbox/belt flex, backlash, and mount compliance."
    ),
)


@dataclass(frozen=True)
class ModelMapping:
  """Maps active arm telemetry columns onto a MuJoCo MjSpec/MjModel."""

  arm_name: str
  joint_names: tuple[str, ...]
  actuator_names: tuple[str, ...]
  actuator_indices: tuple[int, ...]
  sensor_names: tuple[str, ...]
  qpos_default: np.ndarray  # (nq,)
  ctrl_default: np.ndarray  # (nu,)
  orig_disableflags: int = 0
  torque_sensor_names: tuple[str, ...] = ()
  gravcomp: bool = False
  torque_is_total: bool = False


def load_arm_measurements(
    input_dir: str | Path, arm: str
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
  """Loads `<arm>_telemetry.npz` (no pickle) and `segments.json` for `arm`."""
  in_dir = Path(input_dir)
  npz_path = in_dir / f"{arm}_telemetry.npz"
  seg_path = in_dir / "segments.json"
  if not npz_path.is_file():
    raise FileNotFoundError(f"Telemetry file not found: {npz_path}")
  if not seg_path.is_file():
    raise FileNotFoundError(f"Segments file not found: {seg_path}")

  with np.load(npz_path, allow_pickle=False) as raw:
    telemetry: dict[str, Any] = {k: raw[k] for k in raw.files}

  for req in ("t", "q_cmd", "q_meas"):
    if req not in telemetry:
      raise ValueError(f"Telemetry {npz_path} missing required array {req!r}.")
    if not np.all(np.isfinite(telemetry[req])):
      raise ValueError(f"Telemetry {npz_path} contains non-finite {req!r}.")

  raw_segments = json.loads(seg_path.read_text(encoding="utf-8"))
  if isinstance(raw_segments, dict):
    arms_map = raw_segments.get("arms")
    if isinstance(arms_map, dict) and arm in arms_map:
      arm_segments = list(arms_map[arm])
      avail = sorted(arms_map)
    else:
      flat = raw_segments.get("segments", [])
      arm_segments = [s for s in flat if s.get("arm") == arm]
      avail = sorted({s.get("arm") for s in flat})
  else:
    arm_segments = [s for s in raw_segments if s.get("arm") == arm]
    avail = sorted({s.get("arm") for s in raw_segments})
  if not arm_segments:
    raise ValueError(
        f"No segments for arm={arm!r} in {seg_path}; available arms: {avail}"
    )
  return telemetry, arm_segments


def split_segments(
    segments: Sequence[dict[str, Any]],
    train_kinds: Sequence[str] = DEFAULT_TRAIN_KINDS,
    val_kinds: Sequence[str] = DEFAULT_VAL_KINDS,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
  """Splits labeled segments into training vs. held-out validation windows."""
  train_set = set(train_kinds)
  val_set = set(val_kinds)
  train = [s for s in segments if s.get("kind") in train_set]
  val = [s for s in segments if s.get("kind") in val_set]
  return train, val


def compute_repeatability_floor(
    telemetry: dict[str, Any], segments: Sequence[dict[str, Any]]
) -> dict[str, Any] | None:
  """Computes the single-run hardware repeatability floor in mrad per joint.

  The pairwise difference between two back-to-back runs (`validation` and
  `repeat`) has variance `2 * sigma^2` (assuming independent trial-to-trial
  noise `sigma`), whereas an ideal deterministic model predicting the mean has
  single-run RMSE `sigma`. Dividing `RMS(q_val - q_repeat)` by `sqrt(2)` yields
  an apples-to-apples lower bound on single-run model RMSE.
  """
  val_segs = [s for s in segments if s.get("kind") == "validation"]
  rep_segs = [s for s in segments if s.get("kind") == "repeat"]
  if not val_segs or not rep_segs:
    return None
  q_meas = np.asarray(telemetry["q_meas"], dtype=np.float64)
  v0, v1 = int(val_segs[0]["idx0"]), int(val_segs[0]["idx1"])
  r0, r1 = int(rep_segs[0]["idx0"]), int(rep_segs[0]["idx1"])
  n = min(v1 - v0, r1 - r0)
  if n <= 0:
    return None
  diff_mrad = 1000.0 * (q_meas[v0 : v0 + n] - q_meas[r0 : r0 + n])
  # Divide pairwise two-run RMS by sqrt(2) to obtain the single-run sigma floor.
  per_joint = np.sqrt(np.mean(diff_mrad**2, axis=0)) / np.sqrt(2.0)
  return {
      "units": "mrad",
      "samples": int(n),
      "per_joint_rmse_mrad": [float(x) for x in per_joint],
      "mean_rmse_mrad": float(np.mean(per_joint)),
  }


def _resolve_mjcf_spec(
    robot_spec: specs.RobotSpec, mjcf_path: str | Path | None = None
) -> Any:
  """Loads an MjSpec from an explicit XML path or built-in Menagerie path."""
  import mujoco  # pylint: disable=g-import-not-at-top

  if mjcf_path is not None:
    p = Path(mjcf_path)
    if not p.is_file():
      raise FileNotFoundError(f"MJCF file not found: {p}")
    return mujoco.MjSpec.from_file(str(p))

  resolved = drivers.resolve_menagerie_path(robot_spec.menagerie_rel_xml)
  if resolved is None:
    raise FileNotFoundError(
        f"Could not locate MJCF {robot_spec.menagerie_rel_xml!r} for"
        f" robot={robot_spec.name!r}; pass --mjcf=/path/to/model.xml."
    )
  return mujoco.MjSpec.from_file(str(resolved))


def _strip_arm_prefix(joint_name: str, arm_name: str) -> str:
  for prefix in (f"{arm_name}_", f"{arm_name}/", "left_", "right_"):
    if joint_name.startswith(prefix):
      return joint_name[len(prefix) :]
  return joint_name


def _resolve_joint_and_actuator_names(
    model: Any, arm_spec: specs.ArmSpec, arm_name: str
) -> tuple[tuple[str, ...], tuple[str, ...], tuple[int, ...]]:
  """Resolves active joint and actuator names on `model`."""
  import mujoco  # pylint: disable=g-import-not-at-top

  model_joints = [
      mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_JOINT, i) or f"joint_{i}"
      for i in range(model.njnt)
  ]
  joint_set = set(model_joints)

  resolved_joints: list[str] = []
  for jname in arm_spec.joint_names:
    if jname in joint_set:
      resolved_joints.append(jname)
      continue
    stripped = _strip_arm_prefix(jname, arm_name)
    if stripped in joint_set:
      resolved_joints.append(stripped)
      continue
    raise ValueError(
        f"Joint {jname!r} (or {stripped!r}) not found in MuJoCo model;"
        f" available joints: {model_joints}"
    )

  # Map each joint to its actuator (by joint transmission ID, then name).
  jnt_to_act: dict[int, int] = {}
  for a in range(model.nu):
    if model.actuator_trntype[a] == mujoco.mjtTrn.mjTRN_JOINT:
      jnt_to_act[int(model.actuator_trnid[a, 0])] = a

  act_names: list[str] = []
  act_indices: list[int] = []
  for jname in resolved_joints:
    jid = int(model.joint(jname).id)
    aid = jnt_to_act.get(jid)
    if aid is None:
      raise ValueError(
          "No joint-transmitted actuator found in MuJoCo model for joint"
          f" {jname!r}."
      )
    aname = mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_ACTUATOR, aid)
    if not aname:
      raise ValueError(f"Actuator index {aid} for joint {jname!r} is unnamed.")
    act_names.append(aname)
    act_indices.append(aid)

  return tuple(resolved_joints), tuple(act_names), tuple(act_indices)


def _has_valid_torque(
    telemetry: dict[str, Any], segments: Sequence[dict[str, Any]]
) -> bool:
  """Returns True when `tau_j` has finite non-zero torque across segments."""
  if "tau_j" not in telemetry:
    return False
  tau = np.asarray(telemetry["tau_j"], dtype=np.float64)
  q = np.asarray(telemetry["q_meas"], dtype=np.float64)
  if tau.shape != q.shape:
    return False
  checked = False
  max_abs = 0.0
  for seg in segments:
    i0, i1 = int(seg["idx0"]), int(seg["idx1"])
    if i1 - i0 < 5:
      continue
    chunk = tau[i0:i1]
    if not np.all(np.isfinite(chunk)):
      return False
    checked = True
    max_abs = max(max_abs, float(np.max(np.abs(chunk))))
  return checked and max_abs > 1e-6


def _accepts_kwarg(fn: Any, kwarg: str) -> bool:
  """Checks whether callable `fn` accepts `kwarg` (explicitly or **kwargs)."""
  try:
    sig = inspect.signature(fn)
  except (TypeError, ValueError):
    return False
  for p in sig.parameters.values():
    if p.kind == inspect.Parameter.VAR_KEYWORD or p.name == kwarg:
      return True
  return False


def _add_model_gravcomp_to_torque_pred(
    pred_ts: Any,
    model: Any,
    mapping: ModelMapping,
) -> Any:
  """Adds live `qfrc_gravcomp` to predicted `actuator_force` torque columns."""
  if not (
      mapping.gravcomp
      and mapping.torque_is_total
      and mapping.torque_sensor_names
      and hasattr(model, "nq")
  ):
    return pred_ts
  n_pos = len(mapping.sensor_names)
  data_arr = np.asarray(pred_ts.data, dtype=np.float64)
  if data_arr.ndim != 2 or data_arr.shape[1] < n_pos + len(
      mapping.torque_sensor_names
  ):
    return pred_ts

  import mujoco  # pylint: disable=g-import-not-at-top

  mj_data = mujoco.MjData(model)
  qpos_indices = [int(model.joint(jn).qposadr[0]) for jn in mapping.joint_names]
  dof_indices = [int(model.joint(jn).dofadr[0]) for jn in mapping.joint_names]
  out_data = data_arr.copy()
  for r in range(out_data.shape[0]):
    mj_data.qpos[:] = mapping.qpos_default
    for col, qa in enumerate(qpos_indices):
      mj_data.qpos[qa] = float(out_data[r, col])
    mujoco.mj_kinematics(model, mj_data)
    mujoco.mj_comPos(model, mj_data)
    mujoco.mj_passive(model, mj_data)
    for col, da in enumerate(dof_indices):
      out_data[r, n_pos + col] += float(mj_data.qfrc_gravcomp[da])

  if hasattr(pred_ts, "signal_mapping"):
    return type(pred_ts)(
        pred_ts.times, out_data, signal_mapping=pred_ts.signal_mapping
    )
  return type(pred_ts)(pred_ts.times, out_data)


def _slice_pred_to_measured_mapping(pred: Any, meas: Any) -> Any:
  """Slices `pred` columns to match `meas.signal_mapping` when MJCF has extra sensors."""
  p_map = getattr(pred, "signal_mapping", None)
  m_map = getattr(meas, "signal_mapping", None)
  if not (isinstance(p_map, Mapping) and isinstance(m_map, Mapping) and m_map):
    return pred
  if p_map == m_map:
    return pred
  col_pairs: list[tuple[int, int]] = []
  for name, (_, m_idx) in m_map.items():
    if name not in p_map:
      return pred
    _, p_idx = p_map[name]
    for mi, pi in zip(np.atleast_1d(m_idx), np.atleast_1d(p_idx)):
      col_pairs.append((int(mi), int(pi)))
  if not col_pairs:
    return pred
  col_pairs.sort(key=lambda pair: pair[0])
  pred_cols = [pi for _, pi in col_pairs]
  sliced_data = np.asarray(pred.data, dtype=np.float64)[:, pred_cols]
  return type(pred)(pred.times, sliced_data, signal_mapping=m_map)


def _make_physical_residual_modifier(
    sysid_mod: Any,
    sensor_weights: dict[str, float] | None,
    mapping: ModelMapping | None = None,
) -> Any:
  """Builds a coordinate-invariant residual callback (avoids 1/||q|| blowup).

  mujoco.sysid's default residual divides each segment and sensor by
  `||measured_data|| / sqrt(2)`, which amplifies static hold noise on joints
  near 0 rad by orders of magnitude relative to joints at nonzero angles.
  This callback uses physical radians for positions and `sensor_weights`
  (e.g. `torque_weight / tau_max`) for torques directly. When `mapping.gravcomp`
  and `mapping.torque_is_total` are True, it adds the candidate model's
  `qfrc_gravcomp` to predicted `actuator_force` so total simulated torque is
  compared against total measured `tau_j`.
  """
  sm = getattr(sysid_mod, "signal_modifier", None)
  if sm is None or not (
      hasattr(sm, "apply_delayed_ts_window") and hasattr(sm, "weighted_diff")
  ):
    return None

  def _modify(
      params: Any,
      pred_sensordata: Any,
      measured_sensordata: Any,
      model: Any,
      return_pred_all: bool,
      state: Any = None,
  ) -> tuple[np.ndarray, Any, Any]:
    del params, return_pred_all, state
    meas = sm.apply_delayed_ts_window(
        measured_sensordata, pred_sensordata, 0.0, 0.0
    )
    pred = pred_sensordata.resample(meas.times)
    pred = _slice_pred_to_measured_mapping(pred, meas)
    if mapping is not None and mapping.gravcomp and mapping.torque_is_total:
      pred = _add_model_gravcomp_to_torque_pred(pred, model, mapping)
    m_map = getattr(meas, "signal_mapping", None)
    if (
        isinstance(sensor_weights, Mapping)
        and isinstance(m_map, Mapping)
        and m_map
    ):
      w = np.ones(meas.data.shape[1], dtype=np.float64)
      for sname, (_, m_idx) in m_map.items():
        if sname in sensor_weights:
          w[np.atleast_1d(m_idx)] = float(sensor_weights[sname])
      res = (
          np.asarray(pred.data, dtype=np.float64)
          - np.asarray(meas.data, dtype=np.float64)
      ) * w
    else:
      res = sm.weighted_diff(
          predicted_data=pred.data,
          measured_data=meas.data,
          model=model,
          sensor_weights=sensor_weights,
      )
    return res, pred, meas

  return _modify


def _extract_arm_probe(
    telemetry: Mapping[str, Any], arm: str
) -> dict[str, Any]:
  """Extracts probed controller gains, gravcomp factor, and effort mode."""
  if "metadata_json" not in telemetry:
    return {}
  try:
    meta = json.loads(str(telemetry["metadata_json"].item()))
  except (ValueError, TypeError):
    return {}
  probe = meta.get("probe") or {}
  arm_probe = (probe.get("arms") or {}).get(arm) or {}
  kp = arm_probe.get("kp") if "kp" in arm_probe else probe.get("kp")
  kd = arm_probe.get("kd") if "kd" in arm_probe else probe.get("kd")
  if kd is None:
    kd = arm_probe.get("kv") if "kv" in arm_probe else probe.get("kv")
  gc_factor = (
      arm_probe.get("gravity_comp_factor")
      if "gravity_comp_factor" in arm_probe
      else probe.get("gravity_comp_factor")
  )
  effort_mode = (
      arm_probe.get("effort_mode")
      if "effort_mode" in arm_probe
      else probe.get("effort_mode")
  )
  gc_val: float | list[float] = 1.0
  if gc_factor is not None:
    arr = np.asarray(gc_factor, dtype=np.float64).ravel()
    if arr.size == 1 and np.isfinite(arr[0]):
      gc_val = float(arr[0])
    elif arr.size > 1 and np.all(np.isfinite(arr)):
      gc_val = [float(x) for x in arr]
  return {
      "driver": str(probe.get("driver") or ""),
      "use_sim": bool(meta.get("use_sim", False)),
      "kp": kp,
      "kd": kd,
      "gravity_comp_factor": gc_val,
      "effort_mode": str(effort_mode or ""),
  }


def _apply_probed_gains_to_spec(
    mj_spec: Any,
    act_names: Sequence[str],
    probed_kp: Sequence[float] | None,
    probed_kd: Sequence[float] | None,
) -> None:
  """Applies probed SI position-actuator (kp, kd) gains onto `mj_spec`."""
  n_act = len(act_names)
  if probed_kp is not None and len(probed_kp) >= n_act:
    for aname, kp_val in zip(act_names, probed_kp[:n_act], strict=True):
      act = mj_spec.actuator(aname)
      kp_f = float(kp_val)
      if np.isfinite(kp_f) and kp_f > 0.0:
        gain = np.asarray(act.gainprm, dtype=np.float64).copy()
        bias = np.asarray(act.biasprm, dtype=np.float64).copy()
        gain[0] = kp_f
        bias[1] = -kp_f
        act.gainprm = gain
        act.biasprm = bias
  if probed_kd is not None and len(probed_kd) >= n_act:
    for aname, kd_val in zip(act_names, probed_kd[:n_act], strict=True):
      act = mj_spec.actuator(aname)
      kd_f = float(kd_val)
      if np.isfinite(kd_f) and kd_f >= 0.0:
        bias = np.asarray(act.biasprm, dtype=np.float64).copy()
        bias[2] = -kd_f
        act.biasprm = bias


def _arm_subtree_body_names(model: Any, joint_names: Sequence[str]) -> set[str]:
  """Returns body names in the active arm's kinematic subtree."""
  import mujoco  # pylint: disable=g-import-not-at-top

  arm_roots = {
      int(model.jnt_bodyid[int(model.joint(jn).id)]) for jn in joint_names
  }
  subtree: set[str] = set()
  for bid in range(1, model.nbody):
    cur = bid
    while cur > 0:
      if cur in arm_roots:
        bname = mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_BODY, bid)
        if bname:
          subtree.add(bname)
        break
      cur = int(model.body_parentid[cur])
  return subtree


def prepare_spec_and_mapping(
    robot_spec: specs.RobotSpec,
    arm_name: str,
    mjcf_path: str | Path | None = None,
    timestep: float = 0.002,
    *,
    disable_contacts: bool = True,
    gravcomp: bool = False,
    gravity_comp_factor: float | Sequence[float] = 1.0,
    include_torque: bool = False,
    torque_is_total: bool = False,
    probed_kp: Sequence[float] | None = None,
    probed_kd: Sequence[float] | None = None,
) -> tuple[Any, ModelMapping]:
  """Loads MjSpec, adds joint-pos (and optional torque) sensors, maps state."""
  import mujoco  # pylint: disable=g-import-not-at-top

  if arm_name not in robot_spec.arms:
    raise ValueError(
        f"Unknown arm {arm_name!r} for robot {robot_spec.name!r}; available:"
        f" {sorted(robot_spec.arms)}"
    )
  arm_spec = robot_spec.arms[arm_name]
  mj_spec = _resolve_mjcf_spec(robot_spec, mjcf_path=mjcf_path)
  mj_spec.option.timestep = float(timestep)
  orig_disableflags = int(mj_spec.option.disableflags)
  if disable_contacts:
    mj_spec.option.disableflags = orig_disableflags | int(
        mujoco.mjtDisableBit.mjDSBL_CONTACT
    )

  probe_model = mj_spec.compile()
  joint_names, act_names, act_indices = _resolve_joint_and_actuator_names(
      probe_model, arm_spec, arm_name
  )

  # Apply probed SI controller gains onto MjSpec before freezing or fitting.
  _apply_probed_gains_to_spec(mj_spec, act_names, probed_kp, probed_kd)

  if gravcomp:
    joint_body_idx: dict[str, int] = {}
    for j_idx, jname in enumerate(joint_names):
      bid = int(probe_model.jnt_bodyid[int(probe_model.joint(jname).id)])
      bname = mujoco.mj_id2name(probe_model, mujoco.mjtObj.mjOBJ_BODY, bid)
      if bname:
        joint_body_idx[bname] = j_idx

    gc_vec: list[float] | None = None
    gc_scale = 1.0
    if isinstance(gravity_comp_factor, (list, tuple, np.ndarray)):
      arr = np.asarray(gravity_comp_factor, dtype=np.float64).ravel()
      if arr.size == 1 and np.isfinite(arr[0]):
        gc_scale = float(arr[0])
      elif arr.size >= len(joint_names) and np.all(
          np.isfinite(arr[: len(joint_names)])
      ):
        gc_vec = [float(x) for x in arr[: len(joint_names)]]
      elif arr.size > 0 and np.all(np.isfinite(arr)):
        gc_scale = float(np.mean(arr))
    else:
      gc_scale = float(gravity_comp_factor)

    # Preserve intentionally uncompensated bodies (e.g. wrist_camera with
    # gravcomp=0 in yam_linear_4310.xml) when the MJCF already authors
    # gravcomp on its firmware-compensated kinematic chain. Apply per-joint
    # factors only to their owning arm joint bodies so gripper fingers/pads
    # and opposite arms are not uniformly scaled.
    authored_gc_bodies = [
        b
        for b in mj_spec.bodies
        if b.name != "world" and float(getattr(b, "gravcomp", 0.0)) > 0.0
    ]
    if authored_gc_bodies:
      for body in authored_gc_bodies:
        if body.name in joint_body_idx:
          factor = (
              gc_vec[joint_body_idx[body.name]]
              if gc_vec is not None
              else gc_scale
          )
          body.gravcomp = float(body.gravcomp) * factor
    else:
      arm_bodies = _arm_subtree_body_names(probe_model, joint_names)
      # Map each descendant body in the active arm's subtree to its nearest
      # ancestor joint index so distal accessories/grippers inherit that joint's
      # gravcomp factor even when gravity_comp_factor is a per-joint vector.
      body_to_jidx: dict[str, int] = {}
      if gc_vec is not None:
        bid_to_jidx = {
            int(probe_model.jnt_bodyid[int(probe_model.joint(jn).id)]): j_idx
            for j_idx, jn in enumerate(joint_names)
        }
        for bid in range(1, probe_model.nbody):
          bname = mujoco.mj_id2name(probe_model, mujoco.mjtObj.mjOBJ_BODY, bid)
          if not bname or bname not in arm_bodies:
            continue
          cur = bid
          while cur > 0:
            if cur in bid_to_jidx:
              body_to_jidx[bname] = bid_to_jidx[cur]
              break
            cur = int(probe_model.body_parentid[cur])
      for body in mj_spec.bodies:
        if body.name in joint_body_idx:
          body.gravcomp = (
              gc_vec[joint_body_idx[body.name]]
              if gc_vec is not None
              else gc_scale
          )
        elif body.name in arm_bodies:
          if gc_vec is not None and body.name in body_to_jidx:
            body.gravcomp = gc_vec[body_to_jidx[body.name]]
          else:
            body.gravcomp = gc_scale
  else:
    # When gravcomp is disabled (e.g. link-mass fitting), clear any XML-authored
    # gravcomp on active-arm bodies so gravity torques remain observable.
    arm_bodies = _arm_subtree_body_names(probe_model, joint_names)
    for body in mj_spec.bodies:
      if (
          body.name in arm_bodies
          and float(getattr(body, "gravcomp", 0.0)) > 0.0
      ):
        body.gravcomp = 0.0

  # Add a mjSENS_JOINTPOS sensor for each active joint if not already present.
  existing_sensors = {s.name for s in mj_spec.sensors}
  sensor_names: list[str] = []
  for jname in joint_names:
    sname = f"{jname}_pos"
    if sname not in existing_sensors:
      sensor = mj_spec.add_sensor(name=sname)
      sensor.type = mujoco.mjtSensor.mjSENS_JOINTPOS
      sensor.objtype = mujoco.mjtObj.mjOBJ_JOINT
      sensor.objname = jname
      existing_sensors.add(sname)
    sensor_names.append(sname)

  torque_sensor_names: list[str] = []
  if include_torque:
    for aname in act_names:
      tname = f"{aname}_frc"
      if tname not in existing_sensors:
        tsensor = mj_spec.add_sensor(name=tname)
        tsensor.type = mujoco.mjtSensor.mjSENS_ACTUATORFRC
        tsensor.objtype = mujoco.mjtObj.mjOBJ_ACTUATOR
        tsensor.objname = aname
        existing_sensors.add(tname)
      torque_sensor_names.append(tname)

  model = mj_spec.compile()
  data = mujoco.MjData(model)
  if model.nkey > 0:
    mujoco.mj_resetDataKeyframe(model, data, 0)
  qpos_default = data.qpos.copy()
  ctrl_default = (
      data.ctrl.copy()
      if model.nkey > 0
      else np.zeros(model.nu, dtype=np.float64)
  )

  # Initialize any non-active arms in a bimanual model to folded/home pose.
  model_jnt_names = {
      mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_JOINT, i)
      for i in range(model.njnt)
  }
  jnt_to_act = {
      int(model.actuator_trnid[a, 0]): a
      for a in range(model.nu)
      if model.actuator_trntype[a] == mujoco.mjtTrn.mjTRN_JOINT
  }
  for other_name, other_arm in robot_spec.arms.items():
    if other_name == arm_name:
      continue
    pose = (
        other_arm.folded_q
        if other_arm.folded_q is not None
        else other_arm.home_q
    )
    for jn, val in zip(other_arm.joint_names, pose, strict=True):
      if jn in model_jnt_names:
        j = model.joint(jn)
        qpos_default[int(j.qposadr[0])] = float(val)
        aid = jnt_to_act.get(int(j.id))
        if aid is not None:
          ctrl_default[aid] = float(val)

  mapping = ModelMapping(
      arm_name=arm_name,
      joint_names=joint_names,
      actuator_names=act_names,
      actuator_indices=act_indices,
      sensor_names=tuple(sensor_names),
      qpos_default=qpos_default,
      ctrl_default=ctrl_default,
      orig_disableflags=orig_disableflags,
      torque_sensor_names=tuple(torque_sensor_names),
      gravcomp=bool(gravcomp),
      torque_is_total=bool(torque_is_total),
  )
  return mj_spec, mapping


def _segment_times(
    telemetry: dict[str, Any], i0: int, i1: int
) -> tuple[np.ndarray, np.ndarray]:
  """Returns zero-based (obs_times, ctrl_times) in seconds for [i0:i1]."""
  t_base = np.asarray(telemetry["t"][i0:i1], dtype=np.float64)
  t_rel = t_base - t_base[0]

  obs_ns = telemetry.get("t_obs_ns")
  cmd_ns = telemetry.get("t_cmd_ns")
  if obs_ns is not None and cmd_ns is not None:
    o = np.asarray(obs_ns[i0:i1], dtype=np.int64)
    c = np.asarray(cmd_ns[i0:i1], dtype=np.int64)
    if o.size >= 2 and np.all(np.diff(o) > 0) and np.all(np.diff(c) > 0):
      t0 = o[0]
      return (o - t0) * 1e-9, (c - t0) * 1e-9
  return t_rel, t_rel.copy()


DEFAULT_PRE_ROLL_S = 0.5
PRE_ROLL_KINDS = ("hold", "pass")


def build_model_sequences(
    telemetry: dict[str, Any],
    segments: Sequence[dict[str, Any]],
    mj_spec: Any,
    mapping: ModelMapping,
    name: str,
    sysid_mod: Any,
    *,
    pre_roll_s: float = DEFAULT_PRE_ROLL_S,
) -> Any:
  """Converts telemetry segments into a `mujoco.sysid.ModelSequences`.

  For `hold` and `pass` segments, includes up to `pre_roll_s` seconds of the
  preceding recorded approach ramp in `initial_state` and `controls`, while
  keeping `sensordata` restricted to `[i0:i1]`. This lets MuJoCo physically
  approach from the real `+`/`-` direction and settle before scoring begins,
  eliminating `qpos0` snap-back while preserving `+`/`-` friction hysteresis.
  """
  if not segments:
    raise ValueError(f"No segments supplied for ModelSequences {name!r}.")

  import mujoco  # pylint: disable=g-import-not-at-top

  model = mj_spec.compile()
  t_all = np.asarray(telemetry["t"], dtype=np.float64)
  q_meas_all = np.asarray(telemetry["q_meas"], dtype=np.float64)
  dq_meas_all = (
      np.asarray(telemetry["dq_meas"], dtype=np.float64)
      if "dq_meas" in telemetry
      else None
  )
  q_cmd_all = np.asarray(telemetry["q_cmd"], dtype=np.float64)
  use_torque = bool(mapping.torque_sensor_names) and ("tau_j" in telemetry)
  tau_all = (
      np.asarray(telemetry["tau_j"], dtype=np.float64) if use_torque else None
  )
  all_sensor_names = list(mapping.sensor_names) + (
      list(mapping.torque_sensor_names) if use_torque else []
  )

  seq_names: list[str] = []
  initial_states: list[np.ndarray] = []
  controls: list[Any] = []
  sensordata: list[Any] = []

  qpos_indices = [int(model.joint(jn).qposadr[0]) for jn in mapping.joint_names]
  dof_indices = [int(model.joint(jn).dofadr[0]) for jn in mapping.joint_names]

  for k, seg in enumerate(segments):
    i0, i1 = int(seg["idx0"]), int(seg["idx1"])
    if i1 - i0 < 5:
      continue
    if pre_roll_s > 0.0 and seg.get("kind") in PRE_ROLL_KINDS and i0 > 0:
      i_pre = int(
          np.searchsorted(
              t_all[:i0], float(t_all[i0]) - pre_roll_s, side="left"
          )
      )
      i_pre = max(0, min(i_pre, i0))
    else:
      i_pre = i0
    offset = i0 - i_pre
    obs_t_full, ctrl_t_full = _segment_times(telemetry, i_pre, i1)
    obs_t = obs_t_full[offset:]
    q_init_seg = q_meas_all[i_pre:i1]
    q_seg = q_meas_all[i0:i1]
    cmd_seg = q_cmd_all[i_pre:i1]
    if dq_meas_all is not None and np.all(np.isfinite(dq_meas_all[i_pre:i1])):
      dq_init_seg = dq_meas_all[i_pre:i1]
    else:
      dq_init_seg = np.gradient(q_init_seg, obs_t_full, axis=0)

    qpos0 = mapping.qpos_default.copy()
    qvel0 = np.zeros(model.nv, dtype=np.float64)
    for col, (qa, da) in enumerate(zip(qpos_indices, dof_indices, strict=True)):
      qpos0[qa] = float(q_init_seg[0, col])
      qvel0[da] = float(dq_init_seg[0, col])

    full_ctrl = np.broadcast_to(
        mapping.ctrl_default, (cmd_seg.shape[0], model.nu)
    ).copy()
    for col, aid in enumerate(mapping.actuator_indices):
      full_ctrl[:, aid] = cmd_seg[:, col]

    if use_torque and tau_all is not None:
      tau_seg = tau_all[i0:i1]
      # Compare measured torque directly: when gravcomp=True and tau_j is total
      # motor torque, `_make_physical_residual_modifier` adds the candidate
      # model's live `qfrc_gravcomp` to predicted `actuator_force` instead of
      # pre-subtracting frozen CAD gravity.
      obs_data = np.hstack([q_seg, tau_seg])
    else:
      obs_data = q_seg

    label = (
        f"{seg.get('kind', 'seg')}_{k:02d}"
        f"_p{seg.get('pose', 0)}_c{seg.get('cycle', 0)}"
    )
    seq_names.append(label)
    initial_states.append(sysid_mod.create_initial_state(model, qpos0, qvel0))
    controls.append(
        sysid_mod.TimeSeries.from_control_names(ctrl_t_full, full_ctrl, model)
    )
    sensordata.append(
        sysid_mod.TimeSeries.from_names(
            obs_t, obs_data, model, names=all_sensor_names
        )
    )

  if not seq_names:
    raise ValueError(f"All segments for {name!r} had fewer than 2 samples.")

  return sysid_mod.ModelSequences(
      name=name,
      spec=mj_spec,
      sequence_name=seq_names,
      initial_state=initial_states,
      control=controls,
      sensordata=sensordata,
      allow_missing_sensors=True,
  )


def _set_joint_damping(spec: Any, joint_name: str, value: float) -> None:
  """Sets linear joint damping on MjsJoint (handles scalar or poly array)."""
  jnt = spec.joint(joint_name)
  cur = np.asarray(jnt.damping, dtype=np.float64)
  if cur.ndim > 0 and cur.size > 1:
    updated = cur.copy()
    updated[0] = value
    jnt.damping = updated
  else:
    jnt.damping = value


def _set_body_mass_scaled(
    mj_spec: Any,
    body_name: str,
    new_mass: float,
    nom_mass: float,
    nom_inertia: tuple[float, ...] | None = None,
    nom_ipos: Sequence[float] | None = None,
    nom_iquat: Sequence[float] | None = None,
) -> None:
  """Updates a body's mass and scales its nominal inertia proportionally.

  Also materializes explicit inertial properties when `nom_ipos`/`nom_iquat`
  are provided so any un-baked `MjSpec` copy (such as `val_ms.spec`) scales
  mass and inertia cleanly on geom-inferred and `fullinertia` bodies.
  """
  body = mj_spec.body(body_name)
  scale = float(new_mass) / max(float(nom_mass), 1e-9)
  if nom_ipos is not None and nom_iquat is not None:
    if hasattr(body, "explicitinertial"):
      body.explicitinertial = True
    if hasattr(body, "fullinertia"):
      body.fullinertia = [float("nan")] * 6
    body.ipos = [float(x) for x in nom_ipos]
    body.iquat = [float(x) for x in nom_iquat]
    if hasattr(body, "ialt"):
      import mujoco  # pylint: disable=g-import-not-at-top

      if hasattr(mujoco.mjtOrientation, "mjORIENTATION_QUAT"):
        body.ialt.type = mujoco.mjtOrientation.mjORIENTATION_QUAT
  body.mass = float(new_mass)
  if nom_inertia is not None:
    base_inertia = nom_inertia
  else:
    raw_inertia = getattr(body, "inertia", None)
    base_inertia = (
        tuple(float(x) for x in raw_inertia) if raw_inertia is not None else ()
    )
  if base_inertia and any(x > 0.0 for x in base_inertia):
    body.inertia = [max(x * scale, 1e-12) for x in base_inertia]


def _set_body_gravcomp(mj_spec: Any, body_name: str, value: float) -> None:
  """Updates a body's gravcomp multiplier on MjsBody."""
  mj_spec.body(body_name).gravcomp = float(value)


def _has_gravity_torque_path(model: Any, data: Any, body_id: int) -> bool:
  """Returns True if `body_id` has an upstream non-vertical movable joint."""
  g = np.asarray(model.opt.gravity, dtype=np.float64)
  g_norm = float(np.linalg.norm(g))
  if g_norm <= 1e-9:
    return False
  g_unit = g / g_norm
  bid = int(body_id)
  while bid > 0:
    j_adr = int(model.body_jntadr[bid])
    j_num = int(model.body_jntnum[bid])
    for j in range(j_adr, j_adr + j_num):
      axis = np.asarray(data.xaxis[j], dtype=np.float64)
      if abs(float(np.dot(axis, g_unit))) < 0.95:
        return True
    bid = int(model.body_parentid[bid])
  return False


def _detect_gravcomp(
    telemetry: Mapping[str, Any], arm: str, default: bool = False
) -> bool:
  """Auto-detects firmware gravity compensation from telemetry metadata_json."""
  if "metadata_json" not in telemetry:
    return bool(default)
  try:
    meta = json.loads(str(telemetry["metadata_json"].item()))
  except (ValueError, TypeError):
    return bool(default)
  probe = meta.get("probe") or {}
  arm_probe = (probe.get("arms") or {}).get(arm) or {}
  if "use_gravity_comp" in arm_probe:
    return bool(arm_probe["use_gravity_comp"])
  if "use_gravity_comp" in probe:
    return bool(probe["use_gravity_comp"])
  return bool(default)


def build_default_parameters(
    mj_spec: Any,
    mapping: ModelMapping,
    sysid_mod: Any,
    *,
    fit_gains: bool = True,
    freeze_kp: Sequence[str] = (),
    freeze_params: Sequence[str] = (),
) -> Any:
  """Builds a `sysid.ParameterDict` for joint dynamics, optional PD, and gravity."""
  import mujoco  # pylint: disable=g-import-not-at-top

  model = mj_spec.compile()
  params = sysid_mod.ParameterDict()
  is_pos_act = getattr(
      getattr(sysid_mod, "model_modifier", None), "is_position_actuator", None
  )

  for jname, aname in zip(
      mapping.joint_names, mapping.actuator_names, strict=True
  ):
    dof = int(model.joint(jname).dofadr[0])

    arm_nom = max(float(model.dof_armature[dof]), 1e-4)
    params.add(
        sysid_mod.Parameter(
            f"{jname}_armature",
            nominal=arm_nom,
            min_value=1e-5,
            max_value=max(2.0, 10.0 * arm_nom),
            modifier=lambda s, p, n=jname: setattr(
                s.joint(n), "armature", float(p.value[0])
            ),
        )
    )

    fric_nom = max(float(model.dof_frictionloss[dof]), 1e-3)
    params.add(
        sysid_mod.Parameter(
            f"{jname}_frictionloss",
            nominal=fric_nom,
            min_value=0.0,
            max_value=max(10.0, 10.0 * fric_nom),
            modifier=lambda s, p, n=jname: setattr(
                s.joint(n), "frictionloss", float(p.value[0])
            ),
        )
    )

    damp_nom = max(float(model.dof_damping[dof]), 1e-3)
    params.add(
        sysid_mod.Parameter(
            f"{jname}_damping",
            nominal=damp_nom,
            min_value=0.0,
            max_value=max(20.0, 10.0 * damp_nom),
            modifier=lambda s, p, n=jname: _set_joint_damping(
                s, n, float(p.value[0])
            ),
        )
    )

    act = model.actuator(aname)
    spec_act = mj_spec.actuator(aname)
    if fit_gains and (callable(is_pos_act) and is_pos_act(spec_act)):
      kp_nom = max(float(act.gainprm[0]), 1.0)
      params.add(
          sysid_mod.Parameter(
              f"{aname}_kp",
              nominal=kp_nom,
              min_value=max(0.5, 0.1 * kp_nom),
              max_value=max(500.0, 5.0 * kp_nom),
              modifier=lambda s, p, n=aname: sysid_mod.apply_pgain(
                  s, n, float(p.value[0])
              ),
          )
      )
      kv_raw = float(-act.biasprm[2])
      if kv_raw > 1e-6:
        params.add(
            sysid_mod.Parameter(
                f"{aname}_kv",
                nominal=kv_raw,
                min_value=max(1e-3, 0.05 * kv_raw),
                max_value=max(100.0, 5.0 * kv_raw),
                modifier=lambda s, p, n=aname: sysid_mod.apply_dgain(
                    s, n, float(p.value[0])
                ),
            )
        )
        # Avoid 100% collinearity between joint damping and actuator kv.
        params[f"{jname}_damping"].frozen = True

  # Mutually exclusive automatic gravity identification on gravity-loaded links:
  # - gravcomp=True: fit per-body gravcomp (captures imperfect firmware comp).
  # - gravcomp=False: fit per-body mass (static gravity torques anchor masses).
  data_kin = mujoco.MjData(model)
  data_kin.qpos[:] = mapping.qpos_default
  mujoco.mj_kinematics(model, data_kin)
  seen_bodies: set[str] = set()
  for jname in mapping.joint_names:
    body_id = int(model.jnt_bodyid[int(model.joint(jname).id)])
    bname = mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_BODY, body_id) or ""
    if not bname or bname == "world" or bname in seen_bodies:
      continue
    mass_nom = float(model.body_mass[body_id])
    if mass_nom <= 1e-4 or not _has_gravity_torque_path(
        model, data_kin, body_id
    ):
      continue
    seen_bodies.add(bname)
    if mapping.gravcomp:
      gc_nom = float(model.body_gravcomp[body_id])
      if gc_nom <= 0.0:
        continue
      params.add(
          sysid_mod.Parameter(
              f"{bname}_gravcomp",
              nominal=gc_nom,
              min_value=max(0.0, gc_nom - 0.5),
              max_value=gc_nom + 0.5,
              modifier=lambda s, p, n=bname: _set_body_gravcomp(
                  s, n, float(p.value[0])
              ),
          )
      )
    else:
      spec_body = mj_spec.body(bname)
      # Bake compiled inertial properties onto `spec_body` once so that both
      # geom-inferred bodies (ipos[0] == NaN) and `<inertial fullinertia>`
      # bodies scale mass and inertia cleanly and export `<inertial>` to XML.
      compiled_inertia = tuple(
          float(x)
          for x in np.asarray(model.body_inertia[body_id], dtype=np.float64)
      )
      compiled_ipos = [
          float(x)
          for x in np.asarray(model.body_ipos[body_id], dtype=np.float64)
      ]
      compiled_iquat = [
          float(x)
          for x in np.asarray(model.body_iquat[body_id], dtype=np.float64)
      ]
      if hasattr(spec_body, "explicitinertial"):
        spec_body.explicitinertial = True
      if hasattr(spec_body, "fullinertia"):
        spec_body.fullinertia = [float("nan")] * 6
      spec_body.mass = mass_nom
      spec_body.inertia = list(compiled_inertia)
      spec_body.ipos = compiled_ipos
      spec_body.iquat = compiled_iquat
      if hasattr(spec_body, "ialt") and hasattr(
          mujoco.mjtOrientation, "mjORIENTATION_QUAT"
      ):
        spec_body.ialt.type = mujoco.mjtOrientation.mjORIENTATION_QUAT
      params.add(
          sysid_mod.Parameter(
              f"{bname}_mass",
              nominal=mass_nom,
              min_value=max(1e-4, 0.3 * mass_nom),
              max_value=3.0 * mass_nom,
              modifier=lambda s, p, n=bname, m0=mass_nom, i0=compiled_inertia, ip0=tuple(
                  compiled_ipos
              ), iq0=tuple(
                  compiled_iquat
              ): _set_body_mass_scaled(
                  s, n, float(p.value[0]), m0, i0, ip0, iq0
              ),
          )
      )

  for name in freeze_kp:
    key = name if name.endswith("_kp") else f"{name}_kp"
    if key in params:
      params[key].frozen = True
  for name in freeze_params:
    if name not in params:
      raise ValueError(f"Unknown parameter in freeze_params: {name!r}.")
    params[name].frozen = True

  return params


def _unidentified_reason(
    value: float,
    nominal: float,
    bounds: tuple[float, float],
    half_width: float | None,
) -> str | None:
  """Classifies why a scalar parameter is not well-identified, or None."""
  lo, hi = bounds
  if min(value - lo, hi - value) <= 1e-3 * (hi - lo):
    return "at bound"
  if half_width is None or not np.isfinite(half_width):
    return "wide interval"
  if abs(value - nominal) <= half_width:
    return "interval contains nominal"
  if half_width > WIDE_INTERVAL_RATIO * max(abs(value), 1e-12):
    return "wide interval"
  return None


def _tracking_rmse(
    params: Any,
    model_sequences: Any,
    sysid_mod: Any,
    n_pos: int,
    has_torque: bool = False,
    modify_residual: Any = None,
) -> tuple[
    dict[str, list[float]],
    dict[str, list[float]],
    Sequence[Any],
    Sequence[Any],
]:
  """Per-segment position RMSE (mrad), optional torque RMSE (Nm), and rollouts."""
  p = params.copy()
  res_kwargs: dict[str, Any] = {"models_sequences": [model_sequences]}
  if modify_residual is not None and _accepts_kwarg(
      sysid_mod.build_residual_fn, "modify_residual"
  ):
    res_kwargs["modify_residual"] = modify_residual
  res_fn = sysid_mod.build_residual_fn(**res_kwargs)
  _, preds, records = res_fn(p.as_vector(), p, return_pred_all=True)
  pos_out: dict[str, list[float]] = {}
  tau_out: dict[str, list[float]] = {}
  for name, pred, rec in zip(
      model_sequences.sequence_name, preds, records, strict=True
  ):
    p_ts = pred[0] if isinstance(pred, (list, tuple)) else pred
    r_ts = rec[0] if isinstance(rec, (list, tuple)) else rec
    diff = p_ts.data - r_ts.data
    pos_rmse = 1000.0 * np.sqrt(np.mean(diff[:, :n_pos] ** 2, axis=0))
    pos_out[name] = [float(x) for x in np.atleast_1d(pos_rmse)]
    if has_torque and diff.shape[1] > n_pos:
      tau_rmse = np.sqrt(np.mean(diff[:, n_pos:] ** 2, axis=0))
      tau_out[name] = [float(x) for x in np.atleast_1d(tau_rmse)]
  return pos_out, tau_out, preds, records


def _compute_diagnostics(
    opt_params: Any,
    opt_result: Any,
    residual_fn: Any,
    sysid_mod: Any,
) -> tuple[dict[str, float | None], list[tuple[str, str, float]]]:
  """Computes 95% confidence half-widths and strong correlations (|r| >= 0.8)."""
  jac = getattr(opt_result, "jac", None)
  names = list(opt_params.get_non_frozen_parameter_names())
  if jac is None or not names:
    return {}, []
  residuals, _, _ = residual_fn(
      opt_params.as_vector(), opt_params.copy(), return_pred_all=True
  )
  cov, half_widths = sysid_mod.calculate_intervals(residuals, jac)
  if len(half_widths) != len(names):
    return {}, []
  widths = {
      n: float(w) if np.isfinite(w) else None
      for n, w in zip(names, half_widths, strict=True)
  }
  diag = np.diag(cov)
  valid = np.isfinite(diag) & (diag > 1e-30)
  sd = np.where(valid, np.sqrt(np.where(valid, diag, 1.0)), np.nan)
  pairs: list[tuple[str, str, float]] = []
  for i, j in zip(*np.triu_indices(len(names), k=1)):
    if not (valid[i] and valid[j] and np.isfinite(cov[i, j])):
      continue
    r = float(np.clip(cov[i, j] / (sd[i] * sd[j]), -1.0, 1.0))
    if abs(r) >= 0.8:
      pairs.append((names[i], names[j], r))
  pairs.sort(key=lambda item: -abs(item[2]))
  return widths, pairs


def _import_mujoco_sysid(sysid_module: Any = None) -> Any:
  if sysid_module is not None:
    return sysid_module
  try:
    from mujoco import sysid  # pylint: disable=g-import-not-at-top
  except ImportError as exc:
    raise ImportError(
        "mujoco.sysid is required for parameter fitting. Install it with:"
        ' pip install "mujoco[sysid]"'
    ) from exc
  if not hasattr(sysid, "optimize"):
    raise ImportError(
        "mujoco.sysid optional dependencies are missing. Install them with:"
        ' pip install "mujoco[sysid]"'
    )
  return sysid


def run_mujoco_sysid(
    robot_spec: specs.RobotSpec,
    arm: str,
    input_dir: str | Path,
    *,
    output_dir: str | Path | None = None,
    mjcf_path: str | Path | None = None,
    timestep: float = 0.002,
    optimizer: str = "scipy_parallel_fd",
    max_iters: int = 100,
    fit_gains: bool | None = None,
    freeze_kp: Sequence[str] = (),
    freeze_params: Sequence[str] = (),
    train_kinds: Sequence[str] = DEFAULT_TRAIN_KINDS,
    val_kinds: Sequence[str] = DEFAULT_VAL_KINDS,
    disable_contacts: bool = True,
    gravcomp: bool | None = None,
    use_torque_residual: bool = True,
    torque_weight: float = DEFAULT_TORQUE_WEIGHT,
    exclude_feedforward: bool | None = None,
    generate_report: bool = True,
    mujoco_default_report: bool = False,
    generate_videos: bool = False,
    sysid_module: Any = None,
) -> dict[str, Any]:
  """Runs `mujoco.sysid` on recorded telemetry and writes fit artifacts."""
  sysid_mod = _import_mujoco_sysid(sysid_module)
  telemetry, arm_segments = load_arm_measurements(input_dir, arm)
  train_segs, val_segs = split_segments(
      arm_segments, train_kinds=train_kinds, val_kinds=val_kinds
  )
  if not train_segs:
    raise ValueError(
        f"No training segments matching {tuple(train_kinds)} for arm={arm!r}."
    )

  # Keep all dynamic excitation segments (pass, step, dynamic) by default so
  # inertia, friction, and damping remain well-identified; callers can opt in
  # to --exclude_feedforward for a feedback_only-only gain check.
  effective_exclude_ff = (
      False if exclude_feedforward is None else bool(exclude_feedforward)
  )
  if effective_exclude_ff:
    filtered = [
        s
        for s in train_segs
        if s.get("kind") == "feedback_only" or s.get("feedforward") is False
    ]
    if filtered:
      train_segs = filtered

  probe_info = _extract_arm_probe(telemetry, arm)
  effective_gravcomp = (
      _detect_gravcomp(telemetry, arm, default=robot_spec.gravcomp_default)
      if gravcomp is None
      else bool(gravcomp)
  )
  effective_fit_gains = (
      robot_spec.fit_gains_default if fit_gains is None else bool(fit_gains)
  )

  probed_kp = probe_info.get("kp")
  probed_kd = probe_info.get("kd")
  n_arm_joints = len(robot_spec.arms[arm].joint_names)
  has_valid_probed_kp = (
      isinstance(probed_kp, Sequence)
      and len(probed_kp) >= n_arm_joints
      and all(
          np.isfinite(float(x)) and float(x) > 0.0
          for x in probed_kp[:n_arm_joints]
      )
  )
  if (
      not effective_fit_gains
      and not probe_info.get("use_sim", False)
      and (
          robot_spec.name in ("fr3_duo", "yam", "yam_pro")
          or probe_info.get("driver") in ("fr3_duo", "yam", "yam_pro")
      )
      and not has_valid_probed_kp
  ):
    raise ValueError(
        f"Frozen-gain platform {robot_spec.name!r} (arm={arm!r}) lacks probed"
        " SI gains (missing or invalid `kp`) in metadata_json; re-probe"
        " hardware or pass --fit_gains."
    )

  torque_skipped_reason = ""
  if use_torque_residual and robot_spec.torque_source == "link_torque_sensor":
    # Link-side torque sensors (e.g. FR3 tau_J) measure torque downstream of
    # rotor inertia and motor-side friction, whereas mjSENS_ACTUATORFRC
    # includes armature*ddq, damping*dq, and frictionloss.
    torque_active = False
    torque_skipped_reason = "link_torque_sensor_mismatch"
  else:
    torque_active = bool(use_torque_residual) and _has_valid_torque(
        telemetry, train_segs
    )

  effort_mode = str(probe_info.get("effort_mode") or "").strip().lower()
  torque_is_total = bool(effective_gravcomp) and (effort_mode != "external")

  mj_spec, mapping = prepare_spec_and_mapping(
      robot_spec,
      arm,
      mjcf_path=mjcf_path,
      timestep=timestep,
      disable_contacts=disable_contacts,
      gravcomp=effective_gravcomp,
      gravity_comp_factor=probe_info.get("gravity_comp_factor", 1.0),
      include_torque=torque_active,
      torque_is_total=torque_is_total,
      probed_kp=probed_kp,
      probed_kd=probed_kd,
  )
  # Position-only gravcomp has an exact scale symmetry across (kp, armature,
  # damping, frictionloss); auto-freeze kp unless torque telemetry anchors Nm.
  effective_freeze_kp = list(freeze_kp)
  if effective_gravcomp and not torque_active and effective_fit_gains:
    effective_freeze_kp.extend(mapping.actuator_names)

  # Build parameters BEFORE copying `mj_spec` for `val_ms` so baked explicit
  # inertial properties for link-mass fitting are present in both train and val.
  initial_params = build_default_parameters(
      mj_spec,
      mapping,
      sysid_mod,
      fit_gains=effective_fit_gains,
      freeze_kp=effective_freeze_kp,
      freeze_params=freeze_params,
  )
  train_ms = build_model_sequences(
      telemetry,
      train_segs,
      mj_spec,
      mapping,
      name=f"{robot_spec.name}_{arm}_train",
      sysid_mod=sysid_mod,
  )
  val_ms = (
      build_model_sequences(
          telemetry,
          val_segs,
          mj_spec.copy(),
          mapping,
          name=f"{robot_spec.name}_{arm}_validation",
          sysid_mod=sysid_mod,
      )
      if val_segs
      else None
  )
  s_weights: dict[str, float] | None = None
  if torque_active:
    arm_spec = robot_spec.arms[arm]
    s_weights = {n: 1.0 for n in mapping.sensor_names}
    for n, tm in zip(
        mapping.torque_sensor_names, arm_spec.tau_max, strict=True
    ):
      s_weights[n] = float(torque_weight / max(float(tm), 1.0))

  res_kwargs: dict[str, Any] = {"models_sequences": [train_ms]}
  phys_mod = _make_physical_residual_modifier(
      sysid_mod, s_weights, mapping=mapping
  )
  if phys_mod is not None and _accepts_kwarg(
      sysid_mod.build_residual_fn, "modify_residual"
  ):
    res_kwargs["modify_residual"] = phys_mod
  elif s_weights is not None and _accepts_kwarg(
      sysid_mod.build_residual_fn, "sensor_weights"
  ):
    res_kwargs["sensor_weights"] = s_weights
  residual_fn = sysid_mod.build_residual_fn(**res_kwargs)

  opt_init = initial_params.copy()
  if hasattr(opt_init, "move_off_bounds"):
    opt_init.move_off_bounds()
  opt_kwargs: dict[str, Any] = {
      "initial_params": opt_init,
      "residual_fn": residual_fn,
      "optimizer": optimizer,
      "max_iters": max_iters,
  }
  if optimizer in ("scipy", "scipy_parallel_fd") and _accepts_kwarg(
      sysid_mod.optimize, "x_scale"
  ):
    opt_kwargs["x_scale"] = "jac"
  opt_params, opt_result = sysid_mod.optimize(**opt_kwargs)

  n_pos = len(mapping.sensor_names)
  eval_mod = _make_physical_residual_modifier(sysid_mod, None, mapping=mapping)
  tr_nom_pos, tr_nom_tau, tr_nom_preds, tr_recs = _tracking_rmse(
      initial_params,
      train_ms,
      sysid_mod,
      n_pos,
      has_torque=torque_active,
      modify_residual=eval_mod,
  )
  tr_id_pos, tr_id_tau, tr_id_preds, _ = _tracking_rmse(
      opt_params,
      train_ms,
      sysid_mod,
      n_pos,
      has_torque=torque_active,
      modify_residual=eval_mod,
  )
  rmse: dict[str, dict[str, dict[str, list[float]]]] = {
      "train": {"nominal": tr_nom_pos, "identified": tr_id_pos},
      "validation": {},
  }
  torque_rmse: dict[str, dict[str, dict[str, list[float]]]] = {}
  if torque_active:
    torque_rmse = {
        "train": {"nominal": tr_nom_tau, "identified": tr_id_tau},
        "validation": {},
    }
  trajs: dict[str, dict[str, Any]] = {}
  if val_ms is not None:
    va_nom_pos, va_nom_tau, va_nom_preds, va_recs = _tracking_rmse(
        initial_params,
        val_ms,
        sysid_mod,
        n_pos,
        has_torque=torque_active,
        modify_residual=eval_mod,
    )
    va_id_pos, va_id_tau, va_id_preds, _ = _tracking_rmse(
        opt_params,
        val_ms,
        sysid_mod,
        n_pos,
        has_torque=torque_active,
        modify_residual=eval_mod,
    )
    rmse["validation"] = {"nominal": va_nom_pos, "identified": va_id_pos}
    if torque_active:
      torque_rmse["validation"] = {
          "nominal": va_nom_tau,
          "identified": va_id_tau,
      }
    trajs.update(
        report_html.extract_trajectories_from_sequences(
            val_ms,
            va_nom_preds,
            va_id_preds,
            va_recs,
            n_pos,
            has_torque=torque_active,
        )
    )
  trajs.update(
      report_html.extract_trajectories_from_sequences(
          train_ms,
          tr_nom_preds,
          tr_id_preds,
          tr_recs,
          n_pos,
          has_torque=torque_active,
      )
  )

  widths, correlations = _compute_diagnostics(
      opt_params, opt_result, residual_fn, sysid_mod
  )
  parameters: dict[str, dict[str, Any]] = {}
  for k in initial_params.keys():
    p_init = initial_params[k]
    p_opt = opt_params[k]
    entry: dict[str, Any] = {
        "nominal": np.asarray(p_init.nominal, dtype=np.float64).tolist(),
        "identified": np.asarray(p_opt.value, dtype=np.float64).tolist(),
        "frozen": bool(p_init.frozen),
    }
    if not p_init.frozen and np.asarray(p_init.nominal).size == 1:
      val_f = float(np.asarray(p_opt.value).ravel()[0])
      nom_f = float(np.asarray(p_init.nominal).ravel()[0])
      lo_f = float(np.asarray(p_init.min_value).ravel()[0])
      hi_f = float(np.asarray(p_init.max_value).ravel()[0])
      entry["ci95_half_width"] = widths.get(k)
      entry["unidentified"] = _unidentified_reason(
          val_f, nom_f, (lo_f, hi_f), widths.get(k)
      )
    parameters[k] = entry

  out_dir = (
      Path(output_dir)
      if output_dir is not None
      else Path(input_dir) / f"sysid_fit_{arm}"
  )
  out_dir.mkdir(parents=True, exist_ok=True)

  identified_xml = out_dir / f"identified_{robot_spec.name}_{arm}.xml"
  identified_spec = sysid_mod.apply_param_modifiers_spec(
      opt_params, mj_spec.copy()
  )
  # Restore original contact flags so exported XML keeps collision enabled.
  identified_spec.option.disableflags = mapping.orig_disableflags
  identified_spec.to_file(str(identified_xml))

  meta_raw = (
      json.loads(str(telemetry["metadata_json"].item()))
      if "metadata_json" in telemetry
      else {}
  )
  physical_friction = compute_physical_friction_report(
      mapping.joint_names, parameters, meta_raw, arm
  )

  if effective_gravcomp:
    mass_scope_note = (
        "Link masses, CoM, and inertia tensors — kept at CAD values"
        " (per-body gravcomp fitted to match firmware gravity compensation)."
    )
  else:
    mass_scope_note = (
        "Link CoM offsets and inertia tensor shapes — kept at CAD ratios"
        " (gravity-loaded link masses fitted proportionally)."
    )
  not_estimated = [
      (mass_scope_note if "Link masses" in item else item)
      for item in NOT_ESTIMATED_SCOPE
  ]

  summary: dict[str, Any] = {
      "robot": robot_spec.name,
      "arm": arm,
      "sensors": list(mapping.sensor_names),
      "torque_sensors": list(mapping.torque_sensor_names),
      "gravcomp": bool(effective_gravcomp),
      "fit_gains": bool(effective_fit_gains),
      "torque_residual_active": bool(torque_active),
      "torque_residual_skipped_reason": torque_skipped_reason,
      "torque_is_total": bool(torque_is_total),
      "feedforward_segments_excluded": bool(effective_exclude_ff),
      "torque_source": robot_spec.torque_source,
      "joints": list(mapping.joint_names),
      "actuators": list(mapping.actuator_names),
      "optimizer": optimizer,
      "max_iters": int(max_iters),
      "rmse_units": "mrad",
      "rmse": rmse,
      "torque_rmse_nm": torque_rmse,
      "repeatability_floor": compute_repeatability_floor(
          telemetry, arm_segments
      ),
      "parameters": parameters,
      "physical_friction": physical_friction,
      "not_estimated": not_estimated,
      "correlations_abs_ge_0p8": correlations,
      "identified_xml": str(identified_xml),
  }
  summary["gravity_sag"] = report_html.compute_gravity_sag(
      input_dir, arm, summary
  )

  summary_path = out_dir / "identified_params.json"
  summary_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")

  if generate_report:
    t_arr = np.asarray(telemetry["t"], dtype=np.float64)
    dt_med = float(np.median(np.diff(t_arr))) if t_arr.size > 1 else 0.01
    rec_info = {
        "duration_s": (
            round(float(t_arr[-1] - t_arr[0]), 2) if t_arr.size else 0.0
        ),
        "hz": round(1.0 / max(dt_med, 1e-6), 1),
        "samples": int(t_arr.size),
        "segments": len(arm_segments),
        "aborted": (
            bool(telemetry["aborted"].item())
            if "aborted" in telemetry
            else False
        ),
        "adaptive_skips": list(meta_raw.get("adaptive_skips") or []),
    }
    arm_payload = report_html.build_arm_payload(
        summary,
        label=arm,
        recording_info=rec_info,
        trajectories=trajs,
        gravity_sag=summary["gravity_sag"],
        links={
            "identified_params.json": "identified_params.json",
            identified_xml.name: identified_xml.name,
        },
    )
    report_path = report_html.write_ux_report(
        [arm_payload],
        out_dir / "sysid_report.html",
        title=f"SysID Report: {robot_spec.name} ({arm})",
        subtitle=(
            "Real hardware vs. MuJoCo SysID parameter identification for"
            f" {robot_spec.name} ({arm})."
        ),
    )
    summary["sysid_report"] = str(report_path)

  if (
      generate_report
      and mujoco_default_report
      and hasattr(sysid_mod, "default_report")
  ):
    sysid_mod.default_report(
        models_sequences=[train_ms],
        initial_params=initial_params,
        opt_params=opt_params,
        residual_fn=residual_fn,
        opt_result=opt_result,
        title=f"{robot_spec.name} ({arm}) MuJoCo SysID Report",
        save_path=out_dir,
        generate_videos=generate_videos,
    )

  return summary


def compute_physical_friction_report(
    joint_names: Sequence[str],
    parameters: Mapping[str, Mapping[str, Any]],
    metadata: Mapping[str, Any],
    arm: str,
) -> dict[str, Any]:
  """Adjusts identified effective friction by reported firmware compensation.

  Works across all robot platforms: any driver that records per-joint
  `friction_coulomb` and/or `friction_viscous` in
  `metadata["probe"]["arms"][arm]`
  (or top-level `metadata["probe"]`) gets an automatic breakdown of:
    - `effective` (post-compensation, exported into the MuJoCo XML for sim2real)
    - `firmware_comp` (active controller compensation during recording)
    - `physical_est` (`effective + firmware_comp`, estimated raw hardware
    friction)
  Also flags cross-arm firmware compensation asymmetry when multiple arms are
  present in `probe["arms"]`.
  """
  probe = metadata.get("probe") if isinstance(metadata, Mapping) else None
  probe = probe if isinstance(probe, Mapping) else {}
  arms_probe = (
      probe.get("arms") if isinstance(probe.get("arms"), Mapping) else {}
  )
  arm_probe = (
      arms_probe.get(arm) if isinstance(arms_probe.get(arm), Mapping) else {}
  )

  driver_name = str(probe.get("driver") or "").strip().lower()
  raw_const = arm_probe.get(
      "friction_constant_terms", probe.get("friction_constant_terms")
  )
  raw_coul = arm_probe.get("friction_coulomb", probe.get("friction_coulomb"))
  raw_visc = arm_probe.get("friction_viscous", probe.get("friction_viscous"))
  fw_reported = (
      raw_const is not None or raw_coul is not None or raw_visc is not None
  )
  # On Trossen WXAI, `friction_coulomb` from get_friction_coulomb_coefs() is a
  # dimensionless load-proportional ratio (Nm/Nm multiplying |tau_id|), whereas
  # `friction_constant_terms` is the additive constant friction offset in Nm.
  coul_is_load_ratio = (raw_const is not None) or (
      driver_name == "trossen_wxai"
  )
  const_nm_list = (
      [float(x) for x in raw_const]
      if isinstance(raw_const, (list, tuple))
      else (
          [float(x) for x in raw_coul]
          if (not coul_is_load_ratio and isinstance(raw_coul, (list, tuple)))
          else []
      )
  )
  load_ratio_list = (
      [float(x) for x in raw_coul]
      if (coul_is_load_ratio and isinstance(raw_coul, (list, tuple)))
      else []
  )
  visc_list = (
      [float(x) for x in raw_visc]
      if isinstance(raw_visc, (list, tuple))
      else []
  )

  per_joint: list[dict[str, Any]] = []
  any_nonzero_comp = False
  for idx, jname in enumerate(joint_names):
    f_entry = parameters.get(f"{jname}_frictionloss") or {}
    d_entry = parameters.get(f"{jname}_damping") or {}
    f_eff = float((f_entry.get("identified") or [0.0])[0])
    d_eff = float((d_entry.get("identified") or [0.0])[0])
    f_fw = const_nm_list[idx] if idx < len(const_nm_list) else 0.0
    d_fw = visc_list[idx] if idx < len(visc_list) else 0.0
    lr_fw = load_ratio_list[idx] if idx < len(load_ratio_list) else 0.0
    if abs(f_fw) > 1e-6 or abs(d_fw) > 1e-6 or abs(lr_fw) > 1e-6:
      any_nonzero_comp = True
    row: dict[str, Any] = {
        "joint": jname,
        "coulomb_effective_nm": round(f_eff, 5),
        "coulomb_firmware_comp_nm": round(f_fw, 5),
        "coulomb_physical_est_nm": round(f_eff + f_fw, 5),
        "viscous_effective_nms": round(d_eff, 5),
        "viscous_firmware_comp_nms": round(d_fw, 5),
        "viscous_physical_est_nms": round(d_eff + d_fw, 5),
    }
    if coul_is_load_ratio:
      row["coulomb_load_ratio"] = round(lr_fw, 5)
    per_joint.append(row)

  asymmetry_warnings: list[str] = []
  if len(arms_probe) >= 2 and fw_reported:
    arm_keys = sorted(arms_probe.keys())
    n_dof = len(joint_names)
    for field_name in (
        "friction_constant_terms",
        "friction_coulomb",
        "friction_viscous",
    ):
      vecs = []
      for ak in arm_keys:
        ap = arms_probe.get(ak)
        if isinstance(ap, Mapping) and isinstance(
            ap.get(field_name), (list, tuple)
        ):
          vecs.append(
              (ak, np.asarray(ap[field_name][:n_dof], dtype=np.float64))
          )
      if len(vecs) >= 2:
        max_diff = max(
            (
                float(np.max(np.abs(vecs[0][1] - v)))
                for _, v in vecs[1:]
                if v.shape == vecs[0][1].shape and v.size > 0
            ),
            default=0.0,
        )
        if max_diff > 1e-3:
          asymmetry_warnings.append(
              f"Firmware {field_name} differs across arms {arm_keys} "
              f"(max delta {max_diff:.3f}); do not copy one arm's effective "
              "friction onto another arm without checking firmware tables."
          )
  asymmetry_warning = " ".join(asymmetry_warnings)

  return {
      "firmware_comp_reported": bool(fw_reported),
      "firmware_comp_active": bool(any_nonzero_comp),
      "note": (
          "Exported MJCF stores effective (post-comp) friction so simulation "
          "matches the robot under its active firmware settings; physical_est "
          "= effective + firmware_comp estimates raw hardware friction."
          if any_nonzero_comp
          else (
              "Firmware reported zero friction compensation; effective "
              "identified friction equals estimated physical friction."
              if fw_reported
              else (
                  "Driver did not report firmware friction compensation tables;"
                  " identified friction reflects effective closed-loop"
                  " friction."
              )
          )
      ),
      "asymmetry_warning": asymmetry_warning,
      "per_joint": per_joint,
  }


def build_arg_parser() -> argparse.ArgumentParser:
  parser = argparse.ArgumentParser(
      description=(
          "Fit MuJoCo dynamics and actuator parameters on recorded SysID"
          " telemetry using mujoco.sysid."
      )
  )
  parser.add_argument(
      "--robot",
      required=True,
      help=(
          "Built-in robot name (fr3_duo, trossen_wxai, yam, yam_pro) or custom."
      ),
  )
  parser.add_argument(
      "--arm",
      required=True,
      help="Recorded arm name matching <arm>_telemetry.npz (e.g. left, right).",
  )
  parser.add_argument(
      "--input_dir",
      required=True,
      help="Directory containing <arm>_telemetry.npz and segments.json.",
  )
  parser.add_argument(
      "--output_dir",
      default=None,
      help="Directory for identified_params.json, XML, and report.html.",
  )
  parser.add_argument(
      "--mjcf",
      default=None,
      help="Optional MJCF XML path (required for custom robots).",
  )
  parser.add_argument(
      "--timestep",
      type=float,
      default=0.002,
      help="MuJoCo rollout timestep in seconds (default: 0.002).",
  )
  parser.add_argument(
      "--optimizer",
      choices=("scipy_parallel_fd", "mujoco", "scipy"),
      default="scipy_parallel_fd",
      help=(
          "mujoco.sysid least-squares backend (default: scipy_parallel_fd"
          " with automatic x_scale='jac')."
      ),
  )
  parser.add_argument(
      "--max_iters",
      type=int,
      default=20,
      help="Maximum optimizer iterations / evaluations (default: 20).",
  )
  gains_group = parser.add_mutually_exclusive_group()
  gains_group.add_argument(
      "--fit_gains",
      dest="fit_gains",
      action="store_true",
      default=None,
      help=(
          "Force fitting position-actuator kp/kv gains (overrides frozen-gain"
          " defaults on yam, yam_pro, and fr3_duo)."
      ),
  )
  gains_group.add_argument(
      "--no_gains",
      dest="fit_gains",
      action="store_false",
      help=(
          "Freeze position-actuator kp/kv gains (default on yam, yam_pro, and"
          " fr3_duo; pass to override on other arms)."
      ),
  )
  parser.add_argument(
      "--freeze_kp",
      default="",
      help="Comma-separated actuator names whose kp stays fixed at nominal.",
  )
  parser.add_argument(
      "--freeze_params",
      default="",
      help="Comma-separated parameter names to freeze (e.g. joint1_armature).",
  )
  gc_group = parser.add_mutually_exclusive_group()
  gc_group.add_argument(
      "--gravcomp",
      dest="gravcomp",
      action="store_true",
      default=None,
      help=(
          "Force body gravcomp mode (otherwise auto-detected from telemetry"
          " metadata_json; gravcomp=True fits per-body gravcomp, gravcomp=False"
          " fits gravity-loaded link masses)."
      ),
  )
  gc_group.add_argument(
      "--no_gravcomp",
      dest="gravcomp",
      action="store_false",
      help=(
          "Force body gravcomp off (clears XML gravcomp on active-arm bodies"
          " and fits gravity-loaded link masses)."
      ),
  )
  parser.add_argument(
      "--exclude_feedforward",
      action="store_true",
      help=(
          "Train only on feedback_only / feedforward=False segments (opt-in"
          " diagnostic check on robots with vel/acc feedforward)."
      ),
  )
  parser.add_argument(
      "--no_torque_residual",
      action="store_true",
      help=(
          "Disable automatic mjSENS_ACTUATORFRC torque residuals even when"
          " finite tau_j telemetry is present."
      ),
  )
  parser.add_argument(
      "--torque_weight",
      type=float,
      default=DEFAULT_TORQUE_WEIGHT,
      help=(
          "Relative torque residual scale factor divided by tau_max per joint"
          f" (default: {DEFAULT_TORQUE_WEIGHT})."
      ),
  )
  parser.add_argument(
      "--keep_contacts",
      action="store_true",
      help=(
          "Keep MuJoCo contact checks active during free-space SysID rollouts"
          " (slower; contacts are always restored in the exported XML)."
      ),
  )
  parser.add_argument(
      "--no_report",
      action="store_true",
      help="Skip sysid_report.html generation.",
  )
  parser.add_argument(
      "--mujoco_default_report",
      action="store_true",
      help=(
          "Also render mujoco.sysid.default_report (slower; disabled by default"
          " because sysid_report.html is already generated)."
      ),
  )
  return parser


def main(argv: Sequence[str] | None = None) -> int:
  args = build_arg_parser().parse_args(argv)
  if args.robot in specs.BUILTIN_BUILDERS:
    robot_spec = specs.get_builtin_spec(args.robot)
  else:
    if not args.mjcf:
      raise SystemExit(
          f"Unknown robot {args.robot!r}; pass --mjcf=/path/to/model.xml."
      )
    robot_spec = specs.spec_from_mjcf(
        args.mjcf, name=args.robot, arm_name=args.arm
    )

  freeze_kp = [s.strip() for s in args.freeze_kp.split(",") if s.strip()]
  freeze_params = [
      s.strip() for s in args.freeze_params.split(",") if s.strip()
  ]
  summary = run_mujoco_sysid(
      robot_spec,
      args.arm,
      args.input_dir,
      output_dir=args.output_dir,
      mjcf_path=args.mjcf,
      timestep=args.timestep,
      optimizer=args.optimizer,
      max_iters=args.max_iters,
      fit_gains=args.fit_gains,
      freeze_kp=freeze_kp,
      freeze_params=freeze_params,
      disable_contacts=not args.keep_contacts,
      gravcomp=args.gravcomp,
      use_torque_residual=not args.no_torque_residual,
      torque_weight=args.torque_weight,
      exclude_feedforward=args.exclude_feedforward,
      generate_report=not args.no_report,
      mujoco_default_report=args.mujoco_default_report,
  )
  print(f"Saved identified MJCF to {summary['identified_xml']}")
  if summary.get("repeatability_floor"):
    fl = summary["repeatability_floor"]
    print(
        "Hardware repeatability floor (validation vs repeat):"
        f" {fl['mean_rmse_mrad']:.2f} mrad mean"
    )
  unid = {
      k: v["unidentified"]
      for k, v in summary["parameters"].items()
      if v.get("unidentified")
  }
  if unid:
    print(f"Poorly identified parameters (consider --freeze_params): {unid}")
  pf = summary.get("physical_friction") or {}
  if pf.get("firmware_comp_active"):
    print(
        "Estimated physical friction (effective_sim + firmware_comp; exported"
        " MJCF keeps effective post-comp friction):"
    )
    for row in pf.get("per_joint") or []:
      print(
          f"  {row['joint']}: coulomb {row['coulomb_effective_nm']:.3f} +"
          f" {row['coulomb_firmware_comp_nm']:.3f} ="
          f" {row['coulomb_physical_est_nm']:.3f} Nm | viscous"
          f" {row['viscous_effective_nms']:.3f} +"
          f" {row['viscous_firmware_comp_nms']:.3f} ="
          f" {row['viscous_physical_est_nms']:.3f} Nms/rad"
      )
  if pf.get("asymmetry_warning"):
    print(f"WARNING: {pf['asymmetry_warning']}")
  print("Not estimated (kept fixed / out of scope):")
  for item in summary.get("not_estimated", ()):
    print(f"  - {item}")
  return 0


if __name__ == "__main__":
  raise SystemExit(main())
