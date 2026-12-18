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
#   "mujoco",
#   "numpy",
# ]
# ///
"""Generates a self-contained interactive SysID Real-vs-Sim HTML report.

Produces a compact, zero-CDN HTML dashboard (`sysid_report.html`; reserve
`ux_report.html` for end-to-end session UX/friction reports) with:
  1. Top KPI cards (held-out RMSE before -> after, hardware repeatability floor,
     recording summary, and parameter fit status).
  2. Before / After Tracking Error bar chart per stage with linear/log toggle,
     hover tooltips, dashed repeatability-floor markers, and optional workspace
     camera photo.
  3. Real vs Sim Trajectory & Residual overlay (position & torque) with hover
     crosshair and shaded repeatability-floor band.
  4. Identified Parameters table (nominal -> identified +/- 95% CI, bound flags,
     and strong correlations).

Supports single-arm or multi-arm (e.g. left + right) reports and runs with
plain Python stdlib + numpy (optional mujoco only for CLI rollout overlays).
"""

from __future__ import annotations

import argparse
import base64
from collections.abc import Mapping, Sequence
from datetime import datetime, timezone
import html as html_lib
import json
import mimetypes
from pathlib import Path
from typing import Any

import numpy as np

_STAGE_ORDER = (
    "heldout",
    "train",
    "hold",
    "pass",
    "step",
    "dynamic",
    "validation",
    "repeat",
    "feedback_only",
    "plain",
)


def _rms(values: Sequence[float]) -> float:
  arr = np.asarray(values, dtype=np.float64)
  return float(np.sqrt(np.mean(arr**2))) if arr.size else 0.0


def _stage_kind(seq_name: str) -> str:
  """Extracts the excitation stage kind from a `ModelSequences` entry name."""
  parts = seq_name.rsplit("_", 3)
  if (
      len(parts) == 4
      and parts[1].isdigit()
      and parts[2].startswith("p")
      and parts[3].startswith("c")
  ):
    return parts[0]
  for known in _STAGE_ORDER:
    if seq_name == known or seq_name.startswith(f"{known}_"):
      return known
  return seq_name.split("_", 1)[0]


def _aggregate_stage_rmse(
    rmse_block: Mapping[str, Mapping[str, Mapping[str, Sequence[float]]]],
    n_joints: int,
) -> dict[str, dict[str, Any]]:
  """Aggregates per-segment RMSE dicts into per-stage summary entries."""
  by_kind: dict[str, list[tuple[np.ndarray, np.ndarray]]] = {}
  all_train: list[tuple[np.ndarray, np.ndarray]] = []
  all_val: list[tuple[np.ndarray, np.ndarray]] = []

  for split_name, bucket in (("train", all_train), ("validation", all_val)):
    split = rmse_block.get(split_name) or {}
    nom_map = split.get("nominal") or {}
    id_map = split.get("identified") or {}
    for seg_name, nom_vals in nom_map.items():
      if seg_name not in id_map:
        continue
      a_nom = np.asarray(nom_vals, dtype=np.float64)[:n_joints]
      a_id = np.asarray(id_map[seg_name], dtype=np.float64)[:n_joints]
      if a_nom.size != n_joints or a_id.size != n_joints:
        continue
      bucket.append((a_nom, a_id))
      kind = _stage_kind(seg_name)
      by_kind.setdefault(kind, []).append((a_nom, a_id))

  def _pack(
      label: str, pairs: list[tuple[np.ndarray, np.ndarray]]
  ) -> dict[str, Any]:
    nom_mat = np.stack([p[0] for p in pairs], axis=0)
    id_mat = np.stack([p[1] for p in pairs], axis=0)
    nom_j = np.sqrt(np.mean(nom_mat**2, axis=0))
    id_j = np.sqrt(np.mean(id_mat**2, axis=0))
    return {
        "label": label,
        "n": len(pairs),
        "nom_all": round(float(np.sqrt(np.mean(nom_mat**2))), 2),
        "id_all": round(float(np.sqrt(np.mean(id_mat**2))), 2),
        "nom_j": [round(float(x), 2) for x in nom_j],
        "id_j": [round(float(x), 2) for x in id_j],
    }

  stages: dict[str, dict[str, Any]] = {}
  if all_val:
    stages["heldout"] = _pack("Held-out (Val+Rep)", all_val)
  if all_train:
    stages["train"] = _pack("Train (All)", all_train)
  for kind in _STAGE_ORDER:
    if kind in by_kind:
      stages[kind] = _pack(kind, by_kind[kind])
  for kind, pairs in by_kind.items():
    if kind not in stages:
      stages[kind] = _pack(kind, pairs)
  return stages


def _extract_param_rows(
    summary: Mapping[str, Any],
    stages: Mapping[str, Mapping[str, Any]],
    floor: Sequence[float],
) -> list[dict[str, Any]]:
  """Builds clean per-joint parameter comparison rows."""
  joints = list(summary.get("joints") or [])
  actuators = list(summary.get("actuators") or joints)
  params = summary.get("parameters") or {}
  val_st = stages.get("heldout") or stages.get("validation") or {}
  nom_j = val_st.get("nom_j") or [None] * len(joints)
  id_j = val_st.get("id_j") or [None] * len(joints)

  def _fmt_param(key: str) -> dict[str, Any] | None:
    p = params.get(key)
    if not isinstance(p, Mapping):
      return None
    nom = float(np.asarray(p.get("nominal", [0.0])).ravel()[0])
    val = float(np.asarray(p.get("identified", [nom])).ravel()[0])
    ci = p.get("ci95_half_width")
    return {
        "nom": nom,
        "val": val,
        "ci": float(ci) if ci is not None and np.isfinite(ci) else None,
        "frozen": bool(p.get("frozen", False)),
        "flag": p.get("unidentified"),
    }

  rows: list[dict[str, Any]] = []
  for idx, (jn, an) in enumerate(zip(joints, actuators)):
    arm_p = _fmt_param(f"{jn}_armature")
    fric_p = _fmt_param(f"{jn}_frictionloss")
    damp_p = _fmt_param(f"{jn}_damping")
    kp_p = _fmt_param(f"{an}_kp")
    kv_p = _fmt_param(f"{an}_kv")
    flags = []
    for short, item in (
        ("arm", arm_p),
        ("fric", fric_p),
        ("damp", damp_p),
        ("kp", kp_p),
        ("kv", kv_p),
    ):
      if item and item["flag"] == "at bound":
        flags.append(short)
    rows.append({
        "joint": jn,
        "armature": arm_p,
        "frictionloss": fric_p,
        "damping": damp_p,
        "kp": kp_p,
        "kv": kv_p,
        "val_nom": nom_j[idx] if idx < len(nom_j) else None,
        "val_id": id_j[idx] if idx < len(id_j) else None,
        "floor": round(float(floor[idx]), 2) if idx < len(floor) else None,
        "bound_flags": flags,
    })
  return rows


def compute_gravity_sag(
    telemetry_dir: str | Path,
    arm: str,
    summary: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
  """Estimates static gravity sag and position hysteresis from double-sided holds.

  Averages the settled second half of opposite-approach hold pairs at the same
  pose to cancel direction-dependent Coulomb friction and backlash, isolating
  pure static gravity sag (`q_cmd - q_meas`). Half the difference measures the
  position hysteresis deadband (Coulomb friction + backlash).
  """
  tdir = Path(telemetry_dir)
  npz_path = tdir / f"{arm}_telemetry.npz"
  seg_path = tdir / "segments.json"
  if not npz_path.exists() or not seg_path.exists():
    return {}
  tel = np.load(npz_path, allow_pickle=False)
  segs_raw = json.loads(seg_path.read_text(encoding="utf-8"))
  if isinstance(segs_raw, dict):
    if isinstance(segs_raw.get("arms"), dict) and arm in segs_raw["arms"]:
      segs = segs_raw["arms"][arm]
    elif "segments" in segs_raw:
      segs = segs_raw["segments"]
    else:
      segs = []
  else:
    segs = segs_raw
  holds = [
      s
      for s in segs
      if isinstance(s, Mapping)
      and s.get("kind") == "hold"
      and s.get("arm", arm) == arm
  ]
  if not holds:
    return {}

  q_cmd = np.asarray(tel["q_cmd"], dtype=np.float64)
  q_meas = np.asarray(tel["q_meas"], dtype=np.float64)
  tau_j = np.asarray(tel["tau_j"], dtype=np.float64) if "tau_j" in tel else None

  by_pc: dict[tuple[int, int], dict[str, Mapping[str, Any]]] = {}
  for s in holds:
    d_str = str(s.get("direction", "")).strip()
    if d_str not in ("+", "-"):
      continue
    key = (int(s.get("pose", 0)), int(s.get("cycle", 0)))
    by_pc.setdefault(key, {})[d_str] = s

  sags: list[np.ndarray] = []
  stics: list[np.ndarray] = []
  taus: list[np.ndarray] = []
  for _, pair_map in sorted(by_pc.items()):
    if "+" not in pair_map or "-" not in pair_map:
      continue
    errs: list[np.ndarray] = []
    ts: list[np.ndarray] = []
    for d_str in ("+", "-"):
      s = pair_map[d_str]
      i0, i1 = int(s["idx0"]), int(s["idx1"])
      if i1 <= i0 + 1:
        break
      mid = i0 + (i1 - i0) // 2
      errs.append(np.mean(q_cmd[mid:i1] - q_meas[mid:i1], axis=0))
      if tau_j is not None and np.all(np.isfinite(tau_j[mid:i1])):
        ts.append(np.mean(tau_j[mid:i1], axis=0))
    if len(errs) != 2:
      continue
    sags.append(0.5 * (errs[0] + errs[1]))
    stics.append(0.5 * np.abs(errs[0] - errs[1]))
    if ts:
      taus.append(np.mean(ts, axis=0))

  if not sags:
    return {}

  sag_arr = np.asarray(sags, dtype=np.float64)
  stic_arr = np.asarray(stics, dtype=np.float64)
  rms_sag = np.sqrt(np.mean(sag_arr**2, axis=0)) * 1e3
  max_sag = np.max(np.abs(sag_arr), axis=0) * 1e3
  mean_stic = np.mean(stic_arr, axis=0) * 1e3

  # Prioritize live probed kp -> fitted identified kp -> spec kp -> CAD nominal.
  kp_vals: list[float | None] = [None] * sag_arr.shape[1]
  meta: dict[str, Any] = {}
  if "metadata_json" in tel:
    try:
      meta = json.loads(str(tel["metadata_json"].item()))
    except (ValueError, TypeError):
      meta = {}
    probe_kp = meta.get("probe", {}).get("arms", {}).get(arm, {}).get("kp")
    if isinstance(probe_kp, Sequence):
      for idx in range(min(len(kp_vals), len(probe_kp))):
        val = float(probe_kp[idx])
        if np.isfinite(val) and val > 0.0:
          kp_vals[idx] = val
  if any(k is None for k in kp_vals) and summary and summary.get("fit_gains"):
    params = summary.get("parameters") or {}
    acts = list(summary.get("actuators") or summary.get("joints") or [])
    for idx, aname in enumerate(acts[: sag_arr.shape[1]]):
      if kp_vals[idx] is not None:
        continue
      p = params.get(f"{aname}_kp")
      if isinstance(p, Mapping):
        cand = p.get("identified")
        if isinstance(cand, Sequence) and cand:
          kp_vals[idx] = float(cand[0])
        elif cand is not None:
          kp_vals[idx] = float(cand)
  if any(k is None for k in kp_vals) and meta:
    spec_kp = meta.get("spec", {}).get("arms", {}).get(arm, {}).get("kp")
    if isinstance(spec_kp, Sequence):
      for idx in range(min(len(kp_vals), len(spec_kp))):
        if kp_vals[idx] is None:
          val = float(spec_kp[idx])
          if np.isfinite(val) and val > 0.0:
            kp_vals[idx] = val
  if any(k is None for k in kp_vals) and summary:
    params = summary.get("parameters") or {}
    acts = list(summary.get("actuators") or summary.get("joints") or [])
    for idx, aname in enumerate(acts[: sag_arr.shape[1]]):
      if kp_vals[idx] is not None:
        continue
      p = params.get(f"{aname}_kp")
      if isinstance(p, Mapping):
        cand = p.get("nominal")
        if isinstance(cand, Sequence) and cand:
          kp_vals[idx] = float(cand[0])
        elif cand is not None:
          kp_vals[idx] = float(cand)

  res_tau: list[float | None] = [
      round(kp * float(max_sag[i]) * 1e-3, 3) if kp is not None else None
      for i, kp in enumerate(kp_vals)
  ]
  max_tau = (
      [round(float(x), 3) for x in np.max(np.abs(np.asarray(taus)), axis=0)]
      if taus
      else []
  )
  return {
      "n_pose_pairs": len(sags),
      "rms_sag_mrad": [round(float(x), 2) for x in rms_sag],
      "max_abs_sag_mrad": [round(float(x), 2) for x in max_sag],
      "mean_hysteresis_mrad": [round(float(x), 2) for x in mean_stic],
      "mean_rms_sag_mrad": round(float(np.mean(rms_sag)), 2),
      "overall_max_sag_mrad": round(float(np.max(max_sag)), 2),
      "mean_hysteresis_overall_mrad": round(float(np.mean(mean_stic)), 2),
      "max_static_tau_nm": max_tau,
      "implied_residual_tau_nm": res_tau,
  }


def build_arm_payload(
    summary: Mapping[str, Any],
    *,
    label: str | None = None,
    recording_info: Mapping[str, Any] | None = None,
    trajectories: Mapping[str, Mapping[str, Any]] | None = None,
    gravity_sag: Mapping[str, Any] | None = None,
    links: Mapping[str, str] | None = None,
    notes: Sequence[str] = (),
) -> dict[str, Any]:
  """Builds one arm's structured payload for `write_ux_report`."""
  joints = list(summary.get("joints") or [])
  n_joints = len(joints)
  stages = _aggregate_stage_rmse(summary.get("rmse") or {}, n_joints)
  floor_block = summary.get("repeatability_floor") or {}
  floor = [
      round(float(x), 2)
      for x in floor_block.get("per_joint_rmse_mrad") or [0.0] * n_joints
  ]
  floor_mean = round(
      float(floor_block.get("mean_rmse_mrad", _rms(floor) if floor else 0.0)), 2
  )

  held = stages.get("heldout") or stages.get("train") or {}
  nom_all = float(held.get("nom_all", 0.0))
  id_all = float(held.get("id_all", 0.0))
  pct_red = (
      round(100.0 * (1.0 - id_all / nom_all), 1) if nom_all > 1e-9 else 0.0
  )

  # Optional torque RMSE summary on held-out validation.
  tau_val = (summary.get("torque_rmse_nm") or {}).get("validation") or {}
  tau_nom_mean = None
  tau_id_mean = None
  if tau_val.get("nominal") and tau_val.get("identified"):
    tau_nom_mean = round(float(np.mean(list(tau_val["nominal"].values()))), 2)
    tau_id_mean = round(float(np.mean(list(tau_val["identified"].values()))), 2)

  note_list = list(notes)
  pf = summary.get("physical_friction") or {}
  if pf.get("firmware_comp_active"):
    parts = [
        f"{r['joint']}:"
        f" C={r['coulomb_effective_nm']:.2f}+{r['coulomb_firmware_comp_nm']:.2f}={r['coulomb_physical_est_nm']:.2f}"
        " Nm,"
        f" V={r['viscous_effective_nms']:.2f}+{r['viscous_firmware_comp_nms']:.2f}={r['viscous_physical_est_nms']:.2f}"
        " Nms/rad"
        for r in pf.get("per_joint") or []
    ]
    note_list.append(
        "Firmware friction compensation active — exported MJCF uses effective"
        " (post-comp) friction; estimated physical friction (effective +"
        " fw_comp): "
        + "; ".join(parts)
    )
  if pf.get("asymmetry_warning"):
    note_list.append(f"Warning: {pf['asymmetry_warning']}")

  arm_name = str(summary.get("arm", "arm"))
  return {
      "arm": arm_name,
      "label": label or arm_name,
      "robot": str(summary.get("robot", "robot")),
      "joints": joints,
      "floor": floor,
      "floor_mean": floor_mean,
      "heldout_nom": nom_all,
      "heldout_id": id_all,
      "pct_reduction": pct_red,
      "tau_nom_mean": tau_nom_mean,
      "tau_id_mean": tau_id_mean,
      "stages": stages,
      "params": _extract_param_rows(summary, stages, floor),
      "physical_friction": pf,
      "correlations": [
          [str(a), str(b), round(float(r), 3)]
          for a, b, r in (summary.get("correlations_abs_ge_0p8") or [])[:12]
      ],
      "optimizer": str(summary.get("optimizer", "")),
      "gravcomp": bool(summary.get("gravcomp", False)),
      "fit_gains": bool(summary.get("fit_gains", False)),
      "torque_residual_active": bool(
          summary.get("torque_residual_active", False)
      ),
      "torque_residual_skipped_reason": str(
          summary.get("torque_residual_skipped_reason", "")
      ),
      "feedforward_segments_excluded": bool(
          summary.get("feedforward_segments_excluded", False)
      ),
      "torque_source": str(summary.get("torque_source", "unknown")),
      "not_estimated": list(summary.get("not_estimated") or []),
      "recording": dict(recording_info or {}),
      "trajectories": dict(trajectories or {}),
      "gravity_sag": dict(gravity_sag or {}),
      "links": dict(links or {}),
      "notes": note_list,
  }


def extract_trajectories_from_sequences(
    model_sequences: Any,
    nom_preds: Sequence[Any],
    id_preds: Sequence[Any],
    records: Sequence[Any],
    n_pos: int,
    *,
    has_torque: bool = False,
    max_points: int = 160,
) -> dict[str, dict[str, Any]]:
  """Extracts compact downsampled Real-vs-Sim traces from sysid rollout outputs."""
  out: dict[str, dict[str, Any]] = {}
  wanted_kinds = (
      "validation",
      "dynamic",
      "step",
      "pass",
      "hold",
      "feedback_only",
      "plain",
  )
  seen_kinds: set[str] = set()

  for seq_name, n_p, i_p, rec in zip(
      model_sequences.sequence_name, nom_preds, id_preds, records
  ):
    kind = _stage_kind(seq_name)
    if kind in seen_kinds or kind not in wanted_kinds:
      continue
    seen_kinds.add(kind)

    np_ts = n_p[0] if isinstance(n_p, (list, tuple)) else n_p
    ip_ts = i_p[0] if isinstance(i_p, (list, tuple)) else i_p
    r_ts = rec[0] if isinstance(rec, (list, tuple)) else rec
    t_arr = np.asarray(r_ts.times, dtype=np.float64)
    if t_arr.size < 2:
      continue

    r_data = np.asarray(r_ts.data, dtype=np.float64)
    n_data = np.asarray(np_ts.data, dtype=np.float64)
    i_data = np.asarray(ip_ts.data, dtype=np.float64)
    step = max(1, t_arr.size // max_points)
    idx = np.arange(0, t_arr.size, step)
    if idx[-1] != t_arr.size - 1:
      idx = np.append(idx, t_arr.size - 1)

    def _pack_cols(arr: np.ndarray, c0: int, c1: int) -> list[list[float]]:
      return np.round(arr[idx, c0:c1], 4).T.tolist()

    entry: dict[str, Any] = {
        "label": seq_name,
        "t": np.round(t_arr[idx] - t_arr[0], 3).tolist(),
        "q_real": _pack_cols(r_data, 0, n_pos),
        "q_nom": _pack_cols(n_data, 0, n_pos),
        "q_id": _pack_cols(i_data, 0, n_pos),
    }
    if has_torque and r_data.shape[1] >= 2 * n_pos:
      entry["tau_real"] = _pack_cols(r_data, n_pos, 2 * n_pos)
      entry["tau_nom"] = _pack_cols(n_data, n_pos, 2 * n_pos)
      entry["tau_id"] = _pack_cols(i_data, n_pos, 2 * n_pos)
    out[kind] = entry
  return out


def _rollout_trajectories_with_mujoco(
    summary: Mapping[str, Any],
    telemetry_dir: Path,
    nominal_xml: Path,
    *,
    max_points: int = 160,
) -> tuple[dict[str, dict[str, Any]], dict[str, Any]]:
  """Simulates nominal vs identified open-loop rollouts for standalone CLI."""
  import mujoco  # pylint: disable=g-import-not-at-top

  arm = str(summary["arm"])
  tel = np.load(telemetry_dir / f"{arm}_telemetry.npz", allow_pickle=False)
  seg_doc = json.loads((telemetry_dir / "segments.json").read_text())
  raw_segs = (
      seg_doc["arms"][arm]
      if isinstance(seg_doc, dict)
      and isinstance(seg_doc.get("arms"), dict)
      and arm in seg_doc["arms"]
      else (
          seg_doc.get("segments", seg_doc)
          if isinstance(seg_doc, dict)
          else seg_doc
      )
  )
  segs = [s for s in raw_segs if s.get("arm", arm) == arm]

  t_all = np.asarray(tel["t"], dtype=np.float64)
  dt_med = float(np.median(np.diff(t_all))) if t_all.size > 1 else 0.01
  meta = (
      json.loads(str(tel["metadata_json"].item()))
      if "metadata_json" in tel
      else {}
  )
  rec_info = {
      "duration_s": (
          round(float(t_all[-1] - t_all[0]), 2) if t_all.size else 0.0
      ),
      "hz": round(1.0 / max(dt_med, 1e-6), 1),
      "samples": int(t_all.size),
      "segments": len(segs),
      "aborted": bool(tel["aborted"].item()) if "aborted" in tel else False,
      "adaptive_skips": list(meta.get("adaptive_skips") or []),
  }

  joints = list(summary["joints"])
  actuators = list(summary["actuators"])
  n_j = len(joints)
  gravcomp = bool(summary.get("gravcomp", False))
  torque_is_total = bool(summary.get("torque_is_total", gravcomp))
  probe_arm = (meta.get("probe") or {}).get("arms", {}).get(arm) or {}
  probed_kp = probe_arm.get("kp") or (meta.get("probe") or {}).get("kp")
  probed_kd = (
      probe_arm.get("kd")
      or probe_arm.get("kv")
      or (meta.get("probe") or {}).get("kd")
  )
  gc_factor_raw = probe_arm.get(
      "gravity_comp_factor",
      (meta.get("probe") or {}).get("gravity_comp_factor", 1.0),
  )

  def _compile(apply_identified: bool) -> Any:
    sp = mujoco.MjSpec.from_file(str(nominal_xml))
    sp.option.timestep = 0.002
    sp.option.disableflags = int(sp.option.disableflags) | int(
        mujoco.mjtDisableBit.mjDSBL_CONTACT
    )
    # Apply probed SI gains before identified overrides (matches fit_sysid).
    if isinstance(probed_kp, Sequence) and len(probed_kp) >= len(actuators):
      for an, kp_v in zip(actuators, probed_kp[: len(actuators)]):
        kp_f = float(kp_v)
        if np.isfinite(kp_f) and kp_f > 0.0:
          act = sp.actuator(an)
          gp = np.asarray(act.gainprm, dtype=np.float64).copy()
          bp = np.asarray(act.biasprm, dtype=np.float64).copy()
          gp[0] = kp_f
          bp[1] = -kp_f
          act.gainprm = gp
          act.biasprm = bp
    if isinstance(probed_kd, Sequence) and len(probed_kd) >= len(actuators):
      for an, kd_v in zip(actuators, probed_kd[: len(actuators)]):
        kd_f = float(kd_v)
        if np.isfinite(kd_f) and kd_f >= 0.0:
          act = sp.actuator(an)
          bp = np.asarray(act.biasprm, dtype=np.float64).copy()
          bp[2] = -kd_f
          act.biasprm = bp

    probe_m = sp.compile()
    joint_body_idx: dict[str, int] = {}
    for j_idx, jn in enumerate(joints):
      bid = int(probe_m.jnt_bodyid[int(probe_m.joint(jn).id)])
      bname = mujoco.mj_id2name(probe_m, mujoco.mjtObj.mjOBJ_BODY, bid)
      if bname:
        joint_body_idx[bname] = j_idx

    if gravcomp:
      gc_arr = np.asarray(gc_factor_raw, dtype=np.float64).ravel()
      gc_vec = (
          [float(x) for x in gc_arr[: len(joints)]]
          if gc_arr.size >= len(joints)
          and np.all(np.isfinite(gc_arr[: len(joints)]))
          else None
      )
      gc_scale = (
          float(gc_arr[0])
          if gc_arr.size == 1 and np.isfinite(gc_arr[0])
          else 1.0
      )
      authored_gc = [
          b
          for b in sp.bodies
          if b.name != "world" and float(getattr(b, "gravcomp", 0.0)) > 0.0
      ]
      if authored_gc:
        for b in authored_gc:
          if b.name in joint_body_idx:
            fac = (
                gc_vec[joint_body_idx[b.name]]
                if gc_vec is not None
                else gc_scale
            )
            b.gravcomp = float(b.gravcomp) * fac
      else:
        for b in sp.bodies:
          if b.name in joint_body_idx:
            b.gravcomp = (
                gc_vec[joint_body_idx[b.name]]
                if gc_vec is not None
                else gc_scale
            )
          elif b.name != "world":
            b.gravcomp = gc_vec[-1] if gc_vec is not None else gc_scale
    else:
      for b in sp.bodies:
        if b.name != "world" and float(getattr(b, "gravcomp", 0.0)) > 0.0:
          b.gravcomp = 0.0

    if apply_identified:
      ps = summary["parameters"]
      for jn, an in zip(joints, actuators):
        jnt = sp.joint(jn)
        if f"{jn}_armature" in ps and not ps[f"{jn}_armature"].get("frozen"):
          jnt.armature = float(ps[f"{jn}_armature"]["identified"][0])
        if f"{jn}_frictionloss" in ps and not ps[f"{jn}_frictionloss"].get(
            "frozen"
        ):
          jnt.frictionloss = float(ps[f"{jn}_frictionloss"]["identified"][0])
        if f"{jn}_damping" in ps and not ps[f"{jn}_damping"].get("frozen"):
          val = float(ps[f"{jn}_damping"]["identified"][0])
          cur = np.asarray(jnt.damping, dtype=np.float64)
          if cur.ndim > 0 and cur.size > 1:
            upd = cur.copy()
            upd[0] = val
            jnt.damping = upd
          else:
            jnt.damping = val
        act = sp.actuator(an)
        if f"{an}_kp" in ps and not ps[f"{an}_kp"].get("frozen"):
          kp = float(ps[f"{an}_kp"]["identified"][0])
          gp = np.asarray(act.gainprm, dtype=np.float64).copy()
          bp = np.asarray(act.biasprm, dtype=np.float64).copy()
          gp[0] = kp
          bp[1] = -kp
          act.gainprm = gp
          act.biasprm = bp
        if f"{an}_kv" in ps and not ps[f"{an}_kv"].get("frozen"):
          kv = float(ps[f"{an}_kv"]["identified"][0])
          bp = np.asarray(act.biasprm, dtype=np.float64).copy()
          bp[2] = -kv
          act.biasprm = bp
      for b in sp.bodies:
        if not b.name or b.name == "world":
          continue
        if f"{b.name}_mass" in ps and not ps[f"{b.name}_mass"].get("frozen"):
          new_m = float(ps[f"{b.name}_mass"]["identified"][0])
          nom_m = float(ps[f"{b.name}_mass"]["nominal"][0])
          scale = new_m / max(nom_m, 1e-9)
          bid = mujoco.mj_name2id(probe_m, mujoco.mjtObj.mjOBJ_BODY, b.name)
          if bid >= 0:
            if hasattr(b, "explicitinertial"):
              b.explicitinertial = True
            if hasattr(b, "fullinertia"):
              b.fullinertia = [float("nan")] * 6
            b.ipos = [float(x) for x in probe_m.body_ipos[bid]]
            b.iquat = [float(x) for x in probe_m.body_iquat[bid]]
            if hasattr(b, "ialt") and hasattr(
                mujoco.mjtOrientation, "mjORIENTATION_QUAT"
            ):
              b.ialt.type = mujoco.mjtOrientation.mjORIENTATION_QUAT
            base_i = [float(x) for x in probe_m.body_inertia[bid]]
          else:
            raw_i = getattr(b, "inertia", None)
            base_i = [float(x) for x in raw_i] if raw_i is not None else []
          b.mass = new_m
          if base_i and any(x > 0.0 for x in base_i):
            b.inertia = [max(x * scale, 1e-12) for x in base_i]
        for ax, ax_name in enumerate(("x", "y", "z")):
          if f"{b.name}_com_{ax_name}" in ps and not ps[
              f"{b.name}_com_{ax_name}"
          ].get("frozen"):
            ipos = [float(x) for x in b.ipos]
            ipos[ax] = float(ps[f"{b.name}_com_{ax_name}"]["identified"][0])
            b.ipos = ipos
        if f"{b.name}_gravcomp" in ps and not ps[f"{b.name}_gravcomp"].get(
            "frozen"
        ):
          b.gravcomp = float(ps[f"{b.name}_gravcomp"]["identified"][0])
    return sp.compile()

  m_nom = _compile(False)
  m_id = _compile(True)
  qpos_idx = [int(m_nom.joint(jn).qposadr[0]) for jn in joints]
  dof_idx = [int(m_nom.joint(jn).dofadr[0]) for jn in joints]
  act_idx = [int(m_nom.actuator(an).id) for an in actuators]

  def _sim(
      model: Any,
      t_s: np.ndarray,
      q0: np.ndarray,
      dq0: np.ndarray,
      qc: np.ndarray,
  ):
    d = mujoco.MjData(model)
    if model.nkey > 0:
      mujoco.mj_resetDataKeyframe(model, d, 0)
    else:
      d.qpos[:] = 0.0
    d.qvel[:] = 0.0
    for c, (qa, da) in enumerate(zip(qpos_idx, dof_idx)):
      d.qpos[qa] = float(q0[c])
      d.qvel[da] = float(dq0[c])
    # Set initial ctrl BEFORE mj_forward so t=0 actuator_force does not spike
    # to -kp * q0.
    for c, ai in enumerate(act_idx):
      d.ctrl[ai] = float(qc[0, c])
    mujoco.mj_forward(model, d)
    n = len(t_s)
    qs = np.zeros((n, n_j))
    ts = np.zeros((n, n_j))
    qs[0] = [d.qpos[qa] for qa in qpos_idx]
    ts[0] = [
        d.actuator_force[ai] + (d.qfrc_gravcomp[da] if torque_is_total else 0.0)
        for ai, da in zip(act_idx, dof_idx)
    ]
    dt = model.opt.timestep
    for k in range(1, n):
      for c, ai in enumerate(act_idx):
        d.ctrl[ai] = float(qc[k - 1, c])
      steps = max(1, int(round((t_s[k] - t_s[k - 1]) / dt)))
      for _ in range(steps):
        mujoco.mj_step(model, d)
      qs[k] = [d.qpos[qa] for qa in qpos_idx]
      ts[k] = [
          d.actuator_force[ai]
          + (d.qfrc_gravcomp[da] if torque_is_total else 0.0)
          for ai, da in zip(act_idx, dof_idx)
      ]
    return qs, ts

  picks = [
      (
          "validation",
          "Validation (held-out)",
          lambda s: s["kind"] == "validation",
      ),
      (
          "dynamic",
          "Dynamic (multi-sine + chirp)",
          lambda s: s["kind"] == "dynamic"
          and s.get("cycle", 0) == 0
          and (s["idx1"] - s["idx0"]) > 50,
      ),
      (
          "step",
          "Step response",
          lambda s: s["kind"] == "step"
          and s.get("cycle", 0) == 0
          and s.get("direction") == "+",
      ),
      (
          "pass",
          "Fast pass (friction)",
          lambda s: s["kind"] == "pass"
          and s.get("pose", 0) == 0
          and s.get("direction") == "+"
          and s.get("speed", 0) > 0.2,
      ),
      (
          "feedback_only",
          "Feedback-only (no FF)",
          lambda s: s["kind"] == "feedback_only",
      ),
      (
          "hold",
          "Static hold (gravity)",
          lambda s: s["kind"] == "hold"
          and s.get("pose", 0) == 0
          and s.get("cycle", 0) == 0
          and s.get("direction") == "+",
      ),
  ]
  has_tau = "tau_j" in tel and np.all(np.isfinite(tel["tau_j"]))
  trajs: dict[str, dict[str, Any]] = {}
  for kind, label, pred in picks:
    cands = [s for s in segs if pred(s)]
    if not cands:
      continue
    s = cands[0]
    i0, i1 = int(s["idx0"]), int(s["idx1"])
    # Match fit_sysid.py's 0.5 s approach pre-roll for pass and hold segments.
    i_pre = i0
    if kind in ("hold", "pass") and i0 > 0:
      t_start = float(t_all[i0]) - 0.5
      i_pre = int(np.searchsorted(t_all[:i0], t_start, side="left"))
    offset = i0 - i_pre
    t_full = t_all[i_pre:i1] - t_all[i_pre]
    q_r_full = np.asarray(tel["q_meas"][i_pre:i1], dtype=np.float64)
    dq_r_full = np.asarray(tel["dq_meas"][i_pre:i1], dtype=np.float64)
    q_c_full = np.asarray(tel["q_cmd"][i_pre:i1], dtype=np.float64)
    q_n_full, t_n_full = _sim(
        m_nom, t_full, q_r_full[0], dq_r_full[0], q_c_full
    )
    q_i_full, t_i_full = _sim(m_id, t_full, q_r_full[0], dq_r_full[0], q_c_full)
    t_s = t_all[i0:i1] - t_all[i0]
    q_r = q_r_full[offset:]
    q_c = q_c_full[offset:]
    q_n, t_n = q_n_full[offset:], t_n_full[offset:]
    q_i, t_i = q_i_full[offset:], t_i_full[offset:]

    step = max(1, len(t_s) // max_points)
    idx = np.arange(0, len(t_s), step)
    if idx[-1] != len(t_s) - 1:
      idx = np.append(idx, len(t_s) - 1)

    def _p(a: np.ndarray) -> list[list[float]]:
      return np.round(a[idx], 4).T.tolist()

    entry: dict[str, Any] = {
        "label": label,
        "t": np.round(t_s[idx], 3).tolist(),
        "q_cmd": _p(q_c),
        "q_real": _p(q_r),
        "q_nom": _p(q_n),
        "q_id": _p(q_i),
    }
    if has_tau:
      t_r = np.asarray(tel["tau_j"][i0:i1], dtype=np.float64)
      entry["tau_real"] = _p(t_r)
      entry["tau_nom"] = _p(t_n)
      entry["tau_id"] = _p(t_i)
    trajs[kind] = entry
  return trajs, rec_info


_HTML_TEMPLATE = r"""<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="UTF-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1.0" />
  <title>__TITLE__</title>
  <style>
    :root {
      --bg: #f8fafc; --card: #ffffff; --card2: #f1f5f9; --border: #e2e8f0;
      --fg: #0f172a; --muted: #475569; --primary: #2563eb; --primary-fg: #ffffff;
      --secondary: #eff6ff; --secondary-fg: #1d4ed8;
      --success: #15803d; --warning: #b45309; --error: #b91c1c;
      --real: #0f172a; --cmd: #64748b;
    }
    @media (prefers-color-scheme: dark) {
      :root {
        --bg: #0b1120; --card: #111827; --card2: #1e293b; --border: #1f2937;
        --fg: #f1f5f9; --muted: #94a3b8; --primary: #3b82f6; --primary-fg: #ffffff;
        --secondary: #1e293b; --secondary-fg: #93c5fd;
        --success: #4ade80; --warning: #fbbf24; --error: #f87171;
        --real: #f8fafc; --cmd: #64748b;
      }
    }
    * { box-sizing: border-box; }
    body { margin: 0; background: var(--bg); color: var(--fg); font-family: system-ui, -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif; font-size: 14px; line-height: 1.45; }
    .wrap { max-width: 1080px; margin: 0 auto; padding: 24px 20px 44px; }
    .hdr { display: flex; flex-wrap: wrap; align-items: flex-start; justify-content: space-between; gap: 16px; padding-bottom: 16px; border-bottom: 1px solid var(--border); margin-bottom: 20px; }
    .eyebrow { font-size: 11px; font-family: ui-monospace, SFMono-Regular, Menlo, monospace; text-transform: uppercase; letter-spacing: 0.06em; color: var(--muted); }
    h1 { margin: 4px 0 6px; font-size: 20px; font-weight: 600; letter-spacing: -0.01em; }
    .sub { margin: 0; font-size: 13px; color: var(--muted); }
    .badges { display: flex; flex-wrap: wrap; gap: 8px; font-size: 12px; font-family: ui-monospace, monospace; }
    .badge { padding: 4px 10px; border-radius: 999px; border: 1px solid var(--border); background: var(--card); }
    .arm-bar { display: flex; flex-wrap: wrap; gap: 8px; margin-bottom: 16px; }
    .kpis { display: grid; grid-template-columns: repeat(4, 1fr); gap: 12px; margin-bottom: 20px; }
    .kpi { padding: 14px; border-radius: 10px; background: var(--card); border: 1px solid var(--border); }
    .kpi-l { font-size: 12px; color: var(--muted); }
    .kpi-v { font-size: 18px; font-weight: 600; font-family: ui-monospace, monospace; margin-top: 4px; font-variant-numeric: tabular-nums; }
    .kpi-s { font-size: 12px; color: var(--muted); margin-top: 2px; }
    .tabs { display: flex; flex-wrap: wrap; gap: 8px; border-bottom: 1px solid var(--border); padding-bottom: 12px; margin-bottom: 20px; }
    .btn { padding: 6px 12px; border-radius: 6px; border: 1px solid var(--border); background: var(--card); color: var(--fg); font-size: 13px; font-weight: 500; cursor: pointer; }
    .btn:hover { background: var(--card2); }
    .btn.active { background: var(--primary); color: var(--primary-fg); border-color: var(--primary); }
    .btn-sm { padding: 4px 10px; font-size: 12px; }
    .btn-sec { background: var(--secondary); color: var(--secondary-fg); border-color: var(--primary); }
    .card { padding: 16px; border-radius: 10px; background: var(--card); border: 1px solid var(--border); margin-bottom: 16px; }
    .card-hdr { display: flex; flex-wrap: wrap; align-items: center; justify-content: space-between; gap: 10px; margin-bottom: 12px; }
    .card-hdr h2 { margin: 0; font-size: 15px; font-weight: 600; }
    .muted { color: var(--muted); font-size: 12px; }
    .mono { font-family: ui-monospace, SFMono-Regular, Menlo, monospace; font-variant-numeric: tabular-nums; }
    .pill-row { display: flex; flex-wrap: wrap; gap: 6px; margin-bottom: 12px; }
    .chart-box { position: relative; width: 100%; }
    canvas { width: 100%; display: block; }
    .tip { position: absolute; pointer-events: none; z-index: 10; padding: 8px 10px; border-radius: 6px; background: var(--card); border: 1px solid var(--border); box-shadow: 0 8px 20px rgba(0,0,0,0.18); font-size: 12px; font-family: ui-monospace, monospace; }
    .hidden { display: none !important; }
    .legend { display: flex; flex-wrap: wrap; gap: 14px; font-size: 12px; color: var(--muted); align-items: center; padding-top: 10px; border-top: 1px solid var(--border); margin-top: 10px; justify-content: space-between; }
    .leg-group { display: flex; flex-wrap: wrap; gap: 14px; align-items: center; }
    .leg-item { display: inline-flex; align-items: center; gap: 6px; cursor: pointer; user-select: none; }
    .leg-item.off { opacity: 0.35; text-decoration: line-through; }
    .sw { width: 11px; height: 11px; border-radius: 2px; display: inline-block; }
    .sw-line { width: 14px; height: 0; border-top: 2.5px solid currentColor; display: inline-block; }
    table { width: 100%; border-collapse: collapse; font-size: 12px; font-family: ui-monospace, monospace; font-variant-numeric: tabular-nums; }
    th, td { padding: 8px 10px; border-bottom: 1px solid var(--border); text-align: left; white-space: nowrap; }
    th { color: var(--muted); font-weight: 500; }
    .tag { display: inline-block; padding: 1px 6px; border-radius: 4px; font-size: 11px; background: var(--secondary); color: var(--secondary-fg); }
    a { color: var(--primary); }
    .cam-img { width: 100%; border-radius: 8px; border: 1px solid var(--border); display: block; margin-top: 8px; }
    .notes-list { margin: 8px 0 0; padding-left: 18px; color: var(--muted); font-size: 13px; }
    .notes-list li { margin-bottom: 6px; }
    @media (max-width: 760px) { .kpis { grid-template-columns: repeat(2, 1fr); } }
  </style>
</head>
<body>
<div class="wrap">
  <header class="hdr">
    <div>
      <div class="eyebrow">sysid-excitation · Real vs MuJoCo Sim Report</div>
      <h1>__TITLE__</h1>
      <p class="sub">__SUBTITLE__</p>
    </div>
    <div class="badges" id="badges"></div>
  </header>

  <div class="arm-bar hidden" id="arm-bar"></div>
  <section class="kpis" id="kpis"></section>

  <nav class="tabs" role="tablist">
    <button class="btn active" data-tab="bars">Before / After Tracking Error</button>
    <button class="btn" data-tab="traj" id="tab-btn-traj">Real vs Sim Trajectories</button>
    <button class="btn" data-tab="params">Identified Parameters</button>
    <button class="btn" data-tab="meta">Run Summary</button>
  </nav>

  <!-- Tab 1: Before / After Bar Chart -->
  <section id="tab-bars">
    <div class="card">
      <div class="card-hdr">
        <div>
          <h2>Tracking Error Before (Nominal) vs. After (Identified)</h2>
          <div class="muted">Hover any joint for exact mrad &amp; % reduction. Dashed amber bars show raw hardware repeatability floor.</div>
        </div>
        <div style="display:flex; gap:6px;">
          <button id="btn-lin" class="btn btn-sm btn-sec">Linear</button>
          <button id="btn-log" class="btn btn-sm">Log</button>
        </div>
      </div>
      <div class="pill-row" id="stage-tabs"></div>
      <div class="chart-box">
        <canvas id="bar-canvas" style="height:280px;"></canvas>
        <div id="bar-tip" class="tip hidden"></div>
      </div>
      <div class="legend">
        <div class="leg-group">
          <span class="leg-item"><span class="sw" style="background:var(--error)"></span>Before (Nominal)</span>
          <span class="leg-item"><span class="sw" style="background:var(--success)"></span>After (Identified)</span>
          <span class="leg-item"><span class="sw-line" style="border-top-style:dashed; color:var(--warning)"></span>Repeatability Floor</span>
        </div>
        <div id="extra-links" class="mono" style="font-size:12px;"></div>
      </div>
    </div>
    <div class="card hidden" id="camera-card">
      <div class="card-hdr">
        <h2>Workspace Camera Check (Step 1 Preflight)</h2>
        <span class="muted mono" id="camera-caption"></span>
      </div>
      <img id="camera-img" class="cam-img" alt="Workspace preflight camera overview" />
    </div>
  </section>

  <!-- Tab 2: Real vs Sim Trajectory Overlay -->
  <section id="tab-traj" class="hidden">
    <div class="card">
      <div class="card-hdr">
        <div>
          <h2 id="traj-title">Real Hardware vs MuJoCo Sim Trajectory</h2>
          <div class="muted" id="traj-sub">Compare open-loop Nominal and Identified rollouts directly against recorded hardware telemetry.</div>
        </div>
        <div style="display:flex; gap:6px;" id="traj-mode-bar">
          <button class="btn btn-sm active" data-mode="pos">Position (deg)</button>
          <button class="btn btn-sm" data-mode="tau" id="btn-mode-tau">Torque (Nm)</button>
        </div>
      </div>
      <div class="pill-row" id="traj-stage-tabs"></div>
      <div class="pill-row" id="traj-joint-tabs"></div>
      <div class="chart-box">
        <canvas id="traj-main" style="height:270px;"></canvas>
      </div>
      <div style="margin-top:12px;">
        <div class="muted" id="traj-err-label" style="margin-bottom:4px;"></div>
        <canvas id="traj-err" style="height:135px;"></canvas>
      </div>
      <div id="traj-readout" class="muted mono" style="margin-top:8px;">Hover over either plot to inspect exact values at any timestamp.</div>
      <div class="legend" id="traj-legend"></div>
    </div>
  </section>

  <!-- Tab 3: Identified Parameters -->
  <section id="tab-params" class="hidden">
    <div class="card" style="overflow-x:auto;">
      <div class="card-hdr">
        <h2 id="params-title">Identified Parameters</h2>
        <div id="param-links" class="mono" style="font-size:12px; display:flex; gap:12px;"></div>
      </div>
      <table id="param-table"></table>
      <p class="muted" style="margin-top:10px;">* Values marked with <code>*</code> hit an optimization box bound. Cadence &amp; CAD link weights stay fixed during fitting.</p>
    </div>
    <div class="card hidden" id="not-est-card">
      <div class="card-hdr"><h2>Not Estimated (Fixed / Out of Scope)</h2></div>
      <ul class="notes-list" id="not-est-list"></ul>
    </div>
    <div class="card hidden" id="corr-card">
      <div class="card-hdr"><h2>Strong Parameter Correlations (|r| &ge; 0.8)</h2></div>
      <table id="corr-table"></table>
    </div>
  </section>

  <!-- Tab 4: Run Summary -->
  <section id="tab-meta" class="hidden">
    <div class="card">
      <div class="card-hdr"><h2>Recording &amp; Optimization Configuration</h2></div>
      <table id="meta-table"></table>
    </div>
    <div class="card hidden" id="sag-card">
      <div class="card-hdr">
        <div>
          <h2>Static Gravity Sag &amp; Position Hysteresis (Double-Sided Holds)</h2>
          <div class="muted" id="sag-sub">Averaged across opposite-approach holds to cancel Coulomb friction &amp; backlash; half-difference measures the position hysteresis deadband.</div>
        </div>
      </div>
      <div style="overflow-x:auto;"><table id="sag-table"></table></div>
    </div>
    <div class="card hidden" id="notes-card">
      <div class="card-hdr"><h2>Run Notes &amp; Findings</h2></div>
      <ul class="notes-list" id="notes-list"></ul>
    </div>
  </section>
</div>

<script>
const REPORT = __REPORT_JSON__;
const RAD2DEG = 180 / Math.PI;
const state = {
  armIdx: 0,
  tab: 'bars',
  barStage: 'heldout',
  useLog: false,
  trajStage: 'validation',
  trajJoint: 0,
  trajMode: 'pos',
  show: { real: true, id: true, nom: true, cmd: true },
  hoverIdx: null,
};
let barRects = [];

function cssVar(n, fb) {
  return getComputedStyle(document.documentElement).getPropertyValue(n).trim() || fb;
}
function esc(v) {
  return String(v ?? '')
    .replace(/&/g, '&amp;')
    .replace(/</g, '&lt;')
    .replace(/>/g, '&gt;')
    .replace(/"/g, '&quot;')
    .replace(/'/g, '&#39;');
}
function safeUrl(raw, allowDataImage) {
  if (typeof raw !== 'string') return null;
  const s = raw.trim();
  if (!s || /[\u0000-\u001f\u007f]/.test(s)) return null;
  if (/^https?:\/\//i.test(s)) return s;
  if (allowDataImage && /^data:image\/(?:png|jpe?g|gif|webp|bmp|avif|tiff);/i.test(s)) return s;
  if (/^[^:/?#]+(?:[/?#]|$)/.test(s) || /^\/(?!\/)/.test(s)) return s;
  return null;
}
function renderLinks(el, links, opts) {
  el.textContent = '';
  const suffix = (opts && opts.suffix) || '';
  const sep = (opts && opts.sep) || '';
  Object.entries(links || {}).forEach(([label, href], idx) => {
    if (idx > 0 && sep) el.appendChild(document.createTextNode(sep));
    const url = safeUrl(href, false);
    if (url) {
      const a = document.createElement('a');
      a.href = url;
      a.target = '_blank';
      a.rel = 'noopener noreferrer';
      a.textContent = `${label}${suffix}`;
      el.appendChild(a);
    } else {
      const s = document.createElement('span');
      s.textContent = label;
      el.appendChild(s);
    }
  });
}
function renderTextList(el, items) {
  el.textContent = '';
  for (const item of items) {
    const li = document.createElement('li');
    li.textContent = String(item ?? '');
    el.appendChild(li);
  }
}
function curArm() { return REPORT.arms[state.armIdx]; }

function renderBadges() {
  const el = document.getElementById('badges');
  el.innerHTML = '';
  for (const b of REPORT.badges || []) {
    const s = document.createElement('span');
    s.className = 'badge';
    if (b.tone === 'success') s.style.color = 'var(--success)';
    if (b.tone === 'warning') s.style.color = 'var(--warning)';
    s.textContent = b.text;
    el.appendChild(s);
  }
}

function renderArmBar() {
  const el = document.getElementById('arm-bar');
  if (REPORT.arms.length <= 1) { el.classList.add('hidden'); return; }
  el.classList.remove('hidden');
  el.innerHTML = '';
  REPORT.arms.forEach((a, idx) => {
    const b = document.createElement('button');
    b.className = 'btn btn-sm' + (idx === state.armIdx ? ' active' : '');
    b.textContent = `${a.label} (${a.heldout_id.toFixed(2)} mrad)`;
    b.onclick = () => { state.armIdx = idx; state.hoverIdx = null; syncDefaults(); render(); };
    el.appendChild(b);
  });
}

function syncDefaults() {
  const a = curArm();
  const stKeys = Object.keys(a.stages);
  if (!a.stages[state.barStage] && stKeys.length) state.barStage = stKeys[0];
  const trKeys = Object.keys(a.trajectories || {});
  document.getElementById('tab-btn-traj').classList.toggle('hidden', trKeys.length === 0);
  if (trKeys.length && !a.trajectories[state.trajStage]) state.trajStage = trKeys[0];
  if (state.trajJoint >= a.joints.length) state.trajJoint = 0;
}

function fmtTorqueSource(src) {
  if (src === 'link_torque_sensor') return 'Link-side torque sensor (calibrated joint torque)';
  if (src === 'motor_current_estimate') return 'Motor current estimate (no joint torque sensor; scale/offset error expected)';
  if (src === 'none') return 'None (position-only)';
  return src || 'Unknown';
}

function renderKPIs() {
  const a = curArm();
  const rec = a.recording || {};
  const recMain = rec.duration_s ? `${rec.duration_s} s · ${rec.hz || 100} Hz` : (a.gravcomp ? 'Gravity Comp: On' : 'Gravity Comp: Off');
  const recSub = rec.samples ? `${rec.samples.toLocaleString()} samples · ${rec.segments || 0} segments` : (a.fit_gains ? 'PD gains fitted' : 'PD gains frozen (probed)');
  const tauMain = a.tau_id_mean !== null
    ? `${esc(a.tau_nom_mean)} &rarr; <span style="color:var(--success)">${esc(a.tau_id_mean)} Nm</span>`
    : (a.torque_residual_active ? 'Active' : 'Position-only');
  const isCurrentEst = a.torque_source === 'motor_current_estimate';
  const tauSub = a.torque_residual_active
    ? (isCurrentEst
        ? 'pos + motor-current tau_j (est., offset expected)'
        : (a.torque_source === 'link_torque_sensor' ? 'pos + link-side torque sensor' : 'pos + tau_j residuals'))
    : (a.torque_residual_skipped_reason === 'link_torque_sensor_mismatch'
        ? 'skipped (link-side torque sensor)'
        : (a.gravcomp ? 'kp auto-frozen (no tau_j)' : 'position residuals'));
  document.getElementById('kpis').innerHTML = `
    <div class="kpi">
      <div class="kpi-l">Held-out RMSE (Before &rarr; After)</div>
      <div class="kpi-v">${esc(a.heldout_nom.toFixed(2))} &rarr; <span style="color:var(--success)">${esc(a.heldout_id.toFixed(2))} mrad</span></div>
      <div class="kpi-s">-${esc(a.pct_reduction.toFixed(1))}% overall (${esc(a.joints.length)} joints)</div>
    </div>
    <div class="kpi">
      <div class="kpi-l">Hardware Repeatability Floor</div>
      <div class="kpi-v" style="color:var(--warning)">${esc(a.floor_mean.toFixed(2))} mrad</div>
      <div class="kpi-s">validation vs. repeat copy</div>
    </div>
    <div class="kpi">
      <div class="kpi-l">Recording</div>
      <div class="kpi-v">${esc(recMain)}</div>
      <div class="kpi-s">${esc(recSub)}</div>
    </div>
    <div class="kpi">
      <div class="kpi-l">Torque Fit / Residual Mode</div>
      <div class="kpi-v">${tauMain}</div>
      <div class="kpi-s">${esc(tauSub)}</div>
    </div>`;
}

function renderBarStageTabs() {
  const a = curArm();
  const el = document.getElementById('stage-tabs');
  el.innerHTML = '';
  for (const [k, st] of Object.entries(a.stages)) {
    const b = document.createElement('button');
    b.className = 'btn btn-sm' + (k === state.barStage ? ' active' : '');
    b.textContent = st.label;
    b.onclick = () => { state.barStage = k; renderBarStageTabs(); drawBars(); };
    el.appendChild(b);
  }
  document.getElementById('btn-lin').className = 'btn btn-sm' + (!state.useLog ? ' btn-sec' : '');
  document.getElementById('btn-log').className = 'btn btn-sm' + (state.useLog ? ' btn-sec' : '');

  const lnk = document.getElementById('extra-links');
  renderLinks(lnk, a.links, { suffix: ' \u2197', sep: ' \u00b7 ' });

  const camCard = document.getElementById('camera-card');
  const camSrc = safeUrl(REPORT.camera_image, true);
  if (camSrc) {
    camCard.classList.remove('hidden');
    document.getElementById('camera-img').src = camSrc;
    document.getElementById('camera-caption').textContent = REPORT.camera_caption || '';
  } else {
    camCard.classList.add('hidden');
    document.getElementById('camera-img').removeAttribute('src');
  }
}

function setupCanvas(c, hCss) {
  const dpr = window.devicePixelRatio || 1;
  const w = c.clientWidth;
  if (!w) return null;
  c.width = Math.round(w * dpr);
  c.height = Math.round(hCss * dpr);
  const ctx = c.getContext('2d');
  ctx.scale(dpr, dpr);
  ctx.clearRect(0, 0, w, hCss);
  return { ctx, w, h: hCss };
}

function drawBars() {
  const a = curArm();
  const st = a.stages[state.barStage];
  if (!st) return;
  const c = document.getElementById('bar-canvas');
  const g = setupCanvas(c, 280);
  if (!g) return;
  const { ctx, w, h } = g;

  const colNom = cssVar('--error', '#b91c1c');
  const colId = cssVar('--success', '#15803d');
  const colFloor = cssVar('--warning', '#b45309');
  const colFg = cssVar('--fg', '#0f172a');
  const colMuted = cssVar('--muted', '#475569');
  const colGrid = cssVar('--border', '#e2e8f0');

  const pad = { top: 24, right: 16, bottom: 30, left: 48 };
  const pw = w - pad.left - pad.right, ph = h - pad.top - pad.bottom;
  const maxVal = Math.max(...st.nom_j, ...st.id_j, ...a.floor, 5);
  const linMax = Math.max(10, Math.ceil(Math.min(maxVal * 1.15, 65) / 5) * 5);
  const logMin = 0.2, logMax = Math.max(100, Math.pow(10, Math.ceil(Math.log10(maxVal * 1.2))));

  const yOf = (val) => {
    if (state.useLog) {
      const cl = Math.max(logMin, Math.min(logMax, val));
      const f = (Math.log10(cl) - Math.log10(logMin)) / (Math.log10(logMax) - Math.log10(logMin));
      return pad.top + ph * (1 - f);
    }
    return pad.top + ph * (1 - Math.min(1, val / linMax));
  };

  const ticks = state.useLog
    ? [0.2, 1, 5, 10, 50, 100, 500].filter(v => v <= logMax)
    : Array.from({ length: 6 }, (_, i) => Math.round((i / 5) * linMax));
  ctx.font = '11px ui-monospace, monospace';
  ctx.textAlign = 'right'; ctx.textBaseline = 'middle';
  for (const tv of ticks) {
    const y = yOf(tv);
    ctx.strokeStyle = colGrid; ctx.lineWidth = 1;
    ctx.beginPath(); ctx.moveTo(pad.left, y); ctx.lineTo(w - pad.right, y); ctx.stroke();
    ctx.fillStyle = colMuted; ctx.fillText(String(tv), pad.left - 8, y);
  }
  ctx.fillStyle = colMuted; ctx.textAlign = 'left'; ctx.fillText('mrad', 2, 12);

  const gw = pw / a.joints.length;
  const bw = Math.min(34, gw * 0.30);
  const gap = 6;
  barRects = [];
  for (let i = 0; i < a.joints.length; i++) {
    const cx = pad.left + gw * (i + 0.5);
    const nom = st.nom_j[i], idv = st.id_j[i], fl = a.floor[i] || 0;
    const xNom = cx - bw - gap / 2, xId = cx + gap / 2;
    const yBase = pad.top + ph, yNom = yOf(nom), yId = yOf(idv);

    ctx.fillStyle = colNom; ctx.globalAlpha = 0.82;
    ctx.fillRect(xNom, yNom, bw, Math.max(1, yBase - yNom));
    if (!state.useLog && nom > linMax) {
      ctx.globalAlpha = 1; ctx.fillStyle = colNom; ctx.font = 'bold 11px ui-monospace, monospace';
      ctx.textAlign = 'center'; ctx.fillText(`↑${Math.round(nom)}`, xNom + bw / 2, pad.top - 9);
    }

    ctx.fillStyle = colId; ctx.globalAlpha = 0.9;
    ctx.fillRect(xId, yId, bw, Math.max(1, yBase - yId));
    ctx.globalAlpha = 1; ctx.fillStyle = colFg; ctx.font = '11px ui-monospace, monospace';
    ctx.textAlign = 'center'; ctx.fillText(idv.toFixed(1), xId + bw / 2, Math.max(pad.top + 8, yId - 8));

    if (fl > 0) {
      const yFl = yOf(fl);
      ctx.save(); ctx.strokeStyle = colFloor; ctx.lineWidth = 2; ctx.setLineDash([4, 3]);
      ctx.beginPath(); ctx.moveTo(xNom - 4, yFl); ctx.lineTo(xId + bw + 4, yFl); ctx.stroke();
      ctx.restore();
    }

    ctx.fillStyle = colFg; ctx.font = '12px system-ui, sans-serif'; ctx.textAlign = 'center';
    ctx.fillText(a.joints[i], cx, h - 10);
    barRects.push({
      x0: xNom - 6, x1: xId + bw + 6, joint: a.joints[i], nom, idv, fl,
      pct: nom > 1e-6 ? ((1 - idv / nom) * 100).toFixed(1) : '0.0',
    });
  }
}

function drawLinePlot(canvas, hCss, t, seriesList, shadeBand, opts) {
  const g = setupCanvas(canvas, hCss);
  if (!g) return;
  const { ctx, w, h } = g;
  const colGrid = cssVar('--border', '#e2e8f0');
  const colMuted = cssVar('--muted', '#475569');
  const pad = { l: 52, r: 14, t: 12, b: 24 };
  const pw = w - pad.l - pad.r, ph = h - pad.t - pad.b;

  const minSpan = (opts && opts.minSpan) || 1e-3;
  const centerZero = Boolean(opts && opts.centerZero);
  let yMin = Infinity, yMax = -Infinity;
  for (const s of seriesList) {
    for (const v of s.y) { if (v < yMin) yMin = v; if (v > yMax) yMax = v; }
  }
  if (!isFinite(yMin)) { yMin = -minSpan / 2; yMax = minSpan / 2; }
  if (shadeBand && shadeBand > 0) {
    yMin = Math.min(yMin, -shadeBand);
    yMax = Math.max(yMax, shadeBand);
  }
  if (centerZero) {
    const half = Math.max(Math.abs(yMin), Math.abs(yMax), minSpan / 2);
    yMin = -half; yMax = half;
  } else if (yMax - yMin < minSpan) {
    const mid = 0.5 * (yMin + yMax);
    yMin = mid - minSpan / 2; yMax = mid + minSpan / 2;
  }
  const span = Math.max(yMax - yMin, minSpan);
  yMin -= 0.08 * span; yMax += 0.08 * span;

  const t0 = t[0], t1 = t[t.length - 1] || 1;
  const xOf = ti => pad.l + ((ti - t0) / Math.max(t1 - t0, 1e-6)) * pw;
  const yOf = yi => pad.t + (1 - (yi - yMin) / (yMax - yMin)) * ph;

  ctx.strokeStyle = colGrid; ctx.lineWidth = 1;
  ctx.fillStyle = colMuted; ctx.font = '11px ui-monospace, monospace';
  for (let i = 0; i <= 4; i++) {
    const yv = yMin + (i / 4) * (yMax - yMin), yp = yOf(yv);
    ctx.beginPath(); ctx.moveTo(pad.l, yp); ctx.lineTo(w - pad.r, yp); ctx.stroke();
    ctx.textAlign = 'right'; ctx.textBaseline = 'middle';
    ctx.fillText(yv.toFixed(span < 5 ? 2 : 1), pad.l - 6, yp);
  }
  for (let i = 0; i <= 5; i++) {
    const tv = t0 + (i / 5) * (t1 - t0), xp = xOf(tv);
    ctx.beginPath(); ctx.moveTo(xp, pad.t); ctx.lineTo(xp, h - pad.b); ctx.stroke();
    ctx.textAlign = 'center'; ctx.textBaseline = 'top';
    ctx.fillText(tv.toFixed(1) + 's', xp, h - pad.b + 5);
  }
  if (shadeBand && shadeBand > 0) {
    const yt = Math.max(pad.t, yOf(shadeBand)), yb = Math.min(h - pad.b, yOf(-shadeBand));
    ctx.fillStyle = 'rgba(59, 130, 246, 0.14)';
    ctx.fillRect(pad.l, yt, pw, Math.max(1, yb - yt));
  }
  for (const s of seriesList) {
    ctx.save(); ctx.strokeStyle = s.color; ctx.lineWidth = s.width || 2;
    if (s.dash) ctx.setLineDash(s.dash);
    ctx.beginPath();
    for (let i = 0; i < t.length; i++) {
      const xp = xOf(t[i]), yp = yOf(s.y[i]);
      if (i === 0) ctx.moveTo(xp, yp); else ctx.lineTo(xp, yp);
    }
    ctx.stroke(); ctx.restore();
  }
  if (state.hoverIdx !== null && state.hoverIdx < t.length) {
    const xp = xOf(t[state.hoverIdx]);
    ctx.strokeStyle = colMuted; ctx.lineWidth = 1;
    ctx.beginPath(); ctx.moveTo(xp, pad.t); ctx.lineTo(xp, h - pad.b); ctx.stroke();
  }
}

function renderTraj() {
  const a = curArm();
  const trMap = a.trajectories || {};
  const tr = trMap[state.trajStage];
  if (!tr) return;

  const stEl = document.getElementById('traj-stage-tabs');
  stEl.innerHTML = '';
  for (const [k, v] of Object.entries(trMap)) {
    const b = document.createElement('button');
    b.className = 'btn btn-sm' + (k === state.trajStage ? ' active' : '');
    b.textContent = v.label || k;
    b.onclick = () => { state.trajStage = k; state.hoverIdx = null; renderTraj(); };
    stEl.appendChild(b);
  }
  const jEl = document.getElementById('traj-joint-tabs');
  jEl.innerHTML = '';
  a.joints.forEach((jn, idx) => {
    const b = document.createElement('button');
    b.className = 'btn btn-sm' + (idx === state.trajJoint ? ' active' : '');
    b.textContent = jn;
    b.onclick = () => { state.trajJoint = idx; renderTraj(); };
    jEl.appendChild(b);
  });

  const hasTau = Boolean(tr.tau_real);
  document.getElementById('btn-mode-tau').classList.toggle('hidden', !hasTau);
  if (!hasTau && state.trajMode === 'tau') state.trajMode = 'pos';
  document.querySelectorAll('#traj-mode-bar .btn').forEach(b => {
    b.classList.toggle('active', b.dataset.mode === state.trajMode);
  });

  const j = state.trajJoint, t = tr.t;
  const colReal = cssVar('--real', '#0f172a'), colCmd = cssVar('--cmd', '#64748b');
  const colNom = cssVar('--warning', '#b45309'), colId = cssVar('--success', '#15803d');
  const mainS = [], errS = [];

  if (state.trajMode === 'pos') {
    if (tr.q_cmd && state.show.cmd) mainS.push({ y: tr.q_cmd[j].map(v => v * RAD2DEG), color: colCmd, width: 1.4, dash: [5, 4] });
    if (state.show.nom) mainS.push({ y: tr.q_nom[j].map(v => v * RAD2DEG), color: colNom, width: 1.7 });
    if (state.show.real) mainS.push({ y: tr.q_real[j].map(v => v * RAD2DEG), color: colReal, width: 2.5 });
    if (state.show.id) mainS.push({ y: tr.q_id[j].map(v => v * RAD2DEG), color: colId, width: 2.1 });

    if (state.show.nom) errS.push({ y: tr.q_nom[j].map((v, i) => (v - tr.q_real[j][i]) * 1000), color: colNom, width: 1.5 });
    if (state.show.id) errS.push({ y: tr.q_id[j].map((v, i) => (v - tr.q_real[j][i]) * 1000), color: colId, width: 2.1 });
    document.getElementById('traj-title').textContent = `${a.joints[j]} Position (deg) — ${tr.label || state.trajStage}`;
    document.getElementById('traj-err-label').textContent = `Sim − Real Position Residual (mrad; shaded band = ±${(a.floor[j] || 0).toFixed(2)} mrad repeatability floor)`;
    drawLinePlot(document.getElementById('traj-main'), 270, t, mainS, null, { minSpan: 5.0 });
    drawLinePlot(document.getElementById('traj-err'), 135, t, errS, a.floor[j] || 0, { minSpan: 10.0, centerZero: true });
  } else {
    if (state.show.nom) mainS.push({ y: tr.tau_nom[j], color: colNom, width: 1.7 });
    if (state.show.real) mainS.push({ y: tr.tau_real[j], color: colReal, width: 2.5 });
    if (state.show.id) mainS.push({ y: tr.tau_id[j], color: colId, width: 2.1 });
    if (state.show.nom) errS.push({ y: tr.tau_nom[j].map((v, i) => v - tr.tau_real[j][i]), color: colNom, width: 1.5 });
    if (state.show.id) errS.push({ y: tr.tau_id[j].map((v, i) => v - tr.tau_real[j][i]), color: colId, width: 2.1 });
    document.getElementById('traj-title').textContent = `${a.joints[j]} Torque (Nm) — ${tr.label || state.trajStage}`;
    document.getElementById('traj-err-label').textContent = `Sim − Real Torque Residual (Nm)`;
    drawLinePlot(document.getElementById('traj-main'), 270, t, mainS, null, { minSpan: 1.0 });
    drawLinePlot(document.getElementById('traj-err'), 135, t, errS, null, { minSpan: 1.0, centerZero: true });
  }

  const leg = document.getElementById('traj-legend');
  const realTauLabel = a.torque_source === 'motor_current_estimate'
    ? 'Real Torque (current est.)'
    : 'Real Torque';
  const items = state.trajMode === 'pos'
    ? [['real', 'Real Robot', colReal, false], ['id', 'Identified Sim', colId, false], ['nom', 'Nominal Sim', colNom, false], ...(tr.q_cmd ? [['cmd', 'Command', colCmd, true]] : [])]
    : [['real', realTauLabel, colReal, false], ['id', 'Identified Sim', colId, false], ['nom', 'Nominal Sim', colNom, false]];
  leg.innerHTML = `<div class="leg-group">${items.map(([k, lbl, col, dash]) =>
    `<span class="leg-item ${state.show[k] ? '' : 'off'}" data-k="${esc(k)}"><span class="sw-line" style="color:${esc(col)};${dash ? 'border-top-style:dashed;' : ''}"></span>${esc(lbl)}</span>`
  ).join('')}</div><span class="muted">Click legend to toggle curves</span>`;
  leg.querySelectorAll('.leg-item').forEach(el => {
    el.onclick = () => { state.show[el.dataset.k] = !state.show[el.dataset.k]; renderTraj(); };
  });

  if (state.hoverIdx !== null && state.hoverIdx < t.length) {
    const i = state.hoverIdx;
    if (state.trajMode === 'pos') {
      const r = tr.q_real[j][i], nm = tr.q_nom[j][i], idv = tr.q_id[j][i];
      document.getElementById('traj-readout').textContent =
        `t=${t[i].toFixed(2)}s | Real=${(r*RAD2DEG).toFixed(2)}° | Nom err=${((nm-r)*1000).toFixed(2)} mrad | Identified err=${((idv-r)*1000).toFixed(2)} mrad`;
    } else {
      const r = tr.tau_real[j][i], nm = tr.tau_nom[j][i], idv = tr.tau_id[j][i];
      document.getElementById('traj-readout').textContent =
        `t=${t[i].toFixed(2)}s | Real=${r.toFixed(3)} Nm | Nom=${nm.toFixed(3)} Nm | Identified=${idv.toFixed(3)} Nm (err ${(idv-r).toFixed(3)} Nm)`;
    }
  }
}

function fmtCell(p, prec) {
  if (!p) return '—';
  const v = p.val.toFixed(prec);
  const star = p.flag === 'at bound' ? '*' : '';
  if (p.frozen) return `${v} <span class="muted">(fixed)</span>`;
  const ci = p.ci !== null ? ` &plusmn; ${p.ci.toPrecision(2)}` : '';
  return `${v}${star}${ci}`;
}

function renderParams() {
  const a = curArm();
  document.getElementById('params-title').textContent = `Identified Parameters (${a.robot} · ${a.label})`;
  const pl = document.getElementById('param-links');
  renderLinks(pl, a.links, { suffix: '', sep: '' });

  const hasKv = a.params.some(r => r.kv !== null);
  let html = `<thead><tr><th>Joint</th><th>armature</th><th>frictionloss (Nm)</th><th>damping</th><th>kp (Nm/rad)</th>${hasKv ? '<th>kv</th>' : ''}<th>Val RMSE (mrad)</th><th>Floor</th></tr></thead><tbody>`;
  for (const r of a.params) {
    const valStr = r.val_id !== null
      ? `<span style="color:${r.val_id <= 5 ? 'var(--success)' : 'var(--fg)'}">${esc(r.val_id.toFixed(2))}</span> <span class="muted">(was ${esc(r.val_nom.toFixed(1))})</span>`
      : '—';
    html += `<tr>
      <td><b>${esc(r.joint)}</b></td>
      <td>${fmtCell(r.armature, 4)}</td>
      <td>${fmtCell(r.frictionloss, 3)}</td>
      <td>${fmtCell(r.damping, 2)}</td>
      <td>${fmtCell(r.kp, 1)}</td>
      ${hasKv ? `<td>${fmtCell(r.kv, 2)}</td>` : ''}
      <td>${valStr}</td>
      <td>${r.floor !== null ? esc(r.floor.toFixed(2)) : '—'}</td>
    </tr>`;
  }
  document.getElementById('param-table').innerHTML = html + '</tbody>';

  const cc = document.getElementById('corr-card');
  if (a.correlations && a.correlations.length) {
    cc.classList.remove('hidden');
    document.getElementById('corr-table').innerHTML =
      '<thead><tr><th>Parameter A</th><th>Parameter B</th><th>Correlation r</th></tr></thead><tbody>' +
      a.correlations.map(([x, y, r]) => `<tr><td>${esc(x)}</td><td>${esc(y)}</td><td>${esc(r.toFixed(3))}</td></tr>`).join('') + '</tbody>';
  } else {
    cc.classList.add('hidden');
  }

  const nec = document.getElementById('not-est-card');
  if (a.not_estimated && a.not_estimated.length) {
    nec.classList.remove('hidden');
    renderTextList(document.getElementById('not-est-list'), a.not_estimated);
  } else {
    nec.classList.add('hidden');
  }
}

function renderMeta() {
  const a = curArm();
  const rec = a.recording || {};
  const isCurrentEst = a.torque_source === 'motor_current_estimate';
  const tauResStr = a.torque_residual_active
    ? (isCurrentEst
        ? 'Active (mjSENS_ACTUATORFRC vs motor-current tau_j — estimated, not a torque sensor)'
        : (a.torque_source === 'link_torque_sensor'
            ? 'Active (mjSENS_ACTUATORFRC vs link-side torque sensor tau_j)'
            : 'Active (mjSENS_ACTUATORFRC vs tau_j)'))
    : 'Position-only';
  const rows = [
    ['Robot / Arm', `${a.robot} / ${a.label}`],
    ['Optimizer', a.optimizer || 'scipy_parallel_fd'],
    ['Gravity Compensation', a.gravcomp ? 'Enabled (per-body gravcomp fitted)' : 'Disabled (gravity-loaded link masses fitted)'],
    ['Torque Source', fmtTorqueSource(a.torque_source)],
    ['Torque Residuals', tauResStr],
    ['Recording', rec.samples ? `${rec.duration_s} s @ ${rec.hz} Hz (${rec.samples} samples, ${rec.segments} segments, aborted=${rec.aborted})` : '—'],
    ['Adaptive Skips', (rec.adaptive_skips && rec.adaptive_skips.length) ? rec.adaptive_skips.join(', ') : 'None'],
  ];
  const sag = a.gravity_sag || {};
  if (sag.rms_sag_mrad && sag.rms_sag_mrad.length === a.joints.length) {
    rows.push([
      'Static Gravity Sag',
      `mean RMS ${sag.mean_rms_sag_mrad.toFixed(2)} mrad, max ${sag.overall_max_sag_mrad.toFixed(2)} mrad (mean hysteresis ${sag.mean_hysteresis_overall_mrad.toFixed(2)} mrad across ${sag.n_pose_pairs} hold pairs)`
    ]);
  }
  document.getElementById('meta-table').innerHTML = rows.map(([k, v]) => `<tr><th style="width:220px;">${esc(k)}</th><td>${esc(v)}</td></tr>`).join('');

  const sc = document.getElementById('sag-card');
  if (sag.rms_sag_mrad && sag.rms_sag_mrad.length === a.joints.length) {
    sc.classList.remove('hidden');
    const hasTau = sag.max_static_tau_nm && sag.max_static_tau_nm.length === a.joints.length;
    const hasRes = sag.implied_residual_tau_nm && sag.implied_residual_tau_nm.some(x => x !== null);
    let sh = `<thead><tr><th>Joint</th><th>RMS Sag (mrad)</th><th>Max |Sag| (mrad)</th><th>Position Hysteresis (mrad)</th>${hasTau ? '<th>Max Static Torque (Nm)</th>' : ''}${hasRes ? '<th>Implied Residual Gravity (Nm)</th>' : ''}</tr></thead><tbody>`;
    for (let i = 0; i < a.joints.length; i++) {
      sh += `<tr>
        <td><b>${esc(a.joints[i])}</b></td>
        <td>${esc(sag.rms_sag_mrad[i].toFixed(2))}</td>
        <td>${esc(sag.max_abs_sag_mrad[i].toFixed(2))}</td>
        <td>${esc(sag.mean_hysteresis_mrad[i].toFixed(2))}</td>
        ${hasTau ? `<td>${esc(sag.max_static_tau_nm[i].toFixed(3))}</td>` : ''}
        ${hasRes ? `<td>${sag.implied_residual_tau_nm[i] !== null ? esc(sag.implied_residual_tau_nm[i].toFixed(3)) : '—'}</td>` : ''}
      </tr>`;
    }
    document.getElementById('sag-table').innerHTML = sh + '</tbody>';
  } else {
    sc.classList.add('hidden');
  }

  const notes = [...(REPORT.notes || []), ...(a.notes || [])];
  if (a.torque_residual_active && isCurrentEst) {
    notes.push('Torque telemetry (tau_j) is estimated from motor phase current rather than a joint torque sensor; scale/offset mismatch against mjSENS_ACTUATORFRC is expected.');
  }
  const nc = document.getElementById('notes-card');
  if (notes.length) {
    nc.classList.remove('hidden');
    renderTextList(document.getElementById('notes-list'), notes);
  } else {
    nc.classList.add('hidden');
  }
}

// Event wiring
document.querySelectorAll('.tabs .btn').forEach(b => {
  b.onclick = () => {
    state.tab = b.dataset.tab;
    document.querySelectorAll('.tabs .btn').forEach(x => x.classList.toggle('active', x === b));
    for (const id of ['bars', 'traj', 'params', 'meta']) {
      document.getElementById('tab-' + id).classList.toggle('hidden', id !== state.tab);
    }
    if (state.tab === 'bars') drawBars();
    if (state.tab === 'traj') renderTraj();
  };
});
document.getElementById('btn-lin').onclick = () => { state.useLog = false; renderBarStageTabs(); drawBars(); };
document.getElementById('btn-log').onclick = () => { state.useLog = true; renderBarStageTabs(); drawBars(); };
document.querySelectorAll('#traj-mode-bar .btn').forEach(b => {
  b.onclick = () => { state.trajMode = b.dataset.mode; renderTraj(); };
});

const barC = document.getElementById('bar-canvas');
const barTip = document.getElementById('bar-tip');
barC.addEventListener('mousemove', e => {
  const rect = barC.getBoundingClientRect();
  const mx = e.clientX - rect.left;
  const hit = barRects.find(r => mx >= r.x0 && mx <= r.x1);
  if (!hit) { barTip.classList.add('hidden'); return; }
  barTip.innerHTML = `<div style="font-weight:600;margin-bottom:2px;">${esc(hit.joint)}</div>` +
    `<div>Before: <span style="color:var(--error)">${esc(hit.nom.toFixed(2))} mrad</span></div>` +
    `<div>After:  <span style="color:var(--success)">${esc(hit.idv.toFixed(2))} mrad</span> (-${esc(hit.pct)}%)</div>` +
    `<div>Floor:  <span style="color:var(--warning)">${esc(hit.fl.toFixed(2))} mrad</span></div>`;
  barTip.classList.remove('hidden');
  barTip.style.left = `${Math.min(rect.width - 190, Math.max(8, mx + 12))}px`;
  barTip.style.top = '14px';
});
barC.addEventListener('mouseleave', () => barTip.classList.add('hidden'));

for (const id of ['traj-main', 'traj-err']) {
  const c = document.getElementById(id);
  c.addEventListener('mousemove', e => {
    const tr = (curArm().trajectories || {})[state.trajStage];
    if (!tr) return;
    const rect = c.getBoundingClientRect();
    const frac = Math.max(0, Math.min(1, (e.clientX - rect.left - 52) / Math.max(rect.width - 66, 1)));
    state.hoverIdx = Math.round(frac * (tr.t.length - 1));
    renderTraj();
  });
  c.addEventListener('mouseleave', () => { state.hoverIdx = null; renderTraj(); });
}
window.addEventListener('resize', () => {
  if (state.tab === 'bars') drawBars();
  if (state.tab === 'traj') renderTraj();
});

function render() {
  renderBadges();
  renderArmBar();
  renderKPIs();
  renderBarStageTabs();
  drawBars();
  renderTraj();
  renderParams();
  renderMeta();
}
syncDefaults();
render();
</script>
</body>
</html>
"""


def _resolve_camera_image(camera_image: str | None) -> str:
  """Inlines existing local image files as data URIs for portable HTML."""
  if not camera_image:
    return ""
  s = str(camera_image).strip()
  if s.startswith(("data:", "http://", "https://")):
    return s
  p = Path(s)
  if p.is_file():
    mime, _ = mimetypes.guess_type(p.name)
    mime = mime or "image/jpeg"
    b64 = base64.b64encode(p.read_bytes()).decode("ascii")
    return f"data:{mime};base64,{b64}"
  return s


def write_ux_report(
    arms: Sequence[Mapping[str, Any]],
    output_path: str | Path,
    *,
    title: str = "SysID Report: Real Hardware vs. MuJoCo Sim",
    subtitle: str = "Live SysID excitation, telemetry recording, and mujoco.sysid identification.",
    badges: Sequence[Mapping[str, str]] = (),
    camera_image: str | None = None,
    camera_caption: str = "",
    notes: Sequence[str] = (),
) -> Path:
  """Writes a self-contained interactive `ux_report.html` to `output_path`."""
  if not arms:
    raise ValueError("write_ux_report requires at least one arm payload.")
  badge_list = list(badges)
  if not badge_list:
    badge_list = [
        {"text": datetime.now(timezone.utc).strftime("%Y-%m-%d"), "tone": ""},
    ]
  payload = {
      "arms": list(arms),
      "badges": badge_list,
      "camera_image": _resolve_camera_image(camera_image),
      "camera_caption": camera_caption,
      "notes": list(notes),
  }
  # Escape '</' to avoid closing the <script> block in embedded JSON.
  safe_json = json.dumps(payload, separators=(",", ":")).replace("</", "<\\/")
  doc = (
      _HTML_TEMPLATE.replace("__TITLE__", html_lib.escape(title))
      .replace("__SUBTITLE__", html_lib.escape(subtitle))
      .replace("__REPORT_JSON__", safe_json)
  )
  out = Path(output_path)
  out.parent.mkdir(parents=True, exist_ok=True)
  out.write_text(doc, encoding="utf-8")
  return out


def _parse_kv_pairs(spec: str) -> list[tuple[str, Path]]:
  pairs: list[tuple[str, Path]] = []
  for item in spec.split(","):
    item = item.strip()
    if not item:
      continue
    if "=" in item:
      k, v = item.split("=", 1)
      pairs.append((k.strip(), Path(v.strip())))
    else:
      p = Path(item)
      pairs.append((p.name, p))
  return pairs


def build_arg_parser() -> argparse.ArgumentParser:
  parser = argparse.ArgumentParser(
      description="Generate an interactive SysID UX & Real-vs-Sim HTML report."
  )
  parser.add_argument(
      "--fit_dirs",
      required=True,
      help=(
          "Comma-separated [label=]path entries to directories containing"
          " identified_params.json (e.g. left=/tmp/fit_l,right=/tmp/fit_r)."
      ),
  )
  parser.add_argument(
      "--telemetry_dirs",
      default="",
      help=(
          "Optional comma-separated [label=]path entries to telemetry dirs"
          " containing <arm>_telemetry.npz and segments.json."
      ),
  )
  parser.add_argument(
      "--mjcf",
      default=None,
      help=(
          "Optional nominal MJCF XML path for open-loop Real-vs-Sim trajectory"
          " overlays when --telemetry_dirs is supplied."
      ),
  )
  parser.add_argument(
      "--output",
      required=True,
      help=(
          "Output HTML path (e.g. /path/to/sysid_report.html; reserve"
          " ux_report.html for end-to-end session UX reports)."
      ),
  )
  parser.add_argument("--title", default=None, help="Report title.")
  parser.add_argument("--subtitle", default=None, help="Report subtitle.")
  parser.add_argument(
      "--camera_image",
      default=None,
      help="Optional relative image path for Step 1 workspace camera photo.",
  )
  parser.add_argument(
      "--camera_caption",
      default="",
      help="Optional caption for the workspace camera image.",
  )
  return parser


def _read_recording_info(telemetry_dir: Path, arm: str) -> dict[str, Any]:
  """Reads basic recording summary from `<arm>_telemetry.npz` without MuJoCo."""
  npz_path = telemetry_dir / f"{arm}_telemetry.npz"
  seg_path = telemetry_dir / "segments.json"
  if not npz_path.is_file():
    return {}
  tel = np.load(npz_path, allow_pickle=False)
  t_all = np.asarray(tel["t"], dtype=np.float64)
  dt_med = float(np.median(np.diff(t_all))) if t_all.size > 1 else 0.01
  meta = (
      json.loads(str(tel["metadata_json"].item()))
      if "metadata_json" in tel
      else {}
  )
  n_segs = 0
  if seg_path.is_file():
    segs_raw = json.loads(seg_path.read_text(encoding="utf-8"))
    if isinstance(segs_raw, dict):
      if isinstance(segs_raw.get("arms"), dict) and arm in segs_raw["arms"]:
        n_segs = len(segs_raw["arms"][arm])
      elif isinstance(segs_raw.get("segments"), list):
        n_segs = len(segs_raw["segments"])
    elif isinstance(segs_raw, list):
      n_segs = len(segs_raw)
  return {
      "duration_s": (
          round(float(t_all[-1] - t_all[0]), 2) if t_all.size else 0.0
      ),
      "hz": round(1.0 / max(dt_med, 1e-6), 1),
      "samples": int(t_all.size),
      "segments": n_segs,
      "aborted": bool(tel["aborted"].item()) if "aborted" in tel else False,
      "adaptive_skips": list(meta.get("adaptive_skips") or []),
  }


def main(argv: Sequence[str] | None = None) -> int:
  args = build_arg_parser().parse_args(argv)
  fit_entries = _parse_kv_pairs(args.fit_dirs)
  tel_entries = _parse_kv_pairs(args.telemetry_dirs)
  tel_map = dict(tel_entries)

  arm_payloads: list[dict[str, Any]] = []
  for idx, (label, fit_dir) in enumerate(fit_entries):
    summary = json.loads(
        (fit_dir / "identified_params.json").read_text(encoding="utf-8")
    )
    trajs: dict[str, dict[str, Any]] = {}
    rec_info: dict[str, Any] = {}
    grav_sag: dict[str, Any] = dict(summary.get("gravity_sag") or {})
    arm_name = str(summary.get("arm", label))
    tel_dir = tel_map.get(label) or tel_map.get(arm_name)
    if tel_dir is None and tel_entries:
      if len(tel_entries) == 1:
        tel_dir = tel_entries[0][1]
      elif len(tel_entries) == len(fit_entries):
        tel_dir = tel_entries[idx][1]
    if tel_dir is not None:
      rec_info = _read_recording_info(tel_dir, arm_name)
      computed_sag = compute_gravity_sag(tel_dir, arm_name, summary)
      if computed_sag:
        grav_sag = computed_sag
      mjcf_for_arm = Path(args.mjcf) if args.mjcf else None
      auto_resolved = False
      if mjcf_for_arm is None and summary.get("robot"):
        try:
          import drivers  # pylint: disable=g-import-not-at-top
          import specs  # pylint: disable=g-import-not-at-top

          if summary["robot"] in specs.BUILTIN_BUILDERS:
            rel = specs.get_builtin_spec(summary["robot"]).menagerie_rel_xml
            mjcf_for_arm = drivers.resolve_menagerie_path(rel)
            auto_resolved = mjcf_for_arm is not None
        except Exception:  # pylint: disable=broad-exception-caught
          mjcf_for_arm = None
      if mjcf_for_arm is not None and mjcf_for_arm.is_file():
        try:
          trajs, rollout_rec_info = _rollout_trajectories_with_mujoco(
              summary, tel_dir, mjcf_for_arm
          )
          if rollout_rec_info:
            rec_info = rollout_rec_info
        except ImportError:
          if not auto_resolved:
            raise
    arm_payloads.append(
        build_arm_payload(
            summary,
            label=label,
            recording_info=rec_info,
            trajectories=trajs,
            gravity_sag=grav_sag,
        )
    )

  robot = arm_payloads[0]["robot"]
  title = args.title or f"SysID Report: {robot}"
  subtitle = (
      args.subtitle
      or f"Real hardware vs. MuJoCo SysID parameter identification on {robot}."
  )
  out = write_ux_report(
      arm_payloads,
      args.output,
      title=title,
      subtitle=subtitle,
      camera_image=args.camera_image,
      camera_caption=args.camera_caption,
  )
  print(f"Saved interactive SysID report to {out}")
  return 0


if __name__ == "__main__":
  raise SystemExit(main())
