# Copyright 2026 DeepMind Technologies Limited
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
"""Pure-MuJoCo core for Task Studio predicate evaluation, IK, and thumbnails.

Supports both compact `task_spec.json` schemas and extended variant-wrapped
`task_export_variants.json` schemas without requiring any UI backend.
"""

from __future__ import annotations

import base64
from collections.abc import Mapping, Sequence
import copy
import dataclasses
import io
import json
import math
import os
import pathlib
import time
from typing import Any
import zlib

import mujoco
import numpy as np

DEFAULT_SPEC_FILENAMES = ('task_spec.json', 'task_export_variants.json')

# Default joint names recognized when applying compact arm dictionaries.
_ARM_JOINT_PATTERNS = (
    '{arm}_joint{idx}',
    'scene/{arm}/joint{idx}',
    'joint_{arm}_{idx}',
    '{arm}/joint{idx}',
    '{arm}_j{idx}',
)

# Standard robot camera names checked for the 2x2 thumbnail collage.
_HEAD_CAMERA_CANDIDATES = (
    'left_eye_camera',
    'scene/head_camera_left',
    'head_camera_left',
    'overhead',
    'top_camera',
)
_LEFT_WRIST_CAMERA_CANDIDATES = (
    'scene/left/wrist_camera/wrist_camera_left',
    'left_wrist_camera',
    'left_wrist',
    'wrist_left',
)
_RIGHT_WRIST_CAMERA_CANDIDATES = (
    'scene/right/wrist_camera/wrist_camera_right',
    'right_wrist_camera',
    'right_wrist',
    'wrist_right',
)

_UNIT_CUBE_SIGNS = np.array(
    [
        [-1, -1, -1],
        [-1, -1, 1],
        [-1, 1, -1],
        [-1, 1, 1],
        [1, -1, -1],
        [1, -1, 1],
        [1, 1, -1],
        [1, 1, 1],
    ],
    dtype=np.float64,
)


@dataclasses.dataclass(frozen=True)
class Box3D:
  """Axis-aligned 3D bounds `[low, high]` in meters."""

  low: np.ndarray
  high: np.ndarray

  @property
  def center(self) -> np.ndarray:
    return 0.5 * (self.low + self.high)

  @property
  def half_extents(self) -> np.ndarray:
    return 0.5 * (self.high - self.low)

  def contains(self, point: np.ndarray) -> bool:
    return bool(np.all((point >= self.low) & (point <= self.high)))

  def distance(self, point: np.ndarray) -> float:
    outside = np.maximum(0.0, np.maximum(self.low - point, point - self.high))
    return float(np.linalg.norm(outside))


# ---------------------------------------------------------------------------
# Spec discovery and schema normalization
# ---------------------------------------------------------------------------


def _is_seq(value: Any) -> bool:
  return isinstance(value, Sequence) and not isinstance(value, (str, bytes))


def _as_vec3(value: Any) -> np.ndarray | None:
  if _is_seq(value) and len(value) >= 3:
    return np.array(
        [float(value[0]), float(value[1]), float(value[2])], dtype=np.float64
    )
  return None


def find_task_spec(
    model_path: str = '',
    workspace_dir: str = '',
    env_override: str = '',
) -> pathlib.Path | None:
  """Discovers a task spec JSON next to `model_path` or in `workspace_dir`."""
  explicit = (env_override or os.environ.get('TASK_STUDIO_SPEC', '')).strip()
  if explicit:
    cand = pathlib.Path(explicit).expanduser().resolve()
    if cand.is_file():
      return cand

  search_dirs: list[pathlib.Path] = []
  model_stem = ''
  if model_path:
    model_file = pathlib.Path(model_path).expanduser()
    if model_file.suffix:
      model_stem = model_file.stem
    parent = model_file.parent if model_file.suffix else model_file
    if parent.is_dir():
      search_dirs.append(parent.resolve())

  ws_raw = (
      workspace_dir or os.environ.get('MUJOCO_STUDIO_WORKSPACE_DIR', '')
  ).strip()
  if ws_raw:
    ws_path = pathlib.Path(ws_raw).expanduser()
    if ws_path.is_dir():
      resolved = ws_path.resolve()
      if resolved not in search_dirs:
        search_dirs.append(resolved)

  cwd = pathlib.Path.cwd().resolve()
  if cwd not in search_dirs:
    search_dirs.append(cwd)

  for directory in search_dirs:
    if model_stem:
      stem_cand = directory / f'{model_stem}.task_spec.json'
      if stem_cand.is_file():
        return stem_cand
    for fname in DEFAULT_SPEC_FILENAMES:
      cand = directory / fname
      if cand.is_file():
        return cand
  return None


def _parse_box(raw_box: Any, center: np.ndarray | None = None) -> Box3D | None:
  """Parses `[dx, dy, dz]` half-widths or `{x, y, z}` intervals into `Box3D`."""
  if raw_box is None:
    return None
  if isinstance(raw_box, Mapping):
    lows: list[float] = []
    highs: list[float] = []
    for axis_idx, axis in enumerate(('x', 'y', 'z')):
      vals = raw_box.get(axis)
      if _is_seq(vals) and len(vals) >= 2:
        lo, hi = float(vals[0]), float(vals[1])
        lows.append(min(lo, hi))
        highs.append(max(lo, hi))
      elif center is not None:
        coord = float(center[axis_idx])
        lows.append(coord)
        highs.append(coord)
      else:
        return None
    return Box3D(
        low=np.array(lows, dtype=np.float64),
        high=np.array(highs, dtype=np.float64),
    )
  half_vec = _as_vec3(raw_box)
  if half_vec is not None:
    center_xyz = np.zeros(3, dtype=np.float64) if center is None else center
    half_abs = np.abs(half_vec)
    return Box3D(low=center_xyz - half_abs, high=center_xyz + half_abs)
  return None


def _normalize_quat(raw_quat: Any) -> np.ndarray:
  """Returns a unit `[w, x, y, z]` quaternion."""
  if _is_seq(raw_quat) and len(raw_quat) == 4:
    arr = np.array([float(val) for val in raw_quat], dtype=np.float64)
    norm = float(np.linalg.norm(arr))
    if norm > 1e-9:
      return arr / norm
  return np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float64)


def normalize_predicate(
    raw_pred: Mapping[str, Any], index: int = 0
) -> dict[str, Any]:
  """Normalizes compact or extended predicate dicts into a uniform structure."""
  pred_id = str(raw_pred.get('id') or raw_pred.get('name') or f'pred_{index}')
  description = str(raw_pred.get('description') or pred_id)
  raw_type = str(raw_pred.get('type') or raw_pred.get('kind') or '').strip()
  raw_type_lower = raw_type.lower()

  target_joint_map = raw_pred.get('target_joint_qpos')
  has_joint = bool(
      raw_pred.get('joint')
      or raw_pred.get('joint_name')
      or isinstance(target_joint_map, Mapping)
  )
  if raw_type_lower == 'joint_range' or (
      not raw_type_lower and has_joint and raw_pred.get('tolerance_m') is None
  ):
    joint_name = str(raw_pred.get('joint') or raw_pred.get('joint_name') or '')
    if (
        not joint_name
        and isinstance(target_joint_map, Mapping)
        and target_joint_map
    ):
      joint_name = str(next(iter(target_joint_map)))
    target_val = None
    if (
        isinstance(target_joint_map, Mapping)
        and joint_name in target_joint_map
    ):
      target_val = float(target_joint_map[joint_name])
    min_raw = raw_pred.get('min_val')
    max_raw = raw_pred.get('max_val')
    if min_raw is None and max_raw is None and target_val is not None:
      tol_j = abs(float(raw_pred.get('tolerance', 0.015)))
      min_raw, max_raw = target_val - tol_j, target_val + tol_j
    min_val = float(min_raw) if min_raw is not None else -1e9
    max_val = float(max_raw) if max_raw is not None else 1e9
    if min_val > max_val:
      min_val, max_val = max_val, min_val
    return {
        'id': pred_id,
        'description': description,
        'type': 'joint_range',
        'joint': joint_name,
        'min_val': min_val,
        'max_val': max_val,
        'target_val': (
            0.5 * (min_val + max_val) if target_val is None else target_val
        ),
    }

  body_name = str(raw_pred.get('body') or '')
  raw_refs = raw_pred.get('reference_bodies')
  if _is_seq(raw_refs):
    parsed_refs = tuple(str(r) for r in raw_refs if str(r))
  else:
    parsed_refs = ()
  if parsed_refs:
    ref_bodies = parsed_refs
    ref_name = parsed_refs[0]
  else:
    ref_name = str(raw_pred.get('reference_body') or 'world')
    ref_bodies = (ref_name,)
  if raw_type_lower in ('detector_extra', 'detector_milestone'):
    return {
        'id': pred_id,
        'description': description,
        'type': raw_type_lower,
        'body': body_name,
        'reference_body': ref_name,
        'reference_bodies': ref_bodies,
    }

  # Relative 3D pose predicate.
  raw_target = raw_pred.get('target_rel_pos_m')
  if raw_target is None:
    raw_target = raw_pred.get('target_rel_pos')
  raw_tol = raw_pred.get('tolerance_m')

  target_pos = _as_vec3(raw_target)
  if target_pos is None:
    tol_only = _parse_box(raw_tol) if isinstance(raw_tol, Mapping) else None
    target_pos = (
        tol_only.center
        if tol_only is not None
        else np.zeros(3, dtype=np.float64)
    )
  tol_box = _parse_box(raw_tol, center=target_pos) or _parse_box(
      (0.05, 0.05, 0.05), center=target_pos
  )
  assert tol_box is not None
  target_quat = _normalize_quat(raw_pred.get('target_rel_quat'))

  allow_any = bool(raw_pred.get('allow_any_orientation', False))
  req_upright = raw_pred.get('require_upright')
  if allow_any or (isinstance(req_upright, bool) and not req_upright):
    min_axis_cos = None
  elif raw_pred.get('min_axis_cos') is not None:
    min_axis_cos = float(raw_pred['min_axis_cos'])
  elif raw_pred.get('require_upright'):
    min_axis_cos = 0.9
  else:
    min_axis_cos = None

  top_offset = _as_vec3(raw_pred.get('top_offset_m'))
  top_tol_box = None
  if top_offset is not None:
    top_center = target_pos + quat_to_mat(target_quat) @ top_offset
    top_tol_box = _parse_box(raw_pred.get('top_tolerance_m'), center=top_center)

  max_yaw = raw_pred.get('max_yaw_err_deg')
  max_speed = raw_pred.get('max_speed_mps')
  return {
      'id': pred_id,
      'description': description,
      'type': 'relative_pose',
      'body': body_name,
      'reference_body': ref_name,
      'reference_bodies': ref_bodies,
      'target_rel_pos': target_pos,
      'tolerance_box': tol_box,
      'target_rel_quat': target_quat,
      'body_center_local': _as_vec3(raw_pred.get('body_center_local')),
      'allow_any_orientation': allow_any,
      'min_axis_cos': min_axis_cos,
      'max_yaw_err_deg': float(max_yaw) if max_yaw is not None else None,
      'yaw_symmetry_deg': float(raw_pred.get('yaw_symmetry_deg') or 0.0),
      'top_offset_m': top_offset,
      'top_tolerance_box': top_tol_box,
      'exclude_body': str(raw_pred.get('exclude_body') or ''),
      'exclude_box': _parse_box(raw_pred.get('exclude_box_m')),
      'max_speed_mps': float(max_speed) if max_speed is not None else None,
      'forbid_reference_penetration': bool(
          raw_pred.get('forbid_reference_penetration', False)
      ),
      'max_penetration_m': float(raw_pred.get('max_penetration_m', 0.002)),
  }


def normalize_task_spec(
    raw: Mapping[str, Any], variant_id: str = ''
) -> dict[str, Any]:
  """Normalizes either flat or variant-wrapped JSON dicts."""
  variants = raw.get('variants')
  variant: Mapping[str, Any] = raw
  selected_variant_id = str(raw.get('variant_id') or '')

  if isinstance(variants, list) and variants:
    chosen = None
    if variant_id:
      for item in variants:
        if (
            isinstance(item, Mapping)
            and str(item.get('variant_id') or '') == variant_id
        ):
          chosen = item
          break
    if chosen is None:
      chosen = variants[0] if isinstance(variants[0], Mapping) else raw
    variant = chosen
    selected_variant_id = str(variant.get('variant_id') or variant_id or '')

  raw_preds = variant.get('goal_predicates')
  if raw_preds is None:
    raw_preds = variant.get('predicates')
  if raw_preds is None:
    raw_preds = raw.get('goal_predicates') or raw.get('predicates') or []

  predicates = [
      normalize_predicate(item, idx)
      for idx, item in enumerate(raw_preds)
      if isinstance(item, Mapping)
  ]
  goal_state_poses = dict(
      variant.get('goal_state_poses') or raw.get('goal_state_poses') or {}
  )
  goal_state_joints = dict(
      variant.get('goal_state_joints') or raw.get('goal_state_joints') or {}
  )
  goal_state_qpos = variant.get('goal_state_qpos')
  if goal_state_qpos is None:
    goal_state_qpos = raw.get('goal_state_qpos')
  keyframes = copy.deepcopy(
      list(variant.get('keyframes') or raw.get('keyframes') or [])
  )
  raw_cam = variant.get('camera_view')
  if raw_cam is None:
    raw_cam = raw.get('camera_view')
  camera_view = None
  if isinstance(raw_cam, Mapping):
    cam_pos = _as_vec3(raw_cam.get('pos'))
    cam_target = _as_vec3(raw_cam.get('target'))
    if (
        cam_pos is not None
        and cam_target is not None
        and float(np.linalg.norm(cam_target - cam_pos)) > 1e-6
    ):
      camera_view = {'pos': cam_pos, 'target': cam_target}

  return {
      'task': str(raw.get('task') or selected_variant_id or 'task'),
      'variant_id': selected_variant_id,
      'instruction': str(
          variant.get('instruction') or raw.get('instruction') or ''
      ),
      'camera_view': camera_view,
      'predicates': predicates,
      'goal_state_poses': goal_state_poses,
      'goal_state_joints': goal_state_joints,
      'goal_state_qpos': goal_state_qpos,
      'keyframes': keyframes,
  }


def load_task_spec(
    path: str | os.PathLike[str], variant_id: str = ''
) -> dict[str, Any]:
  """Loads and normalizes a `task_spec.json` / `task_export_variants.json`."""
  spec_path = pathlib.Path(path)
  with spec_path.open('r', encoding='utf-8') as f:
    raw = json.load(f)
  if not isinstance(raw, Mapping):
    raise ValueError(f'Task spec must be a JSON object: {spec_path}')
  return normalize_task_spec(raw, variant_id=variant_id)


# ---------------------------------------------------------------------------
# Geometry and math helpers
# ---------------------------------------------------------------------------


def quat_to_mat(quat: Sequence[float]) -> np.ndarray:
  """Converts `[w, x, y, z]` quaternion to a 3x3 rotation matrix."""
  quat_arr = np.asarray(quat, dtype=np.float64)
  norm = float(np.linalg.norm(quat_arr))
  if norm < 1e-12:
    return np.eye(3, dtype=np.float64)
  mat = np.zeros(9, dtype=np.float64)
  mujoco.mju_quat2Mat(mat, quat_arr / norm)
  return mat.reshape(3, 3)


def mat_to_quat(mat: np.ndarray) -> np.ndarray:
  """Converts a 3x3 rotation matrix to a unit `[w, x, y, z]` quaternion."""
  quat = np.zeros(4, dtype=np.float64)
  mujoco.mju_mat2Quat(quat, np.asarray(mat, dtype=np.float64).reshape(9))
  return quat


def quat_mul(q1: Sequence[float], q2: Sequence[float]) -> np.ndarray:
  """Multiplies two `[w, x, y, z]` quaternions."""
  res = np.zeros(4, dtype=np.float64)
  mujoco.mju_mulQuat(
      res,
      np.asarray(q1, dtype=np.float64),
      np.asarray(q2, dtype=np.float64),
  )
  return res


def axis_angle_quat(axis: Sequence[float], angle_rad: float) -> np.ndarray:
  """Builds a `[w, x, y, z]` quaternion from an axis and angle in radians."""
  axis_arr = np.asarray(axis, dtype=np.float64)
  norm = float(np.linalg.norm(axis_arr))
  if norm < 1e-12:
    return np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float64)
  quat = np.zeros(4, dtype=np.float64)
  mujoco.mju_axisAngle2Quat(quat, axis_arr / norm, float(angle_rad))
  return quat


def resolve_body_id(model: mujoco.MjModel, body_name: str) -> int:
  """Resolves a body name, checking world and common suffix conventions."""
  if not body_name or body_name in ('world', 'worldbody'):
    return 0
  for candidate in (body_name, f'{body_name}_pose_root', f'{body_name}_body'):
    bid = mujoco.mj_name2id(model, int(mujoco.mjtObj.mjOBJ_BODY), candidate)
    if bid >= 0:
      return int(bid)
  return -1


def get_body_pose(
    model: mujoco.MjModel, data: mujoco.MjData, body_name: str
) -> tuple[np.ndarray, np.ndarray] | None:
  """Returns `(world_pos, world_rot_3x3)` for `body_name`, or `None`."""
  bid = resolve_body_id(model, body_name)
  if bid < 0:
    return None
  if bid == 0:
    return np.zeros(3, dtype=np.float64), np.eye(3, dtype=np.float64)
  return (
      np.asarray(data.xpos[bid], dtype=np.float64).copy(),
      np.asarray(data.xmat[bid], dtype=np.float64).reshape(3, 3).copy(),
  )


def _eval_point_from_origin(
    pred: Mapping[str, Any], rel_origin: np.ndarray, rel_rot: np.ndarray
) -> np.ndarray:
  center = pred['body_center_local']
  return rel_origin + rel_rot @ center if center is not None else rel_origin


def _origin_from_eval_point(
    pred: Mapping[str, Any], eval_pos: np.ndarray, rel_rot: np.ndarray
) -> np.ndarray:
  center = pred['body_center_local']
  return eval_pos - rel_rot @ center if center is not None else eval_pos


def _geom_local_obb(
    model: mujoco.MjModel, geom_id: int
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
  """Returns `(center_body, rot_body, half_extents)` for one geom in body frame."""
  gtype = int(model.geom_type[geom_id])
  gpos = np.asarray(model.geom_pos[geom_id], dtype=np.float64)
  grot = quat_to_mat(model.geom_quat[geom_id])
  gsize = np.asarray(model.geom_size[geom_id], dtype=np.float64)

  if gtype == int(mujoco.mjtGeom.mjGEOM_MESH):
    mid = int(model.geom_dataid[geom_id])
    if 0 <= mid < model.nmesh:
      vadr = int(model.mesh_vertadr[mid])
      vnum = int(model.mesh_vertnum[mid])
      if vnum > 0:
        verts = np.asarray(
            model.mesh_vert[vadr : vadr + vnum], dtype=np.float64
        )
        vmin, vmax = verts.min(axis=0), verts.max(axis=0)
        return (
            gpos + grot @ (0.5 * (vmin + vmax)),
            grot,
            np.maximum(0.5 * (vmax - vmin), 1e-4),
        )
    return gpos, grot, np.array([0.02, 0.02, 0.02], dtype=np.float64)

  if gtype == int(mujoco.mjtGeom.mjGEOM_SPHERE):
    radius = max(float(gsize[0]), 1e-4)
    return gpos, grot, np.array([radius, radius, radius], dtype=np.float64)
  if gtype == int(mujoco.mjtGeom.mjGEOM_CAPSULE):
    radius = max(float(gsize[0]), 1e-4)
    return (
        gpos,
        grot,
        np.array([radius, radius, float(gsize[1]) + radius], dtype=np.float64),
    )
  if gtype == int(mujoco.mjtGeom.mjGEOM_CYLINDER):
    radius = max(float(gsize[0]), 1e-4)
    half_height = max(float(gsize[1]), 1e-4)
    return (
        gpos,
        grot,
        np.array([radius, radius, half_height], dtype=np.float64),
    )
  if gtype in (
      int(mujoco.mjtGeom.mjGEOM_BOX),
      int(mujoco.mjtGeom.mjGEOM_ELLIPSOID),
  ):
    return gpos, grot, np.maximum(gsize, 1e-4)
  return gpos, grot, np.array([0.02, 0.02, 0.02], dtype=np.float64)


def compute_body_local_obb(
    model: mujoco.MjModel, body_id: int
) -> tuple[np.ndarray, np.ndarray]:
  """Computes a body-frame axis-aligned `(center, half_extents)` box."""
  body_geoms = [
      gid
      for gid in range(model.ngeom)
      if int(model.geom_bodyid[gid]) == body_id
      and int(model.geom_type[gid]) != int(mujoco.mjtGeom.mjGEOM_PLANE)
  ]
  vis_geoms = [gid for gid in body_geoms if int(model.geom_group[gid]) <= 2]
  chosen = vis_geoms or body_geoms
  if not chosen:
    return np.zeros(3, dtype=np.float64), np.array([0.03, 0.03, 0.03])
  corners = []
  for gid in chosen:
    center, rot, half = _geom_local_obb(model, gid)
    corners.append(center + (_UNIT_CUBE_SIGNS * half) @ rot.T)
  all_pts = np.vstack(corners)
  bmin, bmax = all_pts.min(axis=0), all_pts.max(axis=0)
  return 0.5 * (bmin + bmax), np.maximum(0.5 * (bmax - bmin), 0.004)


def compute_body_obb_map(
    model: mujoco.MjModel,
) -> dict[int, tuple[np.ndarray, np.ndarray]]:
  """Precomputes `(center_local, half_extents)` for all non-world bodies."""
  return {
      bid: compute_body_local_obb(model, bid) for bid in range(1, model.nbody)
  }


def _obb_overlap_depth(
    center_a: np.ndarray,
    rot_a: np.ndarray,
    half_a: np.ndarray,
    center_b: np.ndarray,
    rot_b: np.ndarray,
    half_b: np.ndarray,
) -> float:
  """Returns minimum separating-axis overlap depth between two OBBs (0 if none)."""
  diff = center_a - center_b
  cross_axes = np.cross(np.repeat(rot_a.T, 3, axis=0), np.tile(rot_b.T, (3, 1)))
  axes = np.vstack([rot_a.T, rot_b.T, cross_axes])
  norms = np.linalg.norm(axes, axis=1)
  valid = norms > 1e-6
  if not np.any(valid):
    return 0.0
  unit_axes = axes[valid] / norms[valid, None]
  dists = np.abs(unit_axes @ diff)
  proj_a = np.abs(unit_axes @ rot_a) @ half_a
  proj_b = np.abs(unit_axes @ rot_b) @ half_b
  overlaps = (proj_a + proj_b) - dists
  min_overlap = float(overlaps.min())
  return max(0.0, min_overlap)


def _body_collision_obbs(
    model: mujoco.MjModel, body_id: int
) -> list[tuple[np.ndarray, np.ndarray, np.ndarray]]:
  """Returns collision geom OBBs belonging to `body_id`."""
  return [
      _geom_local_obb(model, gid)
      for gid in range(model.ngeom)
      if int(model.geom_bodyid[gid]) == body_id
      and (
          int(model.geom_contype[gid]) != 0
          or int(model.geom_conaffinity[gid]) != 0
      )
      and int(model.geom_type[gid]) != int(mujoco.mjtGeom.mjGEOM_PLANE)
  ]


def _obb_overlap_depth_fast(
    ca: np.ndarray,
    ra: np.ndarray,
    ha: np.ndarray,
    cb: np.ndarray,
    rb: np.ndarray,
    hb: np.ndarray,
) -> float:
  """Gottschalk 15-axis SAT returning exact minimum normalized overlap depth."""
  dx = float(ca[0] - cb[0])
  dy = float(ca[1] - cb[1])
  dz = float(ca[2] - cb[2])
  # Express translation t in A's frame and rotation R = ra.T @ rb.
  t0 = float(ra[0, 0]) * dx + float(ra[1, 0]) * dy + float(ra[2, 0]) * dz
  t1 = float(ra[0, 1]) * dx + float(ra[1, 1]) * dy + float(ra[2, 1]) * dz
  t2 = float(ra[0, 2]) * dx + float(ra[1, 2]) * dy + float(ra[2, 2]) * dz
  r = ra.T @ rb
  r00, r01, r02 = float(r[0, 0]), float(r[0, 1]), float(r[0, 2])
  r10, r11, r12 = float(r[1, 0]), float(r[1, 1]), float(r[1, 2])
  r20, r21, r22 = float(r[2, 0]), float(r[2, 1]), float(r[2, 2])
  a00, a01, a02 = abs(r00), abs(r01), abs(r02)
  a10, a11, a12 = abs(r10), abs(r11), abs(r12)
  a20, a21, a22 = abs(r20), abs(r21), abs(r22)
  ha0, ha1, ha2 = float(ha[0]), float(ha[1]), float(ha[2])
  hb0, hb1, hb2 = float(hb[0]), float(hb[1]), float(hb[2])

  # 3 axes of A.
  ov = ha0 + (a00 * hb0 + a01 * hb1 + a02 * hb2) - abs(t0)
  if ov <= 0.0:
    return 0.0
  min_ov = ov
  ov = ha1 + (a10 * hb0 + a11 * hb1 + a12 * hb2) - abs(t1)
  if ov <= 0.0:
    return 0.0
  if ov < min_ov:
    min_ov = ov
  ov = ha2 + (a20 * hb0 + a21 * hb1 + a22 * hb2) - abs(t2)
  if ov <= 0.0:
    return 0.0
  if ov < min_ov:
    min_ov = ov

  # 3 axes of B.
  ov = (a00 * ha0 + a10 * ha1 + a20 * ha2) + hb0 - abs(t0 * r00 + t1 * r10 + t2 * r20)
  if ov <= 0.0:
    return 0.0
  if ov < min_ov:
    min_ov = ov
  ov = (a01 * ha0 + a11 * ha1 + a21 * ha2) + hb1 - abs(t0 * r01 + t1 * r11 + t2 * r21)
  if ov <= 0.0:
    return 0.0
  if ov < min_ov:
    min_ov = ov
  ov = (a02 * ha0 + a12 * ha1 + a22 * ha2) + hb2 - abs(t0 * r02 + t1 * r12 + t2 * r22)
  if ov <= 0.0:
    return 0.0
  if ov < min_ov:
    min_ov = ov

  # 9 cross axes A_i x B_j (normalized identically to _obb_overlap_depth).
  cross_terms = (
      (r10, r20, t2 * r10 - t1 * r20, ha1 * a20 + ha2 * a10, hb1 * a02 + hb2 * a01),
      (r11, r21, t2 * r11 - t1 * r21, ha1 * a21 + ha2 * a11, hb0 * a02 + hb2 * a00),
      (r12, r22, t2 * r12 - t1 * r22, ha1 * a22 + ha2 * a12, hb0 * a01 + hb1 * a00),
      (r20, r00, t0 * r20 - t2 * r00, ha0 * a20 + ha2 * a00, hb1 * a12 + hb2 * a11),
      (r21, r01, t0 * r21 - t2 * r01, ha0 * a21 + ha2 * a01, hb0 * a12 + hb2 * a10),
      (r22, r02, t0 * r22 - t2 * r02, ha0 * a22 + ha2 * a02, hb0 * a11 + hb1 * a10),
      (r00, r10, t1 * r00 - t0 * r10, ha0 * a10 + ha1 * a00, hb1 * a22 + hb2 * a21),
      (r01, r11, t1 * r01 - t0 * r11, ha0 * a11 + ha1 * a01, hb0 * a22 + hb2 * a20),
      (r02, r12, t1 * r02 - t0 * r12, ha0 * a12 + ha1 * a02, hb0 * a21 + hb1 * a20),
  )
  for c1, c2, proj_t, p_a, p_b in cross_terms:
    norm = math.hypot(c1, c2)
    if norm <= 1e-6:
      continue
    ov = (p_a + p_b - abs(proj_t)) / norm
    if ov <= 0.0:
      return 0.0
    if ov < min_ov:
      min_ov = ov
  return min_ov


def _pack_body_collision_obbs(
    model: mujoco.MjModel,
    body_id: int,
    obb_cache: dict[int, Any] | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, float] | None:
  """Caches and packs a body's collision OBBs plus bounding sphere."""
  if obb_cache is not None and body_id in obb_cache:
    return obb_cache[body_id]
  obbs = _body_collision_obbs(model, body_id)
  if not obbs:
    if obb_cache is not None:
      obb_cache[body_id] = None
    return None
  centers = np.stack([o[0] for o in obbs], axis=0)
  rots = np.stack([o[1] for o in obbs], axis=0)
  halfs = np.stack([o[2] for o in obbs], axis=0)
  radii = np.linalg.norm(halfs, axis=1)
  bmin = (centers - radii[:, None]).min(axis=0)
  bmax = (centers + radii[:, None]).max(axis=0)
  body_center = 0.5 * (bmin + bmax)
  body_radius = float(np.max(np.linalg.norm(centers - body_center, axis=1) + radii))
  packed = (centers, rots, halfs, radii, body_center, body_radius)
  if obb_cache is not None:
    obb_cache[body_id] = packed
  return packed


def _max_body_ref_penetration(
    model: mujoco.MjModel,
    body_name: str,
    ref_name: str,
    rel_origin: np.ndarray,
    rel_rot: np.ndarray,
    *,
    obb_cache: dict[int, Any] | None = None,
    stop_above: float | None = None,
) -> float:
  """Returns OBB overlap depth between `body_name` and `ref_name` collision geoms."""
  bid = resolve_body_id(model, body_name)
  rid = resolve_body_id(model, ref_name)
  if bid <= 0 or rid < 0:
    return 0.0
  packed_a = _pack_body_collision_obbs(model, bid, obb_cache)
  packed_b = _pack_body_collision_obbs(model, rid, obb_cache)
  if packed_a is None or packed_b is None:
    return 0.0
  ca_loc, ra_loc, ha, ra_rad, bc_a, br_a = packed_a
  cb, rb, hb, rb_rad, bc_b, br_b = packed_b
  # Whole-body bounding-sphere reject.
  bc_a_w = rel_origin + rel_rot @ bc_a
  if float(np.linalg.norm(bc_a_w - bc_b)) >= br_a + br_b:
    return 0.0
  ca_w = ca_loc @ rel_rot.T + rel_origin
  # Pairwise bounding-sphere broad phase.
  diff = ca_w[:, None, :] - cb[None, :, :]
  dist_sq = np.einsum('ijk,ijk->ij', diff, diff)
  rad_sum = ra_rad[:, None] + rb_rad[None, :]
  idx_a, idx_b = np.nonzero(dist_sq < (rad_sum * rad_sum))
  if idx_a.size == 0:
    return 0.0
  ra_w = np.einsum('ij,njk->nik', rel_rot, ra_loc)
  max_overlap = 0.0
  for i, j in zip(idx_a.tolist(), idx_b.tolist()):
    overlap = _obb_overlap_depth_fast(
        ca_w[i], ra_w[i], ha[i], cb[j], rb[j], hb[j]
    )
    if overlap > max_overlap:
      max_overlap = overlap
      if stop_above is not None and max_overlap > stop_above:
        return max_overlap
  return max_overlap


# ---------------------------------------------------------------------------
# Predicate evaluation and accepted-pose sampling
# ---------------------------------------------------------------------------


def eval_predicate_rel(
    pred: Mapping[str, Any],
    rel_pos: np.ndarray,
    rel_rot: np.ndarray,
    *,
    rel_origin: np.ndarray | None = None,
    model: mujoco.MjModel | None = None,
    obb_cache: dict[int, Any] | None = None,
    ref_body: str | None = None,
) -> bool:
  """Evaluates a normalized relative-pose predicate in the reference frame."""
  tol_box: Box3D | None = pred['tolerance_box']
  if tol_box is not None and not tol_box.contains(rel_pos):
    return False
  if not pred['allow_any_orientation']:
    min_cos = pred['min_axis_cos']
    if min_cos is not None and float(rel_rot[2, 2]) < min_cos:
      return False
    max_yaw = pred['max_yaw_err_deg']
    if max_yaw is not None:
      tgt_rot = quat_to_mat(pred['target_rel_quat'])
      ax, ay = float(rel_rot[0, 0]), float(rel_rot[1, 0])
      bx, by = float(tgt_rot[0, 0]), float(tgt_rot[1, 0])
      norm_a, norm_b = math.hypot(ax, ay), math.hypot(bx, by)
      if norm_a > 1e-4 and norm_b > 1e-4:
        dot = (ax * bx + ay * by) / (norm_a * norm_b)
        if abs(pred['yaw_symmetry_deg'] - 180.0) < 1e-3:
          dot = abs(dot)
        if dot < math.cos(math.radians(max_yaw)):
          return False
    top_off = pred['top_offset_m']
    top_box: Box3D | None = pred['top_tolerance_box']
    if top_off is not None and top_box is not None:
      if not top_box.contains(rel_pos + rel_rot @ top_off):
        return False
  if pred['forbid_reference_penetration'] and model is not None:
    orig = (
        rel_origin
        if rel_origin is not None
        else _origin_from_eval_point(pred, rel_pos, rel_rot)
    )
    target_ref = ref_body if ref_body is not None else pred['reference_body']
    if (
        _max_body_ref_penetration(
            model,
            pred['body'],
            target_ref,
            orig,
            rel_rot,
            obb_cache=obb_cache,
            stop_above=pred['max_penetration_m'],
        )
        > pred['max_penetration_m']
    ):
      return False
  return True


def evaluate_predicates(
    model: mujoco.MjModel,
    data: mujoco.MjData,
    spec: Mapping[str, Any],
    *,
    obb_cache: dict[int, Any] | None = None,
) -> dict[str, Any]:
  """Evaluates all predicates in a normalized task spec against `(model, data)`."""
  predicates = spec.get('predicates') or ()
  goal_poses = spec.get('goal_state_poses') or {}
  results: list[dict[str, Any]] = []
  passed_count = 0
  total_smooth = 0.0

  for pred in predicates:
    pid = pred['id']
    pdesc = pred['description']
    ptype = pred['type']

    if ptype == 'joint_range':
      jname = pred['joint']
      jid = mujoco.mj_name2id(model, int(mujoco.mjtObj.mjOBJ_JOINT), jname)
      if jid < 0:
        results.append({
            'id': pid,
            'description': pdesc,
            'passed': False,
            'progress': 0.0,
            'telemetry': f'joint {jname!r} not found',
        })
        continue
      qval = float(data.qpos[model.jnt_qposadr[jid]])
      lo, hi, tgt = pred['min_val'], pred['max_val'], pred['target_val']
      passed = lo <= qval <= hi
      dist = 0.0 if passed else min(abs(qval - lo), abs(qval - hi))
      span = max(abs(hi - lo), 0.1)
      prog = 1.0 if passed else max(0.0, min(0.95, 1.0 - dist / (3.0 * span)))
      passed_count += int(passed)
      total_smooth += 1.0 if passed else prog * 0.85
      results.append({
          'id': pid,
          'description': pdesc,
          'passed': passed,
          'progress': prog,
          'telemetry': (
              f'{jname}: {qval:.4f} (target {tgt:.3f}, [{lo:.3f}, {hi:.3f}])'
          ),
      })
      continue

    if ptype in ('detector_extra', 'detector_milestone'):
      bname = pred['body']
      bpose = get_body_pose(model, data, bname)
      goal_pose = goal_poses.get(bname)
      passed = False
      dist = 0.35
      if (
          bpose is not None
          and isinstance(goal_pose, Mapping)
          and goal_pose.get('pos')
      ):
        gpos = np.asarray(goal_pose['pos'], dtype=np.float64)
        dist = float(np.linalg.norm(bpose[0] - gpos))
        passed = dist < 0.045
      prog = 1.0 if passed else max(0.0, min(0.95, 1.0 - dist / 0.45))
      passed_count += int(passed)
      total_smooth += 1.0 if passed else prog * 0.85
      if bpose is not None:
        tel = (
            f'world_{bname}: [{bpose[0][0]:.3f}, {bpose[0][1]:.3f},'
            f' {bpose[0][2]:.3f}] m (dist {dist * 1000:.0f} mm)'
        )
      else:
        tel = f'body {bname!r} not found'
      results.append({
          'id': pid,
          'description': pdesc,
          'passed': passed,
          'progress': prog,
          'telemetry': tel,
      })
      continue

    # Relative 3D pose predicate (supports multiple reference_bodies as OR).
    bname = pred['body']
    ref_bodies = pred.get('reference_bodies') or (pred['reference_body'],)
    bpose = get_body_pose(model, data, bname)
    if bpose is None:
      results.append({
          'id': pid,
          'description': pdesc,
          'passed': False,
          'progress': 0.0,
          'telemetry': f'body {bname!r} not found',
      })
      continue
    bpos, brot = bpose
    excl_ok = True
    if pred['exclude_body'] and pred['exclude_box'] is not None:
      epose = get_body_pose(model, data, pred['exclude_body'])
      if epose is not None:
        if pred['exclude_box'].contains(epose[1].T @ (bpos - epose[0])):
          excl_ok = False
    speed_ok = True
    max_speed = pred['max_speed_mps']
    if max_speed is not None:
      bid = resolve_body_id(model, bname)
      if bid > 0 and float(np.linalg.norm(data.cvel[bid, 3:6])) > max_speed:
        speed_ok = False

    best: tuple[bool, float, str, np.ndarray, np.ndarray] | None = None
    missing_ref = ''
    for rname in ref_bodies:
      rpose = get_body_pose(model, data, rname)
      if rpose is None:
        missing_ref = rname
        continue
      rpos, rrot = rpose
      rel_origin = rrot.T @ (bpos - rpos)
      rel_rot = rrot.T @ brot
      rel_pos = _eval_point_from_origin(pred, rel_origin, rel_rot)
      ok = (
          excl_ok
          and speed_ok
          and eval_predicate_rel(
              pred,
              rel_pos,
              rel_rot,
              rel_origin=rel_origin,
              model=model,
              obb_cache=obb_cache,
              ref_body=rname,
          )
      )
      dist = float(np.linalg.norm(rel_pos - pred['target_rel_pos']))
      box_dist = pred['tolerance_box'].distance(rel_pos)
      prog = (
          1.0 if ok else max(0.0, min(0.95, 1.0 - max(dist, box_dist) / 0.35))
      )
      if best is None or (ok and not best[0]) or (ok == best[0] and prog > best[1]):
        best = (ok, prog, rname, rel_pos, rel_rot)
      if ok:
        break

    if best is None:
      results.append({
          'id': pid,
          'description': pdesc,
          'passed': False,
          'progress': 0.0,
          'telemetry': f'body {missing_ref!r} not found',
      })
      continue

    passed, prog, best_rname, rel_pos, rel_rot = best
    passed_count += int(passed)
    total_smooth += 1.0 if passed else prog * 0.85

    ref_tag = f'[{best_rname}] ' if len(ref_bodies) > 1 else ''
    tel = (
        f'{ref_tag}rel_{bname}: [{rel_pos[0]:.3f}, {rel_pos[1]:.3f},'
        f' {rel_pos[2]:.3f}] m'
    )
    if pred['min_axis_cos'] is not None:
      tel += f' | cos {rel_rot[2, 2]:.3f}'
    if (
        pred['top_offset_m'] is not None
        and pred['top_tolerance_box'] is not None
    ):
      top_pos = rel_pos + rel_rot @ pred['top_offset_m']
      tel += f' | top_z {top_pos[2]:.3f} m'
    results.append({
        'id': pid,
        'description': pdesc,
        'passed': passed,
        'progress': prog,
        'telemetry': tel,
    })

  total = len(results)
  return {
      'passed_count': passed_count,
      'total_count': total,
      'binary_progress': (passed_count / total) if total > 0 else 0.0,
      'smooth_progress': (total_smooth / total) if total > 0 else 0.0,
      'predicates': results,
  }


def _pack_world_collision_obbs(
    model: mujoco.MjModel,
    data: mujoco.MjData,
    *,
    exclude_body_id: int,
    near_center: np.ndarray | None = None,
    near_radius: float | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray] | None:
  """Packs live world-frame collision OBBs for all non-excluded bodies."""
  centers = []
  rots = []
  halfs = []
  radii = []
  for gid in range(model.ngeom):
    bid = int(model.geom_bodyid[gid])
    if bid == exclude_body_id:
      continue
    if int(model.geom_contype[gid]) == 0 and int(model.geom_conaffinity[gid]) == 0:
      continue
    if int(model.geom_type[gid]) == int(mujoco.mjtGeom.mjGEOM_PLANE):
      continue
    c_loc, r_loc, half = _geom_local_obb(model, gid)
    bpos = np.asarray(data.xpos[bid], dtype=np.float64)
    brot = np.asarray(data.xmat[bid], dtype=np.float64).reshape(3, 3)
    c_w = bpos + brot @ c_loc
    rad = float(np.linalg.norm(half))
    if near_center is not None and near_radius is not None:
      if float(np.linalg.norm(c_w - near_center)) > near_radius + rad:
        continue
    centers.append(c_w)
    rots.append(brot @ r_loc)
    halfs.append(half)
    radii.append(rad)
  if not centers:
    return None
  return (
      np.stack(centers, axis=0),
      np.stack(rots, axis=0),
      np.stack(halfs, axis=0),
      np.asarray(radii, dtype=np.float64),
  )


def _packed_pair_exceeds_penetration(
    packed_a: tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, float],
    scene_obbs: tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray],
    world_pos: np.ndarray,
    world_rot: np.ndarray,
    max_pen: float,
) -> bool:
  """Returns True if body OBBs at `(world_pos, world_rot)` overlap `scene_obbs`."""
  ca_loc, ra_loc, ha, ra_rad, _, _ = packed_a
  cb, rb, hb, rb_rad = scene_obbs
  ca_w = ca_loc @ world_rot.T + world_pos
  diff = ca_w[:, None, :] - cb[None, :, :]
  dist_sq = np.einsum('ijk,ijk->ij', diff, diff)
  rad_sum = ra_rad[:, None] + rb_rad[None, :]
  idx_a, idx_b = np.nonzero(dist_sq < (rad_sum * rad_sum))
  if idx_a.size == 0:
    return False
  ra_w = np.einsum('ij,njk->nik', world_rot, ra_loc)
  for i, j in zip(idx_a.tolist(), idx_b.tolist()):
    if (
        _obb_overlap_depth_fast(ca_w[i], ra_w[i], ha[i], cb[j], rb[j], hb[j])
        > max_pen
    ):
      return True
  return False


def sample_accepted_poses(
    model: mujoco.MjModel,
    pred: Mapping[str, Any],
    *,
    n_samples: int = 24,
    seed: int = 0,
    max_seconds: float | None = None,
    ref_body: str | None = None,
    data: mujoco.MjData | None = None,
    avoid_scene_collisions: bool = True,
) -> list[dict[str, Any]]:
  """Rejection-samples accepted relative poses for a normalized predicate.

  When `data` is provided and `avoid_scene_collisions` is True, candidates are
  also rejected if they penetrate ANY other collision geom in the live scene
  (not only `reference_body`).
  """
  if pred['type'] != 'relative_pose':
    return []
  active_ref = ref_body if ref_body is not None else pred['reference_body']
  tol_box: Box3D = pred['tolerance_box']
  rng = np.random.default_rng(int(seed) & 0xFFFFFFFF)
  allow_any = pred['allow_any_orientation']
  min_cos = pred['min_axis_cos']
  if allow_any:
    max_tilt = math.pi
  elif min_cos is not None:
    max_tilt = math.acos(max(-1.0, min(1.0, min_cos)))
  else:
    max_tilt = 0.5 * math.pi

  obb_cache: dict[int, Any] = {}
  excl_same_ref = (
      bool(pred['exclude_body'])
      and pred['exclude_body'] == active_ref
      and pred['exclude_box'] is not None
  )
  excl_box: Box3D | None = pred['exclude_box'] if excl_same_ref else None
  scene_obbs = None
  packed_body = None
  ref_pose_live = None
  max_pen_scene = min(float(pred['max_penetration_m']), 0.002)
  if data is not None and avoid_scene_collisions:
    bid = resolve_body_id(model, pred['body'])
    ref_pose_live = get_body_pose(model, data, active_ref)
    if bid > 0 and ref_pose_live is not None:
      packed_body = _pack_body_collision_obbs(model, bid, obb_cache)
      if packed_body is not None:
        rpos_l, rrot_l = ref_pose_live
        box_w_center = rpos_l + rrot_l @ tol_box.center
        eval_local = (
            pred['body_center_local']
            if pred['body_center_local'] is not None
            else np.zeros(3, dtype=np.float64)
        )
        center_offset = float(np.linalg.norm(packed_body[4] - eval_local))
        box_w_rad = (
            float(np.linalg.norm(tol_box.half_extents))
            + center_offset
            + float(packed_body[5])
        )
        scene_obbs = _pack_world_collision_obbs(
            model,
            data,
            exclude_body_id=bid,
            near_center=box_w_center,
            near_radius=box_w_rad,
        )

  def _scene_clear(rel_orig: np.ndarray, rel_rot: np.ndarray) -> bool:
    if scene_obbs is None or packed_body is None or ref_pose_live is None:
      return True
    rpos_l, rrot_l = ref_pose_live
    return not _packed_pair_exceeds_penetration(
        packed_body,
        scene_obbs,
        rpos_l + rrot_l @ rel_orig,
        rrot_l @ rel_rot,
        max_pen_scene,
    )

  t0 = time.monotonic()

  samples: list[dict[str, Any]] = []
  tgt = pred['target_rel_pos']
  canon_q = pred['target_rel_quat']
  canon_rot = quat_to_mat(canon_q)
  canon_orig = _origin_from_eval_point(pred, tgt, canon_rot)
  if (
      (excl_box is None or not excl_box.contains(canon_orig))
      and eval_predicate_rel(
          pred,
          tgt,
          canon_rot,
          rel_origin=canon_orig,
          model=model,
          obb_cache=obb_cache,
          ref_body=active_ref,
      )
      and _scene_clear(canon_orig, canon_rot)
  ):
    samples.append({
        'rel_pos': canon_orig,
        'rel_quat': canon_q,
        'canonical': True,
    })

  span = tol_box.high - tol_box.low
  max_tries = (
      12000
      if (pred['forbid_reference_penetration'] or scene_obbs is not None)
      else 4000
  )
  n_accepted = 0
  for attempt in range(max_tries):
    if n_accepted >= n_samples:
      break
    if (
        max_seconds is not None
        and (attempt & 63) == 63
        and (time.monotonic() - t0) >= max_seconds
    ):
      break
    # Bias 44% of samples near box faces so the tolerance extent is visible.
    u_pick = rng.random(3)
    rand_pos = tol_box.low + span * rng.random(3)
    eval_pos = np.where(
        u_pick < 0.22,
        tol_box.low + 0.03 * span,
        np.where(u_pick < 0.44, tol_box.high - 0.03 * span, rand_pos),
    )
    yaw = float(rng.uniform(-math.pi, math.pi))
    if allow_any:
      tilt = math.acos(max(-1.0, min(1.0, 1.0 - 2.0 * float(rng.random()))))
    else:
      tilt = max_tilt * (
          0.97 if float(rng.random()) < 0.35 else float(rng.random())
      )
    az = float(rng.uniform(0.0, 2.0 * math.pi))
    rel_quat = quat_mul(
        axis_angle_quat((math.cos(az), math.sin(az), 0.0), tilt),
        axis_angle_quat((0.0, 0.0, 1.0), yaw),
    )
    rel_rot = quat_to_mat(rel_quat)
    orig = _origin_from_eval_point(pred, eval_pos, rel_rot)
    if excl_box is not None and excl_box.contains(orig):
      continue
    if eval_predicate_rel(
        pred,
        eval_pos,
        rel_rot,
        rel_origin=orig,
        model=model,
        obb_cache=obb_cache,
        ref_body=active_ref,
    ) and _scene_clear(orig, rel_rot):
      samples.append({
          'rel_pos': orig,
          'rel_quat': rel_quat,
          'canonical': False,
      })
      n_accepted += 1
  return samples


# ---------------------------------------------------------------------------
# State application helpers (Goal, Align, Keyframe, Actuators)
# ---------------------------------------------------------------------------


def list_movable_bodies(model: mujoco.MjModel) -> list[str]:
  """Returns names of bodies that have a freejoint."""
  names: list[str] = []
  for jid in range(model.njnt):
    if int(model.jnt_type[jid]) == int(mujoco.mjtJoint.mjJNT_FREE):
      bid = int(model.jnt_bodyid[jid])
      bname = mujoco.mj_id2name(model, int(mujoco.mjtObj.mjOBJ_BODY), bid)
      if bname:
        names.append(bname)
  return names


def sync_position_actuators(model: mujoco.MjModel, data: mujoco.MjData) -> None:
  """Aligns joint position-servo actuator targets with the current `qpos`."""
  for aid in range(model.nu):
    if int(model.actuator_trntype[aid]) != int(mujoco.mjtTrn.mjTRN_JOINT):
      continue
    if int(model.actuator_biastype[aid]) != int(mujoco.mjtBias.mjBIAS_AFFINE):
      continue
    if float(model.actuator_gainprm[aid, 0]) <= 0.0:
      continue
    if float(model.actuator_biasprm[aid, 1]) >= 0.0:
      continue
    jid = int(model.actuator_trnid[aid, 0])
    if jid < 0 or jid >= model.njnt:
      continue
    if int(model.jnt_type[jid]) not in (
        int(mujoco.mjtJoint.mjJNT_HINGE),
        int(mujoco.mjtJoint.mjJNT_SLIDE),
    ):
      continue
    qval = float(data.qpos[model.jnt_qposadr[jid]])
    if model.actuator_ctrllimited[aid]:
      lo = float(model.actuator_ctrlrange[aid, 0])
      hi = float(model.actuator_ctrlrange[aid, 1])
      qval = max(lo, min(hi, qval))
    data.ctrl[aid] = qval


def _set_free_body_pose(
    model: mujoco.MjModel,
    data: mujoco.MjData,
    body_name: str,
    pos: Sequence[float],
    quat: Sequence[float] | None = None,
) -> bool:
  """Sets position and optional quaternion of a free-joint body in `data`."""
  bid = resolve_body_id(model, body_name)
  if bid <= 0 or model.body_jntnum[bid] <= 0:
    return False
  jadr = int(model.body_jntadr[bid])
  if int(model.jnt_type[jadr]) != int(mujoco.mjtJoint.mjJNT_FREE):
    return False
  qadr = int(model.jnt_qposadr[jadr])
  data.qpos[qadr : qadr + 3] = np.asarray(pos[:3], dtype=np.float64)
  if quat is not None and len(quat) == 4:
    data.qpos[qadr + 3 : qadr + 7] = _normalize_quat(quat)
  return True


def _set_joint_qpos(
    model: mujoco.MjModel, data: mujoco.MjData, joint_name: str, value: float
) -> bool:
  jid = mujoco.mj_name2id(model, int(mujoco.mjtObj.mjOBJ_JOINT), joint_name)
  if jid < 0:
    return False
  data.qpos[int(model.jnt_qposadr[jid])] = float(value)
  return True


def _finalize_pose(model: mujoco.MjModel, data: mujoco.MjData) -> None:
  data.qvel[:] = 0.0
  data.qacc[:] = 0.0
  data.xfrc_applied[:] = 0.0
  sync_position_actuators(model, data)
  mujoco.mj_forward(model, data)


def apply_goal_state(
    model: mujoco.MjModel, data: mujoco.MjData, spec: Mapping[str, Any]
) -> None:
  """Applies `goal_state_qpos`/`goal_state_joints` and `goal_state_poses`."""
  raw_goal_qpos = spec.get('goal_state_qpos')
  has_goal_qpos = _is_seq(raw_goal_qpos) and len(raw_goal_qpos) == model.nq
  if has_goal_qpos:
    data.qpos[:] = np.asarray(raw_goal_qpos, dtype=np.float64)

  goal_joints = spec.get('goal_state_joints') or {}
  for jname, qval in goal_joints.items():
    _set_joint_qpos(model, data, str(jname), float(qval))

  for bname, pose in (spec.get('goal_state_poses') or {}).items():
    if isinstance(pose, Mapping) and pose.get('pos') is not None:
      _set_free_body_pose(
          model, data, str(bname), pose['pos'], pose.get('quat')
      )

  if not has_goal_qpos:
    for pred in spec.get('predicates') or ():
      if pred['type'] == 'joint_range':
        jname = pred['joint']
        if jname and jname not in goal_joints:
          _set_joint_qpos(model, data, jname, pred['target_val'])

  _finalize_pose(model, data)


def apply_predicate_align(
    model: mujoco.MjModel, data: mujoco.MjData, pred: Mapping[str, Any]
) -> bool:
  """Snaps a single normalized predicate's body or joint to its target."""
  applied = False
  if pred['type'] == 'joint_range':
    applied = _set_joint_qpos(model, data, pred['joint'], pred['target_val'])
  elif pred['type'] == 'relative_pose':
    ref_bodies = pred.get('reference_bodies') or (pred['reference_body'],)
    bpose = get_body_pose(model, data, pred['body'])
    chosen_rpose = None
    best_dist = float('inf')
    for rname in ref_bodies:
      rp = get_body_pose(model, data, rname)
      if rp is None:
        continue
      if bpose is None or len(ref_bodies) == 1:
        chosen_rpose = rp
        break
      d = float(np.linalg.norm(bpose[0] - (rp[0] + rp[1] @ pred['target_rel_pos'])))
      if d < best_dist:
        best_dist = d
        chosen_rpose = rp
    if chosen_rpose is not None:
      rpos, rrot = chosen_rpose
      rel_rot = quat_to_mat(pred['target_rel_quat'])
      rel_orig = _origin_from_eval_point(pred, pred['target_rel_pos'], rel_rot)
      applied = _set_free_body_pose(
          model,
          data,
          pred['body'],
          rpos + rrot @ rel_orig,
          mat_to_quat(rrot @ rel_rot),
      )
  if applied:
    _finalize_pose(model, data)
  return applied


def apply_keyframe(
    model: mujoco.MjModel, data: mujoco.MjData, kf: Mapping[str, Any]
) -> None:
  """Applies a keyframe dict (`qpos`, `joint_qpos`, `arms`, `object_poses`)."""
  raw_qpos = kf.get('qpos')
  if _is_seq(raw_qpos) and len(raw_qpos) == model.nq:
    data.qpos[:] = np.asarray(raw_qpos, dtype=np.float64)
  else:
    # Delta-encoded keyframes start from t=0 so jumping backward never leaves
    # stale object or joint poses from a later keyframe.
    mujoco.mj_resetData(model, data)

  joint_qpos = kf.get('joint_qpos') or {}
  if isinstance(joint_qpos, Mapping):
    for jname, qval in joint_qpos.items():
      _set_joint_qpos(model, data, str(jname), float(qval))

  arms = kf.get('arms') or {}
  if isinstance(arms, Mapping):
    for arm_name, arm_info in arms.items():
      if not isinstance(arm_info, Mapping):
        continue
      q_vec = arm_info.get('q')
      if not _is_seq(q_vec):
        continue
      jnames = arm_info.get('joint_names')
      if _is_seq(jnames) and len(jnames) == len(q_vec):
        for jname, qval in zip(jnames, q_vec):
          _set_joint_qpos(model, data, str(jname), float(qval))
      else:
        for idx, qval in enumerate(q_vec, start=1):
          for pattern in _ARM_JOINT_PATTERNS:
            if _set_joint_qpos(
                model, data, pattern.format(arm=arm_name, idx=idx), float(qval)
            ):
              break

  object_poses = kf.get('object_poses') or {}
  if isinstance(object_poses, Mapping):
    for bname, pose in object_poses.items():
      if isinstance(pose, Mapping) and pose.get('pos') is not None:
        _set_free_body_pose(
            model, data, str(bname), pose['pos'], pose.get('quat')
        )

  _finalize_pose(model, data)


# ---------------------------------------------------------------------------
# Collision-free DLS IK and gravity-settle verification
# ---------------------------------------------------------------------------


def _body_tree_ids(model: mujoco.MjModel, root_body_id: int) -> set[int]:
  """Returns all body IDs rooted at `root_body_id`."""
  if root_body_id <= 0:
    return set()
  tree = {root_body_id}
  for bid in range(1, model.nbody):
    curr = bid
    while curr > 0:
      if curr == root_body_id:
        tree.add(bid)
        break
      curr = int(model.body_parentid[curr])
  return tree


def discover_arm_chains(model: mujoco.MjModel) -> dict[str, dict[str, Any]]:
  """Discovers robot arm joint chains (`left`, `right`, or `arm`) in `model`."""
  grouped: dict[str, list[int]] = {}
  all_hinges: list[int] = []
  for jid in range(model.njnt):
    if int(model.jnt_type[jid]) != int(mujoco.mjtJoint.mjJNT_HINGE):
      continue
    jname = mujoco.mj_id2name(model, int(mujoco.mjtObj.mjOBJ_JOINT), jid) or ''
    low = jname.lower()
    if any(
        skip in low for skip in ('finger', 'gripper', 'knuckle', 'claw', 'pad')
    ):
      continue
    all_hinges.append(jid)
    if 'left' in low:
      grouped.setdefault('left', []).append(jid)
    elif 'right' in low:
      grouped.setdefault('right', []).append(jid)

  if not grouped and len(all_hinges) >= 3:
    grouped['arm'] = all_hinges

  chains: dict[str, dict[str, Any]] = {}
  for arm_name, jids in grouped.items():
    distal_body = int(model.jnt_bodyid[jids[-1]])
    subtree = _body_tree_ids(model, distal_body)
    ee_site_id = -1
    for sid in range(model.nsite):
      if int(model.site_bodyid[sid]) not in subtree:
        continue
      sname = (
          mujoco.mj_id2name(model, int(mujoco.mjtObj.mjOBJ_SITE), sid) or ''
      ).lower()
      if any(
          tok in sname for tok in ('pinch', 'tcp', 'grasp', 'ee', 'tool', 'tip')
      ):
        ee_site_id = sid
        break
      if ee_site_id < 0:
        ee_site_id = sid
    chains[arm_name] = {
        'joint_ids': jids,
        'joint_names': [
            mujoco.mj_id2name(model, int(mujoco.mjtObj.mjOBJ_JOINT), j) or ''
            for j in jids
        ],
        'qpos_adr': [int(model.jnt_qposadr[j]) for j in jids],
        'dof_adr': [int(model.jnt_dofadr[j]) for j in jids],
        'ee_site_id': ee_site_id,
        'ee_body_id': distal_body,
        'arm_body_ids': _body_tree_ids(model, int(model.jnt_bodyid[jids[0]])),
    }
  return chains


def _ee_world_pos(
    model: mujoco.MjModel, data: mujoco.MjData, chain: Mapping[str, Any]
) -> np.ndarray:
  del model
  sid = int(chain['ee_site_id'])
  src = data.site_xpos[sid] if sid >= 0 else data.xpos[int(chain['ee_body_id'])]
  return np.asarray(src, dtype=np.float64).copy()


def _ee_jacp(
    model: mujoco.MjModel, data: mujoco.MjData, chain: Mapping[str, Any]
) -> np.ndarray:
  jacp = np.zeros((3, model.nv), dtype=np.float64)
  sid = int(chain['ee_site_id'])
  if sid >= 0:
    mujoco.mj_jacSite(model, data, jacp, None, sid)
  else:
    mujoco.mj_jacBody(model, data, jacp, None, int(chain['ee_body_id']))
  return jacp[:, chain['dof_adr']]


def _count_arm_collisions(
    model: mujoco.MjModel,
    data: mujoco.MjData,
    arm_body_ids: set[int],
    target_body_ids: set[int],
) -> tuple[int, float, bool]:
  """Returns `(non_target_collisions, max_pen_m, target_contact)`."""
  non_target = 0
  max_pen = 0.0
  target_contact = False
  for i in range(int(data.ncon)):
    con = data.contact[i]
    b1 = int(model.geom_bodyid[int(con.geom1)])
    b2 = int(model.geom_bodyid[int(con.geom2)])
    in1, in2 = b1 in arm_body_ids, b2 in arm_body_ids
    if in1 == in2:
      continue
    other = b2 if in1 else b1
    pen = max(0.0, -float(con.dist))
    if other in target_body_ids:
      if pen <= 0.004:
        target_contact = True
    elif pen > 0.0025:
      non_target += 1
      max_pen = max(max_pen, pen)
  return non_target, max_pen, target_contact


def solve_arm_ik(
    model: mujoco.MjModel,
    data: mujoco.MjData,
    chain: Mapping[str, Any],
    target_pos: Sequence[float],
    *,
    target_body: str = '',
    n_restarts: int = 8,
    max_iters: int = 120,
    damping: float = 0.04,
    tol_m: float = 0.004,
    seed: int = 0,
) -> dict[str, Any]:
  """Solves collision-checked damped-least-squares position IK for one arm."""
  target = np.asarray(target_pos[:3], dtype=np.float64)
  jids = chain['joint_ids']
  q_adr = chain['qpos_adr']
  lo = np.array(
      [
          float(model.jnt_range[j, 0]) if model.jnt_limited[j] else -math.pi
          for j in jids
      ],
      dtype=np.float64,
  )
  hi = np.array(
      [
          float(model.jnt_range[j, 1]) if model.jnt_limited[j] else math.pi
          for j in jids
      ],
      dtype=np.float64,
  )
  q_init = np.array([float(data.qpos[a]) for a in q_adr], dtype=np.float64)
  base_qpos = data.qpos.copy()

  target_bid = resolve_body_id(model, target_body) if target_body else -1
  target_tree = _body_tree_ids(model, target_bid) if target_bid > 0 else set()
  arm_bodies = set(chain['arm_body_ids'])
  rng = np.random.default_rng(seed)

  best: dict[str, Any] | None = None
  for trial in range(max(1, n_restarts)):
    data.qpos[:] = base_qpos
    if trial == 0:
      q_curr = q_init.copy()
    elif trial == 1:
      q_curr = 0.5 * (lo + hi)
    else:
      q_curr = rng.uniform(lo, hi)
    data.qpos[q_adr] = q_curr
    mujoco.mj_forward(model, data)

    for _ in range(max_iters):
      err = target - _ee_world_pos(model, data, chain)
      if float(np.linalg.norm(err)) <= tol_m:
        break
      jac = _ee_jacp(model, data, chain)
      jjt = jac @ jac.T + (damping * damping) * np.eye(3, dtype=np.float64)
      dq = jac.T @ np.linalg.solve(jjt, err)
      step_norm = float(np.linalg.norm(dq))
      if step_norm > 0.25:
        dq *= 0.25 / step_norm
      q_curr = np.clip(q_curr + dq, lo, hi)
      data.qpos[q_adr] = q_curr
      mujoco.mj_forward(model, data)

    err_m = float(np.linalg.norm(target - _ee_world_pos(model, data, chain)))
    non_target, max_pen, tgt_contact = _count_arm_collisions(
        model, data, arm_bodies, target_tree
    )
    cand = {
        'q': [round(float(val), 5) for val in q_curr],
        'joint_names': list(chain['joint_names']),
        'ik_err_m': round(err_m, 5),
        'non_target_collisions': int(non_target),
        'max_pen_m': round(max_pen, 5),
        'target_contact': bool(tgt_contact),
    }
    if best is None or (non_target, err_m, max_pen) < (
        best['non_target_collisions'],
        best['ik_err_m'],
        best['max_pen_m'],
    ):
      best = cand
    if non_target == 0 and err_m <= tol_m:
      break

  data.qpos[:] = base_qpos
  mujoco.mj_forward(model, data)
  assert best is not None
  return best


def resolve_keyframe_ik(
    model: mujoco.MjModel,
    spec: dict[str, Any],
    *,
    force: bool = False,
    max_ik_err_m: float = 0.015,
) -> list[dict[str, Any]]:
  """Resolves `arm_targets` across keyframes, mutating `spec['keyframes']`."""
  chains = discover_arm_chains(model)
  data = mujoco.MjData(model)
  summaries: list[dict[str, Any]] = []

  for kf_idx, kf in enumerate(spec.get('keyframes') or ()):
    if not isinstance(kf, dict):
      continue
    apply_keyframe(model, data, kf)
    arm_targets = kf.get('arm_targets') or {}
    existing_arms = kf.get('arms') if isinstance(kf.get('arms'), dict) else {}
    kf_ok = True

    if isinstance(arm_targets, Mapping) and arm_targets:
      resolved_arms = copy.deepcopy(existing_arms)
      for arm_name, tgt_info in arm_targets.items():
        if not isinstance(tgt_info, Mapping) or tgt_info.get('pos') is None:
          continue
        prev = resolved_arms.get(arm_name)
        if not force and isinstance(prev, Mapping) and prev.get('q'):
          kf_ok = (
              kf_ok
              and float(prev.get('ik_err_m', 0.0)) <= max_ik_err_m
              and int(prev.get('non_target_collisions', 0)) == 0
          )
          continue
        chain = chains.get(arm_name) or (
            next(iter(chains.values())) if len(chains) == 1 else None
        )
        if chain is None:
          kf_ok = False
          continue
        sol = solve_arm_ik(
            model,
            data,
            chain,
            tgt_info['pos'],
            target_body=str(tgt_info.get('target_body') or ''),
            seed=kf_idx * 17 + len(arm_name),
        )
        resolved_arms[arm_name] = sol
        for jname, qval in zip(sol['joint_names'], sol['q']):
          _set_joint_qpos(model, data, jname, qval)
        mujoco.mj_forward(model, data)
        if sol['ik_err_m'] > max_ik_err_m or sol['non_target_collisions'] > 0:
          kf_ok = False
      kf['arms'] = resolved_arms
      kf['feasible'] = bool(kf_ok)
    else:
      kf.setdefault('feasible', True)

    summaries.append({
        'id': str(kf.get('id') or f'kf_{kf_idx}'),
        'label': str(kf.get('label') or kf.get('id') or f'Keyframe {kf_idx}'),
        'feasible': bool(kf.get('feasible', True)),
    })
  return summaries


def _max_free_body_drift(
    model: mujoco.MjModel,
    data: mujoco.MjData,
    settle_steps: int,
) -> tuple[float, dict[str, float]]:
  """Steps physics `settle_steps` times and measures max free-body drift."""
  free_bodies = [
      (
          mujoco.mj_id2name(
              model, int(mujoco.mjtObj.mjOBJ_BODY), int(model.jnt_bodyid[j])
          )
          or f'body_{model.jnt_bodyid[j]}',
          int(model.jnt_bodyid[j]),
      )
      for j in range(model.njnt)
      if int(model.jnt_type[j]) == int(mujoco.mjtJoint.mjJNT_FREE)
  ]
  mujoco.mj_forward(model, data)
  start_pos = {
      name: np.asarray(data.xpos[bid], dtype=np.float64).copy()
      for name, bid in free_bodies
  }
  for _ in range(max(0, settle_steps)):
    mujoco.mj_step(model, data)
  drifts: dict[str, float] = {}
  max_drift = 0.0
  for name, bid in free_bodies:
    drift_m = float(np.linalg.norm(data.xpos[bid] - start_pos[name]))
    drifts[name] = round(drift_m, 5)
    max_drift = max(max_drift, drift_m)
  return max_drift, drifts


def verify_scene_and_goal(
    model: mujoco.MjModel,
    spec: Mapping[str, Any],
    *,
    settle_steps: int = 200,
    max_drift_m: float = 0.015,
) -> dict[str, Any]:
  """Runs gravity-settle stability checks at `t = 0` and in Goal State."""
  errors: list[str] = []

  init_data = mujoco.MjData(model)
  sync_position_actuators(model, init_data)
  init_drift, init_drifts = _max_free_body_drift(model, init_data, settle_steps)
  if init_drift > max_drift_m:
    errors.append(
        f'Initial scene unstable under gravity: max drift {init_drift:.4f} m >'
        f' {max_drift_m:.4f} m ({init_drifts})'
    )

  goal_data = mujoco.MjData(model)
  apply_goal_state(model, goal_data, spec)
  goal_drift, goal_drifts = _max_free_body_drift(model, goal_data, settle_steps)
  if goal_drift > max_drift_m:
    errors.append(
        f'Goal state unstable under gravity: max drift {goal_drift:.4f} m >'
        f' {max_drift_m:.4f} m ({goal_drifts})'
    )
  goal_eval = evaluate_predicates(model, goal_data, spec)
  if goal_eval['total_count'] > 0 and (
      goal_eval['passed_count'] < goal_eval['total_count']
  ):
    failed = [p['id'] for p in goal_eval['predicates'] if not p['passed']]
    errors.append(
        f'Goal state failed {len(failed)}/{goal_eval["total_count"]}'
        f' predicates after settle: {failed}'
    )

  return {
      'ok': not errors,
      'init_max_drift_m': round(init_drift, 5),
      'init_drifts': init_drifts,
      'goal_max_drift_m': round(goal_drift, 5),
      'goal_drifts': goal_drifts,
      'goal_predicates_passed': goal_eval['passed_count'],
      'goal_predicates_total': goal_eval['total_count'],
      'errors': errors,
  }


# ---------------------------------------------------------------------------
# Keyframe thumbnail encoding, decoding, and cross-platform mjrf rendering
# ---------------------------------------------------------------------------


def encode_rgba_thumbnail(rgba: np.ndarray) -> dict[str, Any]:
  """Encodes an `(H, W, 4)` uint8 RGBA image using stdlib zlib + base64."""
  arr = np.ascontiguousarray(rgba, dtype=np.uint8)
  if arr.ndim != 3 or arr.shape[2] != 4:
    raise ValueError(f'Expected (H, W, 4) uint8 array, got {arr.shape}')
  height, width, _ = arr.shape
  compressed = zlib.compress(arr.tobytes(), level=6)
  return {
      'width': int(width),
      'height': int(height),
      'rgba_zlib_b64': base64.b64encode(compressed).decode('ascii'),
  }


def decode_thumbnail_to_rgba(
    kf: Mapping[str, Any],
) -> tuple[bytes, int, int] | None:
  """Decodes `kf['thumbnail']` or legacy PNG `kf['image_b64']` to RGBA8 bytes."""
  thumb = kf.get('thumbnail')
  if isinstance(thumb, Mapping) and thumb.get('rgba_zlib_b64'):
    try:
      width = int(thumb['width'])
      height = int(thumb['height'])
      raw = zlib.decompress(base64.b64decode(str(thumb['rgba_zlib_b64'])))
      if width > 0 and height > 0 and len(raw) == width * height * 4:
        return raw, width, height
    except (KeyError, TypeError, ValueError, zlib.error):
      return None

  img_b64 = kf.get('image_b64')
  if isinstance(img_b64, str) and img_b64.strip():
    try:
      from PIL import Image  # pylint: disable=g-import-not-at-top

      png_bytes = base64.b64decode(img_b64)
      with Image.open(io.BytesIO(png_bytes)) as img:
        rgba_img = img.convert('RGBA')
        return rgba_img.tobytes(), int(rgba_img.width), int(rgba_img.height)
    except (ImportError, OSError, ValueError):
      return None
  return None


def _workspace_lookat(model: mujoco.MjModel, data: mujoco.MjData) -> np.ndarray:
  """Estimates workspace center from non-background bodies."""
  pts = [
      np.asarray(data.xpos[bid], dtype=np.float64)
      for bid in range(1, model.nbody)
      if not any(
          tok in (
              mujoco.mj_id2name(model, int(mujoco.mjtObj.mjOBJ_BODY), bid) or ''
          ).lower()
          for tok in ('floor', 'wall', 'bg_')
      )
  ]
  if not pts:
    return np.asarray(model.stat.center, dtype=np.float64)
  arr = np.vstack(pts)
  return np.array(
      [
          float(np.median(arr[:, 0])),
          float(np.median(arr[:, 1])),
          float(np.median(arr[:, 2])) + 0.05,
      ],
      dtype=np.float64,
  )


def _build_quad_cameras(
    model: mujoco.MjModel, data: mujoco.MjData
) -> list[mujoco.MjvCamera]:
  """Builds 4 camera views (head/front, over-shoulder, left, right)."""
  lookat = _workspace_lookat(model, data)
  extent = max(float(model.stat.extent), 0.6)

  def _free_cam(dist_scale: float, az: float, elev: float) -> mujoco.MjvCamera:
    cam = mujoco.MjvCamera()
    cam.type = int(mujoco.mjtCamera.mjCAMERA_FREE)
    cam.lookat[:] = lookat
    cam.distance = min(1.8, max(0.55, extent * dist_scale))
    cam.azimuth = az
    cam.elevation = elev
    return cam

  def _named_or_free(
      names: Sequence[str], dist_scale: float, az: float, elev: float
  ) -> mujoco.MjvCamera:
    for name in names:
      cid = mujoco.mj_name2id(model, int(mujoco.mjtObj.mjOBJ_CAMERA), name)
      if cid >= 0:
        cam = mujoco.MjvCamera()
        cam.type = int(mujoco.mjtCamera.mjCAMERA_FIXED)
        cam.fixedcamid = int(cid)
        return cam
    return _free_cam(dist_scale, az, elev)

  return [
      _named_or_free(_HEAD_CAMERA_CANDIDATES, 0.95, 135.0, -28.0),
      _free_cam(1.05, 15.0, -38.0),
      _named_or_free(_LEFT_WRIST_CAMERA_CANDIDATES, 0.85, 55.0, -30.0),
      _named_or_free(_RIGHT_WRIST_CAMERA_CANDIDATES, 0.85, -55.0, -30.0),
  ]


def render_keyframe_thumbnails_mjrf(
    model: mujoco.MjModel,
    keyframes: Sequence[Mapping[str, Any]],
    *,
    sub_w: int = 160,
    sub_h: int = 120,
    graphics_api: str = 'default',
    software_rendering: bool = False,
) -> list[dict[str, Any]]:
  """Renders 2x2 RGBA8 keyframe thumbnails via cross-platform `mujoco.mjrf`."""
  from mujoco import mjrf  # pylint: disable=g-import-not-at-top
  from mujoco.rendering.filament import renderer  # pylint: disable=g-import-not-at-top

  api_map = {
      'default': mjrf.GraphicsApi.GRAPHICS_API_DEFAULT,
      'opengl': mjrf.GraphicsApi.GRAPHICS_API_OPENGL,
      'vulkan': mjrf.GraphicsApi.GRAPHICS_API_VULKAN,
  }
  cfg = mjrf.ContextConfig()
  cfg.graphics_api = api_map[graphics_api.strip().lower()]
  cfg.software_rendering = bool(software_rendering)

  ctx = mjrf.Context(cfg)
  filament_renderer = renderer.Renderer(ctx)
  scene = filament_renderer.scene('task_thumb')
  scene.configure_from_model(model)
  resources = mjrf.ModelResources(ctx, model)
  lights = mjrf.ModelLights(scene, resources)
  renderables = mjrf.ModelRenderables(scene, resources)

  # Hide collision-only geom groups (3..5) in keyframe thumbnails.
  vis_opt = mujoco.MjvOption()
  vis_opt.geomgroup[3:6] = 0
  lights.set_options(vis_opt)
  renderables.set_options(vis_opt)

  buf = np.empty((sub_h, sub_w, 4), dtype=np.uint8)
  filament_renderer.target(
      'thumb_out',
      buf,
      pixel_format=mjrf.PixelFormat.PIXEL_FORMAT_RGBA8,
  )

  data = mujoco.MjData(model)
  thumbnails: list[dict[str, Any]] = []
  for kf in keyframes:
    apply_keyframe(model, data, kf)
    lights.update(data)
    renderables.update(data)
    panels: list[np.ndarray] = []
    for vcam in _build_quad_cameras(model, data):
      gl_cam = mujoco.mjv_camera2GLCamera(model, data, vcam)
      filament_renderer.render(
          [renderer.View(scene='task_thumb', target='thumb_out', camera=gl_cam)]
      )
      panels.append(buf.copy())
    grid = np.concatenate(
        [
            np.concatenate([panels[0], panels[1]], axis=1),
            np.concatenate([panels[2], panels[3]], axis=1),
        ],
        axis=0,
    )
    grid[sub_h - 1 : sub_h + 1, :, :3] = 24
    grid[:, sub_w - 1 : sub_w + 1, :3] = 24
    grid[..., 3] = 255
    thumbnails.append(encode_rgba_thumbnail(grid))
  return thumbnails


# ---------------------------------------------------------------------------
# Articulated 1-DoF viewport drag helpers
# ---------------------------------------------------------------------------


def find_passive_articulated_joint(
    model: mujoco.MjModel, body_id: int
) -> dict[str, Any] | None:
  """Finds the nearest unactuated 1-DoF slide/hinge joint owning `body_id`."""
  if not (0 < body_id < model.nbody):
    return None
  actuated_jids: set[int] = set()
  joint_trntypes = (
      int(mujoco.mjtTrn.mjTRN_JOINT),
      int(mujoco.mjtTrn.mjTRN_JOINTINPARENT),
  )
  for aid in range(model.nu):
    if int(model.actuator_trntype[aid]) in joint_trntypes:
      actuated_jids.add(int(model.actuator_trnid[aid, 0]))
  # Exclude mimic/coupled joints driven by joint equalities (e.g. grippers).
  changed = True
  while changed:
    changed = False
    for eid in range(model.neq):
      if int(model.eq_type[eid]) != int(mujoco.mjtEq.mjEQ_JOINT):
        continue
      j1 = int(model.eq_obj1id[eid])
      j2 = int(model.eq_obj2id[eid])
      if j1 in actuated_jids and j2 >= 0 and j2 not in actuated_jids:
        actuated_jids.add(j2)
        changed = True
      elif j2 in actuated_jids and j1 >= 0 and j1 not in actuated_jids:
        actuated_jids.add(j1)
        changed = True

  bid = int(body_id)
  while bid > 0:
    jnum = int(model.body_jntnum[bid])
    if jnum == 1:
      jid = int(model.body_jntadr[bid])
      jtype = int(model.jnt_type[jid])
      if (
          jtype in (
              int(mujoco.mjtJoint.mjJNT_SLIDE),
              int(mujoco.mjtJoint.mjJNT_HINGE),
          )
          and jid not in actuated_jids
      ):
        bname = (
            mujoco.mj_id2name(model, int(mujoco.mjtObj.mjOBJ_BODY), bid)
            or f'body_{bid}'
        )
        jname = (
            mujoco.mj_id2name(model, int(mujoco.mjtObj.mjOBJ_JOINT), jid)
            or f'joint_{jid}'
        )
        return {
            'body_id': bid,
            'body_name': bname,
            'joint_id': jid,
            'joint_name': jname,
            'jnt_type': jtype,
            'qpos_adr': int(model.jnt_qposadr[jid]),
            'dof_adr': int(model.jnt_dofadr[jid]),
            'limited': bool(model.jnt_limited[jid]),
            'range': (
                float(model.jnt_range[jid, 0]),
                float(model.jnt_range[jid, 1]),
            ),
        }
      return None
    if jnum > 1:
      return None
    bid = int(model.body_parentid[bid])
  return None


def make_pick_ray(
    gl_cam: Any, rel_x: float, rel_y: float, aspect_ratio: float
) -> tuple[np.ndarray, np.ndarray]:
  """Builds `(ray_pos, ray_dir)` for normalized top-down viewport coords."""
  pos = np.asarray(gl_cam.pos, dtype=np.float64).copy()
  fwd = np.asarray(gl_cam.forward, dtype=np.float64)
  up = np.asarray(gl_cam.up, dtype=np.float64)
  right = np.cross(fwd, up)

  frustum_h = float(gl_cam.frustum_top) - float(gl_cam.frustum_bottom)
  fw = float(gl_cam.frustum_width)
  half_w = fw if fw != 0.0 else 0.5 * float(aspect_ratio) * frustum_h

  d_up = float(gl_cam.frustum_bottom) + (1.0 - float(rel_y)) * frustum_h
  d_right = float(gl_cam.frustum_center) + (2.0 * float(rel_x) - 1.0) * half_w

  if gl_cam.orthographic:
    ray = fwd / max(float(np.linalg.norm(fwd)), 1e-12)
    pos = pos + up * d_up + right * d_right
  else:
    ray = fwd * float(gl_cam.frustum_near) + up * d_up + right * d_right
    ray = ray / max(float(np.linalg.norm(ray)), 1e-12)
  return pos, ray


def choose_articulated_drag_plane(
    jnt_type: int,
    axis: np.ndarray,
    anchor: np.ndarray,
    grab_point: np.ndarray,
    cam_fwd: np.ndarray,
) -> tuple[np.ndarray, bool]:
  """Returns `(plane_normal, use_angular_plane)` guarded against grazing rays."""
  axis_u = np.asarray(axis, dtype=np.float64)
  axis_n = float(np.linalg.norm(axis_u))
  axis_u = axis_u / axis_n if axis_n > 1e-9 else np.array([1.0, 0.0, 0.0])
  fwd_u = np.asarray(cam_fwd, dtype=np.float64)
  fwd_n = float(np.linalg.norm(fwd_u))
  fwd_u = fwd_u / fwd_n if fwd_n > 1e-9 else np.array([0.0, 0.0, -1.0])

  if jnt_type == int(mujoco.mjtJoint.mjJNT_SLIDE):
    # Pick the plane containing `axis_u` that faces the camera most squarely.
    proj = fwd_u - float(np.dot(fwd_u, axis_u)) * axis_u
    proj_n = float(np.linalg.norm(proj))
    if proj_n > 0.15:
      return proj / proj_n, False
    return fwd_u, False

  # Hinge joint: use the rotation plane when facing the camera and off-axis;
  # otherwise fall back to a camera-facing plane for smooth grazing drags.
  r0 = np.asarray(grab_point, dtype=np.float64) - np.asarray(
      anchor, dtype=np.float64
  )
  r0_perp = r0 - float(np.dot(r0, axis_u)) * axis_u
  if (
      abs(float(np.dot(fwd_u, axis_u))) >= 0.25
      and float(np.linalg.norm(r0_perp)) > 1e-3
  ):
    return axis_u, True
  return fwd_u, False


def compute_articulated_drag_q(
    *,
    jnt_type: int,
    start_q: float,
    axis: np.ndarray,
    anchor: np.ndarray,
    grab_point: np.ndarray,
    plane_normal: np.ndarray,
    use_angular_plane: bool,
    ray_pos: np.ndarray,
    ray_dir: np.ndarray,
    cam_fwd: np.ndarray,
    limited: bool,
    q_range: tuple[float, float],
) -> float:
  """Projects a viewport drag ray onto a 1-DoF slide or hinge joint value."""
  axis_u = np.asarray(axis, dtype=np.float64)
  axis_u = axis_u / max(float(np.linalg.norm(axis_u)), 1e-12)
  normal = np.asarray(plane_normal, dtype=np.float64)
  denom = float(np.dot(ray_dir, normal))
  if abs(denom) < 0.15:
    # Grazing ray fallback: intersect a camera-facing plane at the grab point.
    normal = np.asarray(cam_fwd, dtype=np.float64)
    normal = normal / max(float(np.linalg.norm(normal)), 1e-12)
    denom = float(np.dot(ray_dir, normal))
    use_angular_plane = False
  if abs(denom) < 1e-9:
    return float(start_q)

  t = float(np.dot(grab_point - ray_pos, normal)) / denom
  if t <= 0.0:
    return float(start_q)
  hit = ray_pos + t * ray_dir

  if jnt_type == int(mujoco.mjtJoint.mjJNT_SLIDE):
    dq = float(np.dot(hit - grab_point, axis_u))
  elif use_angular_plane:
    r0 = grab_point - anchor
    r0_perp = r0 - float(np.dot(r0, axis_u)) * axis_u
    r1 = hit - anchor
    r1_perp = r1 - float(np.dot(r1, axis_u)) * axis_u
    if (
        float(np.linalg.norm(r0_perp)) <= 1e-6
        or float(np.linalg.norm(r1_perp)) <= 1e-6
    ):
      dq = 0.0
    else:
      dq = math.atan2(
          float(np.dot(np.cross(r0_perp, r1_perp), axis_u)),
          float(np.dot(r0_perp, r1_perp)),
      )
  else:
    r0 = grab_point - anchor
    r0_perp = r0 - float(np.dot(r0, axis_u)) * axis_u
    tangent = np.cross(axis_u, r0_perp)
    t_norm = float(np.linalg.norm(tangent))
    if t_norm <= 1e-6:
      tangent = np.cross(axis_u, cam_fwd)
      t_norm = float(np.linalg.norm(tangent))
    if t_norm <= 1e-6:
      dq = 0.0
    else:
      lever = max(float(np.linalg.norm(r0_perp)), 0.05)
      dq = float(np.dot(hit - grab_point, tangent / t_norm)) / lever

  q_new = float(start_q) + dq
  if limited:
    q_new = max(float(q_range[0]), min(float(q_range[1]), q_new))
  return q_new
