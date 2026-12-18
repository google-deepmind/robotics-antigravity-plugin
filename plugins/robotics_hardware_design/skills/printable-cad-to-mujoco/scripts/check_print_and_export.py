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

# /// script
# requires-python = ">=3.10"
# dependencies = [
#     "mujoco>=3.2.0",
#     "numpy>=1.24.0",
#     "scipy>=1.10.0",
#     "trimesh>=4.0.0",
# ]
# ///

"""FDM printability checker, concave convex decomposer, and MuJoCo exporter."""

from __future__ import annotations

import argparse
from collections.abc import Callable, Mapping, Sequence
import dataclasses
import importlib
import itertools
import json
import math
import pathlib
import re
import sys
from xml.etree import ElementTree

import mujoco
import numpy as np
import trimesh

_SCHEMA_VERSION = "1.0"
_VALID_UNITS = frozenset({"mm", "m"})
_ASSET_NAME_RE = re.compile(r"^[a-z][a-z0-9_]*$")
_SAFE_PREFIX_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_-]*$")
_BED_Z_TOL_MM = 0.25
_OVERHANG_BED_EXCLUDE_MM = 0.50
_MIN_HULL_VOLUME_MM3 = 1e-4
_CLOSED_PERIMETER_PLATEAU_RATIO = 0.08
_ROUND_3 = frozenset(
    "volume_mm3 extents_mm bed_contact_area_mm2 overhang_area_mm2 "
    "total_surface_area_mm2 mesh_volume_mm3 convex_hull_volume_mm3".split()
)
_ROUND_6 = frozenset(
    "overhang_area_ratio volume_excess_ratio probe_pos_m probe_radius_m "
    "initial_max_penetration_m final_probe_pos_m "
    "final_max_penetration_m".split()
)


def _to_jsonable(value: object, digits: int | None = None) -> object:
  if isinstance(value, _JsonDataclass):
    return value.to_dict()
  if isinstance(value, pathlib.Path):
    return str(value)
  if isinstance(value, (list, tuple)):
    return [_to_jsonable(item, digits) for item in value]
  if isinstance(value, float) and digits is not None:
    return round(value, digits)
  return value


class _JsonDataclass:
  """Mixin providing JSON serialization with standard per-field rounding."""

  def to_dict(self) -> dict[str, object]:
    if not dataclasses.is_dataclass(self):
      raise TypeError(f"{type(self).__name__} is not a dataclass")
    out: dict[str, object] = {}
    for f in dataclasses.fields(self):
      digits = 3 if f.name in _ROUND_3 else 6 if f.name in _ROUND_6 else None
      out[f.name] = _to_jsonable(getattr(self, f.name), digits)
    return out


@dataclasses.dataclass(frozen=True)
class Pose3D(_JsonDataclass):
  """Rigid 3D pose with position `(x, y, z)` and scalar-first quaternion."""

  pos: tuple[float, float, float]
  quat_wxyz: tuple[float, float, float, float] = (1.0, 0.0, 0.0, 0.0)


@dataclasses.dataclass(frozen=True)
class SiteSpec(_JsonDataclass):
  """Semantic grasp or functional tip site on a manipulable asset."""

  name: str
  pos: tuple[float, float, float]
  direction: tuple[float, float, float] = (0.0, 0.0, 1.0)
  radius: float = 2.0


@dataclasses.dataclass(frozen=True)
class ClearanceRole(_JsonDataclass):
  """Declared manufacturing or mating clearance annotation in millimeters."""

  feature: str
  role: str
  nominal_mm: float


@dataclasses.dataclass(frozen=True)
class ManipulationAssetBundle(_JsonDataclass):
  """Typed CAD-to-MuJoCo handoff manifest (`bundle.json`)."""

  schema_version: str
  asset_name: str
  units: str
  mass_kg: float
  print_bed_pose: Pose3D
  operational_pose: Pose3D
  visual_mesh: str
  collision_meshes: tuple[str, ...]
  grasp_sites: tuple[SiteSpec, ...]
  functional_tip_sites: tuple[SiteSpec, ...]
  clearance_roles: tuple[ClearanceRole, ...]


@dataclasses.dataclass(frozen=True)
class PrintabilityReport(_JsonDataclass):
  """Results of FDM printability checks on a triangle mesh in millimeters."""

  watertight: bool
  volume_mm3: float
  extents_mm: tuple[float, float, float]
  fits_bed: bool
  bed_mm: tuple[float, float, float]
  bed_contact_area_mm2: float
  has_flat_bed_contact: bool
  overhang_area_mm2: float
  total_surface_area_mm2: float
  overhang_area_ratio: float
  max_overhang_deg: float
  overhang_ok: bool
  passed: bool
  issues: tuple[str, ...]


@dataclasses.dataclass(frozen=True)
class ConcavityReport(_JsonDataclass):
  """Quantitative concavity and single-hull bridging risk summary."""

  mesh_volume_mm3: float
  convex_hull_volume_mm3: float
  volume_excess_ratio: float
  excess_ratio_threshold: float
  needs_decomposition: bool


@dataclasses.dataclass(frozen=True)
class CavityCheckResult(_JsonDataclass):
  """MuJoCo physics probe result verifying that an internal cavity is open."""

  mjcf_path: str
  probe_pos_m: tuple[float, float, float]
  probe_radius_m: float
  initial_contact_count: int
  initial_max_penetration_m: float
  final_probe_pos_m: tuple[float, float, float]
  final_max_penetration_m: float
  settled_without_nan: bool
  cavity_clear: bool
  issues: tuple[str, ...]


def _as_float(val: object, name: str) -> float:
  if isinstance(val, bool) or not isinstance(val, (int, float)):
    raise ValueError(f"{name} must be a finite number, got {val!r}")
  out = float(val)
  if not math.isfinite(out):
    raise ValueError(f"{name} must be finite, got {val!r}")
  return out


def _as_str(val: object, name: str) -> str:
  if not isinstance(val, str) or not val.strip():
    raise ValueError(f"{name} must be a non-empty string, got {val!r}")
  return val.strip()


def _check_units(units: object) -> str:
  val = _as_str(units, "units")
  if val not in _VALID_UNITS:
    raise ValueError(f"units must be in {sorted(_VALID_UNITS)}, got {val!r}")
  return val


def _check_asset_name(name: object) -> str:
  val = _as_str(name, "asset_name")
  if not _ASSET_NAME_RE.match(val):
    raise ValueError(f"asset_name must match [a-z][a-z0-9_]*, got {val!r}")
  return val


def _as_seq(val: object, name: str) -> Sequence[object]:
  if isinstance(val, (str, bytes)) or not isinstance(val, Sequence):
    raise ValueError(f"{name} must be a list")
  return val


def _as_floats(val: object, n: int, name: str) -> tuple[float, ...]:
  seq = _as_seq(val, name)
  if len(seq) != n:
    raise ValueError(f"{name} must have length {n}, got {len(seq)}")
  return tuple(_as_float(v, f"{name}[{i}]") for i, v in enumerate(seq))


def _as_quat(val: object, name: str) -> tuple[float, float, float, float]:
  w, x, y, z = _as_floats(val, 4, name)
  norm = math.sqrt(w * w + x * x + y * y + z * z)
  if norm <= 1e-9:
    raise ValueError(f"{name} must have non-zero norm")
  return (w / norm, x / norm, y / norm, z / norm)


def _parse_pose(raw: object, name: str) -> Pose3D:
  if not isinstance(raw, Mapping) or "pos" not in raw or "quat_wxyz" not in raw:
    raise ValueError(f"{name} requires 'pos' and 'quat_wxyz'")
  p0, p1, p2 = _as_floats(raw["pos"], 3, f"{name}.pos")
  return Pose3D((p0, p1, p2), _as_quat(raw["quat_wxyz"], f"{name}.quat_wxyz"))


def _parse_sites(
    raw: object, name: str, units: str = "mm"
) -> tuple[SiteSpec, ...]:
  """Parses a list of affordance site definitions from JSON."""
  default_r = 0.002 if units == "m" else 2.0
  sites: list[SiteSpec] = []
  for i, item in enumerate(_as_seq(raw, name)):
    lbl = f"{name}[{i}]"
    if not isinstance(item, Mapping):
      raise ValueError(f"{lbl} must be an object")
    sname = _as_str(item.get("name"), f"{lbl}.name")
    if not _ASSET_NAME_RE.match(sname):
      raise ValueError(f"{lbl}.name must match [a-z][a-z0-9_]*, got {sname!r}")
    p0, p1, p2 = _as_floats(item.get("pos"), 3, f"{lbl}.pos")
    d0, d1, d2 = _as_floats(
        item.get("direction", (0.0, 0.0, 1.0)), 3, f"{lbl}.direction"
    )
    if math.sqrt(d0 * d0 + d1 * d1 + d2 * d2) <= 1e-9:
      raise ValueError(f"{lbl}.direction must be non-zero")
    r = _as_float(item.get("radius", default_r), f"{lbl}.radius")
    if r <= 0.0:
      raise ValueError(f"{lbl}.radius must be > 0, got {r}")
    sites.append(SiteSpec(sname, (p0, p1, p2), (d0, d1, d2), r))
  return tuple(sites)


def _parse_clearances(raw: object, name: str) -> tuple[ClearanceRole, ...]:
  """Parses nominal mating clearance records from JSON."""
  roles: list[ClearanceRole] = []
  for i, item in enumerate(_as_seq(raw, name)):
    lbl = f"{name}[{i}]"
    if not isinstance(item, Mapping):
      raise ValueError(f"{lbl} must be an object")
    nom = _as_float(item.get("nominal_mm"), f"{lbl}.nominal_mm")
    if nom < 0.0:
      raise ValueError(f"{lbl}.nominal_mm must be >= 0, got {nom}")
    feat = _as_str(item.get("feature"), f"{lbl}.feature")
    role = _as_str(item.get("role"), f"{lbl}.role")
    roles.append(ClearanceRole(feat, role, nom))
  return tuple(roles)


def load_trimesh(stl_path: pathlib.Path) -> trimesh.Trimesh:
  """Loads an STL or mesh file as a single non-empty `trimesh.Trimesh`."""
  if not stl_path.is_file():
    raise FileNotFoundError(f"Mesh file not found: {stl_path}")
  loaded = trimesh.load(str(stl_path), force="mesh")
  if isinstance(loaded, trimesh.Scene):
    geoms = [
        g for g in loaded.geometry.values() if isinstance(g, trimesh.Trimesh)
    ]
    if not geoms:
      raise ValueError(f"Scene at {stl_path} contains no triangle meshes")
    loaded = trimesh.util.concatenate(geoms)
  if not isinstance(loaded, trimesh.Trimesh) or len(loaded.faces) == 0:
    raise ValueError(f"File {stl_path} did not yield a non-empty Trimesh")
  return loaded


def check_printability(
    mesh: trimesh.Trimesh,
    bed_mm: tuple[float, float, float] = (220.0, 220.0, 220.0),
    max_overhang_deg: float = 45.0,
    min_bed_contact_mm2: float = 25.0,
    max_overhang_area_ratio: float = 0.05,
) -> PrintabilityReport:
  """Audits a mesh in mm for watertightness, bed fit, contact, and overhangs."""
  if any(d <= 0.0 for d in bed_mm) or not 0.0 < max_overhang_deg < 90.0:
    raise ValueError("bed_mm must be > 0 and max_overhang_deg in (0, 90)")
  if min_bed_contact_mm2 < 0.0 or max_overhang_area_ratio < 0.0:
    raise ValueError("min_bed_contact_mm2 and max_overhang_area_ratio >= 0")

  issues: list[str] = []
  watertight = bool(mesh.is_watertight)
  signed_vol = float(mesh.volume) if len(mesh.faces) > 0 else 0.0
  vol_mm3 = signed_vol if watertight else float(abs(signed_vol))
  if not watertight:
    issues.append("Mesh is not watertight.")
  if watertight and signed_vol <= 0.0:
    issues.append(f"Mesh has inverted face winding ({signed_vol:.3f} mm^3).")
  elif vol_mm3 <= 0.0:
    issues.append("Mesh enclosed volume must be positive.")

  bounds = np.asarray(mesh.bounds, dtype=np.float64)
  ex, ey, ez = (float(v) for v in bounds[1] - bounds[0])
  bx, by, bz = bed_mm
  fits_bed = bool(
      ((ex <= bx and ey <= by) or (ey <= bx and ex <= by)) and ez <= bz
  )
  if not fits_bed:
    issues.append(f"Extents ({ex:.1f},{ey:.1f},{ez:.1f}) exceed printer bed.")

  nz = np.asarray(mesh.face_normals, dtype=np.float64)[:, 2]
  areas = np.asarray(mesh.area_faces, dtype=np.float64)
  zc = np.asarray(mesh.triangles_center, dtype=np.float64)[:, 2]
  total_area = float(np.sum(areas)) if len(areas) > 0 else 0.0
  z_min = float(bounds[0, 2])

  bed_area = float(np.sum(areas[(zc <= z_min + _BED_Z_TOL_MM) & (nz < -0.95)]))
  flat_ok = bed_area >= min_bed_contact_mm2
  if not flat_ok:
    issues.append(f"Bed contact {bed_area:.1f} < {min_bed_contact_mm2:.1f}.")

  nz_lim = -math.sin(math.radians(max_overhang_deg))
  oh_mask = (zc > z_min + _OVERHANG_BED_EXCLUDE_MM) & (nz < nz_lim)
  oh_area = float(np.sum(areas[oh_mask]))
  oh_ratio = oh_area / total_area if total_area > 0.0 else 0.0
  oh_ok = oh_ratio <= max_overhang_area_ratio
  if not oh_ok:
    issues.append(f"Overhang ratio {oh_ratio:.3f} > {max_overhang_area_ratio}.")

  passed = watertight and vol_mm3 > 0.0 and fits_bed and flat_ok and oh_ok
  return PrintabilityReport(
      watertight,
      vol_mm3,
      (ex, ey, ez),
      fits_bed,
      bed_mm,
      bed_area,
      flat_ok,
      oh_area,
      total_area,
      oh_ratio,
      max_overhang_deg,
      oh_ok,
      passed,
      tuple(issues),
  )


def _signed_volume_from_triangles(mesh: trimesh.Trimesh) -> float:
  """Computes signed mesh volume without dividing by zero on flat pieces."""
  verts = np.asarray(mesh.vertices, dtype=np.float64)
  faces = np.asarray(mesh.faces, dtype=np.int64)
  if len(verts) < 4 or len(faces) == 0:
    return 0.0
  # Translate to the first vertex for numerical stability far from the origin.
  tris = verts[faces] - verts[0]
  vol = float(np.sum(np.cross(tris[:, 0], tris[:, 1]) * tris[:, 2]) / 6.0)
  return vol if math.isfinite(vol) else 0.0


def analyze_concavity(
    mesh: trimesh.Trimesh, excess_ratio_threshold: float = 0.10
) -> ConcavityReport:
  """Measures single-hull volume inflation to detect concave bridging risk."""
  if excess_ratio_threshold < 0.0:
    raise ValueError("excess_ratio_threshold must be >= 0")
  m_vol = abs(_signed_volume_from_triangles(mesh))
  h_vol = _hull_vol(mesh)
  excess = max(0.0, (h_vol - m_vol) / m_vol) if m_vol > 0.0 else 0.0
  return ConcavityReport(
      m_vol,
      h_vol,
      excess,
      excess_ratio_threshold,
      excess > excess_ratio_threshold,
  )


def _hull_vol(mesh: trimesh.Trimesh) -> float:
  if len(mesh.vertices) < 4 or len(mesh.faces) == 0:
    return 0.0
  try:
    return abs(_signed_volume_from_triangles(mesh.convex_hull))
  except Exception:  # pylint: disable=broad-exception-caught
    return 0.0


def _split_connected_meshes(mesh: trimesh.Trimesh) -> list[trimesh.Trimesh]:
  """Splits a mesh into connected components using scipy via trimesh."""
  if len(mesh.faces) == 0:
    return []
  parts = mesh.split(only_watertight=False, repair=False, engine="scipy")
  return [p for p in parts if _hull_vol(p) > _MIN_HULL_VOLUME_MM3]


def _slice_into_components(
    mesh: trimesh.Trimesh,
    plane_normal: np.ndarray,
    plane_origin: np.ndarray,
    coplanar_tol: float,
) -> list[trimesh.Trimesh]:
  """Slices a mesh on one plane and returns non-degenerate connected parts."""
  verts = np.asarray(mesh.vertices, dtype=np.float64)
  faces = np.asarray(mesh.faces, dtype=np.int64)
  if len(faces) == 0:
    return []
  parts: list[trimesh.Trimesh] = []
  for sign in (1.0, -1.0):
    normal = sign * plane_normal
    signed = np.dot(verts - plane_origin, normal)
    keep = np.max(signed[faces], axis=1) > coplanar_tol
    if not np.any(keep):
      continue
    sliced = trimesh.intersections.slice_faces_plane(
        verts, faces[keep], normal, plane_origin
    )
    if len(sliced[1]) == 0:
      continue
    half = trimesh.Trimesh(vertices=sliced[0], faces=sliced[1], process=True)
    parts.extend(_split_connected_meshes(half))
  return parts


def _interior_feature_offsets(
    mesh: trimesh.Trimesh, axis: int, limit: int
) -> list[float]:
  """Returns top area-weighted interior face-aligned plane offsets on `axis`."""
  bounds = np.asarray(mesh.bounds, dtype=np.float64)
  lo, hi = float(bounds[0, axis]), float(bounds[1, axis])
  span = hi - lo
  if span <= 1e-4:
    return []
  aligned = (
      np.abs(np.asarray(mesh.face_normals, dtype=np.float64)[:, axis]) > 0.98
  )
  if not np.any(aligned):
    return []
  coords = np.asarray(mesh.triangles_center, dtype=np.float64)[aligned, axis]
  weights = np.asarray(mesh.area_faces, dtype=np.float64)[aligned]
  margin, step = 0.02 * span, max(span * 1e-3, 1e-3)
  buckets: dict[int, tuple[float, float]] = {}
  for c, w in zip(coords, weights, strict=True):
    if lo + margin < c < hi - margin:
      pw, pc = buckets.get(k := int(round(c / step)), (0.0, 0.0))
      buckets[k] = (pw + float(w), pc + float(c * w))
  ranked = sorted(buckets.values(), key=lambda p: p[0], reverse=True)[:limit]
  return [wc / tw for tw, wc in ranked if tw > 0.0]


def _candidate_split_planes(
    mesh: trimesh.Trimesh,
) -> list[tuple[np.ndarray, np.ndarray]]:
  """Returns axis-aligned candidate cut planes at quartiles and features."""
  bounds = np.asarray(mesh.bounds, dtype=np.float64)
  planes: list[tuple[np.ndarray, np.ndarray]] = []
  for axis in range(3):
    lo, hi = float(bounds[0, axis]), float(bounds[1, axis])
    span = hi - lo
    if span <= 1e-4:
      continue
    offsets = [lo + f * span for f in (0.25, 0.50, 0.75)]
    offsets.extend(_interior_feature_offsets(mesh, axis, limit=6))
    deduped: list[float] = []
    for c in sorted(offsets):
      if not deduped or abs(c - deduped[-1]) > 0.01 * span:
        deduped.append(c)
    e = np.eye(3, dtype=np.float64)[axis]
    planes.extend((e, e * c) for c in deduped)
  return planes


def _split_efficiency(
    piece_vol: float, children: Sequence[trimesh.Trimesh]
) -> tuple[float, float]:
  """Returns `(volume_reduction, reduction_per_added_hull)` for a split."""
  added_hulls = len(children) - 1
  if added_hulls < 1 or piece_vol <= _MIN_HULL_VOLUME_MM3:
    return 0.0, 0.0
  red = piece_vol - sum(_hull_vol(c) for c in children)
  if red <= 1e-3 * piece_vol:
    return 0.0, 0.0
  return red, red / float(added_hulls)


def _best_plane_split_for_piece(
    piece: trimesh.Trimesh, budget: int, piece_vol: float
) -> tuple[float, float, list[trimesh.Trimesh]]:
  """Finds the most hull-efficient axis-aligned plane split for `piece`."""
  tol = max(float(np.max(piece.extents)) * 1e-4, 1e-5)
  best_score, best_red, best_children = 0.0, 0.0, []
  for normal, origin in _candidate_split_planes(piece):
    children = _slice_into_components(piece, normal, origin, tol)
    if len(children) < 2 or len(children) > budget:
      continue
    red, score = _split_efficiency(piece_vol, children)
    if score > best_score:
      best_score, best_red, best_children = score, red, children
  return best_score, best_red, best_children


def _best_radial_candidate(
    target: trimesh.Trimesh,
    axis: int,
    budget: int,
    piece_vol: float,
    others: Sequence[trimesh.Trimesh] = (),
) -> tuple[float, float, list[trimesh.Trimesh]]:
  """Finds the most hull-efficient azimuthal cut around `axis` in `budget`."""
  child_budget = budget - len(others)
  if child_budget < 4:
    return 0.0, 0.0, []
  tol = max(float(np.max(target.extents)) * 1e-4, 1e-5)
  center = 0.5 * (
      np.asarray(target.bounds[0], dtype=np.float64)
      + np.asarray(target.bounds[1], dtype=np.float64)
  )
  u_ax, v_ax = [ax for ax in (0, 1, 2) if ax != axis]
  best_score, best_red, best_parts = 0.0, 0.0, []
  # Try fewer planes first so ties keep more hull budget for other cavities.
  for n_planes in (2, 3, 4):
    if 2 * n_planes > child_budget:
      continue
    parts: list[trimesh.Trimesh] = [target]
    for i in range(n_planes):
      ang = math.pi * float(i) / float(n_planes)
      normal = np.zeros(3, dtype=np.float64)
      normal[u_ax], normal[v_ax] = math.cos(ang), math.sin(ang)
      next_parts: list[trimesh.Trimesh] = []
      for p in parts:
        next_parts.extend(_slice_into_components(p, normal, center, tol))
      parts = next_parts
      if not parts:
        break
    combined = list(others) + parts
    if parts and 2 <= len(combined) <= budget:
      red, score = _split_efficiency(piece_vol, combined)
      if score > best_score:
        best_score, best_red, best_parts = score, red, combined
  return best_score, best_red, best_parts


def _best_closed_perimeter_split_for_piece(
    piece: trimesh.Trimesh, budget: int, piece_vol: float
) -> tuple[float, float, list[trimesh.Trimesh]]:
  """Breaks closed-perimeter cavities via floor + azimuthal sector cuts."""
  if budget < 4 or piece_vol <= _MIN_HULL_VOLUME_MM3:
    return 0.0, 0.0, []
  tol = max(float(np.max(piece.extents)) * 1e-4, 1e-5)
  best_score, best_red, best_split = 0.0, 0.0, []
  for axis in (2, 0, 1):
    # Option A: Direct azimuthal sector split (floorless rings/tubes).
    score, red, split = _best_radial_candidate(piece, axis, budget, piece_vol)
    if score > best_score:
      best_score, best_red, best_split = score, red, split
    # Option B: Flat interior floor/cap cut + radial split on hollow ring.
    e = np.eye(3, dtype=np.float64)[axis]
    for offset in _interior_feature_offsets(piece, axis, limit=4):
      children = _slice_into_components(piece, e, e * offset, tol)
      if not 2 <= len(children) < budget:
        continue
      ti, target_child = max(
          enumerate(children), key=lambda pair: _hull_vol(pair[1])
      )
      others = [c for i, c in enumerate(children) if i != ti]
      score, red, split = _best_radial_candidate(
          target_child, axis, budget, piece_vol, others
      )
      if score > best_score:
        best_score, best_red, best_split = score, red, split
  return best_score, best_red, best_split


def _cached_split_for_piece(
    cache: dict[int, tuple[int, float, float, list[trimesh.Trimesh]]],
    uid: int,
    piece: trimesh.Trimesh,
    budget: int,
    piece_vol: float,
    finder: Callable[
        [trimesh.Trimesh, int, float],
        tuple[float, float, list[trimesh.Trimesh]],
    ],
) -> tuple[float, float, list[trimesh.Trimesh]]:
  """Caches split results while the cached optimum remains within `budget`."""
  cached = cache.get(uid)
  if cached is not None:
    c_budget, c_score, c_red, c_split = cached
    if c_budget == budget or (
        c_budget > budget and (not c_split or len(c_split) <= budget)
    ):
      return c_score, c_red, c_split
  score, red, split = finder(piece, budget, piece_vol)
  cache[uid] = (budget, score, red, split)
  return score, red, split


def _decompose_with_plane_bsp(
    mesh: trimesh.Trimesh, max_convex_hulls: int, excess_ratio_threshold: float
) -> list[trimesh.Trimesh]:
  """Deterministically splits concave pieces by volume reduction per hull."""
  target_vol = abs(_signed_volume_from_triangles(mesh))
  max_vol = target_vol * (1.0 + excess_ratio_threshold)
  raw_pieces = _split_connected_meshes(mesh)
  if not raw_pieces:
    return [mesh.convex_hull]

  next_uid = 0
  entries: list[tuple[int, trimesh.Trimesh, float]] = []
  for piece in raw_pieces:
    entries.append((next_uid, piece, _hull_vol(piece)))
    next_uid += 1
  plane_cache: dict[int, tuple[int, float, float, list[trimesh.Trimesh]]] = {}
  closed_cache: dict[int, tuple[int, float, float, list[trimesh.Trimesh]]] = {}

  while len(entries) < max_convex_hulls:
    if target_vol > 0.0 and sum(v for _, _, v in entries) <= max_vol:
      break
    budget = max_convex_hulls - (len(entries) - 1)
    # Visit largest hulls first so exact score <= p_vol pruning skips shards.
    order = sorted(
        range(len(entries)), key=lambda i: entries[i][2], reverse=True
    )
    best_idx, best_score, best_red, best_split = -1, 0.0, 0.0, []
    for idx in order:
      uid, piece, p_vol = entries[idx]
      if p_vol <= best_score:
        break
      score, red, children = _cached_split_for_piece(
          plane_cache,
          uid,
          piece,
          budget,
          p_vol,
          _best_plane_split_for_piece,
      )
      if score > best_score:
        best_score, best_red, best_idx, best_split = score, red, idx, children
      if (
          budget >= 4
          and p_vol > best_score
          and red < _CLOSED_PERIMETER_PLATEAU_RATIO * p_vol
      ):
        score, red, split = _cached_split_for_piece(
            closed_cache,
            uid,
            piece,
            budget,
            p_vol,
            _best_closed_perimeter_split_for_piece,
        )
        if score > best_score:
          best_score, best_red, best_idx, best_split = score, red, idx, split
    if best_idx < 0 or best_red <= 0.0:
      break
    old_uid = entries[best_idx][0]
    plane_cache.pop(old_uid, None)
    closed_cache.pop(old_uid, None)
    new_entries: list[tuple[int, trimesh.Trimesh, float]] = []
    for child in best_split:
      new_entries.append((next_uid, child, _hull_vol(child)))
      next_uid += 1
    entries = entries[:best_idx] + new_entries + entries[best_idx + 1 :]

  hulls = [
      h
      for h in (piece.convex_hull for _, piece, _ in entries)
      if _hull_vol(h) > _MIN_HULL_VOLUME_MM3
  ]
  return hulls or [mesh.convex_hull]


def _scale_mesh(mesh: trimesh.Trimesh, factor: float) -> trimesh.Trimesh:
  out = mesh.copy()
  if factor != 1.0:
    out.apply_scale(factor)
  return out


def decompose_convex_hulls(
    mesh: trimesh.Trimesh,
    output_dir: pathlib.Path,
    prefix: str = "part",
    max_convex_hulls: int = 16,
    require_coacd: bool = False,
    excess_ratio_threshold: float = 0.10,
    use_coacd: bool = True,
    units: str = "mm",
) -> list[pathlib.Path]:
  """Exports convex collision hull STLs for `mesh` into `output_dir`."""
  if max_convex_hulls < 1:
    raise ValueError(f"max_convex_hulls must be >= 1, got {max_convex_hulls}")
  _check_units(units)
  if not isinstance(prefix, str) or not _SAFE_PREFIX_RE.match(prefix):
    raise ValueError(
        f"prefix must match [A-Za-z0-9][A-Za-z0-9_-]*, got {prefix!r}"
    )
  output_dir.mkdir(parents=True, exist_ok=True)

  work = _scale_mesh(mesh, 1000.0) if units == "m" else mesh
  export_scale = 0.001 if units == "m" else 1.0
  if (
      not analyze_concavity(work, excess_ratio_threshold).needs_decomposition
      or max_convex_hulls == 1
  ):
    hulls = [work.convex_hull]
  else:
    coacd_mod = None
    if use_coacd:
      try:
        coacd_mod = importlib.import_module("coacd")
      except ImportError:
        coacd_mod = None
    if coacd_mod is not None:
      raw = coacd_mod.run_coacd(
          coacd_mod.Mesh(
              np.asarray(work.vertices, dtype=np.float64),
              np.asarray(work.faces, dtype=np.int32),
          ),
          threshold=0.05,
          max_convex_hull=max_convex_hulls,
      )
      hulls = [
          h
          for v, f in raw
          if _hull_vol(h := trimesh.Trimesh(v, f, process=True).convex_hull)
          > _MIN_HULL_VOLUME_MM3
      ] or [work.convex_hull]
    elif require_coacd:
      raise RuntimeError(
          "coacd is not installed; install `coacd` or disable require_coacd."
      )
    else:
      if use_coacd:
        print(
            "Warning: coacd is not installed; using best-effort plane-BSP "
            "convex decomposition fallback. Install `coacd` (or pass "
            "--require-coacd to fail instead) for higher-fidelity hulls, and "
            "verify every cavity with --verify-cavity-probe-mm.",
            file=sys.stderr,
        )
      hulls = _decompose_with_plane_bsp(
          work, max_convex_hulls, excess_ratio_threshold
      )

  written: list[pathlib.Path] = []
  for idx, hull in enumerate(hulls):
    out_path = output_dir / f"{prefix}_col_{idx:02d}.stl"
    _scale_mesh(hull, export_scale).export(str(out_path))
    written.append(out_path)
  return written


def _prefixed_site_name(prefix: str, raw_name: str) -> str:
  return (
      raw_name if raw_name.startswith(f"{prefix}_") else f"{prefix}_{raw_name}"
  )


def validate_asset_bundle(raw: Mapping[str, object]) -> ManipulationAssetBundle:
  """Validates a raw JSON mapping against `ManipulationAssetBundle`."""
  missing = [
      f.name
      for f in dataclasses.fields(ManipulationAssetBundle)
      if f.name not in raw
  ]
  if missing:
    raise ValueError(f"Missing required bundle keys: {', '.join(missing)}")
  schema_ver = _as_str(raw["schema_version"], "schema_version")
  if schema_ver != _SCHEMA_VERSION:
    raise ValueError(f"Unsupported schema_version {schema_ver!r}")
  asset_name, units = _check_asset_name(raw["asset_name"]), _check_units(
      raw["units"]
  )
  mass_kg = _as_float(raw["mass_kg"], "mass_kg")
  if mass_kg <= 0.0:
    raise ValueError(f"mass_kg must be > 0, got {mass_kg}")
  raw_cols = _as_seq(raw["collision_meshes"], "collision_meshes")
  if not raw_cols:
    raise ValueError("collision_meshes must not be empty")
  cols = tuple(
      _as_str(x, f"collision_meshes[{i}]") for i, x in enumerate(raw_cols)
  )

  grasp = _parse_sites(raw["grasp_sites"], "grasp_sites", units=units)
  tips = _parse_sites(
      raw["functional_tip_sites"], "functional_tip_sites", units=units
  )
  seen: set[str] = set()
  for prefix, sites in (("grasp", grasp), ("tip", tips)):
    for site in sites:
      fname = _prefixed_site_name(prefix, site.name)
      if fname in seen:
        raise ValueError(f"Duplicate prefixed MJCF site name {fname!r}.")
      seen.add(fname)

  return ManipulationAssetBundle(
      schema_ver,
      asset_name,
      units,
      mass_kg,
      _parse_pose(raw["print_bed_pose"], "print_bed_pose"),
      _parse_pose(raw["operational_pose"], "operational_pose"),
      _as_str(raw["visual_mesh"], "visual_mesh"),
      cols,
      grasp,
      tips,
      _parse_clearances(raw["clearance_roles"], "clearance_roles"),
  )


_MJCF_SKELETON = (
    '<mujoco><compiler angle="radian" autolimits="true"/><asset>'
    '<material rgba="0.82 0.84 0.88 1" roughness="0.45" metallic="0.0"/>'
    '<material rgba="0.2 0.7 0.3 0.45"/>'
    '</asset><worldbody><body pos="0 0 0" quat="1 0 0 0">'
    '<geom type="mesh" group="2" contype="0" conaffinity="0" mass="0"'
    ' density="0"/></body></worldbody></mujoco>'
)
_COL_GEOM = {
    "type": "mesh",
    "group": "3",
    "contype": "1",
    "conaffinity": "1",
    "condim": "4",
    "friction": "0.6 0.005 0.0001",
    "solref": "0.004 1",
}


def generate_mjcf_snippet(
    bundle: ManipulationAssetBundle, output_xml_path: pathlib.Path
) -> pathlib.Path:
  """Writes a self-contained MuJoCo MJCF asset file (groups 2/3/4)."""
  output_xml_path.parent.mkdir(parents=True, exist_ok=True)
  scale_f = 0.001 if bundle.units == "mm" else 1.0
  scale_s = "0.001 0.001 0.001" if bundle.units == "mm" else "1 1 1"
  name, sub = bundle.asset_name, ElementTree.SubElement

  root = ElementTree.fromstring(_MJCF_SKELETON)
  root.set("model", name)
  asset = root.find("asset")
  body = root.find("worldbody/body")
  assert asset is not None and body is not None
  mats = asset.findall("material")
  mats[0].set("name", f"{name}_visual_mat")
  mats[1].set("name", f"{name}_collision_mat")
  body.set("name", name)
  vis_geom = body.find("geom")
  assert vis_geom is not None
  vis_geom.attrib.update(
      name=f"{name}_visual_geom",
      mesh=f"{name}_visual",
      material=f"{name}_visual_mat",
  )

  sub(
      asset,
      "mesh",
      name=f"{name}_visual",
      file=bundle.visual_mesh,
      scale=scale_s,
  )
  for i, col in enumerate(bundle.collision_meshes):
    sub(asset, "mesh", name=f"{name}_col_{i:02d}", file=col, scale=scale_s)

  vols = [
      max(_hull_vol(load_trimesh(p)), 0.0) if p.is_file() else 0.0
      for p in (
          pathlib.Path(r)
          if pathlib.Path(r).is_absolute()
          else output_xml_path.parent / r
          for r in bundle.collision_meshes
      )
  ]
  tot_vol = sum(vols)
  n_cols = len(bundle.collision_meshes)
  masses = (
      [bundle.mass_kg * (v / tot_vol) for v in vols]
      if tot_vol > 0.0
      else [bundle.mass_kg / float(n_cols)] * n_cols
  )
  for i, m in enumerate(masses):
    sub(
        body,
        "geom",
        {
            **_COL_GEOM,
            "name": f"{name}_col_{i:02d}_geom",
            "mesh": f"{name}_col_{i:02d}",
            "material": f"{name}_collision_mat",
            "mass": f"{max(m, 1e-6):.6f}",
        },
    )
  for prefix, sites, rgba in (
      ("grasp", bundle.grasp_sites, "0.1 0.5 0.9 0.45"),
      ("tip", bundle.functional_tip_sites, "0.95 0.45 0.1 0.45"),
  ):
    for s in sites:
      pm = tuple(c * scale_f for c in s.pos)
      dn = math.sqrt(sum(v * v for v in s.direction))
      zax = tuple(v / dn for v in s.direction) if dn > 1e-9 else (0.0, 0.0, 1.0)
      sub(
          body,
          "site",
          name=_prefixed_site_name(prefix, s.name),
          pos=f"{pm[0]:.6f} {pm[1]:.6f} {pm[2]:.6f}",
          zaxis=f"{zax[0]:.6f} {zax[1]:.6f} {zax[2]:.6f}",
          size=f"{max(s.radius * scale_f, 1e-4):.6f}",
          group="4",
          rgba=rgba,
      )

  ElementTree.indent(root, space="  ")
  xml_bytes = ElementTree.tostring(root, encoding="utf-8", xml_declaration=True)
  output_xml_path.write_bytes(xml_bytes + b"\n")
  return output_xml_path


def _compute_mjcf_min_z(mjcf_path: pathlib.Path) -> float:
  """Computes minimum world-space Z across all non-plane compiled geoms."""
  model = mujoco.MjModel.from_xml_path(str(mjcf_path))
  data = mujoco.MjData(model)
  mujoco.mj_forward(model, data)
  unit_box = np.array(list(itertools.product((-1.0, 1.0), repeat=3)))
  z_mins: list[float] = []
  for gid in range(model.ngeom):
    gt = model.geom_type[gid]
    if gt == mujoco.mjtGeom.mjGEOM_PLANE:
      continue
    pos = np.asarray(data.geom_xpos[gid], dtype=np.float64)
    rot = np.asarray(data.geom_xmat[gid], dtype=np.float64).reshape(3, 3)
    sz = np.asarray(model.geom_size[gid], dtype=np.float64)
    mid = int(model.geom_dataid[gid])
    if gt == mujoco.mjtGeom.mjGEOM_MESH and mid >= 0:
      v0, vn = int(model.mesh_vertadr[mid]), int(model.mesh_vertnum[mid])
      pts = np.asarray(model.mesh_vert[v0 : v0 + vn], dtype=np.float64)
      z_mins.append(float(np.min(((pts @ rot.T) + pos)[:, 2])))
    elif gt == mujoco.mjtGeom.mjGEOM_BOX:
      z_mins.append(float(np.min((((unit_box * sz) @ rot.T) + pos)[:, 2])))
    elif gt == mujoco.mjtGeom.mjGEOM_SPHERE:
      z_mins.append(float(pos[2] - sz[0]))
    elif gt in (mujoco.mjtGeom.mjGEOM_CAPSULE, mujoco.mjtGeom.mjGEOM_CYLINDER):
      z_mins.append(float(pos[2] - abs(rot[2, 2] * sz[1]) - sz[0]))
    else:
      z_mins.append(float(pos[2] - np.max(sz)))
  return min(z_mins) if z_mins else 0.0


def verify_mjcf_cavity_clearance(
    mjcf_path: pathlib.Path,
    probe_pos_m: tuple[float, float, float],
    probe_radius_m: float,
    settle_steps: int = 50,
    penetration_tol_m: float = 0.001,
) -> CavityCheckResult:
  """Verifies an exported MJCF cavity is open with a free MuJoCo sphere."""
  if not mjcf_path.is_file():
    raise FileNotFoundError(f"MJCF file not found: {mjcf_path}")
  if probe_radius_m <= 0.0 or settle_steps < 1:
    raise ValueError("probe_radius_m must be > 0 and settle_steps >= 1")

  spec = mujoco.MjSpec.from_file(str(mjcf_path))
  spec.option.gravity, spec.option.timestep = [0.0, 0.0, -9.81], 0.002
  spec.worldbody.add_geom(
      name="cavity_probe_floor",
      type=mujoco.mjtGeom.mjGEOM_PLANE,
      pos=[0.0, 0.0, _compute_mjcf_min_z(mjcf_path) - 0.0005],
      size=[1.0, 1.0, 0.01],
      contype=1,
      conaffinity=1,
  )
  p_body = spec.worldbody.add_body(name="cavity_probe", pos=list(probe_pos_m))
  p_body.add_freejoint(name="cavity_probe_free")
  p_body.add_geom(
      name="cavity_probe_geom",
      type=mujoco.mjtGeom.mjGEOM_SPHERE,
      size=[probe_radius_m, 0.0, 0.0],
      mass=0.02,
      contype=1,
      conaffinity=1,
  )

  model = spec.compile()
  data = mujoco.MjData(model)
  p_gid = mujoco.mj_name2id(
      model, mujoco.mjtObj.mjOBJ_GEOM, "cavity_probe_geom"
  )
  p_bid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "cavity_probe")

  def _probe_pen() -> tuple[int, float]:
    cs = [
        data.contact[i]
        for i in range(int(data.ncon))
        if p_gid in (data.contact[i].geom1, data.contact[i].geom2)
    ]
    return len(cs), max(
        (float(-c.dist) for c in cs if c.dist < 0.0), default=0.0
    )

  mujoco.mj_forward(model, data)
  init_con, init_pen = _probe_pen()
  ok_finite = True
  for _ in range(settle_steps):
    mujoco.mj_step(model, data)
    if not (np.all(np.isfinite(data.qpos)) and np.all(np.isfinite(data.qvel))):
      ok_finite = False
      break

  _, final_pen = _probe_pen()
  fx, fy, fz = (float(v) for v in data.xpos[p_bid])
  issues: list[str] = []
  if init_pen > penetration_tol_m:
    issues.append(f"Probe penetration {init_pen * 1e3:.2f} mm (bridged).")
  if not ok_finite:
    issues.append("Non-finite qpos/qvel during settling.")
  return CavityCheckResult(
      str(mjcf_path),
      probe_pos_m,
      probe_radius_m,
      init_con,
      init_pen,
      (fx, fy, fz),
      final_pen,
      ok_finite,
      not issues,
      tuple(issues),
  )


def _parse_csv_floats(raw: str, n: int, flag: str) -> tuple[float, ...]:
  parts = [p.strip() for p in raw.split(",") if p.strip()]
  if len(parts) != n:
    raise ValueError(f"{flag} expects {n} numbers, got {raw!r}")
  return tuple(float(p) for p in parts)


def run_pipeline(
    *,
    stl_path: pathlib.Path,
    out_dir: pathlib.Path,
    asset_name: str,
    mass_kg: float,
    units: str = "mm",
    bed_mm: tuple[float, float, float] = (220.0, 220.0, 220.0),
    max_overhang_deg: float = 45.0,
    max_convex_hulls: int = 16,
    require_coacd: bool = False,
    bundle_json: pathlib.Path | None = None,
    verify_cavity_probe_mm: tuple[float, float, float, float] | None = None,
    verify_cavity_probes_mm: Sequence[tuple[float, float, float, float]] = (),
) -> dict[str, object]:
  """Runs printability checks, convex decomposition, MJCF export, and probes."""
  in_bundle: ManipulationAssetBundle | None = None
  if bundle_json is not None:
    raw = json.loads(bundle_json.read_text(encoding="utf-8"))
    if not isinstance(raw, dict):
      raise ValueError(f"Bundle JSON at {bundle_json} must be a JSON object")
    in_bundle = validate_asset_bundle(raw)

  eff_name = _check_asset_name(
      in_bundle.asset_name if in_bundle else asset_name
  )
  eff_units = _check_units(in_bundle.units if in_bundle else units)
  if in_bundle is None and (not math.isfinite(mass_kg) or mass_kg <= 0.0):
    raise ValueError(f"mass_kg must be > 0, got {mass_kg}")

  mesh = load_trimesh(stl_path)
  mesh_mm = _scale_mesh(mesh, 1000.0) if eff_units == "m" else mesh
  printability = check_printability(
      mesh_mm, bed_mm=bed_mm, max_overhang_deg=max_overhang_deg
  )
  concavity = analyze_concavity(mesh_mm)

  out_dir.mkdir(parents=True, exist_ok=True)
  visual_dst = out_dir / f"{eff_name}_visual.stl"
  mesh.export(str(visual_dst))
  hulls = decompose_convex_hulls(
      mesh,
      out_dir / "hulls",
      prefix=eff_name,
      max_convex_hulls=max_convex_hulls,
      require_coacd=require_coacd,
      units=eff_units,
  )
  rel_hulls = tuple(p.relative_to(out_dir).as_posix() for p in hulls)
  if in_bundle is not None:
    bundle = dataclasses.replace(
        in_bundle, visual_mesh=visual_dst.name, collision_meshes=rel_hulls
    )
  else:
    id_pose = Pose3D((0.0, 0.0, 0.0))
    bundle = ManipulationAssetBundle(
        _SCHEMA_VERSION,
        eff_name,
        eff_units,
        mass_kg,
        id_pose,
        id_pose,
        visual_dst.name,
        rel_hulls,
        (),
        (),
        (),
    )
  bundle_out = out_dir / "bundle.json"
  bundle_out.write_text(
      json.dumps(bundle.to_dict(), indent=2) + "\n", encoding="utf-8"
  )
  xml_out = generate_mjcf_snippet(bundle, out_dir / f"{bundle.asset_name}.xml")

  probes: list[tuple[float, float, float, float]] = []
  if verify_cavity_probe_mm is not None:
    probes.append(verify_cavity_probe_mm)
  probes.extend(verify_cavity_probes_mm)
  cavity_results = [
      verify_mjcf_cavity_clearance(
          xml_out, (px * 0.001, py * 0.001, pz * 0.001), pr * 0.001
      )
      for px, py, pz, pr in probes
  ]
  primary_cavity: CavityCheckResult | None = next(
      (c for c in cavity_results if not c.cavity_clear),
      cavity_results[0] if cavity_results else None,
  )
  return {
      "passed": (
          printability.passed and all(c.cavity_clear for c in cavity_results)
      ),
      "bundle_path": str(bundle_out),
      "mjcf_path": str(xml_out),
      "collision_hull_count": len(hulls),
      "printability": printability.to_dict(),
      "concavity": concavity.to_dict(),
      "cavity_check": primary_cavity.to_dict() if primary_cavity else None,
      "cavity_checks": [c.to_dict() for c in cavity_results],
  }


def build_arg_parser() -> argparse.ArgumentParser:
  """Constructs the CLI argument parser."""
  p = argparse.ArgumentParser(description="FDM check, hulls, and MuJoCo MJCF.")
  p.add_argument("--stl", type=pathlib.Path, required=True)
  p.add_argument("--out-dir", type=pathlib.Path, required=True)
  p.add_argument("--asset-name", default="printable_part")
  p.add_argument("--mass-kg", type=float, default=0.1)
  p.add_argument("--units", choices=("mm", "m"), default="mm")
  p.add_argument("--bed-mm", default="220,220,220")
  p.add_argument("--max-overhang-deg", type=float, default=45.0)
  p.add_argument("--max-convex-hulls", type=int, default=16)
  p.add_argument("--require-coacd", action="store_true")
  p.add_argument("--bundle-json", type=pathlib.Path)
  p.add_argument(
      "--verify-cavity-probe-mm",
      action="append",
      help=(
          "Repeatable cavity sphere probe 'x,y,z,r' in mm. Use '=' syntax for"
          " negative coordinates (e.g. --verify-cavity-probe-mm=-60,0,54,10)."
      ),
  )
  p.add_argument("--json-out", type=pathlib.Path)
  return p


def main(argv: Sequence[str] | None = None) -> int:
  """CLI entry point returning 0 on pass and 1 on check failure."""
  args = build_arg_parser().parse_args(argv)
  bx, by, bz = _parse_csv_floats(args.bed_mm, 3, "--bed-mm")
  probes: list[tuple[float, float, float, float]] = []
  for raw_probe in args.verify_cavity_probe_mm or ():
    p0, p1, p2, p3 = _parse_csv_floats(
        raw_probe, 4, "--verify-cavity-probe-mm"
    )
    probes.append((p0, p1, p2, p3))
  report = run_pipeline(
      stl_path=args.stl,
      out_dir=args.out_dir,
      asset_name=args.asset_name,
      mass_kg=args.mass_kg,
      units=args.units,
      bed_mm=(bx, by, bz),
      max_overhang_deg=args.max_overhang_deg,
      max_convex_hulls=args.max_convex_hulls,
      require_coacd=bool(args.require_coacd),
      bundle_json=args.bundle_json,
      verify_cavity_probe_mm=probes[0] if len(probes) == 1 else None,
      verify_cavity_probes_mm=tuple(probes) if len(probes) > 1 else (),
  )
  rendered = json.dumps(report, indent=2)
  if args.json_out is not None:
    args.json_out.parent.mkdir(parents=True, exist_ok=True)
    args.json_out.write_text(rendered + "\n", encoding="utf-8")
  print(rendered)
  return 0 if bool(report["passed"]) else 1


if __name__ == "__main__":
  sys.exit(main())
