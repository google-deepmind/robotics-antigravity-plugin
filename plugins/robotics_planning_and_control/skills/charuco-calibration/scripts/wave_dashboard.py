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
#     "numpy",
#     "opencv-contrib-python-headless>=4.7",
# ]
# ///
"""Live HTTP dashboard and next-view guidance planner for `wave-calibrate`.

Zero external web dependencies: uses Python stdlib `http.server`, `cv2`, and
`numpy` to stream the live camera feed, display captured view validity and
coverage, and project a 3D perspective target wireframe showing where to move
and tilt the ChArUco board next.

Run standalone interactive simulator demo:
  python3 wave_dashboard.py --demo --host 0.0.0.0 --port 8765
"""

from __future__ import annotations

import argparse
from collections.abc import Callable, Collection, Mapping, Sequence
from dataclasses import dataclass, field
import http
import http.server
import ipaddress
import json
import math
import os
import pathlib
import socket
import sys
import tempfile
import threading
import time
from typing import Any
import urllib.parse
import uuid

import cv2
import numpy as np

_SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
if _SCRIPT_DIR not in sys.path:
  sys.path.insert(0, _SCRIPT_DIR)

import charuco_lib as clib  # pylint: disable=g-import-not-at-top

DEFAULT_DASHBOARD_HOST = "127.0.0.1"
DEFAULT_DASHBOARD_PORT = 8765
DEFAULT_TARGET_VIEWS = 12
DEFAULT_MIN_CONVERGE_VIEWS = 10
DEFAULT_MIN_COVERAGE = 0.90
DEFAULT_MAX_RMSE_PX = 1.0
DEFAULT_MIN_SHARPNESS = 40.0
DEFAULT_MIN_CENTER_SHIFT_PX = 35.0
DEFAULT_MAX_DURATION_S = 600.0
K_STABILITY_MAX_DF_PCT = 0.5
K_STABILITY_MAX_DC_PX = 1.5
GRID_COLS = 6
GRID_ROWS = 4
TILT_BUCKETS = ("flat", "left", "right", "up", "down")
SCALE_BUCKETS = ("near", "mid", "far")
_FLAT_TILT_MAX_DEG = 16.0
_TARGET_TILT_DEG = 32.0

# Guided target-gating tolerances.
GUIDED_MAX_POS_ERR_NORM = 0.11
GUIDED_MAX_TILT_ERR_DEG = 16.0
GUIDED_MAX_TILT_ERR_UNCAL_DEG = 24.0
GUIDED_SCALE_RATIO_MIN = 0.40
GUIDED_SCALE_RATIO_MAX = 2.50
GUIDED_DWELL_S = 0.30
GUIDED_MIN_STEADY_FRAMES = 3
GUIDED_MAX_MOTION_PX = 12.0
EARLY_K_MIN_VIEWS = 4

# 15 well-spaced spatial zones in normalized image coordinates (u, v), ordered
# clockwise around the perimeter then inner ring for smooth hand sweeps.
# Adjacent zones sit > 80 px apart on 640x480 so target_views >= 12 always has
# plenty of distinct candidates well past `min_center_shift_px`.
_SPATIAL_ZONES: tuple[tuple[str, str, float, float, bool], ...] = (
    ("top-center", "top edge", 0.50, 0.22, True),
    ("top-right", "top-right corner", 0.78, 0.24, True),
    ("right", "right edge", 0.80, 0.50, True),
    ("bottom-right", "bottom-right corner", 0.78, 0.76, True),
    ("bottom-center", "bottom edge", 0.50, 0.78, True),
    ("bottom-left", "bottom-left corner", 0.22, 0.76, True),
    ("left", "left edge", 0.20, 0.50, True),
    ("top-left", "top-left corner", 0.22, 0.24, True),
    ("upper-left-mid", "upper-left area", 0.36, 0.33, False),
    ("upper-right-mid", "upper-right area", 0.64, 0.33, False),
    ("mid-right", "right-center area", 0.66, 0.50, False),
    ("lower-right-mid", "lower-right area", 0.64, 0.67, False),
    ("lower-left-mid", "lower-left area", 0.36, 0.67, False),
    ("mid-left", "left-center area", 0.34, 0.50, False),
    ("center", "center", 0.50, 0.50, False),
)

# (bucket, rvec_rad, human_action)
_TILT_PROFILES: tuple[tuple[str, tuple[float, float, float], str], ...] = (
    ("flat", (0.0, 0.0, 0.0), "keep flat facing the camera"),
    (
        "left",
        (0.0, math.radians(_TARGET_TILT_DEG), 0.0),
        f"angle board left (~{int(_TARGET_TILT_DEG)}°)",
    ),
    (
        "right",
        (0.0, -math.radians(_TARGET_TILT_DEG), 0.0),
        f"angle board right (~{int(_TARGET_TILT_DEG)}°)",
    ),
    (
        "up",
        (-math.radians(_TARGET_TILT_DEG - 2.0), 0.0, 0.0),
        f"tilt board up (~{int(_TARGET_TILT_DEG - 2)}°)",
    ),
    (
        "down",
        (math.radians(_TARGET_TILT_DEG - 2.0), 0.0, 0.0),
        f"tilt board down (~{int(_TARGET_TILT_DEG - 2)}°)",
    ),
)

# (scale_bucket, apparent_width_fraction, human_hint)
_SCALE_PROFILES: tuple[tuple[str, float, str], ...] = (
    ("mid", 0.34, ""),
    ("near", 0.44, "move slightly closer"),
    ("far", 0.25, "move slightly farther"),
)

# Minimum-effort continuous calibration tour (12 ergonomic stops):
#   Stop 0:      Anchor (center, flat, mid)
#   Stops 1..8:  One clockwise perimeter ring at constant mid depth with smooth
#                inward tilts (<=30 deg wrist delta/step, zero 60 deg flips).
#   Stops 9..11: Smooth near/far interior refinement (only if K not yet stable).
# (zone_id, label, u, v, is_edge, rvec_deg, tilt_action, scale, w_frac, s_hint)
_GUIDED_TOUR_STOPS: tuple[
    tuple[str, str, float, float, bool, tuple[float, float, float], str, str, float, str],
    ...,
] = (
    ("center", "center", 0.50, 0.50, False, (0.0, 0.0, 0.0), "keep flat facing the camera", "mid", 0.34, ""),
    ("top-center", "top edge", 0.50, 0.22, True, (34.0, 6.0, 0.0), "tilt board down (~34°)", "mid", 0.35, ""),
    ("top-right", "top-right corner", 0.78, 0.24, True, (24.0, 26.0, -8.0), "tilt slightly down-left (~34°)", "mid", 0.34, ""),
    ("right", "right edge", 0.80, 0.50, True, (0.0, 34.0, 0.0), "angle board left (~34°)", "mid", 0.34, ""),
    ("bottom-right", "bottom-right corner", 0.78, 0.76, True, (-24.0, 26.0, 8.0), "tilt slightly up-left (~34°)", "mid", 0.34, ""),
    ("bottom-center", "bottom edge", 0.50, 0.78, True, (-34.0, 0.0, 8.0), "tilt board up (~34°)", "mid", 0.34, ""),
    ("bottom-left", "bottom-left corner", 0.22, 0.76, True, (-24.0, -26.0, 10.0), "tilt slightly up-right (~34°)", "mid", 0.32, ""),
    ("left", "left edge", 0.20, 0.50, True, (-10.0, -32.0, 6.0), "angle board right (~33°)", "mid", 0.32, ""),
    ("top-left", "top-left corner", 0.22, 0.24, True, (10.0, -30.0, -8.0), "tilt slightly down-right (~32°)", "mid", 0.32, ""),
    ("mid-left", "left-center area", 0.38, 0.50, False, (-24.0, 10.0, 8.0), "tilt slightly up-left (~26°)", "near", 0.44, "move slightly closer"),
    ("lower-right-mid", "lower-right area", 0.62, 0.64, False, (20.0, -10.0, -8.0), "tilt slightly down-right (~22°)", "far", 0.25, "move slightly farther"),
    ("upper-right-mid", "upper-right area", 0.62, 0.36, False, (-18.0, -14.0, 8.0), "tilt slightly up-right (~23°)", "far", 0.25, "stay slightly farther"),
)

_SCALE_ORDER = {"far": 0, "mid": 1, "near": 2}


def estimate_approx_intrinsics(
    img_wh: tuple[int, int],
) -> tuple[np.ndarray, np.ndarray]:
  """Builds a rough pinhole (K, D) for real-time tilt estimation before solve."""
  w, h = float(max(img_wh[0], 1)), float(max(img_wh[1], 1))
  f = 0.85 * max(w, h)
  k = np.array([[f, 0.0, 0.5 * w], [0.0, f, 0.5 * h], [0.0, 0.0, 1.0]])
  return k, np.zeros(5, dtype=np.float64)


def _board_outer_obj_points(spec: clib.CharucoBoardSpec) -> np.ndarray:
  bw, bh = spec.physical_size_m
  return np.array(
      [[0.0, 0.0, 0.0], [bw, 0.0, 0.0], [bw, bh, 0.0], [0.0, bh, 0.0]],
      dtype=np.float64,
  )


def _polygon_area_px(pts: np.ndarray) -> float:
  if pts.shape[0] < 3:
    return 0.0
  x = pts[:, 0]
  y = pts[:, 1]
  return 0.5 * abs(float(np.dot(x, np.roll(y, -1)) - np.dot(y, np.roll(x, -1))))


def classify_board_pose(
    t_cam_board: np.ndarray | None,
    spec: clib.CharucoBoardSpec,
    k_mat: np.ndarray,
    dist: np.ndarray,
    img_wh: tuple[int, int],
    fallback_corners_px: np.ndarray | None = None,
) -> dict[str, Any]:
  """Classifies board orientation (tilt bucket) and apparent distance scale."""
  w, h = float(max(img_wh[0], 1)), float(max(img_wh[1], 1))
  tilt_deg: float | None = None
  tilt_bucket: str | None = None
  normal_toward_cam: list[float] | None = None
  quad_px: list[list[float]] | None = None
  area_frac: float | None = None

  if t_cam_board is not None:
    n_cam = np.asarray(t_cam_board[:3, 2], dtype=np.float64).copy()
    # Orient normal toward the camera (z <= 0 in OpenCV camera frame).
    if n_cam[2] > 0.0:
      n_cam = -n_cam
    n_norm = float(np.linalg.norm(n_cam))
    if n_norm > 1e-9:
      n_cam /= n_norm
    cos_t = float(np.clip(-n_cam[2], 0.0, 1.0))
    tilt_deg = float(math.degrees(math.acos(cos_t)))
    normal_toward_cam = [float(n_cam[0]), float(n_cam[1]), float(n_cam[2])]
    if tilt_deg < _FLAT_TILT_MAX_DEG:
      tilt_bucket = "flat"
    elif abs(float(n_cam[0])) >= abs(float(n_cam[1])):
      tilt_bucket = "right" if n_cam[0] > 0.0 else "left"
    else:
      tilt_bucket = "down" if n_cam[1] > 0.0 else "up"

    outer_obj = _board_outer_obj_points(spec)
    rv, tv = clib.rvec_tvec_from_se3(t_cam_board)
    proj, _ = cv2.projectPoints(outer_obj, rv, tv, k_mat, dist)
    q = proj.reshape(-1, 2)
    quad_px = [[float(p[0]), float(p[1])] for p in q]
    area_frac = _polygon_area_px(q) / max(w * h, 1.0)
  elif fallback_corners_px is not None and len(fallback_corners_px) >= 4:
    pts = np.asarray(fallback_corners_px, dtype=np.float64).reshape(-1, 2)
    span_w = float(np.max(pts[:, 0]) - np.min(pts[:, 0]))
    span_h = float(np.max(pts[:, 1]) - np.min(pts[:, 1]))
    area_frac = (span_w * span_h) / max(w * h, 1.0)

  scale_bucket: str | None = None
  if area_frac is not None:
    if area_frac < 0.075:
      scale_bucket = "far"
    elif area_frac > 0.165:
      scale_bucket = "near"
    else:
      scale_bucket = "mid"

  return {
      "tilt_deg": None if tilt_deg is None else round(tilt_deg, 1),
      "tilt_bucket": tilt_bucket,
      "normal_toward_cam": normal_toward_cam,
      "scale_bucket": scale_bucket,
      "area_frac": None if area_frac is None else round(area_frac, 4),
      "quad_px": quad_px,
  }


def _build_target_pose(
    spec: clib.CharucoBoardSpec,
    k_mat: np.ndarray,
    img_wh: tuple[int, int],
    u_norm: float,
    v_norm: float,
    rvec_rad: tuple[float, float, float],
    width_frac: float,
) -> np.ndarray:
  """Constructs a 3D `T_cam_board` placing the board at (u_norm, v_norm)."""
  w, h = float(img_wh[0]), float(img_wh[1])
  bw, bh = spec.physical_size_m
  fx, fy = float(k_mat[0, 0]), float(k_mat[1, 1])
  cx, cy = float(k_mat[0, 2]), float(k_mat[1, 2])
  z = float(np.clip(bw * fx / max(width_frac * w, 1.0), 0.22, 2.5))
  u_px, v_px = u_norm * w, v_norm * h
  p_center = np.array([(u_px - cx) * z / fx, (v_px - cy) * z / fy, z])
  r_mat, _ = cv2.Rodrigues(np.asarray(rvec_rad, dtype=np.float64).reshape(3, 1))
  c_board = np.array([0.5 * bw, 0.5 * bh, 0.0], dtype=np.float64)
  t_vec = p_center - r_mat @ c_board
  return clib.make_se3(r_mat, t_vec)


def _project_wireframe(
    t_cb: np.ndarray,
    spec: clib.CharucoBoardSpec,
    k_mat: np.ndarray,
    dist: np.ndarray,
) -> tuple[list[list[float]], list[list[list[float]]], list[list[float]]]:
  """Projects outer quad, inner grid lines, and a 3D normal arrow for UI."""
  bw, bh = spec.physical_size_m
  rv, tv = clib.rvec_tvec_from_se3(t_cb)
  outer = _board_outer_obj_points(spec)
  q_px = cv2.projectPoints(outer, rv, tv, k_mat, dist)[0].reshape(-1, 2)
  quad = [[round(float(p[0]), 1), round(float(p[1]), 1)] for p in q_px]

  # Lightweight 3x2 internal reference lines so perspective tilt reads clearly.
  grid_lines: list[list[list[float]]] = []
  seg_pts: list[np.ndarray] = []
  for frac in (1.0 / 3.0, 2.0 / 3.0):
    seg_pts.append(np.array([bw * frac, 0.0, 0.0]))
    seg_pts.append(np.array([bw * frac, bh, 0.0]))
  seg_pts.append(np.array([0.0, bh * 0.5, 0.0]))
  seg_pts.append(np.array([bw, bh * 0.5, 0.0]))
  proj_g = cv2.projectPoints(
      np.asarray(seg_pts, dtype=np.float64), rv, tv, k_mat, dist
  )[0].reshape(-1, 2)
  for idx in range(0, len(proj_g), 2):
    grid_lines.append([
        [round(float(proj_g[idx, 0]), 1), round(float(proj_g[idx, 1]), 1)],
        [
            round(float(proj_g[idx + 1, 0]), 1),
            round(float(proj_g[idx + 1, 1]), 1),
        ],
    ])

  # Short 3D normal arrow emerging toward the camera from the board center.
  n_len = 0.28 * min(bw, bh)
  c0 = np.array([0.5 * bw, 0.5 * bh, 0.0], dtype=np.float64)
  # Board +Z points into scene when R=I, so -Z emerges toward the camera.
  c1 = np.array([0.5 * bw, 0.5 * bh, -n_len], dtype=np.float64)
  proj_n = cv2.projectPoints(np.vstack([c0, c1]), rv, tv, k_mat, dist)[
      0
  ].reshape(-1, 2)
  normal_arrow = [
      [round(float(proj_n[0, 0]), 1), round(float(proj_n[0, 1]), 1)],
      [round(float(proj_n[1, 0]), 1), round(float(proj_n[1, 1]), 1)],
  ]
  return quad, grid_lines, normal_arrow


def try_solve_live_intrinsics(
    accepted: Sequence[clib.DetectionResult],
    spec: clib.CharucoBoardSpec,
    img_wh: tuple[int, int],
    *,
    prior_k: np.ndarray | None = None,
    tilted_view_count: int | None = None,
) -> dict[str, Any] | None:
  """Solves live (K, D) as early as 4 views (with >=2 tilted) or >=5 views."""
  n_views = len(accepted)
  if n_views < EARLY_K_MIN_VIEWS:
    return None
  if (
      n_views == EARLY_K_MIN_VIEWS
      and tilted_view_count is not None
      and tilted_view_count < 2
  ):
    return None
  try:
    cal = clib.calibrate_intrinsics_from_detections(
        accepted, spec, img_wh, prior_k=prior_k
    )
  except Exception:  # pylint: disable=broad-exception-caught
    return None
  k_mat = np.asarray(cal["K"], dtype=np.float64)
  fx, fy = float(k_mat[0, 0]), float(k_mat[1, 1])
  rmse = float(cal.get("reproj_rmse_px", float("inf")))
  max_dim = float(max(img_wh[0], img_wh[1], 1))
  if not (math.isfinite(fx) and math.isfinite(fy) and fx > 0.0 and fy > 0.0):
    return None
  if n_views == EARLY_K_MIN_VIEWS:
    # Guard early 4-view solves against degenerate focal length / aspect ratio.
    aspect = fx / max(fy, 1e-6)
    if (
        fx < 0.20 * max_dim
        or fx > 4.0 * max_dim
        or fy < 0.20 * max_dim
        or fy > 4.0 * max_dim
        or aspect < 0.5
        or aspect > 2.0
        or rmse > 5.0
    ):
      return None
  return cal


def reproject_guidance_pose(
    guidance: Mapping[str, Any],
    spec: clib.CharucoBoardSpec,
    k_mat: np.ndarray,
    dist: np.ndarray,
    img_wh: tuple[int, int],
) -> dict[str, Any]:
  """Reprojects an existing guidance target with updated (K, D) without jumping zones."""
  out = dict(guidance)
  w, h = int(img_wh[0]), int(img_wh[1])
  u_n = float(out.get("zone_u_norm", out.get("u_norm", 0.5)))
  v_n = float(out.get("zone_v_norm", out.get("v_norm", 0.5)))
  rvec_raw = out.get("rvec_rad") or [0.0, 0.0, 0.0]
  rvec_rad = (float(rvec_raw[0]), float(rvec_raw[1]), float(rvec_raw[2]))
  w_frac = float(out.get("width_frac", 0.34))
  t_cb = _build_target_pose(spec, k_mat, (w, h), u_n, v_n, rvec_rad, w_frac)
  all_obj = spec.corner_obj_points()
  rv, tv = clib.rvec_tvec_from_se3(t_cb)
  pts_px = cv2.projectPoints(all_obj, rv, tv, k_mat, dist)[0].reshape(-1, 2)
  ctr = np.mean(pts_px, axis=0)
  pose_cls = classify_board_pose(t_cb, spec, k_mat, dist, (w, h))
  quad, grid_lines, normal_arrow = _project_wireframe(t_cb, spec, k_mat, dist)
  out.update({
      "u_norm": round(float(ctr[0] / max(w, 1)), 4),
      "v_norm": round(float(ctr[1] / max(h, 1)), 4),
      "center_px": [round(float(ctr[0]), 1), round(float(ctr[1]), 1)],
      "target_cell": [
          int(np.clip(ctr[0] / max(w, 1) * GRID_COLS, 0, GRID_COLS - 1)),
          int(np.clip(ctr[1] / max(h, 1) * GRID_ROWS, 0, GRID_ROWS - 1)),
      ],
      "tilt_deg": pose_cls["tilt_deg"],
      "quad_px": quad,
      "grid_lines_px": grid_lines,
      "normal_arrow_px": normal_arrow,
      "normal_toward_cam": pose_cls["normal_toward_cam"],
      "area_frac": pose_cls["area_frac"],
      "t_cam_board": t_cb.tolist(),
  })
  return out


def compute_k_stability(
    prev_cal: Mapping[str, Any] | None,
    curr_cal: Mapping[str, Any] | None,
    *,
    max_df_pct: float = K_STABILITY_MAX_DF_PCT,
    max_dc_px: float = K_STABILITY_MAX_DC_PX,
) -> dict[str, Any]:
  """Checks whether fitted camera intrinsics K have stabilized across solves."""
  if (
      prev_cal is None
      or curr_cal is None
      or "K" not in prev_cal
      or "K" not in curr_cal
  ):
    return {
        "stable": False,
        "dfx_pct": None,
        "dfy_pct": None,
        "dcx_px": None,
        "dcy_px": None,
        "max_df_pct": round(float(max_df_pct), 2),
        "max_dc_px": round(float(max_dc_px), 2),
    }
  k_prev = np.asarray(prev_cal["K"], dtype=np.float64).reshape(3, 3)
  k_curr = np.asarray(curr_cal["K"], dtype=np.float64).reshape(3, 3)
  dfx_pct = (
      100.0
      * abs(float(k_curr[0, 0] - k_prev[0, 0]))
      / max(abs(float(k_prev[0, 0])), 1e-6)
  )
  dfy_pct = (
      100.0
      * abs(float(k_curr[1, 1] - k_prev[1, 1]))
      / max(abs(float(k_prev[1, 1])), 1e-6)
  )
  dcx_px = abs(float(k_curr[0, 2] - k_prev[0, 2]))
  dcy_px = abs(float(k_curr[1, 2] - k_prev[1, 2]))
  stable = bool(
      dfx_pct < float(max_df_pct)
      and dfy_pct < float(max_df_pct)
      and dcx_px < float(max_dc_px)
      and dcy_px < float(max_dc_px)
  )
  return {
      "stable": stable,
      "dfx_pct": round(dfx_pct, 2),
      "dfy_pct": round(dfy_pct, 2),
      "dcx_px": round(dcx_px, 2),
      "dcy_px": round(dcy_px, 2),
      "max_df_pct": round(float(max_df_pct), 2),
      "max_dc_px": round(float(max_dc_px), 2),
  }


def check_wave_convergence(
    cal: Mapping[str, Any] | None,
    prev_cal: Mapping[str, Any] | None,
    n_views: int,
    tilt_counts: Mapping[str, int] | None,
    scale_counts: Mapping[str, int] | None,
    *,
    target_views: int = DEFAULT_TARGET_VIEWS,
    min_coverage: float = DEFAULT_MIN_COVERAGE,
    max_rmse_px: float = DEFAULT_MAX_RMSE_PX,
    min_converge_views: int = DEFAULT_MIN_CONVERGE_VIEWS,
    guided: bool = True,
) -> dict[str, Any]:
  """Evaluates coverage, RMSE, pose diversity, and K-stability convergence."""
  stability = compute_k_stability(prev_cal, cal)
  t_counts = tilt_counts or {}
  s_counts = scale_counts or {}
  all_tilts_ok = all(
      int(t_counts.get(k, 0)) >= 1 for k in ("left", "right", "up", "down")
  )
  depth_buckets_hit = sum(
      1 for k in SCALE_BUCKETS if int(s_counts.get(k, 0)) >= 1
  )
  multi_depth_ok = depth_buckets_hit >= 2

  if cal is None:
    return {
        "converged": False,
        "reason": "waiting_for_solve",
        "all_tilts_ok": all_tilts_ok,
        "multi_depth_ok": multi_depth_ok,
        "k_stability": stability,
    }

  cov_ok = float(cal.get("grid_coverage", 0.0)) >= float(min_coverage)
  rmse_ok = float(cal.get("reproj_rmse_px", float("inf"))) <= float(max_rmse_px)
  base_ok = bool(cov_ok and rmse_ok)
  min_early = min(int(target_views), int(min_converge_views))

  if not guided:
    converged = bool(base_ok and int(n_views) >= int(target_views))
    reason = "converged_free_wave" if converged else "collecting"
  else:
    if (
        base_ok
        and int(n_views) >= min_early
        and all_tilts_ok
        and multi_depth_ok
        and stability["stable"]
    ):
      converged = True
      reason = "converged_stable"
    elif (
        base_ok
        and int(n_views) >= int(target_views)
        and (stability["stable"] or int(n_views) >= int(target_views) + 2)
    ):
      converged = True
      reason = "converged_target"
    else:
      converged = False
      reason = "collecting"

  return {
      "converged": converged,
      "reason": reason,
      "all_tilts_ok": all_tilts_ok,
      "multi_depth_ok": multi_depth_ok,
      "k_stability": stability,
  }


def _normal_angle_deg(
    n_a: Sequence[float] | None, n_b: Sequence[float] | None
) -> float:
  if n_a is None or n_b is None:
    return 0.0
  dot = float(
      np.clip(
          np.dot(
              np.asarray(n_a, dtype=np.float64),
              np.asarray(n_b, dtype=np.float64),
          ),
          -1.0,
          1.0,
      )
  )
  return float(math.degrees(math.acos(dot)))


def suggest_next_pose(
    spec: clib.CharucoBoardSpec,
    img_wh: tuple[int, int],
    grid_counts: np.ndarray,
    accepted_centers: Sequence[np.ndarray],
    tilt_counts: Mapping[str, int],
    scale_counts: Mapping[str, int],
    *,
    k_mat: np.ndarray | None = None,
    dist: np.ndarray | None = None,
    min_center_shift_px: float = DEFAULT_MIN_CENTER_SHIFT_PX,
    views_accepted: int = 0,
    target_views: int = DEFAULT_TARGET_VIEWS,
    min_coverage: float = DEFAULT_MIN_COVERAGE,
    skipped_targets: Collection[tuple[str, str]] | None = None,
    skipped_zones: Collection[str] | None = None,
    reference_center_px: Sequence[float] | np.ndarray | None = None,
    last_tour_idx: int | None = None,
    last_normal: Sequence[float] | None = None,
    last_scale_bucket: str | None = None,
    prefer_adjacent_tour: bool = True,
) -> dict[str, Any]:
  """Computes the minimum-effort next board placement & tilt for calibration.

  Follows a smooth 12-stop ergonomic tour (center anchor -> clockwise perimeter
  loop with gentle inward tilts and a single mid->far depth shift -> optional
  inward near-depth refinement), dynamically skipping satisfied stops and
  falling back to joint info-gain minus (2D + 3D tilt + depth) effort cost.
  """
  w, h = int(img_wh[0]), int(img_wh[1])
  diag = max(math.hypot(float(w), float(h)), 1.0)
  if k_mat is None:
    k_use, d_use = estimate_approx_intrinsics((w, h))
  else:
    k_use = np.asarray(k_mat, dtype=np.float64).reshape(3, 3)
    d_use = (
        np.zeros(5, dtype=np.float64)
        if dist is None
        else np.asarray(dist, dtype=np.float64).reshape(-1)
    )
  counts = np.asarray(grid_counts, dtype=np.float64).reshape(
      GRID_ROWS, GRID_COLS
  )
  cur_log_cov = float(np.sum(np.log1p(counts)))
  all_obj = spec.corner_obj_points()
  outer_obj = _board_outer_obj_points(spec)
  margin_px = 0.03 * min(w, h)
  total_tilted = sum(
      int(tilt_counts.get(k, 0)) for k in TILT_BUCKETS if k != "flat"
  )
  n_flat = int(tilt_counts.get("flat", 0))
  skip_pairs = set(skipped_targets or ())
  skip_zone_set = set(skipped_zones or ())

  # Reference pose for smooth-sweep continuity.
  ref_ctr: np.ndarray | None = None
  if reference_center_px is not None:
    ref_ctr = np.asarray(reference_center_px, dtype=np.float64).reshape(2)
  elif accepted_centers:
    ref_ctr = np.asarray(accepted_centers[-1], dtype=np.float64).reshape(2)

  # Border mask emphasizes outer cells where radial distortion is observable.
  border_mask = np.zeros((GRID_ROWS, GRID_COLS), dtype=np.float64)
  border_mask[0, :] = 1.0
  border_mask[-1, :] = 1.0
  border_mask[:, 0] = 1.0
  border_mask[:, -1] = 1.0

  def _eval_candidate(
      zone_id: str,
      zone_label: str,
      u_n: float,
      v_n: float,
      rvec_rad: tuple[float, float, float],
      tilt_action: str,
      scale_b: str,
      w_frac: float,
      scale_hint: str,
      *,
      tour_idx: int | None = None,
      allow_shrink: bool = False,
  ) -> dict[str, Any] | None:
    fracs = (
        (w_frac, max(0.20, 0.88 * w_frac), max(0.18, 0.78 * w_frac))
        if allow_shrink
        else (w_frac,)
    )
    for wf_try in fracs:
      t_cb = _build_target_pose(
          spec, k_use, (w, h), u_n, v_n, rvec_rad, wf_try
      )
      rv, tv = clib.rvec_tvec_from_se3(t_cb)
      outer_px = cv2.projectPoints(outer_obj, rv, tv, k_use, d_use)[0].reshape(
          -1, 2
      )
      if (
          np.any(outer_px[:, 0] < margin_px)
          or np.any(outer_px[:, 0] > w - margin_px)
          or np.any(outer_px[:, 1] < margin_px)
          or np.any(outer_px[:, 1] > h - margin_px)
      ):
        continue
      pts_px = cv2.projectPoints(all_obj, rv, tv, k_use, d_use)[0].reshape(
          -1, 2
      )
      ctr = np.mean(pts_px, axis=0)
      min_dist = (
          min(float(np.linalg.norm(ctr - c)) for c in accepted_centers)
          if accepted_centers
          else 1e9
      )
      if accepted_centers and min_dist < 1.2 * min_center_shift_px:
        return None
      cand_hm = np.zeros((GRID_ROWS, GRID_COLS), dtype=np.float64)
      gy_idx = np.clip(
          (pts_px[:, 1] / h * GRID_ROWS).astype(int), 0, GRID_ROWS - 1
      )
      gx_idx = np.clip(
          (pts_px[:, 0] / w * GRID_COLS).astype(int), 0, GRID_COLS - 1
      )
      np.add.at(cand_hm, (gy_idx, gx_idx), 1.0)
      submod_gain = float(np.sum(np.log1p(counts + cand_hm))) - cur_log_cov
      newly_covered = (counts == 0) & (cand_hm > 0)
      new_cells = int(np.sum(newly_covered))
      new_border = int(np.sum(newly_covered & (border_mask > 0)))
      pose_cls = classify_board_pose(t_cb, spec, k_use, d_use, (w, h))
      tilt_b = str(pose_cls["tilt_bucket"] or "flat")
      quad, grid_lines, normal_arrow = _project_wireframe(
          t_cb, spec, k_use, d_use
      )
      return {
          "zone_id": zone_id,
          "zone_label": zone_label,
          "zone_u_norm": round(float(u_n), 4),
          "zone_v_norm": round(float(v_n), 4),
          "u_norm": round(float(ctr[0] / w), 4),
          "v_norm": round(float(ctr[1] / h), 4),
          "center_px": [round(float(ctr[0]), 1), round(float(ctr[1]), 1)],
          "target_cell": [
              int(np.clip(ctr[0] / w * GRID_COLS, 0, GRID_COLS - 1)),
              int(np.clip(ctr[1] / h * GRID_ROWS, 0, GRID_ROWS - 1)),
          ],
          "tilt_bucket": tilt_b,
          "tilt_deg": pose_cls["tilt_deg"],
          "tilt_action": tilt_action,
          "scale_bucket": scale_b,
          "scale_hint": scale_hint,
          "quad_px": quad,
          "grid_lines_px": grid_lines,
          "normal_arrow_px": normal_arrow,
          "normal_toward_cam": pose_cls["normal_toward_cam"],
          "area_frac": pose_cls["area_frac"],
          "new_cells": new_cells,
          "new_border_cells": new_border,
          "t_cam_board": t_cb.tolist(),
          "rvec_rad": list(rvec_rad),
          "width_frac": wf_try,
          "tour_idx": tour_idx,
          "tour_total": len(_GUIDED_TOUR_STOPS),
          "_submod_gain": submod_gain,
          "_min_dist": min_dist,
      }
    return None

  def _effort_cost(cand: Mapping[str, Any]) -> float:
    cost = 0.0
    if ref_ctr is not None:
      c_xy = np.asarray(cand["center_px"], dtype=np.float64)
      cost += 6.0 * (float(np.linalg.norm(c_xy - ref_ctr)) / diag)
    if last_normal is not None:
      ang_d = _normal_angle_deg(last_normal, cand.get("normal_toward_cam"))
      cost += 3.5 * (ang_d / 60.0)
    if last_scale_bucket is not None:
      s_prev = _SCALE_ORDER.get(str(last_scale_bucket), 1)
      s_cur = _SCALE_ORDER.get(str(cand.get("scale_bucket")), 1)
      cost += 1.6 * abs(s_cur - s_prev)
    return cost

  # Phase 1: Minimum-effort continuous calibration tour.
  best: dict[str, Any] | None = None
  n_tour = len(_GUIDED_TOUR_STOPS)
  tour_cands: list[tuple[int, dict[str, Any]]] = []
  for idx, stop in enumerate(_GUIDED_TOUR_STOPS):
    z_id, z_lbl, u_n, v_n, _, rv_deg, t_act, s_b, wf, s_hint = stop
    if z_id in skip_zone_set:
      continue
    rv_rad = (
        math.radians(rv_deg[0]),
        math.radians(rv_deg[1]),
        math.radians(rv_deg[2]),
    )
    cand = _eval_candidate(
        z_id,
        z_lbl,
        u_n,
        v_n,
        rv_rad,
        t_act,
        s_b,
        wf,
        s_hint,
        tour_idx=idx,
        allow_shrink=True,
    )
    if cand is None:
      continue
    if (z_id, cand["tilt_bucket"]) in skip_pairs:
      continue
    tour_cands.append((idx, cand))

  if tour_cands:
    if views_accepted == 0 and tour_cands[0][0] == 0:
      best = tour_cands[0][1]
    elif prefer_adjacent_tour and last_tour_idx is not None:
      # Advance to the next adjacent unsatisfied stop in ring order.
      ordered = sorted(
          tour_cands, key=lambda pair: (pair[0] - (last_tour_idx + 1)) % n_tour
      )
      best = ordered[0][1]
    elif prefer_adjacent_tour and views_accepted == 1 and tour_cands[0][0] == 1:
      best = tour_cands[0][1]
    else:
      # Dynamic resume (after view removal / free-wave -> guided): pick the
      # nearest remaining unfulfilled tour stop by combined 2D + tilt + depth cost,
      # preferring perimeter stops while any border cells remain uncovered.
      uncov_border = int(np.sum((counts == 0) & (border_mask > 0)))
      best_t_score = -1e18
      for idx, cand in tour_cands:
        perim_bonus = 2.0 if (uncov_border > 0 and 1 <= idx <= 8) else 0.0
        t_score = perim_bonus + 0.6 * cand["new_cells"] - _effort_cost(cand)
        if t_score > best_t_score:
          best_t_score = t_score
          best = cand

  # Phase 2: Post-tour refinement (joint info gain minus combined effort cost).
  if best is None:
    zone_candidates = list(_SPATIAL_ZONES)
    tilt_candidates = list(_TILT_PROFILES)
    scale_candidates = list(_SCALE_PROFILES)

    def _search_candidates(enforce_skip_pairs: bool) -> dict[str, Any] | None:
      best_cand: dict[str, Any] | None = None
      best_score = -1e18
      for zone_id, zone_label, u_n, v_n, is_edge in zone_candidates:
        for tilt_b, rvec_rad, tilt_action in tilt_candidates:
          if enforce_skip_pairs and (zone_id, tilt_b) in skip_pairs:
            continue
          for scale_b, w_frac, scale_hint in scale_candidates:
            cand = _eval_candidate(
                zone_id,
                zone_label,
                u_n,
                v_n,
                rvec_rad,
                tilt_action,
                scale_b,
                w_frac,
                scale_hint,
            )
            if cand is None:
              continue
            spatial_score = (
                1.4 * cand["_submod_gain"]
                + 2.0 * cand["new_cells"]
                + 1.2 * cand["new_border_cells"]
                + (0.5 if (is_edge and views_accepted > 0) else 0.0)
            )
            t_cnt = int(tilt_counts.get(tilt_b, 0))
            if tilt_b == "flat":
              tilt_score = (
                  3.0
                  if n_flat == 0
                  else (-2.5 if total_tilted < 4 else 0.2 / (1.0 + t_cnt))
              )
            else:
              tilt_score = 3.6 / (1.0 + 1.8 * t_cnt)
            s_cnt = int(scale_counts.get(scale_b, 0))
            scale_score = (
                1.2 / (1.0 + 0.8 * s_cnt)
                if scale_b == "mid"
                else 2.0 / (1.0 + 1.5 * s_cnt)
            )
            skip_penalty = -25.0 if zone_id in skip_zone_set else 0.0
            score = (
                spatial_score
                + tilt_score
                + scale_score
                - _effort_cost(cand)
                + skip_penalty
            )
            if score > best_score:
              best_score = score
              best_cand = cand
      return best_cand

    best = _search_candidates(enforce_skip_pairs=True)
    if best is None and skip_pairs:
      best = _search_candidates(enforce_skip_pairs=False)

  if best is None:
    # Dense fallback: pick the best 9x7 point prioritizing uncovered cells &
    # smooth proximity (or farthest point if all grid points are near centers).
    least_tilt = min(
        _TILT_PROFILES[1:], key=lambda tp: int(tilt_counts.get(tp[0], 0))
    )
    fb_u, fb_v, fb_score, fb_dist = 0.5, 0.5, -1e18, -1.0
    far_u, far_v = 0.5, 0.5
    for iu in range(9):
      u_try = 0.16 + 0.68 * (iu / 8.0)
      for iv in range(7):
        v_try = 0.18 + 0.64 * (iv / 6.0)
        pt_try = np.array([u_try * w, v_try * h])
        d_try = (
            min(float(np.linalg.norm(pt_try - c)) for c in accepted_centers)
            if accepted_centers
            else 1e9
        )
        if d_try > fb_dist:
          fb_dist, far_u, far_v = d_try, u_try, v_try
        if accepted_centers and d_try < 1.05 * min_center_shift_px:
          continue
        gx_c = int(np.clip(u_try * GRID_COLS, 0, GRID_COLS - 1))
        gy_c = int(np.clip(v_try * GRID_ROWS, 0, GRID_ROWS - 1))
        uncov = 1 if counts[gy_c, gx_c] == 0 else 0
        travel_pen = (
            -5.0 * (float(np.linalg.norm(pt_try - ref_ctr)) / diag)
            if ref_ctr is not None
            else 0.0
        )
        cand_s = (
            4.0 * uncov
            + (2.0 if (uncov and border_mask[gy_c, gx_c] > 0) else 0.0)
            + travel_pen
            + 0.25 * min(d_try / max(min_center_shift_px, 1.0), 3.0)
        )
        if cand_s > fb_score:
          fb_score, fb_u, fb_v = cand_s, u_try, v_try
    if fb_score <= -1e17:
      fb_u, fb_v = far_u, far_v
    h_word = "left" if fb_u < 0.42 else ("right" if fb_u > 0.58 else "center")
    v_word = "upper" if fb_v < 0.42 else ("lower" if fb_v > 0.58 else "mid")
    t_cb = _build_target_pose(
        spec, k_use, (w, h), fb_u, fb_v, least_tilt[1], 0.30
    )
    pose_cls = classify_board_pose(t_cb, spec, k_use, d_use, (w, h))
    quad, grid_lines, normal_arrow = _project_wireframe(
        t_cb, spec, k_use, d_use
    )
    best = {
        "zone_id": f"custom_{v_word}_{h_word}",
        "zone_label": f"{v_word}-{h_word} area",
        "zone_u_norm": round(fb_u, 4),
        "zone_v_norm": round(fb_v, 4),
        "u_norm": round(fb_u, 4),
        "v_norm": round(fb_v, 4),
        "center_px": [round(fb_u * w, 1), round(fb_v * h, 1)],
        "target_cell": [
            int(np.clip(fb_u * GRID_COLS, 0, GRID_COLS - 1)),
            int(np.clip(fb_v * GRID_ROWS, 0, GRID_ROWS - 1)),
        ],
        "tilt_bucket": least_tilt[0],
        "tilt_deg": pose_cls["tilt_deg"],
        "tilt_action": least_tilt[2],
        "scale_bucket": "mid",
        "scale_hint": "",
        "quad_px": quad,
        "grid_lines_px": grid_lines,
        "normal_arrow_px": normal_arrow,
        "normal_toward_cam": pose_cls["normal_toward_cam"],
        "area_frac": pose_cls["area_frac"],
        "new_cells": 0,
        "new_border_cells": 0,
        "t_cam_board": t_cb.tolist(),
        "rvec_rad": list(least_tilt[1]),
        "width_frac": 0.30,
        "tour_idx": None,
        "tour_total": len(_GUIDED_TOUR_STOPS),
    }

  # Strip internal scoring keys before returning JSON-safe guidance.
  best.pop("_submod_gain", None)
  best.pop("_min_dist", None)

  # Craft concise, readable human coaching text + priority tags.
  tags: list[str] = []
  reasons: list[str] = []
  if (
      views_accepted == 0
      and best["zone_id"] == "center"
      and best["tilt_bucket"] == "flat"
  ):
    headline = "Hold the ChArUco board in the center to capture View #1"
    reason = "Starts coverage and checks lighting and focus."
    tags.append("Start here")
  else:
    parts = [f"Move board to {best['zone_label']}"]
    if best["tilt_bucket"] != "flat":
      parts.append(best["tilt_action"])
    elif best["scale_hint"]:
      parts.append(best["scale_hint"])
    headline = " & ".join(parts)
    if best["scale_hint"] and best["tilt_bucket"] != "flat":
      headline += f" ({best['scale_hint']})"

    if best["new_border_cells"] > 0:
      tags.append(f"+{best['new_cells']} uncovered cells (edge)")
      reasons.append("covers empty border cells needed for lens distortion")
    elif best["new_cells"] > 0:
      tags.append(f"+{best['new_cells']} uncovered cells")
      reasons.append("expands image coverage")
    if int(tilt_counts.get(best["tilt_bucket"], 0)) == 0:
      tags.append(f"New tilt: {best['tilt_bucket']}")
      reasons.append("adds out-of-plane tilt for focal length")
    if int(scale_counts.get(best["scale_bucket"], 0)) == 0:
      tags.append(f"New distance: {best['scale_bucket']}")
      reasons.append("varies depth")
    if not reasons:
      cov_now = float(np.mean(counts > 0))
      if cov_now < min_coverage:
        reasons.append(
            f"fills remaining coverage gap ({cov_now * 100:.0f}% ->"
            f" {min_coverage * 100:.0f}%)"
        )
      else:
        reasons.append(
            f"adds view diversity ({views_accepted}/{target_views} views)"
        )
    reason = "Why: " + "; ".join(reasons) + "."

  best["headline"] = headline
  best["reason"] = reason
  best["priority_tags"] = tags
  return best


def evaluate_target_alignment(
    live_center_px: Sequence[float] | None,
    live_normal: Sequence[float] | None,
    live_area_frac: float | None,
    guidance: Mapping[str, Any] | None,
    img_wh: tuple[int, int],
    *,
    k_calibrated: bool = True,
    max_pos_err_norm: float = GUIDED_MAX_POS_ERR_NORM,
    max_tilt_err_deg: float | None = None,
    scale_ratio_min: float = GUIDED_SCALE_RATIO_MIN,
    scale_ratio_max: float = GUIDED_SCALE_RATIO_MAX,
) -> dict[str, Any]:
  """Evaluates position, 3D tilt, and scale alignment against active target."""
  tilt_limit = (
      float(max_tilt_err_deg)
      if max_tilt_err_deg is not None
      else (
          GUIDED_MAX_TILT_ERR_DEG
          if k_calibrated
          else GUIDED_MAX_TILT_ERR_UNCAL_DEG
      )
  )
  empty = {
      "score_pct": 0,
      "hint": "",
      "pos_ok": False,
      "tilt_ok": False,
      "scale_ok": False,
      "aligned": False,
      "pos_err_px": None,
      "pos_err_norm": None,
      "max_pos_err_norm": round(float(max_pos_err_norm), 3),
      "angle_err_deg": None,
      "max_tilt_err_deg": round(float(tilt_limit), 1),
      "scale_ratio": None,
      "pos_hint": "Show board",
      "tilt_hint": "--",
      "scale_hint": "--",
  }
  if live_center_px is None or guidance is None:
    return empty
  w, h = float(max(img_wh[0], 1)), float(max(img_wh[1], 1))
  diag = max(math.hypot(w, h), 1.0)
  tgt_c = guidance.get("center_px")
  if not tgt_c:
    return empty

  dx = float(tgt_c[0]) - float(live_center_px[0])
  dy = float(tgt_c[1]) - float(live_center_px[1])
  pos_err_px = math.hypot(dx, dy)
  dist_norm = pos_err_px / diag
  pos_ok = dist_norm <= float(max_pos_err_norm)
  pos_score = max(0.0, 1.0 - dist_norm / 0.35)

  dirs: list[str] = []
  if dy < -0.05 * h:
    dirs.append("up")
  elif dy > 0.05 * h:
    dirs.append("down")
  if dx < -0.05 * w:
    dirs.append("left")
  elif dx > 0.05 * w:
    dirs.append("right")
  pos_hint = (
      "OK"
      if pos_ok
      else (f"Shift {'-'.join(dirs)}" if dirs else "Center on target")
  )

  tgt_n = guidance.get("normal_toward_cam")
  angle_err_deg: float | None = None
  if live_normal is not None and tgt_n is not None:
    dot = float(
        np.clip(
            np.dot(
                np.asarray(live_normal, dtype=np.float64),
                np.asarray(tgt_n, dtype=np.float64),
            ),
            -1.0,
            1.0,
        )
    )
    angle_err_deg = math.degrees(math.acos(dot))
    tilt_ok = angle_err_deg <= tilt_limit
    tilt_score = max(0.0, 1.0 - angle_err_deg / 45.0)
    if tilt_ok:
      tilt_hint = f"OK ({angle_err_deg:.0f}°)"
    else:
      tilt_action = str(guidance.get("tilt_action") or "Adjust tilt")
      tilt_hint = f"{tilt_action} ({angle_err_deg:.0f}° off)"
  else:
    tilt_ok = False
    tilt_score = 0.0
    tilt_hint = "Show more corners"

  tgt_area = guidance.get("area_frac")
  scale_ratio: float | None = None
  if live_area_frac is not None and tgt_area and float(tgt_area) > 1e-6:
    scale_ratio = max(float(live_area_frac), 1e-4) / max(float(tgt_area), 1e-4)
    scale_ok = float(scale_ratio_min) <= scale_ratio <= float(scale_ratio_max)
    scale_score = max(0.0, 1.0 - abs(math.log(scale_ratio)) / 0.9)
    if scale_ok:
      scale_hint = "OK"
    elif scale_ratio < float(scale_ratio_min):
      scale_hint = "Move closer"
    else:
      scale_hint = "Move farther"
  else:
    scale_ok = True
    scale_score = 0.85
    scale_hint = "OK"

  aligned = bool(pos_ok and tilt_ok and scale_ok)
  pct = int(
      np.clip(
          round(
              100.0
              * (0.55 * pos_score + 0.30 * tilt_score + 0.15 * scale_score)
          ),
          0,
          100,
      )
  )
  if not pos_ok:
    hint = pos_hint
  elif not tilt_ok:
    hint = str(guidance.get("tilt_action") or "Adjust board tilt")
  elif not scale_ok:
    hint = scale_hint
  else:
    hint = "Aligned! Hold steady"

  return {
      "score_pct": pct,
      "hint": hint,
      "pos_ok": pos_ok,
      "tilt_ok": tilt_ok,
      "scale_ok": scale_ok,
      "aligned": aligned,
      "pos_err_px": round(pos_err_px, 1),
      "pos_err_norm": round(dist_norm, 4),
      "max_pos_err_norm": round(float(max_pos_err_norm), 3),
      "angle_err_deg": (
          None if angle_err_deg is None else round(angle_err_deg, 1)
      ),
      "max_tilt_err_deg": round(float(tilt_limit), 1),
      "scale_ratio": None if scale_ratio is None else round(scale_ratio, 2),
      "pos_hint": pos_hint,
      "tilt_hint": tilt_hint,
      "scale_hint": scale_hint,
  }


def compute_alignment_score(
    live_center_px: Sequence[float] | None,
    live_normal: Sequence[float] | None,
    live_area_frac: float | None,
    guidance: Mapping[str, Any] | None,
    img_wh: tuple[int, int],
) -> tuple[int, str]:
  """Scores how closely the live board matches the suggested target (0..100)."""
  ev = evaluate_target_alignment(
      live_center_px, live_normal, live_area_frac, guidance, img_wh
  )
  return int(ev["score_pct"]), str(ev["hint"])


class GuidedCaptureGate:
  """Target-gated steady-hold dwell tracker for guided `wave-calibrate`."""

  def __init__(
      self,
      *,
      dwell_s: float = GUIDED_DWELL_S,
      min_steady_frames: int = GUIDED_MIN_STEADY_FRAMES,
      max_motion_px: float = GUIDED_MAX_MOTION_PX,
      max_pos_err_norm: float = GUIDED_MAX_POS_ERR_NORM,
      max_tilt_err_deg: float | None = None,
      scale_ratio_min: float = GUIDED_SCALE_RATIO_MIN,
      scale_ratio_max: float = GUIDED_SCALE_RATIO_MAX,
  ) -> None:
    self.dwell_s = max(0.0, float(dwell_s))
    self.min_steady_frames = max(1, int(min_steady_frames))
    self.max_motion_px = max(1.0, float(max_motion_px))
    self.max_pos_err_norm = float(max_pos_err_norm)
    self.max_tilt_err_deg = max_tilt_err_deg
    self.scale_ratio_min = float(scale_ratio_min)
    self.scale_ratio_max = float(scale_ratio_max)
    self._hold_start_s: float | None = None
    self._hold_frames: int = 0
    self._prev_center_px: np.ndarray | None = None
    self._last_target_key: tuple[str, str, str] | None = None

  def reset(self) -> None:
    self._hold_start_s = None
    self._hold_frames = 0
    self._prev_center_px = None

  def evaluate(
      self,
      center_px: Sequence[float] | np.ndarray,
      normal_toward_cam: Sequence[float] | None,
      area_frac: float | None,
      guidance: Mapping[str, Any] | None,
      img_wh: tuple[int, int],
      *,
      now_s: float,
      k_calibrated: bool = True,
  ) -> dict[str, Any]:
    """Evaluates whether the current sharp frame should trigger capture."""
    tgt_key = (
        (
            str(guidance.get("zone_id") or ""),
            str(guidance.get("tilt_bucket") or ""),
            str(guidance.get("scale_bucket") or ""),
        )
        if guidance
        else None
    )
    if tgt_key != self._last_target_key:
      self.reset()
      self._last_target_key = tgt_key

    align = evaluate_target_alignment(
        center_px,
        normal_toward_cam,
        area_frac,
        guidance,
        img_wh,
        k_calibrated=k_calibrated,
        max_pos_err_norm=self.max_pos_err_norm,
        max_tilt_err_deg=self.max_tilt_err_deg,
        scale_ratio_min=self.scale_ratio_min,
        scale_ratio_max=self.scale_ratio_max,
    )
    def _result(
        capture: bool, status: str, reason: str, prog: float
    ) -> dict[str, Any]:
      align["hold_progress"] = round(float(prog), 3)
      align["steady_ok"] = capture
      return {
          "capture": capture,
          "gate_status": status,
          "gate_reason": reason,
          "hold_progress": float(prog),
          "alignment": align,
      }

    if not align["aligned"]:
      self.reset()
      if not align["pos_ok"]:
        return _result(
            False,
            "misaligned_pos",
            f"Move board to blue target ({align['pos_hint']}).",
            0.0,
        )
      if not align["tilt_ok"]:
        return _result(
            False,
            "misaligned_tilt",
            f"Match target tilt: {align['tilt_hint']}.",
            0.0,
        )
      return _result(
          False,
          "misaligned_scale",
          f"Adjust distance: {align['scale_hint']}.",
          0.0,
      )

    ctr = np.asarray(center_px, dtype=np.float64).reshape(2)
    if (
        self._prev_center_px is not None
        and float(np.linalg.norm(ctr - self._prev_center_px))
        > self.max_motion_px
    ):
      self._hold_start_s, self._hold_frames, self._prev_center_px = (
          float(now_s),
          1,
          ctr,
      )
      return _result(
          False, "moving", "Aligned — hold steady on the target...", 0.0
      )

    if self._hold_start_s is None:
      self._hold_start_s, self._hold_frames = float(now_s), 1
    else:
      self._hold_frames += 1
    self._prev_center_px = ctr

    held_s = max(0.0, float(now_s) - self._hold_start_s)
    time_frac = min(1.0, held_s / self.dwell_s) if self.dwell_s > 1e-6 else 1.0
    hold_progress = min(
        time_frac, min(1.0, self._hold_frames / float(self.min_steady_frames))
    )
    if (
        held_s >= self.dwell_s - 1e-9
        and self._hold_frames >= self.min_steady_frames
    ):
      self.reset()
      return _result(True, "captured", "Aligned & steady!", 1.0)
    return _result(
        False,
        "holding",
        f"Aligned! Hold steady... ({int(round(hold_progress * 100))}%)",
        hold_progress,
    )


def evaluate_frame_for_capture(
    state: WaveDashboardState,
    gate: GuidedCaptureGate | None,
    det: clib.DetectionResult,
    center_px: np.ndarray,
    img_wh: tuple[int, int],
    *,
    now_s: float,
) -> dict[str, Any]:
  """Shared live PnP + guided-gate check for `run_wave_calibrate` & `--demo`."""
  k_act, d_act, is_k_cal = state.get_active_k_d()
  t_cb, _ = clib.solve_board_pnp(
      det.corners_px, det.corner_ids, state.spec, k_act, d_act
  )
  pose_cls = classify_board_pose(
      t_cb,
      state.spec,
      k_act,
      d_act,
      img_wh,
      fallback_corners_px=det.corners_px,
  )
  tilted_inc = 1 if pose_cls["tilt_bucket"] not in (None, "flat") else 0
  if gate is not None and state.is_guided():
    guidance_now = state.ensure_guidance(img_wh)
    ev = gate.evaluate(
        center_px,
        pose_cls["normal_toward_cam"],
        pose_cls["area_frac"],
        guidance_now,
        img_wh,
        now_s=now_s,
        k_calibrated=is_k_cal,
    )
    ev["tilted_inc"] = tilted_inc
    return ev
  return {
      "capture": True,
      "gate_status": "captured",
      "gate_reason": "",
      "hold_progress": 0.0,
      "alignment": None,
      "tilted_inc": tilted_inc,
  }


def _encode_jpeg(img: np.ndarray, quality: int = 82) -> bytes:
  ok, buf = cv2.imencode(
      ".jpg", img, [int(cv2.IMWRITE_JPEG_QUALITY), int(quality)]
  )
  return buf.tobytes() if ok else b""


def _annotate_snapshot(
    img: np.ndarray,
    det: clib.DetectionResult,
    quad_px: Sequence[Sequence[float]] | None = None,
) -> np.ndarray:
  vis = (
      cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)
      if img.ndim == 2
      else img.copy()
  )
  if quad_px and len(quad_px) == 4:
    pts = np.asarray(quad_px, dtype=np.int32).reshape(-1, 1, 2)
    cv2.polylines(vis, [pts], True, (80, 235, 130), 2, cv2.LINE_AA)
  for pt in np.asarray(det.corners_px, dtype=np.float64).reshape(-1, 2):
    cv2.circle(
        vis,
        (int(round(pt[0])), int(round(pt[1]))),
        4,
        (0, 220, 255),
        -1,
        cv2.LINE_AA,
    )
  return vis


def _format_cal_summary(
    cal: Mapping[str, Any], *, has_overlay: bool | None = None
) -> dict[str, Any]:
  out: dict[str, Any] = {
      "K": np.asarray(cal["K"], dtype=np.float64).tolist(),
      "D": np.asarray(cal["D"], dtype=np.float64).reshape(-1).tolist(),
      "fx": round(float(cal["K"][0, 0]), 1),
      "fy": round(float(cal["K"][1, 1]), 1),
      "cx": round(float(cal["K"][0, 2]), 1),
      "cy": round(float(cal["K"][1, 2]), 1),
      "reproj_rmse_px": round(float(cal["reproj_rmse_px"]), 3),
      "grid_coverage": round(float(cal["grid_coverage"]), 4),
      "n_views": int(cal["n_views"]),
  }
  if has_overlay is not None:
    out["saved_path"] = str(cal.get("saved_path") or "")
    out["overlay_path"] = str(cal.get("overlay_path") or "")
    out["has_overlay"] = bool(has_overlay)
  return out


@dataclass
class _CapturedViewRecord:
  view_id: int
  det: clib.DetectionResult
  center_px: np.ndarray
  timestamp_s: float
  tilt_deg: float | None
  tilt_bucket: str
  scale_bucket: str
  area_frac: float | None
  valid: bool
  valid_reason: str
  reproj_rmse_px: float | None
  thumb_jpg: bytes
  full_jpg: bytes
  normal_toward_cam: list[float] | None = None
  outlier_hint: str | None = None
  rmse_drop_px: float | None = None


class WaveDashboardState:
  """Thread-safe shared state between `run_wave_calibrate` and HTTP server."""

  def __init__(
      self,
      camera_name: str,
      mount: str,
      spec: clib.CharucoBoardSpec,
      *,
      target_views: int = DEFAULT_TARGET_VIEWS,
      min_coverage: float = DEFAULT_MIN_COVERAGE,
      max_rmse_px: float = DEFAULT_MAX_RMSE_PX,
      min_sharpness: float = DEFAULT_MIN_SHARPNESS,
      min_center_shift_px: float = DEFAULT_MIN_CENTER_SHIFT_PX,
      max_duration_s: float = DEFAULT_MAX_DURATION_S,
      guided: bool = True,
      demo_mode: bool = False,
      control_callback: Callable[[dict[str, Any]], dict[str, Any] | None] | None = None,
  ) -> None:
    self.camera_name = camera_name
    self.mount = mount
    self.spec = spec
    self.target_views = int(target_views)
    self.min_coverage = float(min_coverage)
    self.max_rmse_px = float(max_rmse_px)
    self.min_sharpness = float(min_sharpness)
    self.min_center_shift_px = float(min_center_shift_px)
    self.max_duration_s = float(max_duration_s)
    self.guided = bool(guided)
    self.demo_mode = bool(demo_mode)
    self._control_callback = control_callback

    self._lock = threading.Lock()
    self._frame_cond = threading.Condition(self._lock)
    self.session_id: str = uuid.uuid4().hex[:12]
    self._frame_seq = 0
    self._latest_jpg: bytes = b""
    self._overlay_png: bytes = b""

    self.status = "waiting"
    self.error_message: str | None = None
    self.img_wh: tuple[int, int] = (640, 480)
    self.elapsed_s = 0.0
    self.fps = 0.0
    self._fps_times: list[float] = []
    self.paused = False
    self.finish_requested = False
    self._manual_capture_requested = False
    self.extra_duration_s = 0.0
    self._pending_removals: list[int] = []

    self._next_view_id = 1
    self._views: list[_CapturedViewRecord] = []
    self._grid_counts = np.zeros((GRID_ROWS, GRID_COLS), dtype=np.int32)
    self._grid_coverage = 0.0
    self._tilt_counts: dict[str, int] = {k: 0 for k in TILT_BUCKETS}
    self._scale_counts: dict[str, int] = {k: 0 for k in SCALE_BUCKETS}
    self._skipped_targets: set[tuple[str, str]] = set()
    self._skipped_zones: set[str] = set()
    self._last_tour_idx: int | None = None
    self._prev_calibration: dict[str, Any] | None = None
    self._outlier_suggestion: dict[str, Any] | None = None
    self._guidance: dict[str, Any] | None = None
    self._live_frame: dict[str, Any] = {
        "board_visible": False,
        "n_corners": 0,
        "min_corners": 6,
        "sharpness": 0.0,
        "min_sharpness": float(min_sharpness),
        "tilt_deg": None,
        "tilt_bucket": None,
        "scale_bucket": None,
        "center_px": None,
        "corners_px": [],
        "quad_px": None,
        "min_dist_to_prev_px": None,
        "min_center_shift_px": float(min_center_shift_px),
        "gate_status": "no_board",
        "gate_reason": "Show the printed ChArUco board to the camera.",
        "target_alignment_pct": 0,
        "alignment_hint": "",
        "alignment": {
            "pos_ok": False,
            "tilt_ok": False,
            "scale_ok": False,
            "aligned": False,
            "pos_hint": "Show board",
            "tilt_hint": "--",
            "scale_hint": "--",
            "angle_err_deg": None,
            "max_tilt_err_deg": GUIDED_MAX_TILT_ERR_UNCAL_DEG,
            "pos_err_px": None,
            "hold_progress": 0.0,
            "steady_ok": False,
        },
    }
    self._calibration: dict[str, Any] | None = None
    self._capture_seq = 0
    self._last_capture_event: dict[str, Any] | None = None
    self._demo_state: dict[str, Any] = {}
    self._rejected_counts: dict[str, int] = {
        "no_board": 0,
        "few_corners": 0,
        "blurry": 0,
        "too_close": 0,
        "misaligned": 0,
    }

  def _active_k_d(self) -> tuple[np.ndarray, np.ndarray]:
    if self._calibration and "K" in self._calibration:
      k = np.asarray(self._calibration["K"], dtype=np.float64).reshape(3, 3)
      d = np.asarray(
          self._calibration.get("D", np.zeros(5)), dtype=np.float64
      ).reshape(-1)
      return k, d
    return estimate_approx_intrinsics(self.img_wh)

  def get_active_k_d(self) -> tuple[np.ndarray, np.ndarray, bool]:
    """Returns `(K, D, is_calibrated)` for live pose & alignment checks."""
    with self._lock:
      k, d = self._active_k_d()
      is_cal = bool(self._calibration and "K" in self._calibration)
      return k.copy(), d.copy(), is_cal

  def is_guided(self) -> bool:
    with self._lock:
      return self.guided

  def tilted_view_count(self) -> int:
    with self._lock:
      return sum(
          int(self._tilt_counts.get(k, 0)) for k in TILT_BUCKETS if k != "flat"
      )

  def check_convergence(
      self,
      cal: Mapping[str, Any] | None,
      prev_cal: Mapping[str, Any] | None,
      n_views: int,
  ) -> dict[str, Any]:
    """Checks convergence using live diversity counts and K stability."""
    with self._lock:
      return check_wave_convergence(
          cal,
          prev_cal,
          n_views,
          self._tilt_counts,
          self._scale_counts,
          target_views=self.target_views,
          min_coverage=self.min_coverage,
          max_rmse_px=self.max_rmse_px,
          guided=self.guided,
      )

  def ensure_guidance(self, img_wh: tuple[int, int]) -> dict[str, Any]:
    """Ensures an active target exists for `img_wh` without jumping an existing one."""
    with self._lock:
      self.img_wh = (int(img_wh[0]), int(img_wh[1]))
      if self._guidance is None:
        self._recompute_aggregates_locked(advance_target=True)
      return dict(self._guidance) if self._guidance else {}

  def _recompute_aggregates_locked(
      self,
      *,
      advance_target: bool = True,
      reference_center_px: Sequence[float] | np.ndarray | None = None,
      prefer_adjacent_tour: bool = True,
  ) -> None:
    corners_list = [v.det.corners_px for v in self._views]
    cov, counts = clib.grid_coverage_score(
        corners_list, self.img_wh, grid=(GRID_COLS, GRID_ROWS)
    )
    self._grid_coverage = float(cov)
    self._grid_counts = counts
    self._tilt_counts = {k: 0 for k in TILT_BUCKETS}
    self._scale_counts = {k: 0 for k in SCALE_BUCKETS}
    for v in self._views:
      if v.tilt_bucket in self._tilt_counts:
        self._tilt_counts[v.tilt_bucket] += 1
      if v.scale_bucket in self._scale_counts:
        self._scale_counts[v.scale_bucket] += 1

    # Re-evaluate per-view reprojection RMSE when K is calibrated.
    k_cal = (
        np.asarray(self._calibration["K"], dtype=np.float64)
        if (self._calibration and "K" in self._calibration)
        else None
    )
    d_cal = (
        np.asarray(self._calibration.get("D", np.zeros(5)), dtype=np.float64)
        if self._calibration
        else None
    )
    overall_rmse = (
        float(self._calibration["reproj_rmse_px"])
        if (self._calibration and "reproj_rmse_px" in self._calibration)
        else None
    )
    all_obj = self.spec.corner_obj_points()
    for v in self._views:
      pts = all_obj[v.det.corner_ids].astype(np.float64)
      rank_ok = (
          v.det.n_corners >= 6
          and np.linalg.matrix_rank(
              pts[:, :2] - np.mean(pts[:, :2], axis=0), tol=1e-4
          )
          >= 2
      )
      if not rank_ok:
        v.valid = False
        v.valid_reason = "Collinear or too few corners"
        v.reproj_rmse_px = None
        continue
      if k_cal is not None and d_cal is not None:
        _, rmse = clib.solve_board_pnp(
            v.det.corners_px, v.det.corner_ids, self.spec, k_cal, d_cal
        )
        v.reproj_rmse_px = None if rmse is None else round(float(rmse), 2)
        outlier_thresh = max(1.5, 2.2 * (overall_rmse or 0.8))
        if rmse is None:
          v.valid = False
          v.valid_reason = "Pose solve failed"
        elif rmse > outlier_thresh:
          v.valid = True
          v.valid_reason = f"High error ({rmse:.2f}px)"
        else:
          v.valid = True
          v.valid_reason = "Valid"
      else:
        v.valid = True
        v.valid_reason = "Valid"
        v.reproj_rmse_px = None

    self._outlier_suggestion = None
    for v in self._views:
      v.outlier_hint = None
      v.rmse_drop_px = None
    if (
        overall_rmse is not None
        and len(self._views) >= 6
        and k_cal is not None
    ):
      worst_i, worst_rmse = -1, -1.0
      for i, v in enumerate(self._views):
        if v.reproj_rmse_px is not None and v.reproj_rmse_px > worst_rmse:
          worst_i, worst_rmse = i, float(v.reproj_rmse_px)
      if worst_i >= 0 and worst_rmse > max(0.55, 1.45 * overall_rmse):
        rem_dets = [
            v.det for i, v in enumerate(self._views) if i != worst_i
        ]
        try:
          loo_cal = clib.calibrate_intrinsics_from_detections(
              rem_dets, self.spec, self.img_wh
          )
          loo_rmse = float(loo_cal["reproj_rmse_px"])
          drop_px = overall_rmse - loo_rmse
          if drop_px >= 0.05 and (
              drop_px >= 0.08 or drop_px / max(overall_rmse, 1e-6) >= 0.15
          ):
            wv = self._views[worst_i]
            wv.rmse_drop_px = round(drop_px, 2)
            wv.outlier_hint = (
                f"Removing drops RMSE {overall_rmse:.2f} -> {loo_rmse:.2f} px"
            )
            self._outlier_suggestion = {
                "view_id": wv.view_id,
                "index": worst_i + 1,
                "current_rmse_px": round(overall_rmse, 2),
                "without_rmse_px": round(loo_rmse, 2),
                "drop_px": round(drop_px, 2),
            }
        except Exception:  # pylint: disable=broad-exception-caught
          pass

    k_g = k_cal if k_cal is not None else None
    d_g = d_cal if d_cal is not None else None
    if advance_target or self._guidance is None:
      last_norm = (
          self._views[-1].normal_toward_cam
          if self._views
          else (
              self._guidance.get("normal_toward_cam")
              if self._guidance
              else None
          )
      )
      last_scale = (
          self._views[-1].scale_bucket
          if self._views
          else (
              self._guidance.get("scale_bucket") if self._guidance else None
          )
      )
      self._guidance = suggest_next_pose(
          self.spec,
          self.img_wh,
          self._grid_counts,
          [v.center_px for v in self._views],
          self._tilt_counts,
          self._scale_counts,
          k_mat=k_g,
          dist=d_g,
          min_center_shift_px=self.min_center_shift_px,
          views_accepted=len(self._views),
          target_views=self.target_views,
          min_coverage=self.min_coverage,
          skipped_targets=self._skipped_targets,
          skipped_zones=self._skipped_zones,
          reference_center_px=reference_center_px,
          last_tour_idx=self._last_tour_idx,
          last_normal=last_norm,
          last_scale_bucket=last_scale,
          prefer_adjacent_tour=prefer_adjacent_tour,
      )
      if self._guidance and self._guidance.get("tour_idx") is not None:
        self._last_tour_idx = int(self._guidance["tour_idx"])
    else:
      k_reproj, d_reproj = self._active_k_d()
      self._guidance = reproject_guidance_pose(
          self._guidance, self.spec, k_reproj, d_reproj, self.img_wh
      )

  def update_live_frame(
      self,
      img: np.ndarray,
      det: clib.DetectionResult,
      *,
      elapsed_s: float,
      gate_status: str,
      gate_reason: str,
      min_dist_to_prev_px: float | None = None,
      captured_view: bool = False,
      cal: Mapping[str, Any] | None = None,
      demo_state: Mapping[str, Any] | None = None,
      alignment: Mapping[str, Any] | None = None,
      hold_progress: float = 0.0,
  ) -> None:
    """Publishes the latest camera frame, detection diagnostics, and captures."""
    h, w = int(img.shape[0]), int(img.shape[1])
    now = time.monotonic()
    jpg = _encode_jpeg(img, quality=80)

    with self._lock:
      self.img_wh = (w, h)
      self.elapsed_s = float(elapsed_s)
      if demo_state is not None:
        self._demo_state = dict(demo_state)
      if self.status == "waiting" and not self.paused:
        self.status = "capturing"
      self._fps_times.append(now)
      cutoff = now - 2.0
      self._fps_times = [t for t in self._fps_times if t >= cutoff]
      if len(self._fps_times) >= 2:
        dt = self._fps_times[-1] - self._fps_times[0]
        self.fps = round((len(self._fps_times) - 1) / max(dt, 1e-3), 1)

      cal_updated = False
      if cal is not None:
        cal_summary = _format_cal_summary(cal)
        if cal_summary != self._calibration:
          if (
              self._calibration is not None
              and captured_view
              and self._calibration.get("n_views") != cal_summary["n_views"]
          ):
            self._prev_calibration = dict(self._calibration)
          self._calibration = cal_summary
          cal_updated = True

      k_use, d_use = self._active_k_d()
      is_k_cal = bool(self._calibration and "K" in self._calibration)
      t_cb = det.t_cam_board
      if t_cb is None and det.n_corners >= 6:
        t_cb, _ = clib.solve_board_pnp(
            det.corners_px, det.corner_ids, self.spec, k_use, d_use
        )
      pose_info = classify_board_pose(
          t_cb,
          self.spec,
          k_use,
          d_use,
          (w, h),
          fallback_corners_px=det.corners_px if det.n_corners > 0 else None,
      )
      center_px = (
          [
              round(float(np.mean(det.corners_px[:, 0])), 1),
              round(float(np.mean(det.corners_px[:, 1])), 1),
          ]
          if det.n_corners > 0
          else None
      )

      if self._guidance is None:
        self._recompute_aggregates_locked(advance_target=True)
      elif cal_updated and not captured_view:
        # Reproject sticky target under updated K without jumping zones.
        self._recompute_aggregates_locked(advance_target=False)

      if captured_view:
        vid = self._next_view_id
        self._next_view_id += 1
        ann = _annotate_snapshot(img, det, pose_info.get("quad_px"))
        thumb_w = 240
        thumb_h = max(1, int(round(h * (thumb_w / float(max(w, 1))))))
        thumb = cv2.resize(ann, (thumb_w, thumb_h), interpolation=cv2.INTER_AREA)
        rec = _CapturedViewRecord(
            view_id=vid,
            det=det,
            center_px=np.mean(det.corners_px, axis=0),
            timestamp_s=round(float(elapsed_s), 1),
            tilt_deg=pose_info["tilt_deg"],
            tilt_bucket=str(pose_info["tilt_bucket"] or "flat"),
            scale_bucket=str(pose_info["scale_bucket"] or "mid"),
            area_frac=pose_info["area_frac"],
            valid=True,
            valid_reason="Valid",
            reproj_rmse_px=None,
            thumb_jpg=_encode_jpeg(thumb, quality=78),
            full_jpg=_encode_jpeg(ann, quality=88),
            normal_toward_cam=pose_info["normal_toward_cam"],
        )
        self._views.append(rec)
        self._recompute_aggregates_locked(
            advance_target=True, prefer_adjacent_tour=self.guided
        )
        self._capture_seq += 1
        tilt_str = (
            f"{rec.tilt_deg:.0f}° {rec.tilt_bucket}"
            if rec.tilt_deg is not None
            else rec.tilt_bucket
        )
        self._last_capture_event = {
            "seq": self._capture_seq,
            "view_id": vid,
            "summary": (
                f"View #{len(self._views)} captured ({det.n_corners} corners,"
                f" {tilt_str})"
            ),
        }
      elif gate_status in self._rejected_counts:
        self._rejected_counts[gate_status] += 1
      elif gate_status in ("misaligned_pos", "misaligned_tilt", "misaligned_scale"):
        self._rejected_counts["misaligned"] += 1

      if alignment is not None:
        align_info = dict(alignment)
        align_info.setdefault("hold_progress", round(float(hold_progress), 3))
        align_info.setdefault("steady_ok", bool(captured_view))
      else:
        align_info = evaluate_target_alignment(
            center_px,
            pose_info["normal_toward_cam"],
            pose_info["area_frac"],
            self._guidance,
            (w, h),
            k_calibrated=is_k_cal,
        )
        align_info["hold_progress"] = round(float(hold_progress), 3)
        align_info["steady_ok"] = bool(captured_view)

      align_pct = int(align_info.get("score_pct", 0))
      align_hint = str(align_info.get("hint") or "")
      corners_small = [
          [round(float(p[0]), 1), round(float(p[1]), 1)]
          for p in np.asarray(det.corners_px, dtype=np.float64).reshape(-1, 2)
      ]
      self._live_frame = {
          "board_visible": det.n_corners > 0,
          "n_corners": int(det.n_corners),
          "min_corners": 6,
          "sharpness": round(float(det.sharpness), 1),
          "min_sharpness": round(float(self.min_sharpness), 1),
          "tilt_deg": pose_info["tilt_deg"],
          "tilt_bucket": pose_info["tilt_bucket"],
          "scale_bucket": pose_info["scale_bucket"],
          "center_px": center_px,
          "corners_px": corners_small,
          "quad_px": pose_info["quad_px"],
          "min_dist_to_prev_px": (
              None
              if min_dist_to_prev_px is None
              else round(float(min_dist_to_prev_px), 1)
          ),
          "min_center_shift_px": round(float(self.min_center_shift_px), 1),
          "gate_status": gate_status,
          "gate_reason": gate_reason,
          "target_alignment_pct": align_pct,
          "alignment_hint": align_hint,
          "alignment": align_info,
      }

      self._latest_jpg = jpg
      self._frame_seq += 1
      self._frame_cond.notify_all()

  def set_final_result(
      self,
      cal: Mapping[str, Any],
      *,
      overlay_img: np.ndarray | None = None,
      converged: bool = True,
  ) -> None:
    overlay_bytes = b""
    if overlay_img is not None:
      ok, buf = cv2.imencode(".png", overlay_img)
      if ok:
        overlay_bytes = buf.tobytes()
    with self._lock:
      self._overlay_png = overlay_bytes
      self._calibration = _format_cal_summary(
          cal, has_overlay=bool(overlay_bytes)
      )
      self._recompute_aggregates_locked()
      self.status = "converged" if converged else "finished"
      self._frame_cond.notify_all()

  def set_error(self, message: str) -> None:
    with self._lock:
      self.status = "error"
      self.error_message = str(message)
      self._frame_cond.notify_all()

  def reset_session(self) -> None:
    with self._lock:
      self.status = "capturing"
      self.session_id = uuid.uuid4().hex[:12]
      self.error_message = None
      self.elapsed_s = 0.0
      self.paused = False
      self.finish_requested = False
      self._manual_capture_requested = False
      self.extra_duration_s = 0.0
      self._pending_removals.clear()
      self._views.clear()
      self._next_view_id = 1
      self._calibration = None
      self._prev_calibration = None
      self._outlier_suggestion = None
      self._last_tour_idx = None
      self._overlay_png = b""
      self._last_capture_event = None
      self._skipped_targets.clear()
      self._skipped_zones.clear()
      self._rejected_counts = {k: 0 for k in self._rejected_counts}
      self._recompute_aggregates_locked(advance_target=True)
      self._frame_cond.notify_all()

  def pop_removed_indices(self) -> list[int]:
    """Returns and clears indices removed via dashboard UI since last check."""
    with self._lock:
      out = list(self._pending_removals)
      self._pending_removals.clear()
      return out

  def effective_max_duration_s(self) -> float:
    with self._lock:
      return self.max_duration_s + self.extra_duration_s

  def is_paused(self) -> bool:
    with self._lock:
      return self.paused

  def should_finish_early(self) -> bool:
    with self._lock:
      return self.finish_requested

  def consume_manual_capture(self) -> bool:
    with self._lock:
      if self._manual_capture_requested:
        self._manual_capture_requested = False
        return True
      return False

  def handle_control(self, payload: Mapping[str, Any]) -> dict[str, Any]:
    action = str(payload.get("action") or "")
    if action == "extend_time":
      try:
        sec = float(payload.get("seconds", 30.0))
      except (TypeError, ValueError):
        return {"ok": False, "error": "Invalid seconds value."}
      if not math.isfinite(sec):
        return {"ok": False, "error": "Invalid seconds value."}
      sec = float(np.clip(sec, 5.0, 300.0))
      with self._lock:
        self.extra_duration_s += sec
        return {
            "ok": True,
            "max_duration_s": self.max_duration_s + self.extra_duration_s,
        }
    if action == "toggle_pause":
      with self._lock:
        self.paused = not self.paused
        if self.status in ("capturing", "paused"):
          self.status = "paused" if self.paused else "capturing"
        return {"ok": True, "paused": self.paused}
    if action == "finish_now":
      with self._lock:
        if len(self._views) < 4:
          return {
              "ok": False,
              "error": f"Need at least 4 views before solving (have {len(self._views)}).",
          }
        self.finish_requested = True
        return {"ok": True}
    if action == "capture_now":
      with self._lock:
        if self.status in ("converged", "finished", "error"):
          return {"ok": False, "error": "Session already finished."}
        self._manual_capture_requested = True
        return {"ok": True}
    if action == "skip_target":
      with self._lock:
        if self._guidance is None:
          self._recompute_aggregates_locked(advance_target=True)
        prev_g = dict(self._guidance) if self._guidance else {}
        prev_zone = str(prev_g.get("zone_id") or "")
        prev_tilt = str(prev_g.get("tilt_bucket") or "")
        prev_ctr = prev_g.get("center_px")
        if prev_g.get("tour_idx") is not None:
          self._last_tour_idx = int(prev_g["tour_idx"])
        if prev_zone:
          self._skipped_targets.add((prev_zone, prev_tilt))
          self._skipped_zones.add(prev_zone)
        self._recompute_aggregates_locked(
            advance_target=True,
            reference_center_px=prev_ctr,
            prefer_adjacent_tour=True,
        )
        return {
            "ok": True,
            "skipped": {"zone_id": prev_zone, "tilt_bucket": prev_tilt},
            "guidance": dict(self._guidance) if self._guidance else None,
        }
    if action == "toggle_guided":
      with self._lock:
        prev_guided = self.guided
        if "guided" in payload:
          self.guided = bool(payload["guided"])
        else:
          self.guided = not self.guided
        if self.guided and not prev_guided:
          # Resuming Guided from Free-wave: pick nearest remaining tour stop.
          live_ctr = self._live_frame.get("center_px")
          self._recompute_aggregates_locked(
              advance_target=True,
              reference_center_px=live_ctr,
              prefer_adjacent_tour=False,
          )
        return {"ok": True, "guided": self.guided}
    if action == "remove_view":
      try:
        vid = int(payload.get("view_id", -1))
      except (TypeError, ValueError):
        return {"ok": False, "error": "Invalid view_id."}
      with self._lock:
        match_idx = next(
            (i for i, v in enumerate(self._views) if v.view_id == vid), None
        )
        if match_idx is None:
          return {"ok": False, "error": f"View {vid} not found."}
        self._views.pop(match_idx)
        self._pending_removals.append(match_idx)
        self._prev_calibration = None
        # Re-solve live calibration if enough views remain.
        tilted_rem = sum(
            1 for v in self._views if v.tilt_bucket != "flat"
        )
        cal = try_solve_live_intrinsics(
            [v.det for v in self._views],
            self.spec,
            self.img_wh,
            tilted_view_count=tilted_rem,
        )
        self._calibration = (
            _format_cal_summary(cal) if cal is not None else None
        )
        # Re-queue missing region/tilt from the nearest unfulfilled tour stop.
        self._recompute_aggregates_locked(
            advance_target=True, prefer_adjacent_tour=False
        )
        return {"ok": True, "remaining_views": len(self._views)}
    if self._control_callback is not None:
      cb_res = self._control_callback(dict(payload))
      if cb_res is not None:
        return cb_res
    return {"ok": False, "error": f"Unknown action: {action!r}"}

  def get_state_json(self) -> dict[str, Any]:
    with self._lock:
      eff_max = self.max_duration_s + self.extra_duration_s
      rem_s = max(0.0, eff_max - self.elapsed_s)
      rmse = (
          self._calibration.get("reproj_rmse_px")
          if self._calibration
          else None
      )
      conv_info = check_wave_convergence(
          self._calibration,
          self._prev_calibration,
          len(self._views),
          self._tilt_counts,
          self._scale_counts,
          target_views=self.target_views,
          min_coverage=self.min_coverage,
          max_rmse_px=self.max_rmse_px,
          guided=self.guided,
      )
      converged = bool(conv_info["converged"])
      w, h = self.img_wh
      views_out = []
      for idx, v in enumerate(self._views, start=1):
        views_out.append({
            "id": v.view_id,
            "index": idx,
            "timestamp_s": v.timestamp_s,
            "n_corners": int(v.det.n_corners),
            "sharpness": round(float(v.det.sharpness), 1),
            "tilt_deg": v.tilt_deg,
            "tilt_bucket": v.tilt_bucket,
            "scale_bucket": v.scale_bucket,
            "center_norm": [
                round(float(v.center_px[0]) / max(w, 1), 3),
                round(float(v.center_px[1]) / max(h, 1), 3),
            ],
            "valid": v.valid,
            "valid_reason": v.valid_reason,
            "reproj_rmse_px": v.reproj_rmse_px,
            "outlier_hint": v.outlier_hint,
            "rmse_drop_px": v.rmse_drop_px,
            "thumb_url": f"/api/view/{v.view_id}/thumb.jpg",
            "full_url": f"/api/view/{v.view_id}/full.jpg",
        })
      return {
          "session_id": self.session_id,
          "status": self.status,
          "error_message": self.error_message,
          "camera_name": self.camera_name,
          "mount": self.mount,
          "resolution": [w, h],
          "fps": self.fps,
          "elapsed_s": round(self.elapsed_s, 1),
          "remaining_s": round(rem_s, 1),
          "max_duration_s": round(eff_max, 1),
          "paused": self.paused,
          "guided": self.guided,
          "k_calibrated": bool(
              self._calibration and "K" in self._calibration
          ),
          "skipped_target_count": len(self._skipped_targets),
          "demo_mode": self.demo_mode,
          "demo_state": dict(self._demo_state),
          "progress": {
              "views_accepted": len(self._views),
              "views_valid": sum(1 for v in self._views if v.valid),
              "target_views": self.target_views,
              "min_converge_views": min(
                  self.target_views, DEFAULT_MIN_CONVERGE_VIEWS
              ),
              "grid_coverage": round(self._grid_coverage, 4),
              "min_coverage": self.min_coverage,
              "reproj_rmse_px": rmse,
              "max_rmse_px": self.max_rmse_px,
              "converged": converged,
              "all_tilts_ok": conv_info["all_tilts_ok"],
              "multi_depth_ok": conv_info["multi_depth_ok"],
              "k_stability": conv_info["k_stability"],
              "tour_step": (
                  (int(self._guidance["tour_idx"]) + 1)
                  if (self._guidance and self._guidance.get("tour_idx") is not None)
                  else None
              ),
              "tour_total": len(_GUIDED_TOUR_STOPS),
          },
          "outlier_suggestion": (
              dict(self._outlier_suggestion)
              if self._outlier_suggestion
              else None
          ),
          "grid": {
              "cols": GRID_COLS,
              "rows": GRID_ROWS,
              "counts": self._grid_counts.tolist(),
              "target_cell": (
                  self._guidance.get("target_cell") if self._guidance else None
              ),
          },
          "diversity": {
              "tilts": dict(self._tilt_counts),
              "scales": dict(self._scale_counts),
          },
          "live_frame": dict(self._live_frame),
          "guidance": dict(self._guidance) if self._guidance else None,
          "views": views_out,
          "calibration": (
              dict(self._calibration) if self._calibration else None
          ),
          "last_capture_event": (
              dict(self._last_capture_event)
              if self._last_capture_event
              else None
          ),
          "rejected_counts": dict(self._rejected_counts),
      }

  def get_guidance_copy(self) -> dict[str, Any] | None:
    with self._lock:
      return dict(self._guidance) if self._guidance else None

  def wait_for_frame(
      self, last_seq: int, timeout_s: float = 0.5
  ) -> tuple[int, bytes]:
    with self._frame_cond:
      if self._frame_seq == last_seq:
        self._frame_cond.wait(timeout=timeout_s)
      return self._frame_seq, self._latest_jpg

  def get_latest_jpg(self) -> bytes:
    with self._lock:
      return self._latest_jpg

  def get_view_jpg(self, view_id: int, full: bool = False) -> bytes | None:
    with self._lock:
      for v in self._views:
        if v.view_id == view_id:
          return v.full_jpg if full else v.thumb_jpg
    return None

  def get_overlay_png(self) -> bytes:
    with self._lock:
      return self._overlay_png


class _QuietThreadingHTTPServer(http.server.ThreadingHTTPServer):
  allow_reuse_address = True
  daemon_threads = True


class _QuietThreadingHTTPServerV6(_QuietThreadingHTTPServer):
  address_family = socket.AF_INET6


def _strip_host_brackets(host: str) -> str:
  if host.startswith("[") and host.endswith("]"):
    return host[1:-1]
  return host


def _is_ipv6_host(host: str) -> bool:
  raw = _strip_host_brackets(host)
  try:
    return ipaddress.ip_address(raw).version == 6
  except ValueError:
    return False


def _make_handler(
    state: WaveDashboardState,
    stop_event: threading.Event,
    allowed_hosts_fn: Callable[[], frozenset[str] | None] = lambda: None,
) -> type[http.server.BaseHTTPRequestHandler]:
  class _Handler(http.server.BaseHTTPRequestHandler):

    def log_message(self, format: str, *args: Any) -> None:  # pylint: disable=redefined-builtin
      del format, args

    def _send_security_headers(self) -> None:
      self.send_header("X-Content-Type-Options", "nosniff")
      self.send_header("Cross-Origin-Resource-Policy", "same-origin")
      self.send_header("X-Frame-Options", "DENY")

    def _check_request_origin(self, *, require_same_origin: bool) -> bool:
      allowed = allowed_hosts_fn()
      if allowed is None:
        return True
      host_hdr = (self.headers.get("Host") or "").strip().lower()
      if host_hdr not in allowed:
        self._send_bytes(b"Forbidden host", "text/plain", status=403)
        return False
      if require_same_origin:
        origin = (self.headers.get("Origin") or "").strip()
        if origin:
          parsed_origin = urllib.parse.urlparse(origin)
          if (
              parsed_origin.scheme.lower() != "http"
              or parsed_origin.netloc.lower() not in allowed
          ):
            self._send_json(
                {"ok": False, "error": "Forbidden origin"}, status=403
            )
            return False
        else:
          referer = (self.headers.get("Referer") or "").strip()
          if referer:
            parsed_ref = urllib.parse.urlparse(referer)
            if (
                parsed_ref.scheme.lower() != "http"
                or parsed_ref.netloc.lower() not in allowed
            ):
              self._send_json(
                  {"ok": False, "error": "Forbidden referer"}, status=403
              )
              return False
      return True

    def _send_bytes(
        self, data: bytes, content_type: str, status: int = 200
    ) -> None:
      self.send_response(status)
      self.send_header("Content-Type", content_type)
      self.send_header("Content-Length", str(len(data)))
      self.send_header("Cache-Control", "no-store")
      self._send_security_headers()
      self.end_headers()
      self.wfile.write(data)

    def _send_json(self, obj: Any, status: int = 200) -> None:
      raw = json.dumps(obj).encode("utf-8")
      self._send_bytes(raw, "application/json; charset=utf-8", status=status)

    def do_GET(self) -> None:  # pylint: disable=invalid-name
      if not self._check_request_origin(require_same_origin=False):
        return
      parsed = urllib.parse.urlparse(self.path)
      path = parsed.path
      if path in ("/", "/index.html"):
        self._send_bytes(
            _DASHBOARD_HTML.encode("utf-8"), "text/html; charset=utf-8"
        )
        return
      if path == "/api/state":
        self._send_json(state.get_state_json())
        return
      if path == "/frame.jpg":
        jpg = state.get_latest_jpg()
        if not jpg:
          self._send_bytes(b"", "image/jpeg", status=204)
          return
        self._send_bytes(jpg, "image/jpeg")
        return
      if path == "/stream.mjpg":
        self.send_response(200)
        self.send_header(
            "Content-Type", "multipart/x-mixed-replace; boundary=frame"
        )
        self.send_header("Cache-Control", "no-store")
        self._send_security_headers()
        self.end_headers()
        last_seq = -1
        try:
          while not stop_event.is_set():
            seq, jpg = state.wait_for_frame(last_seq, timeout_s=0.4)
            if not jpg or seq == last_seq:
              continue
            last_seq = seq
            header = (
                b"--frame\r\n"
                b"Content-Type: image/jpeg\r\n"
                + f"Content-Length: {len(jpg)}\r\n\r\n".encode("ascii")
            )
            self.wfile.write(header)
            self.wfile.write(jpg)
            self.wfile.write(b"\r\n")
            self.wfile.flush()
        except (BrokenPipeError, ConnectionResetError, OSError):
          pass
        return
      if path == "/api/overlay.png":
        png = state.get_overlay_png()
        if not png:
          self._send_bytes(b"Not ready", "text/plain", status=404)
          return
        self._send_bytes(png, "image/png")
        return
      if path.startswith("/api/view/"):
        parts = path.strip("/").split("/")
        if len(parts) == 4 and parts[2].isdigit() and parts[3] in (
            "thumb.jpg",
            "full.jpg",
        ):
          jpg = state.get_view_jpg(
              int(parts[2]), full=(parts[3] == "full.jpg")
          )
          if jpg is not None:
            self._send_bytes(jpg, "image/jpeg")
            return
      self._send_bytes(b"Not found", "text/plain", status=404)

    def do_POST(self) -> None:  # pylint: disable=invalid-name
      if not self._check_request_origin(require_same_origin=True):
        return
      parsed = urllib.parse.urlparse(self.path)
      if parsed.path != "/api/control":
        self._send_json({"ok": False, "error": "Not found"}, status=404)
        return
      try:
        length = int(self.headers.get("Content-Length", "0"))
      except ValueError:
        self._send_json(
            {"ok": False, "error": "Invalid Content-Length"}, status=400
        )
        return
      if length <= 0 or length > 65536:
        self._send_json(
            {"ok": False, "error": "Invalid payload size"}, status=400
        )
        return
      try:
        payload = json.loads(self.rfile.read(length).decode("utf-8"))
      except (ValueError, UnicodeDecodeError):
        self._send_json({"ok": False, "error": "Invalid JSON"}, status=400)
        return
      if not isinstance(payload, dict):
        self._send_json(
            {"ok": False, "error": "Payload must be a JSON object"}, status=400
        )
        return
      res = state.handle_control(payload)
      self._send_json(res, status=200 if res.get("ok") else 400)

  return _Handler


class WaveDashboardServer:
  """Background HTTP server hosting the live `wave-calibrate` dashboard."""

  def __init__(
      self,
      state: WaveDashboardState,
      *,
      host: str = DEFAULT_DASHBOARD_HOST,
      port: int = DEFAULT_DASHBOARD_PORT,
  ) -> None:
    self.state = state
    self.host = _strip_host_brackets(host)
    self.requested_port = int(port)
    self._stop_event = threading.Event()
    self._httpd: _QuietThreadingHTTPServer | None = None
    self._thread: threading.Thread | None = None
    self._allowed_hosts: frozenset[str] | None = None
    self.port: int = 0

  @property
  def url(self) -> str:
    if self.host in ("0.0.0.0", ""):
      display_host = socket.getfqdn()
    elif self.host == "::":
      display_host = "::1"
    else:
      display_host = self.host
    if ":" in display_host and not display_host.startswith("["):
      display_host = f"[{display_host}]"
    return f"http://{display_host}:{self.port}"

  def start(self) -> str:
    if self._httpd is not None:
      return self.url
    handler_cls = _make_handler(
        self.state, self._stop_event, lambda: self._allowed_hosts
    )
    server_cls = (
        _QuietThreadingHTTPServerV6
        if _is_ipv6_host(self.host)
        else _QuietThreadingHTTPServer
    )
    try:
      httpd = server_cls((self.host, self.requested_port), handler_cls)
    except OSError:
      # Fallback to an ephemeral port if the default port is busy.
      httpd = server_cls((self.host, 0), handler_cls)
    self._httpd = httpd
    self.port = int(httpd.server_address[1])
    if self.host.lower() in ("127.0.0.1", "localhost", "::1"):
      allowed_hosts = {
          f"127.0.0.1:{self.port}",
          f"localhost:{self.port}",
          f"[::1]:{self.port}",
      }
      if self.port == 80:
        allowed_hosts.update({"127.0.0.1", "localhost", "[::1]"})
      self._allowed_hosts = frozenset(allowed_hosts)
    else:
      self._allowed_hosts = None
    self._thread = threading.Thread(
        target=httpd.serve_forever, kwargs={"poll_interval": 0.2}, daemon=True
    )
    self._thread.start()
    return self.url

  def stop(self) -> None:
    self._stop_event.set()
    with self.state._frame_cond:  # pylint: disable=protected-access
      self.state._frame_cond.notify_all()  # pylint: disable=protected-access
    if self._httpd is not None:
      httpd = self._httpd
      self._httpd = None
      httpd.shutdown()
      httpd.server_close()
    if self._thread is not None:
      self._thread.join(timeout=2.0)
      self._thread = None


# --- Interactive Simulator Demo Mode (zero hardware required) ---


class _InteractiveDemoCamera:
  """Synthetic distorted camera whose virtual ChArUco board is user-controllable."""

  def __init__(
      self,
      spec: clib.CharucoBoardSpec,
      width: int = 640,
      height: int = 480,
  ) -> None:
    self.spec = spec
    self.width = int(width)
    self.height = int(height)
    self.name = "overhead_demo"
    self.mount = "world"
    self.intrinsics = None
    self.has_depth = False
    # True camera with realistic lens distortion so undistortion is visible!
    self.k_true = np.array(
        [[560.0, 0.0, 0.5 * width], [0.0, 560.0, 0.5 * height], [0.0, 0.0, 1.0]],
        dtype=np.float64,
    )
    self.d_true = np.array([-0.24, 0.08, 0.001, -0.001, 0.0], dtype=np.float64)
    bw, bh = spec.physical_size_m
    self._board_img = spec.render_image(700, 500, margin_px=18)
    self._board_bgr = cv2.cvtColor(self._board_img, cv2.COLOR_GRAY2BGR)
    self._board_src = np.array(
        [[0.0, 0.0], [700.0, 0.0], [700.0, 500.0], [0.0, 500.0]],
        dtype=np.float32,
    )
    # Precompute a subtle workbench background texture.
    self._bg = self._make_background(width, height)
    # Precompute pixel remap for forward lens distortion (ideal -> distorted).
    self._dist_map_x, self._dist_map_y = self._build_forward_distortion_maps()
    self._lock = threading.Lock()
    # Virtual board pose parameters.
    self.u_norm = 0.50
    self.v_norm = 0.50
    self.yaw_deg = 0.0
    self.pitch_deg = 0.0
    self.roll_deg = 0.0
    self.width_frac = 0.34
    self.simulate_blur = False
    self.hide_board = False
    # Smooth animation state for "Auto-Move to Target" / "Auto-Run All".
    self._target_pose: dict[str, float] | None = None
    self.auto_run = False
    self._settle_ticks = 0
    self._last_vel = 0.0
    self._bw = bw
    self._bh = bh

  def _make_background(self, w: int, h: int) -> np.ndarray:
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    base = np.zeros((h, w, 3), dtype=np.uint8)
    # Warm lab tabletop gradient + faint grid lines.
    grad = 42.0 + 18.0 * (1.0 - yy / max(h, 1))
    base[:, :, 0] = np.clip(grad * 0.92, 0, 255).astype(np.uint8)
    base[:, :, 1] = np.clip(grad * 0.98, 0, 255).astype(np.uint8)
    base[:, :, 2] = np.clip(grad * 1.05, 0, 255).astype(np.uint8)
    for gx in range(40, w, 40):
      cv2.line(base, (gx, 0), (gx, h), (58, 62, 68), 1)
    for gy in range(40, h, 40):
      cv2.line(base, (0, gy), (w, gy), (58, 62, 68), 1)
    # Subtle vignette.
    dist2 = ((xx - 0.5 * w) / (0.6 * w)) ** 2 + (
        (yy - 0.5 * h) / (0.6 * h)
    ) ** 2
    vig = np.clip(1.0 - 0.25 * dist2, 0.72, 1.0)[:, :, None]
    return np.clip(base.astype(np.float32) * vig, 0, 255).astype(np.uint8)

  def _build_forward_distortion_maps(self) -> tuple[np.ndarray, np.ndarray]:
    """Maps each distorted output pixel to its ideal pinhole source pixel."""
    w, h = self.width, self.height
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float64)
    pts = np.stack([xx.ravel(), yy.ravel()], axis=-1).reshape(-1, 1, 2)
    undist = cv2.undistortPoints(pts, self.k_true, self.d_true, P=self.k_true)
    uv = undist.reshape(h, w, 2)
    return uv[:, :, 0].astype(np.float32), uv[:, :, 1].astype(np.float32)

  def set_pose(
      self,
      *,
      u_norm: float | None = None,
      v_norm: float | None = None,
      yaw_deg: float | None = None,
      pitch_deg: float | None = None,
      roll_deg: float | None = None,
      width_frac: float | None = None,
      simulate_blur: bool | None = None,
      hide_board: bool | None = None,
      cancel_auto: bool = True,
  ) -> None:
    with self._lock:
      if cancel_auto:
        self._target_pose = None
        self.auto_run = False
      if u_norm is not None:
        self.u_norm = float(np.clip(u_norm, 0.08, 0.92))
      if v_norm is not None:
        self.v_norm = float(np.clip(v_norm, 0.08, 0.92))
      if yaw_deg is not None:
        self.yaw_deg = float(np.clip(yaw_deg, -50.0, 50.0))
      if pitch_deg is not None:
        self.pitch_deg = float(np.clip(pitch_deg, -50.0, 50.0))
      if roll_deg is not None:
        self.roll_deg = float(np.clip(roll_deg, -45.0, 45.0))
      if width_frac is not None:
        self.width_frac = float(np.clip(width_frac, 0.16, 0.54))
      if simulate_blur is not None:
        self.simulate_blur = bool(simulate_blur)
      if hide_board is not None:
        self.hide_board = bool(hide_board)

  def move_to_guidance(
      self, guidance: Mapping[str, Any] | None, *, auto_run: bool = False
  ) -> None:
    if not guidance:
      return
    rvec = guidance.get("rvec_rad") or [0.0, 0.0, 0.0]
    with self._lock:
      self.hide_board = False
      self.simulate_blur = False
      self.auto_run = bool(auto_run)
      self._target_pose = {
          "u_norm": float(guidance.get("u_norm", 0.5)),
          "v_norm": float(guidance.get("v_norm", 0.5)),
          "pitch_deg": float(math.degrees(float(rvec[0]))),
          "yaw_deg": float(math.degrees(float(rvec[1]))),
          "roll_deg": float(math.degrees(float(rvec[2]))),
          "width_frac": float(guidance.get("width_frac", 0.34)),
      }
      self._settle_ticks = 0

  def get_demo_state(self) -> dict[str, Any]:
    with self._lock:
      return {
          "u_norm": round(self.u_norm, 3),
          "v_norm": round(self.v_norm, 3),
          "yaw_deg": round(self.yaw_deg, 1),
          "pitch_deg": round(self.pitch_deg, 1),
          "roll_deg": round(self.roll_deg, 1),
          "width_frac": round(self.width_frac, 3),
          "simulate_blur": self.simulate_blur,
          "hide_board": self.hide_board,
          "auto_run": self.auto_run,
          "moving": self._target_pose is not None,
      }

  def step_and_render(
      self, guidance: Mapping[str, Any] | None = None
  ) -> np.ndarray:
    with self._lock:
      if self._target_pose is None and self.auto_run and guidance is not None:
        rvec = guidance.get("rvec_rad") or [0.0, 0.0, 0.0]
        self._target_pose = {
            "u_norm": float(guidance.get("u_norm", 0.5)),
            "v_norm": float(guidance.get("v_norm", 0.5)),
            "pitch_deg": float(math.degrees(float(rvec[0]))),
            "yaw_deg": float(math.degrees(float(rvec[1]))),
            "roll_deg": float(math.degrees(float(rvec[2]))),
            "width_frac": float(guidance.get("width_frac", 0.34)),
        }
        self._settle_ticks = 0

      vel = 0.0
      if self._target_pose is not None:
        alpha = 0.28
        du = self._target_pose["u_norm"] - self.u_norm
        dv = self._target_pose["v_norm"] - self.v_norm
        dyaw = self._target_pose["yaw_deg"] - self.yaw_deg
        dpit = self._target_pose["pitch_deg"] - self.pitch_deg
        drol = self._target_pose["roll_deg"] - self.roll_deg
        dwf = self._target_pose["width_frac"] - self.width_frac
        self.u_norm += alpha * du
        self.v_norm += alpha * dv
        self.yaw_deg += alpha * dyaw
        self.pitch_deg += alpha * dpit
        self.roll_deg += alpha * drol
        self.width_frac += alpha * dwf
        vel = math.hypot(du * self.width, dv * self.height) + 0.5 * math.hypot(
            dyaw, dpit
        )
        if (
            abs(du) < 0.008
            and abs(dv) < 0.008
            and abs(dyaw) < 0.8
            and abs(dpit) < 0.8
            and abs(dwf) < 0.008
        ):
          self._settle_ticks += 1
          if self._settle_ticks >= 3:
            self._target_pose = None
            vel = 0.0
      self._last_vel = vel
      u_n, v_n = self.u_norm, self.v_norm
      rvec = (
          math.radians(self.pitch_deg),
          math.radians(self.yaw_deg),
          math.radians(self.roll_deg),
      )
      w_frac = self.width_frac
      blur = self.simulate_blur or (vel > 22.0)
      hide = self.hide_board

    frame = self._bg.copy()
    if not hide:
      t_cb = _build_target_pose(
          self.spec,
          self.k_true,
          (self.width, self.height),
          u_n,
          v_n,
          rvec,
          w_frac,
      )
      # Paper margin around the ChArUco pattern.
      pad_x = 0.06 * self._bw
      pad_y = 0.06 * self._bh
      paper_obj = np.array(
          [
              [-pad_x, -pad_y, 0.0],
              [self._bw + pad_x, -pad_y, 0.0],
              [self._bw + pad_x, self._bh + pad_y, 0.0],
              [-pad_x, self._bh + pad_y, 0.0],
          ],
          dtype=np.float64,
      )
      rv, tv = clib.rvec_tvec_from_se3(t_cb)
      dst = cv2.projectPoints(
          paper_obj, rv, tv, self.k_true, np.zeros(5)
      )[0].reshape(-1, 2).astype(np.float32)
      h_mat = cv2.getPerspectiveTransform(self._board_src, dst)
      warped = cv2.warpPerspective(
          self._board_bgr,
          h_mat,
          (self.width, self.height),
          flags=cv2.INTER_LINEAR,
          borderMode=cv2.BORDER_CONSTANT,
          borderValue=(0, 0, 0),
      )
      mask = np.zeros((self.height, self.width), dtype=np.uint8)
      cv2.fillConvexPoly(mask, np.round(dst).astype(np.int32), 255)
      # Subtle drop shadow behind the card.
      shadow_dst = dst + np.array([[6.0, 8.0]], dtype=np.float32)
      smask = np.zeros((self.height, self.width), dtype=np.uint8)
      cv2.fillConvexPoly(smask, np.round(shadow_dst).astype(np.int32), 255)
      smask = cv2.GaussianBlur(smask, (15, 15), 0)
      s_alpha = (smask.astype(np.float32) / 255.0 * 0.35)[:, :, None]
      frame = (frame.astype(np.float32) * (1.0 - s_alpha)).astype(np.uint8)
      frame[mask > 0] = warped[mask > 0]
      # Apply realistic radial lens distortion.
      frame = cv2.remap(
          frame,
          self._dist_map_x,
          self._dist_map_y,
          interpolation=cv2.INTER_LINEAR,
          borderMode=cv2.BORDER_REPLICATE,
      )
    if blur:
      frame = cv2.GaussianBlur(frame, (19, 19), 6.0)
    return frame


def _parse_optional_finite_float(
    payload: Mapping[str, Any], key: str
) -> float | None:
  raw = payload.get(key)
  if raw is None:
    return None
  if isinstance(raw, bool):
    raise ValueError(f"Invalid {key} value.")
  try:
    val = float(raw)
  except (TypeError, ValueError) as exc:
    raise ValueError(f"Invalid {key} value.") from exc
  if not math.isfinite(val):
    raise ValueError(f"Invalid {key} value.")
  return val


def _make_demo_control_handler(
    cam: _InteractiveDemoCamera,
    state_box: dict[str, WaveDashboardState],
    reset_flag: threading.Event,
) -> Callable[[dict[str, Any]], dict[str, Any] | None]:
  def _on_control(payload: dict[str, Any]) -> dict[str, Any] | None:
    act = str(payload.get("action") or "")
    st = state_box["state"]
    if act == "demo_set_pose":
      try:
        parsed_nums = {
            k: _parse_optional_finite_float(payload, k)
            for k in (
                "u_norm",
                "v_norm",
                "yaw_deg",
                "pitch_deg",
                "roll_deg",
                "width_frac",
            )
        }
      except ValueError as exc:
        return {"ok": False, "error": str(exc)}
      cam.set_pose(
          **parsed_nums,
          simulate_blur=payload.get("simulate_blur"),
          hide_board=payload.get("hide_board"),
          cancel_auto=True,
      )
      return {"ok": True, "demo_state": cam.get_demo_state()}
    if act == "demo_move_to_target":
      cam.move_to_guidance(st.get_guidance_copy(), auto_run=False)
      return {"ok": True, "demo_state": cam.get_demo_state()}
    if act == "demo_auto_run":
      enable = bool(payload.get("enabled", True))
      if enable:
        cam.move_to_guidance(st.get_guidance_copy(), auto_run=True)
      else:
        cam.set_pose(cancel_auto=True)
      return {"ok": True, "demo_state": cam.get_demo_state()}
    if act == "demo_reset":
      cam.set_pose(
          u_norm=0.5,
          v_norm=0.5,
          yaw_deg=0.0,
          pitch_deg=0.0,
          roll_deg=0.0,
          width_frac=0.34,
          simulate_blur=False,
          hide_board=False,
          cancel_auto=True,
      )
      reset_flag.set()
      return {"ok": True}
    return None

  return _on_control


def run_interactive_demo(
    *,
    host: str = DEFAULT_DASHBOARD_HOST,
    port: int = DEFAULT_DASHBOARD_PORT,
    target_views: int = DEFAULT_TARGET_VIEWS,
    min_coverage: float = DEFAULT_MIN_COVERAGE,
    max_rmse_px: float = DEFAULT_MAX_RMSE_PX,
) -> None:
  """Runs an interactive simulated wave-calibrate dashboard for browser testing."""
  spec = clib.CharucoBoardSpec()
  cam = _InteractiveDemoCamera(spec)
  out_dir = pathlib.Path(tempfile.mkdtemp(prefix="charuco_wave_demo_"))
  reset_flag = threading.Event()
  state_box: dict[str, WaveDashboardState] = {}
  _on_control = _make_demo_control_handler(cam, state_box, reset_flag)

  state = WaveDashboardState(
      cam.name,
      cam.mount,
      spec,
      target_views=target_views,
      min_coverage=min_coverage,
      max_rmse_px=max_rmse_px,
      min_sharpness=DEFAULT_MIN_SHARPNESS,
      min_center_shift_px=DEFAULT_MIN_CENTER_SHIFT_PX,
      max_duration_s=180.0,
      guided=True,
      demo_mode=True,
      control_callback=_on_control,
  )
  state_box["state"] = state
  server = WaveDashboardServer(state, host=host, port=port)
  url = server.start()
  print(f"[wave-demo] Live interactive dashboard: {url}", flush=True)
  print("[wave-demo] Press Ctrl+C to stop.", flush=True)

  accepted: list[clib.DetectionResult] = []
  centers: list[np.ndarray] = []
  best_img: np.ndarray | None = None
  best_corners = -1
  cal: dict[str, Any] | None = None
  prev_cal: dict[str, Any] | None = None
  solved_done = False
  t0 = time.monotonic()
  gate = GuidedCaptureGate()

  def _drain_removed_views() -> bool:
    nonlocal cal, prev_cal, solved_done
    removed_any = False
    for rem_idx in state.pop_removed_indices():
      if 0 <= rem_idx < len(accepted):
        accepted.pop(rem_idx)
        centers.pop(rem_idx)
        removed_any = True
    if removed_any:
      prev_cal = None
      cal = try_solve_live_intrinsics(
          accepted,
          spec,
          (cam.width, cam.height),
          tilted_view_count=state.tilted_view_count(),
      )
      solved_done = False
    return removed_any

  try:
    while True:
      if reset_flag.is_set():
        reset_flag.clear()
        accepted.clear()
        centers.clear()
        best_img = None
        best_corners = -1
        cal = None
        prev_cal = None
        solved_done = False
        t0 = time.monotonic()
        gate.reset()
        state.reset_session()

      _drain_removed_views()

      guidance_now = state.ensure_guidance((cam.width, cam.height))
      frame = cam.step_and_render(None if solved_done else guidance_now)
      now_s = time.monotonic()
      elapsed = now_s - t0
      det = clib.detect_charuco(frame, spec, multiscale=False)

      if solved_done:
        state.update_live_frame(
            frame,
            det,
            elapsed_s=elapsed,
            gate_status="captured",
            gate_reason="Calibration complete! Click Reset Demo to try again.",
            demo_state=cam.get_demo_state(),
        )
        time.sleep(0.08)
        continue

      if state.is_paused():
        gate.reset()
        state.update_live_frame(
            frame,
            det,
            elapsed_s=elapsed,
            gate_status="paused",
            gate_reason="Capture paused. Click Resume to continue.",
            demo_state=cam.get_demo_state(),
        )
        time.sleep(0.08)
        continue

      gate_status = "ready"
      gate_reason = "Looking good!"
      min_dist: float | None = None
      captured = False
      cal_new: dict[str, Any] | None = None
      align_eval: dict[str, Any] | None = None
      hold_progress = 0.0

      manual_cap = state.consume_manual_capture()
      if det.n_corners == 0:
        gate.reset()
        gate_status = "no_board"
        gate_reason = (
            "No board detected (need >= 6 corners to capture)."
            if manual_cap
            else "Show the ChArUco board to the camera."
        )
      elif det.n_corners < 6:
        gate.reset()
        gate_status = "few_corners"
        gate_reason = f"Show more of the board ({det.n_corners}/6 corners visible)."
      elif not manual_cap and det.sharpness < DEFAULT_MIN_SHARPNESS:
        gate.reset()
        gate_status = "blurry"
        gate_reason = (
            f"Hold steadier (blurry: {det.sharpness:.0f} <"
            f" {DEFAULT_MIN_SHARPNESS:.0f})."
        )
      else:
        ctr = np.mean(det.corners_px, axis=0)
        if centers:
          min_dist = min(float(np.linalg.norm(ctr - c)) for c in centers)
        if (
            not manual_cap
            and min_dist is not None
            and min_dist < DEFAULT_MIN_CENTER_SHIFT_PX
        ):
          gate.reset()
          gate_status = "too_close"
          gate_reason = (
              f"Move away from previous view ({min_dist:.0f} px <"
              f" {DEFAULT_MIN_CENTER_SHIFT_PX:.0f} px)."
          )
        else:
          ev = evaluate_frame_for_capture(
              state, gate, det, ctr, (cam.width, cam.height), now_s=now_s
          )
          align_eval = ev["alignment"]
          hold_progress = 1.0 if manual_cap else float(ev["hold_progress"])
          if not manual_cap and not ev["capture"]:
            gate_status = str(ev["gate_status"])
            gate_reason = str(ev["gate_reason"])
          else:
            gate.reset()
            accepted.append(det)
            centers.append(ctr)
            if det.n_corners > best_corners:
              best_img, best_corners = frame.copy(), int(det.n_corners)
            cal_new = try_solve_live_intrinsics(
                accepted,
                spec,
                (cam.width, cam.height),
                tilted_view_count=state.tilted_view_count() + ev["tilted_inc"],
            )
            if cal_new is not None:
              if cal is not None and cal.get("n_views") != cal_new.get(
                  "n_views"
              ):
                prev_cal = cal
              cal = cal_new
            captured = True
            gate_status = "captured"
            gate_reason = (
                f"Captured View #{len(accepted)} (manual)!"
                if manual_cap
                else f"Captured View #{len(accepted)}!"
            )

      state.update_live_frame(
          frame,
          det,
          elapsed_s=elapsed,
          gate_status=gate_status,
          gate_reason=gate_reason,
          min_dist_to_prev_px=min_dist,
          captured_view=captured,
          cal=cal if (captured and cal_new is not None) else None,
          demo_state=cam.get_demo_state(),
          alignment=align_eval,
          hold_progress=hold_progress,
      )

      _drain_removed_views()
      converged = bool(
          captured
          and cal_new is not None
          and cal is not None
          and state.check_convergence(cal, prev_cal, int(cal["n_views"]))[
              "converged"
          ]
      )
      if converged or (state.should_finish_early() and len(accepted) >= 4):
        if _drain_removed_views():
          converged = bool(
              cal is not None
              and state.check_convergence(cal, prev_cal, int(cal["n_views"]))[
                  "converged"
              ]
          )
        if not converged and not (
            state.should_finish_early() and len(accepted) >= 4
        ):
          time.sleep(0.06)
          continue
        if cal is None:
          cal = clib.calibrate_intrinsics_from_detections(
              accepted, spec, (cam.width, cam.height)
          )
        cal["camera"] = cam.name
        cal["board_spec"] = spec.to_dict()
        # Import sibling helper lazily to avoid circular import at load time.
        import calibration_runner as cr  # pylint: disable=g-import-not-at-top

        ov_img = (
            cr._render_wave_intrinsics_overlay(best_img, accepted, cal)  # pylint: disable=protected-access
            if best_img is not None
            else None
        )
        cal["saved_path"] = str(
            clib.atomic_write_json(out_dir / f"intrinsics_{cam.name}.json", cal)
        )
        cam.set_pose(cancel_auto=True)
        state.set_final_result(cal, overlay_img=ov_img, converged=converged)
        solved_done = True

      time.sleep(0.06)
  except KeyboardInterrupt:
    pass
  finally:
    server.stop()


# --- Self-Contained Offline HTML / CSS / JS Dashboard ---

_DASHBOARD_HTML = r"""<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8" />
<meta name="viewport" content="width=device-width, initial-scale=1" />
<title>ChArUco Wave Calibration</title>
<style>
:root {
  --bg: #f1f5f9;
  --surface: #ffffff;
  --surface-alt: #f8fafc;
  --border: #e2e8f0;
  --text: #0f172a;
  --muted: #64748b;
  --accent: #2563eb;
  --ok: #16a34a;
  --ok-bg: #dcfce7;
  --ok-fg: #166534;
  --warn: #d97706;
  --warn-bg: #fef3c7;
  --warn-fg: #92400e;
  --err: #dc2626;
  --err-bg: #fee2e2;
  --err-fg: #991b1b;
}
* { box-sizing: border-box; }
body {
  margin: 0;
  padding: 10px 14px 20px;
  background: var(--bg);
  color: var(--text);
  font: 13px/1.4 -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif;
}
.mono { font-family: ui-monospace, SFMono-Regular, Menlo, Consolas, monospace; font-variant-numeric: tabular-nums; }
.shell { max-width: 920px; margin: 0 auto; }

/* Fixed-height single-line top bar: zero vertical wrapping/jumping. */
.topbar {
  height: 46px;
  display: flex;
  flex-wrap: nowrap;
  justify-content: space-between;
  align-items: center;
  gap: 10px;
  background: var(--surface);
  border: 1px solid var(--border);
  border-radius: 10px;
  padding: 0 12px;
  margin-bottom: 8px;
  overflow: hidden;
}
.brand {
  display: flex;
  align-items: center;
  gap: 8px;
  min-width: 0;
  flex: 1 1 auto;
  overflow: hidden;
}
.cam-label {
  font-size: 14px;
  font-weight: 700;
  white-space: nowrap;
  overflow: hidden;
  text-overflow: ellipsis;
}
.pill {
  display: inline-flex;
  align-items: center;
  gap: 5px;
  padding: 3px 9px;
  border-radius: 999px;
  font-size: 12px;
  font-weight: 700;
  font-variant-numeric: tabular-nums;
  white-space: nowrap;
  flex-shrink: 0;
  border: 1px solid var(--border);
  background: var(--surface-alt);
  color: var(--text);
}
.pill-live { background: #dbeafe; color: #1d4ed8; border-color: #bfdbfe; }
.pill-ok { background: var(--ok-bg); color: var(--ok-fg); border-color: #bbf7d0; }
.pill-warn { background: var(--warn-bg); color: var(--warn-fg); border-color: #fde68a; }
.pill-err { background: var(--err-bg); color: var(--err-fg); border-color: #fecaca; }

.controls {
  display: flex;
  flex-wrap: nowrap;
  align-items: center;
  gap: 6px;
  flex-shrink: 0;
}
button.btn {
  border: 1px solid var(--border);
  background: var(--surface);
  color: var(--text);
  border-radius: 7px;
  padding: 5px 10px;
  font-size: 12px;
  font-weight: 600;
  white-space: nowrap;
  cursor: pointer;
}
button.btn:hover:not(:disabled) { background: var(--surface-alt); border-color: #cbd5e1; }
button.btn:disabled { opacity: 0.45; cursor: not-allowed; }
button.btn-primary { background: var(--accent); color: #fff; border-color: var(--accent); }
button.btn-ok { background: var(--ok); color: #fff; border-color: var(--ok); }
button.btn-danger { color: var(--err-fg); border-color: #fecaca; background: #fff5f5; }
button.btn-active { background: #dbeafe; color: #1d4ed8; border-color: #93c5fd; }

/* Fixed single-line coaching / status bar above video: never changes height. */
.prompt-bar {
  height: 44px;
  display: flex;
  flex-wrap: nowrap;
  align-items: center;
  justify-content: space-between;
  gap: 10px;
  padding: 0 14px;
  margin-bottom: 8px;
  border-radius: 10px;
  background: #0f172a;
  color: #f8fafc;
  overflow: hidden;
}
.prompt-bar.ok { background: #166534; }
.prompt-bar.warn { background: #92400e; }
.prompt-bar.err { background: #991b1b; }
.prompt-main {
  font-size: 15px;
  font-weight: 700;
  white-space: nowrap;
  overflow: hidden;
  text-overflow: ellipsis;
  min-width: 0;
  flex: 1 1 auto;
}
.prompt-hint {
  font-size: 11px;
  color: #cbd5e1;
  white-space: nowrap;
  flex-shrink: 0;
}

.card {
  background: var(--surface);
  border: 1px solid var(--border);
  border-radius: 10px;
  overflow: hidden;
  margin-bottom: 10px;
}
.viewport-wrap {
  position: relative;
  width: 100%;
  background: #0b1120;
  aspect-ratio: 4 / 3;
  overflow: hidden;
  user-select: none;
}
.viewport-wrap.flash-ok { box-shadow: inset 0 0 0 6px #22c55e; }
.viewport-wrap img.feed { width: 100%; height: 100%; object-fit: contain; display: block; }
.viewport-wrap.mirrored img.feed { transform: scaleX(-1); }
.viewport-wrap svg.overlay { position: absolute; inset: 0; width: 100%; height: 100%; pointer-events: none; }
.viewport-wrap.demo-draggable { cursor: grab; }
.viewport-wrap.demo-draggable:active { cursor: grabbing; }

/* Single calm fixed-height live cue pill at bottom of video. */
.cue-wrap {
  position: absolute;
  left: 50%;
  bottom: 12px;
  transform: translateX(-50%);
  width: min(88%, 420px);
  pointer-events: none;
}
.cue-pill {
  height: 36px;
  display: flex;
  align-items: center;
  justify-content: center;
  padding: 0 14px;
  border-radius: 10px;
  background: rgba(15, 23, 42, 0.86);
  color: #f8fafc;
  border: 1px solid rgba(255, 255, 255, 0.18);
  font-size: 13px;
  font-weight: 700;
  white-space: nowrap;
  overflow: hidden;
  text-overflow: ellipsis;
}
.cue-pill.ok { border-color: #22c55e; color: #bbf7d0; }
.cue-pill.warn { border-color: #f59e0b; color: #fde68a; }
.cue-pill.err { border-color: #ef4444; color: #fecaca; }
.hold-bar-bg {
  height: 4px;
  margin-top: 4px;
  border-radius: 99px;
  background: rgba(255, 255, 255, 0.18);
  overflow: hidden;
  opacity: 0;
  transition: opacity 0.12s;
}
.hold-bar-bg.show { opacity: 1; }
.hold-bar-fg { height: 100%; width: 0%; background: #22c55e; transition: width 0.08s linear; }

.toast {
  position: absolute;
  top: 12px;
  left: 50%;
  transform: translateX(-50%) translateY(-6px);
  background: rgba(22, 163, 74, 0.94);
  color: #fff;
  padding: 5px 14px;
  border-radius: 999px;
  font-size: 12px;
  font-weight: 700;
  opacity: 0;
  transition: opacity 0.16s, transform 0.16s;
  pointer-events: none;
}
.toast.show { opacity: 1; transform: translateX(-50%) translateY(0); }

.demo-bar {
  background: #eff6ff;
  border-top: 1px solid #bfdbfe;
  padding: 10px 12px;
}
.demo-hdr { display: flex; justify-content: space-between; align-items: center; flex-wrap: wrap; gap: 6px; margin-bottom: 8px; }
.demo-sliders { display: grid; grid-template-columns: repeat(auto-fit, minmax(140px, 1fr)); gap: 8px 12px; }
.slider-grp label { display: flex; justify-content: space-between; font-size: 11px; font-weight: 600; color: #1e3a8a; }
.slider-grp input[type=range] { width: 100%; margin: 2px 0 0; accent-color: #2563eb; }

.overlay-hdr {
  padding: 8px 12px;
  background: var(--surface-alt);
  border-bottom: 1px solid var(--border);
  font-size: 12px;
  font-weight: 700;
  display: flex;
  justify-content: space-between;
  gap: 8px;
}
.overlay-result { padding: 10px 12px; }
.overlay-result img { width: 100%; border-radius: 6px; border: 1px solid var(--border); display: block; }

/* Collapsed Details & Advanced drawer below the video. */
details.drawer {
  background: var(--surface);
  border: 1px solid var(--border);
  border-radius: 10px;
  overflow: hidden;
}
details.drawer > summary {
  padding: 9px 12px;
  background: var(--surface-alt);
  font-size: 12px;
  font-weight: 700;
  cursor: pointer;
  list-style: none;
  display: flex;
  justify-content: space-between;
  align-items: center;
}
details.drawer[open] > summary { border-bottom: 1px solid var(--border); }
.drawer-body { padding: 12px; display: flex; flex-direction: column; gap: 12px; }
.toggles { display: flex; flex-wrap: wrap; gap: 10px; align-items: center; font-size: 12px; color: var(--muted); }
.toggles label { display: inline-flex; align-items: center; gap: 4px; cursor: pointer; }
.metrics-grid { display: grid; grid-template-columns: repeat(auto-fit, minmax(140px, 1fr)); gap: 8px; }
.m-item { background: var(--surface-alt); border: 1px solid var(--border); border-radius: 6px; padding: 6px 8px; }
.m-k { font-size: 10px; text-transform: uppercase; color: var(--muted); }
.m-v { font-size: 12px; font-weight: 700; margin-top: 2px; }

.outlier-banner {
  display: none;
  justify-content: space-between;
  align-items: center;
  gap: 8px;
  flex-wrap: wrap;
  background: var(--warn-bg);
  border: 1px solid #fcd34d;
  color: var(--warn-fg);
  border-radius: 8px;
  padding: 7px 10px;
  font-size: 12px;
}
.outlier-banner.show { display: flex; }

.gallery { display: grid; grid-template-columns: repeat(auto-fill, minmax(140px, 1fr)); gap: 8px; }
.view-card { border: 1px solid var(--border); border-radius: 8px; overflow: hidden; background: var(--surface); cursor: pointer; }
.view-card.outlier { border-color: #f59e0b; box-shadow: 0 0 0 2px rgba(245, 158, 11, 0.25); }
.view-card img { width: 100%; aspect-ratio: 4 / 3; object-fit: cover; display: block; background: #0f172a; }
.view-meta { padding: 5px 7px; font-size: 11px; }
.view-top { display: flex; justify-content: space-between; align-items: center; margin-bottom: 2px; }
.badge-v { padding: 1px 6px; border-radius: 999px; font-size: 10px; font-weight: 700; }
.badge-ok { background: var(--ok-bg); color: var(--ok-fg); }
.badge-warn { background: var(--warn-bg); color: var(--warn-fg); }
.badge-err { background: var(--err-bg); color: var(--err-fg); }

.lightbox {
  display: none; position: fixed; inset: 0; background: rgba(15, 23, 42, 0.78);
  z-index: 1000; align-items: center; justify-content: center; padding: 20px;
}
.lightbox.open { display: flex; }
.lightbox-box { background: var(--surface); border-radius: 10px; max-width: 820px; width: 100%; padding: 12px; }
.lightbox-box img { width: 100%; max-height: 68vh; object-fit: contain; border-radius: 6px; background: #0f172a; }
.lightbox-ftr { display: flex; justify-content: space-between; align-items: center; margin-top: 10px; flex-wrap: wrap; gap: 8px; }
</style>
</head>
<body>
<div class="shell">

  <div class="topbar">
    <div class="brand">
      <span id="camLabel" class="cam-label">ChArUco Wave Calibration</span>
      <span id="progPill" class="pill pill-live mono">0 / 12 · 0%</span>
    </div>
    <div class="controls">
      <button id="btnSkipTarget" class="btn" title="Skip unreachable target area" onclick="sendCtrl({action:'skip_target'})">Skip</button>
      <button id="btnCaptureNow" class="btn" title="Capture current sharp frame now (Space)" onclick="sendCtrl({action:'capture_now'})">Capture</button>
      <button id="btnPause" class="btn" onclick="sendCtrl({action:'toggle_pause'})">Pause</button>
      <button id="btnFinish" class="btn btn-ok" disabled onclick="sendCtrl({action:'finish_now'})">Finish</button>
    </div>
  </div>

  <div id="promptBar" class="prompt-bar">
    <span id="promptMain" class="prompt-main">Waiting for camera stream...</span>
    <span id="promptHint" class="prompt-hint">Keep board flat &amp; rigid — do NOT fold, bend, or curl</span>
  </div>

  <div class="card">
    <div id="viewportWrap" class="viewport-wrap">
      <img id="liveFeed" class="feed" src="/stream.mjpg" alt="Live Camera Feed" />
      <svg id="overlaySvg" class="overlay" viewBox="0 0 640 480" preserveAspectRatio="xMidYMid meet"></svg>
      <div id="captureToast" class="toast">Captured!</div>
      <div class="cue-wrap">
        <div id="cuePill" class="cue-pill">Waiting for frame...</div>
        <div id="holdBarBg" class="hold-bar-bg"><div id="holdBarFg" class="hold-bar-fg"></div></div>
      </div>
    </div>

    <div id="demoBar" class="demo-bar" style="display:none">
      <div class="demo-hdr">
        <strong style="font-size:12px;color:#1e3a8a">Interactive Simulator (drag video to move virtual board)</strong>
        <div class="controls">
          <button class="btn btn-primary" onclick="sendCtrl({action:'demo_move_to_target'})">Move to Target</button>
          <button id="btnAutoRun" class="btn" onclick="toggleAutoRun()">Auto-Run All</button>
          <button id="btnBlur" class="btn" onclick="toggleBlur()">Blur</button>
          <button class="btn btn-danger" onclick="sendCtrl({action:'demo_reset'})">Reset</button>
        </div>
      </div>
      <div class="demo-sliders">
        <div class="slider-grp">
          <label><span>Yaw</span><span id="valYaw" class="mono">0°</span></label>
          <input id="slYaw" type="range" min="-45" max="45" value="0" oninput="onDemoSlider()" />
        </div>
        <div class="slider-grp">
          <label><span>Pitch</span><span id="valPitch" class="mono">0°</span></label>
          <input id="slPitch" type="range" min="-45" max="45" value="0" oninput="onDemoSlider()" />
        </div>
        <div class="slider-grp">
          <label><span>Roll</span><span id="valRoll" class="mono">0°</span></label>
          <input id="slRoll" type="range" min="-35" max="35" value="0" oninput="onDemoSlider()" />
        </div>
        <div class="slider-grp">
          <label><span>Size</span><span id="valScale" class="mono">34%</span></label>
          <input id="slScale" type="range" min="18" max="50" value="34" oninput="onDemoSlider()" />
        </div>
      </div>
    </div>
  </div>

  <div id="finalResultCard" class="card" style="display:none">
    <div class="overlay-hdr">
      <span id="finalResultTitle">Raw vs. Undistorted Verification</span>
      <span id="savedPathLbl" class="mono" style="font-weight:500;color:var(--muted)"></span>
    </div>
    <div class="overlay-result">
      <img id="finalOverlayImg" alt="Raw vs Undistorted Verification" />
    </div>
  </div>

  <details id="detailsDrawer" class="drawer">
    <summary>
      <span>Details &amp; Advanced</span>
      <span id="drawerSummary" class="mono" style="color:var(--muted);font-weight:500">0 views · RMSE --</span>
    </summary>
    <div class="drawer-body">
      <div class="toggles">
        <button id="btnGuidedMode" class="btn btn-active" onclick="sendCtrl({action:'toggle_guided'})">Mode: Guided</button>
        <button id="btnSound" class="btn" onclick="toggleSound()">Sound: Off</button>
        <button id="btnExtend" class="btn" onclick="sendCtrl({action:'extend_time', seconds:120})">+2 min</button>
        <label><input type="checkbox" id="optGuide" checked onchange="renderOverlay()" /> Target guide</label>
        <label><input type="checkbox" id="optGrid" checked onchange="renderOverlay()" /> 6×4 grid</label>
        <label><input type="checkbox" id="optCorners" checked onchange="renderOverlay()" /> Corners</label>
        <label><input type="checkbox" id="optMirror" onchange="toggleMirror()" /> Mirror</label>
      </div>

      <div class="metrics-grid">
        <div class="m-item"><div class="m-k">Reproj RMSE</div><div id="mRmse" class="m-v mono">--</div></div>
        <div class="m-item"><div class="m-k">K Stability</div><div id="mStab" class="m-v mono">--</div></div>
        <div class="m-item"><div class="m-k">fx / fy (px)</div><div id="intrF" class="m-v mono">--</div></div>
        <div class="m-item"><div class="m-k">cx / cy (px)</div><div id="intrC" class="m-v mono">--</div></div>
        <div class="m-item"><div class="m-k">k1, k2</div><div id="intrK" class="m-v mono">--</div></div>
        <div class="m-item"><div class="m-k">Sharpness</div><div id="intrSharp" class="m-v mono">--</div></div>
        <div class="m-item"><div class="m-k">Tilts (L/R/U/D)</div><div id="mTilts" class="m-v mono">--</div></div>
        <div class="m-item"><div class="m-k">Depth (N/M/F)</div><div id="mScales" class="m-v mono">--</div></div>
      </div>

      <div id="outlierBanner" class="outlier-banner">
        <span id="outlierTxt"></span>
        <button id="btnRemoveOutlier" class="btn btn-danger" onclick="removeSuggestedOutlier()">Remove Outlier</button>
      </div>

      <div>
        <div id="galleryEmpty" style="color:var(--muted);font-size:12px">No views captured yet.</div>
        <div id="gallery" class="gallery"></div>
      </div>
    </div>
  </details>

</div>

<div id="lightbox" class="lightbox" onclick="if(event.target===this)closeLightbox()">
  <div class="lightbox-box">
    <img id="lbImg" alt="Captured View" />
    <div class="lightbox-ftr">
      <div id="lbMeta" style="font-size:12px"></div>
      <div class="controls">
        <button id="lbRemoveBtn" class="btn btn-danger" onclick="removeLightboxView()">Remove View</button>
        <button class="btn" onclick="closeLightbox()">Close</button>
      </div>
    </div>
  </div>
</div>

<script>
let latestState = null;
let lastCaptureSeq = 0;
let lastGallerySig = '';
let lastSessionId = null;
let wasDisconnected = false;
let soundEnabled = false;
let audioCtx = null;
let lightboxViewId = null;
let isDraggingDemo = false;
let mirrorEnabled = false;

function esc(v) {
  return String(v == null ? '' : v)
    .replace(/&/g, '&amp;').replace(/</g, '&lt;')
    .replace(/>/g, '&gt;').replace(/"/g, '&quot;');
}

function reloadStream(sessionId) {
  const img = document.getElementById('liveFeed');
  const sid = encodeURIComponent(sessionId || '');
  img.src = `/stream.mjpg?s=${sid}&t=${Date.now()}`;
}

document.getElementById('liveFeed').addEventListener('error', () => {
  setTimeout(() => reloadStream(lastSessionId || ''), 900);
});

function toggleSound() {
  soundEnabled = !soundEnabled;
  const btn = document.getElementById('btnSound');
  btn.textContent = soundEnabled ? 'Sound: On' : 'Sound: Off';
  btn.classList.toggle('btn-active', soundEnabled);
  if (soundEnabled) playBeep(660, 0.08);
}

function playBeep(freq, dur) {
  if (!soundEnabled) return;
  try {
    if (!audioCtx) audioCtx = new (window.AudioContext || window.webkitAudioContext)();
    const osc = audioCtx.createOscillator();
    const gain = audioCtx.createGain();
    osc.type = 'sine';
    osc.frequency.value = freq || 880;
    gain.gain.setValueAtTime(0.08, audioCtx.currentTime);
    gain.gain.exponentialRampToValueAtTime(0.001, audioCtx.currentTime + (dur || 0.12));
    osc.connect(gain);
    gain.connect(audioCtx.destination);
    osc.start();
    osc.stop(audioCtx.currentTime + (dur || 0.12));
  } catch (e) {}
}

function toggleMirror() {
  mirrorEnabled = document.getElementById('optMirror').checked;
  document.getElementById('viewportWrap').classList.toggle('mirrored', mirrorEnabled);
  renderOverlay();
}

async function sendCtrl(payload) {
  try {
    const res = await fetch('/api/control', {
      method: 'POST',
      headers: {'Content-Type': 'application/json'},
      body: JSON.stringify(payload),
    });
    const data = await res.json();
    if (!data.ok && data.error) showToast(data.error, true);
    pollState();
  } catch (e) {}
}

function showToast(msg, isWarn) {
  const el = document.getElementById('captureToast');
  el.textContent = msg;
  el.style.background = isWarn ? 'rgba(217, 119, 6, 0.95)' : 'rgba(22, 163, 74, 0.94)';
  el.classList.add('show');
  clearTimeout(window._toastTimer);
  window._toastTimer = setTimeout(() => el.classList.remove('show'), 1600);
}

function flashCapture(summary) {
  const wrap = document.getElementById('viewportWrap');
  wrap.classList.add('flash-ok');
  setTimeout(() => wrap.classList.remove('flash-ok'), 320);
  showToast('✓ ' + summary, false);
  playBeep(880, 0.11);
}

function renderOverlay() {
  const s = latestState;
  const svg = document.getElementById('overlaySvg');
  if (!s) return;
  const [w, h] = s.resolution || [640, 480];
  svg.setAttribute('viewBox', `0 0 ${w} ${h}`);
  const mx = (x) => mirrorEnabled ? (w - x) : x;
  let out = [];

  const showGrid = document.getElementById('optGrid').checked;
  const showGuide = document.getElementById('optGuide').checked;
  const showCorners = document.getElementById('optCorners').checked;

  // 1. Subtle 6x4 coverage grid directly over the video.
  if (showGrid && s.grid && s.grid.counts) {
    const cw = w / s.grid.cols, ch = h / s.grid.rows;
    for (let r = 0; r < s.grid.rows; r++) {
      for (let c = 0; c < s.grid.cols; c++) {
        const cnt = s.grid.counts[r][c] || 0;
        const x0 = mirrorEnabled ? (w - (c + 1) * cw) : (c * cw);
        const fill = cnt > 0
          ? `rgba(34, 197, 94, ${Math.min(0.20, 0.07 + 0.025 * cnt)})`
          : 'rgba(15, 23, 42, 0.04)';
        out.push(`<rect x="${x0}" y="${r * ch}" width="${cw}" height="${ch}" fill="${fill}" stroke="rgba(255,255,255,0.18)" stroke-width="1" />`);
      }
    }
  }

  // 2. Calm 3D perspective target wireframe (blue -> green when aligned).
  const isDone = (s.status === 'converged' || s.status === 'finished');
  const g = s.guidance;
  const lf = s.live_frame || {};
  const al = lf.alignment || {};
  if (showGuide && !isDone && g && g.quad_px && g.quad_px.length === 4) {
    const aligned = al.aligned != null ? !!al.aligned : ((lf.target_alignment_pct || 0) >= 75);
    const strokeCol = aligned ? '#22c55e' : '#38bdf8';
    const fillCol = aligned ? 'rgba(34, 197, 94, 0.16)' : 'rgba(56, 189, 248, 0.13)';
    const pts = g.quad_px.map(p => `${mx(p[0])},${p[1]}`).join(' ');
    out.push(`<polygon points="${pts}" fill="${fillCol}" stroke="${strokeCol}" stroke-width="3" stroke-dasharray="10 6" />`);
    if (g.grid_lines_px) {
      for (const seg of g.grid_lines_px) {
        out.push(`<line x1="${mx(seg[0][0])}" y1="${seg[0][1]}" x2="${mx(seg[1][0])}" y2="${seg[1][1]}" stroke="${strokeCol}" stroke-opacity="0.45" stroke-width="1.5" stroke-dasharray="5 5" />`);
      }
    }
    for (const p of g.quad_px) {
      out.push(`<circle cx="${mx(p[0])}" cy="${p[1]}" r="4.5" fill="${strokeCol}" stroke="#0f172a" stroke-width="1.5" />`);
    }
    if (g.normal_arrow_px && g.normal_arrow_px.length === 2) {
      const a0 = g.normal_arrow_px[0], a1 = g.normal_arrow_px[1];
      out.push(`<line x1="${mx(a0[0])}" y1="${a0[1]}" x2="${mx(a1[0])}" y2="${a1[1]}" stroke="#facc15" stroke-width="2.5" stroke-linecap="round" />`);
      out.push(`<circle cx="${mx(a1[0])}" cy="${a1[1]}" r="4" fill="#facc15" />`);
    }
  }

  // 3. Live detected board corners.
  if (showCorners && lf.board_visible) {
    const col = (lf.gate_status === 'captured' || lf.gate_status === 'ready' || lf.gate_status === 'holding') ? '#22c55e'
              : (lf.gate_status === 'blurry' || lf.gate_status === 'too_close' || lf.gate_status === 'moving'
                 || lf.gate_status === 'misaligned_pos' || lf.gate_status === 'misaligned_tilt' || lf.gate_status === 'misaligned_scale') ? '#f59e0b'
              : '#ef4444';
    if (lf.quad_px && lf.quad_px.length === 4) {
      const qpts = lf.quad_px.map(p => `${mx(p[0])},${p[1]}`).join(' ');
      out.push(`<polygon points="${qpts}" fill="none" stroke="${col}" stroke-width="2" />`);
    }
    if (lf.corners_px) {
      for (const p of lf.corners_px) {
        out.push(`<circle cx="${mx(p[0])}" cy="${p[1]}" r="3" fill="${col}" stroke="#0f172a" stroke-width="0.8" />`);
      }
    }
  }
  svg.innerHTML = out.join('');
}

function buildLiveCue(s) {
  const lf = s.live_frame || {};
  const al = lf.alignment || {};
  if (s.status === 'converged') return {txt: 'Calibration complete!', cls: 'ok', hold: 0};
  if (s.status === 'finished') return {txt: 'Stopped early (incomplete)', cls: 'warn', hold: 0};
  if (s.status === 'paused') return {txt: 'Paused — click Resume', cls: 'warn', hold: 0};
  if (!lf.board_visible) return {txt: 'Show ChArUco board to camera', cls: 'err', hold: 0};
  if (lf.gate_status === 'few_corners') return {txt: `Show more of board (${lf.n_corners}/6 corners)`, cls: 'err', hold: 0};
  if (lf.gate_status === 'blurry') return {txt: 'Hold steadier (blurry)', cls: 'warn', hold: 0};
  if (lf.gate_status === 'too_close') return {txt: 'Move to next blue target', cls: 'warn', hold: 0};
  if (lf.gate_status === 'captured') return {txt: `✓ Captured ${s.progress.views_accepted}/${s.progress.target_views}`, cls: 'ok', hold: 1};
  if (lf.gate_status === 'holding') return {txt: 'Hold steady...', cls: 'ok', hold: al.hold_progress || 0.15};
  if (lf.gate_status === 'moving') return {txt: 'Hold steady on target', cls: 'warn', hold: 0};
  if (lf.gate_status === 'misaligned_pos') return {txt: al.pos_hint || 'Move into blue target', cls: 'warn', hold: 0};
  if (lf.gate_status === 'misaligned_tilt') return {txt: al.tilt_hint || 'Match target tilt', cls: 'warn', hold: 0};
  if (lf.gate_status === 'misaligned_scale') return {txt: al.scale_hint || 'Adjust distance', cls: 'warn', hold: 0};
  return {txt: lf.gate_reason || 'Ready', cls: 'ok', hold: 0};
}

function renderState(s) {
  latestState = s;

  // Auto-reconnect MJPEG stream when a new calibration session starts.
  const sessionChanged = !!(s.session_id && lastSessionId !== null && s.session_id !== lastSessionId);
  if (sessionChanged) {
    lastCaptureSeq = 0;
    lastGallerySig = '';
    reloadStream(s.session_id);
  } else if (s.session_id && wasDisconnected) {
    reloadStream(s.session_id);
  }
  if (s.session_id) lastSessionId = s.session_id;
  wasDisconnected = false;

  const p = s.progress;
  const covPct = Math.round((p.grid_coverage || 0) * 100);
  const isConverged = s.status === 'converged';
  const isIncomplete = s.status === 'finished';
  const isDone = isConverged || isIncomplete;
  const guidedOn = s.guided !== false;

  document.getElementById('camLabel').textContent = `${s.camera_name} (${s.resolution[0]}×${s.resolution[1]})`;
  const pill = document.getElementById('progPill');
  pill.textContent = `${p.views_accepted} / ${p.target_views} · ${covPct}%`;
  pill.className = 'pill mono ' + (
    isConverged ? 'pill-ok' : isIncomplete || s.status === 'paused' ? 'pill-warn' : s.status === 'error' ? 'pill-err' : 'pill-live'
  );

  document.getElementById('btnSkipTarget').disabled = isDone || !guidedOn;
  document.getElementById('btnCaptureNow').disabled = isDone || s.paused;
  document.getElementById('btnPause').textContent = s.paused ? 'Resume' : 'Pause';
  document.getElementById('btnPause').disabled = isDone;
  document.getElementById('btnFinish').disabled = isDone || (p.views_accepted < 4);
  const btnMode = document.getElementById('btnGuidedMode');
  btnMode.textContent = guidedOn ? 'Mode: Guided' : 'Mode: Free-wave';
  btnMode.classList.toggle('btn-active', guidedOn);
  btnMode.disabled = isDone;
  document.getElementById('btnExtend').disabled = isDone;

  if (s.last_capture_event && s.last_capture_event.seq > lastCaptureSeq) {
    if (lastCaptureSeq > 0 || s.last_capture_event.seq === 1) flashCapture(s.last_capture_event.summary);
    lastCaptureSeq = s.last_capture_event.seq;
  } else if (!s.last_capture_event) {
    lastCaptureSeq = 0;
  }

  // Single-line prompt / honest completion bar.
  const bar = document.getElementById('promptBar');
  const pMain = document.getElementById('promptMain');
  const pHint = document.getElementById('promptHint');
  bar.className = 'prompt-bar' + (
    isConverged ? ' ok' : isIncomplete ? ' warn' : s.status === 'error' ? ' err' : ''
  );
  if (isConverged && s.calibration) {
    pMain.textContent = `Calibration Complete — ${s.calibration.n_views} views · ${s.calibration.reproj_rmse_px.toFixed(2)} px RMSE · ${Math.round(s.calibration.grid_coverage * 100)}% coverage`;
    pHint.textContent = 'Ready for sweep-capture';
  } else if (isIncomplete) {
    const rmseTxt = s.calibration ? ` · ${s.calibration.reproj_rmse_px.toFixed(2)} px RMSE` : '';
    pMain.textContent = `Stopped Early (Incomplete) — ${p.views_accepted}/${p.target_views} views · ${covPct}% coverage${rmseTxt}`;
    pHint.textContent = 'Consider re-running';
  } else if (s.status === 'error') {
    pMain.textContent = `Error: ${s.error_message || 'Calibration failed'}`;
    pHint.textContent = '';
  } else if (s.guidance) {
    const zLbl = s.guidance.zone_label ? (s.guidance.zone_label.charAt(0).toUpperCase() + s.guidance.zone_label.slice(1)) : 'Target';
    const act = s.guidance.tilt_action || '';
    const scaleH = s.guidance.scale_hint ? ` · ${s.guidance.scale_hint}` : '';
    pMain.textContent = act ? `${zLbl} · ${act}${scaleH}` : s.guidance.headline;
    pHint.textContent = p.views_accepted === 0
      ? 'Keep board flat & rigid — do NOT fold, bend, or curl'
      : (p.tour_step ? `Stop ${p.tour_step}/${p.tour_total || 12}` : '');
  }

  // Single calm bottom live cue + hold-steady bar.
  const cue = buildLiveCue(s);
  const cueEl = document.getElementById('cuePill');
  cueEl.textContent = cue.txt;
  cueEl.className = 'cue-pill ' + cue.cls;
  const hBg = document.getElementById('holdBarBg');
  const hFg = document.getElementById('holdBarFg');
  hBg.classList.toggle('show', cue.hold > 0);
  hFg.style.width = `${Math.round(Math.min(1, Math.max(0, cue.hold)) * 100)}%`;

  // Final verification image card (honest title for converged vs incomplete).
  const finalCard = document.getElementById('finalResultCard');
  if (isDone && s.calibration && s.calibration.has_overlay) {
    finalCard.style.display = 'block';
    document.getElementById('finalResultTitle').textContent = isConverged
      ? 'Calibration Complete: Raw vs. Undistorted Verification'
      : 'Stopped Early (Incomplete): Raw vs. Undistorted Preview';
    document.getElementById('savedPathLbl').textContent = s.calibration.saved_path || '';
    const imgEl = document.getElementById('finalOverlayImg');
    if (!imgEl.dataset.loaded) {
      imgEl.src = '/api/overlay.png?t=' + Date.now();
      imgEl.dataset.loaded = '1';
    }
  } else {
    finalCard.style.display = 'none';
    delete document.getElementById('finalOverlayImg').dataset.loaded;
  }

  // Collapsed Details & Advanced metrics.
  const rmseSummary = p.reproj_rmse_px != null ? `${p.reproj_rmse_px.toFixed(2)} px` : '--';
  document.getElementById('drawerSummary').textContent = `${s.views.length} views · RMSE ${rmseSummary}`;
  document.getElementById('mRmse').textContent = p.reproj_rmse_px != null
    ? `${p.reproj_rmse_px.toFixed(2)} px (<= ${p.max_rmse_px.toFixed(1)})`
    : `waiting (${p.views_accepted}/4)`;
  const ks = p.k_stability || {};
  if (ks.dfx_pct != null) {
    const dfMax = Math.max(ks.dfx_pct, ks.dfy_pct || 0).toFixed(2);
    const dcMax = Math.max(ks.dcx_px || 0, ks.dcy_px || 0).toFixed(1);
    document.getElementById('mStab').textContent = ks.stable ? `Stable (Δf ${dfMax}%)` : `Settling (Δf ${dfMax}%, Δc ${dcMax}px)`;
  } else {
    document.getElementById('mStab').textContent = 'waiting';
  }
  const lf = s.live_frame || {};
  document.getElementById('intrSharp').textContent = `${lf.sharpness ?? '--'} / ${lf.min_sharpness ?? '--'}`;
  if (s.calibration) {
    document.getElementById('intrF').textContent = `${s.calibration.fx} / ${s.calibration.fy}`;
    document.getElementById('intrC').textContent = `${s.calibration.cx} / ${s.calibration.cy}`;
    const d = s.calibration.D || [];
    document.getElementById('intrK').textContent = d.length >= 2 ? `${Number(d[0]).toFixed(3)}, ${Number(d[1]).toFixed(3)}` : '--';
  } else {
    document.getElementById('intrF').textContent = '--';
    document.getElementById('intrC').textContent = '--';
    document.getElementById('intrK').textContent = '--';
  }
  const tCnt = (s.diversity && s.diversity.tilts) || {};
  document.getElementById('mTilts').textContent = `${tCnt.left || 0}/${tCnt.right || 0}/${tCnt.up || 0}/${tCnt.down || 0}`;
  const sCnt = (s.diversity && s.diversity.scales) || {};
  document.getElementById('mScales').textContent = `${sCnt.near || 0}/${sCnt.mid || 0}/${sCnt.far || 0}`;

  // Outlier hint banner inside drawer.
  const ob = document.getElementById('outlierBanner');
  const os = s.outlier_suggestion;
  if (!isDone && os && os.view_id != null) {
    ob.classList.add('show');
    document.getElementById('outlierTxt').textContent =
      `Outlier hint: removing View #${os.index} drops RMSE ${os.current_rmse_px.toFixed(2)} → ${os.without_rmse_px.toFixed(2)} px.`;
    ob.dataset.viewId = String(os.view_id);
  } else {
    ob.classList.remove('show');
    delete ob.dataset.viewId;
  }

  // Captured views gallery inside drawer (guarded by lastGallerySig).
  document.getElementById('galleryEmpty').style.display = s.views.length ? 'none' : 'block';
  const gal = document.getElementById('gallery');
  const galSig = s.views.map(v =>
    `${v.id}:${v.index}:${v.valid}:${v.valid_reason || ''}:${v.reproj_rmse_px ?? ''}:${v.rmse_drop_px ?? ''}:${v.n_corners}:${v.tilt_deg ?? ''}:${v.tilt_bucket || ''}`
  ).join('|');
  if (galSig !== lastGallerySig) {
    lastGallerySig = galSig;
    gal.innerHTML = s.views.map(v => {
      const isOutlier = v.rmse_drop_px != null && v.rmse_drop_px > 0;
      const isWarn = isOutlier || (v.valid && v.valid_reason && v.valid_reason.startsWith('High'));
      const bCls = !v.valid ? 'badge-err' : isWarn ? 'badge-warn' : 'badge-ok';
      const bTxt = !v.valid ? 'Invalid' : isOutlier ? `-${v.rmse_drop_px.toFixed(2)}px` : isWarn ? 'High' : 'Valid';
      const rmseStr = v.reproj_rmse_px != null ? ` · ${v.reproj_rmse_px.toFixed(2)}px` : '';
      const tiltStr = v.tilt_deg != null ? `${Math.round(v.tilt_deg)}° ${v.tilt_bucket}` : v.tilt_bucket;
      return `
        <div class="view-card ${isOutlier ? 'outlier' : ''}" onclick="openLightbox(${v.id})">
          <img src="${v.thumb_url}" alt="View ${v.index}" loading="lazy" />
          <div class="view-meta">
            <div class="view-top"><strong>#${v.index}</strong><span class="badge-v ${bCls}">${bTxt}</span></div>
            <div class="mono" style="color:var(--muted);font-size:10px">${v.n_corners}c · ${tiltStr}${rmseStr}</div>
          </div>
        </div>`;
    }).join('');
  }

  // Demo controls sync.
  const demoBar = document.getElementById('demoBar');
  const vp = document.getElementById('viewportWrap');
  if (s.demo_mode) {
    demoBar.style.display = 'block';
    vp.classList.add('demo-draggable');
    const ds = s.demo_state || {};
    if (!isDraggingDemo && ds.yaw_deg != null) {
      document.getElementById('slYaw').value = Math.round(ds.yaw_deg);
      document.getElementById('valYaw').textContent = `${Math.round(ds.yaw_deg)}°`;
      document.getElementById('slPitch').value = Math.round(ds.pitch_deg);
      document.getElementById('valPitch').textContent = `${Math.round(ds.pitch_deg)}°`;
      document.getElementById('slRoll').value = Math.round(ds.roll_deg);
      document.getElementById('valRoll').textContent = `${Math.round(ds.roll_deg)}°`;
      const sp = Math.round((ds.width_frac || 0.34) * 100);
      document.getElementById('slScale').value = sp;
      document.getElementById('valScale').textContent = `${sp}%`;
    }
    const bAuto = document.getElementById('btnAutoRun');
    bAuto.textContent = ds.auto_run ? 'Stop Auto-Run' : 'Auto-Run All';
    bAuto.classList.toggle('btn-active', !!ds.auto_run);
    document.getElementById('btnBlur').classList.toggle('btn-active', !!ds.simulate_blur);
  } else {
    demoBar.style.display = 'none';
    vp.classList.remove('demo-draggable');
  }

  renderOverlay();
}

function openLightbox(viewId) {
  if (!latestState) return;
  const v = latestState.views.find(x => x.id === viewId);
  if (!v) return;
  lightboxViewId = viewId;
  document.getElementById('lbImg').src = v.full_url;
  const rmseStr = v.reproj_rmse_px != null ? ` · RMSE ${v.reproj_rmse_px.toFixed(2)} px` : '';
  document.getElementById('lbMeta').innerHTML =
    `<strong>View #${v.index}</strong> (${esc(v.valid_reason)}) · ${v.n_corners} corners · Tilt ${v.tilt_deg ?? '--'}° (${esc(v.tilt_bucket)})${rmseStr}`;
  const isDone = latestState.status === 'converged' || latestState.status === 'finished';
  document.getElementById('lbRemoveBtn').disabled = isDone;
  document.getElementById('lightbox').classList.add('open');
}
function closeLightbox() { document.getElementById('lightbox').classList.remove('open'); lightboxViewId = null; }
async function removeLightboxView() {
  if (lightboxViewId == null) return;
  const vid = lightboxViewId;
  closeLightbox();
  await sendCtrl({action: 'remove_view', view_id: vid});
}
async function removeSuggestedOutlier() {
  const ob = document.getElementById('outlierBanner');
  const vid = Number(ob.dataset.viewId);
  if (Number.isFinite(vid) && vid > 0) await sendCtrl({action: 'remove_view', view_id: vid});
}

function onDemoSlider() {
  const yaw = Number(document.getElementById('slYaw').value);
  const pitch = Number(document.getElementById('slPitch').value);
  const roll = Number(document.getElementById('slRoll').value);
  const scale = Number(document.getElementById('slScale').value) / 100.0;
  document.getElementById('valYaw').textContent = `${yaw}°`;
  document.getElementById('valPitch').textContent = `${pitch}°`;
  document.getElementById('valRoll').textContent = `${roll}°`;
  document.getElementById('valScale').textContent = `${Math.round(scale * 100)}%`;
  sendCtrl({action: 'demo_set_pose', yaw_deg: yaw, pitch_deg: pitch, roll_deg: roll, width_frac: scale});
}
function toggleAutoRun() {
  const cur = !!(latestState && latestState.demo_state && latestState.demo_state.auto_run);
  sendCtrl({action: 'demo_auto_run', enabled: !cur});
}
function toggleBlur() {
  const cur = !!(latestState && latestState.demo_state && latestState.demo_state.simulate_blur);
  sendCtrl({action: 'demo_set_pose', simulate_blur: !cur});
}

// Spacebar shortcut for manual capture when a target spot is physically tight.
document.addEventListener('keydown', (ev) => {
  if (ev.code === 'Space' && !ev.repeat && document.activeElement.tagName !== 'INPUT' && document.activeElement.tagName !== 'BUTTON') {
    if (latestState && latestState.status !== 'converged' && latestState.status !== 'finished' && !latestState.paused) {
      ev.preventDefault();
      sendCtrl({action: 'capture_now'});
    }
  }
});

(function initDemoDrag() {
  const vp = document.getElementById('viewportWrap');
  let lastSend = 0;
  function sendDragPos(ev) {
    if (!latestState || !latestState.demo_mode) return;
    const now = performance.now();
    if (now - lastSend < 45) return;
    lastSend = now;
    const rect = vp.getBoundingClientRect();
    let u = (ev.clientX - rect.left) / Math.max(rect.width, 1);
    const v = (ev.clientY - rect.top) / Math.max(rect.height, 1);
    if (mirrorEnabled) u = 1.0 - u;
    sendCtrl({action: 'demo_set_pose', u_norm: u, v_norm: v});
  }
  vp.addEventListener('pointerdown', (ev) => {
    if (!latestState || !latestState.demo_mode) return;
    isDraggingDemo = true;
    vp.setPointerCapture(ev.pointerId);
    sendDragPos(ev);
  });
  vp.addEventListener('pointermove', (ev) => { if (isDraggingDemo) sendDragPos(ev); });
  vp.addEventListener('pointerup', () => { isDraggingDemo = false; });
  vp.addEventListener('pointercancel', () => { isDraggingDemo = false; });
})();

async function pollState() {
  try {
    const res = await fetch('/api/state', {cache: 'no-store'});
    if (!res.ok) { wasDisconnected = true; return; }
    const data = await res.json();
    renderState(data);
  } catch (e) {
    wasDisconnected = true;
  }
}

setInterval(pollState, 220);
pollState();
</script>
</body>
</html>
"""


def main(argv: Sequence[str] | None = None) -> int:
  parser = argparse.ArgumentParser(
      description="Live wave-calibrate dashboard (supports interactive --demo)."
  )
  parser.add_argument("--demo", action="store_true", help="Run interactive simulator demo.")
  parser.add_argument("--host", default=DEFAULT_DASHBOARD_HOST)
  parser.add_argument("--port", type=int, default=DEFAULT_DASHBOARD_PORT)
  parser.add_argument("--target-views", type=int, default=DEFAULT_TARGET_VIEWS)
  parser.add_argument("--min-coverage", type=float, default=DEFAULT_MIN_COVERAGE)
  parser.add_argument("--max-rmse-px", type=float, default=DEFAULT_MAX_RMSE_PX)
  args = parser.parse_args(argv)
  if args.demo:
    run_interactive_demo(
        host=args.host,
        port=args.port,
        target_views=args.target_views,
        min_coverage=args.min_coverage,
        max_rmse_px=args.max_rmse_px,
    )
    return 0
  parser.print_help()
  return 0


if __name__ == "__main__":
  sys.exit(main())
