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
"""Mask-free 6-DoF wireframe-to-edge fitting (RAPiD / Drummond-Cipolla).

No segmentation, no binary mask, no `ee_site` name assumptions:
1. Averages signed image gradients `(gx, gy)` across sweep frames (cancels the
   moving background while keeping stationary robot edges sharp and oriented).
2. Projects the 3D robot mesh silhouette edges, samples control points + 2D
   normals, and searches a short 1D line along each normal for the strongest
   orientation-matched image edge.
3. Updates the 6-DoF camera pose with Huber-reweighted Gauss-Newton so the
   wireframe points move onto those matched edges.
"""

from __future__ import annotations

import argparse
from collections.abc import Sequence
import math
import os
import pathlib
import stat
import sys
from typing import Any

import cv2
import mujoco
import numpy as np

_SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
if _SCRIPT_DIR not in sys.path:
  sys.path.insert(0, _SCRIPT_DIR)

import charuco_lib as clib  # pylint: disable=g-import-not-at-top


def _decimate_vertex_cluster(
    verts: np.ndarray, faces: np.ndarray, max_faces: int = 25000
) -> tuple[np.ndarray, np.ndarray]:
  """Fast pure-NumPy grid vertex-clustering decimation for large CAD meshes."""
  if len(faces) <= max_faces or len(verts) == 0:
    return verts, faces
  vmin = np.min(verts, axis=0)
  span = float(np.max(np.max(verts, axis=0) - vmin))
  if span <= 1e-6:
    return verts, faces
  cell = span / 140.0
  v_out, f_out = verts, faces
  for _ in range(8):
    keys = np.floor((verts - vmin) / cell).astype(np.int64)
    _, inv, counts = np.unique(
        keys, axis=0, return_inverse=True, return_counts=True
    )
    inv = inv.reshape(-1)
    v_sum = np.zeros((len(counts), 3), dtype=np.float64)
    np.add.at(v_sum, inv, verts)
    v_new = v_sum / counts[:, None]
    f_rem = inv[faces]
    non_deg = (
        (f_rem[:, 0] != f_rem[:, 1])
        & (f_rem[:, 1] != f_rem[:, 2])
        & (f_rem[:, 0] != f_rem[:, 2])
    )
    f_cand = f_rem[non_deg]
    if f_cand.size == 0:
      break
    # Deduplicate triangles with identical sorted vertex indices.
    f_sorted = np.sort(f_cand, axis=1)
    _, u_idx = np.unique(f_sorted, axis=0, return_index=True)
    f_new = f_cand[u_idx]
    v_out, f_out = v_new, f_new.astype(np.int32)
    if len(f_out) <= max_faces:
      break
    cell *= 1.35
  return v_out, f_out


def _extract_robot_meshes(
    model: mujoco.MjModel,
    data: mujoco.MjData,
    t_ref_world: np.ndarray,
    *,
    body_ids: Sequence[int] | None = None,
    max_faces: int = 25000,
) -> tuple[np.ndarray, np.ndarray]:
  """Extracts visual mesh `(verts_ref, faces)` (decimated if > max_faces)."""
  body_set = set(body_ids) if body_ids is not None else None
  verts_l, faces_l, v_off = [], [], 0
  for g in range(model.ngeom):
    if body_set is not None and int(model.geom_bodyid[g]) not in body_set:
      continue
    if (
        int(model.geom_type[g]) != int(mujoco.mjtGeom.mjGEOM_MESH)
        or int(model.geom_group[g]) > 2
    ):
      continue
    mid = int(model.geom_dataid[g])
    if mid < 0:
      continue
    va, vn = int(model.mesh_vertadr[mid]), int(model.mesh_vertnum[mid])
    fa, fn = int(model.mesh_faceadr[mid]), int(model.mesh_facenum[mid])
    vl = np.asarray(model.mesh_vert[va : va + vn], dtype=np.float64)
    fl = np.asarray(model.mesh_face[fa : fa + fn], dtype=np.int32)
    vw = (data.geom_xmat[g].reshape(3, 3) @ vl.T).T + data.geom_xpos[g]
    vr = (t_ref_world[:3, :3] @ vw.T).T + t_ref_world[:3, 3]
    verts_l.append(vr)
    faces_l.append(fl + v_off)
    v_off += vn

  if not verts_l:
    raise RuntimeError("No visual mesh geoms found in MuJoCo model.")
  verts = np.vstack(verts_l)
  faces = np.vstack(faces_l)
  if max_faces > 0 and len(faces) > max_faces:
    verts, faces = _decimate_vertex_cluster(verts, faces, max_faces=max_faces)
  return verts, faces


def compute_static_gradient_field(
    images: Sequence[np.ndarray],
) -> tuple[np.ndarray, np.ndarray]:
  """Computes signed mean `(gx, gy)` across sweep frames (zero masking)."""
  gx_acc, gy_acc = None, None
  for im in images:
    gray = (
        cv2.cvtColor(im, cv2.COLOR_BGR2GRAY) if im.ndim == 3 else im
    ).astype(np.float32)
    gray = cv2.GaussianBlur(gray, (5, 5), 1.0)
    gx = cv2.Sobel(gray, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(gray, cv2.CV_32F, 0, 1, ksize=3)
    gx_acc = gx if gx_acc is None else gx_acc + gx
    gy_acc = gy if gy_acc is None else gy_acc + gy
  n = float(len(images))
  return gx_acc / n, gy_acc / n


def _clip_tri_near_z(
    pa: np.ndarray, pb: np.ndarray, pc: np.ndarray, z_near: float
) -> list[tuple[np.ndarray, np.ndarray, np.ndarray]]:
  """Sutherland-Hodgman clips a camera-frame triangle against `z >= z_near`."""
  poly = (pa, pb, pc)
  out: list[np.ndarray] = []
  for i in range(3):
    a, b = poly[i], poly[(i + 1) % 3]
    ia, ib = bool(a[2] >= z_near), bool(b[2] >= z_near)
    if ia and ib:
      out.append(b)
    elif ia and not ib:
      t = (z_near - a[2]) / (b[2] - a[2])
      out.append(a + t * (b - a))
    elif not ia and ib:
      t = (z_near - a[2]) / (b[2] - a[2])
      out.append(a + t * (b - a))
      out.append(b)
  if len(out) < 3:
    return []
  return [(out[0], out[k], out[k + 1]) for k in range(1, len(out) - 1)]


def _render_exact_zbuf(
    verts: np.ndarray,
    faces: np.ndarray,
    t_cam_ref: np.ndarray,
    k_mat: np.ndarray,
    wh: tuple[int, int],
    *,
    scale: float = 1.0,
    z_near_m: float = 0.005,
) -> np.ndarray:
  """Perspective-correct `1/z` Z-buffer with vectorized tiny-tri splat."""
  w = max(32, int(round(wh[0] * scale)))
  h = max(24, int(round(wh[1] * scale)))
  fx, fy = float(k_mat[0, 0]) * scale, float(k_mat[1, 1]) * scale
  cx, cy = float(k_mat[0, 2]) * scale, float(k_mat[1, 2]) * scale
  pts_c = (t_cam_ref[:3, :3] @ verts.T).T + t_cam_ref[:3, 3]
  zb = np.full((h, w), np.inf, dtype=np.float32)
  tc = pts_c[faces]
  nrm = np.cross(tc[:, 1] - tc[:, 0], tc[:, 2] - tc[:, 0])
  fr = np.sum(nrm * np.mean(tc, axis=1), axis=1) < 0.0
  in_z = np.max(tc[:, :, 2], axis=1) >= z_near_m
  sel = fr & in_z
  if not np.any(sel):
    return zb
  tc_s = tc[sel]
  all_in = np.min(tc_s[:, :, 2], axis=1) >= z_near_m
  tc_big = tc_s[~all_in]
  if np.any(all_in):
    t_in = tc_s[all_in]
    us = fx * (t_in[:, :, 0] / t_in[:, :, 2]) + cx
    vs = fy * (t_in[:, :, 1] / t_in[:, :, 2]) + cy
    on_scr = (
        (np.max(us, axis=1) >= 0.0)
        & (np.min(us, axis=1) <= w - 1.0)
        & (np.max(vs, axis=1) >= 0.0)
        & (np.min(vs, axis=1) <= h - 1.0)
    )
    t_vis, us, vs = t_in[on_scr], us[on_scr], vs[on_scr]
    # Fast C-level scatter-min for tiny <= 2.5 px triangles.
    tiny = ((np.max(us, axis=1) - np.min(us, axis=1)) <= 2.5) & (
        (np.max(vs, axis=1) - np.min(vs, axis=1)) <= 2.5
    )
    if np.any(tiny):
      uc = np.round(np.mean(us[tiny], axis=1)).astype(np.int32)
      vc = np.round(np.mean(vs[tiny], axis=1)).astype(np.int32)
      zc = np.mean(t_vis[tiny, :, 2], axis=1).astype(np.float32)
      ok = (uc >= 0) & (uc < w) & (vc >= 0) & (vc < h)
      uv_v = np.round(us[tiny]).astype(np.int32).reshape(-1)
      vv_v = np.round(vs[tiny]).astype(np.int32).reshape(-1)
      zv_v = t_vis[tiny, :, 2].astype(np.float32).reshape(-1)
      okv = (uv_v >= 0) & (uv_v < w) & (vv_v >= 0) & (vv_v < h)
      np.minimum.at(zb, (vc[ok], uc[ok]), zc[ok])
      np.minimum.at(zb, (vv_v[okv], uv_v[okv]), zv_v[okv])
    if np.any(~tiny):
      tc_big = (
          np.concatenate([tc_big, t_vis[~tiny]], axis=0)
          if len(tc_big)
          else t_vis[~tiny]
      )
  for tri_p in tc_big:
    pa, pb, pc = tri_p[0], tri_p[1], tri_p[2]
    tris = (
        ((pa, pb, pc),)
        if min(pa[2], pb[2], pc[2]) >= z_near_m
        else _clip_tri_near_z(pa, pb, pc, z_near_m)
    )
    for t0, t1, t2 in tris:
      x0p, y0p = fx * t0[0] / t0[2] + cx, fy * t0[1] / t0[2] + cy
      x1p, y1p = fx * t1[0] / t1[2] + cx, fy * t1[1] / t1[2] + cy
      x2p, y2p = fx * t2[0] / t2[2] + cx, fy * t2[1] / t2[2] + cy
      xa = max(0, int(math.floor(min(x0p, x1p, x2p))))
      xb = min(w - 1, int(math.ceil(max(x0p, x1p, x2p))))
      ya = max(0, int(math.floor(min(y0p, y1p, y2p))))
      yb = min(h - 1, int(math.ceil(max(y0p, y1p, y2p))))
      if xb < xa or yb < ya:
        continue
      denom = (y1p - y2p) * (x0p - x2p) + (x2p - x1p) * (y0p - y2p)
      if abs(denom) < 1e-6:
        continue
      xs = np.arange(xa, xb + 1, dtype=np.float64)[None, :]
      ys = np.arange(ya, yb + 1, dtype=np.float64)[:, None]
      w0 = (
          (y1p - y2p) * (xs - x2p) + (x2p - x1p) * (ys - y2p)
      ) / denom
      w1 = (
          (y2p - y0p) * (xs - x2p) + (x0p - x2p) * (ys - y2p)
      ) / denom
      w2 = 1.0 - w0 - w1
      inside = (w0 >= -1e-4) & (w1 >= -1e-4) & (w2 >= -1e-4)
      if not np.any(inside):
        continue
      iz = w0 / t0[2] + w1 / t1[2] + w2 / t2[2]
      zp = np.where(
          inside & (iz > 1e-6), 1.0 / np.maximum(iz, 1e-6), np.inf
      ).astype(np.float32)
      cur = zb[ya : yb + 1, xa : xb + 1]
      np.minimum(cur, zp, out=cur)
  return zb


def _sample_zbuf_edges(
    zb: np.ndarray,
    t_cam_ref: np.ndarray,
    k_mat: np.ndarray,
    *,
    depth_jump_m: float = 0.005,
    max_points: int = 200,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
  """Extracts (pts_3d, uv_2d, normals_2d, edge_bg, edge_dj) from Z-buffer."""
  h, w = zb.shape
  fin = np.isfinite(zb)
  inner = np.zeros((h, w), dtype=bool)
  inner[2 : h - 2, 2 : w - 2] = True
  bg_n = ~fin[:-2, 1:-1] | ~fin[2:, 1:-1] | ~fin[1:-1, :-2] | ~fin[1:-1, 2:]
  edge_bg = np.zeros((h, w), dtype=bool)
  edge_bg[1:-1, 1:-1] = fin[1:-1, 1:-1] & bg_n
  edge_bg &= inner
  z_fill = np.where(fin, zb, 10.0).astype(np.float32)
  dzx = np.abs(np.diff(z_fill, axis=1, prepend=z_fill[:, :1]))
  dzy = np.abs(np.diff(z_fill, axis=0, prepend=z_fill[:1, :]))
  edge_dj = inner & fin & ~edge_bg & ((dzx > depth_jump_m) | (dzy > depth_jump_m))
  ys, xs = np.nonzero(edge_bg | edge_dj)
  if ys.size == 0:
    empty = np.zeros((0, 2), dtype=np.float64)
    return np.zeros((0, 3)), empty, empty, edge_bg, edge_dj
  if ys.size > max_points:
    idxs = np.linspace(0, ys.size - 1, max_points).astype(int)
    ys, xs = ys[idxs], xs[idxs]
  inv_z = np.where(fin, 1.0 / np.maximum(zb, 1e-4), 0.0).astype(np.float32)
  nx = cv2.Sobel(inv_z, cv2.CV_32F, 1, 0, ksize=3)
  ny = cv2.Sobel(inv_z, cv2.CV_32F, 0, 1, ksize=3)
  n_raw = np.stack([nx[ys, xs], ny[ys, xs]], axis=-1).astype(np.float64)
  n_len = np.linalg.norm(n_raw, axis=1)
  ok = n_len > 1e-6
  if not np.any(ok):
    empty = np.zeros((0, 2), dtype=np.float64)
    return np.zeros((0, 3)), empty, empty, edge_bg, edge_dj
  ys, xs = ys[ok], xs[ok]
  n2 = n_raw[ok] / n_len[ok, None]
  zs = zb[ys, xs].astype(np.float64)
  fx, fy = float(k_mat[0, 0]), float(k_mat[1, 1])
  cx, cy = float(k_mat[0, 2]), float(k_mat[1, 2])
  pc = np.stack([(xs - cx) / fx * zs, (ys - cy) / fy * zs, zs], axis=-1)
  t_rc = clib.invert_se3(t_cam_ref)
  p3 = (t_rc[:3, :3] @ pc.T).T + t_rc[:3, 3]
  uv = np.stack([xs.astype(np.float64), ys.astype(np.float64)], axis=-1)
  return p3, uv, n2, edge_bg, edge_dj


def fit_wireframe_to_edges(
    images: Sequence[np.ndarray],
    model: mujoco.MjModel,
    t_ref_cam_init: np.ndarray,
    k_mat: np.ndarray,
    dist: np.ndarray,
    *,
    t_ref_world: np.ndarray,
    body_ids: Sequence[int] | None = None,
    qpos: np.ndarray | None = None,
    search_radii_px: Sequence[int] = (45, 28, 16, 10, 6),
    iters_per_radius: int = 3,
    min_grad: float = 12.0,
    z_near_m: float = 0.005,
    depth_jump_m: float = 0.005,
    max_points: int = 200,
) -> dict[str, Any]:
  """Fits 6-DoF `T_ref_cam` by pushing Z-buffer edges onto image edges."""
  if not images:
    raise ValueError("images must be non-empty.")
  h, w = images[0].shape[:2]
  if any(im.shape[:2] != (h, w) for im in images[1:]):
    raise ValueError("All images must share the same (height, width) shape.")
  k_mat = clib.validate_finite_array(k_mat, "k_mat", ndim=2)
  if k_mat.shape != (3, 3):
    raise ValueError(f"k_mat must have shape (3, 3), got {k_mat.shape}.")
  d_arr = clib.validate_finite_array(dist, "dist").reshape(-1)
  t_ref_world = clib.validate_finite_array(t_ref_world, "t_ref_world", ndim=2)
  t_ref_cam_init_v = clib.validate_finite_array(
      t_ref_cam_init, "t_ref_cam_init", ndim=2
  )
  if t_ref_world.shape != (4, 4) or t_ref_cam_init_v.shape != (4, 4):
    raise ValueError("t_ref_world and t_ref_cam_init must have shape (4, 4).")
  if qpos is not None:
    qpos = clib.validate_finite_array(qpos, "qpos", ndim=1)
  if np.any(np.abs(d_arr) > 1e-9):
    imgs_u = [cv2.undistort(im, k_mat, d_arr) for im in images]
  else:
    imgs_u = list(images)
  gx, gy = compute_static_gradient_field(imgs_u)

  data = mujoco.MjData(model)
  data.qpos[:] = 0.0 if qpos is None else qpos
  mujoco.mj_fwdPosition(model, data)
  verts, faces = _extract_robot_meshes(
      model, data, t_ref_world, body_ids=body_ids
  )

  fx, fy = float(k_mat[0, 0]), float(k_mat[1, 1])
  cx, cy = float(k_mat[0, 2]), float(k_mat[1, 2])
  t_cam_ref = clib.invert_se3(t_ref_cam_init_v)
  t_cam_ref_init = t_cam_ref.copy()
  zb_init = _render_exact_zbuf(
      verts, faces, t_cam_ref_init, k_mat, (w, h), z_near_m=z_near_m
  )
  _, _, _, bg_init, dj_init = _sample_zbuf_edges(
      zb_init, t_cam_ref_init, k_mat, depth_jump_m=depth_jump_m, max_points=max_points
  )

  last_err_px = float("nan")
  n_matched = 0
  last_jtj = np.zeros((6, 6), dtype=np.float64)
  for rad in search_radii_px:
    sc = 0.5 if rad >= 16 else 1.0
    k_sc = k_mat.copy()
    k_sc[0, :] *= sc
    k_sc[1, :] *= sc
    s_grid = np.arange(-rad, rad + 1, 1.0, dtype=np.float64)
    n_it = min(iters_per_radius, 2) if rad >= 28 else iters_per_radius
    for _ in range(n_it):
      zb = _render_exact_zbuf(
          verts, faces, t_cam_ref, k_mat, (w, h), scale=sc, z_near_m=z_near_m
      )
      pts3, uvs, nrms, _, _ = _sample_zbuf_edges(
          zb, t_cam_ref, k_sc, depth_jump_m=depth_jump_m, max_points=max_points
      )
      if sc != 1.0 and len(uvs):
        uvs = uvs / sc
      if len(pts3) < 12:
        break

      # 1D normal search: push each Z-buffer edge point to the strongest
      # orientation-matched edge along its normal.
      m_pts3, m_nrms, m_tgts, m_dists = [], [], [], []
      for p3, uv, n2 in zip(pts3, uvs, nrms):
        xs = np.round(uv[0] + s_grid * n2[0]).astype(int)
        ys = np.round(uv[1] + s_grid * n2[1]).astype(int)
        ok = (xs >= 1) & (xs < w - 1) & (ys >= 1) & (ys < h - 1)
        if not np.any(ok):
          continue
        xs_v, ys_v, s_v = xs[ok], ys[ok], s_grid[ok]
        g_proj = np.abs(gx[ys_v, xs_v] * n2[0] + gy[ys_v, xs_v] * n2[1])
        score = g_proj * np.exp(-0.5 * (s_v / max(0.75 * rad, 4.0)) ** 2)
        bi = int(np.argmax(score))
        if float(g_proj[bi]) < min_grad:
          continue
        m_pts3.append(p3)
        m_nrms.append(n2)
        m_tgts.append(uv + s_v[bi] * n2)
        m_dists.append(abs(float(s_v[bi])))

      if len(m_pts3) < 10:
        break
      n_matched = len(m_pts3)
      mp3 = np.asarray(m_pts3, dtype=np.float64)
      mn2 = np.asarray(m_nrms, dtype=np.float64)
      mt2 = np.asarray(m_tgts, dtype=np.float64)
      last_err_px = float(np.median(m_dists))

      # Huber-reweighted 6-DoF Gauss-Newton step minimizing normal residual
      # in the undistorted pinhole frame.
      def _normal_res(xi: np.ndarray) -> np.ndarray:
        tc = clib.se3_exp(xi) @ t_cam_ref
        pc = (tc[:3, :3] @ mp3.T).T + tc[:3, 3]
        pz = np.maximum(pc[:, 2], 1e-6)
        pr = np.stack([fx * pc[:, 0] / pz + cx, fy * pc[:, 1] / pz + cy], axis=-1)
        return np.sum(mn2 * (pr - mt2), axis=1)

      r0 = _normal_res(np.zeros(6))
      eps = 1e-5
      j_mat = np.column_stack(
          [(_normal_res(np.eye(6)[c] * eps) - r0) / eps for c in range(6)]
      )
      huber_d = max(2.0, 0.25 * rad)
      w_h = huber_d / np.maximum(huber_d, np.abs(r0))
      jw = j_mat * w_h[:, None]
      jtj = j_mat.T @ jw
      last_jtj = jtj.copy()
      reg = np.diag(np.maximum(np.diag(jtj) * 0.05, 1e-3))
      try:
        step = -np.linalg.solve(jtj + reg, jw.T @ r0)
      except np.linalg.LinAlgError:
        break
      step[:3] = np.clip(step[:3], -0.07, 0.07)
      step[3:6] = np.clip(step[3:6], -0.008, 0.008)
      t_cam_ref = clib.se3_exp(step) @ t_cam_ref
      if (
          float(np.linalg.norm(step[:3])) < 5e-4
          and float(np.linalg.norm(step[3:6])) < 2e-4
      ):
        break

  zb_fit = _render_exact_zbuf(
      verts, faces, t_cam_ref, k_mat, (w, h), z_near_m=z_near_m
  )
  _, _, _, bg_fit, dj_fit = _sample_zbuf_edges(
      zb_fit, t_cam_ref, k_mat, depth_jump_m=depth_jump_m, max_points=max_points
  )
  t_ref_cam_fit = clib.invert_se3(t_cam_ref)
  d_mm, d_deg = clib.pose_delta_mm_deg(t_ref_cam_fit, t_ref_cam_init)

  # Render crisp overlay on the undistorted frame (Orange=Before, Green=BG, Cyan=Jump).
  overlay = (
      cv2.cvtColor(imgs_u[0], cv2.COLOR_GRAY2BGR)
      if imgs_u[0].ndim == 2
      else imgs_u[0].copy()
  )
  overlay[bg_init | dj_init] = (0, 140, 255)
  overlay[dj_fit] = (255, 255, 0)
  overlay[bg_fit] = (0, 255, 0)
  lbl = (
      f"edge err={last_err_px:.2f} px ({n_matched} pts) | shift:"
      f" {d_mm:.1f} mm, {d_deg:.1f} deg"
  )
  cv2.putText(
      overlay, lbl, (12, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 0), 4
  )
  cv2.putText(
      overlay, lbl, (12, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2
  )
  cv2.putText(
      overlay,
      "Orange=Before  Green=Mask-Free Edge Fit",
      (12, 52),
      cv2.FONT_HERSHEY_SIMPLEX,
      0.5,
      (0, 0, 0),
      3,
  )
  cv2.putText(
      overlay,
      "Orange=Before  Green=Mask-Free Edge Fit",
      (12, 52),
      cv2.FONT_HERSHEY_SIMPLEX,
      0.5,
      (255, 255, 255),
      1,
  )
  # Un-damped likelihood information matrix in camera tangent frame
  # `(omega_rad, t_m)` so solver damping is not double-counted as confidence.
  edge_sigma_px = (
      max(1.0, float(last_err_px)) if math.isfinite(last_err_px) else 2.0
  )
  info_cam = 0.5 * (last_jtj + last_jtj.T) / (edge_sigma_px * edge_sigma_px)
  # Weak cap only for returning a finite diagnostic covariance (not in info_cam).
  cap = np.diag(
      [1.0 / math.radians(10.0) ** 2] * 3 + [1.0 / 0.015**2] * 3
  )
  cov_cam = np.linalg.pinv(info_cam + cap)
  cov_cam = 0.5 * (cov_cam + cov_cam.T)
  rot_std_deg = math.degrees(
      math.sqrt(max(0.0, float(np.trace(cov_cam[:3, :3]))))
  )
  pos_std_mm = 1000.0 * math.sqrt(max(0.0, float(np.trace(cov_cam[3:, 3:]))))
  return {
      "T_ref_cam_fit": t_ref_cam_fit,
      "delta_mm": d_mm,
      "delta_deg": d_deg,
      "median_edge_err_px": last_err_px,
      "n_matched_pts": n_matched,
      "info_ee_cam": info_cam,
      "cov_ee_cam": cov_cam,
      "pos_std_mm": pos_std_mm,
      "rot_std_deg": rot_std_deg,
      "overlay_bgr": overlay,
  }


def fit_session_wireframe(
    images: Sequence[np.ndarray],
    xml_path: str | pathlib.Path,
    t_ee_cam_init: np.ndarray,
    k_mat: np.ndarray,
    dist: np.ndarray,
    *,
    ref_site: str | None = None,
    q_full_sample: Sequence[float] | np.ndarray | None = None,
    expected_stat: tuple[int, int] | None = None,
) -> dict[str, Any]:
  """High-level entry point called by `charuco_lib.solve_session`."""
  xml_p = pathlib.Path(str(xml_path))
  if xml_p.suffix.lower() != ".xml":
    raise ValueError(f"Refusing non-XML path: {xml_p}")
  if expected_stat is not None:
    st = os.lstat(xml_p)
    if (
        stat.S_ISLNK(st.st_mode)
        or not stat.S_ISREG(st.st_mode)
        or st.st_size > 20 * 1024 * 1024
        or (st.st_dev, st.st_ino) != expected_stat
    ):
      raise ValueError(f"XML file changed or unsafe: {xml_p}")
  else:
    st = os.stat(xml_p)
    if not stat.S_ISREG(st.st_mode) or st.st_size > 20 * 1024 * 1024:
      raise ValueError(f"Unsafe or oversized XML file: {xml_p}")
  t_ee_cam_init = clib.validate_finite_array(
      t_ee_cam_init, "t_ee_cam_init", ndim=2
  )
  k_mat = clib.validate_finite_array(k_mat, "k_mat", ndim=2)
  dist = clib.validate_finite_array(dist, "dist").reshape(-1)
  model = mujoco.MjModel.from_xml_path(str(xml_p))
  data = mujoco.MjData(model)
  data.qpos[:] = 0.0

  # Apply recorded end-effector joint positions (e.g. open fingers) if present.
  arm_jnts, ee_jnts = [], []
  for j in range(model.njnt):
    name = (
        mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_JOINT, j) or ""
    ).lower()
    jtype = int(model.jnt_type[j])
    if jtype == int(mujoco.mjtJoint.mjJNT_SLIDE) or any(
        tok in name for tok in ("carriage", "finger", "gripper")
    ):
      ee_jnts.append(j)
    elif jtype == int(mujoco.mjtJoint.mjJNT_HINGE):
      arm_jnts.append(j)
  if q_full_sample is not None and ee_jnts:
    qf = clib.validate_finite_array(q_full_sample, "q_full_sample").reshape(-1)
    if qf.size > len(arm_jnts):
      raw_ee = qf[len(arm_jnts) :]
      for idx, j in enumerate(ee_jnts):
        v = float(raw_ee[min(idx, raw_ee.size - 1)])
        lo, hi = float(model.jnt_range[j, 0]), float(model.jnt_range[j, 1])
        # Map normalized [0, 1] open commands (e.g. i2rt YAM) to slide meters.
        if (
            int(model.jnt_type[j]) == int(mujoco.mjtJoint.mjJNT_SLIDE)
            and hi <= 0.15
            and v > hi + 0.02
            and 0.0 <= v <= 1.05
        ):
          v = max(0.0, lo) + np.clip(v, 0.0, 1.0) * (hi - max(0.0, lo))
        data.qpos[int(model.jnt_qposadr[j])] = float(np.clip(v, lo, hi))
  mujoco.mj_fwdPosition(model, data)

  if ref_site:
    sid = int(mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_SITE, ref_site))
    if sid < 0:
      raise ValueError(
          f"Reference site {ref_site!r} not found in MuJoCo model {xml_path}."
      )
    t_w_ref = clib.make_se3(
        data.site_xmat[sid].reshape(3, 3), data.site_xpos[sid]
    )
    ref_body = int(model.site_bodyid[sid])
  else:
    ref_body = (
        int(model.jnt_bodyid[arm_jnts[-1]]) if arm_jnts else model.nbody - 1
    )
    t_w_ref = clib.make_se3(
        data.xmat[ref_body].reshape(3, 3), data.xpos[ref_body]
    )

  subtree = []
  for b in range(1, model.nbody):
    cur = b
    while cur > 0 and cur != ref_body:
      cur = int(model.body_parentid[cur])
    if cur == ref_body and b != ref_body:
      subtree.append(b)

  return fit_wireframe_to_edges(
      images,
      model,
      t_ee_cam_init,
      k_mat,
      dist,
      t_ref_world=clib.invert_se3(t_w_ref),
      body_ids=subtree or [ref_body],
      qpos=data.qpos.copy(),
  )


def main(argv: Sequence[str] | None = None) -> int:
  p = argparse.ArgumentParser(description=__doc__)
  p.add_argument("--session-dir", required=True)
  p.add_argument("--xml-path", required=True)
  p.add_argument("--ref-site", default=None)
  p.add_argument("--use-prior", action="store_true")
  p.add_argument("--output-overlay", default=None)
  args = p.parse_args(argv)

  sdir = pathlib.Path(args.session_dir)
  cal = clib.read_json_safe(sdir / "calibration_result.json")
  info_path = sdir / "session_info.json"
  info = clib.read_json_safe(info_path) if info_path.is_file() else {}
  ref_site = args.ref_site or info.get("ee_site")
  if not ref_site:
    raise ValueError(
        "--ref-site is required when session_info.json has no ee_site."
    )

  sweep_dir = sdir / "sweep"
  sw_dfd = clib._open_dir_safe(sweep_dir)  # pylint: disable=protected-access
  try:
    sm = clib.read_json_safe("samples.json", dir_fd=sw_dfd)
    imgs = [
        clib.read_image_safe(
            clib.validate_safe_id(str(ent["image"]), "sweep image filename"),
            dir_fd=sw_dfd,
        )
        for ent in sm.get("samples", [])
    ]
  finally:
    os.close(sw_dfd)

  t_key = "T_ee_cam_prior" if args.use_prior else "T_ee_cam"
  t_init = np.asarray(cal["eye_in_hand"][t_key], dtype=np.float64)
  intr = sm.get("intrinsics") or cal.get("link_intrinsics_check")
  k_mat = np.asarray(intr["K"], dtype=np.float64).reshape(3, 3)
  dist = np.asarray(intr.get("D", np.zeros(5)), dtype=np.float64).reshape(-1)

  q_full_sample = next(
      (
          ent["q_full"]
          for ent in sm.get("samples", [])
          if ent.get("q_full") is not None
      ),
      None,
  )
  res = fit_session_wireframe(
      imgs,
      args.xml_path,
      t_init,
      k_mat,
      dist,
      ref_site=ref_site,
      q_full_sample=q_full_sample,
  )
  out_p = clib.atomic_write_image(
      pathlib.Path(args.output_overlay or (sdir / "overlay_edge_fit.png")),
      res["overlay_bgr"],
  )
  t_p = np.asarray(cal["eye_in_hand"]["T_ee_cam_prior"], dtype=np.float64)
  dp_mm, dp_deg = clib.pose_delta_mm_deg(res["T_ref_cam_fit"], t_p)
  print(
      f"Mask-free edge fit (init={t_key}): median edge err="
      f"{res['median_edge_err_px']:.2f} px ({res['n_matched_pts']} pts) |"
      f" shift from init: {res['delta_mm']:.1f} mm, {res['delta_deg']:.2f} deg"
      f" | vs CAD prior: {dp_mm:.1f} mm, {dp_deg:.2f} deg | overlay={out_p}"
  )
  return 0


if __name__ == "__main__":
  raise SystemExit(main())
