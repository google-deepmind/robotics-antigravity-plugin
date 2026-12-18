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

"""Markerless RGB-D and 4-bin oriented Chamfer extrinsic camera calibration."""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
import copy
import dataclasses
import functools
import json
import math
import pathlib
import time
from typing import Any

import cv2
import fr3_camera_controller
import fr3_config
import fr3_duo_robot
import fr3_model
import fr3_recording
import fr3_safety
import mujoco
import numpy as np
from scipy import ndimage
from scipy import optimize
from scipy import spatial
from scipy.spatial import transform as spatial_transform

_CV_DIAG = np.diag([1.0, -1.0, -1.0])
_DEFAULT_ZED_BASELINE_M = 0.063
_DISTAL_FINGERTIP_Z_M = 0.220
_MIN_SURVIVING_POSES = 6
_MIN_WRIST_OPP_ARM_FRAC = 0.10
_WRIST_PRIOR_INV = np.array([25.0] * 3 + [10.0] * 3, dtype=np.float64)
_HEAD_PRIOR_INV = np.array([40.0] * 3 + [12.5] * 3, dtype=np.float64)
_XI_BOUNDS = (
    np.array([-0.08] * 3 + [-math.radians(15.0)] * 3, dtype=np.float64),
    np.array([0.08] * 3 + [math.radians(15.0)] * 3, dtype=np.float64),
)
_OVERLAY_RGB = (40, 255, 135)

# Pre-validated left-viewer waypoints (rad) keeping J4 >= -2.62 rad (well clear
# of Franka's ~-2.90 rad self-collision envelope) and clearing z_table_m in
# [-0.06, +0.08] m with >= 42 mm inter-arm clearance. Mirrored across XZ for 14
# total poses.
_LEFT_CROSS_WAYPOINTS = (
    (
        (1.1518, 0.0544, -0.2220, -2.6057, 2.1088, 3.9892, -0.1657),
        (-0.7110, 0.2443, 0.5040, -2.6188, -1.5225, 2.1072, 1.4584),
    ),
    (
        (-0.8373, -1.1741, 1.4146, -2.5913, 0.8230, 2.6077, 0.9997),
        (-0.8425, 0.2706, 0.6004, -2.4468, -1.5052, 2.1011, 1.1834),
    ),
    (
        (-0.8274, -1.3778, 1.5807, -2.5408, 0.7070, 2.3034, 0.9841),
        (-0.8274, 0.2268, 0.7409, -2.5846, -1.4540, 2.0634, 1.2762),
    ),
    (
        (-0.6645, -1.0511, 1.0003, -2.6095, 0.5670, 2.2360, 1.3122),
        (-0.7740, 0.2077, 0.4685, -2.5895, -1.5149, 2.1307, 1.6004),
    ),
    (
        (-0.6813, -1.1841, 0.9534, -2.5759, 0.5232, 2.1012, 1.4423),
        (-0.6296, 0.3184, 0.4800, -2.4455, -1.4148, 2.0159, 1.6909),
    ),
)
_LEFT_TABLE_WAYPOINTS = (
    (
        (0.5608, -0.4181, -0.4117, -2.6149, 1.5057, 2.5454, -1.4547),
        (-0.9370, 0.2248, 0.4754, -2.4251, -1.9316, 2.6326, 1.3420),
    ),
    (
        (-0.0653, -0.8810, 0.3016, -2.6111, 0.8035, 2.2186, 0.6603),
        (-0.4777, 0.8504, 0.5283, -2.2993, -1.7977, 1.1741, 2.2162),
    ),
)


@dataclasses.dataclass
class CameraExtrinsicResult:
  """Per-camera extrinsic calibration result and hold-out gate telemetry."""

  camera_name: str
  parent_frame: str
  pos_m: tuple[float, float, float]
  quat_wxyz: tuple[float, float, float, float]
  delta_pos_mm: tuple[float, float, float]
  delta_rot_deg: float
  num_train_poses: int
  num_holdout_poses: int
  train_edge_rms_px: float
  holdout_edge_rms_px: float
  holdout_depth_mae_mm: float | None = None
  holdout_3d_rms_mm: float | None = None
  holdout_table_z_mae_mm: float | None = None
  nominal_holdout_edge_rms_px: float | None = None
  gate_passed: bool = True
  gate_reasons: list[str] = dataclasses.field(default_factory=list)


@dataclasses.dataclass
class ExtrinsicCalibrationReport:
  """Top-level report returned by calibration entrypoints."""

  ok: bool
  status: str
  mode: str
  dry_run: bool
  cameras_requested: list[str]
  num_poses_planned: int
  num_poses_captured: int
  gate_passed: bool
  updated_config: fr3_config.RobotConfig
  cameras: dict[str, CameraExtrinsicResult] = dataclasses.field(
      default_factory=dict
  )
  saved_cameras: list[str] = dataclasses.field(default_factory=list)
  aborted: bool = False
  verification_overlay_path: str | None = None
  report_path: str | None = None
  warnings: list[str] = dataclasses.field(default_factory=list)
  error: str | None = None


@dataclasses.dataclass
class _PoseSample:
  """Internal unpacked joint state, RGB frames, optional depths, and `K`."""

  pose_idx: int
  left_q_rad: list[float]
  right_q_rad: list[float]
  frames: dict[str, np.ndarray]
  depths: dict[str, np.ndarray]
  k_by_cam: dict[str, np.ndarray]
  hw_cal: dict[str, fr3_camera_controller.CameraCalibration]


@dataclasses.dataclass(frozen=True)
class _PoseMetrics:
  """Aggregated hold-out/nominal metrics from `_evaluate_camera_poses`."""

  edge_rms_px: float
  depth_mae_mm: float | None = None
  rms_3d_mm: float | None = None
  table_z_mae_mm: float | None = None


def quat_wxyz_to_rotmat(quat_wxyz: Sequence[float]) -> np.ndarray:
  """Converts a `[w, x, y, z]` quaternion into a `(3, 3)` rotation matrix."""
  q = np.asarray(quat_wxyz, dtype=np.float64).reshape(4)
  if float(np.linalg.norm(q)) <= 1e-12:
    raise ValueError(f"Zero-norm quaternion: {quat_wxyz!r}")
  return np.asarray(
      spatial_transform.Rotation.from_quat(q[[1, 2, 3, 0]]).as_matrix(),
      dtype=np.float64,
  )


def rotmat_to_quat_wxyz(rot: np.ndarray) -> tuple[float, float, float, float]:
  """Converts a `(3, 3)` rotation matrix into canonical `w >= 0` `(w,x,y,z)`."""
  xyzw = spatial_transform.Rotation.from_matrix(
      np.asarray(rot, dtype=np.float64).reshape(3, 3)
  ).as_quat()
  q = np.array([xyzw[3], xyzw[0], xyzw[1], xyzw[2]], dtype=np.float64)
  if q[0] < 0.0:
    q = -q
  return tuple(round(float(v), 8) for v in q)  # type: ignore[return-value]


def _rot_deg(r_a: np.ndarray, r_b: np.ndarray) -> float:
  rel = np.asarray(r_a, dtype=np.float64).T @ np.asarray(r_b, dtype=np.float64)
  return math.degrees(
      math.acos(max(-1.0, min(1.0, 0.5 * (float(np.trace(rel)) - 1.0))))
  )


def _se3(rot: np.ndarray, pos: Sequence[float] | np.ndarray) -> np.ndarray:
  mat = np.eye(4, dtype=np.float64)
  mat[:3, :3] = np.asarray(rot, dtype=np.float64).reshape(3, 3)
  mat[:3, 3] = np.asarray(pos, dtype=np.float64).reshape(3)
  return mat


def _xform(pts: np.ndarray, t_mat: np.ndarray) -> np.ndarray:
  return (pts @ t_mat[:3, :3].T) + t_mat[:3, 3][None, :]


def _k_tuple(k_mat: np.ndarray) -> tuple[float, float, float, float]:
  return (
      float(k_mat[0, 0]), float(k_mat[1, 1]),
      float(k_mat[0, 2]), float(k_mat[1, 2]),
  )


def _to_intr(
    intr: Sequence[float] | None,
) -> tuple[float, float, float, float] | None:
  if intr is None:
    return None
  a, b, c, d = (float(v) for v in intr)
  return (a, b, c, d)


def _body_pose_base(
    mj_model: Any, body_name: str
) -> tuple[np.ndarray, np.ndarray]:
  """Returns `(pos_base_3, rot_base_3x3)` of `body_name` in `base` frame."""
  bid = int(mujoco.mj_name2id(mj_model, mujoco.mjtObj.mjOBJ_BODY, body_name))
  if bid < 0:
    raise KeyError(f"Body {body_name!r} not found in MjModel.")
  data = mujoco.MjData(mj_model)
  data.qpos[:] = mj_model.qpos0
  mujoco.mj_kinematics(mj_model, data)
  return (
      np.asarray(data.xpos[bid], dtype=np.float64).copy(),
      np.asarray(data.xmat[bid], dtype=np.float64).reshape(3, 3).copy(),
  )


def build_zed_head_calibrated_specs(
    mj_model: Any,
    r_rect_base: np.ndarray,
    p_left_base_m: Sequence[float] | np.ndarray,
    *,
    r_rect_left: np.ndarray | None = None,
    r_rect_right: np.ndarray | None = None,
    baseline_rect_m: float | None = None,
    serial: str = "",
    left_intrinsics_px: Sequence[float] | None = None,
    right_intrinsics_px: Sequence[float] | None = None,
    width: int | None = None,
    height: int | None = None,
) -> tuple[fr3_config.CameraExtrinsics, fr3_config.CameraExtrinsics]:
  """Un-rotates rectified ZED stereo extrinsics onto `head_link` (Trap 1)."""
  # Store R_unrect_L = R_rect_w @ r1 and R_unrect_R = R_rect_w @ r2 so
  # apply_rectified_camera_calibration() recovers R_base_cam_L == R_base_cam_R.
  p_head, r_head = _body_pose_base(mj_model, "head_link")
  r_rw = np.asarray(r_rect_base, dtype=np.float64).reshape(3, 3)
  p_lw = np.asarray(p_left_base_m, dtype=np.float64).reshape(3)
  r1 = np.eye(3) if r_rect_left is None else np.asarray(
      r_rect_left, dtype=np.float64
  ).reshape(3, 3)
  r2 = np.eye(3) if r_rect_right is None else np.asarray(
      r_rect_right, dtype=np.float64
  ).reshape(3, 3)
  base_m = (
      float(baseline_rect_m)
      if baseline_rect_m is not None and float(baseline_rect_m) > 0.0
      else _DEFAULT_ZED_BASELINE_M
  )
  p_rw = p_lw + r_rw @ np.array([base_m, 0.0, 0.0], dtype=np.float64)
  specs = []
  for p_w, r_eye, intr in (
      (p_lw, r1, left_intrinsics_px), (p_rw, r2, right_intrinsics_px)
  ):
    loc = r_head.T @ (p_w - p_head)
    q_loc = rotmat_to_quat_wxyz(r_head.T @ ((r_rw @ r_eye) @ _CV_DIAG))
    specs.append(
        fr3_config.CameraExtrinsics(
            pos_m=(float(loc[0]), float(loc[1]), float(loc[2])),
            quat_wxyz=q_loc, serial=serial, intrinsics_px=_to_intr(intr),
            width=width, height=height,
        )
    )
  return specs[0], specs[1]


def build_wrist_calibrated_spec(
    side: fr3_config.ArmSide,
    t_link7_cam_cv: np.ndarray,
    *,
    serial: str = "",
    intrinsics_px: Sequence[float] | None = None,
    width: int | None = None,
    height: int | None = None,
) -> fr3_config.CameraExtrinsics:
  """Converts OpenCV `T_link7_cam` into `{side}/fr3_link7` extrinsics."""
  side = fr3_config.validate_arm_side(side)
  t_mat = np.asarray(t_link7_cam_cv, dtype=np.float64).reshape(4, 4)
  p = t_mat[:3, 3]
  return fr3_config.CameraExtrinsics(
      pos_m=(float(p[0]), float(p[1]), float(p[2])),
      quat_wxyz=rotmat_to_quat_wxyz(t_mat[:3, :3] @ _CV_DIAG),
      serial=serial, intrinsics_px=_to_intr(intrinsics_px),
      width=width, height=height,
  )


def _morph(mask: np.ndarray, ksize: int, *, erode: bool = False) -> np.ndarray:
  fn = cv2.erode if erode else cv2.dilate
  return fn(mask.astype(np.uint8) * 255, np.ones((ksize, ksize), np.uint8)) > 0


def _subsample_idx(n: int, max_n: int) -> np.ndarray:
  return np.linspace(0, n - 1, max_n, dtype=np.intp)


def _compute_static_edge_mask(
    frames: Sequence[np.ndarray],
) -> np.ndarray | None:
  """Masks static background Canny edges recurring in >= 60% of head frames."""
  if len(frames) < 4:
    return None
  h, w = int(frames[0].shape[0]), int(frames[0].shape[1])
  counts = np.zeros((h, w), dtype=np.uint16)
  for rgb in frames:
    if int(rgb.shape[0]) != h or int(rgb.shape[1]) != w:
      return None
    gray = cv2.cvtColor(np.asarray(rgb, dtype=np.uint8), cv2.COLOR_RGB2GRAY)
    edges = cv2.Canny(cv2.GaussianBlur(gray, (3, 3), 0.8), 28, 80) > 0
    counts += _morph(edges, 3).astype(np.uint16)
  min_hits = max(3, int(math.ceil(0.60 * len(frames))))
  return counts >= min_hits


def _compute_4bin_dt(
    rgb: np.ndarray, *, exclude_mask: np.ndarray | None = None
) -> np.ndarray:
  """Computes 4-orientation Canny distance transforms `(4, H, W)` in pixels."""
  gray = cv2.cvtColor(np.asarray(rgb, dtype=np.uint8), cv2.COLOR_RGB2GRAY)
  blur = cv2.GaussianBlur(gray, (3, 3), 0.8)
  gx = cv2.Sobel(blur, cv2.CV_32F, 1, 0, ksize=3)
  gy = cv2.Sobel(blur, cv2.CV_32F, 0, 1, ksize=3)
  edges = cv2.Canny(blur, 28, 80) > 0
  if exclude_mask is not None and exclude_mask.shape == edges.shape:
    filtered = edges & (~exclude_mask)
    if int(np.count_nonzero(filtered)) >= 20:
      edges = filtered
  theta = np.mod(np.arctan2(gy, gx), np.pi)
  h, w = gray.shape
  dt_4bin = np.empty((4, h, w), dtype=np.float32)

  def _dt(mask: np.ndarray) -> np.ndarray:
    inv = np.where(mask, np.uint8(0), np.uint8(255))
    return np.minimum(cv2.distanceTransform(inv, cv2.DIST_L2, 5), 180.0)

  fb = _dt(edges).astype(np.float32) if np.any(edges) else np.full(
      (h, w), 180.0, dtype=np.float32
  )
  for b_idx in range(4):
    diff = np.abs(theta - b_idx * (np.pi / 4.0))
    bin_e = edges & (np.minimum(diff, np.pi - diff) <= (np.pi / 5.5))
    dt_4bin[b_idx] = (
        _dt(bin_e).astype(np.float32)
        if np.any(bin_e)
        else np.minimum(fb + 8.0, 180.0)
    )
  return dt_4bin


def _sample_bilinear_4bin(
    dt_4bin: np.ndarray,
    bins: np.ndarray,
    u_px: np.ndarray,
    v_px: np.ndarray,
    *,
    clip_px: float = 60.0,
) -> np.ndarray:
  """Sub-pixel bilinear lookup on `(4, H, W)` distance transforms via SciPy."""
  _, h, w = dt_4bin.shape
  fin = np.isfinite(u_px) & np.isfinite(v_px)
  max_u, max_v = float(w - 1), float(h - 1)
  coords = np.vstack([
      bins.astype(np.float64),
      np.where(fin, np.clip(v_px, 0.0, max_v), 0.0),
      np.where(fin, np.clip(u_px, 0.0, max_u), 0.0),
  ])
  interp = ndimage.map_coordinates(
      dt_4bin, coords, order=1, mode="nearest", prefilter=False
  ).astype(np.float64)
  du = np.where(fin, np.maximum(0.0, -u_px) + np.maximum(0.0, u_px - max_u), 0)
  dv = np.where(fin, np.maximum(0.0, -v_px) + np.maximum(0.0, v_px - max_v), 0)
  return np.where(fin, np.minimum(interp + np.hypot(du, dv), clip_px), clip_px)


def _trimmed_rms(values: np.ndarray, *, keep: float = 0.80) -> float:
  arr = np.asarray(values, dtype=np.float64).ravel()
  if arr.size == 0:
    return 99.0
  k = max(1, int(math.ceil(keep * arr.size)))
  if k < arr.size:
    arr = np.partition(arr, k - 1)[:k]
  return float(np.sqrt(np.mean(arr * arr)))


def _project_chamfer(
    pts_base: np.ndarray,
    bins: np.ndarray,
    dt_4bin: np.ndarray,
    k_mat: np.ndarray,
    t_bc: np.ndarray,
    *,
    obs_px_off: float = 0.0,
    min_z_m: float | None = None,
    clip_px: float = 60.0,
) -> tuple[np.ndarray, np.ndarray]:
  """Projects 3D edge points and samples 4-bin Chamfer distances in pixels."""
  if pts_base.shape[0] == 0:
    empty = np.zeros((0,), dtype=np.float64)
    return empty, empty
  p_cam = (pts_base - t_bc[:3, 3]) @ t_bc[:3, :3]
  if min_z_m is not None:
    ok = p_cam[:, 2] > min_z_m
    if not np.any(ok):
      empty = np.zeros((0,), dtype=np.float64)
      return empty, empty
    p_cam, bins = p_cam[ok], bins[ok]
  z_c = np.maximum(p_cam[:, 2], 1e-4)
  fx, fy, cx, cy = _k_tuple(k_mat)
  u_p = fx * (p_cam[:, 0] / z_c) + cx - obs_px_off
  v_p = fy * (p_cam[:, 1] / z_c) + cy - obs_px_off
  return _sample_bilinear_4bin(dt_4bin, bins, u_p, v_p, clip_px=clip_px), z_c


class _OffscreenCalibrationRenderer:
  """Private MuJoCo metric depth and body-ID mask renderer."""

  def __init__(
      self, config: fr3_config.RobotConfig, *, use_nominal_mounts: bool = False
  ) -> None:
    cfg_w = copy.deepcopy(config)
    if use_nominal_mounts:
      cfg_w.cameras.extrinsics.clear()
    self.mj_model, _ = fr3_model.build_fr3_duo_mjcf(cfg_w)
    self.mj_data = mujoco.MjData(self.mj_model)
    self._renderers: dict[tuple[int, int], Any] = {}
    # Hide head_link / franka_spine so head cameras mounted behind the nominal
    # CAD shell are never occluded by the head mesh during calibration.
    self._vopt = mujoco.MjvOption()
    self._vopt.geomgroup[5] = 0
    for gid in range(int(self.mj_model.ngeom)):
      bname = (
          mujoco.mj_id2name(
              self.mj_model,
              mujoco.mjtObj.mjOBJ_BODY,
              int(self.mj_model.geom_bodyid[gid]),
          )
          or ""
      )
      if bname in ("head_link", "franka_spine"):
        self.mj_model.geom_group[gid] = 5
    self._qpos_addrs: dict[fr3_config.ArmSide, list[int]] = {
        s: fr3_model.arm_joint_qpos_and_dof_addrs(self.mj_model, s)[0]
        for s in fr3_config.ARM_SIDES
    }
    self._link7_bids: dict[fr3_config.ArmSide, int] = {
        s: int(
            mujoco.mj_name2id(
                self.mj_model, mujoco.mjtObj.mjOBJ_BODY, f"{s}/fr3_link7"
            )
        )
        for s in fr3_config.ARM_SIDES
    }
    self.rigid_arm_body_ids: dict[fr3_config.ArmSide, set[int]] = {
        s: set() for s in fr3_config.ARM_SIDES
    }
    self.all_arm_body_ids: dict[fr3_config.ArmSide, set[int]] = {
        s: set() for s in fr3_config.ARM_SIDES
    }
    for bid in range(int(self.mj_model.nbody)):
      name = (
          mujoco.mj_id2name(self.mj_model, mujoco.mjtObj.mjOBJ_BODY, bid) or ""
      )
      for s in fr3_config.ARM_SIDES:
        if name.startswith(f"{s}/") and name != f"{s}/fr3_link0":
          self.all_arm_body_ids[s].add(bid)
          if (
              name.startswith(f"{s}/fr3_link") and name != f"{s}/fr3_link1"
          ) or name.endswith(("/base_mount", "/base", "/skirt")):
            self.rigid_arm_body_ids[s].add(bid)

  def close(self) -> None:
    for r in self._renderers.values():
      r.close()
    self._renderers.clear()

  def __enter__(self) -> _OffscreenCalibrationRenderer:
    return self

  def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
    self.close()

  def set_pose(self, left_q: Sequence[float], right_q: Sequence[float]) -> None:
    """Sets arm joint angles kinematically (no gripper physics loop)."""
    self.mj_data.qpos[:] = self.mj_model.qpos0
    self.mj_data.qvel[:] = 0.0
    for s, q_vec in zip(fr3_config.ARM_SIDES, (left_q, right_q)):
      for qadr, val in zip(self._qpos_addrs[s], q_vec):
        self.mj_data.qpos[qadr] = float(val)
    mujoco.mj_forward(self.mj_model, self.mj_data)

  def link7_pose_base(
      self, side: fr3_config.ArmSide
  ) -> tuple[np.ndarray, np.ndarray]:
    bid = self._link7_bids[side]
    return (
        np.asarray(self.mj_data.xpos[bid], dtype=np.float64).copy(),
        np.asarray(self.mj_data.xmat[bid], float).reshape(3, 3).copy(),
    )

  def render_cam(
      self,
      sample: _PoseSample,
      cam_name: str,
      k_mat: np.ndarray,
      t_bc: np.ndarray,
      width: int,
      height: int,
      *,
      need_depth: bool = True,
  ) -> tuple[np.ndarray, np.ndarray]:
    """Poses arms and camera, returning `(depth_m_f32, body_id_i32)`."""
    self.set_pose(sample.left_q_rad, sample.right_q_rad)
    mjcf_cam = fr3_model.resolve_mjcf_camera_name(self.mj_model, cam_name)
    cid = int(
        mujoco.mj_name2id(self.mj_model, mujoco.mjtObj.mjOBJ_CAMERA, mjcf_cam)
    )
    if cid < 0:
      raise KeyError(f"Camera {cam_name!r} not found in MjModel.")
    p_bid = int(self.mj_model.cam_bodyid[cid])
    p_par = np.asarray(self.mj_data.xpos[p_bid], dtype=np.float64)
    r_par = np.asarray(self.mj_data.xmat[p_bid], dtype=np.float64).reshape(3, 3)
    self.mj_model.cam_pos[cid] = r_par.T @ (t_bc[:3, 3] - p_par)
    self.mj_model.cam_quat[cid] = rotmat_to_quat_wxyz(
        r_par.T @ (t_bc[:3, :3] @ _CV_DIAG)
    )
    ss = self.mj_model.cam_sensorsize[cid]
    if ss[0] > 0 and ss[1] > 0:
      fx, fy, cx, cy = _k_tuple(k_mat)
      wf, hf = float(width), float(height)
      self.mj_model.cam_intrinsic[cid] = [
          fx * ss[0] / wf, fy * ss[1] / hf,
          (0.5 - cx / wf) * ss[0], (0.5 - cy / hf) * ss[1],
      ]
      self.mj_model.cam_fovy[cid] = math.degrees(
          2.0 * math.atan2(0.5 * ss[1], self.mj_model.cam_intrinsic[cid, 1])
      )
    mujoco.mj_kinematics(self.mj_model, self.mj_data)
    mujoco.mj_camlight(self.mj_model, self.mj_data)

    w, h = int(width), int(height)
    if (h, w) not in self._renderers:
      vis = self.mj_model.vis.global_
      vis.offwidth = max(int(vis.offwidth), w)
      vis.offheight = max(int(vis.offheight), h)
      self._renderers[(h, w)] = mujoco.Renderer(
          self.mj_model, height=h, width=w
      )
    rend = self._renderers[(h, w)]
    rend.update_scene(self.mj_data, camera=mjcf_cam, scene_option=self._vopt)

    depth_m = np.empty((0, 0), dtype=np.float32)
    if need_depth:
      rend.enable_depth_rendering()
      try:
        raw_d = np.asarray(rend.render(), dtype=np.float32)
      finally:
        rend.disable_depth_rendering()
      zfar = float(self.mj_model.stat.extent * self.mj_model.vis.map.zfar)
      ok_d = np.isfinite(raw_d) & (raw_d > 0.0)
      if math.isfinite(zfar) and zfar > 0.0:
        ok_d &= raw_d < (0.99 * zfar)
      depth_m = np.where(ok_d, raw_d, 0.0).astype(np.float32)

    rend.enable_segmentation_rendering()
    try:
      seg = np.asarray(rend.render(), dtype=np.int32)
    finally:
      rend.disable_segmentation_rendering()
    gids, otypes = seg[:, :, 0], seg[:, :, 1]
    ok_g = (
        (otypes == int(mujoco.mjtObj.mjOBJ_GEOM))
        & (gids >= 0) & (gids < int(self.mj_model.ngeom))
    )
    body_ids = np.full(gids.shape, -1, dtype=np.int32)
    if np.any(ok_g):
      body_ids[ok_g] = self.mj_model.geom_bodyid[gids[ok_g]]
    return depth_m, body_ids


def _filter_distal_fingertips_mask(
    pts_base: np.ndarray, p_link7: np.ndarray, r_link7: np.ndarray
) -> np.ndarray:
  if pts_base.shape[0] == 0:
    return np.ones(0, dtype=bool)
  z_l7 = ((pts_base - p_link7[None, :]) @ r_link7)[:, 2]
  return z_l7 <= _DISTAL_FINGERTIP_Z_M


def _extract_arm_3d_edges(
    depth_sim: np.ndarray,
    body_ids: np.ndarray,
    arm_bodies: set[int],
    k_mat: np.ndarray,
    t_bc: np.ndarray,
    *,
    max_points: int = 320,
) -> tuple[np.ndarray, np.ndarray]:
  """Extracts 3D foreground occlusion contour points `(N, 3)` and 4-bin dirs."""
  arm_m = np.isin(body_ids, list(arm_bodies)) & (depth_sim > 0.06)
  if int(np.count_nonzero(arm_m)) < 30:
    return np.zeros((0, 3), dtype=np.float64), np.zeros((0,), dtype=np.intp)
  k3 = np.ones((3, 3), dtype=np.uint8)
  d_far = np.where(depth_sim > 0.01, depth_sim, np.float32(1e6))
  is_fg = (
      arm_m & (depth_sim < 5.0)
      & ((cv2.dilate(d_far, k3) - depth_sim) >= 0.025)
      & ((depth_sim - cv2.erode(d_far, k3)) < 0.010)
  )
  is_sil = is_fg & (~_morph(arm_m, 3, erode=True))
  valid = is_fg.copy()
  valid[:4, :] = valid[-4:, :] = valid[:, :4] = valid[:, -4:] = False
  vs, us = np.nonzero(valid)
  if us.size == 0:
    return np.zeros((0, 3), dtype=np.float64), np.zeros((0,), dtype=np.intp)

  m_blur = cv2.GaussianBlur(arm_m.astype(np.float32) * 255.0, (3, 3), 0.8)
  d_cln = np.where(depth_sim > 0.01, np.minimum(depth_sim, 3.0), 3.0).astype(
      np.float32
  )
  sil_f = is_sil[vs, us]
  gx = np.where(
      sil_f,
      cv2.Sobel(m_blur, cv2.CV_32F, 1, 0, ksize=3)[vs, us],
      cv2.Sobel(d_cln, cv2.CV_32F, 1, 0, ksize=3)[vs, us],
  )
  gy = np.where(
      sil_f,
      cv2.Sobel(m_blur, cv2.CV_32F, 0, 1, ksize=3)[vs, us],
      cv2.Sobel(d_cln, cv2.CV_32F, 0, 1, ksize=3)[vs, us],
  )
  theta = np.mod(np.arctan2(gy, gx), np.pi)
  bins = np.floor((theta + np.pi / 8.0) / (np.pi / 4.0)).astype(np.intp) % 4
  pts = fr3_model.deproject_pixel_to_base(
      us.astype(np.float64) + 0.5, vs.astype(np.float64) + 0.5,
      depth_sim[vs, us].astype(np.float64), k_mat, t_bc,
  )
  if pts.shape[0] > max_points:
    idx = _subsample_idx(pts.shape[0], max_points)
    return pts[idx], bins[idx]
  return pts, bins


def _smooth_depth_cloud(
    depth_m: np.ndarray,
    valid_mask: np.ndarray,
    k_mat: np.ndarray,
    *,
    px_off: float,
    max_points: int | None = None,
    t_base_cam: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray]:
  """Extracts smooth interior 3D points and outward normals (cam or base)."""
  empty = np.zeros((0, 3), dtype=np.float64)
  if int(np.count_nonzero(valid_mask)) < 30:
    return empty, empty.copy()
  interior = _morph(valid_mask, 3, erode=True)
  interior[0, :] = interior[-1, :] = interior[:, 0] = interior[:, -1] = False
  vs, us = np.nonzero(interior)
  if us.size < 15:
    return empty, empty.copy()
  zc = depth_m[vs, us].astype(np.float64)
  zl, zr = depth_m[vs, us - 1].astype(float), depth_m[vs, us + 1].astype(float)
  zu, zd = depth_m[vs - 1, us].astype(float), depth_m[vs + 1, us].astype(float)
  sm = (np.abs(zr - zl) < 0.015) & (np.abs(zd - zu) < 0.015)
  us, vs, zc = us[sm], vs[sm], zc[sm]
  dz_u, dz_v = 0.5 * (zr[sm] - zl[sm]), 0.5 * (zd[sm] - zu[sm])
  if us.size < 15:
    return empty, empty.copy()
  if max_points is not None and us.size > max_points:
    idx = _subsample_idx(us.size, max_points)
    us, vs, zc, dz_u, dz_v = us[idx], vs[idx], zc[idx], dz_u[idx], dz_v[idx]

  fx, fy, cx, cy = _k_tuple(k_mat)
  uf, vf = us.astype(np.float64) + px_off, vs.astype(np.float64) + px_off
  pts = np.column_stack([(uf - cx) * zc / fx, (vf - cy) * zc / fy, zc])
  tu = np.column_stack(
      [zc / fx + (uf - cx) / fx * dz_u, (vf - cy) / fy * dz_u, dz_u]
  )
  tv = np.column_stack(
      [(uf - cx) / fx * dz_v, zc / fy + (vf - cy) / fy * dz_v, dz_v]
  )
  normals = np.cross(tv, tu)
  norms = np.linalg.norm(normals, axis=1, keepdims=True)
  keep = norms[:, 0] > 1e-9
  pts, normals = pts[keep], normals[keep] / norms[keep]
  normals[normals[:, 2] > 0.0] *= -1.0
  if t_base_cam is not None:
    return _xform(pts, t_base_cam), normals @ t_base_cam[:3, :3].T
  return pts, normals


def _extract_tabletop_depth_points_cam(
    depth_obs: np.ndarray,
    body_ids_sim: np.ndarray,
    k_mat: np.ndarray,
    t_bc: np.ndarray,
    cfg: fr3_config.RobotConfig,
    *,
    max_points: int = 90,
    px_off: float = 0.0,
) -> np.ndarray:
  """Finds clutter-filtered observed tabletop depth points in camera frame."""
  valid = (
      _morph(body_ids_sim <= 0, 15, erode=True)
      & np.isfinite(depth_obs) & (depth_obs > 0.14) & (depth_obs < 0.72)
  )
  pts_c, n_c = _smooth_depth_cloud(
      depth_obs, valid, k_mat, px_off=px_off, max_points=max_points * 6
  )
  if pts_c.shape[0] < 20:
    return np.zeros((0, 3), dtype=np.float64)
  pts_b, n_b = _xform(pts_c, t_bc), n_c @ t_bc[:3, :3].T
  b, z_tab = cfg.table_box_bounds, float(cfg.z_table_m)
  in_box = (
      (pts_b[:, 0] >= b.center[0] - b.half_extents[0] + 0.04)
      & (pts_b[:, 0] <= b.center[0] + b.half_extents[0] - 0.04)
      & (pts_b[:, 1] >= b.center[1] - b.half_extents[1] + 0.04)
      & (pts_b[:, 1] <= b.center[1] + b.half_extents[1] - 0.04)
      & (np.abs(pts_b[:, 2] - z_tab) < 0.060) & (np.abs(n_b[:, 2]) >= 0.90)
  )
  if int(np.count_nonzero(in_box)) < 20:
    return np.zeros((0, 3), dtype=np.float64)
  z_cand = pts_b[in_box, 2]
  z_low = float(np.percentile(z_cand, 15))
  inl_coarse = np.abs(z_cand - z_low) <= 0.012
  if int(np.count_nonzero(inl_coarse)) < 20:
    return np.zeros((0, 3), dtype=np.float64)
  z_ref = float(np.median(z_cand[inl_coarse]))
  inl = np.abs(z_cand - z_ref) <= 0.010
  if int(np.count_nonzero(inl)) < 20 or float(np.std(z_cand[inl])) > 0.008:
    return np.zeros((0, 3), dtype=np.float64)
  pts_tab = pts_c[in_box][inl]
  if pts_tab.shape[0] > max_points:
    return pts_tab[_subsample_idx(pts_tab.shape[0], max_points)]
  return pts_tab


def _mirror_q(q: Sequence[float]) -> list[float]:
  return [-q[0], q[1], -q[2], q[3], -q[4], q[5], -q[6]]


def _select_safe_calibration_poses(
    cfg: fr3_config.RobotConfig,
    safety: fr3_safety.Fr3DuoSafetyChecker,
    *,
    num_poses: int,
) -> list[tuple[list[float], list[float]]]:
  """Filters static waypoints once via `Fr3DuoSafetyChecker` (fail if < 6)."""

  def _ok(
      pairs: Sequence[tuple[Sequence[float], Sequence[float]]],
  ) -> list[tuple[list[float], list[float]]]:
    kept: list[tuple[list[float], list[float]]] = []
    for ql, qr in pairs:
      try:
        ql_a, qr_a = np.asarray([ql], float), np.asarray([qr], float)
        fr3_safety.validate_joint_waypoints(np.vstack([ql_a, qr_a]))
        safety.verify_bimanual_trajectory(ql_a, qr_a)
        kept.append((list(ql), list(qr)))
      except ValueError:
        continue
    return kept

  l_cross = _ok(_LEFT_CROSS_WAYPOINTS)
  l_tab = _ok(_LEFT_TABLE_WAYPOINTS)
  r_cross = _ok(
      [(_mirror_q(qr), _mirror_q(ql)) for ql, qr in _LEFT_CROSS_WAYPOINTS]
  )
  r_tab = _ok(
      [(_mirror_q(qr), _mirror_q(ql)) for ql, qr in _LEFT_TABLE_WAYPOINTS]
  )
  total = len(l_cross) + len(l_tab) + len(r_cross) + len(r_tab)
  if total < _MIN_SURVIVING_POSES:
    raise RuntimeError(
        f"Only {total} static calibration poses cleared safety (< "
        f"{_MIN_SURVIVING_POSES} required); check table z_m="
        f"{cfg.z_table_m:.3f} m / clearance."
    )

  target = max(_MIN_SURVIVING_POSES, int(num_poses))
  half = max(3, (target + 1) // 2)
  n_tab = min(1 if half <= 4 else 2, len(l_tab), len(r_tab))
  n_cross = max(2, half - n_tab)
  # Place first tabletop pose at index 1 per half so both train and hold-out
  # splits keep tabletop views with the opposite arm centered in head FOV.
  chosen: list[tuple[list[float], list[float]]] = []
  for cross_p, tab_p in ((l_cross, l_tab), (r_cross, r_tab)):
    sc, st = cross_p[:n_cross], tab_p[:n_tab]
    chosen.extend([sc[0], st[0], *sc[1:], *st[1:]] if (sc and st) else sc + st)
  if len(chosen) < _MIN_SURVIVING_POSES:
    used = {id(p) for p in chosen}
    for grp in (l_cross, l_tab, r_cross, r_tab):
      for p in grp:
        if id(p) not in used and len(chosen) < target:
          chosen.append(p)
          used.add(id(p))
  return chosen


def _parse_cameras(
    cameras: str,
) -> tuple[list[str], bool, list[fr3_config.ArmSide]]:
  """Parses camera selector into canonical names, head flag, and wrist sides."""
  tok = cameras.strip().lower()
  if tok == "all":
    return list(fr3_config.CANONICAL_CAMERAS), True, list(fr3_config.ARM_SIDES)
  if tok == "head":
    return ["head_camera_left", "head_camera_right"], True, []
  if tok == "wrists":
    return (
        ["wrist_camera_left", "wrist_camera_right"],
        False,
        list(fr3_config.ARM_SIDES),
    )
  raise ValueError(
      f"Invalid cameras={cameras!r}; expected 'all', 'head', or 'wrists'."
  )


def _split_train_holdout(indices: Sequence[int]) -> tuple[list[int], list[int]]:
  """Deterministically holds out `>= 20%` spatially distinct pose indices."""
  n = len(indices)
  if n <= 1:
    return list(indices), list(indices)
  n_hold = min(max(1, int(math.ceil(0.20 * n))), n - 1)
  step = max(1, n // n_hold)
  hold = {indices[min(n - 1, (k + 1) * step - 1)] for k in range(n_hold)}
  while len(hold) < n_hold:
    for idx in reversed(indices):
      if idx not in hold:
        hold.add(idx)
        break
  return (
      [i for i in indices if i not in hold],
      [i for i in indices if i in hold],
  )


def _match_arm_surface_icp(
    depth_s: np.ndarray,
    body_s: np.ndarray,
    arm_b: set[int],
    k_mat: np.ndarray,
    t_bc: np.ndarray,
    pts_obs_cam: np.ndarray,
    p_l7_opp: np.ndarray,
    r_l7_opp: np.ndarray,
    *,
    max_dist_m: float,
    n_obs_cam: np.ndarray | None = None,
    min_cos: float | None = None,
    max_model_pts: int = 2400,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
  """Matches observed arm surface points to rendered model points via KDTree."""
  empty = np.zeros((0, 3), dtype=np.float64)
  if pts_obs_cam.shape[0] < 12:
    return empty, empty, empty
  arm_m = np.isin(body_s, list(arm_b)) & (depth_s > 0.08) & (depth_s < 0.70)
  pts_s, n_s = _smooth_depth_cloud(
      depth_s, arm_m, k_mat, px_off=0.5, max_points=max_model_pts,
      t_base_cam=t_bc,
  )
  if pts_s.shape[0] < 20:
    return empty, empty, empty
  pts_ob = _xform(pts_obs_cam, t_bc)
  keep = _filter_distal_fingertips_mask(pts_ob, p_l7_opp, r_l7_opp)
  dists, nn = spatial.cKDTree(pts_s).query(pts_ob, k=1)
  inl = keep & (dists < max_dist_m)
  if n_obs_cam is not None and min_cos is not None:
    n_ob = n_obs_cam @ t_bc[:3, :3].T
    inl &= np.sum(n_ob * n_s[nn], 1) > min_cos
  if int(np.count_nonzero(inl)) < 10:
    return empty, empty, empty
  return pts_obs_cam[inl], pts_s[nn[inl]], n_s[nn[inl]]


def _eval_chamfer_rms(
    terms: Sequence[Mapping[str, Any]],
    pose_fn: Any,
    *,
    pts_key: str,
    bins_key: str,
    obs_px_off: float,
    min_z_m: float,
) -> float:
  """Evaluates trimmed Chamfer edge RMS across solver terms."""
  vals = [
      _project_chamfer(
          tm[pts_key], tm[bins_key], tm["dt_4bin"], tm["k_mat"], pose_fn(tm),
          obs_px_off=obs_px_off, min_z_m=min_z_m, clip_px=25.0,
      )[0]
      for tm in terms if tm[pts_key].shape[0] > 0
  ]
  vals = [v for v in vals if v.size > 0]
  return _trimmed_rms(np.concatenate(vals)) if vals else 99.0


def _evaluate_camera_poses(
    sim_r: _OffscreenCalibrationRenderer,
    cam_name: str,
    entries: Sequence[dict[str, Any]],
    target_sides: tuple[fr3_config.ArmSide, ...],
    cfg: fr3_config.RobotConfig,
    *,
    obs_px_off: float,
    eval_depth: bool,
) -> _PoseMetrics:
  """Shared pose-metrics evaluator for wrist RGB-D and head stereo cameras."""
  z_tab = float(cfg.z_table_m)
  e_vals: list[np.ndarray] = []
  d_mm: list[np.ndarray] = []
  p2p_mm: list[np.ndarray] = []
  h3d_mm: list[np.ndarray] = []
  tz_mm: list[np.ndarray] = []

  for ent in entries:
    k_mat, t_bc = ent["k_mat"], ent["t_bc"]
    depth_s, body_s = sim_r.render_cam(
        ent["sample"], cam_name, k_mat, t_bc, ent["w"], ent["h"]
    )
    has_arm = bool(ent.get("has_arm", True))
    fx = max(float(k_mat[0, 0]), 1.0)
    if has_arm:
      for side_s in target_sides:
        pts_e, bins_e = _extract_arm_3d_edges(
            depth_s, body_s, sim_r.rigid_arm_body_ids[side_s],
            k_mat, t_bc, max_points=280,
        )
        dv, z_ok = _project_chamfer(
            pts_e, bins_e, ent["dt_4bin"], k_mat, t_bc,
            obs_px_off=obs_px_off, min_z_m=0.05, clip_px=25.0,
        )
        if dv.size > 0:
          e_vals.append(dv)
          if not eval_depth:
            h3d_mm.append((dv * z_ok / fx) * 1000.0)
    if not eval_depth:
      continue
    arm_b = sim_r.rigid_arm_body_ids[target_sides[0]]
    d_obs = ent.get("d_obs")
    if d_obs is not None and d_obs.shape == depth_s.shape:
      if has_arm:
        ov = (
            np.isin(body_s, list(arm_b)) & np.isfinite(d_obs)
            & (d_obs > 0.10) & (d_obs < 0.50)
            & (depth_s > 0.10) & (depth_s < 0.50)
        )
        if int(np.count_nonzero(ov)) >= 20:
          d_mm.append(np.minimum(np.abs(d_obs[ov] - depth_s[ov]) * 1e3, 50.0))
      tab_c = _extract_tabletop_depth_points_cam(
          d_obs, body_s, k_mat, t_bc, cfg, px_off=obs_px_off
      )
      if tab_c.shape[0] >= 20:
        z_b = (tab_c @ t_bc[2, :3]) + float(t_bc[2, 3])
        tz_mm.append(np.abs(z_b - z_tab) * 1000.0)
    if has_arm and ent["pts_obs_cam"].shape[0] >= 15:
      m_obs, m_mod, m_n = _match_arm_surface_icp(
          depth_s, body_s, arm_b, k_mat, t_bc, ent["pts_obs_cam"],
          ent["p_l7_opp"], ent["r_l7_opp"], max_dist_m=0.030,
      )
      if m_obs.shape[0] > 0:
        p2p = np.sum((_xform(m_obs, t_bc) - m_mod) * m_n, 1)
        p2p_mm.append(np.abs(p2p) * 1000.0)

  rms_3d = None
  if p2p_mm:
    rms_3d = _trimmed_rms(np.concatenate(p2p_mm))
  elif h3d_mm:
    rms_3d = _trimmed_rms(np.concatenate(h3d_mm))
  return _PoseMetrics(
      edge_rms_px=_trimmed_rms(np.concatenate(e_vals)) if e_vals else 99.0,
      depth_mae_mm=float(np.mean(np.concatenate(d_mm))) if d_mm else None,
      rms_3d_mm=rms_3d,
      table_z_mae_mm=float(np.mean(np.concatenate(tz_mm))) if tz_mm else None,
  )


def _build_calibrated_result(
    cam_name: str,
    parent_frame: str,
    ext: fr3_config.CameraExtrinsics,
    delta_pos_m: np.ndarray,
    delta_rot_deg: float,
    num_train: int,
    num_holdout: int,
    train_edge_rms_px: float,
    hold: _PoseMetrics,
    nominal: _PoseMetrics,
) -> CameraExtrinsicResult:
  """Evaluates CAD offset, hold-out quality, and nominal non-regression."""
  reasons: list[str] = []
  shift_m = float(np.linalg.norm(delta_pos_m))
  if shift_m > 0.080:
    reasons.append("cad_pos_offset_exceeded")
  if delta_rot_deg > 15.0:
    reasons.append("cad_rot_offset_exceeded")
  for val, limit, label in (
      (hold.edge_rms_px, 4.5, "holdout_edge_rms_px"),
      (hold.depth_mae_mm, 12.0, "holdout_depth_mae_mm"),
      (hold.rms_3d_mm, 8.0, "holdout_3d_rms_mm"),
      (hold.table_z_mae_mm, 12.0, "holdout_table_z_mae_mm"),
  ):
    if val is not None and val > limit:
      reasons.append(f"{label}={val:.2f}>{limit}")

  if shift_m > 0.002 or delta_rot_deg > 0.3:
    for cur, nom, floor_v, margin, tag in (
        (hold.edge_rms_px, nominal.edge_rms_px, 2.0, 0.35, "holdout_edge"),
        (hold.rms_3d_mm, nominal.rms_3d_mm, 2.0, 0.75, "holdout_3d"),
        (
            hold.table_z_mae_mm,
            nominal.table_z_mae_mm,
            4.0,
            2.0,
            "holdout_table_z",
        ),
    ):
      if (
          cur is not None
          and nom is not None
          and nom < 90.0
          and cur > max(floor_v, nom + margin)
      ):
        reasons.append(f"{tag}_regressed_vs_nominal({nom:.2f}->{cur:.2f})")

  d_mm = tuple(round(float(v) * 1000.0, 3) for v in delta_pos_m)

  def _r4(val: float | None) -> float | None:
    return None if val is None else round(float(val), 4)

  return CameraExtrinsicResult(
      camera_name=cam_name,
      parent_frame=parent_frame,
      pos_m=ext.pos_m,
      quat_wxyz=ext.quat_wxyz,
      delta_pos_mm=(d_mm[0], d_mm[1], d_mm[2]),
      delta_rot_deg=round(float(delta_rot_deg), 4),
      num_train_poses=num_train,
      num_holdout_poses=num_holdout,
      train_edge_rms_px=round(float(train_edge_rms_px), 4),
      holdout_edge_rms_px=round(float(hold.edge_rms_px), 4),
      holdout_depth_mae_mm=_r4(hold.depth_mae_mm),
      holdout_3d_rms_mm=_r4(hold.rms_3d_mm),
      holdout_table_z_mae_mm=_r4(hold.table_z_mae_mm),
      nominal_holdout_edge_rms_px=round(float(nominal.edge_rms_px), 4),
      gate_passed=not reasons,
      gate_reasons=reasons,
  )


def _uncalibrated_result(
    cam_name: str,
    parent_frame: str,
    pos_m: Sequence[float],
    quat_wxyz: Sequence[float],
    reason: str,
) -> CameraExtrinsicResult:
  p, q = tuple(float(v) for v in pos_m), tuple(float(v) for v in quat_wxyz)
  return CameraExtrinsicResult(
      cam_name, parent_frame, (p[0], p[1], p[2]), (q[0], q[1], q[2], q[3]),
      (0.0, 0.0, 0.0), 0.0, 0, 0, 99.0, 99.0,
      gate_passed=False, gate_reasons=[reason],
  )


def _run_lsq(
    res_fn: Callable[[np.ndarray], np.ndarray],
    xi_init: np.ndarray,
    huber_scale: float,
    fd_step: float,
    max_nfev: int,
) -> np.ndarray:
  sol = optimize.least_squares(
      res_fn, xi_init, jac="3-point", bounds=_XI_BOUNDS, method="trf",
      loss="huber", f_scale=huber_scale, diff_step=fd_step, max_nfev=max_nfev,
  )
  return np.asarray(sol.x, dtype=np.float64)


def _wrist_t_l7(
    xi: np.ndarray, r_nom: np.ndarray, p_nom: np.ndarray
) -> np.ndarray:
  r_cur = r_nom @ spatial_transform.Rotation.from_rotvec(xi[3:6]).as_matrix()
  return _se3(r_cur, p_nom + xi[:3])


def _wrist_residuals(
    xi: np.ndarray,
    *,
    terms: Sequence[Mapping[str, Any]],
    r_nom: np.ndarray,
    p_nom: np.ndarray,
    z_table: float,
    edge_sigma: float,
    icp_sigma: float,
    use_p2point: bool,
    obs_px_off: float,
) -> np.ndarray:
  """Evaluates stacked Chamfer + ICP + tabletop + MAP residuals for wrist."""
  t_l7_c = _wrist_t_l7(xi, r_nom, p_nom)
  blocks: list[np.ndarray] = []
  for tm in terms:
    t_bc = tm["t_base_l7"] @ t_l7_c
    if tm["pts_e"].shape[0] > 0:
      dv, _ = _project_chamfer(
          tm["pts_e"], tm["bins_e"], tm["dt_4bin"], tm["k_mat"], t_bc,
          obs_px_off=obs_px_off,
      )
      blocks.append(dv / edge_sigma)
    if tm["m_obs"].shape[0] > 0:
      diff_b = _xform(tm["m_obs"], t_bc) - tm["m_mod"]
      blocks.append(np.sum(diff_b * tm["m_n"], axis=1) / icp_sigma)
      if use_p2point:
        blocks.append(diff_b.ravel() / 0.010)
    if tm["tab_c"].shape[0] > 0:
      z_b = (tm["tab_c"] @ t_bc[2, :3]) + float(t_bc[2, 3])
      blocks.append((z_b - z_table) / 0.006)
  blocks.append(xi * _WRIST_PRIOR_INV)
  return np.concatenate(blocks)


def _solve_single_wrist_extrinsics(
    side: fr3_config.ArmSide,
    samples: Sequence[_PoseSample],
    cfg: fr3_config.RobotConfig,
    sim_r: _OffscreenCalibrationRenderer,
    *,
    obs_px_off: float,
) -> tuple[fr3_config.CameraExtrinsics, CameraExtrinsicResult] | None:
  """Optimizes 6-DoF `{side}/fr3_link7` wrist camera pose in 2 rounds."""
  cam_name = f"wrist_camera_{side}"
  opp_side = fr3_config.other_arm_side(side)
  r_nom = quat_wxyz_to_rotmat(fr3_model.WRIST_CAMERA_QUAT_LINK7_WXYZ) @ _CV_DIAG
  p_nom = np.asarray(fr3_model.WRIST_CAMERA_POS_LINK7, dtype=np.float64)
  t_l7_nom = _se3(r_nom, p_nom)
  z_tab = float(cfg.z_table_m)
  opp_fids = (
      sim_r.all_arm_body_ids[opp_side] - sim_r.rigid_arm_body_ids[opp_side]
  )

  cross_idxs: list[int] = []
  table_idxs: list[int] = []
  cache: dict[int, dict[str, Any]] = {}
  for idx, s in enumerate(samples):
    if cam_name not in s.frames:
      continue
    rgb_obs = s.frames[cam_name]
    h, w = int(rgb_obs.shape[0]), int(rgb_obs.shape[1])
    k_mat = s.k_by_cam[cam_name]
    sim_r.set_pose(s.left_q_rad, s.right_q_rad)
    t_base_l7 = _se3(*sim_r.link7_pose_base(side)[::-1])
    p_opp, r_opp = sim_r.link7_pose_base(opp_side)
    t_bc_nom = t_base_l7 @ t_l7_nom
    depth_nom, body_nom = sim_r.render_cam(s, cam_name, k_mat, t_bc_nom, w, h)
    vis_opp = np.isin(body_nom, list(sim_r.rigid_arm_body_ids[opp_side])) & (
        depth_nom > 0.08
    )
    has_opp = int(np.count_nonzero(vis_opp)) >= max(
        400, int(round(_MIN_WRIST_OPP_ARM_FRAC * w * h))
    )
    raw_d = s.depths.get(cam_name)
    d_obs = raw_d if (raw_d is not None and raw_d.shape == (h, w)) else None
    if d_obs is not None:
      tab_c_nom = _extract_tabletop_depth_points_cam(
          d_obs, body_nom, k_mat, t_bc_nom, cfg, max_points=80,
          px_off=obs_px_off,
      )
    else:
      tab_c_nom = np.zeros((0, 3), dtype=np.float64)
    has_tab = tab_c_nom.shape[0] >= 20
    if not has_opp and not has_tab:
      continue

    dt_4bin: Any = None
    pts_obs_c = np.zeros((0, 3), dtype=np.float64)
    n_obs_c = np.zeros((0, 3), dtype=np.float64)
    if has_opp:
      self_raw = np.isin(body_nom, list(sim_r.all_arm_body_ids[side])) & (
          depth_nom > 0.04
      )
      excl_self = _morph(self_raw, max(15, int(round(0.055 * w))) | 1) & (
          ~_morph(vis_opp, max(9, int(round(0.03 * w))) | 1)
      )
      dt_4bin = _compute_4bin_dt(rgb_obs, exclude_mask=excl_self)
      if d_obs is not None:
        opp_roi = _morph(vis_opp, max(21, int(round(0.055 * w))) | 1)
        excl_f = np.zeros_like(vis_opp)
        if opp_fids:
          raw_f = np.isin(body_nom, list(opp_fids)) & (depth_nom > 0.06)
          if np.any(raw_f):
            kf = max(7, int(round(0.015 * w))) | 1
            excl_f = _morph(raw_f, kf) & (~vis_opp)
        d_vals = depth_nom[vis_opp]
        d_lo = max(0.10, float(np.min(d_vals)) - 0.08)
        d_hi = min(0.55, float(np.max(d_vals)) + 0.08)
        d_opp = np.where(
            opp_roi & (~excl_self) & (~excl_f), d_obs, np.float32(0.0)
        )
        p_raw, n_raw = _smooth_depth_cloud(
            d_opp, np.isfinite(d_opp) & (d_opp > d_lo) & (d_opp < d_hi),
            k_mat, px_off=obs_px_off, max_points=450,
        )
        if p_raw.shape[0] > 0:
          above = _xform(p_raw, t_bc_nom)[:, 2] > (z_tab + 0.055)
          pts_obs_c, n_obs_c = p_raw[above], n_raw[above]

    (cross_idxs if has_opp else table_idxs).append(idx)
    cache[idx] = {
        "sample": s, "w": w, "h": h, "k_mat": k_mat, "dt_4bin": dt_4bin,
        "d_obs": d_obs, "has_arm": has_opp, "pts_obs_cam": pts_obs_c,
        "n_obs_cam": n_obs_c, "t_base_l7": t_base_l7, "tab_c_nom": tab_c_nom,
        "p_l7_opp": p_opp, "r_l7_opp": r_opp,
    }

  if len(cross_idxs) < 2:
    return None
  tr_c, ho_c = _split_train_holdout(cross_idxs)
  tr_t, ho_t = (
      _split_train_holdout(table_idxs)
      if len(table_idxs) >= 2
      else (list(table_idxs), [])
  )
  train_idxs, hold_idxs = tr_c + tr_t, ho_c + ho_t
  min_hold = max(1, int(math.ceil(0.20 * (len(cross_idxs) + len(table_idxs)))))
  while len(hold_idxs) < min_hold and len(tr_c) > 1:
    moved = tr_c.pop()
    train_idxs.remove(moved)
    hold_idxs.append(moved)

  xi_curr = np.zeros(6, dtype=np.float64)
  last_terms: list[dict[str, Any]] = []
  # 2-round coarse -> fine RGB-D + Chamfer + tabletop solver.
  for icp_d, min_cos, e_sig, icp_sig, p2pt, h_sc, fd_st, max_ev in (
      (0.075, 0.25, 4.0, 0.0030, True, 8.0, 5e-4, 200),
      (0.020, 0.65, 2.0, 0.0018, False, 1.5, 1e-4, 240),
  ):
    t_l7_r = _wrist_t_l7(xi_curr, r_nom, p_nom)
    terms: list[dict[str, Any]] = []
    for p_idx in train_idxs:
      pc = cache[p_idx]
      t_bc_r = pc["t_base_l7"] @ t_l7_r
      depth_s, body_s = sim_r.render_cam(
          pc["sample"], cam_name, pc["k_mat"], t_bc_r, pc["w"], pc["h"]
      )
      pts_e, bins_e = np.zeros((0, 3)), np.zeros((0,), dtype=np.intp)
      m_obs = m_mod = m_n = np.zeros((0, 3))
      if pc["has_arm"]:
        arm_b = sim_r.rigid_arm_body_ids[opp_side]
        pts_e, bins_e = _extract_arm_3d_edges(
            depth_s, body_s, arm_b, pc["k_mat"], t_bc_r
        )
        m_obs, m_mod, m_n = _match_arm_surface_icp(
            depth_s, body_s, arm_b, pc["k_mat"], t_bc_r, pc["pts_obs_cam"],
            pc["p_l7_opp"], pc["r_l7_opp"], max_dist_m=icp_d,
            n_obs_cam=pc["n_obs_cam"], min_cos=min_cos, max_model_pts=2600,
        )
      tab_c = np.zeros((0, 3))
      if pc["d_obs"] is not None:
        if not np.any(xi_curr):
          tab_c = pc["tab_c_nom"]
        else:
          tab_c = _extract_tabletop_depth_points_cam(
              pc["d_obs"], body_s, pc["k_mat"], t_bc_r, cfg,
              max_points=80, px_off=obs_px_off,
          )
      terms.append({
          "t_base_l7": pc["t_base_l7"], "k_mat": pc["k_mat"],
          "dt_4bin": pc["dt_4bin"], "pts_e": pts_e, "bins_e": bins_e,
          "m_obs": m_obs, "m_mod": m_mod, "m_n": m_n, "tab_c": tab_c,
      })

    res_fn = functools.partial(
        _wrist_residuals, terms=terms, r_nom=r_nom, p_nom=p_nom, z_table=z_tab,
        edge_sigma=e_sig, icp_sigma=icp_sig, use_p2point=p2pt,
        obs_px_off=obs_px_off,
    )
    xi_curr = _run_lsq(res_fn, xi_curr, h_sc, fd_st, max_ev)
    last_terms = terms

  t_l7_opt = _wrist_t_l7(xi_curr, r_nom, p_nom)
  train_e = _eval_chamfer_rms(
      last_terms, lambda tm: tm["t_base_l7"] @ t_l7_opt,
      pts_key="pts_e", bins_key="bins_e", obs_px_off=obs_px_off, min_z_m=0.05,
  )

  def _eval_w(idxs: Sequence[int], t_l7: np.ndarray) -> _PoseMetrics:
    ents = [{**cache[i], "t_bc": cache[i]["t_base_l7"] @ t_l7} for i in idxs]
    return _evaluate_camera_poses(
        sim_r, cam_name, ents, (opp_side,), cfg,
        obs_px_off=obs_px_off, eval_depth=True,
    )

  nom_m, hold_m = _eval_w(hold_idxs, t_l7_nom), _eval_w(hold_idxs, t_l7_opt)
  if hold_m.table_z_mae_mm is None and table_idxs:
    nom_m = dataclasses.replace(
        nom_m, table_z_mae_mm=_eval_w(table_idxs, t_l7_nom).table_z_mae_mm
    )
    hold_m = dataclasses.replace(
        hold_m, table_z_mae_mm=_eval_w(table_idxs, t_l7_opt).table_z_mae_mm
    )

  ref = cache[cross_idxs[0]]
  serial = (
      cfg.cameras.wrist_left_serial
      if side == "left"
      else cfg.cameras.wrist_right_serial
  )
  ext = build_wrist_calibrated_spec(
      side, t_l7_opt, serial=serial, intrinsics_px=_k_tuple(ref["k_mat"]),
      width=ref["w"], height=ref["h"],
  )
  return ext, _build_calibrated_result(
      cam_name, f"{side}/fr3_link7", ext, t_l7_opt[:3, 3] - p_nom,
      _rot_deg(r_nom, t_l7_opt[:3, :3]), len(train_idxs), len(hold_idxs),
      train_e, hold_m, nom_m,
  )


def _resolve_zed_rect(
    samples: Sequence[_PoseSample],
) -> tuple[np.ndarray, np.ndarray, float]:
  """Extracts `(r1, r2, baseline_rect_m)` from active hardware rectification."""
  for s in samples:
    hl = s.hw_cal.get("head_camera_left")
    hr = s.hw_cal.get("head_camera_right")
    if hl and hr and hl.R_rect is not None and hr.R_rect is not None:
      b_m = hr.baseline_m or hl.baseline_m
      eff_b = (
          float(b_m) if b_m and float(b_m) > 0.0 else _DEFAULT_ZED_BASELINE_M
      )
      return (
          np.asarray(hl.R_rect, dtype=np.float64).reshape(3, 3),
          np.asarray(hr.R_rect, dtype=np.float64).reshape(3, 3),
          eff_b,
      )
  return np.eye(3), np.eye(3), _DEFAULT_ZED_BASELINE_M


def _stereo_poses(
    xi: np.ndarray,
    p_l_nom: np.ndarray,
    r_head: np.ndarray,
    r_rect_nom: np.ndarray,
    baseline_m: float,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
  p_lw = p_l_nom + r_head @ xi[:3]
  r_rot = spatial_transform.Rotation.from_rotvec(xi[3:6]).as_matrix()
  r_rw = r_rect_nom @ r_rot
  p_rw = p_lw + r_rw @ np.array([baseline_m, 0.0, 0.0], dtype=np.float64)
  return _se3(r_rw, p_lw), _se3(r_rw, p_rw), r_rw, p_lw


def _head_residuals(
    xi: np.ndarray,
    *,
    terms: Sequence[Mapping[str, Any]],
    p_l_nom: np.ndarray,
    r_head: np.ndarray,
    r_rect_nom: np.ndarray,
    baseline_m: float,
    edge_sigma: float,
    clip_px: float,
    obs_px_off: float,
) -> np.ndarray:
  """Evaluates coupled stereo 4-bin Chamfer + MAP residuals for head rig."""
  t_lc, t_rc, _, _ = _stereo_poses(xi, p_l_nom, r_head, r_rect_nom, baseline_m)
  eyes = {"head_camera_left": t_lc, "head_camera_right": t_rc}
  blocks = [
      _project_chamfer(
          tm["pts"], tm["bins"], tm["dt_4bin"], tm["k_mat"], eyes[tm["eye"]],
          obs_px_off=obs_px_off, clip_px=clip_px,
      )[0] * tm["wts"] / edge_sigma
      for tm in terms
  ]
  blocks.append(xi * _HEAD_PRIOR_INV)
  return np.concatenate(blocks)


def _solve_head_stereo_rig_extrinsics(
    samples: Sequence[_PoseSample],
    cfg: fr3_config.RobotConfig,
    sim_r: _OffscreenCalibrationRenderer,
    *,
    obs_px_off: float,
) -> (
    tuple[
        tuple[fr3_config.CameraExtrinsics, fr3_config.CameraExtrinsics],
        tuple[CameraExtrinsicResult, CameraExtrinsicResult],
    ]
    | None
):
  """Jointly optimizes 6-DoF `(R_rect_w, p_L_w)` across both ZED views."""
  valid_idxs = [
      i for i, s in enumerate(samples)
      if "head_camera_left" in s.frames and "head_camera_right" in s.frames
  ]
  if len(valid_idxs) < 2:
    return None

  s0 = samples[valid_idxs[0]]
  h0, w0 = s0.frames["head_camera_left"].shape[:2]
  r1, r2, base_m = _resolve_zed_rect(samples)
  p_head, r_head = _body_pose_base(sim_r.mj_model, "head_link")
  r_mj_nom = quat_wxyz_to_rotmat(fr3_model.HEAD_CAMERA_QUAT_HEAD_LINK_WXYZ)
  r_rect_nom = (r_head @ (r_mj_nom @ _CV_DIAG)) @ r1.T
  p_l_nom = p_head + r_head @ np.asarray(
      fr3_model.HEAD_CAMERA_POS_LEFT_HEAD_LINK, dtype=np.float64
  )
  train_idxs, hold_idxs = _split_train_holdout(valid_idxs)
  hold_set = set(hold_idxs)
  dt_map: dict[int, dict[str, np.ndarray]] = {idx: {} for idx in valid_idxs}
  for eye in ("head_camera_left", "head_camera_right"):
    eye_frames = [samples[idx].frames[eye] for idx in valid_idxs]
    static_mask = _compute_static_edge_mask(eye_frames)
    for idx, frm in zip(valid_idxs, eye_frames):
      dt_map[idx][eye] = _compute_4bin_dt(
          frm, exclude_mask=None if idx in hold_set else static_mask
      )

  xi_curr = np.zeros(6, dtype=np.float64)
  last_terms: list[dict[str, Any]] = []
  # 3-round wide-basin coarse -> fine coupled stereo Chamfer solver.
  for e_sig, h_sc, fd_st, max_ev, pts_arm, clip_px in (
      (8.0, 20.0, 1e-3, 140, 240, 150.0),
      (4.0, 6.0, 3e-4, 160, 300, 60.0),
      (2.0, 1.5, 1e-4, 180, 350, 25.0),
  ):
    t_lr, t_rr, _, _ = _stereo_poses(
        xi_curr, p_l_nom, r_head, r_rect_nom, base_m
    )
    round_eyes = {"head_camera_left": t_lr, "head_camera_right": t_rr}
    terms: list[dict[str, Any]] = []
    for p_idx in train_idxs:
      s = samples[p_idx]
      for hcam, t_bc in round_eyes.items():
        hh, hw = s.frames[hcam].shape[:2]
        k_h = s.k_by_cam[hcam]
        depth_s, body_s = sim_r.render_cam(s, hcam, k_h, t_bc, hw, hh)
        pts_l, b_l = _extract_arm_3d_edges(
            depth_s, body_s, sim_r.rigid_arm_body_ids["left"], k_h, t_bc,
            max_points=pts_arm,
        )
        pts_r, b_r = _extract_arm_3d_edges(
            depth_s, body_s, sim_r.rigid_arm_body_ids["right"], k_h, t_bc,
            max_points=pts_arm,
        )
        n_l, n_r = pts_l.shape[0], pts_r.shape[0]
        if n_l == 0 and n_r == 0:
          continue
        if n_l > 0 and n_r > 0:
          n_avg = 0.5 * float(n_l + n_r)
          pts_b = np.vstack([pts_l, pts_r])
          bins_b = np.concatenate([b_l, b_r])
          wts = np.concatenate([
              np.full(n_l, math.sqrt(0.5 * n_avg / n_l)),
              np.full(n_r, math.sqrt(0.5 * n_avg / n_r)),
          ])
        else:
          pts_b, bins_b = (pts_l, b_l) if n_l > 0 else (pts_r, b_r)
          wts = np.ones(pts_b.shape[0], dtype=np.float64)
        terms.append({
            "eye": hcam, "k_mat": k_h, "dt_4bin": dt_map[p_idx][hcam],
            "pts": pts_b, "bins": bins_b, "wts": wts,
        })

    res_fn = functools.partial(
        _head_residuals, terms=terms, p_l_nom=p_l_nom, r_head=r_head,
        r_rect_nom=r_rect_nom, baseline_m=base_m, edge_sigma=e_sig,
        clip_px=clip_px, obs_px_off=obs_px_off,
    )
    xi_curr = _run_lsq(res_fn, xi_curr, h_sc, fd_st, max_ev)
    last_terms = terms

  t_ln, t_rn, _, _ = _stereo_poses(
      np.zeros(6), p_l_nom, r_head, r_rect_nom, base_m
  )
  t_lo, t_ro, r_opt, p_opt = _stereo_poses(
      xi_curr, p_l_nom, r_head, r_rect_nom, base_m
  )
  nom_eyes = {"head_camera_left": t_ln, "head_camera_right": t_rn}
  opt_eyes = {"head_camera_left": t_lo, "head_camera_right": t_ro}

  def _eval_eye(hcam: str, poses: Mapping[str, np.ndarray]) -> _PoseMetrics:
    ents = [
        {
            "sample": samples[i], "w": samples[i].frames[hcam].shape[1],
            "h": samples[i].frames[hcam].shape[0],
            "k_mat": samples[i].k_by_cam[hcam],
            "dt_4bin": dt_map[i][hcam], "t_bc": poses[hcam],
        }
        for i in hold_idxs
    ]
    return _evaluate_camera_poses(
        sim_r, hcam, ents, fr3_config.ARM_SIDES, cfg,
        obs_px_off=obs_px_off, eval_depth=False,
    )

  def _train_eye(hcam: str) -> float:
    return _eval_chamfer_rms(
        [tm for tm in last_terms if tm["eye"] == hcam],
        lambda _tm: opt_eyes[hcam],
        pts_key="pts", bins_key="bins", obs_px_off=obs_px_off, min_z_m=0.10,
    )

  ext_l, ext_r = build_zed_head_calibrated_specs(
      sim_r.mj_model, r_opt, p_opt, r_rect_left=r1, r_rect_right=r2,
      baseline_rect_m=base_m, serial=cfg.cameras.head_serial,
      left_intrinsics_px=_k_tuple(s0.k_by_cam["head_camera_left"]),
      right_intrinsics_px=_k_tuple(s0.k_by_cam["head_camera_right"]),
      width=int(w0), height=int(h0),
  )
  d_rot = _rot_deg(r_rect_nom, r_opt)
  res = tuple(
      _build_calibrated_result(
          hcam, "head_link", ext_c, xi_curr[:3], d_rot, len(train_idxs),
          len(hold_idxs), _train_eye(hcam), _eval_eye(hcam, opt_eyes),
          _eval_eye(hcam, nom_eyes),
      )
      for hcam, ext_c in (
          ("head_camera_left", ext_l), ("head_camera_right", ext_r)
      )
  )
  return (ext_l, ext_r), (res[0], res[1])


def _render_verification_overlay(
    samples: Sequence[_PoseSample],
    calibrated_cfg: fr3_config.RobotConfig,
    results: Mapping[str, CameraExtrinsicResult],
    out_path: pathlib.Path,
) -> str | None:
  """Composes a 2x2 verification PNG with FK-projected arm edges per tile."""
  if not samples:
    return None
  edge_rgb = np.array(_OVERLAY_RGB, dtype=np.uint8)
  tiles: dict[str, fr3_camera_controller.CameraFrame] = {}

  def _cam_cal(
      r: _OffscreenCalibrationRenderer, s: _PoseSample, cam: str, w: int, h: int
  ) -> fr3_camera_controller.CameraCalibration:
    c_map = fr3_model.get_camera_calibration_opencv(
        r.mj_model, s.left_q_rad, s.right_q_rad
    )
    fr3_camera_controller.apply_rectified_camera_calibration(c_map, s.hw_cal)
    fr3_camera_controller.scale_camera_calibration(c_map[cam], w, h)
    return c_map[cam]

  with _OffscreenCalibrationRenderer(calibrated_cfg) as cal_r:
    arm_union = (
        cal_r.rigid_arm_body_ids["left"] | cal_r.rigid_arm_body_ids["right"]
    )
    chosen = {c: samples[-1] for c in fr3_config.CANONICAL_CAMERAS}
    for side in fr3_config.ARM_SIDES:
      opp = fr3_config.other_arm_side(side)
      wcam = f"wrist_camera_{side}"
      for s in reversed(samples):
        if wcam not in s.frames:
          continue
        hh, ww = s.frames[wcam].shape[:2]
        cc = _cam_cal(cal_r, s, wcam, ww, hh)
        d_s, b_s = cal_r.render_cam(s, wcam, cc.K, cc.T_base_cam, ww, hh)
        vis = np.isin(b_s, list(cal_r.rigid_arm_body_ids[opp])) & (d_s > 0.08)
        if int(np.count_nonzero(vis)) >= max(
            120, int(round(_MIN_WRIST_OPP_ARM_FRAC * ww * hh))
        ):
          chosen[wcam] = s
          break

    for cam in fr3_config.CANONICAL_CAMERAS:
      s = chosen[cam]
      if cam not in s.frames:
        continue
      tile = (s.frames[cam].astype(np.uint16) * 3 // 4).astype(np.uint8)
      hh, ww = tile.shape[:2]
      cc = _cam_cal(cal_r, s, cam, ww, hh)
      _, body_m = cal_r.render_cam(
          s, cam, cc.K, cc.T_base_cam, ww, hh, need_depth=False
      )
      arm_m = np.isin(body_m, list(arm_union))
      tile[_morph(arm_m & (~_morph(arm_m, 3, erode=True)), 2)] = edge_rgb
      rep = results.get(cam)
      if rep is not None:
        tag = "PASS" if rep.gate_passed else "FAIL"
        badge = f"{tag} rms={rep.holdout_edge_rms_px:.2f}px"
      else:
        badge = "cal" if cam in calibrated_cfg.cameras.extrinsics else "nominal"
      tiles[cam] = fr3_camera_controller.CameraFrame(
          cam, tile, 0.0, ww, hh, badge
      )

  fr3_recording.save_rgb_png(
      fr3_camera_controller.render_contact_sheet(tiles), out_path
  )
  return str(out_path)


def _config_from_arg(
    config: fr3_config.RobotConfig | Mapping[str, Any] | None,
) -> fr3_config.RobotConfig:
  if config is None:
    return fr3_config.default_sim_config()
  if isinstance(config, fr3_config.RobotConfig):
    return copy.deepcopy(config)
  return fr3_config.RobotConfig.from_dict(config)


def _sample_from_observation(
    obs: fr3_duo_robot.SceneObservation, pose_idx: int
) -> _PoseSample:
  """Unpacks a `SceneObservation` into an internal `_PoseSample`."""
  hw_cal: dict[str, fr3_camera_controller.CameraCalibration] = {}
  k_by_cam: dict[str, np.ndarray] = {}
  for cam in fr3_config.CANONICAL_CAMERAS:
    if cam not in obs.frames:
      continue
    hh, ww = int(obs.frames[cam].shape[0]), int(obs.frames[cam].shape[1])
    cal_e = copy.deepcopy(obs.calibration[cam])
    fr3_camera_controller.scale_camera_calibration(cal_e, ww, hh)
    k_by_cam[cam] = np.asarray(cal_e.K, dtype=np.float64)
    if cal_e.rectified or cal_e.factory_calibrated:
      hw_cal[cam] = cal_e
  return _PoseSample(
      pose_idx, list(obs.state.left.q_rad), list(obs.state.right.q_rad),
      dict(obs.frames), dict(obs.depths), k_by_cam, hw_cal,
  )


def _finalize_report(
    report: ExtrinsicCalibrationReport, out_dir: pathlib.Path | None
) -> ExtrinsicCalibrationReport:
  """Persists `camera_calibration_report.json` when `out_dir` is set."""
  if out_dir is not None:
    out_dir.mkdir(parents=True, exist_ok=True)
    rep_file = out_dir / "camera_calibration_report.json"
    report.report_path = str(rep_file)
    payload = dataclasses.asdict(report)
    payload["updated_config"] = report.updated_config.to_dict()
    rep_file.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
  return report


def solve_extrinsics(
    config: fr3_config.RobotConfig | Mapping[str, Any] | None,
    samples: Sequence[fr3_duo_robot.SceneObservation],
    *,
    cameras: str = "all",
    mode: str | None = None,
    output_dir: str | pathlib.Path | None = None,
    num_poses_planned: int | None = None,
    warnings_in: Sequence[str] = (),
) -> ExtrinsicCalibrationReport:
  """Solves camera extrinsics from pre-collected `SceneObservation` samples."""
  cfg = _config_from_arg(config)
  req_cams, solve_head, wrist_sides = _parse_cameras(cameras)
  raw_mode = mode if mode is not None else (
      samples[0].mode if samples else "hardware"
  )
  norm_mode = str(raw_mode).strip().lower()
  if norm_mode not in ("hardware", "sim"):
    raise ValueError(f"Invalid mode={mode!r}; expected 'hardware' or 'sim'")

  unpacked = [_sample_from_observation(obs, i) for i, obs in enumerate(samples)]
  warn_list = list(warnings_in) or fr3_config.check_calibrated_camera_serials(
      cfg, warn=False
  )
  obs_px_off = 0.5 if norm_mode == "sim" else 0.0
  solved_ext: dict[str, fr3_config.CameraExtrinsics] = {}
  cam_results: dict[str, CameraExtrinsicResult] = {}

  with _OffscreenCalibrationRenderer(cfg, use_nominal_mounts=True) as sim_r:
    for side in wrist_sides:
      wcam = f"wrist_camera_{side}"
      w_out = _solve_single_wrist_extrinsics(
          side, unpacked, cfg, sim_r, obs_px_off=obs_px_off
      )
      if w_out is None:
        cam_results[wcam] = _uncalibrated_result(
            wcam, f"{side}/fr3_link7", fr3_model.WRIST_CAMERA_POS_LINK7,
            fr3_model.WRIST_CAMERA_QUAT_LINK7_WXYZ,
            "insufficient_cross_wrist_poses",
        )
      else:
        solved_ext[wcam], cam_results[wcam] = w_out

    if solve_head:
      h_out = _solve_head_stereo_rig_extrinsics(
          unpacked, cfg, sim_r, obs_px_off=obs_px_off
      )
      if h_out is None:
        for hcam, pos_d in (
            ("head_camera_left", fr3_model.HEAD_CAMERA_POS_LEFT_HEAD_LINK),
            ("head_camera_right", fr3_model.HEAD_CAMERA_POS_RIGHT_HEAD_LINK),
        ):
          cam_results[hcam] = _uncalibrated_result(
              hcam, "head_link", pos_d,
              fr3_model.HEAD_CAMERA_QUAT_HEAD_LINK_WXYZ,
              "insufficient_head_poses",
          )
      else:
        (ext_l, ext_r), (res_l, res_r) = h_out
        solved_ext["head_camera_left"] = ext_l
        solved_ext["head_camera_right"] = ext_r
        cam_results["head_camera_left"] = res_l
        cam_results["head_camera_right"] = res_r

  passed_cams: list[str] = []
  for wcam in ("wrist_camera_left", "wrist_camera_right"):
    if wcam in solved_ext and cam_results[wcam].gate_passed:
      passed_cams.append(wcam)
  head_pair = ("head_camera_left", "head_camera_right")
  if all(h in solved_ext and cam_results[h].gate_passed for h in head_pair):
    passed_cams.extend(head_pair)

  all_ok = bool(cam_results) and all(
      r.gate_passed for r in cam_results.values()
  )
  updated_cfg = copy.deepcopy(cfg)
  for cam in passed_cams:
    updated_cfg.cameras.extrinsics[cam] = solved_ext[cam]

  overlay_path = None
  out_dir = pathlib.Path(output_dir) if output_dir is not None else None
  if out_dir is not None:
    out_dir.mkdir(parents=True, exist_ok=True)
    if all_ok or not solved_ext:
      overlay_cfg = updated_cfg
    else:
      overlay_cfg = copy.deepcopy(cfg)
      overlay_cfg.cameras.extrinsics.update(solved_ext)
    overlay_path = _render_verification_overlay(
        unpacked, overlay_cfg, cam_results,
        out_dir / "calibration_verification_2x2.png",
    )

  err_str = None
  if not all_ok:
    failed = {
        k: v.gate_reasons for k, v in cam_results.items() if not v.gate_passed
    }
    err_str = f"Calibration hold-out gate failed: {failed}"

  n_plan = (
      len(unpacked) if num_poses_planned is None else int(num_poses_planned)
  )
  status_str = (
      "ok"
      if all_ok
      else ("partial_gate_failed" if passed_cams else "gate_failed")
  )
  return _finalize_report(
      ExtrinsicCalibrationReport(
          ok=all_ok, status=status_str, mode=norm_mode,
          dry_run=False, cameras_requested=req_cams, num_poses_planned=n_plan,
          num_poses_captured=len(unpacked), gate_passed=all_ok,
          updated_config=updated_cfg, cameras=cam_results,
          saved_cameras=passed_cams,
          verification_overlay_path=overlay_path, warnings=warn_list,
          error=err_str,
      ),
      out_dir,
  )


def _wait_arm_settle(
    robot: Any, *, dwell_s: float, max_dq: float = 0.01, timeout_s: float = 1.5
) -> None:
  """Waits for `dwell_s`, confirms `|dq| <= max_dq`, and flushes V4L2."""
  is_hw = getattr(robot, "mode", "sim") == "hardware"
  if dwell_s > 0.0 and is_hw:
    time.sleep(float(dwell_s))
  deadline = time.monotonic() + max(0.05, float(timeout_s))
  st = robot.read_state()
  while time.monotonic() < deadline:
    dq = max(
        float(np.max(np.abs(st.left.dq_rad))),
        float(np.max(np.abs(st.right.dq_rad))),
    )
    if dq <= max_dq:
      break
    time.sleep(0.02)
    st = robot.read_state()
  if is_hw and not getattr(robot, "dry_run", False):
    robot.observe_scene(include_depth=False)


def run_markerless_extrinsic_calibration(
    config: fr3_config.RobotConfig | Mapping[str, Any] | None = None,
    *,
    mode: str = "hardware",
    dry_run: bool = False,
    cameras: str = "all",
    num_poses: int = 10,
    dwell_s: float = 0.35,
    speed_deg_s: float | None = None,
    realtime_mode: str = "auto",
    output_dir: str | pathlib.Path | None = None,
    robot: Any | None = None,
    abort_watcher: fr3_safety.AbortWatcher | None = None,
) -> ExtrinsicCalibrationReport:
  """Runs automated markerless RGB-D + 4-bin Chamfer camera calibration."""
  cfg = _config_from_arg(config)
  norm_mode = str(mode).strip().lower()
  if norm_mode not in ("hardware", "sim"):
    raise ValueError(f"Invalid mode={mode!r}; expected 'hardware' or 'sim'")
  req_cams, _, wrist_sides = _parse_cameras(cameras)
  out_dir = pathlib.Path(output_dir) if output_dir is not None else None
  warn_list = fr3_config.check_calibrated_camera_serials(cfg, warn=False)
  planned = _select_safe_calibration_poses(
      cfg, fr3_safety.Fr3DuoSafetyChecker(cfg),
      num_poses=max(_MIN_SURVIVING_POSES, int(num_poses)),
  )
  if dry_run:
    return _finalize_report(
        ExtrinsicCalibrationReport(
            ok=True, status="dry_run", mode=norm_mode, dry_run=True,
            cameras_requested=req_cams, num_poses_planned=len(planned),
            num_poses_captured=0, gate_passed=True,
            updated_config=copy.deepcopy(cfg), warnings=warn_list,
        ),
        out_dir,
    )

  owns_robot = robot is None
  need_depth = bool(wrist_sides)
  if owns_robot:
    active = fr3_duo_robot.Fr3DuoRobot(
        cfg, mode=norm_mode, dry_run=False, enable_depth=need_depth,
        realtime_mode=realtime_mode,
    )
  else:
    active = robot

  observations: list[fr3_duo_robot.SceneObservation] = []
  aborted, abort_reason = False, ""
  try:
    if owns_robot:
      active.connect()
    active.observe_scene(include_depth=need_depth)
    watcher = abort_watcher or fr3_safety.AbortWatcher(watch_stdin=False)
    for ql, qr in planned:
      if watcher.poll():
        aborted, abort_reason = True, watcher.reason or "aborted"
        break
      try:
        m_res = active.move_bimanual_waypoints(
            [ql], [qr], abort_watcher=watcher, speed_deg_s=speed_deg_s
        )
      except ValueError:
        h_res = active.home(
            "both",
            abort_watcher=watcher,
            speed_deg_s=speed_deg_s,
            allow_initial_table_lift=not observations,
        )
        if h_res.aborted or not h_res.ok:
          aborted, abort_reason = True, h_res.reason or "bridge_home_aborted"
          break
        m_res = active.move_bimanual_waypoints(
            [ql], [qr], abort_watcher=watcher, speed_deg_s=speed_deg_s
        )
      if m_res.aborted or not m_res.ok:
        aborted, abort_reason = True, m_res.reason or "trajectory_aborted"
        break
      _wait_arm_settle(active, dwell_s=dwell_s)
      observations.append(active.observe_scene(include_depth=need_depth))
    if not aborted:
      try:
        active.home("both", abort_watcher=watcher, speed_deg_s=speed_deg_s)
      except (RuntimeError, ValueError) as exc:
        warn_list.append(f"Post-calibration home warning: {exc}")
  finally:
    if owns_robot:
      active.close()

  if aborted:
    return _finalize_report(
        ExtrinsicCalibrationReport(
            ok=False, status="aborted", mode=norm_mode, dry_run=False,
            cameras_requested=req_cams, num_poses_planned=len(planned),
            num_poses_captured=len(observations), gate_passed=False,
            updated_config=copy.deepcopy(cfg), aborted=True,
            warnings=warn_list, error=abort_reason or "aborted",
        ),
        out_dir,
    )

  return solve_extrinsics(
      cfg, observations, cameras=cameras, mode=norm_mode, output_dir=out_dir,
      num_poses_planned=len(planned), warnings_in=warn_list,
  )
