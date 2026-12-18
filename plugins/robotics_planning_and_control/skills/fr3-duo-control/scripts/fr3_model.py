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

"""FR3 Duo Menagerie MJCF assembly, FK, coupled 6x7 wrench SVD, and OpenCV cam.

Composes the dual-arm FR3 + Robotiq 2F-85 scene in the canonical world/base
frame (+X forward across tabletop, +Y robot-left, +Z up) from `mujoco_menagerie`
and provides thread-safe FK, external wrench estimation, and OpenCV camera
projection/deprojection.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
import copy
import fcntl
import functools
import importlib
import json
import math
import os
import pathlib
import shutil
import subprocess
import sys
import threading
import types
from typing import Any
import weakref
import xml.etree.ElementTree as ET

import fr3_config
if sys.platform == "linux":
  os.environ.setdefault("MUJOCO_GL", "egl")
import mujoco  # pylint: disable=g-import-not-at-top
import numpy as np

CANONICAL_CAMERAS = fr3_config.CANONICAL_CAMERAS
DEFAULT_CAMERA_PARENT_FRAMES = fr3_config.DEFAULT_CAMERA_PARENT_FRAMES
DEFAULT_REST_POSE_RAD = fr3_config.DEFAULT_REST_POSE_RAD
MIN_INTER_ARM_CLEARANCE_M = fr3_config.MIN_INTER_ARM_CLEARANCE_M

FR3_JOINT_LIMITS_RAD = np.array(
    [
        [-2.7437, 2.7437],
        [-1.7837, 1.7837],
        [-2.9007, 2.9007],
        [-3.0421, -0.1518],
        [-2.8065, 2.8065],
        [0.5445, 4.5169],
        [-3.0159, 3.0159],
    ],
    dtype=np.float64,
)
FR3_JOINT_LIMITS_RAD.setflags(write=False)

FR3_IK_MARGINS_RAD = (0.025, 0.025, 0.025, 0.100, 0.025, 0.025, 0.025)
WRIST_CAMERA_POS_LINK7 = (0.0639045, 0.0, 0.173407)
WRIST_CAMERA_QUAT_LINK7_WXYZ = (0.122788, 0.696364, 0.696364, 0.122788)
SPINE_TABLETOP_POS_XYZ = (-0.244844, 0.0, -0.75)
BASE_WORLD_Z_M = 0.163887
BRACKET_UNDERSIDE_FRONT_X_M = 0.08437
STOCK_TCP_OFFSET_Z_M = 0.145
CLOSED_GRIPPER_TIP_OFFSET_Z_M = 0.0177
FLANGE_TO_PINCH_POS_M = (0.0, 0.0, 0.1558)
HEAD_CAMERA_POS_LEFT_HEAD_LINK = (0.069440, 0.0, 0.230128)
HEAD_CAMERA_POS_RIGHT_HEAD_LINK = (0.069440, -0.063, 0.230128)
HEAD_CAMERA_QUAT_HEAD_LINK_WXYZ = (0.643441, 0.293230, -0.293230, -0.643441)

CANONICAL_TO_MJCF_CAMERA_NAME: Mapping[str, str] = types.MappingProxyType({
    "head_camera_left": "head_camera_left",
    "head_camera_right": "head_camera_right",
    "wrist_camera_left": "left/wrist_camera/wrist_camera_left",
    "wrist_camera_right": "right/wrist_camera/wrist_camera_right",
})
_MJCF_TO_CANONICAL_CAMERA_NAME: Mapping[str, str] = types.MappingProxyType(
    {v: k for k, v in CANONICAL_TO_MJCF_CAMERA_NAME.items()}
)

_FLANGE_QUAT = (math.sqrt(0.5), 0.0, 0.0, math.sqrt(0.5))
_CAMERA_RESOLUTION_WH = (1280, 720)
_HEAD_CAMERA_SENSOR_SIZE = (0.00512, 0.00288)
_HEAD_CAMERA_FOCAL_PIXEL = (710.0, 710.0)
_WRIST_CAMERA_SENSOR_SIZE = (0.00193, 0.00193)
_WRIST_CAMERA_FOCAL_PIXEL = (635.0, 635.0)
_CV_DIAG = np.diag([1.0, -1.0, -1.0])
_MENAGERIE_REPO_URL = "https://github.com/google-deepmind/mujoco_menagerie.git"
# v2026.11.3 (Franka FR3 Duo & Robotiq 2F-85 MJCF assets).
_MENAGERIE_COMMIT = "370c43965323c0944b433b202aac5058b5f907a9"
_MENAGERIE_SPARSE_PATHS = ("franka_fr3_duo", "robotiq_2f85")


def gripper_prefix(arm: fr3_config.ArmSide) -> str:
  """Returns canonical Robotiq 2F-85 prefix for `arm` (`'left'`/`'right'`)."""
  return f"{arm}/robotiq_gripper_{arm}/"


def gripper_pinch_site_name(arm: fr3_config.ArmSide) -> str:
  """Returns canonical gripper TCP `pinch_site` name for `arm`."""
  return f"{gripper_prefix(arm)}pinch_site"


def gripper_actuator_name(arm: fr3_config.ArmSide) -> str:
  """Returns canonical gripper actuator name for `arm`."""
  return f"{gripper_prefix(arm)}fingers_actuator"


def canonical_camera_name(mjcf_cam_name: str) -> str:
  """Maps an MJCF camera name (e.g. wrist path) to its canonical stream key."""
  return _MJCF_TO_CANONICAL_CAMERA_NAME.get(mjcf_cam_name, mjcf_cam_name)


def resolve_mjcf_camera_name(mj_model: Any, canonical_name: str) -> str:
  """Resolves a canonical camera key to the camera name in `mj_model`."""
  mapped = CANONICAL_TO_MJCF_CAMERA_NAME.get(canonical_name)
  for cand in (mapped, canonical_name):
    if (
        cand
        and mujoco.mj_name2id(mj_model, mujoco.mjtObj.mjOBJ_CAMERA, cand) >= 0
    ):
      return cand
  return canonical_name


def resolve_ee_site_id(mj_model: Any, arm: fr3_config.ArmSide) -> int:
  """Resolves the canonical gripper `pinch_site` ID for `arm` in `mj_model`."""
  sname = gripper_pinch_site_name(arm)
  sid = int(mujoco.mj_name2id(mj_model, mujoco.mjtObj.mjOBJ_SITE, sname))
  if sid >= 0:
    return sid
  raise KeyError(f"End-effector site {sname!r} not found in MjModel.")


def arm_joint_qpos_and_dof_addrs(
    mj_model: Any, arm: fr3_config.ArmSide
) -> tuple[list[int], list[int]]:
  """Returns `(qpos_addrs, dof_addrs)` for `{arm}/fr3_joint1..7`."""
  arm = fr3_config.validate_arm_side(arm)
  qpos_addrs: list[int] = []
  dof_addrs: list[int] = []
  for idx in range(7):
    jname = f"{arm}/fr3_joint{idx + 1}"
    jid = int(mujoco.mj_name2id(mj_model, mujoco.mjtObj.mjOBJ_JOINT, jname))
    if jid < 0:
      raise KeyError(f"Joint {jname!r} not found in MjModel.")
    qpos_addrs.append(int(mj_model.jnt_qposadr[jid]))
    dof_addrs.append(int(mj_model.jnt_dofadr[jid]))
  return qpos_addrs, dof_addrs


def _lexical_abspath(path: str | pathlib.Path) -> pathlib.Path:
  """Returns lexical absolute `Path` without resolving symlinks."""
  return pathlib.Path(os.path.abspath(os.path.expanduser(str(path))))


def _is_valid_menagerie_dir(candidate: pathlib.Path) -> bool:
  """Returns True when `candidate` contains FR3 Duo and Robotiq 2F-85 XMLs."""
  return (
      candidate.is_dir()
      and (candidate / "franka_fr3_duo" / "fr3_duo_with_spine.xml").is_file()
      and (candidate / "robotiq_2f85" / "2f85.xml").is_file()
  )


def _find_runfiles_menagerie_dir() -> pathlib.Path | None:
  """Probes `RUNFILES_DIR` and `TEST_SRCDIR` for `mujoco_menagerie`."""
  for env_var in ("RUNFILES_DIR", "TEST_SRCDIR"):
    root_str = os.environ.get(env_var, "").strip()
    if not root_str:
      continue
    root = _lexical_abspath(root_str)
    if not root.is_dir():
      continue
    roots = [root]
    try:
      roots.extend(
          c for c in sorted(root.iterdir(), key=lambda p: p.name) if c.is_dir()
      )
    except OSError:
      pass  # Unreadable child dir; still probe top root.
    for base in roots:
      candidates = [base / "mujoco_menagerie"]
      try:
        candidates.extend(
            child / "mujoco_menagerie"
            for child in sorted(base.iterdir(), key=lambda p: p.name)
            if child.is_dir()
        )
      except OSError:
        pass
      for raw_cand in candidates:
        cand = _lexical_abspath(raw_cand)
        if _is_valid_menagerie_dir(cand):
          return cand
  return None


def _sparse_checkout_menagerie(target_dir: pathlib.Path) -> pathlib.Path:
  """Populates `target_dir` at `_MENAGERIE_COMMIT` via sparse git checkout."""
  target_dir.parent.mkdir(parents=True, exist_ok=True)
  lock_path = target_dir.parent / f"{target_dir.name}.lock"
  with open(lock_path, "w", encoding="utf-8") as lock_file:
    fcntl.flock(lock_file, fcntl.LOCK_EX)
    if _is_valid_menagerie_dir(target_dir):
      return target_dir
    target = str(target_dir)
    fresh = not (target_dir / ".git" / "info" / "sparse-checkout").exists()
    try:
      if fresh:
        if target_dir.exists():
          shutil.rmtree(target_dir)
        subprocess.run(
            [
                "git",
                "clone",
                "--no-checkout",
                "--filter=blob:none",
                _MENAGERIE_REPO_URL,
                target,
            ],
            check=True,
        )
      subprocess.run(
          [
              "git",
              "-C",
              target,
              "fetch",
              "--filter=blob:none",
              "origin",
              _MENAGERIE_COMMIT,
          ],
          check=True,
      )
      subprocess.run(
          [
              "git",
              "-C",
              target,
              "sparse-checkout",
              "set",
              *_MENAGERIE_SPARSE_PATHS,
          ],
          check=True,
      )
      subprocess.run(
          [
              "git",
              "-C",
              target,
              "checkout",
              "--detach",
              _MENAGERIE_COMMIT,
          ],
          check=True,
      )
    except (OSError, subprocess.SubprocessError) as exc:
      raise FileNotFoundError(
          f"Failed to sparse-clone mujoco_menagerie into {target_dir}: {exc}"
      ) from exc
    if not _is_valid_menagerie_dir(target_dir):
      raise FileNotFoundError(
          f"Sparse-cloned mujoco_menagerie missing assets in {target_dir}"
      )
    return target_dir


def _resolve_menagerie_dir(
    menagerie_dir: str | pathlib.Path | None = None,
) -> pathlib.Path:
  """Resolves `mujoco_menagerie` from explicit path, runfiles, or cache."""
  if menagerie_dir is not None:
    raw = str(menagerie_dir).strip()
    cand = _lexical_abspath(raw) if raw else None
    if cand is None or not _is_valid_menagerie_dir(cand):
      raise FileNotFoundError(
          f"mujoco_menagerie assets not found (menagerie_dir={menagerie_dir!r})"
      )
    return cand
  runfiles_dir = _find_runfiles_menagerie_dir()
  if runfiles_dir is not None:
    return runfiles_dir
  xdg = os.environ.get("XDG_CACHE_HOME", "").strip()
  cache_dir = (
      _lexical_abspath(xdg or (pathlib.Path.home() / ".cache"))
      / "mujoco_menagerie"
  )
  return (
      cache_dir
      if _is_valid_menagerie_dir(cache_dir)
      else _sparse_checkout_menagerie(cache_dir)
  )


def find_menagerie_dir(
    menagerie_dir: str | pathlib.Path | None = None,
) -> pathlib.Path | None:
  """Resolves `mujoco_menagerie` with `franka_fr3_duo` & `robotiq_2f85`."""
  try:
    return _resolve_menagerie_dir(menagerie_dir)
  except (OSError, subprocess.SubprocessError):
    return None


@functools.lru_cache(maxsize=1)
def clearance_mode() -> tuple[float, bool]:
  """Returns `(pairwise_scale, additive_margin_gap)` for active MuJoCo."""

  def _hits(pos_x: float, margin: float, gap: float) -> bool:
    g = (
        f'<geom type="sphere" size="0.01" margin="{margin}" gap="{gap}" '
        'contype="1" conaffinity="1"/>'
    )
    m = mujoco.MjModel.from_xml_string(
        f'<mujoco><worldbody><body name="a">{g}</body>'
        f'<body name="b" pos="{pos_x} 0 0"><freejoint/>{g}</body>'
        "</worldbody></mujoco>"
    )
    d = mujoco.MjData(m)
    mujoco.mj_kinematics(m, d)
    mujoco.mj_collision(m, d)
    return int(d.ncon) > 0

  scale = 0.5 if _hits(0.045, 0.015, 0.0) else 1.0
  return scale, _hits(0.03, 0.0, 0.02)


def _prepare_subspec(spec: Any, mjcf_file: pathlib.Path) -> Any:
  """Absolutizes asset paths, names unnamed geoms, and strips keyframes."""
  base_dir = _lexical_abspath(mjcf_file).parent
  meshdir = str(getattr(spec.compiler, "meshdir", "") or "")
  texdir = str(getattr(spec.compiler, "texturedir", "") or "")
  mesh_base = _lexical_abspath(base_dir / meshdir) if meshdir else base_dir
  tex_base = _lexical_abspath(base_dir / texdir) if texdir else base_dir
  for mesh in spec.meshes:
    if mesh.file and not pathlib.Path(mesh.file).is_absolute():
      mesh.file = str(_lexical_abspath(mesh_base / mesh.file))
  for tex in spec.textures:
    if tex.file and not pathlib.Path(tex.file).is_absolute():
      tex.file = str(_lexical_abspath(tex_base / tex.file))
  spec.compiler.meshdir = ""
  spec.compiler.texturedir = ""
  for body in spec.bodies:
    for i, geom in enumerate(body.geoms):
      if not geom.name:
        geom.name = f"{body.name}_geom_{i}"
  while spec.keys:
    spec.delete(spec.keys[0])
  return spec


def _rename_arm_prefix(name: str) -> str:
  """Converts `{left,right}_fr3v2_*` names to `{left,right}/fr3_*`."""
  for side in fr3_config.ARM_SIDES:
    prefix = f"{side}_fr3v2_"
    if name.startswith(prefix):
      return f"{side}/fr3_{name[len(prefix):]}"
  return name


def _rename_arm_elements(spec: Any) -> None:
  """Normalizes arm body, joint, geom, actuator, and exclude names."""
  for items in (spec.bodies, spec.joints, spec.geoms):
    for item in items:
      item.name = _rename_arm_prefix(item.name)
  for act in spec.actuators:
    act.name = _rename_arm_prefix(act.name)
    act.target = _rename_arm_prefix(act.target)
  for exc in spec.excludes:
    exc.bodyname1 = _rename_arm_prefix(exc.bodyname1)
    exc.bodyname2 = _rename_arm_prefix(exc.bodyname2)


def _add_cameras(spec: Any, cfg: fr3_config.RobotConfig) -> tuple[int, int]:
  """Mounts nominal or calibrated stereo head and wrist cameras on `spec`."""
  max_w, max_h = _CAMERA_RESOLUTION_WH
  defaults = (
      (
          "head_camera_left",
          HEAD_CAMERA_POS_LEFT_HEAD_LINK,
          HEAD_CAMERA_QUAT_HEAD_LINK_WXYZ,
      ),
      (
          "head_camera_right",
          HEAD_CAMERA_POS_RIGHT_HEAD_LINK,
          HEAD_CAMERA_QUAT_HEAD_LINK_WXYZ,
      ),
      (
          "wrist_camera_left",
          WRIST_CAMERA_POS_LINK7,
          WRIST_CAMERA_QUAT_LINK7_WXYZ,
      ),
      (
          "wrist_camera_right",
          WRIST_CAMERA_POS_LINK7,
          WRIST_CAMERA_QUAT_LINK7_WXYZ,
      ),
  )
  for cam_key, default_pos, default_quat in defaults:
    mjcf_name = CANONICAL_TO_MJCF_CAMERA_NAME[cam_key]
    if spec.camera(mjcf_name) is not None:
      continue
    parent_name = DEFAULT_CAMERA_PARENT_FRAMES[cam_key]
    parent_body = spec.body(parent_name)
    if parent_body is None:
      raise ValueError(f"Body not found: {parent_name}")
    is_head = cam_key.startswith("head_")
    sensor = _HEAD_CAMERA_SENSOR_SIZE if is_head else _WRIST_CAMERA_SENSOR_SIZE
    focal = list(
        _HEAD_CAMERA_FOCAL_PIXEL if is_head else _WRIST_CAMERA_FOCAL_PIXEL
    )
    principal = [0.0, 0.0]
    res_w, res_h = _CAMERA_RESOLUTION_WH
    ext = cfg.cameras.extrinsics.get(cam_key)
    pos = list(ext.pos_m) if ext is not None else list(default_pos)
    quat = list(ext.quat_wxyz) if ext is not None else list(default_quat)
    if ext is not None:
      res_w, res_h = ext.width or res_w, ext.height or res_h
      if ext.intrinsics_px is not None:
        fx, fy, cx, cy = ext.intrinsics_px
        focal = [float(fx), float(fy)]
        principal = [0.5 * float(res_w) - cx, 0.5 * float(res_h) - cy]
    max_w, max_h = max(max_w, res_w), max(max_h, res_h)
    parent_body.add_camera(
        name=mjcf_name,
        pos=pos,
        quat=quat,
        sensor_size=list(sensor),
        focal_pixel=focal,
        principal_pixel=principal,
        resolution=[res_w, res_h],
    )
  return max_w, max_h


def _add_arena_props(spec: Any, cfg: fr3_config.RobotConfig) -> None:
  """Adds overhead light, tabletop box collider, and workspace marker."""
  bounds = cfg.table_box_bounds
  if spec.light("overhead_light") is None:
    spec.worldbody.add_light(
        name="overhead_light",
        pos=[0.45, 0.0, 1.6],
        dir=[0.0, 0.0, -1.0],
        diffuse=[0.85, 0.85, 0.88],
    )
  if spec.geom("table") is None:
    spec.worldbody.add_geom(
        name="table",
        type=mujoco.mjtGeom.mjGEOM_BOX,
        size=list(bounds.half_extents),
        pos=list(bounds.center),
        rgba=[0.82, 0.79, 0.73, 1.0],
        contype=1,
        conaffinity=1,
    )
  if spec.geom("workspace_center_marker") is None:
    spec.worldbody.add_geom(
        name="workspace_center_marker",
        type=mujoco.mjtGeom.mjGEOM_CYLINDER,
        size=[0.035, 0.002, 0.0],
        pos=[bounds.center[0], 0.0, float(cfg.z_table_m) + 0.002],
        rgba=[0.16, 0.48, 0.78, 1.0],
        group=2,
        contype=0,
        conaffinity=0,
    )


def _apply_clearance_margins(spec: Any, min_clearance_m: float) -> None:
  """Bakes inter-arm clearance gap/margin onto colliding arm geoms."""
  scale, additive_mode = clearance_mode()
  clearance = max(0.0, scale * float(min_clearance_m))
  if clearance <= 0.0:
    return
  for geom in spec.geoms:
    if int(geom.contype) == 0 and int(geom.conaffinity) == 0:
      continue
    parent = geom.parent
    bname = str(parent.name) if parent is not None else ""
    if not bname.startswith(("left/", "right/")):
      continue
    geom.gap = max(float(geom.gap), clearance)
    if not additive_mode:
      geom.margin = max(float(geom.margin), clearance)


def _strip_unnamed_default_wrappers(xml_str: str) -> str:
  """Removes or flattens unnamed `<default>` wrappers from serialized XML."""
  root = ET.fromstring(xml_str)
  any_changed = False

  def _clean(parent: ET.Element, in_default: bool) -> None:
    nonlocal any_changed
    changed = False
    kept: list[ET.Element] = []
    for child in list(parent):
      if child.tag == "default":
        _clean(child, in_default=True)
        if not child.attrib.get("class", "").strip():
          grand = list(child)
          if not grand:
            changed = True
            continue
          if in_default:
            kept.extend(grand)
            changed = True
            continue
      kept.append(child)
    if changed:
      parent[:] = kept
      any_changed = True

  _clean(root, in_default=False)
  return ET.tostring(root, encoding="unicode") if any_changed else xml_str


def _assemble_duo_spec(
    cfg: fr3_config.RobotConfig,
    menagerie_root: pathlib.Path,
    *,
    include_arena: bool,
    add_gravcomp: bool,
) -> Any:
  """Assembles the canonical Menagerie FR3 Duo + Robotiq 2F-85 `MjSpec`."""
  duo_xml = menagerie_root / "franka_fr3_duo" / "fr3_duo_with_spine.xml"
  rq_xml = menagerie_root / "robotiq_2f85" / "2f85.xml"
  if not duo_xml.is_file():
    raise FileNotFoundError(f"Menagerie FR3 Duo XML not found: {duo_xml}")
  if not rq_xml.is_file():
    raise FileNotFoundError(f"Menagerie Robotiq 2F-85 XML not found: {rq_xml}")

  spec = _prepare_subspec(mujoco.MjSpec.from_file(str(duo_xml)), duo_xml)
  _rename_arm_elements(spec)
  spec.option.integrator = mujoco.mjtIntegrator.mjINT_RK4
  spec.option.cone = mujoco.mjtCone.mjCONE_ELLIPTIC
  spec.option.impratio = 10

  gripper_spec = _prepare_subspec(mujoco.MjSpec.from_file(str(rq_xml)), rq_xml)
  pinch = gripper_spec.site("pinch")
  if pinch is None:
    raise ValueError("Gripper site not found: pinch")
  pinch.name = "pinch_site"
  pinch.pos = [0.0, 0.0, STOCK_TCP_OFFSET_Z_M]

  for side in fr3_config.ARM_SIDES:
    prefix = gripper_prefix(side)
    site = spec.site(f"{side}_attachment_site")
    if site is None:
      raise ValueError(f"Attachment site not found: {side}_attachment_site")
    site.quat = list(_FLANGE_QUAT)
    spec.attach(gripper_spec.copy(), prefix=prefix, site=site)
    link6, link7 = f"{side}/fr3_link6", f"{side}/fr3_link7"
    spec.add_exclude(bodyname1=link7, bodyname2=f"{prefix}base_mount")
    spec.add_exclude(bodyname1=link7, bodyname2=f"{prefix}base")
    spec.add_exclude(bodyname1=link6, bodyname2=f"{prefix}base_mount")
    for j_idx in range(7):
      jnt = spec.joint(f"{side}/fr3_joint{j_idx + 1}")
      if jnt is not None:
        lo, hi = FR3_JOINT_LIMITS_RAD[j_idx]
        jnt.range = [
            max(float(jnt.range[0]), float(lo)),
            min(float(jnt.range[1]), float(hi)),
        ]

  spec.add_exclude(bodyname1="left/fr3_link0", bodyname2="right/fr3_link0")
  max_w, max_h = _add_cameras(spec, cfg)
  spec.visual.global_.offwidth = max(int(spec.visual.global_.offwidth), max_w)
  spec.visual.global_.offheight = max(int(spec.visual.global_.offheight), max_h)

  spine_body = spec.body("franka_spine")
  if spine_body is not None:
    spine_body.pos = list(SPINE_TABLETOP_POS_XYZ)
  if include_arena:
    _add_arena_props(spec, cfg)
  if add_gravcomp:
    _apply_arm_gravcomp(spec)
  _apply_clearance_margins(spec, cfg.min_inter_arm_clearance_m)
  return spec


def _apply_arm_gravcomp(spec: Any) -> None:
  """Sets `gravcomp = 1.0` on all left/right arm bodies in `spec`."""
  for body in spec.bodies:
    if str(body.name).startswith(("left/", "right/")):
      body.gravcomp = 1.0


def compile_fr3_duo_spec(
    spec: Any, *, add_gravcomp: bool = False
) -> tuple[Any, str]:
  """Compiles an FR3 Duo `MjSpec` to `(MjModel, xml)` with clean XML."""
  work = spec.copy() if add_gravcomp else spec
  if add_gravcomp:
    _apply_arm_gravcomp(work)
  xml_str = _strip_unnamed_default_wrappers(work.to_xml())
  return work.compile(), xml_str


def build_fr3_duo_spec(
    config: fr3_config.RobotConfig | None = None,
    *,
    menagerie_dir: str | pathlib.Path | None = None,
    include_arena: bool = True,
    add_gravcomp: bool = False,
) -> Any:
  """Builds the canonical dual-arm FR3 + Robotiq 2F-85 `MjSpec`."""
  cfg = fr3_config.default_sim_config() if config is None else config
  return _assemble_duo_spec(
      cfg,
      _resolve_menagerie_dir(menagerie_dir),
      include_arena=bool(include_arena),
      add_gravcomp=bool(add_gravcomp),
  )


@functools.lru_cache(maxsize=16)
def _compile_cached_mjcf(
    menagerie_root_str: str,
    include_arena: bool,
    add_gravcomp: bool,
    cfg_json: str,
) -> tuple[Any, str]:
  """Compiles and caches `(MjModel, xml)` keyed by geometry/extrinsics."""
  cfg = fr3_config.RobotConfig.from_dict(json.loads(cfg_json))
  spec = _assemble_duo_spec(
      cfg,
      pathlib.Path(menagerie_root_str),
      include_arena=include_arena,
      add_gravcomp=add_gravcomp,
  )
  return compile_fr3_duo_spec(spec)


def build_fr3_duo_mjcf(
    config: fr3_config.RobotConfig | None = None,
    *,
    menagerie_dir: str | pathlib.Path | None = None,
    include_arena: bool = True,
    add_gravcomp: bool = False,
) -> tuple[Any, str]:
  """Builds and compiles the dual-arm FR3 + Robotiq 2F-85 `(MjModel, xml)`."""
  cfg = fr3_config.default_sim_config() if config is None else config
  resolved = _resolve_menagerie_dir(menagerie_dir)
  model, xml_str = _compile_cached_mjcf(
      str(resolved),
      bool(include_arena),
      bool(add_gravcomp),
      json.dumps(cfg.to_dict(), sort_keys=True),
  )
  return copy.copy(model), xml_str


class _ModelKinematicsContext:
  """Reusable per-`MjModel` workspace and pre-indexed kinematics handles."""

  def __init__(self, mj_model: Any) -> None:
    """Initializes scratch `MjData` and arm joint/site indices."""
    self.lock = threading.RLock()
    self.data = mujoco.MjData(mj_model)
    self.arm_addrs: dict[fr3_config.ArmSide, tuple[list[int], list[int]]] = {}
    self.ee_site_ids: dict[fr3_config.ArmSide, int] = {}
    for arm in fr3_config.ARM_SIDES:
      try:
        self.arm_addrs[arm] = arm_joint_qpos_and_dof_addrs(mj_model, arm)
      except KeyError:
        pass  # Single-arm test models may omit the opposite arm.
      try:
        self.ee_site_ids[arm] = resolve_ee_site_id(mj_model, arm)
      except KeyError:
        self.ee_site_ids[arm] = -1
    nv = int(mj_model.nv)
    self.rne_tau = np.zeros(nv, dtype=np.float64)
    self.jacp = np.zeros((3, nv), dtype=np.float64)
    self.jacr = np.zeros((3, nv), dtype=np.float64)


_KIN_CTX_LOCK = threading.Lock()
_KIN_CTX_CACHE: weakref.WeakKeyDictionary[Any, _ModelKinematicsContext] = (
    weakref.WeakKeyDictionary()
)


def _get_kin_ctx(mj_model: Any) -> _ModelKinematicsContext:
  """Returns or allocates the cached `_ModelKinematicsContext` for `mj_model`."""
  with _KIN_CTX_LOCK:
    ctx = _KIN_CTX_CACHE.get(mj_model)
    if ctx is None:
      ctx = _ModelKinematicsContext(mj_model)
      _KIN_CTX_CACHE[mj_model] = ctx
    return ctx


def _validate_arm_and_q(
    arm: fr3_config.ArmSide, q_rad: Sequence[float]
) -> np.ndarray:
  """Validates arm side and 7-DOF joint angle vector."""
  arm = fr3_config.validate_arm_side(arm)
  q_arr = np.asarray(q_rad, dtype=np.float64).reshape(-1)
  if q_arr.shape != (7,):
    raise ValueError(f"Expected 7 joint angles for {arm!r}, got {q_arr.shape}")
  return q_arr


def _prepare_arm_ctx(
    ctx: _ModelKinematicsContext,
    mj_model: Any,
    arm: fr3_config.ArmSide,
    q_arr: np.ndarray,
) -> tuple[int, list[int]]:
  """Populates `ctx.data.qpos` for `arm` and runs `mj_kinematics`."""
  site_id = ctx.ee_site_ids.get(arm, -1)
  if site_id < 0:
    site_id = resolve_ee_site_id(mj_model, arm)
    ctx.ee_site_ids[arm] = site_id
  qpos_addrs, dof_addrs = ctx.arm_addrs[arm]
  other_arm = fr3_config.other_arm_side(arm)
  ctx.data.qpos[:] = mj_model.qpos0
  if other_arm in ctx.arm_addrs:
    for qadr, val in zip(
        ctx.arm_addrs[other_arm][0], DEFAULT_REST_POSE_RAD[other_arm]
    ):
      ctx.data.qpos[qadr] = float(val)
  for qadr, val in zip(qpos_addrs, q_arr):
    ctx.data.qpos[qadr] = float(val)
  mujoco.mj_kinematics(mj_model, ctx.data)
  return site_id, dof_addrs


def _damped_wrench_pinv_locked(
    ctx: _ModelKinematicsContext,
    mj_model: Any,
    site_id: int,
    dof_addrs: Sequence[int],
    s_floor: float,
) -> np.ndarray:
  """Computes coupled damped `(6, 7)` pseudoinverse `(J^T)^+` under lock."""
  ctx.jacp.fill(0.0)
  ctx.jacr.fill(0.0)
  mujoco.mj_jacSite(mj_model, ctx.data, ctx.jacp, ctx.jacr, site_id)
  j_arm = np.vstack([ctx.jacp[:, dof_addrs], ctx.jacr[:, dof_addrs]])
  u_mat, s_vals, vt_mat = np.linalg.svd(j_arm.T, full_matrices=False)
  floor_sq = max(float(s_floor), 1e-6) ** 2
  damped_inv_s = s_vals / np.maximum(s_vals * s_vals, floor_sq)
  return ((vt_mat.T * damped_inv_s) @ u_mat.T).astype(np.float64)


def compute_arm_fk(
    mj_model: Any, arm: fr3_config.ArmSide, q_rad: Sequence[float]
) -> tuple[np.ndarray, np.ndarray]:
  """Computes `(pos_3, rot_3x3)` of `{arm}/pinch_site` in `base` frame."""
  q_arr = _validate_arm_and_q(arm, q_rad)
  ctx = _get_kin_ctx(mj_model)
  with ctx.lock:
    site_id, _ = _prepare_arm_ctx(ctx, mj_model, arm, q_arr)
    return (
        np.asarray(ctx.data.site_xpos[site_id], dtype=np.float64).copy(),
        np.asarray(ctx.data.site_xmat[site_id], dtype=np.float64)
        .reshape(3, 3)
        .copy(),
    )


def compute_wrench_pinv_base(
    mj_model: Any,
    arm: fr3_config.ArmSide,
    q_rad: Sequence[float],
    *,
    s_floor: float = 0.05,
) -> np.ndarray:
  """Computes coupled damped `(6, 7)` pseudoinverse `(J^T)^+` in `base` frame."""
  q_arr = _validate_arm_and_q(arm, q_rad)
  ctx = _get_kin_ctx(mj_model)
  with ctx.lock:
    site_id, dof_addrs = _prepare_arm_ctx(ctx, mj_model, arm, q_arr)
    mujoco.mj_comPos(mj_model, ctx.data)
    return _damped_wrench_pinv_locked(
        ctx, mj_model, site_id, dof_addrs, s_floor
    )


def estimate_external_wrench_base(
    mj_model: Any,
    arm: fr3_config.ArmSide,
    q_rad: Sequence[float],
    tau_j_measured: Sequence[float] | None = None,
    *,
    tau_ext_override: Sequence[float] | None = None,
    s_floor: float = 0.05,
) -> np.ndarray:
  """Estimates 6-D `+w_env_on_robot` wrench `[fx, fy, fz, tx, ty, tz]`."""
  if tau_ext_override is not None:
    tau_ext = np.asarray(tau_ext_override, dtype=np.float64).reshape(-1)
    if tau_ext.shape != (7,):
      raise ValueError(f"Expected 7-D tau_ext_override, got {tau_ext.shape}")
    return (
        compute_wrench_pinv_base(mj_model, arm, q_rad, s_floor=s_floor)
        @ tau_ext
    ).astype(np.float64)

  q_arr = _validate_arm_and_q(arm, q_rad)
  if tau_j_measured is None:
    raise ValueError("Provide either tau_j_measured or tau_ext_override")
  tau_meas = np.asarray(tau_j_measured, dtype=np.float64).reshape(-1)
  if tau_meas.shape != (7,):
    raise ValueError(f"Expected 7-D tau_j_measured, got {tau_meas.shape}")

  ctx = _get_kin_ctx(mj_model)
  with ctx.lock:
    site_id, dof_addrs = _prepare_arm_ctx(ctx, mj_model, arm, q_arr)
    ctx.data.qvel[:] = 0.0
    ctx.data.qacc[:] = 0.0
    ctx.data.cvel[:] = 0.0
    ctx.data.cdof_dot[:] = 0.0
    mujoco.mj_comPos(mj_model, ctx.data)
    ctx.rne_tau.fill(0.0)
    mujoco.mj_rne(mj_model, ctx.data, 0, ctx.rne_tau)
    tau_ext = ctx.rne_tau[dof_addrs] - tau_meas
    pinv_jt = _damped_wrench_pinv_locked(
        ctx, mj_model, site_id, dof_addrs, s_floor
    )
    return (pinv_jt @ tau_ext).astype(np.float64)


def get_camera_calibration_opencv(
    mj_model: Any,
    left_q_rad: Sequence[float],
    right_q_rad: Sequence[float],
    *,
    resolution_wh: tuple[int, int] | None = None,
) -> dict[str, Any]:
  """Computes OpenCV `CameraCalibration` intrinsics/extrinsics in `base`."""
  cal_cls = importlib.import_module("fr3_camera_controller").CameraCalibration
  q_l = _validate_arm_and_q("left", left_q_rad)
  q_r = _validate_arm_and_q("right", right_q_rad)
  ctx = _get_kin_ctx(mj_model)
  cal: dict[str, Any] = {}

  with ctx.lock:
    ctx.data.qpos[:] = mj_model.qpos0
    ctx.data.qvel[:] = 0.0
    ctx.data.qacc[:] = 0.0
    for side, q_vec in zip(fr3_config.ARM_SIDES, (q_l, q_r)):
      for qadr, val in zip(ctx.arm_addrs[side][0], q_vec):
        ctx.data.qpos[qadr] = float(val)
    mujoco.mj_kinematics(mj_model, ctx.data)
    mujoco.mj_camlight(mj_model, ctx.data)

    t_base_pinch: dict[fr3_config.ArmSide, np.ndarray] = {}
    for side in fr3_config.ARM_SIDES:
      sid = ctx.ee_site_ids.get(side, -1)
      if sid >= 0:
        t_mat = np.eye(4, dtype=np.float64)
        t_mat[:3, :3] = np.asarray(
            ctx.data.site_xmat[sid], dtype=np.float64
        ).reshape(3, 3)
        t_mat[:3, 3] = np.asarray(ctx.data.site_xpos[sid], dtype=np.float64)
        t_base_pinch[side] = t_mat

    for cid in range(int(mj_model.ncam)):
      raw_name = (
          mujoco.mj_id2name(mj_model, mujoco.mjtObj.mjOBJ_CAMERA, cid)
          or f"camera_{cid}"
      )
      cam_name = canonical_camera_name(raw_name)
      if resolution_wh is not None:
        w, h = int(resolution_wh[0]), int(resolution_wh[1])
      elif (
          mj_model.cam_resolution[cid][0] > 0
          and mj_model.cam_resolution[cid][1] > 0
      ):
        w = int(mj_model.cam_resolution[cid][0])
        h = int(mj_model.cam_resolution[cid][1])
      else:
        w, h = _CAMERA_RESOLUTION_WH

      ss, intr = mj_model.cam_sensorsize[cid], mj_model.cam_intrinsic[cid]
      if ss[0] > 0 and ss[1] > 0 and intr[0] > 0:
        fx = float(intr[0]) / float(ss[0]) * w
        fy = float(intr[1]) / float(ss[1]) * h
        cx = w * (0.5 - float(intr[2]) / float(ss[0]))
        cy = h * (0.5 - float(intr[3]) / float(ss[1]))
      else:
        fovy_rad = math.radians(float(mj_model.cam_fovy[cid]))
        fy = 0.5 * h / max(math.tan(0.5 * fovy_rad), 1e-3)
        fx, cx, cy = fy, 0.5 * w, 0.5 * h

      k_mat = np.array(
          [[fx, 0.0, cx], [0.0, fy, cy], [0.0, 0.0, 1.0]], dtype=np.float64
      )
      t_base_cam = np.eye(4, dtype=np.float64)
      t_base_cam[:3, :3] = (
          np.asarray(ctx.data.cam_xmat[cid], dtype=np.float64).reshape(3, 3)
          @ _CV_DIAG
      )
      t_base_cam[:3, 3] = np.asarray(ctx.data.cam_xpos[cid], dtype=np.float64)

      t_ee_cam: np.ndarray | None = None
      if cam_name == "wrist_camera_left" and "left" in t_base_pinch:
        t_ee_cam = np.linalg.inv(t_base_pinch["left"]) @ t_base_cam
      elif cam_name == "wrist_camera_right" and "right" in t_base_pinch:
        t_ee_cam = np.linalg.inv(t_base_pinch["right"]) @ t_base_cam

      cal[cam_name] = cal_cls(
          width=w,
          height=h,
          K=k_mat,
          T_base_cam=t_base_cam,
          T_ee_cam=t_ee_cam,
      )
  return cal


def project_base_points_opencv(
    points_base: np.ndarray,
    k_mat: np.ndarray,
    t_base_cam: np.ndarray,
) -> tuple[np.ndarray, np.ndarray | float]:
  """Projects 3D points in `base` frame to OpenCV `(u, v)` and depth."""
  pts = np.asarray(points_base, dtype=np.float64)
  is_1d = pts.ndim == 1
  pts_2d = pts.reshape(1, 3) if is_1d else pts
  t_cam_base = np.linalg.inv(t_base_cam)
  p_cam = (pts_2d @ t_cam_base[:3, :3].T) + t_cam_base[:3, 3]
  z_depth = p_cam[:, 2].copy()
  denom = np.where(np.abs(z_depth) > 1e-9, z_depth, 1e-9)
  u = float(k_mat[0, 0]) * (p_cam[:, 0] / denom) + float(k_mat[0, 2])
  v = float(k_mat[1, 1]) * (p_cam[:, 1] / denom) + float(k_mat[1, 2])
  uv = np.column_stack([u, v])
  if is_1d:
    return uv[0], float(z_depth[0])
  return uv, z_depth


def deproject_pixel_to_base(
    u_px: float | np.ndarray,
    v_px: float | np.ndarray,
    depth_m: float | np.ndarray,
    k_mat: np.ndarray,
    t_base_cam: np.ndarray,
) -> np.ndarray:
  """Deprojects OpenCV pixel `(u, v)` + metric `depth_m` into `base` frame."""
  u = np.asarray(u_px, dtype=np.float64)
  v = np.asarray(v_px, dtype=np.float64)
  z = np.asarray(depth_m, dtype=np.float64)
  fx = float(k_mat[0, 0])
  fy = float(k_mat[1, 1])
  if not (math.isfinite(fx) and math.isfinite(fy) and fx > 0.0 and fy > 0.0):
    raise ValueError(
        f"Camera focal lengths must be finite and > 0, got fx={fx}, fy={fy}"
    )
  if not np.all(np.isfinite(z)) or np.any(z <= 0.0):
    raise ValueError("depth_m must be finite and strictly positive (> 0.0 m)")
  scalar = u.ndim == 0 and v.ndim == 0 and z.ndim == 0
  x_cam = (u - float(k_mat[0, 2])) * z / fx
  y_cam = (v - float(k_mat[1, 2])) * z / fy
  p_cam = np.stack([x_cam, y_cam, z], axis=-1).reshape(-1, 3)
  p_base = (p_cam @ t_base_cam[:3, :3].T) + t_base_cam[:3, 3]
  return p_base[0] if scalar else p_base


def intersect_pixel_plane_base(
    u_px: float | np.ndarray,
    v_px: float | np.ndarray,
    k_mat: np.ndarray,
    t_base_cam: np.ndarray,
    z_plane_m: float = 0.0,
) -> np.ndarray:
  """Intersects OpenCV pixel ray(s) `(u, v)` with plane `z = z_plane_m`."""
  u = np.asarray(u_px, dtype=np.float64)
  v = np.asarray(v_px, dtype=np.float64)
  z_plane = float(z_plane_m)
  fx, fy = float(k_mat[0, 0]), float(k_mat[1, 1])
  if not (math.isfinite(fx) and math.isfinite(fy) and fx > 0.0 and fy > 0.0):
    raise ValueError(
        f"Camera focal lengths must be finite and > 0, got fx={fx}, fy={fy}"
    )
  if not math.isfinite(z_plane):
    raise ValueError(f"z_plane_m must be finite, got {z_plane_m!r}")
  scalar = u.ndim == 0 and v.ndim == 0
  u_b, v_b = np.broadcast_arrays(u, v)
  d_cam = np.stack(
      [
          (u_b - float(k_mat[0, 2])) / fx,
          (v_b - float(k_mat[1, 2])) / fy,
          np.ones_like(u_b, dtype=np.float64),
      ],
      axis=-1,
  ).reshape(-1, 3)
  o_base = np.asarray(t_base_cam[:3, 3], dtype=np.float64)
  d_base = d_cam @ np.asarray(t_base_cam[:3, :3], dtype=np.float64).T
  dz = d_base[:, 2]
  if np.any(np.abs(dz) <= 1e-9):
    raise ValueError("Camera ray is parallel to the target horizontal plane.")
  t = (z_plane - o_base[2]) / dz
  if not np.all(np.isfinite(t)) or np.any(t <= 0.0):
    raise ValueError(
        f"Pixel ray does not intersect z={z_plane:.4f} m in front of camera."
    )
  p_base = o_base[None, :] + t[:, None] * d_base
  return p_base[0] if scalar else p_base
