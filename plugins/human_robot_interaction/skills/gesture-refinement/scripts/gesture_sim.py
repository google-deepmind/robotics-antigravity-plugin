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
r"""Robot-agnostic gesture keyframe playback: multi-view video and measured facts.

Plays a keyframe plan kinematically on any MuJoCo model (no physics, so the
robot cannot fall), renders front, 45-degree and close-up views, and measures
facts the video critic cannot judge reliably: how close the hands come to the
head or torso, joint speed above a limit, reach targets the arm could not
attain, and clamped joints.

Plan JSON:
  {"duration_s": 4.0,
   "hands": ["<hand body>", ...],        # bodies measured against keep_out
   "keep_out": ["<head/torso body>", ...],
   "planted": "<foot body>",             # optional: stays fixed in the world
   "keyframes": [
     {"time_s": 1.2,
      "joints": {"<joint name>": <rad>, ...},
      "reach": {"<body or site name>": [x, y, z]}},
     ...]}

Every keyframe is the start pose plus its `joints` overrides; `reach` then
moves the joints between that body and the root so it gets to the world
position without moving joints that also move a `keep_out` body (the waist).
The clip always starts and ends in the start pose.

Usage:
  python gesture_sim.py describe --model scene.xml --hands <hand body>
  python gesture_sim.py check --model scene.xml --plan plan.json
  python gesture_sim.py render --model scene.xml --plan plan.json \
      --out_dir out --name round0
"""

from __future__ import annotations

import argparse
from collections.abc import Sequence
import json
import os
import pathlib
import sys
from typing import Any

# Lets the sibling module import when this file is not run as a script.
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
# pylint: disable=g-import-not-at-top,wrong-import-position
import gesture_video
import mujoco
import numpy as np

DEFAULT_FPS = 24
DEFAULT_MIN_CLEARANCE_M = 0.05
# Reach targets missed by more than this are reported as unreachable.
UNREACHED_M = 0.05
_CLEARANCE_CAP_M = 0.3
_RANGE_TOLERANCE = 1e-3
# Hard ceiling on joint speed: a plan above it is never accepted. It is a
# backstop, not a robot rating: pass the robot's own limit when it is known.
DEFAULT_MAX_JOINT_SPEED = 10.0
_VIEW_W, _VIEW_H = 640, 360


def start_qpos(model: mujoco.MjModel, keyframe: str = "") -> np.ndarray:
  """Start pose: the named MJCF keyframe, else the first one, else `qpos0`."""
  if keyframe:
    return np.array(model.key(keyframe).qpos, dtype=np.float64)
  if model.nkey > 0:
    return np.array(model.key_qpos[0], dtype=np.float64)
  return np.array(model.qpos0, dtype=np.float64)


def _scalar_joints(model: mujoco.MjModel) -> dict[str, int]:
  """Name -> joint id of every hinge and slide joint."""
  kinds = (int(mujoco.mjtJoint.mjJNT_HINGE), int(mujoco.mjtJoint.mjJNT_SLIDE))
  return {
      model.joint(j).name: j
      for j in range(model.njnt)
      if int(model.jnt_type[j]) in kinds and model.joint(j).name
  }


def _ancestors(model: mujoco.MjModel, body: int) -> set[int]:
  """`body` and every body above it, excluding the world."""
  out = set()
  while body > 0:
    out.add(body)
    body = model.body_parentid[body]
  return out


def hand_point(
    model: mujoco.MjModel, body: str, qpos: np.ndarray
) -> tuple[int, np.ndarray]:
  """The far end of a hand body: where its geoms reach furthest from its origin.

  A hand body's origin is often at the wrist or even the elbow, so positions
  and reach targets use this point instead. It is approximate: the far side of
  the bounding sphere of the furthest geom in the body's subtree.

  Args:
    model: MuJoCo model.
    body: Hand body name.
    qpos: Pose in which the point is measured (the start pose).

  Returns:
    `(body id, offset)`: the point as a fixed offset in that body's frame.
  """
  data = mujoco.MjData(model)
  data.qpos[:] = qpos
  mujoco.mj_kinematics(model, data)
  root = model.body(body).id
  bodies = _subtree(model, root)
  origin = data.xpos[root]
  best, far = (root, np.zeros(3)), -1.0
  for g in range(model.ngeom):
    b = int(model.geom_bodyid[g])
    if b not in bodies:
      continue
    centre = data.geom_xpos[g]
    offset = centre - origin
    norm = float(np.linalg.norm(offset))
    tip = centre
    if norm > 1e-6:
      tip = centre + offset / norm * model.geom_rbound[g]
    dist = float(np.linalg.norm(tip - origin))
    if dist > far:
      far = dist
      best = (b, data.xmat[b].reshape(3, 3).T @ (tip - data.xpos[b]))
  return best


def _point_pos(
    data: mujoco.MjData, point: tuple[int, np.ndarray]
) -> np.ndarray:
  return data.xpos[point[0]] + data.xmat[point[0]].reshape(3, 3) @ point[1]


def describe(
    model: mujoco.MjModel, keyframe: str = "", hands: Sequence[str] = ()
) -> dict[str, Any]:
  """Joints, bodies, sites and keyframes of `model`.

  Args:
    model: MuJoCo model.
    keyframe: MJCF keyframe used as the start pose.
    hands: Body names; each joint that moves one of them reports `moves_hand`,
      the displacement of the hand's far end (`hand_point`) in metres per radian
      at the start pose (x, y, z), which tells which way the joint's sign goes.

  Returns:
    The description dict.
  """
  q0 = start_qpos(model, keyframe)
  data = mujoco.MjData(model)
  data.qpos[:] = q0
  mujoco.mj_kinematics(model, data)
  mujoco.mj_comPos(model, data)
  jacs = {}
  for name in hands:
    point = hand_point(model, name, q0)
    jac = np.zeros((3, model.nv))
    mujoco.mj_jac(model, data, jac, None, _point_pos(data, point), point[0])
    jacs[name] = jac
  joints = []
  for name, j in _scalar_joints(model).items():
    limited = bool(model.jnt_limited[j])
    entry = {
        "name": name,
        "start": round(float(q0[model.jnt_qposadr[j]]), 4),
        "range": (
            [round(float(v), 4) for v in model.jnt_range[j]]
            if limited
            else None
        ),
        "body": model.body(model.jnt_bodyid[j]).name,
    }
    moves = {
        hand: [round(float(v), 2) for v in jac[:, model.jnt_dofadr[j]]]
        for hand, jac in jacs.items()
        if np.abs(jac[:, model.jnt_dofadr[j]]).max() > 1e-3
    }
    if moves:
      entry["moves_hand"] = moves
    joints.append(entry)
  geoms = np.bincount(model.geom_bodyid, minlength=model.nbody)
  return {
      "joints": joints,
      "bodies": [
          {
              "name": model.body(b).name,
              "start_pos": [round(float(v), 3) for v in data.xpos[b]],
              "geoms": int(geoms[b]),
          }
          for b in range(1, model.nbody)
      ],
      "sites": [model.site(s).name for s in range(model.nsite)],
      "keyframes": [model.key(k).name for k in range(model.nkey)],
      "free_root": bool(
          np.any(model.jnt_type == int(mujoco.mjtJoint.mjJNT_FREE))
      ),
  }


def _target_id(model: mujoco.MjModel, name: str) -> tuple[str, int]:
  """Resolves a reach target name to `('site'|'body', id)`."""
  sid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_SITE, name)
  if sid >= 0:
    return "site", sid
  bid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, name)
  if bid >= 0:
    return "body", bid
  raise ValueError(f"reach target {name!r} is not a body or site of the model")


def _chain_joints(model: mujoco.MjModel, body: int) -> list[int]:
  """Hinge/slide joints between `body` and the root."""
  scalar = set(_scalar_joints(model).values())
  out = []
  while body > 0:
    adr, num = model.body_jntadr[body], model.body_jntnum[body]
    out.extend(j for j in range(adr, adr + num) if j in scalar)
    body = model.body_parentid[body]
  return out


def solve_reach(
    model: mujoco.MjModel,
    data: mujoco.MjData,
    qpos: np.ndarray,
    target: str,
    xyz: np.ndarray,
    allowed_joints: set[int] | None = None,
    point: tuple[int, np.ndarray] | None = None,
    iters: int = 200,
) -> tuple[np.ndarray, float]:
  """Damped least-squares position IK for one body or site.

  Args:
    model: MuJoCo model.
    data: Scratch data (overwritten).
    qpos: Seed configuration.
    target: Body or site name to move.
    xyz: World position it should reach.
    allowed_joints: Joint ids the solver may move (default: all hinge/slide
      joints between the target and the root).
    point: Optional `hand_point` of the target body; that point is moved to
      `xyz` instead of the body's origin.
    iters: Maximum iterations.

  Returns:
    `(qpos, error_m)`: the solved configuration and the remaining distance.
  """
  if point is not None:
    kind, tid, body = "point", point[0], point[0]
  else:
    kind, tid = _target_id(model, target)
    body = model.site_bodyid[tid] if kind == "site" else tid
  joints = [
      j
      for j in _chain_joints(model, body)
      if allowed_joints is None or j in allowed_joints
  ]
  if not joints:
    raise ValueError(f"no movable joints between {target!r} and the root")
  dofs = np.array([model.jnt_dofadr[j] for j in joints])
  adrs = np.array([model.jnt_qposadr[j] for j in joints])
  q = np.array(qpos, dtype=np.float64)
  jac = np.zeros((3, model.nv))
  err = np.zeros(3)
  for _ in range(iters):
    data.qpos[:] = q
    mujoco.mj_kinematics(model, data)
    mujoco.mj_comPos(model, data)
    if point is not None:
      pos = _point_pos(data, point)
    else:
      pos = data.site_xpos[tid] if kind == "site" else data.xpos[tid]
    err = np.asarray(xyz, dtype=np.float64) - pos
    if np.linalg.norm(err) < 1e-4:
      break
    if point is not None:
      mujoco.mj_jac(model, data, jac, None, pos, tid)
    elif kind == "site":
      mujoco.mj_jacSite(model, data, jac, None, tid)
    else:
      mujoco.mj_jacBody(model, data, jac, None, tid)
    j = jac[:, dofs]
    dq = j.T @ np.linalg.solve(j @ j.T + 1e-3 * np.eye(3), err)
    scale = np.max(np.abs(dq))
    if scale > 0.2:
      dq *= 0.2 / scale
    q[adrs] += dq
    for joint, adr in zip(joints, adrs):
      if model.jnt_limited[joint]:
        q[adr] = np.clip(q[adr], *model.jnt_range[joint])
  return q, float(np.linalg.norm(err))


def build_trajectory(
    model: mujoco.MjModel,
    plan: dict[str, Any],
    fps: int = DEFAULT_FPS,
    keyframe: str = "",
) -> tuple[np.ndarray, dict[str, Any]]:
  """Turns a keyframe plan into a `(T, nq)` trajectory.

  Args:
    model: MuJoCo model.
    plan: Plan dict (see the module docstring).
    fps: Output frames per second.
    keyframe: MJCF keyframe used as the start pose.

  Returns:
    `(trajectory, report)`; the report lists clamped joints and reach errors.

  Raises:
    ValueError: On unknown joints or targets, or keyframe times outside
      `(0, duration_s)`.
  """
  q0 = start_qpos(model, keyframe)
  duration = float(plan.get("duration_s", 4.0))
  joints = _scalar_joints(model)
  allowed = None
  if plan.get("reach_joints"):
    unknown = [n for n in plan["reach_joints"] if n not in joints]
    if unknown:
      raise ValueError(f"unknown reach_joints: {unknown}")
    allowed = {joints[n] for n in plan["reach_joints"]}
  elif plan.get("keep_out"):
    # A reach must not lean or twist the torso to get the hand there: leave
    # out every joint that also moves a keep-out body (waist, neck).
    moved = set()
    for name in plan["keep_out"]:
      moved |= _ancestors(model, model.body(name).id)
    allowed = {j for j in joints.values() if model.jnt_bodyid[j] not in moved}
  tracked = list(plan.get("hands") or [])
  tips = {name: hand_point(model, name, q0) for name in tracked}
  data = mujoco.MjData(model)
  solved = []
  times, poses = [0.0], [q0.copy()]
  clamped, reach = [], []
  keyframes = sorted(plan.get("keyframes") or [], key=lambda k: k["time_s"])
  for kf in keyframes:
    t = float(kf["time_s"])
    if not 0.0 < t < duration:
      raise ValueError(
          f"keyframe time_s={t} must be inside (0, {duration}): the clip"
          " starts and ends in the start pose automatically"
      )
    if t - times[-1] < 1e-3:
      raise ValueError(f"two keyframes share time_s={t}")
    q = q0.copy()
    for name, value in (kf.get("joints") or {}).items():
      if name not in joints:
        raise ValueError(
            f"unknown joint {name!r}; run `describe` for the joint names"
        )
      j = joints[name]
      value = float(value)
      if model.jnt_limited[j]:
        lo, hi = model.jnt_range[j]
        # Values copied back from `check` are rounded to 3 decimals, so a
        # request within that rounding of a limit is not reported.
        if not lo - _RANGE_TOLERANCE <= value <= hi + _RANGE_TOLERANCE:
          clamped.append({
              "time_s": t,
              "joint": name,
              "requested": value,
              "range": [round(float(lo), 4), round(float(hi), 4)],
          })
        value = float(np.clip(value, lo, hi))
      q[model.jnt_qposadr[j]] = value
    for target, xyz in (kf.get("reach") or {}).items():
      q, err = solve_reach(
          model, data, q, target, np.asarray(xyz), allowed, tips.get(target)
      )
      reach.append({
          "time_s": t,
          "target": target,
          "requested": [float(v) for v in xyz],
          "error_m": round(err, 4),
          "unreached": err > UNREACHED_M,
      })
    times.append(t)
    poses.append(q)
    listed = set(kf.get("joints") or {})
    solved.append({
        "time_s": t,
        # Joint values actually used (after clamping and reach): every joint
        # the keyframe lists, and any other joint that left its start value.
        "joints": {
            name: round(float(q[model.jnt_qposadr[j]]), 3)
            for name, j in joints.items()
            if name in listed
            or abs(q[model.jnt_qposadr[j]] - q0[model.jnt_qposadr[j]]) > 1e-4
        },
    })
  times.append(duration)
  poses.append(q0.copy())

  num_frames = int(round(duration * fps)) + 1
  traj = np.zeros((num_frames, model.nq))
  seg = 0
  for i in range(num_frames):
    t = min(i / fps, duration)
    while seg < len(times) - 2 and t > times[seg + 1]:
      seg += 1
    s = (t - times[seg]) / (times[seg + 1] - times[seg])
    w = 10 * s**3 - 15 * s**4 + 6 * s**5  # Minimum-jerk blend.
    traj[i] = (1 - w) * poses[seg] + w * poses[seg + 1]
  if plan.get("planted"):
    traj = plant_body(model, traj, plan["planted"])
  # World positions at each keyframe, after planting, so a lean shows up.
  for entry in solved:
    entry["frame"] = min(int(round(entry["time_s"] * fps)), num_frames - 1)
    data.qpos[:] = traj[entry["frame"]]
    mujoco.mj_kinematics(model, data)
    entry["hand_pos"] = {
        name: [round(float(v), 3) for v in _point_pos(data, tips[name])]
        for name in tracked
    }
    entry["keep_out_pos"] = {
        name: [round(float(v), 3) for v in data.xpos[model.body(name).id]]
        for name in plan.get("keep_out") or []
    }
  speed, joint_name, speed_time = 0.0, "", 0.0
  if num_frames > 1:
    vel = np.abs(np.diff(traj, axis=0)) * fps
    for name, j in joints.items():
      column = vel[:, model.jnt_qposadr[j]]
      v = float(column.max())
      if v > speed:
        speed, joint_name = v, name
        speed_time = float(column.argmax()) / fps
  return traj, {
      "duration_s": duration,
      "keyframes": solved,
      "clamped_joints": clamped,
      "reach": reach,
      "max_joint_speed": {
          "joint": joint_name,
          "rad_s": round(speed, 2),
          "time_s": round(speed_time, 2),
      },
  }


def plant_body(
    model: mujoco.MjModel, traj: np.ndarray, body: str
) -> np.ndarray:
  """Moves the free root so `body` (a foot) keeps its start pose.

  Without this the root body is fixed in space, so bending the hips swings the
  legs instead of leaning the torso.

  Args:
    model: MuJoCo model whose root has a free joint.
    traj: `(T, nq)` trajectory.
    body: Body that stays fixed in the world.

  Returns:
    A copy of `traj` with the free joint's position and orientation adjusted.

  Raises:
    ValueError: If no free joint lies between `body` and the world.
  """
  bid = model.body(body).id
  free = [
      j
      for j in range(model.njnt)
      if int(model.jnt_type[j]) == int(mujoco.mjtJoint.mjJNT_FREE)
      and model.jnt_bodyid[j] in _ancestors(model, bid)
  ]
  if not free:
    raise ValueError(
        f"cannot plant {body!r}: the model has no free joint above it (the"
        " base is welded to the world)"
    )
  root = model.jnt_bodyid[free[0]]
  adr = model.jnt_qposadr[free[0]]
  data = mujoco.MjData(model)
  out = traj.copy()
  rot0 = pos0 = None
  quat = np.zeros(4)
  for i, q in enumerate(traj):
    data.qpos[:] = q
    mujoco.mj_kinematics(model, data)
    rot = data.xmat[bid].reshape(3, 3).copy()
    pos = data.xpos[bid].copy()
    if rot0 is None:
      rot0, pos0 = rot, pos
      continue
    fix = rot0 @ rot.T
    mujoco.mju_mat2Quat(quat, (fix @ data.xmat[root].reshape(3, 3)).ravel())
    out[i, adr : adr + 3] = fix @ (data.xpos[root] - pos) + pos0
    out[i, adr + 3 : adr + 7] = quat
  return out


def _subtree(model: mujoco.MjModel, root: int) -> set[int]:
  out = {root}
  for b in range(root + 1, model.nbody):
    if model.body_parentid[b] in out:
      out.add(b)
  return out


def measure_clearance(
    model: mujoco.MjModel,
    traj: np.ndarray,
    hands: list[str],
    keep_out: list[str],
    fps: int = DEFAULT_FPS,
    min_clearance_m: float = DEFAULT_MIN_CLEARANCE_M,
) -> dict[str, Any] | None:
  """Smallest distance between hand geoms and each keep-out body's geoms.

  Hand bodies include their descendants (fingers); keep-out bodies count only
  their own geoms, because the arms usually descend from the torso. A robot
  whose rest pose already holds a hand closer than `min_clearance_m` to a
  keep-out body is only required not to come closer than it rests.

  Args:
    model: MuJoCo model.
    traj: `(T, nq)` trajectory; frame 0 is the rest pose.
    hands: Hand body names.
    keep_out: Head and torso body names.
    fps: Trajectory frame rate.
    min_clearance_m: Required distance.

  Returns:
    The worst keep-out body's `min_clearance_m`, `time_s`, `hand`, `keep_out`
    and `limit_m`, plus `too_close` and `per_body` with one such entry per
    keep-out body (negative distance = penetration; capped at 0.3 m). None
    when either list is empty.
  """
  if not hands or not keep_out:
    return None
  hand_bodies: set[int] = set()
  for name in hands:
    hand_bodies |= _subtree(model, model.body(name).id)
  hand_geoms = [
      g for g in range(model.ngeom) if model.geom_bodyid[g] in hand_bodies
  ]
  if not hand_geoms:
    raise ValueError(
        "the `hands` bodies have no geoms; pick the last arm body that has"
        " geoms (see `geoms` in `describe`)"
    )
  data = mujoco.MjData(model)
  frames = sorted(set(range(0, traj.shape[0], 2)) | {0})
  entries = []
  for name in keep_out:
    kb = model.body(name).id
    keep_geoms = [
        g
        for g in range(model.ngeom)
        if model.geom_bodyid[g] == kb and kb not in hand_bodies
    ]
    if not keep_geoms:
      continue
    entry: dict[str, Any] = {"keep_out": name}
    best, rest = _CLEARANCE_CAP_M, _CLEARANCE_CAP_M
    for i in frames:
      data.qpos[:] = traj[i]
      mujoco.mj_kinematics(model, data)
      for hg in hand_geoms:
        for kg in keep_geoms:
          dist = float(
              mujoco.mj_geomDistance(
                  model, data, hg, kg, _CLEARANCE_CAP_M, None
              )
          )
          if i == 0:
            rest = min(rest, dist)
          if dist < best:
            best = dist
            entry.update(
                time_s=round(i / fps, 2),
                hand=model.body(model.geom_bodyid[hg]).name,
            )
    # Compared after rounding so the verdict always agrees with the numbers
    # that are reported.
    best, limit = round(best, 4), round(min(min_clearance_m, rest - 0.005), 4)
    entry.update(
        min_clearance_m=best,
        rest_clearance_m=round(rest, 4),
        limit_m=limit,
        too_close=bool(best < limit),
    )
    entries.append(entry)
  if not entries:
    raise ValueError("the `keep_out` bodies have no geoms (see `describe`)")
  worst = min(entries, key=lambda e: e["min_clearance_m"] - e["limit_m"])
  return {
      **worst,
      "too_close": any(e["too_close"] for e in entries),
      "per_body": entries,
  }


def _cameras(
    model: mujoco.MjModel, qpos: np.ndarray, front_azimuth: float
) -> dict[str, mujoco.MjvCamera]:
  """Front, 45-degree and close-up cameras framed on the robot's start pose."""
  data = mujoco.MjData(model)
  data.qpos[:] = qpos
  mujoco.mj_forward(model, data)
  geoms = [
      g
      for g in range(model.ngeom)
      if model.geom_bodyid[g] > 0
      and int(model.geom_type[g]) != int(mujoco.mjtGeom.mjGEOM_PLANE)
  ]
  lo = np.min([data.geom_xpos[g] - model.geom_rbound[g] for g in geoms], axis=0)
  hi = np.max([data.geom_xpos[g] + model.geom_rbound[g] for g in geoms], axis=0)
  height = float(hi[2] - lo[2])
  center = 0.5 * (lo + hi)

  def cam(z_frac: float, dist: float, azimuth: float) -> mujoco.MjvCamera:
    c = mujoco.MjvCamera()
    mujoco.mjv_defaultCamera(c)
    c.lookat[:] = [center[0], center[1], lo[2] + z_frac * height]
    c.distance, c.elevation, c.azimuth = dist * height, -5.0, azimuth
    return c

  return {
      "front": cam(0.62, 1.5, front_azimuth),
      "side": cam(0.62, 1.5, front_azimuth + 45.0),
      "closeup": cam(0.82, 0.9, front_azimuth),
  }


def render(
    model: mujoco.MjModel,
    traj: np.ndarray,
    out_dir: pathlib.Path,
    name: str,
    fps: int = DEFAULT_FPS,
    front_azimuth: float = 180.0,
) -> dict[str, str]:
  """Renders `<name>.mp4` (front | 45 degrees) and `<name>_closeup.mp4`.

  Args:
    model: MuJoCo model.
    traj: `(T, nq)` trajectory.
    out_dir: Output directory.
    name: File stem.
    fps: Frame rate.
    front_azimuth: Camera azimuth (degrees) that looks at the robot's front; 180
      for robots facing +x.

  Returns:
    `{'clip': path, 'closeup': path}`.
  """
  model.vis.global_.offwidth = max(model.vis.global_.offwidth, _VIEW_W)
  model.vis.global_.offheight = max(model.vis.global_.offheight, _VIEW_H)
  cams = _cameras(model, traj[0], front_azimuth)
  data = mujoco.MjData(model)
  wide = np.zeros((traj.shape[0], _VIEW_H, 2 * _VIEW_W, 3), np.uint8)
  close = np.zeros((traj.shape[0], _VIEW_H, _VIEW_W, 3), np.uint8)
  with mujoco.Renderer(model, height=_VIEW_H, width=_VIEW_W) as renderer:
    for i, q in enumerate(traj):
      data.qpos[:] = q
      mujoco.mj_forward(model, data)
      for view, target, x0 in (
          ("front", wide, 0),
          ("side", wide, _VIEW_W),
          ("closeup", close, 0),
      ):
        renderer.update_scene(data, camera=cams[view])
        target[i, :, x0 : x0 + _VIEW_W] = renderer.render()
  out_dir.mkdir(parents=True, exist_ok=True)
  paths = {
      "clip": out_dir / f"{name}.mp4",
      "closeup": out_dir / f"{name}_closeup.mp4",
  }
  gesture_video.write_video(str(paths["clip"]), wide, fps)
  gesture_video.write_video(str(paths["closeup"]), close, fps)
  return {k: str(v) for k, v in paths.items()}


def render_stills(
    model: mujoco.MjModel,
    traj: np.ndarray,
    frames: Sequence[int],
    out_dir: pathlib.Path,
    front_azimuth: float = 180.0,
) -> list[str]:
  """Writes one image per frame index: front | 45 degrees | close-up."""
  model.vis.global_.offwidth = max(model.vis.global_.offwidth, _VIEW_W)
  model.vis.global_.offheight = max(model.vis.global_.offheight, _VIEW_H)
  cams = _cameras(model, traj[0], front_azimuth)
  data = mujoco.MjData(model)
  out_dir.mkdir(parents=True, exist_ok=True)
  paths = []
  with mujoco.Renderer(model, height=_VIEW_H, width=_VIEW_W) as renderer:
    for n, i in enumerate(frames):
      data.qpos[:] = traj[i]
      mujoco.mj_forward(model, data)
      views = []
      for view in ("front", "side", "closeup"):
        renderer.update_scene(data, camera=cams[view])
        views.append(renderer.render().copy())
      path = out_dir / f"still_{n}_frame{i}.png"
      gesture_video.write_image(str(path), np.hstack(views))
      paths.append(str(path))
  return paths


def facts(report: dict[str, Any], min_clearance_m: float) -> list[str]:
  """Plain-language measured facts for the next plan revision."""
  out = []
  clearance = report.get("clearance") or {}
  for c in clearance.get("per_body") or [clearance]:
    if not c or c["min_clearance_m"] >= c.get("limit_m", min_clearance_m):
      continue
    d, limit = c["min_clearance_m"], c.get("limit_m", min_clearance_m)
    how = (
        f"passes through it by {-100 * d:.1f} cm"
        if d < 0
        else f"comes within {100 * d:.1f} cm of it"
    )
    out.append(
        f"At {c['time_s']} s the hand ({c['hand']}) is too close to"
        f" {c['keep_out']}: it {how}. It must stay at least"
        f" {100 * limit:.1f} cm away; move the hand away from the body a few"
        " cm at a time (see `hand_pos` under `keyframes`). This plan cannot be"
        " accepted."
    )
  speed = report.get("max_joint_speed") or {}
  if report.get("too_fast"):
    rate, limit = speed["rad_s"], speed["limit_rad_s"]
    out.append(
        f"Around {speed.get('time_s', 0)} s joint {speed['joint']} moves at"
        f" {rate:.1f} rad/s, above the {limit:.1f} rad/s limit. Give that"
        f" stroke at least {rate / limit:.1f} times as long, or make it"
        " smaller. This plan cannot be accepted."
    )
  for r in report["reach"]:
    if r["unreached"]:
      out.append(
          f"At {r['time_s']} s {r['target']} missed its reach target by"
          f" {100 * r['error_m']:.0f} cm. Moving the target further the same"
          " way will not help; bring it back within reach."
      )
  for c in report["clamped_joints"]:
    out.append(
        f"At {c['time_s']} s joint {c['joint']} was asked for"
        f" {c['requested']:.2f} rad, outside its range {c['range']}; it was"
        " clamped."
    )
  return out


def main(argv: list[str] | None = None) -> None:
  parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
  sub = parser.add_subparsers(dest="command", required=True)
  for cmd in ("describe", "check", "render"):
    p = sub.add_parser(cmd)
    p.add_argument("--model", required=True, help="MJCF scene or model file.")
    p.add_argument("--keyframe", default="", help="MJCF keyframe start pose.")
  sub.choices["describe"].add_argument(
      "--hands",
      nargs="*",
      default=[],
      help="Bodies for which each joint reports `moves_hand`.",
  )
  for cmd in ("check", "render"):
    p = sub.choices[cmd]
    p.add_argument("--plan", required=True, help="Plan JSON file.")
    p.add_argument("--fps", type=int, default=DEFAULT_FPS)
    p.add_argument(
        "--min_clearance_m", type=float, default=DEFAULT_MIN_CLEARANCE_M
    )
    p.add_argument("--front_azimuth", type=float, default=180.0)
    p.add_argument(
        "--max_joint_speed",
        type=float,
        default=DEFAULT_MAX_JOINT_SPEED,
        help="Joint speed limit in rad/s; use the robot's own limit if known.",
    )
  sub.choices["check"].add_argument(
      "--stills_dir",
      default="",
      help="Write one still image per keyframe (three views) here.",
  )
  p = sub.choices["render"]
  p.add_argument("--out_dir", required=True)
  p.add_argument("--name", default="gesture")
  args = parser.parse_args(argv)
  model = mujoco.MjModel.from_xml_path(args.model)
  if args.command == "describe":
    print(json.dumps(describe(model, args.keyframe, args.hands), indent=1))
    return
  plan = json.loads(pathlib.Path(args.plan).read_text())
  traj, report = build_trajectory(model, plan, args.fps, args.keyframe)
  report["clearance"] = measure_clearance(
      model,
      traj,
      plan.get("hands") or [],
      plan.get("keep_out") or [],
      args.fps,
      args.min_clearance_m,
  )
  report["too_close"] = bool(
      report["clearance"] and report["clearance"]["too_close"]
  )
  report["max_joint_speed"]["limit_rad_s"] = args.max_joint_speed
  report["too_fast"] = bool(
      report["max_joint_speed"]["rad_s"] > args.max_joint_speed
  )
  report["facts"] = facts(report, args.min_clearance_m)
  if args.command == "check" and args.stills_dir:
    report["stills"] = render_stills(
        model,
        traj,
        [k["frame"] for k in report["keyframes"]],
        pathlib.Path(args.stills_dir),
        args.front_azimuth,
    )
  if args.command == "render":
    report.update(
        render(
            model,
            traj,
            pathlib.Path(args.out_dir),
            args.name,
            args.fps,
            args.front_azimuth,
        )
    )
    path = pathlib.Path(args.out_dir) / f"{args.name}_report.json"
    path.write_text(json.dumps(report, indent=1))
  print(json.dumps(report, indent=1))


if __name__ == "__main__":
  main()
