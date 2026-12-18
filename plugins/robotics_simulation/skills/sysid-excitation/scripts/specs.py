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
"""Robot platform specifications and generic MJCF / joint-limit builders.

Plain Python stdlib + numpy only (optional mujoco for MJCF inspection) so this
module runs directly on robot workstations without monorepo dependencies.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, field
import os
from pathlib import Path
from typing import Any
import xml.etree.ElementTree as ET

import numpy as np


@dataclass(frozen=True)
class ArmSpec:
  """Per-arm kinematic, dynamic, and safety limits.

  Attributes:
    name: Arm identifier (e.g. 'left', 'right', 'arm').
    joint_names: Ordered joint names matching command and telemetry vectors.
    q_min: Lower hardware joint limits in rad, shape (D,).
    q_max: Upper hardware joint limits in rad, shape (D,).
    dq_max: Conservative operational joint velocity limits in rad/s, shape (D,).
    ddq_max: Conservative operational joint acceleration caps in rad/s^2, (D,).
    tau_max: Joint torque limits in Nm, shape (D,).
    kp: Nominal position-servo or impedance stiffness in Nm/rad, shape (D,).
    home_q: Neutral excitation center pose in rad, shape (D,).
    park_q: Drop-proof resting / park pose in rad, shape (D,).
    folded_q: Optional tucked/folded pose for facing bimanual arms, shape (D,).
    pose1_delta: Gentle loaded excursion offset from home_q, shape (D,).
    hold_deltas: Optional tuple of wide static-hold offsets from home_q for
      gravity/payload/tilt observability, each shape (D,).
    amp_max: Per-joint maximum dynamic/pass excursion amplitude in rad, (D,).
    limit_margin: Safety padding kept inside [q_min, q_max] in rad.
    mirror_signs: Sign vector (+1/-1) mapping left-arm deltas to this arm.
  """

  name: str
  joint_names: tuple[str, ...]
  q_min: np.ndarray
  q_max: np.ndarray
  dq_max: np.ndarray
  ddq_max: np.ndarray
  tau_max: np.ndarray
  kp: np.ndarray
  home_q: np.ndarray
  park_q: np.ndarray
  folded_q: np.ndarray | None = None
  pose1_delta: np.ndarray = field(default_factory=lambda: np.array([]))
  hold_deltas: tuple[np.ndarray, ...] = ()
  amp_max: np.ndarray = field(default_factory=lambda: np.array([]))
  limit_margin: float = 0.12
  mirror_signs: np.ndarray = field(default_factory=lambda: np.array([]))

  def __post_init__(self) -> None:
    dof = len(self.joint_names)
    for attr in (
        "q_min",
        "q_max",
        "dq_max",
        "ddq_max",
        "tau_max",
        "kp",
        "home_q",
        "park_q",
    ):
      arr = np.asarray(getattr(self, attr), dtype=np.float64)
      if arr.shape != (dof,):
        raise ValueError(f"{self.name}.{attr} shape {arr.shape} != ({dof},)")
      if not np.all(np.isfinite(arr)):
        raise ValueError(f"{self.name}.{attr} contains non-finite values")
      object.__setattr__(self, attr, arr)

    if np.any(self.q_max <= self.q_min):
      raise ValueError(f"{self.name}: q_max must exceed q_min on all joints")
    for pos_attr in ("dq_max", "ddq_max", "tau_max", "kp"):
      if np.any(getattr(self, pos_attr) <= 0.0):
        raise ValueError(f"{self.name}.{pos_attr} must be strictly positive")
    if self.limit_margin < 0.0 or np.any(self.padded_max < self.padded_min):
      raise ValueError(f"{self.name}: invalid limit_margin {self.limit_margin}")
    if np.any(self.home_q < self.padded_min - 1e-9) or np.any(
        self.home_q > self.padded_max + 1e-9
    ):
      raise ValueError(f"{self.name}: home_q outside padded joint limits")
    if np.any(self.park_q < self.q_min - 1e-9) or np.any(
        self.park_q > self.q_max + 1e-9
    ):
      raise ValueError(f"{self.name}: park_q outside joint limits")

    if self.folded_q is not None:
      fq = np.asarray(self.folded_q, dtype=np.float64)
      if fq.shape != (dof,) or not np.all(np.isfinite(fq)):
        raise ValueError(f"{self.name}.folded_q shape {fq.shape} != ({dof},)")
      if np.any(fq < self.q_min - 1e-9) or np.any(fq > self.q_max + 1e-9):
        raise ValueError(f"{self.name}: folded_q outside joint limits")
      object.__setattr__(self, "folded_q", fq)

    if self.pose1_delta.size == 0:
      span = np.minimum(
          self.q_max - self.limit_margin - self.home_q,
          self.home_q - (self.q_min + self.limit_margin),
      )
      default_p1 = np.clip(
          0.10 * np.ones(dof), 0.0, np.maximum(0.0, 0.4 * span)
      )
      object.__setattr__(self, "pose1_delta", default_p1)
    else:
      arr = np.asarray(self.pose1_delta, dtype=np.float64)
      if arr.shape != (dof,) or not np.all(np.isfinite(arr)):
        raise ValueError(
            f"{self.name}.pose1_delta shape {arr.shape} != ({dof},)"
        )
      object.__setattr__(self, "pose1_delta", arr)

    if self.hold_deltas:
      cleaned_holds = []
      for idx, delta in enumerate(self.hold_deltas):
        arr = np.asarray(delta, dtype=np.float64)
        if arr.shape != (dof,) or not np.all(np.isfinite(arr)):
          raise ValueError(
              f"{self.name}.hold_deltas[{idx}] shape {arr.shape} != ({dof},)"
          )
        cleaned_holds.append(arr)
      object.__setattr__(self, "hold_deltas", tuple(cleaned_holds))

    if self.amp_max.size == 0:
      room = np.minimum(
          self.q_max - self.limit_margin - self.home_q,
          self.home_q - (self.q_min + self.limit_margin),
      )
      object.__setattr__(
          self, "amp_max", np.clip(0.20, 0.05, np.maximum(0.05, 0.6 * room))
      )
    else:
      arr = np.asarray(self.amp_max, dtype=np.float64)
      if arr.shape != (dof,) or not np.all(np.isfinite(arr)) or np.any(arr < 0):
        raise ValueError(f"{self.name}.amp_max invalid shape/values")
      object.__setattr__(self, "amp_max", arr)

    if self.mirror_signs.size == 0:
      object.__setattr__(self, "mirror_signs", np.ones(dof, dtype=np.float64))
    else:
      arr = np.asarray(self.mirror_signs, dtype=np.float64)
      if arr.shape != (dof,) or not np.all(np.isfinite(arr)):
        raise ValueError(
            f"{self.name}.mirror_signs shape {arr.shape} != ({dof},)"
        )
      object.__setattr__(self, "mirror_signs", arr)

  @property
  def dof(self) -> int:
    return len(self.joint_names)

  @property
  def padded_min(self) -> np.ndarray:
    return self.q_min + self.limit_margin

  @property
  def padded_max(self) -> np.ndarray:
    return self.q_max - self.limit_margin


@dataclass(frozen=True)
class RobotSpec:
  """Multi-arm robot platform specification for SysID excitation.

  Attributes:
    name: Platform key ('fr3_duo', 'trossen_wxai', 'yam', 'yam_pro', or custom).
    arms: Ordered mapping-like tuple of (arm_name, ArmSpec).
    cmd_hz: Outer command streaming rate in Hz.
    state_hz: State telemetry logging rate in Hz.
    compliant: True for compliant impedance arms (wider tracking tolerance).
    enforce_single_arm: True when facing arms must execute one arm at a time.
    supports_feedforward: True when vel/acc feedforward can be toggled.
    sub_interp: Sub-interpolation factor per command tick (e.g. 4 -> 400 Hz).
    has_torque: True when joint torque / motor effort telemetry is reported.
    torque_source: Origin of `tau_j` telemetry ('link_torque_sensor',
      'motor_current_estimate', 'none', or 'unknown').
    has_ft_sensor: True when optional wrist F/T wrench is available.
    fit_gains_default: Default for fitting actuator (kp, kv) in fit_sysid.py
      (False when live firmware gains are already in exact SI Nm/rad & Nms/rad).
    gravcomp_default: Default firmware gravity-compensation state when probe
      metadata does not report `use_gravity_comp`.
    max_first_cmd_jump_rad: Guard threshold for initial command discontinuity.
    menagerie_rel_xml: Relative path to default MuJoCo scene XML if available.
    notes: Platform-specific operational reminders.
  """

  name: str
  arms: dict[str, ArmSpec]
  cmd_hz: float = 100.0
  state_hz: float = 100.0
  compliant: bool = False
  enforce_single_arm: bool = False
  supports_feedforward: bool = False
  sub_interp: int = 1
  has_torque: bool = True
  torque_source: str = "unknown"
  has_ft_sensor: bool = False
  fit_gains_default: bool = True
  gravcomp_default: bool = False
  max_first_cmd_jump_rad: float = 0.05
  menagerie_rel_xml: str = ""
  notes: str = ""

  def arm_names(self) -> tuple[str, ...]:
    return tuple(self.arms.keys())

  def select_arms(self, arm_arg: str) -> tuple[str, ...]:
    """Resolves --arm={all,left,right,...} and enforces single-arm rules."""
    if arm_arg == "all":
      if self.enforce_single_arm and len(self.arms) > 1:
        choices = "|".join(self.arms.keys())
        raise ValueError(
            f"Robot {self.name!r} enforces single-arm execution while the"
            f" opposite arm stays folded; pass --arm={choices}."
        )
      return self.arm_names()
    if arm_arg not in self.arms:
      raise ValueError(
          f"Unknown arm {arm_arg!r} for robot {self.name!r}; expected one of"
          f" {list(self.arms.keys())} or 'all'."
      )
    return (arm_arg,)

  def to_metadata(self) -> dict[str, Any]:
    """Returns a JSON-serializable summary of the platform specification."""
    return {
        "robot": self.name,
        "cmd_hz": self.cmd_hz,
        "state_hz": self.state_hz,
        "compliant": self.compliant,
        "enforce_single_arm": self.enforce_single_arm,
        "supports_feedforward": self.supports_feedforward,
        "sub_interp": self.sub_interp,
        "has_torque": self.has_torque,
        "torque_source": self.torque_source,
        "has_ft_sensor": self.has_ft_sensor,
        "arms": {
            k: {
                "joint_names": list(a.joint_names),
                "q_min": a.q_min.tolist(),
                "q_max": a.q_max.tolist(),
                "dq_max": a.dq_max.tolist(),
                "ddq_max": a.ddq_max.tolist(),
                "tau_max": a.tau_max.tolist(),
                "kp": a.kp.tolist(),
                "home_q": a.home_q.tolist(),
                "park_q": a.park_q.tolist(),
                "folded_q": (
                    a.folded_q.tolist() if a.folded_q is not None else None
                ),
            }
            for k, a in self.arms.items()
        },
    }


def _make_fr3_duo_spec() -> RobotSpec:
  """7-DOF bimanual Franka FR3 Duo with compliant impedance."""
  q_min = np.array(
      [-2.7437, -1.7837, -2.9007, -3.0421, -2.8065, 0.5445, -3.0159]
  )
  q_max = np.array([2.7437, 1.7837, 2.9007, -0.1518, 2.8065, 4.5169, 3.0159])
  dq_max = np.array([1.2, 1.2, 1.2, 1.2, 1.8, 1.8, 1.8])
  ddq_max = np.array([3.5, 3.5, 3.5, 3.5, 5.0, 5.0, 5.0])
  tau_max = np.array([87.0, 87.0, 87.0, 87.0, 12.0, 12.0, 12.0])
  kp = np.array([600.0, 600.0, 600.0, 600.0, 250.0, 150.0, 50.0])
  mirror = np.array([-1.0, 1.0, -1.0, 1.0, -1.0, 1.0, -1.0])

  left_home = np.array([0.85, -0.30, -0.40, -2.05, 0.70, 1.95, -0.65])
  right_home = left_home * mirror
  left_park = np.array([0.90, -0.30, -0.433, -2.118, 0.8727, 1.9509, -0.7647])
  right_park = left_park * mirror
  pose1_left = np.array([-0.12, -0.28, 0.12, -0.28, -0.30, 0.35, -0.40])
  hold_deltas_left = (
      np.array([0.15, 0.35, -0.15, 0.35, 0.40, -0.45, 0.55]),
      np.array([-0.15, -0.30, 0.15, -0.30, -0.40, 0.45, -0.55]),
      np.array([0.12, 0.25, -0.12, 0.25, 0.30, -0.35, 0.40]),
  )
  amp_max = np.array([0.14, 0.12, 0.14, 0.14, 0.22, 0.22, 0.25])

  left = ArmSpec(
      name="left",
      joint_names=tuple(f"left_fr3v2_joint{i}" for i in range(1, 8)),
      q_min=q_min,
      q_max=q_max,
      dq_max=dq_max,
      ddq_max=ddq_max,
      tau_max=tau_max,
      kp=kp,
      home_q=left_home,
      park_q=left_park,
      pose1_delta=pose1_left,
      hold_deltas=hold_deltas_left,
      amp_max=amp_max,
      limit_margin=0.14,
      mirror_signs=np.ones(7),
  )
  right = ArmSpec(
      name="right",
      joint_names=tuple(f"right_fr3v2_joint{i}" for i in range(1, 8)),
      q_min=q_min,
      q_max=q_max,
      dq_max=dq_max,
      ddq_max=ddq_max,
      tau_max=tau_max,
      kp=kp,
      home_q=right_home,
      park_q=right_park,
      pose1_delta=pose1_left * mirror,
      hold_deltas=tuple(d * mirror for d in hold_deltas_left),
      amp_max=amp_max,
      limit_margin=0.14,
      mirror_signs=mirror,
  )
  return RobotSpec(
      name="fr3_duo",
      arms={"left": left, "right": right},
      cmd_hz=200.0,
      state_hz=1000.0,
      compliant=True,
      enforce_single_arm=False,
      supports_feedforward=False,
      sub_interp=1,
      has_torque=True,
      torque_source="link_torque_sensor",
      has_ft_sensor=False,
      fit_gains_default=False,
      gravcomp_default=True,
      menagerie_rel_xml=(
          "franka_fr3_duo/scene_with_spine.xml"
      ),
      notes=(
          "1 kHz FCI state / 200 Hz stamped commands, link-side tau_j, "
          "compliant impedance. Probe live firmware model (fr3 v1 vs fr3v2), "
          "payload/CoM/inertia, and mount orientation before motion."
      ),
  )


def _make_trossen_wxai_spec() -> RobotSpec:
  """6-DOF facing bimanual Trossen WXAI with 4x sub-interpolated 400 Hz FF."""
  q_min = np.array([-3.05433, 0.0, 0.0, -1.5708, -1.5708, -3.14159])
  q_max = np.array([3.05433, 3.14159, 2.35619, 1.5708, 1.5708, 3.14159])
  dq_max = np.array([1.2, 1.2, 1.2, 1.5, 1.5, 1.8])
  ddq_max = np.array([3.5, 3.5, 3.5, 4.5, 4.5, 5.0])
  tau_max = np.array([27.0, 27.0, 27.0, 7.0, 7.0, 7.0])
  kp = np.array([65.0922, 83.6987, 115.808, 45.9726, 11.3646, 4.38885])

  # Raised pose: q1=1.25 raises link2 high & back, q2=1.65 lifts forearm upward
  # (z > 0.35 m above table, x far from folded opposite arm).
  home_q = np.array([0.0, 1.25, 1.65, -0.25, 0.0, 0.0])
  folded_q = np.array([0.0, 0.05, 0.05, 0.0, 0.0, 0.0])
  # Wide high-clearance gravity shift (~4.7 Nm shoulder / ~2.7 Nm elbow delta)
  # so Stage 2 'pass' at pose 1 genuinely probes load-dependent friction.
  pose1_delta = np.array([-0.35, -0.30, 0.30, -0.45, -0.35, 0.45])
  # Wide static poses spanning shoulder/elbow/wrist for gravity observability
  # (~8.7 Nm shoulder and ~3.7 Nm elbow gravity swing, dwarfing stiction),
  # with base yaw on the forward reach to preserve >= 0.20 m arm-to-arm clearance.
  hold_deltas = (
      np.array([0.55, 0.40, -0.35, 0.65, 0.55, -0.75]),
      np.array([-0.40, -0.30, 0.30, -0.60, -0.55, 0.75]),
      np.array([0.35, -0.20, -0.35, 0.45, 0.40, 0.50]),
  )
  amp_max = np.array([0.20, 0.14, 0.14, 0.18, 0.22, 0.28])

  arms = {}
  for side in ("left", "right"):
    arms[side] = ArmSpec(
        name=side,
        joint_names=tuple(f"{side}/joint_{i}" for i in range(6)),
        q_min=q_min,
        q_max=q_max,
        dq_max=dq_max,
        ddq_max=ddq_max,
        tau_max=tau_max,
        kp=kp,
        home_q=home_q,
        park_q=folded_q,
        folded_q=folded_q,
        pose1_delta=pose1_delta,
        hold_deltas=hold_deltas,
        amp_max=amp_max,
        limit_margin=0.14,
        mirror_signs=np.ones(6),
    )

  return RobotSpec(
      name="trossen_wxai",
      arms=arms,
      cmd_hz=100.0,
      state_hz=100.0,
      compliant=False,
      enforce_single_arm=True,
      supports_feedforward=True,
      sub_interp=4,
      has_torque=True,
      torque_source="motor_current_estimate",
      has_ft_sensor=False,
      gravcomp_default=True,
      menagerie_rel_xml="trossen_wxai/scene.xml",
      notes=(
          "Facing bimanual 6-DOF; single-arm execution enforced while opposite "
          "arm stays folded. Uses 4x sub-interpolated 400 Hz streaming with "
          "goal_time=0 and vel/acc feedforward; supports --auto_fold."
      ),
  )


def _make_yam_spec() -> RobotSpec:
  """6-DOF bimanual I2RT YAM over CAN (position-only, 100 Hz)."""
  q_min = np.array([-2.61799, 0.0, 0.0, -1.5708, -1.5708, -2.0944])
  q_max = np.array([3.05433, 3.66519, 3.66519, 1.5708, 1.5708, 2.0944])
  dq_max = np.array([1.2, 1.2, 1.2, 1.5, 1.5, 1.8])
  ddq_max = np.array([3.5, 3.5, 3.5, 4.5, 4.5, 5.0])
  tau_max = np.array([28.0, 28.0, 28.0, 10.0, 10.0, 10.0])
  kp = np.array([40.0, 40.0, 40.0, 20.0, 10.0, 10.0])
  mirror = np.array([-1.0, 1.0, 1.0, 1.0, -1.0, -1.0])

  # Raised pose: q2=1.35 lifts link2 high, q3=1.85 pitches forearm upward
  # (wrist z > 0.35 m above floor, wide elbow opening for self-clearance).
  left_home = np.array([0.05, 1.35, 1.85, -0.35, 0.0, 0.0])
  right_home = left_home * mirror
  # True mechanical cradle resting pose so torque-off in close() never drops.
  park_q = np.array([0.0, 0.0, 0.0, -0.05, 0.0, 0.0])
  pose1_left = np.array([0.0, -0.30, 0.30, -0.40, -0.35, 0.45])
  hold_deltas_left = (
      np.array([0.0, 0.45, -0.35, 0.65, 0.55, -0.70]),
      np.array([0.0, -0.30, 0.30, -0.55, -0.55, 0.70]),
      np.array([0.25, -0.20, -0.30, 0.45, 0.40, 0.45]),
  )
  amp_max = np.array([0.18, 0.14, 0.14, 0.18, 0.22, 0.26])

  left = ArmSpec(
      name="left",
      joint_names=tuple(f"left/joint{i}" for i in range(1, 7)),
      q_min=q_min,
      q_max=q_max,
      dq_max=dq_max,
      ddq_max=ddq_max,
      tau_max=tau_max,
      kp=kp,
      home_q=left_home,
      park_q=park_q,
      pose1_delta=pose1_left,
      hold_deltas=hold_deltas_left,
      amp_max=amp_max,
      limit_margin=0.15,
      mirror_signs=np.ones(6),
  )
  right = ArmSpec(
      name="right",
      joint_names=tuple(f"right/joint{i}" for i in range(1, 7)),
      q_min=q_min,
      q_max=q_max,
      dq_max=dq_max,
      ddq_max=ddq_max,
      tau_max=tau_max,
      kp=kp,
      home_q=right_home,
      park_q=park_q,
      pose1_delta=pose1_left * mirror,
      hold_deltas=tuple(d * mirror for d in hold_deltas_left),
      amp_max=amp_max,
      limit_margin=0.15,
      mirror_signs=mirror,
  )
  return RobotSpec(
      name="yam",
      arms={"left": left, "right": right},
      cmd_hz=100.0,
      state_hz=100.0,
      compliant=False,
      enforce_single_arm=False,
      supports_feedforward=False,
      sub_interp=1,
      has_torque=True,
      torque_source="motor_current_estimate",
      has_ft_sensor=False,
      fit_gains_default=False,
      gravcomp_default=True,
      max_first_cmd_jump_rad=0.05,
      menagerie_rel_xml="i2rt_yam/yam.xml",
      notes=(
          "6-DOF bimanual CAN via i2rt, 100 Hz position-only. Records active "
          "use_gravity_comp/gravity_comp_factor/kp/kd and guards first command "
          "against large jumps."
      ),
  )


def _make_yam_pro_spec() -> RobotSpec:
  """6-DOF I2RT YAM Pro over CAN (position-only, 100 Hz, cradle-safe park)."""
  q_min = np.array([-2.76799, -0.15, -0.15, -1.84297, -1.7208, -2.2444])
  q_max = np.array([3.29159, 3.81519, 3.29159, 1.7208, 1.7208, 2.2444])
  dq_max = np.array([1.2, 1.2, 1.2, 1.5, 1.5, 1.8])
  ddq_max = np.array([3.5, 3.5, 3.5, 4.5, 4.5, 5.0])
  tau_max = np.array([28.0, 28.0, 28.0, 10.0, 10.0, 10.0])
  kp = np.array([80.0, 80.0, 80.0, 40.0, 10.0, 10.0])
  mirror = np.array([-1.0, 1.0, 1.0, 1.0, -1.0, -1.0])

  left_home = np.array([0.05, 1.35, 1.85, -0.35, 0.0, 0.0])
  right_home = left_home * mirror
  # True mechanical cradle resting pose so torque-off in close() never drops.
  park_q = np.array([0.0, 0.0, 0.0, -0.05, 0.0, 0.0])
  pose1_left = np.array([0.0, -0.30, 0.30, -0.40, -0.35, 0.45])
  hold_deltas_left = (
      np.array([0.0, 0.45, -0.35, 0.65, 0.55, -0.70]),
      np.array([0.0, -0.30, 0.30, -0.55, -0.55, 0.70]),
      np.array([0.25, -0.20, -0.30, 0.45, 0.40, 0.45]),
  )
  amp_max = np.array([0.18, 0.14, 0.14, 0.18, 0.22, 0.26])

  left = ArmSpec(
      name="left",
      joint_names=tuple(f"left/joint{i}" for i in range(1, 7)),
      q_min=q_min,
      q_max=q_max,
      dq_max=dq_max,
      ddq_max=ddq_max,
      tau_max=tau_max,
      kp=kp,
      home_q=left_home,
      park_q=park_q,
      pose1_delta=pose1_left,
      hold_deltas=hold_deltas_left,
      amp_max=amp_max,
      limit_margin=0.15,
      mirror_signs=np.ones(6),
  )
  right = ArmSpec(
      name="right",
      joint_names=tuple(f"right/joint{i}" for i in range(1, 7)),
      q_min=q_min,
      q_max=q_max,
      dq_max=dq_max,
      ddq_max=ddq_max,
      tau_max=tau_max,
      kp=kp,
      home_q=right_home,
      park_q=park_q,
      pose1_delta=pose1_left * mirror,
      hold_deltas=tuple(d * mirror for d in hold_deltas_left),
      amp_max=amp_max,
      limit_margin=0.15,
      mirror_signs=mirror,
  )
  return RobotSpec(
      name="yam_pro",
      arms={"left": left, "right": right},
      cmd_hz=100.0,
      state_hz=100.0,
      compliant=False,
      enforce_single_arm=False,
      supports_feedforward=False,
      sub_interp=1,
      has_torque=True,
      torque_source="motor_current_estimate",
      has_ft_sensor=False,
      fit_gains_default=False,
      gravcomp_default=True,
      max_first_cmd_jump_rad=0.05,
      menagerie_rel_xml=(
          "i2rt_yam/yam_linear_4310.xml"
      ),
      notes=(
          "6-DOF I2RT YAM Pro CAN via i2rt, 100 Hz position-only. Uses YAM Pro "
          "joint limits, kp=[80,80,80,40,10,10], and cradle-resting park_q."
      ),
  )


BUILTIN_BUILDERS = {
    "fr3_duo": _make_fr3_duo_spec,
    "trossen_wxai": _make_trossen_wxai_spec,
    "yam": _make_yam_spec,
    "yam_pro": _make_yam_pro_spec,
}


def get_builtin_spec(name: str) -> RobotSpec:
  """Returns a built-in RobotSpec by platform name."""
  key = name.strip().lower()
  if key not in BUILTIN_BUILDERS:
    raise ValueError(
        f"Unknown robot {name!r}; built-ins: {sorted(BUILTIN_BUILDERS)}."
    )
  return BUILTIN_BUILDERS[key]()


def spec_from_limits(
    name: str,
    q_min: Sequence[float],
    q_max: Sequence[float],
    *,
    home_q: Sequence[float] | None = None,
    park_q: Sequence[float] | None = None,
    dq_max: Sequence[float] | float = 0.50,
    ddq_max: Sequence[float] | float = 2.0,
    tau_max: Sequence[float] | float = 30.0,
    kp: Sequence[float] | float = 80.0,
    joint_names: Sequence[str] | None = None,
    cmd_hz: float = 100.0,
    state_hz: float | None = None,
    compliant: bool = False,
    limit_margin: float = 0.12,
    arm_name: str = "arm",
) -> RobotSpec:
  """Builds a conservative single-arm RobotSpec from joint limits.

  Defaults to <= 0.50 rad/s speed cap for unknown / uncalibrated arms.
  """
  lo = np.asarray(q_min, dtype=np.float64)
  hi = np.asarray(q_max, dtype=np.float64)
  if lo.ndim != 1 or lo.shape != hi.shape or np.any(hi <= lo):
    raise ValueError("q_min and q_max must be 1-D arrays with q_max > q_min.")
  dof = lo.size
  mid = 0.5 * (lo + hi)
  hq = mid if home_q is None else np.asarray(home_q, dtype=np.float64)
  pq = hq.copy() if park_q is None else np.asarray(park_q, dtype=np.float64)

  def _vec(val: Sequence[float] | float) -> np.ndarray:
    arr = np.asarray(val, dtype=np.float64)
    return np.full(dof, float(arr)) if arr.ndim == 0 else arr

  jnames = (
      tuple(joint_names)
      if joint_names is not None
      else tuple(f"joint_{i}" for i in range(dof))
  )
  # Shrink margin automatically if any joint has a narrow span.
  eff_margin = min(limit_margin, float(np.min(hi - lo)) * 0.15)
  arm = ArmSpec(
      name=arm_name,
      joint_names=jnames,
      q_min=lo,
      q_max=hi,
      dq_max=_vec(dq_max),
      ddq_max=_vec(ddq_max),
      tau_max=_vec(tau_max),
      kp=_vec(kp),
      home_q=hq,
      park_q=pq,
      limit_margin=eff_margin,
  )
  return RobotSpec(
      name=name,
      arms={arm_name: arm},
      cmd_hz=cmd_hz,
      state_hz=cmd_hz if state_hz is None else state_hz,
      compliant=compliant,
  )


def spec_from_mjcf(
    xml_path: str | os.PathLike[str],
    *,
    name: str | None = None,
    joint_names: Sequence[str] | None = None,
    cmd_hz: float = 100.0,
    dq_max: float = 0.50,
    ddq_max: float = 2.0,
    compliant: bool = False,
    arm_name: str = "arm",
) -> RobotSpec:
  """Extracts a conservative RobotSpec directly from an MJCF XML file.

  Uses mujoco when installed (resolving includes, defaults, and keyframes), and
  falls back to plain ElementTree parsing when mujoco is unavailable.
  """
  path = Path(xml_path)
  robot_name = name or path.stem
  try:
    import mujoco  # pylint: disable=g-import-not-at-top

    model = mujoco.MjModel.from_xml_path(str(path))
    jids: list[int] = []
    if joint_names is not None:
      for jn in joint_names:
        jid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, jn)
        if jid < 0:
          raise ValueError(f"Joint {jn!r} not found in {path}")
        jids.append(int(jid))
    else:
      for jid in range(model.njnt):
        if model.jnt_type[jid] == mujoco.mjtJoint.mjJNT_HINGE:
          jname = mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_JOINT, jid) or ""
          if "finger" in jname.lower() or "carriage" in jname.lower():
            continue
          jids.append(jid)
    if not jids:
      raise ValueError(f"No hinge arm joints found in {path}")

    names = [
        mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_JOINT, j) or f"joint_{j}"
        for j in jids
    ]
    lo = np.array([
        model.jnt_range[j, 0] if model.jnt_limited[j] else -np.pi for j in jids
    ])
    hi = np.array(
        [model.jnt_range[j, 1] if model.jnt_limited[j] else np.pi for j in jids]
    )
    home = 0.5 * (lo + hi)
    if model.nkey > 0:
      q0 = model.key_qpos[0]
      home = np.array([q0[model.jnt_qposadr[j]] for j in jids])
      eff_margin = min(0.12, float(np.min(hi - lo)) * 0.15)
      home = np.clip(home, lo + eff_margin, hi - eff_margin)
    kp = np.full(len(jids), 80.0)
    tau = np.full(len(jids), 30.0)
    for aid in range(model.nu):
      if model.actuator_trntype[aid] == mujoco.mjtTrn.mjTRN_JOINT:
        jid = int(model.actuator_trnid[aid, 0])
        if jid in jids:
          idx = jids.index(jid)
          if model.actuator_gainprm[aid, 0] > 0:
            kp[idx] = float(model.actuator_gainprm[aid, 0])
          if model.actuator_forcelimited[aid]:
            tau[idx] = max(
                abs(float(model.actuator_forcerange[aid, 0])),
                abs(float(model.actuator_forcerange[aid, 1])),
            )
    return spec_from_limits(
        robot_name,
        lo,
        hi,
        home_q=home,
        dq_max=dq_max,
        ddq_max=ddq_max,
        tau_max=tau,
        kp=kp,
        joint_names=names,
        cmd_hz=cmd_hz,
        compliant=compliant,
        arm_name=arm_name,
    )
  except ImportError:
    pass

  # Stdlib XML fallback when mujoco is not installed on a robot host.
  raw_xml = path.read_text(encoding="utf-8")
  if "<!DOCTYPE" in raw_xml.upper() or "<!ENTITY" in raw_xml.upper():
    raise ValueError(
        f"Refusing to parse {path}: DTD/ENTITY declarations are disallowed."
    )
  root = ET.fromstring(raw_xml)
  worldbody = root.find("worldbody")
  if worldbody is None:
    raise ValueError(f"No <worldbody> element found in {path}")
  wanted = set(joint_names) if joint_names is not None else None
  found_names: list[str] = []
  lo_list: list[float] = []
  hi_list: list[float] = []
  for elem in worldbody.iter("joint"):
    jtype = elem.attrib.get("type", "hinge")
    if jtype != "hinge":
      continue
    jn = elem.attrib.get("name", f"joint_{len(found_names)}")
    if wanted is not None and jn not in wanted:
      continue
    if wanted is None and ("finger" in jn.lower() or "carriage" in jn.lower()):
      continue
    rng = elem.attrib.get("range")
    if not rng:
      raise ValueError(
          f"Joint {jn!r} in {path} lacks explicit range attribute; install"
          " mujoco or pass explicit limits via spec_from_limits()."
      )
    parts = [float(x) for x in rng.split()]
    if len(parts) != 2:
      raise ValueError(f"Joint {jn!r} in {path} has malformed range {rng!r}")
    found_names.append(jn)
    lo_list.append(parts[0])
    hi_list.append(parts[1])

  if not found_names:
    raise ValueError(f"No hinge joints found in {path}")
  return spec_from_limits(
      robot_name,
      lo_list,
      hi_list,
      dq_max=dq_max,
      ddq_max=ddq_max,
      joint_names=found_names,
      cmd_hz=cmd_hz,
      compliant=compliant,
      arm_name=arm_name,
  )
