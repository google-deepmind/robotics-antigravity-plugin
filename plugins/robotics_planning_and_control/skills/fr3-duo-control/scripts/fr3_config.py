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

"""Minimal persistent configuration schema and PREEMPT_RT helpers for FR3 Duo.

Imports only Python stdlib (zero `fr3_*` or `robotiq_*` imports). Presence of
`table` serves as geometric confirmation; live hardware actuation requires
`validate_robot_config_complete(cfg)` to return an empty list.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
import dataclasses
import json
import math
import os
import pathlib
import types
from typing import Any, Literal
import warnings

DEFAULT_CONFIG_PATH = "config/robot_config.json"
CONFIG_PATH_ENV_VAR = "FR3_DUO_CONFIG"
DEFAULT_TABLE_Z_M = 0.0
DEFAULT_TABLE_X_FRONT_M = 0.33437
DEFAULT_TABLE_WIDTH_M = 1.22
DEFAULT_TABLE_DEPTH_M = 0.74
TABLE_THICKNESS_M = 0.04
MIN_INTER_ARM_CLEARANCE_M = 0.030

ArmSide = Literal["left", "right"]
ARM_SIDES: tuple[ArmSide, ArmSide] = ("left", "right")

CANONICAL_CAMERAS: tuple[str, ...] = (
    "head_camera_left",
    "head_camera_right",
    "wrist_camera_left",
    "wrist_camera_right",
)

DEFAULT_CAMERA_PARENT_FRAMES: Mapping[str, str] = types.MappingProxyType({
    "head_camera_left": "head_link",
    "head_camera_right": "head_link",
    "wrist_camera_left": "left/fr3_link7",
    "wrist_camera_right": "right/fr3_link7",
})

DEFAULT_REST_POSE_RAD: Mapping[ArmSide, tuple[float, ...]] = (
    types.MappingProxyType({
        "left": (0.90, -0.30, -0.4330, -2.1180, 0.8727, 1.9509, -0.7647),
        "right": (-0.90, -0.30, 0.4330, -2.1180, -0.8727, 1.9509, 0.7647),
    })
)


def validate_arm_side(side: str) -> ArmSide:
  """Validates and returns `side` as an `ArmSide` (`'left'` or `'right'`)."""
  if side == "left":
    return "left"
  if side == "right":
    return "right"
  raise ValueError(f"Invalid arm side {side!r}; expected 'left' or 'right'")


def other_arm_side(side: str) -> ArmSide:
  """Returns the opposite `ArmSide` (`'right'` for `'left'`, vice versa)."""
  return "right" if validate_arm_side(side) == "left" else "left"


def _clean_floats(values: Any, count: int, name: str) -> list[float]:
  """Validates a fixed-length finite float sequence."""
  if (
      not isinstance(values, Sequence)
      or isinstance(values, (str, bytes))
      or len(values) != count
  ):
    raise ValueError(f"{name} must have {count} elements, got {values!r}")
  out = [float(v) for v in values]
  if not all(math.isfinite(v) for v in out):
    raise ValueError(f"{name} must be finite, got {values!r}")
  return out


@dataclasses.dataclass(frozen=True)
class TableBounds:
  """Axis-aligned tabletop box center and half-extents in Duo `base` frame."""

  center: tuple[float, float, float]
  half_extents: tuple[float, float, float]

  @property
  def min_xyz(self) -> tuple[float, float, float]:
    """Minimum corner `(x_min, y_min, z_min)` in meters."""
    return (
        round(self.center[0] - self.half_extents[0], 6),
        round(self.center[1] - self.half_extents[1], 6),
        round(self.center[2] - self.half_extents[2], 6),
    )

  @property
  def max_xyz(self) -> tuple[float, float, float]:
    """Maximum corner `(x_max, y_max, z_max)` in meters."""
    return (
        round(self.center[0] + self.half_extents[0], 6),
        round(self.center[1] + self.half_extents[1], 6),
        round(self.center[2] + self.half_extents[2], 6),
    )


@dataclasses.dataclass
class TableConfig:
  """Confirmed tabletop geometry directly in Duo `base` frame (meters)."""

  z_m: float = DEFAULT_TABLE_Z_M
  x_front_m: float = DEFAULT_TABLE_X_FRONT_M
  width_m: float = DEFAULT_TABLE_WIDTH_M
  depth_m: float = DEFAULT_TABLE_DEPTH_M

  @property
  def box_bounds(self) -> TableBounds:
    """Axis-aligned MuJoCo box bounds for this tabletop."""
    hx, hy, hz = 0.5 * self.depth_m, 0.5 * self.width_m, 0.5 * TABLE_THICKNESS_M
    return TableBounds(
        center=(round(self.x_front_m + hx, 6), 0.0, round(self.z_m - hz, 6)),
        half_extents=(round(hx, 6), round(hy, 6), round(hz, 6)),
    )


@dataclasses.dataclass
class ArmConfig:
  """Persistent configuration for one 7-DOF FR3 arm and Robotiq gripper."""

  ip: str = ""
  gripper_port: str = ""
  gripper_ratios: tuple[float, float] | None = None

  def __post_init__(self) -> None:
    self.ip = str(self.ip or "").strip()
    self.gripper_port = str(self.gripper_port or "").strip()
    if self.gripper_ratios is not None:
      open_v, closed_v = _clean_floats(self.gripper_ratios, 2, "gripper_ratios")
      if not (0.0 <= open_v <= 1.0 and 0.0 <= closed_v <= 1.0):
        raise ValueError(
            f"gripper_ratios must be in [0, 1], got ({open_v}, {closed_v})"
        )
      if closed_v <= open_v:
        raise ValueError(
            f"gripper_ratios closed ({closed_v}) must exceed open ({open_v})"
        )
      self.gripper_ratios = (round(open_v, 6), round(closed_v, 6))

  @property
  def gripper_open_ratio(self) -> float | None:
    """Calibrated open-stop ratio, or `None` when uncalibrated."""
    return None if self.gripper_ratios is None else self.gripper_ratios[0]

  @property
  def gripper_closed_ratio(self) -> float | None:
    """Calibrated empty-closed ratio, or `None` when uncalibrated."""
    return None if self.gripper_ratios is None else self.gripper_ratios[1]


@dataclasses.dataclass
class ArmsConfig:
  """Pair of left and right FR3 arm configurations."""

  left: ArmConfig = dataclasses.field(
      default_factory=lambda: ArmConfig(ip="172.16.0.2")
  )
  right: ArmConfig = dataclasses.field(
      default_factory=lambda: ArmConfig(ip="172.16.1.2")
  )

  def arm(self, side: ArmSide) -> ArmConfig:
    """Returns `ArmConfig` for `'left'` or `'right'`."""
    return self.left if validate_arm_side(side) == "left" else self.right


@dataclasses.dataclass
class CameraExtrinsics:
  """Calibrated pose and optional intrinsics for one canonical camera."""

  pos_m: tuple[float, float, float]
  quat_wxyz: tuple[float, float, float, float]
  serial: str = ""
  intrinsics_px: tuple[float, float, float, float] | None = None
  width: int | None = None
  height: int | None = None

  def __post_init__(self) -> None:
    p = [round(v, 7) for v in _clean_floats(self.pos_m, 3, "pos_m")]
    q = _clean_floats(self.quat_wxyz, 4, "quat_wxyz")
    norm = math.sqrt(sum(v * v for v in q))
    if norm <= 1e-9:
      raise ValueError(f"quat_wxyz must have non-zero norm, got {q!r}")
    sign = -1.0 if q[0] < 0.0 else 1.0
    self.pos_m = (p[0], p[1], p[2])
    self.quat_wxyz = (
        round(sign * q[0] / norm, 8),
        round(sign * q[1] / norm, 8),
        round(sign * q[2] / norm, 8),
        round(sign * q[3] / norm, 8),
    )
    self.serial = str(self.serial or "").strip()
    if self.intrinsics_px is not None:
      intr = [
          round(v, 5)
          for v in _clean_floats(self.intrinsics_px, 4, "intrinsics_px")
      ]
      if intr[0] <= 0.0 or intr[1] <= 0.0:
        raise ValueError(f"intrinsics_px focal lengths must be > 0: {intr}")
      self.intrinsics_px = (intr[0], intr[1], intr[2], intr[3])
    for attr in ("width", "height"):
      val = getattr(self, attr)
      if val is not None:
        if int(val) <= 0:
          raise ValueError(f"{attr} must be > 0, got {val!r}")
        setattr(self, attr, int(val))

  def to_dict(self) -> dict[str, Any]:
    """Serializes extrinsics, omitting unset optional fields."""
    out: dict[str, Any] = {
        "pos_m": list(self.pos_m),
        "quat_wxyz": list(self.quat_wxyz),
    }
    if self.serial:
      out["serial"] = self.serial
    if self.intrinsics_px is not None:
      out["intrinsics_px"] = list(self.intrinsics_px)
    if self.width is not None:
      out["width"] = self.width
    if self.height is not None:
      out["height"] = self.height
    return out


@dataclasses.dataclass
class CamerasConfig:
  """Persistent camera serial bindings, ZED conf override, and extrinsics."""

  wrist_left_serial: str = ""
  wrist_right_serial: str = ""
  head_serial: str = ""
  zed_conf_path: str = ""
  extrinsics: dict[str, CameraExtrinsics] = dataclasses.field(
      default_factory=dict
  )


@dataclasses.dataclass
class RobotConfig:
  """Minimal persistent configuration for a Franka Research 3 Duo cell."""

  arms: ArmsConfig = dataclasses.field(default_factory=ArmsConfig)
  cameras: CamerasConfig = dataclasses.field(default_factory=CamerasConfig)
  table: TableConfig | None = None
  min_inter_arm_clearance_m: float = MIN_INTER_ARM_CLEARANCE_M
  max_joint_speed_deg_s: float | None = None

  @property
  def z_table_m(self) -> float:
    """Tabletop Z in Duo `base` frame (`DEFAULT_TABLE_Z_M` when unset)."""
    return DEFAULT_TABLE_Z_M if self.table is None else float(self.table.z_m)

  @property
  def table_box_bounds(self) -> TableBounds:
    """Axis-aligned tabletop box bounds (ALOHA default when `table` is None)."""
    return (TableConfig() if self.table is None else self.table).box_bounds

  @classmethod
  def from_dict(cls, data: Mapping[str, Any]) -> RobotConfig:
    """Parses `RobotConfig` from a JSON mapping."""
    arms = ArmsConfig()
    raw_arms = data.get("arms")
    if isinstance(raw_arms, Mapping):
      for side, default_ip in (("left", "172.16.0.2"), ("right", "172.16.1.2")):
        raw_arm = raw_arms.get(side)
        if isinstance(raw_arm, Mapping):
          ip_val = raw_arm["ip"] if "ip" in raw_arm else default_ip
          setattr(
              arms,
              side,
              ArmConfig(
                  ip="" if ip_val is None else str(ip_val),
                  gripper_port=str(raw_arm.get("gripper_port") or ""),
                  gripper_ratios=raw_arm.get("gripper_ratios"),
              ),
          )
    cams = CamerasConfig()
    raw_cams = data.get("cameras")
    if isinstance(raw_cams, Mapping):
      cams = CamerasConfig(
          wrist_left_serial=str(
              raw_cams.get("wrist_left_serial") or ""
          ).strip(),
          wrist_right_serial=str(
              raw_cams.get("wrist_right_serial") or ""
          ).strip(),
          head_serial=str(raw_cams.get("head_serial") or "").strip(),
          zed_conf_path=str(raw_cams.get("zed_conf_path") or "").strip(),
      )
      raw_ext = raw_cams.get("extrinsics")
      if isinstance(raw_ext, Mapping):
        for cam in CANONICAL_CAMERAS:
          e = raw_ext.get(cam)
          if isinstance(e, Mapping):
            cams.extrinsics[cam] = CameraExtrinsics(
                pos_m=e["pos_m"],
                quat_wxyz=e["quat_wxyz"],
                serial=str(e.get("serial") or ""),
                intrinsics_px=e.get("intrinsics_px"),
                width=e.get("width"),
                height=e.get("height"),
            )
    raw_tbl = data.get("table")
    table = None
    if isinstance(raw_tbl, Mapping):
      table = TableConfig(
          z_m=float(raw_tbl.get("z_m", DEFAULT_TABLE_Z_M)),
          x_front_m=float(raw_tbl.get("x_front_m", DEFAULT_TABLE_X_FRONT_M)),
          width_m=float(raw_tbl.get("width_m", DEFAULT_TABLE_WIDTH_M)),
          depth_m=float(raw_tbl.get("depth_m", DEFAULT_TABLE_DEPTH_M)),
      )
    clearance = max(
        0.0,
        float(data.get("min_inter_arm_clearance_m", MIN_INTER_ARM_CLEARANCE_M)),
    )
    raw_speed = data.get("max_joint_speed_deg_s")
    return cls(
        arms=arms,
        cameras=cams,
        table=table,
        min_inter_arm_clearance_m=clearance,
        max_joint_speed_deg_s=None if raw_speed is None else float(raw_speed),
    )

  def to_dict(self) -> dict[str, Any]:
    """Serializes to a clean minimal JSON dictionary."""
    arms_out = {}
    for side in ARM_SIDES:
      arm = self.arms.arm(side)
      entry: dict[str, Any] = {"ip": arm.ip, "gripper_port": arm.gripper_port}
      if arm.gripper_ratios is not None:
        entry["gripper_ratios"] = list(arm.gripper_ratios)
      arms_out[side] = entry
    cams_out: dict[str, Any] = {
        "wrist_left_serial": self.cameras.wrist_left_serial,
        "wrist_right_serial": self.cameras.wrist_right_serial,
        "head_serial": self.cameras.head_serial,
    }
    if self.cameras.zed_conf_path:
      cams_out["zed_conf_path"] = self.cameras.zed_conf_path
    if self.cameras.extrinsics:
      cams_out["extrinsics"] = {
          cam: ext.to_dict() for cam, ext in self.cameras.extrinsics.items()
      }
    out: dict[str, Any] = {"arms": arms_out, "cameras": cams_out}
    if self.table is not None:
      out["table"] = dataclasses.asdict(self.table)
    if abs(self.min_inter_arm_clearance_m - MIN_INTER_ARM_CLEARANCE_M) > 1e-9:
      out["min_inter_arm_clearance_m"] = float(self.min_inter_arm_clearance_m)
    if self.max_joint_speed_deg_s is not None:
      out["max_joint_speed_deg_s"] = float(self.max_joint_speed_deg_s)
    return out


@dataclasses.dataclass(frozen=True)
class RealtimeProfile:
  """Resolved `pylibfranka` realtime mode and safe motion caps."""

  mode: str
  is_preempt_rt: bool
  realtime_config: str
  max_joint_speed_deg_s: float
  max_joint_acc_rad_s2: float


def default_sim_config() -> RobotConfig:
  """Returns an in-memory `RobotConfig` with ALOHA tabletop defaults for sim."""
  return RobotConfig(table=TableConfig())


def validate_robot_config_complete(cfg: RobotConfig) -> list[str]:
  """Returns missing or invalid config fields required for live actuation."""
  missing: list[str] = []
  for side in ARM_SIDES:
    arm_cfg = cfg.arms.arm(side)
    if not arm_cfg.ip:
      missing.append(f"arms.{side}.ip")
    if not arm_cfg.gripper_port:
      missing.append(f"arms.{side}.gripper_port")
  if not cfg.cameras.wrist_left_serial:
    missing.append("cameras.wrist_left_serial")
  if not cfg.cameras.wrist_right_serial:
    missing.append("cameras.wrist_right_serial")
  if cfg.table is None:
    missing.append("table")
  else:
    for name, val, pos in (
        ("z_m", cfg.table.z_m, False),
        ("x_front_m", cfg.table.x_front_m, False),
        ("width_m", cfg.table.width_m, True),
        ("depth_m", cfg.table.depth_m, True),
    ):
      if not math.isfinite(val) or (pos and val <= 0.0):
        missing.append(f"table.{name}")
  return missing


def check_calibrated_camera_serials(
    cfg: RobotConfig, *, warn: bool = False
) -> list[str]:
  """Checks persisted extrinsic serials against bound camera serials."""
  active = {
      "head_camera_left": cfg.cameras.head_serial,
      "head_camera_right": cfg.cameras.head_serial,
      "wrist_camera_left": cfg.cameras.wrist_left_serial,
      "wrist_camera_right": cfg.cameras.wrist_right_serial,
  }
  mismatches: list[str] = []
  for cam_name, ext in sorted(cfg.cameras.extrinsics.items()):
    active_ser = active.get(cam_name, "").strip()
    if ext.serial and active_ser and ext.serial != active_ser:
      msg = (
          f"Camera {cam_name!r} calibration serial {ext.serial!r} does not "
          f"match configured serial {active_ser!r}; rerun calibrate-cameras."
      )
      mismatches.append(msg)
      if warn:
        warnings.warn(msg, UserWarning, stacklevel=2)
  return mismatches


def default_config_path() -> pathlib.Path:
  """Returns `FR3_DUO_CONFIG` when non-empty, else `DEFAULT_CONFIG_PATH`."""
  env_path = os.environ.get(CONFIG_PATH_ENV_VAR, "").strip()
  return (
      pathlib.Path(env_path) if env_path else pathlib.Path(DEFAULT_CONFIG_PATH)
  )


def load_robot_config(path: str | pathlib.Path | None = None) -> RobotConfig:
  """Loads `RobotConfig` from JSON, or returns an unconfirmed default config."""
  if path is None:
    env_set = bool(os.environ.get(CONFIG_PATH_ENV_VAR, "").strip())
    target = default_config_path()
  else:
    env_set = False
    target = pathlib.Path(path)
  if not target.is_file():
    if (path is None and not env_set) or (
        path is not None
        and target.parts[-2:] == ("config", "robot_config.json")
    ):
      return RobotConfig()
    raise FileNotFoundError(f"Robot config file not found: {target}")
  loaded = json.loads(target.read_text(encoding="utf-8"))
  if not isinstance(loaded, dict):
    raise ValueError(f"Expected JSON object in {target}, got {type(loaded)!r}")
  return RobotConfig.from_dict(loaded)


def save_robot_config(config: RobotConfig, path: str | pathlib.Path) -> None:
  """Writes `config` as formatted minimal JSON."""
  target = pathlib.Path(path)
  target.parent.mkdir(parents=True, exist_ok=True)
  target.write_text(
      json.dumps(config.to_dict(), indent=2) + "\n", encoding="utf-8"
  )


def detect_preempt_rt() -> bool:
  """Returns True when running on a Linux `PREEMPT_RT` real-time kernel."""
  try:
    rt_sysfs = pathlib.Path("/sys/kernel/realtime")
    if (
        rt_sysfs.is_file()
        and rt_sysfs.read_text(encoding="utf-8").strip() == "1"
    ):
      return True
  except OSError:
    pass  # Non-Linux or restricted sysfs falls back to uname check.
  try:
    uname_ver = os.uname().version.upper()
    return "PREEMPT_RT" in uname_ver or "PREEMPT RT" in uname_ver
  except AttributeError:
    return False


def resolve_realtime_config(
    mode: str = "auto", *, is_preempt_rt: bool | None = None
) -> RealtimeProfile:
  """Resolves `pylibfranka` `RealtimeConfig` and safe joint speed/accel caps."""
  normalized = mode.strip().lower()
  if normalized not in ("auto", "enforce", "ignore"):
    raise ValueError(
        f"Invalid realtime mode={mode!r}; expected 'auto', 'enforce', 'ignore'"
    )
  rt_active = (
      detect_preempt_rt() if is_preempt_rt is None else bool(is_preempt_rt)
  )
  if normalized == "enforce" and not rt_active:
    raise RuntimeError(
        'PREEMPT_RT kernel required for `realtime_mode="enforce"`; boot a '
        'PREEMPT_RT kernel or use `realtime_mode="auto"`.'
    )
  if normalized == "enforce":
    rt_cfg, max_speed, max_acc = "kEnforce", 45.0, 5.0
  elif normalized == "auto" and rt_active:
    rt_cfg, max_speed, max_acc = "kEnforce", 30.0, 3.5
  else:
    rt_cfg, max_speed, max_acc = "kIgnore", 15.0, 2.0
  return RealtimeProfile(
      mode=normalized,
      is_preempt_rt=rt_active,
      realtime_config=rt_cfg,
      max_joint_speed_deg_s=max_speed,
      max_joint_acc_rad_s2=max_acc,
  )
