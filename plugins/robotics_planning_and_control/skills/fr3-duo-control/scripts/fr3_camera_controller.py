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

"""ZED Mini V4L2 and RealSense D405 camera controller for FR3 Duo."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
import configparser
import contextlib
import copy
import dataclasses
import importlib
import os
from pathlib import Path
import time
from typing import Any
import urllib.error
import urllib.request
import warnings

import numpy as np

try:
  cv2: Any = importlib.import_module("cv2")
except ImportError:
  cv2 = None

CANONICAL_CAMERAS = (
    "head_camera_left",
    "head_camera_right",
    "wrist_camera_left",
    "wrist_camera_right",
)
ZED_VENDOR_ID = "2b03"
INTEL_VENDOR_ID = "8086"

_CV_DIAG = np.diag([1.0, -1.0, -1.0])
_ZED_CALIB_URL = "https://calib.stereolabs.com/?SN={digits}"
_MAX_ZED_CONF_BYTES = 262_144
_INVALID_SERIALS = frozenset({"", "unknown", "none", "null", "0", "ov580"})


@dataclasses.dataclass
class CameraFrame:
  """Single RGB (and optional metric depth) frame with monotonic timestamp."""

  name: str
  rgb: np.ndarray
  timestamp_s: float
  width: int
  height: int
  backend: str
  depth_m: np.ndarray | None = None

  def age_s(self, now_s: float | None = None) -> float:
    """Returns frame age in seconds relative to `now_s` or monotonic time."""
    return float(
        (time.monotonic() if now_s is None else float(now_s))
        - float(self.timestamp_s)
    )

  @property
  def brightness_mean(self) -> float:
    return float(np.mean(self.rgb)) if self.rgb.size else 0.0

  @property
  def pixel_std(self) -> float:
    return float(np.std(self.rgb)) if self.rgb.size else 0.0


@dataclasses.dataclass
class CameraStreamSpec:
  """Configuration for one logical or stereo camera stream."""

  role: str
  serial: str = ""
  device_path: str = ""
  width: int = 1280
  height: int = 720
  fps: int = 30
  zed_conf_path: str = ""


@dataclasses.dataclass
class CameraCalibration:  # pylint: disable=invalid-name
  """Canonical OpenCV intrinsics, extrinsics, and hardware calibration data."""

  width: int
  height: int
  K: np.ndarray
  T_base_cam: np.ndarray = dataclasses.field(
      default_factory=lambda: np.eye(4, dtype=np.float64)
  )
  T_ee_cam: np.ndarray | None = None
  P: np.ndarray | None = None
  R_rect: np.ndarray | None = None
  baseline_m: float | None = None
  rectified: bool = False
  conf_path: str | None = None
  factory_calibrated: bool = False
  calibration_source: str | None = None
  extrinsics_calibrated: bool = False

  @property
  def intrinsics_tuple(self) -> tuple[float, float, float, float]:
    return (
        float(self.K[0, 0]), float(self.K[1, 1]),
        float(self.K[0, 2]), float(self.K[1, 2]),
    )

  @property
  def mp_intrinsics(self) -> dict[str, list[float]]:
    return {
        "focal_px": [float(self.K[0, 0]), float(self.K[1, 1])],
        "principal_point_px": [float(self.K[0, 2]), float(self.K[1, 2])],
    }

  @property
  def mj_pose(self) -> dict[str, np.ndarray]:
    return {
        "pos": self.T_base_cam[:3, 3].copy(),
        "rot": (self.T_base_cam[:3, :3] @ _CV_DIAG).copy(),
    }


@dataclasses.dataclass
class DiscoveredCamera:
  """Discovered hardware camera record (ZED Mini or RealSense D405)."""

  family: str
  name: str
  serial: str = ""
  device_path: str = ""
  is_usb3: bool = False


@dataclasses.dataclass
class CameraFreshnessEntry:
  """Freshness and pixel-statistics summary for one camera stream."""

  ok: bool
  max_age_s: float
  timestamps_advancing: bool
  pixels_changing: bool
  brightness_mean: float
  pixel_std: float
  width: int
  height: int
  backend: str


@dataclasses.dataclass
class CameraFreshnessReport:
  """Aggregate camera freshness report across all configured streams."""

  ok: bool
  cameras: dict[str, CameraFreshnessEntry] = dataclasses.field(
      default_factory=dict
  )
  errors: list[str] = dataclasses.field(default_factory=list)


def _sysfs(path: Path) -> str:
  try:
    return path.read_text(encoding="utf-8", errors="ignore").strip()
  except OSError:
    return ""


def _valid_serial(raw: str) -> str:
  clean = str(raw).strip()
  return "" if ":" in clean or clean.lower() in _INVALID_SERIALS else clean


def _require_cv2() -> Any:
  """Returns imported `cv2` or raises `ImportError` if OpenCV is absent."""
  if cv2 is None:
    raise ImportError(
        "opencv-python (cv2) is required for this camera operation."
    )
  return cv2


def _import_realsense(*, required: bool = False) -> Any:
  """Lazily imports `pyrealsense2`."""
  try:
    return importlib.import_module("pyrealsense2")
  except ImportError as exc:
    if required:
      raise RuntimeError(
          "pyrealsense2 is required for RealSense D405 wrist cameras."
      ) from exc
    return None


def discover_zed_cameras(
    *,
    sys_v4l: Path = Path("/sys/class/video4linux"),
    sys_usb: Path = Path("/sys/bus/usb/devices"),
    dev_root: Path = Path("/dev"),
) -> list[DiscoveredCamera]:
  """Discovers ZED Mini V4L2 nodes and companion `2b03` HID USB serials."""
  hid_serial, usb3 = "", False
  if sys_usb.is_dir():
    for usb in sorted(sys_usb.iterdir(), key=lambda p: p.name):
      if _sysfs(usb / "idVendor").lower() == ZED_VENDOR_ID:
        hid_serial = hid_serial or _valid_serial(_sysfs(usb / "serial"))
        spd = _sysfs(usb / "speed")
        usb3 = usb3 or (
            spd.replace(".", "", 1).isdigit() and float(spd) >= 5000.0
        )
  if not sys_v4l.is_dir():
    return []
  found: list[DiscoveredCamera] = []
  for vdir in sorted(sys_v4l.iterdir(), key=lambda p: p.name):
    if _sysfs(vdir / "index") not in ("", "0"):
      continue
    name = _sysfs(vdir / "name") or vdir.name
    dev = (vdir / "device").resolve()
    vid = (_sysfs(dev / "idVendor") or _sysfs(dev.parent / "idVendor")).lower()
    if vid != ZED_VENDOR_ID and not (not vid and "zed" in name.lower()):
      continue
    ser = _valid_serial(_sysfs(dev / "serial") or _sysfs(dev.parent / "serial"))
    found.append(
        DiscoveredCamera(
            "zed", name, ser or hid_serial, str(dev_root / vdir.name), usb3
        )
    )
  return found


def discover_realsense_devices() -> list[DiscoveredCamera]:
  """Enumerates connected RealSense D405 cameras via `pyrealsense2`."""
  rs = _import_realsense()
  if rs is None:
    return []
  try:
    devices = list(rs.context().query_devices())
  except (RuntimeError, OSError, AttributeError):
    return []
  ci = getattr(rs, "camera_info", None)
  out: list[DiscoveredCamera] = []
  for dev in devices:
    vals: dict[str, str] = {}
    for attr in ("name", "serial_number", "usb_type_descriptor"):
      key = getattr(ci, attr, attr)
      with contextlib.suppress(RuntimeError, ValueError, KeyError, TypeError):
        if not hasattr(dev, "supports") or dev.supports(key):
          vals[attr] = str(dev.get_info(key) or "").strip()
    out.append(
        DiscoveredCamera(
            "realsense",
            vals.get("name") or "Intel RealSense",
            _valid_serial(vals.get("serial_number", "")),
            is_usb3=vals.get("usb_type_descriptor", "").startswith("3"),
        )
    )
  return out


def discover_cameras() -> list[DiscoveredCamera]:
  """Discovers connected ZED Mini and RealSense D405 cameras."""
  return discover_zed_cameras() + discover_realsense_devices()


def _parse_zed_ini(
    parser: configparser.ConfigParser, label: str
) -> tuple[
    np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray
]:
  """Extracts HD720 `(K_l, d_l, K_r, d_r, R, T)` from a parsed ZED INI."""
  tag = next(
      (
          t for t in ("HD720", "HD")
          if f"LEFT_CAM_{t}" in parser and f"RIGHT_CAM_{t}" in parser
      ),
      None,
  )
  if tag is None:
    raise ValueError(f"Missing LEFT/RIGHT_CAM_HD720 (or HD) in {label}")
  eyes = []
  for sec_name in (f"LEFT_CAM_{tag}", f"RIGHT_CAM_{tag}"):
    s = parser[sec_name]
    fx, fy, cx, cy = (float(s.get(k, 0.0)) for k in ("fx", "fy", "cx", "cy"))
    if fx <= 0.0 or fy <= 0.0:
      raise ValueError(f"Non-positive focal length in [{sec_name}]")
    eyes.append((
        np.array([[fx, 0.0, cx], [0.0, fy, cy], [0.0, 0.0, 1.0]]),
        np.array(
            [float(s.get(c, 0.0)) for c in ("k1", "k2", "p1", "p2", "k3")]
        ),
    ))
  st = parser["STEREO"] if "STEREO" in parser else {}
  tags = (tag.lower(), "hd" if tag == "HD720" else "hd720")
  rvec = np.array([
      next((float(st[f"{p}_{s}"]) for s in tags if f"{p}_{s}" in st), 0.0)
      for p in ("rx", "cv", "rz")
  ])
  r_mat, _ = _require_cv2().Rodrigues(rvec)
  t_vec = np.array([
      [-float(st.get("baseline", 63.0))],
      [float(st.get("ty", 0.0))],
      [float(st.get("tz", 0.0))],
  ]) / 1000.0
  return eyes[0][0], eyes[0][1], eyes[1][0], eyes[1][1], r_mat, t_vec


def parse_zed_conf(
    conf_path: str | Path,
) -> tuple[
    np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray
]:
  """Parses ZED HD720 `.conf` INI into `(K_l, d_l, K_r, d_r, R, T)`."""
  path = Path(conf_path)
  if not path.is_file():
    raise FileNotFoundError(f"ZED calibration file not found: {path}")
  parser = configparser.ConfigParser(strict=False)
  parser.read(path, encoding="utf-8")
  return _parse_zed_ini(parser, str(path))


def resolve_zed_conf_path(
    serial: str = "",
    zed_conf_path: str | Path | None = None,
    *,
    search_dirs: Sequence[str | Path] | None = None,
    auto_download: bool = True,
    cache_dir: str | Path | None = None,
) -> Path | None:
  """Locates or auto-downloads Stereolabs `SN<digits>.conf` calibration."""
  dirs: list[Path] = []
  if zed_conf_path:
    p = Path(zed_conf_path)
    if p.is_file():
      return p
    if p.is_dir():
      dirs.append(p)
  if search_dirs:
    dirs.extend(Path(d) for d in search_dirs if str(d).strip())
  cache = (
      Path(cache_dir)
      if cache_dir is not None
      else Path.home() / ".cache" / "zed" / "settings"
  )
  dirs.extend([cache, Path("/usr/local/zed/settings")])

  clean = str(serial).strip()
  if clean.lower().startswith("sn") and len(clean) > 2:
    clean = clean[2:].lstrip("-_:").strip()
  digits = (
      "".join(c for c in clean if c.isascii() and c.isdigit())
      if _valid_serial(clean)
      else ""
  )
  target = f"sn{digits}.conf" if digits else ""
  for cand in dirs:
    if not cand.is_dir():
      continue
    try:
      files = [f for f in sorted(cand.iterdir()) if f.is_file()]
    except OSError:
      continue
    matches = [
        f for f in files
        if (
            f.name.lower() == target
            if target
            else f.name.lower().startswith("sn") and f.suffix.lower() == ".conf"
        )
    ]
    if target and matches:
      return matches[0]
    if not target and len(matches) == 1:
      return matches[0]

  if not (auto_download and digits):
    return None
  url = _ZED_CALIB_URL.format(digits=digits)
  try:
    with urllib.request.urlopen(url, timeout=5.0) as resp:
      raw = resp.read(_MAX_ZED_CONF_BYTES + 1)
    if len(raw) > _MAX_ZED_CONF_BYTES or not raw.strip():
      raise ValueError("Invalid ZED calibration payload size")
    text = raw.decode("utf-8", errors="replace")
    parser = configparser.ConfigParser(strict=False)
    parser.read_string(text)
    _parse_zed_ini(parser, url)
    cache.mkdir(parents=True, exist_ok=True)
    dest = cache / f"SN{digits}.conf"
    dest.write_text(text, encoding="utf-8")
    return dest
  except (OSError, urllib.error.URLError, ValueError, configparser.Error) as e:
    warnings.warn(
        f"Could not auto-download ZED SN{digits}.conf from {url}: {e}",
        RuntimeWarning, stacklevel=2,
    )
    return None


def split_zed_sbs_frame(
    frame: np.ndarray, *, is_bgr: bool = False
) -> tuple[np.ndarray, np.ndarray]:
  """Splits a ZED side-by-side stereo frame into `(left, right)` RGB."""
  arr = np.asarray(frame)
  if arr.ndim != 3 or arr.shape[2] != 3:
    raise ValueError(f"Expected (H, W, 3) stereo frame, got shape {arr.shape}")
  h, w, _ = arr.shape
  if h <= 0 or w < 2 or (w % 2) != 0:
    raise ValueError(f"Expected positive even stereo width, got {arr.shape}")
  if arr.dtype != np.uint8:
    arr = np.clip(arr, 0, 255).astype(np.uint8)
  arr = arr[:, :, ::-1] if is_bgr else arr
  mid = w // 2
  return np.ascontiguousarray(arr[:, :mid]), np.ascontiguousarray(arr[:, mid:])


class V4L2Camera:
  """OpenCV V4L2 (`cv2.CAP_V4L2`) capture handle for ZED Mini UVC stereo."""

  def __init__(
      self,
      spec: CameraStreamSpec,
      width: int,
      height: int,
      *,
      warmup_frames: int = 15,
      max_settle_frames: int = 45,
      stale_flush_s: float = 0.15,
  ) -> None:
    """Opens a V4L2 ZED Mini stream at `(width, height)` with AE warmup."""
    self.serial = spec.serial
    dev_path = (
        spec.device_path
        if spec.device_path and os.path.exists(spec.device_path)
        else ""
    )
    if not dev_path:
      zeds = [
          d for d in discover_zed_cameras()
          if not spec.serial or d.serial == spec.serial
      ]
      if not zeds:
        raise RuntimeError(
            f"No ZED V4L2 device found for {spec.role!r} ({spec.serial!r})"
        )
      dev_path, self.serial = zeds[0].device_path, self.serial or zeds[0].serial

    cv2_mod = _require_cv2()
    cap = cv2_mod.VideoCapture(os.path.realpath(dev_path), cv2_mod.CAP_V4L2)
    if not cap.isOpened():
      cap.release()
      raise RuntimeError(f"Failed to open V4L2 camera at {dev_path!r}")
    self._cv2 = cv2_mod
    self._cap: Any = cap
    for prop, val in (
        (cv2_mod.CAP_PROP_BUFFERSIZE, 1),
        (cv2_mod.CAP_PROP_FRAME_WIDTH, int(width)),
        (cv2_mod.CAP_PROP_FRAME_HEIGHT, int(height)),
        (cv2_mod.CAP_PROP_FPS, int(spec.fps)),
    ):
      self._cap.set(prop, val)
    self._stale_flush_s = max(0.0, float(stale_flush_s))
    self._last_read_ts, self.warmup_frames_discarded = 0.0, 0
    if warmup_frames > 0:
      self._warmup_auto_exposure(
          int(warmup_frames), max(int(warmup_frames), int(max_settle_frames))
      )

  def _warmup_auto_exposure(self, min_frames: int, max_frames: int) -> None:
    """Drains startup frames until OV580 auto-exposure settles."""
    prev_mean: float | None = None
    stable = 0
    for idx in range(max_frames):
      ok, bgr = self._cap.read()
      if not ok or bgr is None:
        break
      self.warmup_frames_discarded = idx + 1
      mean = float(np.mean(bgr[::8, ::8])) if bgr.size else 0.0
      if prev_mean is not None and mean < 220.0 and abs(mean - prev_mean) < 2.0:
        stable += 1
      else:
        stable = 0
      prev_mean = mean
      if idx + 1 >= min_frames and stable >= 2:
        break
    self._last_read_ts = time.monotonic()

  def capture_rgb(
      self, *, flush_stale: bool = True
  ) -> tuple[np.ndarray, float]:
    """Reads one fresh frame from V4L2 and returns `(rgb_uint8, ts)`."""
    if (
        flush_stale
        and self._stale_flush_s > 0.0
        and self._last_read_ts > 0.0
        and (time.monotonic() - self._last_read_ts) >= self._stale_flush_s
    ):
      for _ in range(2):
        if not self._cap.grab():
          break
    ok, bgr = self._cap.read()
    ts = time.monotonic()
    if not ok or bgr is None:
      raise RuntimeError("V4L2 frame read failed")
    self._last_read_ts = ts
    rgb = self._cv2.cvtColor(
        np.asarray(bgr, dtype=np.uint8), self._cv2.COLOR_BGR2RGB
    )
    return np.ascontiguousarray(rgb, dtype=np.uint8), ts

  def close(self) -> None:
    """Releases the underlying OpenCV `VideoCapture` handle."""
    if self._cap is not None:
      self._cap.release()
      self._cap = None


def _inverse_brown_conrady_maps(
    intr: Any, c: np.ndarray, width: int, height: int
) -> tuple[np.ndarray, np.ndarray]:
  """Computes `rsutil.h` inverse/modified Brown-Conrady `cv2.remap` grids."""
  fx, fy = float(intr.fx), float(intr.fy)
  cx, cy = float(intr.ppx), float(intr.ppy)
  x = (np.arange(width, dtype=np.float64)[None, :] - cx) / fx
  y = (np.arange(height, dtype=np.float64)[:, None] - cy) / fy
  r2 = x * x + y * y
  f = 1.0 + r2 * (c[0] + r2 * (c[1] + r2 * c[4]))
  xf, yf = x * f, y * f
  dx = xf + 2.0 * c[2] * xf * yf + c[3] * (r2 + 2.0 * xf * xf)
  dy = yf + 2.0 * c[3] * xf * yf + c[2] * (r2 + 2.0 * yf * yf)
  return (
      np.ascontiguousarray(dx * fx + cx, dtype=np.float32),
      np.ascontiguousarray(dy * fy + cy, dtype=np.float32),
  )


def _build_realsense_undistort_maps(
    intr: Any, k_mat: np.ndarray, width: int, height: int
) -> tuple[np.ndarray, np.ndarray] | None:
  """Builds `CV_16SC2` undistortion maps for RealSense D405 distortion."""
  raw = np.asarray(getattr(intr, "coeffs", ()), dtype=np.float64).ravel()
  c5 = np.zeros(5, dtype=np.float64)
  c5[: min(5, raw.size)] = raw[:5]
  model = getattr(intr, "model", None)
  name = str(getattr(model, "name", None) or model or "none").strip().lower()
  for prefix in ("rs2_distortion_", "rs.distortion.", "distortion."):
    name = name.removeprefix(prefix)
  if name == "none" or not np.any(np.abs(c5) > 1e-9):
    return None
  if name == "brown_conrady":
    cv2_mod = _require_cv2()
    return cv2_mod.initUndistortRectifyMap(
        k_mat, c5, np.eye(3), k_mat, (width, height), cv2_mod.CV_16SC2
    )
  if name in ("inverse_brown_conrady", "modified_brown_conrady"):
    cv2_mod = _require_cv2()
    mx, my = _inverse_brown_conrady_maps(intr, c5, width, height)
    return cv2_mod.convertMaps(mx, my, cv2_mod.CV_16SC2)
  raise ValueError(f"Unsupported RealSense distortion model: {name}")


class _RealSenseCameraStream:
  """`pyrealsense2` capture handle for RealSense D405 RGB + optional depth."""

  def __init__(
      self,
      spec: CameraStreamSpec,
      width: int,
      height: int,
      *,
      enable_depth: bool = False,
      warmup_frames: int = 5,
      stale_flush_s: float = 0.15,
  ) -> None:
    self._rs = _import_realsense(required=True)
    self.role, self.width, self.height = str(spec.role), int(width), int(height)
    self.fps, self.warmup_frames = int(spec.fps), max(0, int(warmup_frames))
    self._stale_flush_s = max(0.0, float(stale_flush_s))
    self._last_read_ts = 0.0
    self.serial = self._resolve_serial(spec)
    self.enable_depth, self._pipeline, self._align = False, None, None
    self._depth_scale = 0.0001
    self._undistort_maps: tuple[np.ndarray, np.ndarray] | None = None
    self.calibration: CameraCalibration
    self._start_pipeline(enable_depth=bool(enable_depth))

  def _resolve_serial(self, spec: CameraStreamSpec) -> str:
    """Returns explicit serial or discovers the unique connected RealSense."""
    if spec.serial.strip():
      return spec.serial.strip()
    found = discover_realsense_devices()
    if len(found) == 1 and found[0].serial:
      return found[0].serial
    if not found:
      raise RuntimeError(f"No RealSense devices discovered for {self.role!r}")
    raise RuntimeError(
        "RealSense serial is required when multiple devices are connected "
        f"(role={self.role!r}, discovered={[d.serial for d in found]!r})."
    )

  def _start_pipeline(self, *, enable_depth: bool) -> None:
    """Starts the `pyrealsense2` pipeline and extracts factory intrinsics."""
    rs = self._rs
    pipe, cfg = rs.pipeline(), rs.config()
    if self.serial:
      cfg.enable_device(self.serial)
    cfg.enable_stream(
        rs.stream.color, self.width, self.height, rs.format.rgb8, self.fps
    )
    if enable_depth:
      cfg.enable_stream(
          rs.stream.depth, self.width, self.height, rs.format.z16, self.fps
      )
    profile = pipe.start(cfg)
    try:
      intr = (
          profile.get_stream(rs.stream.color)
          .as_video_stream_profile()
          .get_intrinsics()
      )
      w = int(getattr(intr, "width", self.width) or self.width)
      h = int(getattr(intr, "height", self.height) or self.height)
      k_mat = np.array([
          [float(intr.fx), 0.0, float(intr.ppx)],
          [0.0, float(intr.fy), float(intr.ppy)],
          [0.0, 0.0, 1.0],
      ])
      self._undistort_maps = _build_realsense_undistort_maps(intr, k_mat, w, h)
      self.calibration = CameraCalibration(
          w, h, k_mat, factory_calibrated=True, calibration_source="realsense2"
      )
      if enable_depth:
        self._depth_scale = float(
            profile.get_device().first_depth_sensor().get_depth_scale()
        )
        self._align = rs.align(rs.stream.color)
      else:
        self._align = None
      for _ in range(self.warmup_frames):
        pipe.wait_for_frames()
      self._last_read_ts = time.monotonic()
    except Exception:
      with contextlib.suppress(Exception):
        pipe.stop()
      raise
    self._pipeline, self.enable_depth = pipe, bool(enable_depth)

  def set_depth_enabled(self, enabled: bool) -> None:
    """Reconfigures the RealSense pipeline when depth state changes."""
    target = bool(enabled)
    if target != self.enable_depth or self._pipeline is None:
      self.close()
      self._start_pipeline(enable_depth=target)

  def capture(self, *, flush_stale: bool = True) -> CameraFrame:
    """Waits for a RealSense frameset and returns RGB (+ aligned `depth_m`)."""
    if self._pipeline is None:
      raise RuntimeError(f"RealSense stream {self.role!r} is closed")
    if (
        flush_stale
        and self._stale_flush_s > 0.0
        and self._last_read_ts > 0.0
        and (time.monotonic() - self._last_read_ts) >= self._stale_flush_s
    ):
      poll_fn = getattr(self._pipeline, "poll_for_frames", None)
      if callable(poll_fn):
        for _ in range(8):
          if not poll_fn():
            break
      else:
        self._pipeline.wait_for_frames()
    try:
      fs = self._pipeline.wait_for_frames()
    except RuntimeError as exc:
      msg = str(exc).lower()
      if "didn't arrive" not in msg and "timeout" not in msg:
        raise
      warnings.warn(
          f"RealSense {self.role} ({self.serial}) frame timeout ({exc}); "
          "restarting pipeline once.",
          RuntimeWarning,
          stacklevel=2,
      )
      enable_depth = self.enable_depth
      self.close()
      self._start_pipeline(enable_depth=enable_depth)
      assert self._pipeline is not None
      fs = self._pipeline.wait_for_frames()
    if self.enable_depth and self._align is not None:
      fs = self._align.process(fs)
    color_f = fs.get_color_frame()
    ts = time.monotonic()
    self._last_read_ts = ts
    if not color_f:
      raise RuntimeError(f"RealSense color frame missing for {self.role!r}")
    rgb = np.array(np.asanyarray(color_f.get_data()), dtype=np.uint8, copy=True)
    if self._undistort_maps is not None:
      cv2_mod = _require_cv2()
      rgb = np.ascontiguousarray(
          cv2_mod.remap(rgb, *self._undistort_maps, cv2_mod.INTER_LINEAR),
          dtype=np.uint8,
      )
    depth_m: np.ndarray | None = None
    if self.enable_depth:
      depth_f = fs.get_depth_frame()
      if not depth_f:
        raise RuntimeError(f"RealSense depth frame missing for {self.role!r}")
      s = np.asanyarray(depth_f.get_data(), dtype=np.float32) * np.float32(
          self._depth_scale
      )
      depth_m = np.ascontiguousarray(
          np.where(np.isfinite(s) & (s > 0.0), s, 0.0), dtype=np.float32
      )
      if self._undistort_maps is not None:
        cv2_mod = _require_cv2()
        depth_m = np.ascontiguousarray(
            cv2_mod.remap(
                depth_m,
                *self._undistort_maps,
                cv2_mod.INTER_NEAREST,
                borderMode=cv2_mod.BORDER_CONSTANT,
                borderValue=0.0,
            ),
            dtype=np.float32,
        )
    return CameraFrame(
        self.role, rgb, ts, int(rgb.shape[1]), int(rgb.shape[0]),
        "realsense2", depth_m=depth_m,
    )

  @property
  def is_streaming(self) -> bool:
    return self._pipeline is not None

  def close(self) -> None:
    """Stops the `pyrealsense2` pipeline if active."""
    if self._pipeline is not None:
      with contextlib.suppress(RuntimeError):
        self._pipeline.stop()
      self._pipeline = None
    self._align = None


def build_sim_camera_frames(
    rendered: Mapping[str, np.ndarray],
    timestamp_s: float,
    depths: Mapping[str, np.ndarray] | None = None,
) -> dict[str, CameraFrame]:
  """Wraps rendered MuJoCo RGB (and optional metric depth) into frames."""
  out: dict[str, CameraFrame] = {}
  for cam in CANONICAL_CAMERAS:
    rgb = np.ascontiguousarray(rendered[cam], dtype=np.uint8)
    raw_d = depths.get(cam) if depths is not None else None
    depth = None if raw_d is None else np.ascontiguousarray(raw_d, np.float32)
    out[cam] = CameraFrame(
        cam, rgb, float(timestamp_s), int(rgb.shape[1]), int(rgb.shape[0]),
        "mujoco_sim", depth_m=depth,
    )
  return out


def scale_camera_calibration(
    cam_cal: CameraCalibration, width: int, height: int
) -> None:
  """Scales OpenCV intrinsics in `cam_cal` in-place to `(width, height)`."""
  cw, ch = int(cam_cal.width), int(cam_cal.height)
  if min(width, height, cw, ch) <= 0 or (width, height) == (cw, ch):
    return
  k = np.array(cam_cal.K, dtype=np.float64, copy=True)
  k[0, [0, 2]] *= float(width) / float(cw)
  k[1, [1, 2]] *= float(height) / float(ch)
  cam_cal.width, cam_cal.height, cam_cal.K = int(width), int(height), k


def apply_rectified_camera_calibration(
    calibration: Mapping[str, CameraCalibration],
    rectified_calibration: Mapping[str, CameraCalibration] | None,
) -> Mapping[str, CameraCalibration]:
  """Overrides `calibration` in-place with ZED rectified & D405 intrinsics."""
  if not rectified_calibration:
    return calibration
  extras = (
      "P", "R_rect", "baseline_m", "rectified", "conf_path",
      "factory_calibrated", "calibration_source",
  )
  for cam_name, entry in rectified_calibration.items():
    target = calibration.get(cam_name)
    if target is None:
      continue
    was_rect = bool(target.rectified)
    target.width = int(entry.width)
    target.height = int(entry.height)
    target.K = np.asarray(entry.K, dtype=np.float64).copy()
    for key in extras:
      val = getattr(entry, key)
      if val is None or (isinstance(val, bool) and not val):
        continue
      if isinstance(val, np.ndarray):
        val = np.asarray(val, dtype=np.float64).copy()
      setattr(target, key, val)
    if not was_rect and target.R_rect is not None:
      r_rect = np.asarray(target.R_rect, dtype=np.float64)
      if r_rect.shape == (3, 3):
        t_bc = np.asarray(target.T_base_cam, dtype=np.float64).copy()
        t_bc[:3, :3] = t_bc[:3, :3] @ r_rect.T
        target.T_base_cam = t_bc
        if target.T_ee_cam is not None and target.T_ee_cam.shape == (4, 4):
          t_ec = np.asarray(target.T_ee_cam, dtype=np.float64).copy()
          t_ec[:3, :3] = t_ec[:3, :3] @ r_rect.T
          target.T_ee_cam = t_ec
  return calibration


def _specs_from_input(specs: Any) -> dict[str, CameraStreamSpec]:
  """Coerces `None`, `CamerasConfig`, or a mapping into stream specs."""
  if specs is None:
    return {
        "head_stereo": CameraStreamSpec("head_stereo", width=2560, height=720),
        "wrist_camera_left": CameraStreamSpec("wrist_camera_left"),
        "wrist_camera_right": CameraStreamSpec("wrist_camera_right"),
    }
  if hasattr(specs, "wrist_left_serial"):
    return {
        "head_stereo": CameraStreamSpec(
            "head_stereo", serial=str(getattr(specs, "head_serial", "")),
            width=2560, height=720,
            zed_conf_path=str(getattr(specs, "zed_conf_path", "")),
        ),
        "wrist_camera_left": CameraStreamSpec(
            "wrist_camera_left", serial=str(specs.wrist_left_serial)
        ),
        "wrist_camera_right": CameraStreamSpec(
            "wrist_camera_right", serial=str(specs.wrist_right_serial)
        ),
    }
  return dict(specs)


class Fr3DuoCameraController:
  """Unified 4-camera capture controller for Franka Research 3 Duo."""

  def __init__(
      self,
      specs: Any = None,
      *,
      enable_depth: bool = False,
      warmup_frames: int | None = None,
  ) -> None:
    """Initializes stream specs and optional depth mode."""
    self.specs = _specs_from_input(specs)
    self.enable_depth = bool(enable_depth)
    self._warmup_frames = warmup_frames
    self._opened = False
    self._handles: dict[str, tuple[Any, tuple[str, ...]]] = {}
    self._zed_rect_maps: tuple[Any, Any, Any, Any] | None = None
    self._zed_cal: dict[str, CameraCalibration] = {}

  def _init_zed_rectification(
      self, *, serial: str, zed_conf_path: str, eye_w: int, eye_h: int
  ) -> None:
    """Builds ZED HD720 `stereoRectify`/`remap` maps once in `open()`."""
    if (eye_w, eye_h) != (1280, 720):
      return
    conf = resolve_zed_conf_path(serial=serial, zed_conf_path=zed_conf_path)
    if conf is None:
      return
    try:
      k_l, d_l, k_r, d_r, r_mat, t_vec = parse_zed_conf(conf)
    except (ValueError, configparser.Error, OSError) as exc:
      warnings.warn(
          f"Skipping ZED stereo rectification ({conf}): {exc}",
          RuntimeWarning, stacklevel=2,
      )
      return
    cv2_mod = _require_cv2()
    r1, r2, p1, p2, _, _, _ = cv2_mod.stereoRectify(
        k_l, d_l, k_r, d_r, (eye_w, eye_h), r_mat, t_vec, alpha=0
    )
    m1_l, m2_l = cv2_mod.initUndistortRectifyMap(
        k_l, d_l, r1, p1, (eye_w, eye_h), cv2_mod.CV_16SC2
    )
    m1_r, m2_r = cv2_mod.initUndistortRectifyMap(
        k_r, d_r, r2, p2, (eye_w, eye_h), cv2_mod.CV_16SC2
    )
    self._zed_rect_maps = (m1_l, m2_l, m1_r, m2_r)
    fx_r = float(p2[0, 0])
    base_m = abs(float(p2[0, 3])) / fx_r if fx_r > 1e-9 else 0.0
    for cam, p_mat, r_eye in (
        ("head_camera_left", p1, r1), ("head_camera_right", p2, r2)
    ):
      self._zed_cal[cam] = CameraCalibration(
          eye_w, eye_h, np.asarray(p_mat[:3, :3], dtype=np.float64).copy(),
          P=np.asarray(p_mat, dtype=np.float64).copy(),
          R_rect=np.asarray(r_eye, dtype=np.float64).copy(),
          baseline_m=base_m, rectified=True, conf_path=str(conf),
          factory_calibrated=True, calibration_source="zed_conf",
      )

  def open(self) -> None:
    """Opens ZED V4L2 and RealSense `pyrealsense2` streams."""
    if self._opened:
      return
    self._handles.clear()
    self._zed_rect_maps = None
    self._zed_cal.clear()
    try:
      for role, sp in self.specs.items():
        if role == "head_stereo":
          cap_w = (
              sp.width if sp.height > 0 and (sp.width / sp.height) >= 2.2
              else sp.width * 2
          )
          kw = (
              {"warmup_frames": self._warmup_frames}
              if self._warmup_frames is not None
              else {}
          )
          cam = V4L2Camera(sp, cap_w, sp.height, **kw)
          self._handles[role] = (cam, ("head_camera_left", "head_camera_right"))
          self._init_zed_rectification(
              serial=sp.serial or getattr(cam, "serial", ""),
              zed_conf_path=sp.zed_conf_path, eye_w=cap_w // 2, eye_h=sp.height,
          )
        else:
          rs_warm = 5 if self._warmup_frames is None else self._warmup_frames
          stream = _RealSenseCameraStream(
              sp, sp.width, sp.height, enable_depth=self.enable_depth,
              warmup_frames=rs_warm,
          )
          self._handles[role] = (stream, (role,))
    except Exception:
      self.close()
      raise
    self._opened = True

  def close(self) -> None:
    """Releases all opened camera streams and rectification maps."""
    try:
      for handle, _ in list(self._handles.values()):
        with contextlib.suppress(Exception):
          handle.close()
    finally:
      self._handles.clear()
      self._zed_rect_maps = None
      self._zed_cal.clear()
      self._opened = False

  def __enter__(self) -> Fr3DuoCameraController:
    self.open()
    return self

  def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
    self.close()

  def set_depth_enabled(self, enabled: bool) -> None:
    """Enables or disables aligned depth on RealSense streams in-place."""
    target = bool(enabled)
    rs_handles: list[_RealSenseCameraStream] = []
    if self._opened:
      rs_handles = [
          h for h, _ in self._handles.values()
          if isinstance(h, _RealSenseCameraStream)
      ]
    if target == self.enable_depth and all(h.is_streaming for h in rs_handles):
      return
    for handle in rs_handles:
      handle.set_depth_enabled(target)
    self.enable_depth = target

  def get_hardware_calibration(self) -> dict[str, CameraCalibration]:
    """Returns active ZED rectified and RealSense D405 factory calibrations."""
    out = {k: copy.deepcopy(v) for k, v in self._zed_cal.items()}
    for handle, targets in self._handles.values():
      if isinstance(handle, _RealSenseCameraStream):
        out[targets[0]] = copy.deepcopy(handle.calibration)
    return out

  def capture_all(self) -> dict[str, CameraFrame]:
    """Captures RGB (and optional wrist depth) across all active cameras."""
    if not self._opened:
      self.open()
    frames: dict[str, CameraFrame] = {}
    for handle, targets in self._handles.values():
      if isinstance(handle, _RealSenseCameraStream):
        frames[targets[0]] = handle.capture()
        continue
      rgb_raw, ts = handle.capture_rgb()
      left_rgb, right_rgb = split_zed_sbs_frame(rgb_raw, is_bgr=False)
      if self._zed_rect_maps is not None:
        cv2_mod = _require_cv2()
        m1_l, m2_l, m1_r, m2_r = self._zed_rect_maps
        left_rgb = np.ascontiguousarray(
            cv2_mod.remap(left_rgb, m1_l, m2_l, cv2_mod.INTER_LINEAR)
        )
        right_rgb = np.ascontiguousarray(
            cv2_mod.remap(right_rgb, m1_r, m2_r, cv2_mod.INTER_LINEAR)
        )
      for name, view in zip(targets, (left_rgb, right_rgb), strict=True):
        frames[name] = CameraFrame(
            name, view, ts, int(view.shape[1]), int(view.shape[0]), "v4l2"
        )
    return frames

  def check_freshness(
      self,
      *,
      max_age_s: float = 0.30,
      num_reads: int = 3,
      interval_s: float = 0.05,
  ) -> CameraFreshnessReport:
    """Verifies `R6` frame age, advancing timestamps, and non-frozen pixels."""
    history: dict[str, list[tuple[CameraFrame, float]]] = {}
    self.capture_all()
    if interval_s > 0.0:
      time.sleep(float(interval_s))
    for idx in range(max(1, int(num_reads))):
      if idx > 0 and interval_s > 0.0:
        time.sleep(float(interval_s))
      batch, now_s = self.capture_all(), time.monotonic()
      for name, frm in batch.items():
        history.setdefault(name, []).append((frm, frm.age_s(now_s)))
    if not history:
      return CameraFreshnessReport(False, {}, ["No camera frames captured."])

    errors: list[str] = []
    if {
        "head_stereo", "wrist_camera_left", "wrist_camera_right"
    }.issubset(self.specs):
      errors.extend(
          f"Missing canonical camera stream: {c}"
          for c in CANONICAL_CAMERAS if c not in history
      )
    cam_reports: dict[str, CameraFreshnessEntry] = {}
    for name, samples in history.items():
      last = samples[-1][0]
      max_age = max(age for _, age in samples)
      ts_adv = len(samples) < 2 or last.timestamp_s > samples[0][0].timestamp_s
      pix_chg = len(samples) < 2 or any(
          not np.array_equal(samples[0][0].rgb, f.rgb) for f, _ in samples[1:]
      )
      mean_v, std_v = last.brightness_mean, last.pixel_std
      c_errs = [
          msg
          for cond, msg in (
              (max_age > float(max_age_s), f"{name}: stale age {max_age:.3f}s"),
              (not ts_adv, f"{name}: frozen ts ({last.timestamp_s:.6f})"),
              (not pix_chg, f"{name}: frozen pixel buffer"),
              (
                  std_v <= 0.5 or mean_v <= 1.0 or mean_v >= 254.5,
                  f"{name}: degenerate stats (mean={mean_v:.1f},"
                  f" std={std_v:.1f})",
              ),
          )
          if cond
      ]
      errors.extend(c_errs)
      cam_reports[name] = CameraFreshnessEntry(
          not c_errs, float(max_age), ts_adv, pix_chg, mean_v, std_v,
          last.width, last.height, last.backend,
      )
    return CameraFreshnessReport(not errors, cam_reports, errors)


def render_labeled_tile(
    rgb: np.ndarray | None,
    label: str,
    *,
    tile_w: int = 640,
    tile_h: int = 360,
) -> np.ndarray:
  """Resizes `rgb` or a placeholder to `(tile_w, tile_h)` with a banner."""
  cv2_mod = _require_cv2()
  if rgb is None or rgb.size == 0:
    tile = np.full((tile_h, tile_w, 3), 28, dtype=np.uint8)
  elif rgb.shape[:2] != (tile_h, tile_w):
    tile = cv2_mod.resize(
        rgb, (tile_w, tile_h), interpolation=cv2_mod.INTER_AREA
    )
  else:
    tile = rgb.copy()
  banner_h = min(tile_h, 26)
  tile[:banner_h] //= 4
  cv2_mod.putText(
      tile, label, (10, banner_h - 6), cv2_mod.FONT_HERSHEY_SIMPLEX,
      0.55, (245, 248, 255), 1, cv2_mod.LINE_AA,
  )
  return tile


def render_contact_sheet(
    frames: Mapping[str, CameraFrame | np.ndarray],
) -> np.ndarray:
  """Renders a labeled 2x2 RGB mosaic of the 4 canonical Duo cameras."""
  def _unpack(
      item: CameraFrame | np.ndarray | None,
  ) -> tuple[np.ndarray | None, int, int, str]:
    if item is None:
      return None, 0, 0, ""
    if isinstance(item, np.ndarray):
      h, w = (item.shape[0], item.shape[1]) if item.ndim >= 2 else (0, 0)
      return item, int(w), int(h), "rgb"
    return item.rgb, int(item.width), int(item.height), str(item.backend)

  tile_w, tile_h = 640, 360
  for cand in frames.values():
    _, w0, h0, _ = _unpack(cand)
    if w0 > 0 and h0 > 0:
      tile_w = min(640, w0)
      tile_h = max(120, int(round(tile_w * h0 / w0)))
      break
  tiles = []
  for cam in CANONICAL_CAMERAS:
    rgb, w, h, be = _unpack(frames.get(cam))
    label = (
        f"{cam}: MISSING"
        if rgb is None or rgb.size == 0
        else f"{cam} {w}x{h} {be}".strip()
    )
    tiles.append(render_labeled_tile(rgb, label, tile_w=tile_w, tile_h=tile_h))
  top = np.concatenate(tiles[:2], axis=1)
  bot = np.concatenate(tiles[2:], axis=1)
  return np.ascontiguousarray(np.concatenate([top, bot], axis=0))
