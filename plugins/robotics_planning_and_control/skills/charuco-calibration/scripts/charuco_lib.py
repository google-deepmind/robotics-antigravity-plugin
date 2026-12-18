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
"""Core ChArUco PDF generator, detector, solvers, board overlays, and safe I/O.

Depends only on `numpy` and `cv2` (with `cv2.aruco`). Optional `scipy` is
lazy-imported when installed.
"""

from __future__ import annotations

import argparse
from collections.abc import Callable, Mapping, Sequence
from dataclasses import asdict, dataclass, replace
import datetime
import errno
import functools
import importlib
import io
import json
import math
import os
import pathlib
import re
import stat
import sys
import tempfile
from typing import Any
import zlib

import cv2
import numpy as np

_SAFE_ID_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]{0,63}$")
_PAPER_MM = {"letter": (215.9, 279.4), "a4": (210.0, 297.0)}
_MM_TO_PT = 72.0 / 25.4
_DEFAULT_MAX_BYTES = 50 * 1024 * 1024


# --- OpenCV/ArUco compatibility & safe I/O ---


def check_cv2_aruco() -> Any:
  """Verifies `cv2.aruco` board/detector support or raises install guidance."""
  aruco = getattr(cv2, "aruco", None)
  if (
      aruco is None
      or not hasattr(aruco, "getPredefinedDictionary")
      or not (
          hasattr(aruco, "CharucoBoard")
          or hasattr(aruco, "CharucoBoard_create")
      )
  ):
    raise RuntimeError(
        f"OpenCV ({getattr(cv2, '__version__', 'unknown')}) lacks `cv2.aruco`"
        " ChArUco support. Install `opencv-contrib-python` (or"
        " `opencv-python>=4.7`, `-headless` on headless servers)."
    )
  return aruco


def validate_safe_id(value: str, kind: str = "id") -> str:
  if (
      not isinstance(value, str)
      or not _SAFE_ID_RE.match(value)
      or ".." in value
      or "/" in value
      or "\\" in value
  ):
    raise ValueError(f"Invalid {kind}: {value!r}")
  return value


def validate_unique_camera_names(names: Sequence[str]) -> list[str]:
  seen: set[str] = set()
  out: list[str] = []
  for name in names:
    clean = validate_safe_id(name, "camera name")
    if clean in seen:
      raise ValueError(f"Duplicate camera name: {clean!r}")
    seen.add(clean)
    out.append(clean)
  return out


def validate_finite_array(
    arr: Any, name: str, *, ndim: int | None = None, length: int | None = None
) -> np.ndarray:
  out = np.asarray(arr, dtype=np.float64)
  if (ndim is not None and out.ndim != ndim) or (
      length is not None and out.shape[0] != length
  ):
    raise ValueError(f"{name} has invalid shape {out.shape}.")
  if not np.all(np.isfinite(out)):
    raise ValueError(f"{name} contains non-finite values.")
  return out


def escape_md(text: Any) -> str:
  s = str(text).replace("\r", " ").replace("\n", " ")
  for ch in ("\\", "`", "*", "_", "[", "]", "<", ">", "|", "#"):
    s = s.replace(ch, f"\\{ch}")
  return s


def _ensure_no_symlink(path: pathlib.Path) -> None:
  try:
    if stat.S_ISLNK(os.lstat(path).st_mode):
      raise ValueError(f"Refusing symlink: {path}")
  except FileNotFoundError:
    pass


def _open_dir_safe(path: pathlib.Path) -> int:
  _ensure_no_symlink(path)
  try:
    return os.open(
        str(path),
        os.O_RDONLY
        | getattr(os, "O_DIRECTORY", 0)
        | getattr(os, "O_NOFOLLOW", 0),
    )
  except OSError as exc:
    if exc.errno == errno.ELOOP:
      raise ValueError(f"Refusing symlink directory: {path}") from exc
    raise


def read_bytes_safe(
    path: str | pathlib.Path,
    max_bytes: int = _DEFAULT_MAX_BYTES,
    *,
    dir_fd: int | None = None,
) -> bytes:
  p = pathlib.Path(path)
  try:
    fd = os.open(
        str(p), os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0), dir_fd=dir_fd
    )
  except OSError as exc:
    if exc.errno == errno.ELOOP:
      raise ValueError(f"Refusing symlink read: {p}") from exc
    raise
  try:
    st = os.fstat(fd)
    if not stat.S_ISREG(st.st_mode) or st.st_size > max_bytes:
      raise ValueError(f"Invalid or oversized file: {p}")
    with os.fdopen(fd, "rb") as f:
      fd = -1
      data = f.read(max_bytes + 1)
    if len(data) > max_bytes:
      raise ValueError(f"File {p} exceeded {max_bytes} bytes.")
    return data
  finally:
    if fd >= 0:
      os.close(fd)


def read_json_safe(
    path: str | pathlib.Path,
    max_bytes: int = 10 * 1024 * 1024,
    *,
    dir_fd: int | None = None,
) -> Any:
  return json.loads(
      read_bytes_safe(path, max_bytes=max_bytes, dir_fd=dir_fd).decode("utf-8")
  )


def read_image_safe(
    path: str | pathlib.Path,
    max_bytes: int = _DEFAULT_MAX_BYTES,
    *,
    dir_fd: int | None = None,
) -> np.ndarray:
  img = cv2.imdecode(
      np.frombuffer(
          read_bytes_safe(path, max_bytes=max_bytes, dir_fd=dir_fd),
          dtype=np.uint8,
      ),
      cv2.IMREAD_COLOR,
  )
  if img is None:
    raise ValueError(f"Failed to decode image: {path}")
  return img


def load_npz_safe(
    path: str | pathlib.Path, max_bytes: int = 100 * 1024 * 1024
) -> dict[str, np.ndarray]:
  with np.load(
      io.BytesIO(read_bytes_safe(path, max_bytes=max_bytes)), allow_pickle=False
  ) as zf:
    return {k: zf[k].copy() for k in zf.files}


def _json_default(obj: Any) -> Any:
  if isinstance(obj, np.ndarray):
    return obj.tolist()
  if isinstance(obj, np.generic):
    return obj.item()
  if isinstance(obj, pathlib.Path):
    return str(obj)
  raise TypeError(f"Not JSON serializable: {type(obj).__name__}")


def atomic_write_bytes(path: str | pathlib.Path, data: bytes) -> pathlib.Path:
  p = pathlib.Path(path)
  _ensure_no_symlink(p)
  p.parent.mkdir(parents=True, exist_ok=True)
  if os.path.islink(p.parent):
    raise ValueError(f"Refusing symlink parent dir: {p.parent}")
  fd, tmp = tempfile.mkstemp(prefix=f".{p.name}.", dir=str(p.parent))
  try:
    with os.fdopen(fd, "wb") as f:
      fd = -1
      f.write(data)
      f.flush()
      os.fsync(f.fileno())
    _ensure_no_symlink(p)
    os.replace(tmp, str(p))
  except BaseException:
    if fd >= 0:
      os.close(fd)
    if os.path.exists(tmp):
      os.unlink(tmp)
    raise
  return p


def atomic_write_json(path: str | pathlib.Path, obj: Any) -> pathlib.Path:
  return atomic_write_bytes(
      path,
      (
          json.dumps(obj, indent=2, sort_keys=True, default=_json_default)
          + "\n"
      ).encode("utf-8"),
  )


def atomic_write_image(
    path: str | pathlib.Path, img: np.ndarray
) -> pathlib.Path:
  ok, enc = cv2.imencode(pathlib.Path(path).suffix or ".png", img)
  if not ok:
    raise RuntimeError(f"Failed to encode image: {path}")
  return atomic_write_bytes(path, enc.tobytes())


def atomic_write_npz(path: str | pathlib.Path, **arrays: Any) -> pathlib.Path:
  buf = io.BytesIO()
  np.savez(buf, **arrays)
  return atomic_write_bytes(path, buf.getvalue())


# --- ChArUco Board Spec & Exact-Scale PDF Generator ---


@dataclass(frozen=True)
class CharucoBoardSpec:
  squares_x: int = 7
  squares_y: int = 5
  square_mm: float = 30.0
  marker_mm: float = 22.0
  aruco_dict: str = "DICT_5X5_100"
  scale_x: float = 1.0
  scale_y: float = 1.0
  board_thickness_mm: float = 0.0

  def __post_init__(self) -> None:
    if self.squares_x < 3 or self.squares_y < 3:
      raise ValueError("Board requires >= 3x3 squares.")
    if not (
        math.isfinite(self.square_mm)
        and math.isfinite(self.marker_mm)
        and 0 < self.marker_mm < self.square_mm
    ):
      raise ValueError("Require 0 < marker_mm < square_mm.")
    if not (0.5 <= self.scale_x <= 2.0 and 0.5 <= self.scale_y <= 2.0):
      raise ValueError("scale_x and scale_y must be in [0.5, 2.0].")
    if not (
        math.isfinite(self.board_thickness_mm)
        and self.board_thickness_mm >= 0.0
    ):
      raise ValueError("board_thickness_mm must be >= 0.")

  @property
  def physical_size_m(self) -> tuple[float, float]:
    return (
        self.squares_x * self.square_mm * self.scale_x * 1e-3,
        self.squares_y * self.square_mm * self.scale_y * 1e-3,
    )

  def to_dict(self) -> dict[str, Any]:
    return asdict(self)

  @classmethod
  def from_dict(cls, data: Mapping[str, Any]) -> CharucoBoardSpec:
    return cls(
        squares_x=int(data.get("squares_x", 7)),
        squares_y=int(data.get("squares_y", 5)),
        square_mm=float(data.get("square_mm", 30.0)),
        marker_mm=float(data.get("marker_mm", 22.0)),
        aruco_dict=str(data.get("aruco_dict", "DICT_5X5_100")),
        scale_x=float(data.get("scale_x", 1.0)),
        scale_y=float(data.get("scale_y", 1.0)),
        board_thickness_mm=float(data.get("board_thickness_mm", 0.0)),
    )

  def build_cv2(self) -> tuple[Any, Any]:
    dictionary, board, _, _, _ = _cached_board_cv2(self)
    return dictionary, board

  def corner_obj_points(self) -> np.ndarray:
    return _cached_board_cv2(self)[4].copy()

  def render_image(
      self, width_px: int, height_px: int, margin_px: int = 0
  ) -> np.ndarray:
    _, board = self.build_cv2()
    fn = board.generateImage if hasattr(board, "generateImage") else board.draw
    return np.asarray(
        fn((width_px, height_px), marginSize=margin_px), dtype=np.uint8
    )


def add_board_args(parser: argparse.ArgumentParser) -> None:
  g = parser.add_argument_group("ChArUco board")
  for flag, typ, default in (
      ("--squares-x", int, 7),
      ("--squares-y", int, 5),
      ("--square-mm", float, 30.0),
      ("--marker-mm", float, 22.0),
      ("--aruco-dict", str, "DICT_5X5_100"),
      ("--scale-x", float, 1.0),
      ("--scale-y", float, 1.0),
      ("--board-thickness-mm", float, 0.0),
  ):
    g.add_argument(flag, type=typ, default=default)


def board_spec_from_args(args: argparse.Namespace) -> CharucoBoardSpec:
  return CharucoBoardSpec(
      args.squares_x,
      args.squares_y,
      args.square_mm,
      args.marker_mm,
      args.aruco_dict,
      args.scale_x,
      args.scale_y,
      args.board_thickness_mm,
  )


def generate_board_pdf(
    spec: CharucoBoardSpec,
    output_path: str | pathlib.Path,
    *,
    paper: str = "letter",
    dpi: int = 300,
) -> pathlib.Path:
  """Writes a single-page exact-scale ChArUco PDF with a 100.0 mm ruler bar."""
  out_p = pathlib.Path(output_path)
  if out_p.suffix.lower() != ".pdf":
    raise ValueError(
        f"Output must be .pdf for exact-scale printing, got {out_p}"
    )
  if not (isinstance(dpi, int) and 72 <= dpi <= 2400):
    raise ValueError(f"DPI must be an int in [72, 2400], got {dpi!r}")
  pk = paper.strip().lower()
  if pk not in _PAPER_MM:
    raise ValueError(f"Unsupported paper {paper!r}; use letter or a4.")
  pw_mm, ph_mm = _PAPER_MM[pk]
  bw_mm, bh_mm = (
      spec.squares_x * spec.square_mm,
      spec.squares_y * spec.square_mm,
  )
  pw_mm, ph_mm = (
      (max(pw_mm, ph_mm), min(pw_mm, ph_mm))
      if bw_mm > bh_mm
      else (min(pw_mm, ph_mm), max(pw_mm, ph_mm))
  )
  if bw_mm > pw_mm - 16.0 or bh_mm > ph_mm - 34.0:
    raise ValueError(
        f"Board {bw_mm:.1f}x{bh_mm:.1f} mm exceeds {pk} printable area."
    )
  px_sq = max(16, int(round(spec.square_mm * dpi / 25.4)))
  img_w, img_h = spec.squares_x * px_sq, spec.squares_y * px_sq
  comp = zlib.compress(
      spec.render_image(img_w, img_h, margin_px=0).tobytes(), level=6
  )
  pw_pt, ph_pt, bw_pt, bh_pt = (
      pw_mm * _MM_TO_PT,
      ph_mm * _MM_TO_PT,
      bw_mm * _MM_TO_PT,
      bh_mm * _MM_TO_PT,
  )
  bx_pt, by_pt = 0.5 * (pw_pt - bw_pt), 0.5 * (ph_pt - bh_pt) + 7.0 * _MM_TO_PT
  r_len = 100.0 * _MM_TO_PT
  rx0, ry0 = 0.5 * (pw_pt - r_len), max(
      10.0 * _MM_TO_PT, by_pt - 14.0 * _MM_TO_PT
  )
  ticks = " ".join(
      f"{rx0 + k * 10.0 * _MM_TO_PT:.2f} {ry0:.2f} m"
      f" {rx0 + k * 10.0 * _MM_TO_PT:.2f}"
      f" {ry0 + (5.0 if k % 5 == 0 else 2.8) * _MM_TO_PT:.2f} l"
      for k in range(11)
  )
  lbl = (
      (
          "100.0 mm ruler | Print 100% / Actual Size |"
          f" {spec.squares_x}x{spec.squares_y} sq={spec.square_mm:.1f}mm"
          f" mk={spec.marker_mm:.1f}mm {spec.aruco_dict}"
      )
      .replace("\\", "\\\\")
      .replace("(", "\\(")
      .replace(")", "\\)")
  )
  stream = (
      f"q {bw_pt:.4f} 0 0 {bh_pt:.4f} {bx_pt:.4f} {by_pt:.4f} cm /Im0 Do Q\n0 G"
      f" 0.6 w {rx0:.2f} {ry0:.2f} m {rx0 + r_len:.2f} {ry0:.2f} l {ticks}"
      f" S\nBT /F1 8 Tf {rx0:.2f} {ry0 - 10.5:.2f} Td ({lbl}) Tj ET\n"
  ).encode("ascii")
  objs = [
      b"<< /Type /Catalog /Pages 2 0 R >>",
      b"<< /Type /Pages /Kids [3 0 R] /Count 1 >>",
      f"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 {pw_pt:.3f} {ph_pt:.3f}]"
      " /Resources << /XObject << /Im0 4 0 R >> /Font << /F1 6 0 R >> >>"
      " /Contents 5 0 R >>".encode("ascii"),
      f"<< /Type /XObject /Subtype /Image /Width {img_w} /Height {img_h}"
      " /ColorSpace /DeviceGray /BitsPerComponent 8 /Filter /FlateDecode"
      f" /Length {len(comp)} >>\nstream\n".encode("ascii")
      + comp
      + b"\nendstream",
      f"<< /Length {len(stream)} >>\nstream\n".encode("ascii")
      + stream
      + b"\nendstream",
      b"<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>",
  ]
  buf, offs = bytearray(b"%PDF-1.4\n%\xe2\xe3\xcf\xd3\n"), [0]
  for i, body in enumerate(objs, 1):
    offs.append(len(buf))
    buf.extend(f"{i} 0 obj\n".encode("ascii") + body + b"\nendobj\n")
  xref = len(buf)
  buf.extend(f"xref\n0 {len(objs)+1}\n0000000000 65535 f \n".encode("ascii"))
  buf.extend(b"".join(f"{o:010d} 00000 n \n".encode("ascii") for o in offs[1:]))
  buf.extend(
      f"trailer\n<< /Size {len(objs)+1} /Root 1 0 R"
      f" >>\nstartxref\n{xref}\n%%EOF\n".encode("ascii")
  )
  return atomic_write_bytes(out_p, bytes(buf))


# --- SE(3) Math & Multi-Scale Detection ---


def make_se3(rot: np.ndarray, trans: np.ndarray) -> np.ndarray:
  t = np.eye(4, dtype=np.float64)
  t[:3, :3] = np.asarray(rot, dtype=np.float64).reshape(3, 3)
  t[:3, 3] = np.asarray(trans, dtype=np.float64).reshape(3)
  return t


def invert_se3(t: np.ndarray) -> np.ndarray:
  r = t[:3, :3]
  return make_se3(r.T, -(r.T @ t[:3, 3]))


def rot_angle_rad(rot: np.ndarray) -> float:
  return float(
      math.acos(float(np.clip(0.5 * (np.trace(rot[:3, :3]) - 1.0), -1.0, 1.0)))
  )


def se3_from_rvec_tvec(rvec: np.ndarray, tvec: np.ndarray) -> np.ndarray:
  rmat, _ = cv2.Rodrigues(np.asarray(rvec, dtype=np.float64).reshape(3, 1))
  return make_se3(rmat, tvec)


def rvec_tvec_from_se3(t: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
  rv, _ = cv2.Rodrigues(np.asarray(t[:3, :3], dtype=np.float64))
  return rv.reshape(3), np.asarray(t[:3, 3], dtype=np.float64).reshape(3)


def se3_exp(xi: np.ndarray) -> np.ndarray:
  rmat, _ = cv2.Rodrigues(np.asarray(xi[:3], dtype=np.float64).reshape(3, 1))
  return make_se3(rmat, xi[3:6])


def average_se3(transforms: Sequence[np.ndarray]) -> np.ndarray:
  if not transforms:
    raise ValueError("Cannot average empty transform list.")
  u, _, vt = np.linalg.svd(sum(t[:3, :3] for t in transforms))
  r_mean = u @ vt
  if np.linalg.det(r_mean) < 0:
    u[:, -1] *= -1.0
    r_mean = u @ vt
  return make_se3(r_mean, np.mean([t[:3, 3] for t in transforms], axis=0))


def pose_delta_mm_deg(t_a: np.ndarray, t_b: np.ndarray) -> tuple[float, float]:
  return (
      float(np.linalg.norm(t_a[:3, 3] - t_b[:3, 3])) * 1000.0,
      math.degrees(rot_angle_rad(t_a[:3, :3].T @ t_b[:3, :3])),
  )


@dataclass
class DetectionResult:
  corners_px: np.ndarray
  corner_ids: np.ndarray
  sharpness: float
  t_cam_board: np.ndarray | None = None
  reproj_rmse_px: float | None = None

  @property
  def n_corners(self) -> int:
    return int(self.corner_ids.shape[0])


@functools.lru_cache(maxsize=8)
def _cached_board_cv2(
    spec: CharucoBoardSpec,
) -> tuple[Any, Any, Any | None, Any, np.ndarray]:
  aruco = check_cv2_aruco()
  dict_id = (
      getattr(aruco, spec.aruco_dict, None)
      if spec.aruco_dict.startswith("DICT_")
      else None
  )
  if not isinstance(dict_id, int):
    raise ValueError(f"Unknown ArUco dictionary: {spec.aruco_dict!r}")
  dictionary = aruco.getPredefinedDictionary(dict_id)
  sq_m, mk_m = spec.square_mm * 1e-3, spec.marker_mm * 1e-3
  board = (
      aruco.CharucoBoard(
          (spec.squares_x, spec.squares_y), sq_m, mk_m, dictionary
      )
      if hasattr(aruco, "CharucoBoard")
      else aruco.CharucoBoard_create(
          spec.squares_x, spec.squares_y, sq_m, mk_m, dictionary
      )
  )
  if hasattr(aruco, "CharucoDetector"):
    dp = aruco.DetectorParameters()
    dp.cornerRefinementMethod = getattr(
        aruco, "CORNER_REFINE_SUBPIX", dp.cornerRefinementMethod
    )
    detector = aruco.CharucoDetector(board, aruco.CharucoParameters(), dp)
  else:
    dp, detector = aruco.DetectorParameters_create(), None
  raw = (
      board.getChessboardCorners()
      if hasattr(board, "getChessboardCorners")
      else board.chessboardCorners
  )
  pts = np.asarray(raw, dtype=np.float64).reshape(-1, 3).copy()
  pts[:, 0] *= spec.scale_x
  pts[:, 1] *= spec.scale_y
  return dictionary, board, detector, dp, pts


def _detect_single_scale(
    gray: np.ndarray, spec: CharucoBoardSpec
) -> tuple[np.ndarray, np.ndarray]:
  dictionary, board, detector, dp, _ = _cached_board_cv2(spec)
  if detector is not None:
    c_corners, c_ids, _, _ = detector.detectBoard(gray)
  else:
    aruco = check_cv2_aruco()
    m_c, m_ids, _ = aruco.detectMarkers(gray, dictionary, parameters=dp)
    if m_ids is None or len(m_ids) == 0:
      return np.zeros((0, 2), np.float64), np.zeros((0,), np.int32)
    _, c_corners, c_ids = aruco.interpolateCornersCharuco(
        m_c, m_ids, gray, board
    )
  if c_corners is None or c_ids is None or len(c_ids) == 0:
    return np.zeros((0, 2), np.float64), np.zeros((0,), np.int32)
  return np.asarray(c_corners, dtype=np.float64).reshape(-1, 2), np.asarray(
      c_ids, dtype=np.int32
  ).reshape(-1)


def solve_board_pnp(
    corners_px: np.ndarray,
    corner_ids: np.ndarray,
    spec: CharucoBoardSpec,
    k_mat: np.ndarray,
    dist: np.ndarray,
) -> tuple[np.ndarray | None, float | None]:
  if len(corner_ids) < 6:
    return None, None
  obj_pts = spec.corner_obj_points()[corner_ids].astype(np.float64)
  if (
      np.linalg.matrix_rank(
          obj_pts[:, :2] - np.mean(obj_pts[:, :2], axis=0), tol=1e-4
      )
      < 2
  ):
    return None, None
  img_pts = np.asarray(corners_px, dtype=np.float64).reshape(-1, 1, 2)
  k = np.asarray(k_mat, dtype=np.float64).reshape(3, 3)
  d = np.asarray(dist, dtype=np.float64).reshape(-1)
  ok, rv, tv = False, None, None
  for flag in (
      getattr(cv2, "SOLVEPNP_IPPE", cv2.SOLVEPNP_ITERATIVE),
      cv2.SOLVEPNP_ITERATIVE,
  ):
    try:
      ok, rv, tv = cv2.solvePnP(obj_pts, img_pts, k, d, flags=flag)
    except cv2.error:
      ok = False
    if ok and float(tv[2, 0]) > 0.02:
      break
  if not ok or float(tv[2, 0]) <= 0.02:
    return None, None
  if hasattr(cv2, "solvePnPRefineLM"):
    try:
      rv, tv = cv2.solvePnPRefineLM(obj_pts, img_pts, k, d, rv, tv)
    except cv2.error:
      pass
  t_cb = se3_from_rvec_tvec(rv, tv)
  if np.any(((t_cb[:3, :3] @ obj_pts.T).T + t_cb[:3, 3])[:, 2] <= 0.02):
    return None, None
  proj, _ = cv2.projectPoints(obj_pts, rv, tv, k, d)
  rmse = float(
      np.sqrt(
          np.mean(
              np.sum(
                  (proj.reshape(-1, 2) - corners_px.reshape(-1, 2)) ** 2, axis=1
              )
          )
      )
  )
  return t_cb, rmse


def detect_charuco(
    img: np.ndarray,
    spec: CharucoBoardSpec,
    k_mat: np.ndarray | None = None,
    dist: np.ndarray | None = None,
    *,
    multiscale: bool = True,
    max_dim: int | None = None,
) -> DetectionResult:
  gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY) if img.ndim == 3 else img.copy()
  sharp = float(cv2.Laplacian(gray, cv2.CV_64F).var())
  scale = 1.0
  work = gray
  if max_dim is not None and max(gray.shape[:2]) > max_dim:
    scale = float(max_dim) / float(max(gray.shape[:2]))
    work = cv2.resize(
        gray, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA
    )
  best_c, best_ids = _detect_single_scale(work, spec)
  if scale != 1.0 and len(best_ids) > 0:
    best_c = (best_c + 0.5) / scale - 0.5
  if multiscale and len(best_ids) < 8:
    clahe = cv2.createCLAHE(2.0, (8, 8))
    alts: list[tuple[np.ndarray, float]] = [(clahe.apply(gray), 1.0)]
    if max(gray.shape[:2]) >= 800:
      alts.append((
          cv2.resize(gray, None, fx=0.5, fy=0.5, interpolation=cv2.INTER_AREA),
          2.0,
      ))
    if max(gray.shape[:2]) <= 1280:
      up2 = cv2.resize(
          gray, None, fx=2.0, fy=2.0, interpolation=cv2.INTER_CUBIC
      )
      up2_sharp = cv2.addWeighted(
          up2, 1.8, cv2.GaussianBlur(up2, (0, 0), 2.0), -0.8, 0
      )
      alts.extend([(up2, 0.5), (up2_sharp, 0.5), (clahe.apply(up2), 0.5)])
    for alt_g, s_back in alts:
      ca, ia = _detect_single_scale(alt_g, spec)
      if len(ia) > len(best_ids):
        best_c, best_ids = (ca + 0.5) * s_back - 0.5, ia
  t_cb, rmse = (
      solve_board_pnp(
          best_c, best_ids, spec, k_mat, np.zeros(5) if dist is None else dist
      )
      if (k_mat is not None and len(best_ids) >= 6)
      else (None, None)
  )
  return DetectionResult(best_c, best_ids, sharp, t_cb, rmse)


# --- Capability Planner & Solvers ---


def plan_capabilities(
    cameras: Sequence[Mapping[str, Any]],
    arms: Sequence[str],
    base_type: str = "fixed",
) -> dict[str, Any]:
  if base_type not in ("fixed", "floating"):
    raise ValueError(
        f"base_type must be 'fixed' or 'floating', got {base_type!r}"
    )
  validate_unique_camera_names([str(c["name"]) for c in cameras])
  for arm in arms:
    validate_safe_id(arm, "arm name")
  obs: list[str] = []
  skip: dict[str, str] = {}
  link_cal: dict[str, list[str]] = {}
  world_cal: list[str] = []
  for cam in cameras:
    cn, mnt = str(cam["name"]), str(cam.get("mount", ""))
    if mnt not in ("world", "link"):
      raise ValueError(
          f"Camera {cn!r}: mount must be 'world' or 'link', got {mnt!r}"
      )
    obs.append(f"intrinsics:{cn}")
    if not cam.get("has_intrinsics", False) and mnt == "world":
      skip[f"pose:{cn}"] = (
          "missing verified intrinsics (K, D); run wave-calibrate or provide"
          " prior/EEPROM"
      )
      continue
    if cam.get("has_depth"):
      obs.append(f"depth_bias:{cn}")
    if mnt == "link":
      link_cal.setdefault(
          str(cam.get("arm_id") or (arms[0] if arms else "arm0")), []
      ).append(cn)
      obs.extend([f"eye_in_hand:{cn}", f"latency:{cn}"])
    else:
      world_cal.append(cn)
  for aid, lc in link_cal.items():
    if len(lc) >= 2:
      obs.append(f"link_camera_pairs:{aid}")
  if len(world_cal) >= 2:
    obs.append("world_camera_pairs")
  if base_type == "floating":
    for wc in world_cal:
      skip[f"T_base_cam:{wc}"] = (
          "floating base has no fixed transform to static world camera"
      )
    skip["tabletop_height_vs_base"] = (
        "floating base has no fixed z=0 tabletop offset"
    )
    skip["joint_zero_offsets"] = "requires fixed base anchor"
  elif link_cal:
    obs.extend(
        ["tabletop_plane", "joint_zero_offsets"]
        + [f"T_base_cam:{w}" for w in world_cal]
    )
    if len(link_cal) >= 2:
      obs.append("bimanual_base_to_base")
  else:
    for wc in world_cal:
      skip[f"T_base_cam:{wc}"] = (
          "needs a calibrated link camera (or prior) to anchor board in base"
          " frame"
      )
    skip["tabletop_plane"] = "needs a calibrated link camera on a fixed base"
  return {"base_type": base_type, "observable": obs, "skipped": skip}


def grid_coverage_score(
    corners_list: Sequence[np.ndarray],
    img_wh: tuple[int, int],
    grid: tuple[int, int] = (6, 4),
) -> tuple[float, np.ndarray]:
  w, h, (gx, gy) = float(img_wh[0]), float(img_wh[1]), grid
  counts = np.zeros((gy, gx), dtype=np.int32)
  for pts in corners_list:
    if pts.size:
      np.add.at(
          counts,
          (
              np.clip((pts[:, 1] / max(h, 1.0) * gy).astype(int), 0, gy - 1),
              np.clip((pts[:, 0] / max(w, 1.0) * gx).astype(int), 0, gx - 1),
          ),
          1,
      )
  return float(np.mean(counts > 0)), counts


def calibrate_intrinsics_from_detections(
    detections: Sequence[DetectionResult],
    spec: CharucoBoardSpec,
    img_wh: tuple[int, int],
    *,
    prior_k: np.ndarray | None = None,
) -> dict[str, Any]:
  all_obj = spec.corner_obj_points()
  obj_l, img_l = [], []
  for det in detections:
    if det.n_corners < 6:
      continue
    pts = all_obj[det.corner_ids].astype(np.float32)
    if (
        np.linalg.matrix_rank(
            pts[:, :2] - np.mean(pts[:, :2], axis=0), tol=1e-4
        )
        < 2
    ):
      continue
    obj_l.append(pts.reshape(-1, 1, 3))
    img_l.append(det.corners_px.astype(np.float32).reshape(-1, 1, 2))
  if len(obj_l) < 4:
    raise ValueError(f"Need >= 4 valid views for intrinsics, got {len(obj_l)}.")
  w, h = int(img_wh[0]), int(img_wh[1])
  rms, k_mat, dist, _, _ = cv2.calibrateCamera(obj_l, img_l, (w, h), None, None)
  cov, _ = grid_coverage_score([im.reshape(-1, 2) for im in img_l], (w, h))
  out: dict[str, Any] = {
      "K": np.asarray(k_mat, dtype=np.float64),
      "D": np.asarray(dist, dtype=np.float64).reshape(-1),
      "width": w,
      "height": h,
      "reproj_rmse_px": float(rms),
      "n_views": len(obj_l),
      "grid_coverage": cov,
  }
  if prior_k is not None:
    pk = np.asarray(prior_k, dtype=np.float64).reshape(3, 3)
    out["delta_vs_prior"] = {
        "dfx_pct": 100.0 * (k_mat[0, 0] - pk[0, 0]) / max(abs(pk[0, 0]), 1e-6),
        "dfy_pct": 100.0 * (k_mat[1, 1] - pk[1, 1]) / max(abs(pk[1, 1]), 1e-6),
        "dcx_px": float(k_mat[0, 2] - pk[0, 2]),
        "dcy_px": float(k_mat[1, 2] - pk[1, 2]),
    }
  return out


def check_kinematics_consistency(
    t_base_ee_list: Sequence[np.ndarray],
    t_cam_board_list: Sequence[np.ndarray],
    *,
    min_rot_deg: float = 5.0,
    warn_deg: float = 1.5,
) -> dict[str, Any]:
  diffs = []
  for i in range(len(t_base_ee_list)):
    for j in range(i + 1, len(t_base_ee_list)):
      aa = math.degrees(
          rot_angle_rad(t_base_ee_list[i][:3, :3].T @ t_base_ee_list[j][:3, :3])
      )
      ab = math.degrees(
          rot_angle_rad(
              t_cam_board_list[i][:3, :3] @ t_cam_board_list[j][:3, :3].T
          )
      )
      if max(aa, ab) >= min_rot_deg:
        diffs.append(abs(aa - ab))
  mean_d = float(np.mean(diffs)) if diffs else 0.0
  return {
      "n_pairs": len(diffs),
      "mean_axis_angle_err_deg": mean_d,
      "median_axis_angle_err_deg": float(np.median(diffs)) if diffs else 0.0,
      "status": "WARN" if mean_d > warn_deg else "OK",
  }


def _gauss_newton_lm(
    res_fn: Callable[[np.ndarray], np.ndarray],
    x0: np.ndarray,
    max_iters: int = 25,
) -> np.ndarray:
  """Uses optional `scipy.optimize.least_squares` if installed, else pure-NumPy LM."""
  x = np.asarray(x0, dtype=np.float64).copy()
  try:
    from scipy.optimize import least_squares  # pylint: disable=g-import-not-at-top

    return np.asarray(
        least_squares(
            res_fn, x, method="lm", max_nfev=max_iters * (x.size + 2)
        ).x,
        dtype=np.float64,
    )
  except ImportError:
    pass
  r = res_fn(x)
  cost, lam, n, eps = 0.5 * float(np.dot(r, r)), 1e-3, x.size, 1e-6
  for _ in range(max_iters):
    j_mat = np.column_stack(
        [(res_fn(x + np.eye(n)[k] * eps) - r) / eps for k in range(n)]
    )
    jtj = j_mat.T @ j_mat
    try:
      step = -np.linalg.solve(
          jtj + lam * np.diag(np.maximum(np.diag(jtj), 1e-6)), j_mat.T @ r
      )
    except np.linalg.LinAlgError:
      break
    if float(np.linalg.norm(step)) < 1e-9:
      break
    r_new = res_fn(x + step)
    c_new = 0.5 * float(np.dot(r_new, r_new))
    if c_new < cost:
      x, r, cost, lam = x + step, r_new, c_new, max(lam * 0.3, 1e-7)
    else:
      lam = min(lam * 5.0, 1e6)
  return x


def _hand_eye_residuals(
    x: np.ndarray,
    t_be_l: Sequence[np.ndarray],
    dets: Sequence[DetectionResult],
    all_obj: np.ndarray,
    k: np.ndarray,
    d: np.ndarray,
    t_ec0: np.ndarray,
    t_bb0: np.ndarray,
) -> np.ndarray:
  t_ec, t_bb = t_ec0 @ se3_exp(x[:6]), t_bb0 @ se3_exp(x[6:12])
  res = []
  for t_be, det in zip(t_be_l, dets):
    rv, tv = rvec_tvec_from_se3(invert_se3(t_be @ t_ec) @ t_bb)
    proj, _ = cv2.projectPoints(all_obj[det.corner_ids], rv, tv, k, d)
    res.append((proj.reshape(-1, 2) - det.corners_px).ravel())
  return np.concatenate(res) if res else np.zeros(0)


def solve_eye_in_hand(
    t_base_ee_list: Sequence[np.ndarray],
    detections: Sequence[DetectionResult],
    spec: CharucoBoardSpec,
    k_mat: np.ndarray,
    dist: np.ndarray,
    *,
    t_ee_cam_prior: np.ndarray | None = None,
    refine_reproj: bool = True,
) -> dict[str, Any]:
  valid_idx = [
      i
      for i, d in enumerate(detections)
      if d.t_cam_board is not None and d.n_corners >= 6
  ]
  if len(valid_idx) < 4:
    raise ValueError(
        f"Need >= 4 valid poses for eye-in-hand, got {len(valid_idx)}."
    )
  t_be_all = [
      np.asarray(t_base_ee_list[i], dtype=np.float64) for i in valid_idx
  ]
  det_all = [detections[i] for i in valid_idx]
  t_cb_all = [d.t_cam_board for d in det_all]
  all_obj = spec.corner_obj_points()
  k, d_vec = np.asarray(k_mat, np.float64).reshape(3, 3), np.asarray(
      dist, np.float64
  ).reshape(-1)

  def _park_martin_fit(idxs: Sequence[int]) -> tuple[np.ndarray, np.ndarray]:
    m_mat = np.zeros((3, 3), dtype=np.float64)
    a_rows = []
    for p_i in range(len(idxs)):
      for p_j in range(p_i + 1, len(idxs)):
        i, j = idxs[p_i], idxs[p_j]
        t_a = invert_se3(t_be_all[i]) @ t_be_all[j]
        t_b = t_cb_all[i] @ invert_se3(t_cb_all[j])
        ra_v = cv2.Rodrigues(t_a[:3, :3])[0].reshape(3)
        rb_v = cv2.Rodrigues(t_b[:3, :3])[0].reshape(3)
        if float(np.linalg.norm(ra_v)) < 0.08:
          continue
        m_mat += np.outer(rb_v, ra_v)
        a_rows.append((t_a[:3, :3] - np.eye(3), t_b[:3, 3], t_a[:3, 3]))
    if not a_rows:
      raise RuntimeError(
          "Insufficient rotational excitation for Park-Martin hand-eye solve."
      )
    u, _, vt = np.linalg.svd(m_mat)
    r_ec = (
        vt.T
        @ np.diag([1.0, 1.0, 1.0 if np.linalg.det(vt.T @ u.T) >= 0 else -1.0])
        @ u.T
    )
    lhs = np.vstack([row[0] for row in a_rows])
    rhs = np.concatenate([r_ec @ row[1] - row[2] for row in a_rows])
    t_ec = make_se3(r_ec, np.linalg.lstsq(lhs, rhs, rcond=None)[0])
    return t_ec, average_se3([t_be_all[i] @ t_ec @ t_cb_all[i] for i in idxs])

  def _linear_fit(idxs: Sequence[int]) -> tuple[np.ndarray, np.ndarray]:
    he_fn = getattr(cv2, "calibrateHandEye", None)
    if he_fn is None:
      return _park_martin_fit(idxs)
    rg = [t_be_all[i][:3, :3] for i in idxs]
    tg = [t_be_all[i][:3, 3:4] for i in idxs]
    rt = [t_cb_all[i][:3, :3] for i in idxs]
    tt = [t_cb_all[i][:3, 3:4] for i in idxs]
    best = None
    for m in (
        cv2.CALIB_HAND_EYE_PARK,
        cv2.CALIB_HAND_EYE_TSAI,
        cv2.CALIB_HAND_EYE_DANIILIDIS,
    ):
      try:
        r_ec, t_ec_v = he_fn(rg, tg, rt, tt, method=m)
      except cv2.error:
        continue
      if not (np.all(np.isfinite(r_ec)) and np.all(np.isfinite(t_ec_v))):
        continue
      ec = make_se3(r_ec, t_ec_v)
      bbs = [t_be_all[i] @ ec @ t_cb_all[i] for i in idxs]
      bb = average_se3(bbs)
      sc = float(np.mean([np.linalg.norm(b[:3, 3] - bb[:3, 3]) for b in bbs]))
      if best is None or sc < best[0]:
        best = (sc, ec, bb)
    if best is None:
      return _park_martin_fit(idxs)
    return best[1], best[2]

  all_i = list(range(len(t_be_all)))
  t_ec, t_bb = _linear_fit(all_i)
  errs = np.array([
      np.linalg.norm((t_be_all[i] @ t_ec @ t_cb_all[i])[:3, 3] - t_bb[:3, 3])
      for i in all_i
  ])
  med = float(np.median(errs))
  thr = max(0.005, med + 3.0 * 1.4826 * float(np.median(np.abs(errs - med))))
  inliers = [i for i in all_i if errs[i] <= thr]
  if 4 <= len(inliers) < len(all_i):
    t_ec, t_bb = _linear_fit(inliers)
  else:
    inliers = all_i

  t_be_in, det_in = [t_be_all[i] for i in inliers], [
      det_all[i] for i in inliers
  ]
  if refine_reproj:
    x_opt = _gauss_newton_lm(
        lambda x: _hand_eye_residuals(
            x, t_be_in, det_in, all_obj, k, d_vec, t_ec, t_bb
        ),
        np.zeros(12),
    )
    t_ec, t_bb = t_ec @ se3_exp(x_opt[:6]), t_bb @ se3_exp(x_opt[6:12])

  r_fin = _hand_eye_residuals(
      np.zeros(12), t_be_in, det_in, all_obj, k, d_vec, t_ec, t_bb
  )
  out: dict[str, Any] = {
      "T_ee_cam": t_ec,
      "T_base_board": t_bb,
      "reproj_rmse_px": float(np.sqrt(np.mean(r_fin * r_fin) * 2.0)),
      "board_pos_std_mm": float(
          np.std([
              np.linalg.norm(
                  (t_be_in[j] @ t_ec @ det_in[j].t_cam_board)[:3, 3]
                  - t_bb[:3, 3]
              )
              for j in range(len(inliers))
          ])
          * 1000.0
      ),
      "inlier_indices": [valid_idx[i] for i in inliers],
      "n_inliers": len(inliers),
      "n_total": len(valid_idx),
      "kinematics_gate": check_kinematics_consistency(
          t_be_in, [d.t_cam_board for d in det_in]
      ),
  }
  if t_ee_cam_prior is not None:
    p_ec = np.asarray(t_ee_cam_prior, np.float64).reshape(4, 4)
    p_bb = average_se3(
        [t_be_in[j] @ p_ec @ det_in[j].t_cam_board for j in range(len(inliers))]
    )
    rp = _hand_eye_residuals(
        np.zeros(12), t_be_in, det_in, all_obj, k, d_vec, p_ec, p_bb
    )
    out["T_base_board_prior"] = p_bb
    out["prior_reproj_rmse_px"] = float(np.sqrt(np.mean(rp * rp) * 2.0))
    out["delta_vs_prior_mm"], out["delta_vs_prior_deg"] = pose_delta_mm_deg(
        t_ec, p_ec
    )
  return out


def bootstrap_hand_eye_uncertainty(
    t_be_list: Sequence[np.ndarray],
    detections: Sequence[DetectionResult],
    spec: CharucoBoardSpec,
    k_mat: np.ndarray,
    dist: np.ndarray,
    *,
    n_boot: int = 25,
    seed: int = 0,
) -> dict[str, float]:
  valid = [i for i, d in enumerate(detections) if d.t_cam_board is not None]
  if len(valid) < 5:
    return {
        "trans_std_mm": float("nan"),
        "rot_std_deg": float("nan"),
        "n_boot": 0,
    }
  rng, ecs = np.random.default_rng(seed), []
  for _ in range(n_boot):
    pick = rng.choice(valid, size=len(valid), replace=True)
    if len(set(pick.tolist())) < 4:
      continue
    try:
      ecs.append(
          solve_eye_in_hand(
              [t_be_list[i] for i in pick],
              [detections[i] for i in pick],
              spec,
              k_mat,
              dist,
              refine_reproj=False,
          )["T_ee_cam"]
      )
    except Exception:  # pylint: disable=broad-exception-caught
      continue
  if len(ecs) < 3:
    return {
        "trans_std_mm": float("nan"),
        "rot_std_deg": float("nan"),
        "n_boot": len(ecs),
    }
  mean_ec = average_se3(ecs)
  deltas = [pose_delta_mm_deg(t, mean_ec) for t in ecs]
  return {
      "trans_std_mm": float(np.std([x[0] for x in deltas])),
      "rot_std_deg": float(np.std([x[1] for x in deltas])),
      "n_boot": len(ecs),
  }


def solve_world_camera(
    t_cb_samples: Sequence[np.ndarray], t_base_board: np.ndarray | None = None
) -> dict[str, Any]:
  if not t_cb_samples:
    raise ValueError("No valid board detections for world camera.")
  t_cb = average_se3(t_cb_samples)
  out: dict[str, Any] = {
      "T_cam_board": t_cb,
      "n_frames": len(t_cb_samples),
      "pos_std_mm": float(
          np.std([np.linalg.norm(t[:3, 3] - t_cb[:3, 3]) for t in t_cb_samples])
          * 1000.0
      ),
  }
  if t_base_board is not None:
    out["T_base_cam"] = np.asarray(t_base_board, np.float64) @ invert_se3(t_cb)
  return out


def solve_camera_pair(
    t_a_list: Sequence[np.ndarray], t_b_list: Sequence[np.ndarray]
) -> np.ndarray:
  return average_se3([a @ invert_se3(b) for a, b in zip(t_a_list, t_b_list)])


def solve_tabletop_plane(
    t_base_board: np.ndarray, board_thickness_mm: float = 0.0
) -> dict[str, Any]:
  n = np.asarray(t_base_board[:3, 2], np.float64).copy()
  n /= max(float(np.linalg.norm(n)), 1e-12)
  if n[2] < 0.0:
    n = -n
  p_tbl = (
      np.asarray(t_base_board[:3, 3], np.float64)
      - (board_thickness_mm * 1e-3) * n
  )
  tilt = math.degrees(math.acos(float(np.clip(n[2], -1.0, 1.0))))
  return {
      "normal_base": n,
      "table_z_m": float(p_tbl[2]),
      "board_z_m": float(t_base_board[2, 3]),
      "board_thickness_mm": float(board_thickness_mm),
      "tilt_deg": tilt,
      "status": "WARN" if tilt > 2.0 else "OK",
  }


def solve_bimanual_base_transform(
    t_base_a_board: np.ndarray, t_base_b_board: np.ndarray
) -> np.ndarray:
  return np.asarray(t_base_a_board, np.float64) @ invert_se3(
      np.asarray(t_base_b_board, np.float64)
  )


def solve_depth_calibration(
    depth_frames_m: Sequence[np.ndarray],
    detections: Sequence[DetectionResult],
    spec: CharucoBoardSpec,
    k_mat: np.ndarray,
    dist: np.ndarray,
) -> dict[str, Any]:
  all_obj = spec.corner_obj_points()
  zt_l, zm_l = [], []
  for depth, det in zip(depth_frames_m, detections):
    if det.t_cam_board is None or det.n_corners < 6:
      continue
    h, w = depth.shape[:2]
    obj = all_obj[det.corner_ids]
    pts_c = (det.t_cam_board[:3, :3] @ obj.T).T + det.t_cam_board[:3, 3]
    rv, tv = rvec_tvec_from_se3(det.t_cam_board)
    uv = np.round(
        cv2.projectPoints(obj, rv, tv, k_mat, dist)[0].reshape(-1, 2)
    ).astype(int)
    for (u, v), zt in zip(uv, pts_c[:, 2]):
      if 2 <= u < w - 2 and 2 <= v < h - 2 and zt > 0.05:
        patch = depth[v - 2 : v + 3, u - 2 : u + 3]
        val = patch[np.isfinite(patch) & (patch > 0.05) & (patch < 5.0)]
        if val.size >= 5:
          zt_l.append(float(zt))
          zm_l.append(float(np.median(val)))
  if len(zt_l) < 10:
    return {"status": "SKIP", "n_samples": len(zt_l)}
  zt, zm = np.asarray(zt_l), np.asarray(zm_l)
  slope, bias = np.linalg.lstsq(
      np.column_stack([zt, np.ones_like(zt)]), zm, rcond=None
  )[0]
  return {
      "status": "OK" if abs(bias) * 1000.0 < 15.0 else "WARN",
      "scale": float(slope),
      "bias_mm": float(bias * 1000.0),
      "noise_std_mm": float(np.std((zm - (slope * zt + bias)) * 1000.0)),
      "n_samples": int(zt.size),
  }


def solve_latency(
    t_proprio: np.ndarray,
    q_proprio: np.ndarray,
    t_vis: np.ndarray,
    vis_signal: np.ndarray,
    *,
    max_lag_s: float = 0.35,
    dt_grid_s: float = 0.005,
    min_r: float = 0.60,
) -> dict[str, Any]:
  tp, qp = validate_finite_array(
      t_proprio, "t_proprio", ndim=1
  ), validate_finite_array(q_proprio, "q_proprio")
  tv, vs = validate_finite_array(t_vis, "t_vis", ndim=1), validate_finite_array(
      vis_signal, "vis_signal"
  )
  t0, t1 = max(float(tp[0]), float(tv[0])), min(float(tp[-1]), float(tv[-1]))
  if tp.size < 10 or tv.size < 10 or t1 - t0 < 1.5:
    return {
        "status": "INCONCLUSIVE",
        "reason": "insufficient overlap",
        "r": 0.0,
    }
  grid = np.arange(t0, t1, dt_grid_s)
  qp2 = qp[:, None] if qp.ndim == 1 else qp
  vs2 = vs[:, None] if vs.ndim == 1 else vs
  dq = np.linalg.norm(
      np.gradient(
          np.column_stack(
              [np.interp(grid, tp, qp2[:, j]) for j in range(qp2.shape[1])]
          ),
          dt_grid_s,
          axis=0,
      ),
      axis=1,
  )
  dv = np.linalg.norm(
      np.gradient(
          np.column_stack(
              [np.interp(grid, tv, vs2[:, j]) for j in range(vs2.shape[1])]
          ),
          dt_grid_s,
          axis=0,
      ),
      axis=1,
  )
  # Zero-phase symmetric smoothing reduces 30 Hz staircase noise without shifting lag.
  kern = np.array([1.0, 4.0, 6.0, 4.0, 1.0], dtype=np.float64) / 16.0
  if dq.size >= kern.size:
    dq = np.convolve(dq, kern, mode="same")
    dv = np.convolve(dv, kern, mode="same")
  pad = max(2, int(round(0.05 / dt_grid_s)))
  a, b = dq[pad:-pad] - np.mean(dq[pad:-pad]), dv[pad:-pad] - np.mean(
      dv[pad:-pad]
  )
  ms = min(int(round(max_lag_s / dt_grid_s)), len(a) // 3)
  rs = []
  for s in range(-ms, ms + 1):
    aa, bb = (a[: len(a) - s], b[s:]) if s >= 0 else (a[-s:], b[: len(b) + s])
    den = float(np.linalg.norm(aa) * np.linalg.norm(bb))
    rs.append((s, float(np.dot(aa, bb) / den) if den > 1e-12 else 0.0))
  best_i = int(np.argmax([r for _, r in rs]))
  best_s, best_r = rs[best_i]
  lag_s = best_s * dt_grid_s
  if 0 < best_i < len(rs) - 1:
    y0, y1, y2 = rs[best_i - 1][1], rs[best_i][1], rs[best_i + 1][1]
    if abs(y0 - 2.0 * y1 + y2) > 1e-12:
      lag_s += 0.5 * (y0 - y2) / (y0 - 2.0 * y1 + y2) * dt_grid_s
  status = (
      "INCONCLUSIVE"
      if best_r < min_r
      else ("WARN" if (lag_s < -0.005 or lag_s > 0.15) else "OK")
  )
  return {
      "latency_ms": float(lag_s * 1000.0),
      "latency_s": float(lag_s),
      "r": float(best_r),
      "status": status,
  }


def solve_repeatability(t_cb_samples: Sequence[np.ndarray]) -> dict[str, Any]:
  if len(t_cb_samples) < 2:
    return {"status": "SKIP", "n_samples": len(t_cb_samples)}
  deltas = [
      pose_delta_mm_deg(t, average_se3(t_cb_samples)) for t in t_cb_samples
  ]
  mx_mm, mx_deg = max(d[0] for d in deltas), max(d[1] for d in deltas)
  return {
      "n_samples": len(t_cb_samples),
      "pos_std_mm": float(np.std([d[0] for d in deltas])),
      "pos_max_mm": float(mx_mm),
      "rot_max_deg": float(mx_deg),
      "status": "WARN" if (mx_mm > 3.0 or mx_deg > 1.0) else "OK",
  }


# --- Gated Joint Zero-Offset Refinement & Joint MAP Solver ---


@dataclass(frozen=True)
class CalibrationPriors:
  """Physical 1-sigma priors for joint MAP eye-in-hand + offset calibration."""

  pixel_sigma_px: float = 0.75
  # Unified default across arms; override per-joint only with measured spreads.
  joint_offset_sigma_deg: float | tuple[float, ...] = 2.0
  cad_ee_cam_pos_sigma_mm: float = 8.0
  cad_ee_cam_rot_sigma_deg: float = 2.0
  # Variance floor prevents wireframe overconfidence from mesh mismatch or
  # correlated points along the same silhouette edge.
  wireframe_pos_floor_mm: float = 1.5
  wireframe_rot_floor_deg: float = 0.5
  ee_cam_info: np.ndarray | None = None

  def __post_init__(self) -> None:
    for name in (
        "pixel_sigma_px",
        "cad_ee_cam_pos_sigma_mm",
        "cad_ee_cam_rot_sigma_deg",
        "wireframe_pos_floor_mm",
        "wireframe_rot_floor_deg",
    ):
      val = float(getattr(self, name))
      if not (math.isfinite(val) and val > 0.0):
        raise ValueError(f"{name} must be positive finite, got {val!r}.")
    if isinstance(self.joint_offset_sigma_deg, (int, float)):
      val = float(self.joint_offset_sigma_deg)
      if not (math.isfinite(val) and val > 0.0):
        raise ValueError(
            f"joint_offset_sigma_deg must be positive finite, got {val!r}."
        )
    else:
      arr = tuple(float(v) for v in self.joint_offset_sigma_deg)
      if not arr or not all(math.isfinite(v) and v > 0.0 for v in arr):
        raise ValueError(
            "joint_offset_sigma_deg sequence must be non-empty positive finite."
        )
      object.__setattr__(self, "joint_offset_sigma_deg", arr)
    if self.ee_cam_info is not None:
      mat = validate_finite_array(self.ee_cam_info, "ee_cam_info", ndim=2)
      if mat.shape != (6, 6):
        raise ValueError(
            f"ee_cam_info must have shape (6, 6), got {mat.shape}."
        )

  def joint_sigma_rad(self, dof: int) -> np.ndarray:
    if isinstance(self.joint_offset_sigma_deg, (int, float)):
      return np.full(
          dof, math.radians(float(self.joint_offset_sigma_deg)), dtype=np.float64
      )
    vals = np.asarray(self.joint_offset_sigma_deg, dtype=np.float64)
    if vals.size != dof:
      raise ValueError(
          f"joint_offset_sigma_deg length {vals.size} != arm dof {dof}."
      )
    return np.deg2rad(vals)

  def to_dict(self) -> dict[str, Any]:
    out: dict[str, Any] = {
        "pixel_sigma_px": float(self.pixel_sigma_px),
        "joint_offset_sigma_deg": (
            float(self.joint_offset_sigma_deg)
            if isinstance(self.joint_offset_sigma_deg, (int, float))
            else list(self.joint_offset_sigma_deg)
        ),
        "cad_ee_cam_pos_sigma_mm": float(self.cad_ee_cam_pos_sigma_mm),
        "cad_ee_cam_rot_sigma_deg": float(self.cad_ee_cam_rot_sigma_deg),
        "wireframe_pos_floor_mm": float(self.wireframe_pos_floor_mm),
        "wireframe_rot_floor_deg": float(self.wireframe_rot_floor_deg),
    }
    return out

  @classmethod
  def from_dict(cls, data: Mapping[str, Any]) -> CalibrationPriors:
    raw_q = data.get("joint_offset_sigma_deg", 2.0)
    q_sig: float | tuple[float, ...] = (
        tuple(float(v) for v in raw_q)
        if isinstance(raw_q, Sequence) and not isinstance(raw_q, (str, bytes))
        else float(raw_q)
    )
    return cls(
        pixel_sigma_px=float(data.get("pixel_sigma_px", 0.75)),
        joint_offset_sigma_deg=q_sig,
        cad_ee_cam_pos_sigma_mm=float(
            data.get("cad_ee_cam_pos_sigma_mm", 8.0)
        ),
        cad_ee_cam_rot_sigma_deg=float(
            data.get("cad_ee_cam_rot_sigma_deg", 2.0)
        ),
        wireframe_pos_floor_mm=float(data.get("wireframe_pos_floor_mm", 1.5)),
        wireframe_rot_floor_deg=float(data.get("wireframe_rot_floor_deg", 0.5)),
    )


def _cauchy_res(r: np.ndarray, delta: float) -> np.ndarray:
  """Redescending Cauchy residual: `0.5 * out^2 = 0.5 * d^2 * log(1 + (r/d)^2)`."""
  d = max(float(delta), 1e-9)
  s2 = (r / d) ** 2
  safe_s2 = np.where(s2 < 1e-8, 1.0, s2)
  scale = np.where(
      s2 < 1e-8, 1.0 - 0.25 * s2, np.sqrt(np.log1p(safe_s2) / safe_s2)
  )
  return r * scale


def _ee_cam_sqrt_info(priors: CalibrationPriors) -> np.ndarray:
  """Builds camera-frame `(6, 6)` square-root prior information matrix."""
  cad_rot = math.radians(priors.cad_ee_cam_rot_sigma_deg)
  cad_pos = priors.cad_ee_cam_pos_sigma_mm * 1e-3
  cad_cov = np.diag([cad_rot * cad_rot] * 3 + [cad_pos * cad_pos] * 3)
  if priors.ee_cam_info is not None:
    info_raw = np.asarray(priors.ee_cam_info, dtype=np.float64).reshape(6, 6)
    info_raw = 0.5 * (info_raw + info_raw.T)
    cad_info = np.diag(
        [1.0 / (cad_rot * cad_rot)] * 3 + [1.0 / (cad_pos * cad_pos)] * 3
    )
    cov_raw = np.linalg.pinv(info_raw + cad_info)
    cov_raw = 0.5 * (cov_raw + cov_raw.T)
    wf_rot = math.radians(priors.wireframe_rot_floor_deg)
    wf_pos = priors.wireframe_pos_floor_mm * 1e-3
    cov_ec = cov_raw + np.diag([wf_rot * wf_rot] * 3 + [wf_pos * wf_pos] * 3)
  else:
    cov_ec = cad_cov
  cov_ec = 0.5 * (cov_ec + cov_ec.T)
  info_ec = np.linalg.pinv(cov_ec)
  info_ec = 0.5 * (info_ec + info_ec.T)
  eigvals, eigvecs = np.linalg.eigh(info_ec)
  return np.diag(np.sqrt(np.maximum(eigvals, 0.0))) @ eigvecs.T


def solve_joint_map(
    fk_fn: Callable[[np.ndarray], np.ndarray],
    q_samples: Sequence[np.ndarray],
    detections: Sequence[DetectionResult],
    spec: CharucoBoardSpec,
    k_mat: np.ndarray,
    dist: np.ndarray,
    t_ec_init: np.ndarray,
    t_bb_init: np.ndarray,
    *,
    t_ec_prior: np.ndarray | None = None,
    priors: CalibrationPriors | None = None,
    max_iters: int = 40,
    dq_init: np.ndarray | None = None,
    compute_cov: bool = True,
) -> dict[str, Any]:
  """Jointly optimizes `(T_ee_cam, T_base_board, dq)` with physical priors.

  Uses smooth redescending Cauchy weighting on 2D corner pixel residuals across
  all provided views (so gross glitches drop near zero gradient without
  discarding clean high-wrist-angle poses) and exact quadratic Gaussian priors
  on `dq` and `T_ee_cam` (with no prior on `T_base_board`).
  """
  pr = CalibrationPriors() if priors is None else priors
  q_arr = [np.asarray(q, dtype=np.float64) for q in q_samples]
  n_v, dof = len(q_arr), (int(q_arr[0].size) if q_arr else 0)
  if n_v < 4 or dof < 1:
    raise ValueError(f"Need >= 4 views and >= 1 DoF for MAP fit, got {n_v}.")
  all_obj = spec.corner_obj_points()
  k = np.asarray(k_mat, dtype=np.float64).reshape(3, 3)
  d_v = np.asarray(dist, dtype=np.float64).reshape(-1)
  t_ec0 = np.asarray(t_ec_init, dtype=np.float64).reshape(4, 4)
  t_bb0 = np.asarray(t_bb_init, dtype=np.float64).reshape(4, 4)
  t_ec_p = (
      np.asarray(t_ec_prior, dtype=np.float64).reshape(4, 4)
      if t_ec_prior is not None
      else None
  )
  sqrt_info_ec = _ee_cam_sqrt_info(pr) if t_ec_p is not None else None
  inv_t_ec_p = invert_se3(t_ec_p) if t_ec_p is not None else None
  sig_q_rad = pr.joint_sigma_rad(dof)
  pix_sig = pr.pixel_sigma_px
  h_delta_norm = max(2.0, 1.5 * pix_sig) / pix_sig
  n_dim = 12 + dof

  def _res(x: np.ndarray) -> np.ndarray:
    dq = x[12:n_dim]
    r_px = _hand_eye_residuals(
        x[:12],
        [fk_fn(q + dq) for q in q_arr],
        detections,
        all_obj,
        k,
        d_v,
        t_ec0,
        t_bb0,
    )
    parts = [_cauchy_res(r_px / pix_sig, h_delta_norm), dq / sig_q_rad]
    if sqrt_info_ec is not None and inv_t_ec_p is not None:
      t_ec_cur = t_ec0 @ se3_exp(x[:6])
      rv_e, tv_e = rvec_tvec_from_se3(inv_t_ec_p @ t_ec_cur)
      parts.append(sqrt_info_ec @ np.concatenate([rv_e, tv_e]))
    return np.concatenate(parts)

  x0 = np.zeros(n_dim, dtype=np.float64)
  if dq_init is not None:
    x0[12:n_dim] = np.asarray(dq_init, dtype=np.float64).reshape(-1)[:dof]
  x_opt = _gauss_newton_lm(_res, x0, max_iters=max_iters)
  t_ec_out = t_ec0 @ se3_exp(x_opt[:6])
  t_bb_out = t_bb0 @ se3_exp(x_opt[6:12])
  dq_out = x_opt[12:n_dim].copy()
  if not compute_cov:
    return {
        "accepted": True,
        "T_ee_cam": t_ec_out,
        "T_base_board": t_bb_out,
        "dq_rad": dq_out,
    }

  # Linearized posterior covariance from full stacked Jacobian `H = J^T J`.
  r_opt = _res(x_opt)
  eps = 1e-6
  j_mat = np.column_stack(
      [(_res(x_opt + np.eye(n_dim)[c] * eps) - r_opt) / eps for c in range(n_dim)]
  )
  h_mat = j_mat.T @ j_mat
  h_mat = 0.5 * (h_mat + h_mat.T)
  cov_post = np.linalg.pinv(h_mat)
  cov_post = 0.5 * (cov_post + cov_post.T)
  eig_c = np.maximum(np.diag(cov_post), 0.0)
  ec_rot_std_deg = math.degrees(math.sqrt(float(np.sum(eig_c[:3]))))
  ec_pos_std_mm = 1000.0 * math.sqrt(float(np.sum(eig_c[3:6])))
  dq_std_rad = np.sqrt(eig_c[12:n_dim])
  ident_frac = np.clip(1.0 - (dq_std_rad / sig_q_rad) ** 2, 0.0, 1.0)

  t_bes_post = [fk_fn(q + dq_out) for q in q_arr]
  r_raw_all = _hand_eye_residuals(
      np.zeros(12), t_bes_post, detections, all_obj, k, d_v, t_ec_out, t_bb_out
  )
  # Slice the single r_raw_all vector per pose (2 coords per detected corner).
  pose_slices: list[np.ndarray] = []
  pose_rmses: list[float] = []
  off = 0
  for det_i in detections:
    m_i = 2 * int(det_i.n_corners) if det_i.n_corners > 0 else 0
    ri = r_raw_all[off : off + m_i]
    off += m_i
    pose_slices.append(ri)
    pose_rmses.append(
        float(np.sqrt(np.mean(ri * ri) * 2.0)) if ri.size else float("nan")
    )
  # Robust overall pixel RMSE excluding gross glitches (> max(5 px, 3*MAD)).
  pm = np.asarray(pose_rmses, dtype=np.float64)
  fin = np.isfinite(pm)
  if np.any(fin):
    med = float(np.median(pm[fin]))
    thr = max(5.0, med + 3.0 * 1.4826 * float(np.median(np.abs(pm[fin] - med))))
    in_mask = fin & (pm <= thr)
    inliers = [int(i) for i in np.flatnonzero(in_mask)]
  else:
    inliers = list(range(n_v))
  r_in_parts = [pose_slices[i] for i in inliers if pose_slices[i].size]
  r_in = np.concatenate(r_in_parts) if r_in_parts else np.zeros(0)
  rmse_in = (
      float(np.sqrt(np.mean(r_in * r_in) * 2.0)) if r_in.size else float("nan")
  )
  rmse_all = (
      float(np.sqrt(np.mean(r_raw_all * r_raw_all) * 2.0))
      if r_raw_all.size
      else float("nan")
  )
  prior_src = (
      "wireframe"
      if (t_ec_p is not None and pr.ee_cam_info is not None)
      else ("cad" if t_ec_p is not None else "none")
  )
  max_abs_dq = 0.15
  finite_ok = bool(
      np.all(np.isfinite(t_ec_out))
      and np.all(np.isfinite(t_bb_out))
      and np.all(np.isfinite(dq_out))
  )
  bound_ok = bool(finite_ok and np.max(np.abs(dq_out)) <= max_abs_dq)
  accepted = bool(finite_ok and bound_ok)
  if accepted:
    reason = (
        f"joint MAP with {prior_src} T_ee_cam prior + joint priors"
        f" ({len(inliers)}/{n_v} poses <= glitch threshold)"
    )
  elif not finite_ok:
    reason = "rejected non-finite joint MAP solution"
  else:
    reason = (
        f"rejected joint MAP solution (|dq| max={float(np.max(np.abs(dq_out))):.3f}"
        f" rad > {max_abs_dq:.2f} rad)"
    )
  return {
      "accepted": accepted,
      "T_ee_cam": t_ec_out,
      "T_base_board": t_bb_out,
      "dq_rad": dq_out,
      "dq_std_deg": np.rad2deg(dq_std_rad),
      "dq_prior_sigma_deg": np.rad2deg(sig_q_rad),
      "identifiability_frac": ident_frac,
      "ec_pos_std_mm": ec_pos_std_mm,
      "ec_rot_std_deg": ec_rot_std_deg,
      "reproj_rmse_px": rmse_in,
      "reproj_rmse_all_px": rmse_all,
      "per_pose_rmse_px": pose_rmses,
      "inlier_indices": inliers,
      "n_inliers": len(inliers),
      "n_total": n_v,
      "ee_cam_prior_source": prior_src,
      "active_joints": list(range(dof)),
      "reason": reason,
  }


def compute_map_loocv(
    fk_fn: Callable[[np.ndarray], np.ndarray],
    q_samples: Sequence[np.ndarray],
    detections: Sequence[DetectionResult],
    spec: CharucoBoardSpec,
    k_mat: np.ndarray,
    dist: np.ndarray,
    t_ec_init: np.ndarray,
    t_bb_init: np.ndarray,
    *,
    t_ec_prior: np.ndarray | None = None,
    priors: CalibrationPriors | None = None,
    max_iters: int = 6,
    dq_init: np.ndarray | None = None,
) -> dict[str, Any]:
  """Leave-one-out CV for `solve_joint_map` (keeps `N - 1` train poses/fold)."""
  n_v = len(q_samples)
  if n_v < 5:
    return {
        "n_folds": 0,
        "per_pose_px": [],
        "mean_px": float("nan"),
        "median_px": float("nan"),
        "max_px": float("nan"),
        "capped_mean_px": float("nan"),
    }
  all_obj = spec.corner_obj_points()
  k = np.asarray(k_mat, dtype=np.float64).reshape(3, 3)
  d_v = np.asarray(dist, dtype=np.float64).reshape(-1)
  if dq_init is None:
    m_full = solve_joint_map(
        fk_fn,
        q_samples,
        detections,
        spec,
        k,
        d_v,
        t_ec_init,
        t_bb_init,
        t_ec_prior=t_ec_prior,
        priors=priors,
        max_iters=20,
        compute_cov=False,
    )
    ws_ec, ws_bb, ws_dq = m_full["T_ee_cam"], m_full["T_base_board"], m_full["dq_rad"]
  else:
    ws_ec, ws_bb, ws_dq = t_ec_init, t_bb_init, dq_init
  errs: list[float] = []
  for hi in range(n_v):
    tr = [i for i in range(n_v) if i != hi]
    m_i = solve_joint_map(
        fk_fn,
        [q_samples[i] for i in tr],
        [detections[i] for i in tr],
        spec,
        k,
        d_v,
        ws_ec,
        ws_bb,
        t_ec_prior=t_ec_prior,
        priors=priors,
        max_iters=max_iters,
        dq_init=ws_dq,
        compute_cov=False,
    )
    ri = _hand_eye_residuals(
        np.zeros(12),
        [fk_fn(np.asarray(q_samples[hi], np.float64) + m_i["dq_rad"])],
        [detections[hi]],
        all_obj,
        k,
        d_v,
        m_i["T_ee_cam"],
        m_i["T_base_board"],
    )
    errs.append(
        float(np.sqrt(np.mean(ri * ri) * 2.0)) if ri.size else float("nan")
    )
  arr = np.asarray(errs, dtype=np.float64)
  fin = arr[np.isfinite(arr)]
  return {
      "n_folds": int(fin.size),
      "per_pose_px": errs,
      "mean_px": float(np.mean(fin)) if fin.size else float("nan"),
      "median_px": float(np.median(fin)) if fin.size else float("nan"),
      "max_px": float(np.max(fin)) if fin.size else float("nan"),
      "capped_mean_px": (
          float(np.mean(np.minimum(fin, 10.0))) if fin.size else float("nan")
      ),
  }


def select_pixel_sigma_loocv(
    fk_fn: Callable[[np.ndarray], np.ndarray],
    q_samples: Sequence[np.ndarray],
    detections: Sequence[DetectionResult],
    spec: CharucoBoardSpec,
    k_mat: np.ndarray,
    dist: np.ndarray,
    t_ec_init: np.ndarray,
    t_bb_init: np.ndarray,
    *,
    t_ec_prior: np.ndarray | None = None,
    base_priors: CalibrationPriors | None = None,
    candidates_px: Sequence[float] = (0.75, 1.5, 2.0, 3.0),
) -> tuple[CalibrationPriors, dict[str, Any]]:
  """Selects `pixel_sigma_px` by capped-mean LOOCV error (glitch-safe)."""
  bp = CalibrationPriors() if base_priors is None else base_priors
  best_priors = bp
  best_cv: dict[str, Any] = {}
  best_score = float("inf")
  table: list[dict[str, Any]] = []
  ws_ec, ws_bb, ws_dq = t_ec_init, t_bb_init, None
  for idx_c, sig in enumerate(candidates_px):
    pr = replace(bp, pixel_sigma_px=float(sig))
    m_full = solve_joint_map(
        fk_fn,
        q_samples,
        detections,
        spec,
        k_mat,
        dist,
        ws_ec,
        ws_bb,
        t_ec_prior=t_ec_prior,
        priors=pr,
        max_iters=(20 if idx_c == 0 else 10),
        dq_init=ws_dq,
        compute_cov=False,
    )
    ws_ec, ws_bb, ws_dq = (
        m_full["T_ee_cam"],
        m_full["T_base_board"],
        m_full["dq_rad"],
    )
    cv = compute_map_loocv(
        fk_fn,
        q_samples,
        detections,
        spec,
        k_mat,
        dist,
        ws_ec,
        ws_bb,
        t_ec_prior=t_ec_prior,
        priors=pr,
        dq_init=ws_dq,
    )
    score = float(cv["capped_mean_px"])
    table.append({
        "pixel_sigma_px": float(sig),
        "mean_px": cv["mean_px"],
        "median_px": cv["median_px"],
        "max_px": cv["max_px"],
        "capped_mean_px": score,
    })
    if math.isfinite(score) and score < best_score:
      best_score = score
      best_priors = pr
      best_cv = cv
  return best_priors, {
      **best_cv,
      "selected_pixel_sigma_px": float(best_priors.pixel_sigma_px),
      "candidates": table,
  }


def solve_joint_zero_offsets(
    fk_fn: Callable[[np.ndarray], np.ndarray],
    q_samples: Sequence[np.ndarray],
    detections: Sequence[DetectionResult],
    spec: CharucoBoardSpec,
    k_mat: np.ndarray,
    dist: np.ndarray,
    t_ec0: np.ndarray,
    t_bb0: np.ndarray,
    *,
    max_vif: float = 30.0,
    min_cv_gain_px: float = 0.05,
    max_abs_dq: float = 0.15,
    pin_ee_cam: bool = False,
) -> dict[str, Any]:
  q_arr = [np.asarray(q, dtype=np.float64) for q in q_samples]
  n_v, dof = len(q_arr), (int(q_arr[0].size) if q_arr else 0)
  if n_v < 6 or dof < 3:
    return {
        "accepted": False,
        "dq_rad": np.zeros(dof),
        "active_joints": [],
        "reason": "need >=6 views & >=3 DoF",
    }
  all_obj = spec.corner_obj_points()
  k, d_v = np.asarray(k_mat, np.float64).reshape(3, 3), np.asarray(
      dist, np.float64
  ).reshape(-1)
  # When `T_ee_cam` is pinned (e.g. from end-effector wireframe fit), the last
  # wrist joint (`dof - 1`) is identifiable; otherwise pin both chain endpoints.
  base_dim = 6 if pin_ee_cam else 12
  active = list(range(1, dof if pin_ee_cam else dof - 1))

  def _res(
      x: np.ndarray, idxs: Sequence[int], act: Sequence[int]
  ) -> np.ndarray:
    dq = np.zeros(dof)
    for ki, ji in enumerate(act):
      dq[ji] = x[base_dim + ki]
    x_pose = np.concatenate([np.zeros(6), x[:6]]) if pin_ee_cam else x[:12]
    return _hand_eye_residuals(
        x_pose,
        [fk_fn(q_arr[i] + dq) for i in idxs],
        [detections[i] for i in idxs],
        all_obj,
        k,
        d_v,
        t_ec0,
        t_bb0,
    )

  all_i = list(range(n_v))
  while active:
    np_dim = base_dim + len(active)
    r0 = _res(np.zeros(np_dim), all_i, active)
    j_mat = np.column_stack([
        (_res(np.eye(np_dim)[c] * 1e-5, all_i, active) - r0) / 1e-5
        for c in range(np_dim)
    ])
    cnorm = np.linalg.norm(j_mat, axis=0)
    jn = j_mat / np.maximum(cnorm, 1e-12)
    vifs = np.diag(np.linalg.pinv(jn.T @ jn + 1e-9 * np.eye(np_dim)))[base_dim:]
    worst = int(np.argmax(vifs))
    if float(vifs[worst]) > max_vif or float(cnorm[base_dim + worst]) < 1.0:
      active.pop(worst)
    else:
      break
  if not active:
    return {
        "accepted": False,
        "dq_rad": np.zeros(dof),
        "active_joints": [],
        "reason": (
            "skipped — sweep poses could not separate joint offsets from camera"
            " mount tilt"
        ),
    }

  n_folds = min(4, n_v)
  r_errs, d_errs = [], []
  for f in range(n_folds):
    vi, ti = [i for i in all_i if i % n_folds == f], [
        i for i in all_i if i % n_folds != f
    ]
    if len(ti) < 4:
      continue
    r_errs.append(
        _res(
            _gauss_newton_lm(lambda x: _res(x, ti, []), np.zeros(base_dim), 15),
            vi,
            [],
        )
    )
    d_errs.append(
        _res(
            _gauss_newton_lm(
                lambda x: _res(x, ti, active),
                np.zeros(base_dim + len(active)),
                15,
            ),
            vi,
            active,
        )
    )
  cv_r = float(np.sqrt(np.mean(np.concatenate(r_errs) ** 2) * 2.0))
  cv_d = float(np.sqrt(np.mean(np.concatenate(d_errs) ** 2) * 2.0))
  xf = _gauss_newton_lm(
      lambda x: _res(x, all_i, active), np.zeros(base_dim + len(active)), 25
  )
  dq_f = np.zeros(dof)
  for ki, ji in enumerate(active):
    dq_f[ji] = xf[base_dim + ki]
  acc = bool(
      cv_d < cv_r - min_cv_gain_px and float(np.max(np.abs(dq_f))) <= max_abs_dq
  )
  t_ec_out = (
      t_ec0 if pin_ee_cam else (t_ec0 @ se3_exp(xf[:6]) if acc else t_ec0)
  )
  t_bb_out = (
      t_bb0 @ se3_exp(xf[:6] if pin_ee_cam else xf[6:12]) if acc else t_bb0
  )
  return {
      "accepted": acc,
      "dq_rad": dq_f if acc else np.zeros(dof),
      "active_joints": active,
      "pin_ee_cam": pin_ee_cam,
      "cv_rmse_rigid_px": cv_r,
      "cv_rmse_dq_px": cv_d,
      "T_ee_cam": t_ec_out,
      "T_base_board": t_bb_out,
      "reason": (
          f"applied — held-out error improved ({cv_r:.2f} px -> {cv_d:.2f} px)"
          if acc
          else (
              f"skipped — held-out views did not improve ({cv_d:.2f} px vs"
              f" {cv_r:.2f} px without offsets)"
          )
      ),
  }


# --- Visual Overlay (Lines Over the ChArUco Board) ---


def _safe_distortion_radius(
    dist: np.ndarray, *, safety_scale: float = 0.92, max_radius: float = 10.0
) -> float:
  """Returns the safe monotonic normalized radius `r_safe` before radial fold-back."""
  d = np.asarray(dist, dtype=np.float64).reshape(-1)
  k1 = float(d[0]) if d.size > 0 else 0.0
  k2 = float(d[1]) if d.size > 1 else 0.0
  k3 = float(d[4]) if d.size > 4 else 0.0
  k4 = float(d[5]) if d.size > 5 else 0.0
  k5 = float(d[6]) if d.size > 6 else 0.0
  k6 = float(d[7]) if d.size > 7 else 0.0

  # Radial mapping: f(r) = r * N(u) / D(u), where u = r^2.
  # Monotonicity breaks at the first positive real root of D(u) = 0 or
  # f'(r) = ((N(u) + 2*u*N'(u)) * D(u) - 2*u*N(u) * D'(u)) / D(u)^2 = 0.
  num_poly = np.poly1d([k3, k2, k1, 1.0])
  den_poly = np.poly1d([k6, k5, k4, 1.0])
  u_poly = np.poly1d([1.0, 0.0])
  deriv_num = (
      (num_poly + 2.0 * u_poly * np.polyder(num_poly)) * den_poly
      - 2.0 * u_poly * num_poly * np.polyder(den_poly)
  )

  candidates: list[float] = []
  for poly in (deriv_num, den_poly):
    if poly.order > 0:
      for root in np.roots(poly.coeffs):
        if abs(root.imag) < 1e-9 and root.real > 0.0:
          candidates.append(math.sqrt(float(root.real)))
  if not candidates:
    return max_radius
  return min(safety_scale * min(candidates), max_radius)


def _draw_projected_segment(
    img: np.ndarray,
    p0: np.ndarray,
    p1: np.ndarray,
    t_cam_board: np.ndarray,
    rv: np.ndarray,
    tv: np.ndarray,
    k_mat: np.ndarray,
    dist: np.ndarray,
    r_safe: float,
    color_bgr: tuple[int, int, int],
    thickness: int,
    *,
    n_samples: int = 32,
    min_z_m: float = 0.05,
    margin_px: float = 48.0,
) -> None:
  """Densely samples a 3D board segment and draws valid distortion-safe runs."""
  ts = np.linspace(0.0, 1.0, n_samples, dtype=np.float64)[:, None]
  pts_board = (1.0 - ts) * p0[None, :] + ts * p1[None, :]
  pts_cam = pts_board @ t_cam_board[:3, :3].T + t_cam_board[:3, 3]
  z = pts_cam[:, 2]

  in_front = z > min_z_m
  r_norm = np.full(n_samples, np.inf, dtype=np.float64)
  if np.any(in_front):
    xy_norm = pts_cam[in_front, :2] / z[in_front, None]
    r_norm[in_front] = np.hypot(xy_norm[:, 0], xy_norm[:, 1])
  valid = in_front & (r_norm < r_safe)
  if not np.any(valid):
    return

  proj_valid = cv2.projectPoints(
      pts_board[valid], rv, tv, k_mat, dist
  )[0].reshape(-1, 2)
  h, w = img.shape[:2]
  in_bounds = (
      np.all(np.isfinite(proj_valid), axis=1)
      & (proj_valid[:, 0] >= -margin_px)
      & (proj_valid[:, 0] <= w - 1 + margin_px)
      & (proj_valid[:, 1] >= -margin_px)
      & (proj_valid[:, 1] <= h - 1 + margin_px)
  )

  full_valid = np.zeros(n_samples, dtype=bool)
  full_uv = np.zeros((n_samples, 2), dtype=np.float64)
  valid_idx = np.flatnonzero(valid)
  full_valid[valid_idx] = in_bounds
  full_uv[valid_idx] = proj_valid

  padded = np.concatenate(([False], full_valid, [False]))
  edges = np.diff(padded.astype(np.int8))
  starts = np.flatnonzero(edges == 1)
  ends = np.flatnonzero(edges == -1)
  for start, end in zip(starts, ends):
    if end - start >= 2:
      poly = np.round(full_uv[start:end]).astype(np.int32)
      cv2.polylines(img, [poly], False, color_bgr, thickness, cv2.LINE_AA)


def _draw_board_lines(
    img: np.ndarray,
    t_cam_board: np.ndarray,
    spec: CharucoBoardSpec,
    k_mat: np.ndarray,
    dist: np.ndarray,
    *,
    color_bgr: tuple[int, int, int] = (0, 255, 120),
    draw_grid: bool = True,
    draw_axes: bool = True,
    thickness: int = 2,
) -> None:
  """Projects ChArUco board boundary, grid lines, and XYZ axes onto `img`."""
  bw, bh = spec.physical_size_m
  sx, sy = bw / spec.squares_x, bh / spec.squares_y
  t_cb = np.asarray(t_cam_board, dtype=np.float64).reshape(4, 4)
  rv, tv = rvec_tvec_from_se3(t_cb)
  k = np.asarray(k_mat, dtype=np.float64).reshape(3, 3)
  d = np.asarray(dist, dtype=np.float64).reshape(-1)
  r_safe = _safe_distortion_radius(d)

  corners = (
      np.array([0.0, 0.0, 0.0]),
      np.array([bw, 0.0, 0.0]),
      np.array([bw, bh, 0.0]),
      np.array([0.0, bh, 0.0]),
  )
  for i in range(4):
    _draw_projected_segment(
        img,
        corners[i],
        corners[(i + 1) % 4],
        t_cb,
        rv,
        tv,
        k,
        d,
        r_safe,
        color_bgr,
        thickness,
    )
  if draw_grid:
    for ix in range(1, spec.squares_x):
      _draw_projected_segment(
          img,
          np.array([ix * sx, 0.0, 0.0]),
          np.array([ix * sx, bh, 0.0]),
          t_cb,
          rv,
          tv,
          k,
          d,
          r_safe,
          color_bgr,
          1,
      )
    for iy in range(1, spec.squares_y):
      _draw_projected_segment(
          img,
          np.array([0.0, iy * sy, 0.0]),
          np.array([bw, iy * sy, 0.0]),
          t_cb,
          rv,
          tv,
          k,
          d,
          r_safe,
          color_bgr,
          1,
      )
  if draw_axes:
    origin = np.array([0.0, 0.0, 0.0])
    axis_tips = (
        (np.array([0.05, 0.0, 0.0]), (0, 0, 255)),
        (np.array([0.0, 0.05, 0.0]), (0, 255, 0)),
        (np.array([0.0, 0.0, 0.05]), (255, 0, 0)),
    )
    for tip, col in axis_tips:
      _draw_projected_segment(
          img, origin, tip, t_cb, rv, tv, k, d, r_safe, col, thickness
      )


def render_board_overlay(
    photo_bgr: np.ndarray,
    k_mat: np.ndarray,
    dist: np.ndarray,
    t_cam_board: np.ndarray,
    spec: CharucoBoardSpec,
    *,
    t_cam_board_before: np.ndarray | None = None,
) -> np.ndarray:
  """Draws projected lines over the ChArUco board (optional before=orange, after=green)."""
  vis = photo_bgr.copy()
  if t_cam_board_before is not None:
    _draw_board_lines(
        vis,
        t_cam_board_before,
        spec,
        k_mat,
        dist,
        color_bgr=(0, 140, 255),
        draw_grid=False,
        draw_axes=False,
    )
    cv2.putText(
        vis,
        "Before=Orange  After=Green",
        (10, 24),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.6,
        (255, 255, 255),
        2,
        cv2.LINE_AA,
    )
  _draw_board_lines(
      vis,
      t_cam_board,
      spec,
      k_mat,
      dist,
      color_bgr=(0, 255, 120),
      draw_grid=True,
      draw_axes=True,
  )
  return vis


# --- Portable `.robot_calibration.json` Merge, Report, Offline Solve & CLI ---


def merge_robot_calibration(
    path: str | pathlib.Path, updates: Mapping[str, Any]
) -> pathlib.Path:
  p = pathlib.Path(path)
  base: dict[str, Any] = read_json_safe(p) if p.exists() else {}
  if not isinstance(base, dict):
    base = {}

  def _merge(dst: dict[str, Any], src: Mapping[str, Any]) -> None:
    for k, v in src.items():
      if isinstance(v, Mapping) and isinstance(dst.get(k), dict):
        _merge(dst[k], v)
      else:
        dst[k] = v

  _merge(base, updates)
  base["updated_at"] = datetime.datetime.now(datetime.timezone.utc).isoformat()
  return atomic_write_json(p, base)


def _rot_to_rpy_deg(rot: np.ndarray) -> tuple[float, float, float]:
  r = np.asarray(rot, dtype=np.float64).reshape(3, 3)
  sy = math.hypot(float(r[0, 0]), float(r[1, 0]))
  if sy > 1e-6:
    roll, pitch, yaw = (
        math.atan2(float(r[2, 1]), float(r[2, 2])),
        math.atan2(-float(r[2, 0]), sy),
        math.atan2(float(r[1, 0]), float(r[0, 0])),
    )
  else:
    roll, pitch, yaw = (
        math.atan2(-float(r[1, 2]), float(r[1, 1])),
        math.atan2(-float(r[2, 0]), sy),
        0.0,
    )
  return math.degrees(roll), math.degrees(pitch), math.degrees(yaw)


def _fmt_pose_mm_deg(
    t: np.ndarray | None, *, unit: str = "mm"
) -> tuple[str, str]:
  if t is None:
    return "none", "none"
  tm = np.asarray(t, dtype=np.float64).reshape(4, 4)
  s = 1000.0 if unit == "mm" else 1.0
  fmt = "{:+.1f}" if unit == "mm" else "{:+.3f}"
  xyz = (
      f"({fmt.format(tm[0, 3] * s)}, {fmt.format(tm[1, 3] * s)},"
      f" {fmt.format(tm[2, 3] * s)}) {unit}"
  )
  r, p, y = _rot_to_rpy_deg(tm[:3, :3])
  return xyz, f"({r:+.1f}, {p:+.1f}, {y:+.1f}) deg"


def _all_rmse_suffix(all_p: Any, n_in: int, n_tot: int) -> str:
  if all_p is not None and math.isfinite(float(all_p)) and n_in < n_tot:
    return f"all={float(all_p):.2f} px"
  return ""


def format_plain_english_report(result: Mapping[str, Any]) -> str:
  lines = [
      "# ChArUco Workcell Calibration Report",
      "",
      "## 1. Health Checks",
      "| Check | Result | Status | What it measures |",
      "| :--- | :--- | :--- | :--- |",
  ]
  eih = result.get("eye_in_hand") or {}
  if eih:
    g = eih.get("kinematics_gate") or {}
    lines.append(
        "| Robot model vs. camera motion |"
        f" {g.get('mean_axis_angle_err_deg', 0.0):.2f} deg avg mismatch |"
        f" {escape_md(g.get('status', 'OK'))} | Compares arm rotations"
        " predicted by the joint model against rotations seen by the wrist"
        " camera (flags >1.5 deg) |"
    )
    b_p, a_p = eih.get("prior_reproj_rmse_px"), eih.get(
        "reproj_rmse_px", float("nan")
    )
    all_raw = _all_rmse_suffix(
        eih.get("reproj_rmse_all_px"),
        int(eih.get("n_inliers", 0)),
        int((result.get("map_joint_calibration") or {}).get("n_total", 0)),
    )
    all_suf = f" ({all_raw})" if all_raw else ""
    lines.append(
        "| Board alignment error |"
        f" {f'{b_p:.2f} px -> ' if b_p is not None else ''}{a_p:.2f} px{all_suf} |"
        f" {'OK' if a_p <= 1.5 else 'WARN'} | Average pixel error between"
        " detected board corners and corners projected from the solved poses |"
    )
    if "delta_vs_prior_mm" in eih:
      lines.append(
          f"| Camera mount shift from CAD | {eih['delta_vs_prior_mm']:.1f} mm,"
          f" {eih['delta_vs_prior_deg']:.2f} deg |"
          f" {'WARN' if eih['delta_vs_prior_mm'] > 15.0 else 'OK'} | Total"
          " position and angle change from the nominal CAD wrist-camera"
          " mount |"
      )
    reg = eih.get("regressed_poses") or []
    if reg:
      worst = max(reg, key=lambda r: float(r.get("after_px", 0.0)))
      lines.append(
          f"| Per-pose regression check | {len(reg)} pose(s) regressed (worst"
          f" `{escape_md(str(worst['image']))}`: {worst['before_px']:.2f} ->"
          f" {worst['after_px']:.2f} px) | WARN | One or more poses got worse"
          " vs. CAD prior (often top-down Z degeneracy or gravity sag) |"
      )
  ho = result.get("heldout_elevated_eval") or {}
  if ho and ho.get("n_poses", 0) > 0:
    hb, ha = ho.get("mean_before_px"), ho.get("mean_after_px", float("nan"))
    ho_ok = (hb is None or ha <= max(hb, 1.0)) and ha <= 4.0
    lines.append(
        "| Held-out elevated views |"
        f" {f'{hb:.2f} px -> ' if hb is not None else ''}{ha:.2f} px"
        f" ({int(ho['n_poses'])} unseen poses) | {'OK' if ho_ok else 'WARN'} |"
        " Reprojection error on elevated sweep poses held out from the fit"
        " (excludes unloaded park pose) |"
    )
  for sw in result.get("skipped_world_cameras") or []:
    if sw.get("error"):
      lines.append(
          f"| World camera `{escape_md(str(sw['name']))}` | skipped (capture"
          f" failed: {escape_md(str(sw['error']))}) | WARN | Check USB"
          " connection/permissions or rerun discover for this world camera |"
      )
    else:
      lines.append(
          f"| World camera `{escape_md(str(sw['name']))}` | skipped (max"
          f" {int(sw.get('max_corners', 0))} corners across"
          f" {int(sw.get('n_frames', 0))} frames; need >= 6) | WARN | Increase"
          " world-camera resolution, reduce glare, or use a larger ChArUco"
          " board |"
      )
  tbl = result.get("tabletop_plane") or {}
  if tbl:
    tbl_status = str(tbl.get("status", "OK"))
    tbl_note = (
        "Measured table surface relative to robot base z=0 (minus board"
        " thickness; check that the ChArUco sheet is taped flat)"
        if tbl_status == "WARN"
        else (
            "Measured table surface relative to robot base z=0 (minus board"
            " thickness)"
        )
    )
    lines.append(
        f"| Tabletop height & tilt | z={tbl['table_z_m']*1000:.1f} mm,"
        f" tilt={tbl['tilt_deg']:.2f} deg | {escape_md(tbl_status)} |"
        f" {tbl_note} |"
    )
  lat = result.get("latency") or {}
  if lat:
    lines.append(
        f"| Camera-to-encoder lag | {lat.get('latency_ms', 0.0):.1f} ms (match"
        f" r={lat.get('r', 0.0):.2f}) |"
        f" {escape_md(lat.get('status', 'INCONCLUSIVE'))} | Time delay between"
        " joint motion and camera image motion during smooth oscillation"
        " (requires r>=0.60) |"
    )
  map_cal = result.get("map_joint_calibration") or {}
  if map_cal:
    n_in_m = int(map_cal.get("n_inliers", 0))
    n_tot_m = int(map_cal.get("n_total", 0))
    all_raw = _all_rmse_suffix(
        map_cal.get("reproj_rmse_all_px"), n_in_m, n_tot_m
    )
    all_m_s = f"; {all_raw}" if all_raw else ""
    if map_cal.get("accepted"):
      lines.append(
          "| Joint MAP calibration |"
          f" {map_cal.get('reproj_rmse_px', float('nan')):.2f} px"
          f" ({n_in_m}/{n_tot_m} poses{all_m_s};"
          f" T_ee_cam prior={escape_md(map_cal.get('ee_cam_prior_source', 'none'))}) |"
          " OK | Jointly fits `T_ee_cam`, `T_base_board`, and all joint offsets"
          " with redescending Cauchy pixel loss and physical priors |"
      )
    else:
      reason = escape_md(map_cal.get("reason", "rejected"))
      lines.append(
          f"| Joint MAP calibration | rejected ({reason}) | WARN | Jointly fits"
          " `T_ee_cam`, `T_base_board`, and all joint offsets with redescending"
          " Cauchy pixel loss and physical priors |"
      )
  loo = result.get("loocv") or {}
  if loo and int(loo.get("n_folds", 0)) > 0:
    sig_s = (
        f"; pixel_sigma={float(loo['selected_pixel_sigma_px']):.2f} px"
        if "selected_pixel_sigma_px" in loo
        else ""
    )
    lines.append(
        "| Leave-one-out CV |"
        f" mean={loo.get('mean_px', float('nan')):.2f} px,"
        f" med={loo.get('median_px', float('nan')):.2f} px,"
        f" max={loo.get('max_px', float('nan')):.2f} px"
        f" ({int(loo['n_folds'])} folds{sig_s}) |"
        f" {'OK' if float(loo.get('median_px', float('nan'))) <= 3.5 else 'WARN'} |"
        " Holds out one pose at a time (keeps N-1 train poses) to measure"
        " generalization and auto-tune `pixel_sigma_px` |"
    )
  dq = result.get("joint_zero_offsets") or {}
  if dq and not map_cal:
    dq_reason = escape_md(dq.get("reason", "")).replace("-\\>", "->")
    lines.append(
        f"| Joint zero-offsets | {dq_reason} |"
        f" {'OK' if dq.get('accepted') else 'SKIP'} | Tests if small constant"
        " joint-angle offsets improve held-out sweep views without trading off"
        " against camera tilt |"
    )
  wf = result.get("ee_wireframe_check") or {}
  if wf and wf.get("status") != "SKIP":
    lines.append(
        "| End-effector wireframe check |"
        f" {wf.get('median_edge_err_px', float('nan')):.2f} px edge match"
        f" ({int(wf.get('n_matched_pts', 0))} pts); ChArUco differs by"
        f" {wf.get('delta_vs_charuco_mm', 0.0):.1f} mm,"
        f" {wf.get('delta_vs_charuco_deg', 0.0):.2f} deg |"
        f" {escape_md(wf.get('status', 'OK'))} | Aligns the 3D robot"
        " end-effector wireframe to static wrist-camera edges (flags >5 mm"
        " disagreement with ChArUco) |"
    )

  lines.extend([
      "",
      "## 2. Fitted Parameters (Before -> After)",
      "| Parameter | Before (Prior / Nominal) | After (Calibrated) |",
      "| :--- | :--- | :--- |",
  ])
  if eih and "T_ee_cam" in eih:
    p_xyz, p_rpy = _fmt_pose_mm_deg(eih.get("T_ee_cam_prior"), unit="mm")
    s_xyz, s_rpy = _fmt_pose_mm_deg(eih["T_ee_cam"], unit="mm")
    lines.append(f"| Wrist camera position (`T_ee_cam`) | {p_xyz} | {s_xyz} |")
    lines.append(
        f"| Wrist camera angles (roll, pitch, yaw) | {p_rpy} | {s_rpy} |"
    )
  lic = result.get("link_intrinsics_check") or {}
  if "K" in lic:
    kf = np.asarray(lic["K"], dtype=np.float64).reshape(3, 3)
    kp = (
        np.asarray(lic["K_prior"], dtype=np.float64).reshape(3, 3)
        if lic.get("K_prior") is not None
        else None
    )
    b_k = (
        f"fx={kp[0,0]:.1f}, fy={kp[1,1]:.1f}, cx={kp[0,2]:.1f},"
        f" cy={kp[1,2]:.1f}"
        if kp is not None
        else "none"
    )
    suffix = "(check only)" if kp is not None else "(calibrated from sweep)"
    a_k = (
        f"fx={kf[0,0]:.1f}, fy={kf[1,1]:.1f}, cx={kf[0,2]:.1f},"
        f" cy={kf[1,2]:.1f} {suffix}"
    )
    lines.append(f"| Wrist lens intrinsics (px) | {b_k} | {a_k} |")
  if map_cal:
    if map_cal.get("accepted"):
      dq_arr = np.asarray(
          map_cal.get("dq_rad", []), dtype=np.float64
      ).reshape(-1)
      dq_std = np.asarray(
          map_cal.get("dq_std_deg", []), dtype=np.float64
      ).reshape(-1)
      ident = np.asarray(
          map_cal.get("identifiability_frac", []), dtype=np.float64
      ).reshape(-1)
      for j in range(dq_arr.size):
        std_s = f" ±{float(dq_std[j]):.2f} deg" if j < dq_std.size else ""
        id_s = (
            f" ({100.0 * float(ident[j]):.0f}% measured)"
            if j < ident.size
            else ""
        )
        lines.append(
            f"| Joint J{j} zero-offset | 0.00 deg |"
            f" {math.degrees(float(dq_arr[j])):+.2f} deg{std_s}{id_s} |"
        )
    else:
      lines.append(
          "| Joint zero-offsets | 0.00 deg (all joints) | 0.00 deg"
          " (unchanged; MAP rejected) |"
      )
  elif dq:
    dq_arr = np.asarray(dq.get("dq_rad", []), dtype=np.float64).reshape(-1)
    if dq.get("accepted"):
      parts = [
          f"J{j}: {math.degrees(float(dq_arr[j])):+.2f} deg"
          for j in dq.get("active_joints", [])
          if j < dq_arr.size
      ]
      lines.append(
          "| Joint zero-offsets | 0.00 deg (all joints) |"
          f" {', '.join(parts) or 'none'} |"
      )
    else:
      lines.append(
          "| Joint zero-offsets | 0.00 deg (all joints) | 0.00 deg"
          " (unchanged) |"
      )
  if tbl:
    lines.append(
        "| Tabletop surface | z=0.0 mm, tilt=0.00 deg (nominal) |"
        f" z={tbl['table_z_m']*1000:+.1f} mm, tilt={tbl['tilt_deg']:.2f} deg |"
    )
  for wn, wr in sorted((result.get("world_cameras") or {}).items()):
    if "T_base_cam" in wr:
      p_xyz, p_rpy = _fmt_pose_mm_deg(wr.get("T_base_cam_prior"), unit="m")
      s_xyz, s_rpy = _fmt_pose_mm_deg(wr["T_base_cam"], unit="m")
      lines.append(
          f"| World camera `{escape_md(wn)}` position | {p_xyz} | {s_xyz} |"
      )
      lines.append(
          f"| World camera `{escape_md(wn)}` angles | {p_rpy} | {s_rpy} |"
      )

  boot = result.get("bootstrap_uncertainty") or {}
  unc_lines = ["", "## 3. Uncertainty"]
  if map_cal:
    unc_lines.append(
        "- Joint MAP linearized 1-sigma on `T_ee_cam`:"
        f" **±{map_cal.get('ec_pos_std_mm', float('nan')):.2f} mm** and"
        f" **±{map_cal.get('ec_rot_std_deg', float('nan')):.2f} deg**."
    )
  if boot.get("n_boot", 0) > 0:
    unc_lines.append(
        f"- Re-solving across {boot['n_boot']} random subsets of sweep views"
        f" varies the unconstrained mount by **±{boot['trans_std_mm']:.2f} mm**"
        f" and **±{boot['rot_std_deg']:.2f} deg** (1-sigma)."
    )
  elif not map_cal:
    unc_lines.append("- Not computed (insufficient views).")
  unc_lines.extend(["", "## 4. Visual Verification Overlays"])
  lines.extend(unc_lines)
  for lbl, pv in (result.get("visual_checks") or {}).items():
    lines.append(f"- **{escape_md(lbl)}**: `{escape_md(pv)}`")
  return "\n".join(lines) + "\n"


def _evaluate_heldout_elevated(
    t_bes_raw: Sequence[np.ndarray],
    qs: Sequence[np.ndarray],
    dets: Sequence[DetectionResult],
    imgs: Sequence[np.ndarray],
    img_fns: Sequence[str],
    stages: Sequence[str],
    spec: CharucoBoardSpec,
    k: np.ndarray,
    d: np.ndarray,
    p_ec: np.ndarray | None,
    fk_fn: Callable[[np.ndarray], np.ndarray] | None,
    active_dq_joints: Sequence[int] = (),
    pinned_t_ee_cam: np.ndarray | None = None,
    map_priors: CalibrationPriors | None = None,
    map_t_ec_prior: np.ndarray | None = None,
) -> tuple[dict[str, Any], np.ndarray] | None:
  """Fits on train poses and renders a Before/After montage on held-out elevated poses."""
  sweep_idxs = [i for i, st in enumerate(stages) if st != "park"]
  if len(sweep_idxs) < 6:
    return None
  n_hold = min(4, max(2, len(sweep_idxs) // 4))
  if len(dets) - n_hold < 4:
    return None
  step = len(sweep_idxs) / float(n_hold)
  hold_idxs = [
      sweep_idxs[int(round((j + 0.5) * step)) % len(sweep_idxs)]
      for j in range(n_hold)
  ]
  hold_idxs = list(dict.fromkeys(hold_idxs))
  hold_set = set(hold_idxs)
  tr_idxs = [i for i in range(len(dets)) if i not in hold_set]
  if len(tr_idxs) < 4 or not hold_idxs:
    return None
  try:
    eih_tr = solve_eye_in_hand(
        [t_bes_raw[i] for i in tr_idxs],
        [dets[i] for i in tr_idxs],
        spec,
        k,
        d,
        t_ee_cam_prior=p_ec,
    )
  except (ValueError, RuntimeError):
    return None
  t_ec_ho, t_bb_ho = eih_tr["T_ee_cam"], eih_tr["T_base_board"]
  dq_ho = np.zeros_like(qs[0], dtype=np.float64)
  all_obj = spec.corner_obj_points()
  act = [
      int(j)
      for j in active_dq_joints
      if 0 <= int(j) < dq_ho.size
      and (pinned_t_ee_cam is not None or int(j) < dq_ho.size - 1)
  ]
  if fk_fn is not None and map_priors is not None and len(tr_idxs) >= 4:
    try:
      elev_tr = [i for i in tr_idxs if stages[i] != "park"]
      fit_tr = elev_tr if len(elev_tr) >= 4 else tr_idxs
      q_tr = [np.asarray(qs[i], np.float64) for i in fit_tr]
      d_tr = [dets[i] for i in fit_tr]
      t_ec_init_m = (
          np.asarray(map_t_ec_prior, np.float64)
          if (map_t_ec_prior is not None and map_priors.ee_cam_info is not None)
          else t_ec_ho
      )
      t_bb_init_m = (
          average_se3([
              fk_fn(q) @ t_ec_init_m @ d_i.t_cam_board
              for q, d_i in zip(q_tr, d_tr)
          ])
          if (map_t_ec_prior is not None and map_priors.ee_cam_info is not None)
          else t_bb_ho
      )
      m_ho = solve_joint_map(
          fk_fn,
          q_tr,
          d_tr,
          spec,
          k,
          d,
          t_ec_init_m,
          t_bb_init_m,
          t_ec_prior=map_t_ec_prior,
          priors=map_priors,
          max_iters=25,
      )
      if m_ho.get("accepted"):
        t_ec_ho = m_ho["T_ee_cam"]
        t_bb_ho = m_ho["T_base_board"]
        dq_ho = m_ho["dq_rad"]
    except (ValueError, RuntimeError):
      pass
  elif fk_fn is not None and act and len(tr_idxs) >= 4:
    try:
      if pinned_t_ee_cam is not None:
        t_ec_pin = np.asarray(pinned_t_ee_cam, dtype=np.float64)
        elev_tr = [i for i in tr_idxs if stages[i] != "park"]
        pin_tr = elev_tr if len(elev_tr) >= 4 else tr_idxs
        q_tr = [np.asarray(qs[i], np.float64) for i in pin_tr]
        d_tr = [dets[i] for i in pin_tr]
        t_bb_pin = average_se3([
            fk_fn(q) @ t_ec_pin @ d_i.t_cam_board for q, d_i in zip(q_tr, d_tr)
        ])

        def _res_ho_pin(x: np.ndarray) -> np.ndarray:
          dq_v = np.zeros_like(dq_ho)
          for ki, ji in enumerate(act):
            dq_v[ji] = x[6 + ki]
          return _hand_eye_residuals(
              np.concatenate([np.zeros(6), x[:6]]),
              [fk_fn(q + dq_v) for q in q_tr],
              d_tr,
              all_obj,
              k,
              d,
              t_ec_pin,
              t_bb_pin,
          )

        xf = _gauss_newton_lm(_res_ho_pin, np.zeros(6 + len(act)), 15)
        if float(np.max(np.abs(xf[6:]))) <= 0.15:
          t_ec_ho = t_ec_pin
          t_bb_ho = t_bb_pin @ se3_exp(xf[:6])
          for ki, ji in enumerate(act):
            dq_ho[ji] = xf[6 + ki]
      else:
        inliers = eih_tr.get("inlier_indices", range(len(tr_idxs)))
        in_tr = [tr_idxs[i] for i in inliers]
        q_tr = [np.asarray(qs[i], np.float64) for i in in_tr]
        d_tr = [dets[i] for i in in_tr]

        def _res_ho(x: np.ndarray) -> np.ndarray:
          dq_v = np.zeros_like(dq_ho)
          for ki, ji in enumerate(act):
            dq_v[ji] = x[12 + ki]
          return _hand_eye_residuals(
              x[:12],
              [fk_fn(q + dq_v) for q in q_tr],
              d_tr,
              all_obj,
              k,
              d,
              t_ec_ho,
              t_bb_ho,
          )

        xf = _gauss_newton_lm(_res_ho, np.zeros(12 + len(act)), 15)
        if float(np.max(np.abs(xf[12:]))) <= 0.15:
          t_ec_ho = t_ec_ho @ se3_exp(xf[:6])
          t_bb_ho = t_bb_ho @ se3_exp(xf[6:12])
          for ki, ji in enumerate(act):
            dq_ho[ji] = xf[12 + ki]
    except (ValueError, RuntimeError):
      pass
  p_bb_tr = (
      np.asarray(eih_tr["T_base_board_prior"], np.float64)
      if eih_tr.get("T_base_board_prior") is not None
      else None
  )
  poses_meta, panels = [], []
  for hi in hold_idxs:
    t_be_a = (
        fk_fn(qs[hi] + dq_ho)
        if (fk_fn is not None and np.any(dq_ho != 0.0))
        else t_bes_raw[hi]
    )
    ra = _hand_eye_residuals(
        np.zeros(12), [t_be_a], [dets[hi]], all_obj, k, d, t_ec_ho, t_bb_ho
    )
    after_px = (
        float(np.sqrt(np.mean(ra * ra) * 2.0)) if ra.size else float("nan")
    )
    t_cb_a = invert_se3(t_be_a @ t_ec_ho) @ t_bb_ho
    before_px, t_cb_b = None, None
    if p_ec is not None and p_bb_tr is not None:
      rb = _hand_eye_residuals(
          np.zeros(12),
          [t_bes_raw[hi]],
          [dets[hi]],
          all_obj,
          k,
          d,
          p_ec,
          p_bb_tr,
      )
      before_px = (
          float(np.sqrt(np.mean(rb * rb) * 2.0)) if rb.size else float("nan")
      )
      t_cb_b = invert_se3(t_bes_raw[hi] @ p_ec) @ p_bb_tr
    rec: dict[str, Any] = {
        "image": img_fns[hi],
        "stage": stages[hi],
        "after_px": after_px,
    }
    if before_px is not None:
      rec["before_px"] = before_px
    poses_meta.append(rec)
    ov = render_board_overlay(
        imgs[hi], k, d, t_cb_a, spec, t_cam_board_before=t_cb_b
    )
    lbl = (
        f"{img_fns[hi]} (held-out):"
        f" {f'{before_px:.1f}px -> ' if before_px is not None else ''}{after_px:.1f}px"
    )
    cv2.rectangle(
        ov, (0, ov.shape[0] - 28), (ov.shape[1], ov.shape[0]), (0, 0, 0), -1
    )
    cv2.putText(
        ov,
        lbl,
        (8, ov.shape[0] - 8),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.52,
        (255, 255, 255),
        1,
        cv2.LINE_AA,
    )
    panels.append(ov)
  cols = 2 if len(panels) >= 2 else 1
  nrows = (len(panels) + cols - 1) // cols
  ph, pw = panels[0].shape[:2]
  grid = np.zeros((nrows * ph, cols * pw, 3), dtype=np.uint8)
  for pi, pan in enumerate(panels):
    r_i, c_i = pi // cols, pi % cols
    grid[r_i * ph : (r_i + 1) * ph, c_i * pw : (c_i + 1) * pw] = cv2.resize(
        pan, (pw, ph)
    )
  b_vals = [
      p["before_px"]
      for p in poses_meta
      if "before_px" in p and math.isfinite(p["before_px"])
  ]
  a_vals = [p["after_px"] for p in poses_meta if math.isfinite(p["after_px"])]
  summary: dict[str, Any] = {
      "n_poses": len(poses_meta),
      "mean_after_px": float(np.mean(a_vals)) if a_vals else float("nan"),
      "poses": poses_meta,
  }
  if b_vals:
    summary["mean_before_px"] = float(np.mean(b_vals))
  return summary, grid


def solve_session(
    session_dir: str | pathlib.Path,
    *,
    robot_cal_path: str | pathlib.Path | None = None,
    fk_fn: Callable[[np.ndarray], np.ndarray] | None = None,
    xml_path: str | pathlib.Path | None = None,
    priors: CalibrationPriors | None = None,
) -> dict[str, Any]:
  sdir = pathlib.Path(session_dir)
  info = read_json_safe(sdir / "session_info.json")
  spec = CharucoBoardSpec.from_dict(info.get("board_spec", {}))
  base_type = str(info.get("base_type") or "fixed")
  if base_type not in ("fixed", "floating"):
    raise ValueError(
        f"base_type must be 'fixed' or 'floating', got {base_type!r}"
    )
  is_floating = base_type == "floating"
  res: dict[str, Any] = {
      "board_spec": spec.to_dict(),
      "base_type": base_type,
      "visual_checks": {},
  }
  t_bb_solved: np.ndarray | None = None

  sweep_dir = sdir / "sweep"
  _ensure_no_symlink(sweep_dir)
  sweep_p = sweep_dir / "samples.json"
  link_k_solved: np.ndarray | None = None
  link_d_solved: np.ndarray | None = None
  if sweep_p.is_file():
    sw_dfd = _open_dir_safe(sweep_dir)
    cal_from_sweep: dict[str, Any] | None = None
    has_prior_k = False
    try:
      sm = read_json_safe("samples.json", dir_fd=sw_dfd)
      ci = sm.get("intrinsics")
      imgs, dets, t_bes, qs, stages, img_fns = [], [], [], [], [], []
      wf_imgs: list[np.ndarray] = []
      if ci and "K" in ci:
        has_prior_k = True
        k, d = np.asarray(ci["K"], np.float64).reshape(3, 3), np.asarray(
            ci.get("D", np.zeros(5)), np.float64
        ).reshape(-1)
        for ent in sm.get("samples", []):
          img_fn = validate_safe_id(str(ent["image"]), "sweep image filename")
          img = read_image_safe(img_fn, dir_fd=sw_dfd)
          wf_imgs.append(img)
          det = detect_charuco(img, spec, k, d)
          if det.t_cam_board is not None:
            imgs.append(img)
            dets.append(det)
            t_bes.append(np.asarray(ent["T_base_ee"], np.float64))
            qs.append(np.asarray(ent["q_mid"], np.float64))
            stages.append(str(ent.get("stage") or "sweep"))
            img_fns.append(img_fn)
      else:
        raw_entries = []
        all_obj = spec.corner_obj_points()
        for ent in sm.get("samples", []):
          img_fn = validate_safe_id(str(ent["image"]), "sweep image filename")
          img = read_image_safe(img_fn, dir_fd=sw_dfd)
          wf_imgs.append(img)
          det2d = detect_charuco(img, spec)
          if det2d.n_corners < 6:
            continue
          pts = all_obj[det2d.corner_ids].astype(np.float64)
          if (
              np.linalg.matrix_rank(
                  pts[:, :2] - np.mean(pts[:, :2], axis=0), tol=1e-4
              )
              < 2
          ):
            continue
          raw_entries.append((img, det2d, ent, img_fn))
        if len(raw_entries) >= 4:
          cal_from_sweep = calibrate_intrinsics_from_detections(
              [r[1] for r in raw_entries],
              spec,
              (raw_entries[0][0].shape[1], raw_entries[0][0].shape[0]),
          )
          k = np.asarray(cal_from_sweep["K"], np.float64).reshape(3, 3)
          d = np.asarray(cal_from_sweep["D"], np.float64).reshape(-1)
          for img, _, ent, img_fn in raw_entries:
            det = detect_charuco(img, spec, k, d)
            if det.t_cam_board is not None:
              imgs.append(img)
              dets.append(det)
              t_bes.append(np.asarray(ent["T_base_ee"], np.float64))
              qs.append(np.asarray(ent["q_mid"], np.float64))
              stages.append(str(ent.get("stage") or "sweep"))
              img_fns.append(img_fn)
    finally:
      os.close(sw_dfd)
    if len(dets) >= 4:
      link_k_solved, link_d_solved = k, d
      if has_prior_k:
        res["link_intrinsics_check"] = calibrate_intrinsics_from_detections(
            dets, spec, (imgs[0].shape[1], imgs[0].shape[0]), prior_k=k
        )
        res["link_intrinsics_check"]["K_prior"] = k
      elif cal_from_sweep is not None:
        lname_intr = validate_safe_id(
            str(info.get("link_camera") or sm.get("camera") or "wrist"),
            "camera name",
        )
        res["link_intrinsics_check"] = {
            **cal_from_sweep,
            "source": "sweep",
        }
        atomic_write_json(
            sdir / f"intrinsics_{lname_intr}.json",
            {
                "camera": lname_intr,
                "board_spec": spec.to_dict(),
                "source": "sweep",
                **cal_from_sweep,
            },
        )
      p_ec = (
          np.asarray(sm["T_ee_cam_prior"], np.float64)
          if sm.get("T_ee_cam_prior") is not None
          else None
      )
      # Exclude unloaded park-cradle poses from ChArUco fitting when >= 4
      # elevated sweep poses exist (open fingers can uncover the board at park,
      # where zero gravity load clashes with cantilevered sweep poses).
      elev_idxs = [i for i, st in enumerate(stages) if st != "park"]
      fit_idxs = elev_idxs if len(elev_idxs) >= 4 else list(range(len(dets)))
      t_bes_fit = [t_bes[i] for i in fit_idxs]
      dets_fit = [dets[i] for i in fit_idxs]
      qs_fit = [qs[i] for i in fit_idxs]
      eih = solve_eye_in_hand(
          t_bes_fit, dets_fit, spec, k, d, t_ee_cam_prior=p_ec
      )
      eih["inlier_indices"] = [
          fit_idxs[j] for j in eih.get("inlier_indices", range(len(fit_idxs)))
      ]
      if p_ec is not None:
        eih["T_ee_cam_prior"] = p_ec
      res["eye_in_hand"], t_bb_solved = eih, eih["T_base_board"]
      if not is_floating:
        res["tabletop_plane"] = solve_tabletop_plane(
            t_bb_solved, spec.board_thickness_mm
        )
      res["bootstrap_uncertainty"] = bootstrap_hand_eye_uncertainty(
          t_bes_fit, dets_fit, spec, k, d
      )
      t_bes_raw = list(t_bes)
      lname_wf = validate_safe_id(
          str(info.get("link_camera") or sm.get("camera") or "wrist"),
          "camera name",
      )
      xml_from_session = xml_path is None and info.get("xml_path") is not None
      resolved_xml = xml_path or info.get("xml_path")
      ee_site = info.get("ee_site")
      wf_t_ec: np.ndarray | None = None
      wf_info_ec: np.ndarray | None = None
      xml_safe: pathlib.Path | None = None
      xml_expected_stat: tuple[int, int] | None = None
      if resolved_xml and ee_site:
        try:
          xml_p = pathlib.Path(str(resolved_xml))
          if xml_p.suffix.lower() != ".xml":
            raise ValueError(f"Refusing non-XML path: {xml_p}")
          if xml_from_session:
            sdir_abs = pathlib.Path(os.path.abspath(str(sdir)))
            xml_norm = pathlib.Path(
                os.path.normpath(
                    str(xml_p if xml_p.is_absolute() else sdir_abs / xml_p)
                )
            )
            root_candidates = (sdir_abs, sdir_abs.resolve())
            matched_root = next(
                (r for r in root_candidates if xml_norm.is_relative_to(r)),
                None,
            )
            if matched_root is None:
              raise ValueError(
                  f"Session xml_path outside session directory: {xml_p}"
              )
            # Refuse symlinks on the un-resolved path below the trusted root
            # before opening with O_NOFOLLOW.
            rel_parts = xml_norm.relative_to(matched_root).parts
            cur = matched_root
            for part in rel_parts:
              cur = cur / part
              _ensure_no_symlink(cur)
            if xml_norm.suffix.lower() != ".xml":
              raise ValueError(f"Refusing non-XML path: {xml_norm}")
            fd = os.open(
                str(xml_norm), os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0)
            )
            try:
              st = os.fstat(fd)
              if not stat.S_ISREG(st.st_mode) or st.st_size > 20 * 1024 * 1024:
                raise ValueError(f"Unsafe or oversized XML file: {xml_norm}")
              xml_expected_stat = (st.st_dev, st.st_ino)
            finally:
              os.close(fd)
            xml_safe = xml_norm
          else:
            st = os.stat(xml_p)
            if not stat.S_ISREG(st.st_mode) or st.st_size > 20 * 1024 * 1024:
              raise ValueError(f"Unsafe or oversized XML file: {xml_p}")
            xml_safe = xml_p
        except FileNotFoundError:
          pass
        except (OSError, ValueError) as exc:
          res["ee_wireframe_check"] = {
              "status": "SKIP",
              "reason": f"unsafe or unreadable xml_path: {exc}",
          }
      if xml_safe is not None and ee_site:
        try:
          if (
              str(pathlib.Path(os.path.abspath(__file__)).parent)
              not in sys.path
          ):
            sys.path.insert(
                0, str(pathlib.Path(os.path.abspath(__file__)).parent)
            )
          ewf = importlib.import_module("edge_wireframe_fit")
          q_full_sample = next(
              (
                  ent["q_full"]
                  for ent in sm.get("samples", [])
                  if ent.get("q_full") is not None
              ),
              None,
          )
          wf_out = ewf.fit_session_wireframe(
              wf_imgs or imgs,
              xml_safe,
              p_ec if p_ec is not None else eih["T_ee_cam"],
              k,
              d,
              ref_site=ee_site,
              q_full_sample=q_full_sample,
              expected_stat=xml_expected_stat,
          )
          n_m = int(wf_out.get("n_matched_pts", 0))
          med_e = float(wf_out.get("median_edge_err_px", float("nan")))
          if n_m >= 15 and math.isfinite(med_e):
            d_c_mm, d_c_deg = pose_delta_mm_deg(
                wf_out["T_ref_cam_fit"], eih["T_ee_cam"]
            )
            wf_status = "WARN" if d_c_mm > 5.0 else "OK"
            res["ee_wireframe_check"] = {
                "status": wf_status,
                "median_edge_err_px": med_e,
                "n_matched_pts": n_m,
                "delta_vs_charuco_mm": d_c_mm,
                "delta_vs_charuco_deg": d_c_deg,
                "pos_std_mm": wf_out.get("pos_std_mm"),
                "rot_std_deg": wf_out.get("rot_std_deg"),
                "T_ee_cam_visual": wf_out["T_ref_cam_fit"],
            }
            res["visual_checks"][f"ee_wireframe_{lname_wf}"] = str(
                atomic_write_image(
                    sdir / f"overlay_{lname_wf}_ee_wireframe.png",
                    wf_out["overlay_bgr"],
                )
            )
            if n_m >= 20 and med_e <= 2.0:
              wf_t_ec = wf_out["T_ref_cam_fit"]
              wf_info_ec = wf_out.get("info_ee_cam")
          else:
            res["ee_wireframe_check"] = {
                "status": "SKIP",
                "n_matched_pts": n_m,
                "reason": "end-effector not clearly visible in wrist camera",
            }
        except Exception:  # pylint: disable=broad-exception-caught
          pass

      map_priors_used: CalibrationPriors | None = None
      map_t_ec_prior_used: np.ndarray | None = None
      if fk_fn is not None and not is_floating:
        explicit_priors = priors is not None or isinstance(
            info.get("priors"), Mapping
        )
        base_priors = (
            priors
            if priors is not None
            else (
                CalibrationPriors.from_dict(info["priors"])
                if isinstance(info.get("priors"), Mapping)
                else CalibrationPriors()
            )
        )
        if wf_t_ec is not None:
          t_ec_prior_map = wf_t_ec
          cand_priors = replace(base_priors, ee_cam_info=wf_info_ec)
          t_ec_init_map = wf_t_ec
          t_bb_init_map = average_se3([
              fk_fn(q) @ wf_t_ec @ det.t_cam_board
              for q, det in zip(qs_fit, dets_fit)
          ])
        else:
          t_ec_prior_map = p_ec
          cand_priors = replace(base_priors, ee_cam_info=None)
          t_ec_init_map = eih["T_ee_cam"]
          t_bb_init_map = t_bb_solved

        if len(qs_fit) >= 6 and not explicit_priors:
          eff_priors, loo_res = select_pixel_sigma_loocv(
              fk_fn,
              qs_fit,
              dets_fit,
              spec,
              k,
              d,
              t_ec_init_map,
              t_bb_init_map,
              t_ec_prior=t_ec_prior_map,
              base_priors=cand_priors,
          )
          res["loocv"] = loo_res
        else:
          eff_priors = cand_priors
          if len(qs_fit) >= 6:
            res["loocv"] = {
                **compute_map_loocv(
                    fk_fn,
                    qs_fit,
                    dets_fit,
                    spec,
                    k,
                    d,
                    t_ec_init_map,
                    t_bb_init_map,
                    t_ec_prior=t_ec_prior_map,
                    priors=eff_priors,
                ),
                "selected_pixel_sigma_px": float(eff_priors.pixel_sigma_px),
            }

        map_res = solve_joint_map(
            fk_fn,
            qs_fit,
            dets_fit,
            spec,
            k,
            d,
            t_ec_init_map,
            t_bb_init_map,
            t_ec_prior=t_ec_prior_map,
            priors=eff_priors,
        )
        map_res["inlier_indices"] = [
            fit_idxs[j]
            for j in map_res.get("inlier_indices", range(len(fit_idxs)))
        ]
        res["priors"] = eff_priors.to_dict()
        map_priors_used = eff_priors
        map_t_ec_prior_used = t_ec_prior_map
        res["map_joint_calibration"] = map_res
        res["joint_zero_offsets"] = map_res
        if map_res.get("accepted"):
          eih["T_ee_cam_unconstrained"] = eih["T_ee_cam"].copy()
          eih["T_ee_cam"] = map_res["T_ee_cam"]
          t_bb_solved = map_res["T_base_board"]
          eih["T_base_board"] = t_bb_solved
          eih["inlier_indices"] = list(map_res["inlier_indices"])
          eih["n_inliers"] = int(map_res["n_inliers"])
          eih["reproj_rmse_px"] = float(map_res["reproj_rmse_px"])
          eih["reproj_rmse_all_px"] = float(map_res["reproj_rmse_all_px"])
          if p_ec is not None:
            d_mm, d_deg = pose_delta_mm_deg(eih["T_ee_cam"], p_ec)
            eih["delta_vs_prior_mm"], eih["delta_vs_prior_deg"] = d_mm, d_deg
          t_bes = [fk_fn(q + map_res["dq_rad"]) for q in qs]
          res["tabletop_plane"] = solve_tabletop_plane(
              t_bb_solved, spec.board_thickness_mm
          )
      all_obj = spec.corner_obj_points()
      p_bb = (
          np.asarray(eih["T_base_board_prior"], np.float64)
          if eih.get("T_base_board_prior") is not None
          else None
      )
      per_pose, regressed = [], []
      for idx_p, (fn_p, st_p, det_p) in enumerate(zip(img_fns, stages, dets)):
        ra = _hand_eye_residuals(
            np.zeros(12),
            [t_bes[idx_p]],
            [det_p],
            all_obj,
            k,
            d,
            eih["T_ee_cam"],
            t_bb_solved,
        )
        after_px = (
            float(np.sqrt(np.mean(ra * ra) * 2.0)) if ra.size else float("nan")
        )
        rec: dict[str, Any] = {
            "image": fn_p,
            "stage": st_p,
            "after_px": after_px,
        }
        if p_ec is not None and p_bb is not None:
          rb = _hand_eye_residuals(
              np.zeros(12),
              [t_bes_raw[idx_p]],
              [det_p],
              all_obj,
              k,
              d,
              p_ec,
              p_bb,
          )
          before_px = (
              float(np.sqrt(np.mean(rb * rb) * 2.0))
              if rb.size
              else float("nan")
          )
          rec["before_px"] = before_px
          if (
              (st_p != "park" or len(elev_idxs) < 4)
              and math.isfinite(before_px)
              and math.isfinite(after_px)
              and after_px > before_px + 2.0
          ):
            regressed.append(rec)
        per_pose.append(rec)
      eih["per_pose_reproj_px"] = per_pose
      eih["max_pose_reproj_px"] = max(
          (float(r["after_px"]) for r in per_pose), default=float("nan")
      )
      eih["regressed_poses"] = regressed
      sweep_idxs = [i for i, st in enumerate(stages) if st != "park"]
      inlier_sweep = [
          i for i in eih.get("inlier_indices", []) if stages[i] != "park"
      ]
      pick_idxs = inlier_sweep or sweep_idxs
      mid = pick_idxs[len(pick_idxs) // 2] if pick_idxs else len(imgs) // 2
      t_cb_after = invert_se3(t_bes[mid] @ eih["T_ee_cam"]) @ t_bb_solved
      t_cb_before = (
          invert_se3(t_bes_raw[mid] @ p_ec)
          @ (p_bb if p_bb is not None else t_bb_solved)
          if p_ec is not None
          else None
      )
      lname = validate_safe_id(
          str(info.get("link_camera") or "wrist"), "camera name"
      )
      ov_l = render_board_overlay(
          imgs[mid], k, d, t_cb_after, spec, t_cam_board_before=t_cb_before
      )
      res["visual_checks"][f"board_overlay_{lname}"] = str(
          atomic_write_image(sdir / f"overlay_{lname}.png", ov_l)
      )
      park_idxs = [i for i, st in enumerate(stages) if st == "park"]
      if park_idxs:
        pi = park_idxs[0]
        t_cb_pa = invert_se3(t_bes[pi] @ eih["T_ee_cam"]) @ t_bb_solved
        t_cb_pb = (
            invert_se3(t_bes_raw[pi] @ p_ec)
            @ (p_bb if p_bb is not None else t_bb_solved)
            if p_ec is not None
            else None
        )
        ov_p = render_board_overlay(
            imgs[pi], k, d, t_cb_pa, spec, t_cam_board_before=t_cb_pb
        )
        res["visual_checks"][f"board_overlay_{lname}_park"] = str(
            atomic_write_image(sdir / f"overlay_{lname}_park.png", ov_p)
        )
      act_dq = (
          (res.get("joint_zero_offsets") or {}).get("active_joints", ())
          if (res.get("joint_zero_offsets") or {}).get("accepted")
          else ()
      )
      ho_res = _evaluate_heldout_elevated(
          t_bes_raw,
          qs,
          dets,
          imgs,
          img_fns,
          stages,
          spec,
          k,
          d,
          p_ec,
          fk_fn,
          active_dq_joints=act_dq if map_priors_used is None else (),
          map_priors=map_priors_used,
          map_t_ec_prior=map_t_ec_prior_used,
      )
      if ho_res is not None:
        res["heldout_elevated_eval"], ho_grid = ho_res
        res["visual_checks"][f"board_overlay_{lname}_heldout"] = str(
            atomic_write_image(sdir / f"overlay_{lname}_heldout.png", ho_grid)
        )

  world_out: dict[str, Any] = {}
  skipped_worlds: list[dict[str, Any]] = [
      {"name": str(sw["name"]), "error": str(sw.get("error", "unavailable"))}
      for sw in info.get("skipped_world_cameras") or []
      if isinstance(sw, Mapping) and sw.get("name")
  ]
  for we in info.get("world_cameras", []):
    wn, wi = validate_safe_id(we["name"], "camera name"), we.get("intrinsics")
    if not wi or "K" not in wi:
      continue
    wk, wd = np.asarray(wi["K"], np.float64).reshape(3, 3), np.asarray(
        wi.get("D", np.zeros(5)), np.float64
    ).reshape(-1)
    wp, img0, best_img, best_c, max_c, n_fr = [], None, None, -1, 0, 0
    world_dir = sdir / f"world_{wn}"
    _ensure_no_symlink(world_dir)
    imgs_list = sorted(we.get("images", []))
    if imgs_list:
      w_dfd = _open_dir_safe(world_dir)
      try:
        for fn in imgs_list:
          im = read_image_safe(
              validate_safe_id(str(fn), "world image filename"), dir_fd=w_dfd
          )
          img0 = im if img0 is None else img0
          det = detect_charuco(im, spec, wk, wd)
          n_fr += 1
          max_c = max(max_c, int(det.n_corners))
          if det.t_cam_board is not None:
            wp.append(det.t_cam_board)
            if int(det.n_corners) >= best_c:
              best_c = int(det.n_corners)
              best_img = im
      finally:
        os.close(w_dfd)
    if wp:
      wr = solve_world_camera(wp, None if is_floating else t_bb_solved)
      p_tbc = (
          np.asarray(we["T_base_cam_prior"], np.float64)
          if we.get("T_base_cam_prior") is not None
          else None
      )
      if p_tbc is not None:
        wr["T_base_cam_prior"] = p_tbc
      world_out[wn] = wr
      ov_src = best_img if best_img is not None else img0
      if ov_src is not None:
        t_cb_before = (
            invert_se3(p_tbc) @ t_bb_solved
            if (
                p_tbc is not None
                and t_bb_solved is not None
                and not is_floating
            )
            else None
        )
        ov = render_board_overlay(
            ov_src,
            wk,
            wd,
            wr["T_cam_board"],
            spec,
            t_cam_board_before=t_cb_before,
        )
        res["visual_checks"][f"board_overlay_{wn}"] = str(
            atomic_write_image(sdir / f"overlay_{wn}.png", ov)
        )
    elif n_fr > 0:
      skipped_worlds.append(
          {"name": wn, "n_frames": n_fr, "max_corners": max_c}
      )
  if skipped_worlds:
    res["skipped_world_cameras"] = skipped_worlds
  if world_out:
    res["world_cameras"] = world_out
    wnames = sorted(world_out)
    if len(wnames) >= 2:
      res["world_camera_pairs"] = {
          f"{a}_to_{b}": solve_camera_pair(
              [world_out[a]["T_cam_board"]], [world_out[b]["T_cam_board"]]
          )
          for i, a in enumerate(wnames)
          for b in wnames[i + 1 :]
      }

  if (sdir / "latency_wave.npz").is_file():
    ld = load_npz_safe(sdir / "latency_wave.npz")
    res["latency"] = solve_latency(
        ld["t_proprio"], ld["q_proprio"], ld["t_vis"], ld["vis_signal"]
    )
  rep_dir = sdir / "repeatability"
  _ensure_no_symlink(rep_dir)
  if (rep_dir / "samples.json").is_file():
    r_dfd = _open_dir_safe(rep_dir)
    try:
      rm = read_json_safe("samples.json", dir_fd=r_dfd)
      ri = rm.get("intrinsics")
      if ri and "K" in ri:
        rk, rd = np.asarray(ri["K"], np.float64).reshape(3, 3), np.asarray(
            ri.get("D", np.zeros(5)), np.float64
        ).reshape(-1)
      elif link_k_solved is not None and link_d_solved is not None:
        rk, rd = link_k_solved, link_d_solved
      else:
        rk, rd = None, None
      if rk is not None and rd is not None:
        rp = [
            d.t_cam_board
            for ent in rm.get("samples", [])
            if (
                d := detect_charuco(
                    read_image_safe(
                        validate_safe_id(
                            str(ent["image"]), "repeatability image filename"
                        ),
                        dir_fd=r_dfd,
                    ),
                    spec,
                    rk,
                    rd,
                )
            ).t_cam_board
            is not None
        ]
        res["repeatability"] = solve_repeatability(rp)
    finally:
      os.close(r_dfd)

  atomic_write_json(sdir / "calibration_result.json", res)
  atomic_write_bytes(
      sdir / "report.md", format_plain_english_report(res).encode("utf-8")
  )
  if robot_cal_path is not None:
    upd: dict[str, Any] = {"charuco_board_spec": spec.to_dict(), "cameras": {}}
    if "eye_in_hand" in res:
      link_cam = validate_safe_id(
          str(info.get("link_camera") or "wrist"), "camera name"
      )
      upd["cameras"][link_cam] = {
          "mount": "link",
          "T_ee_cam": res["eye_in_hand"]["T_ee_cam"],
          "reproj_rmse_px": res["eye_in_hand"]["reproj_rmse_px"],
      }
    for wn, wr in world_out.items():
      if "T_base_cam" in wr:
        upd["cameras"][wn] = {
            "mount": "world",
            "T_base_cam": wr["T_base_cam"],
            "T_world_cam": wr["T_base_cam"],
        }
    if "tabletop_plane" in res:
      upd["surface_z"] = res["tabletop_plane"]["table_z_m"]
      upd["tabletop_plane"] = res["tabletop_plane"]
    if (res.get("joint_zero_offsets") or {}).get("accepted"):
      upd["joint_zero_offsets_rad"] = res["joint_zero_offsets"]["dq_rad"]
    merge_robot_calibration(robot_cal_path, upd)
  return res


def _render_synthetic_board_view(
    spec: CharucoBoardSpec,
    k_mat: np.ndarray,
    t_cam_board: np.ndarray,
    img_wh: tuple[int, int] = (640, 480),
) -> np.ndarray:
  """Warps exact-aspect ChArUco texture (2x supersampled) into a camera view."""
  px_sq = 100
  tw, th = spec.squares_x * px_sq, spec.squares_y * px_sq
  tex = spec.render_image(tw, th, margin_px=0)
  bw, bh = spec.physical_size_m
  src = np.array(
      [[-0.5, -0.5], [tw - 0.5, -0.5], [tw - 0.5, th - 0.5], [-0.5, th - 0.5]],
      dtype=np.float32,
  )
  obj = np.array(
      [[0, 0, 0], [bw, 0, 0], [bw, bh, 0], [0, bh, 0]], dtype=np.float64
  )
  rv, tv = rvec_tvec_from_se3(t_cam_board)
  k2 = k_mat.copy()
  k2[0, 0], k2[1, 1] = 2.0 * k_mat[0, 0], 2.0 * k_mat[1, 1]
  k2[0, 2], k2[1, 2] = 2.0 * k_mat[0, 2] + 0.5, 2.0 * k_mat[1, 2] + 0.5
  dst = (
      cv2.projectPoints(obj, rv, tv, k2, np.zeros(5))[0]
      .reshape(4, 2)
      .astype(np.float32)
  )
  hi = cv2.warpPerspective(
      tex,
      cv2.getPerspectiveTransform(src, dst),
      (img_wh[0] * 2, img_wh[1] * 2),
      borderValue=210,
  )
  return cv2.cvtColor(
      cv2.resize(hi, img_wh, interpolation=cv2.INTER_AREA), cv2.COLOR_GRAY2BGR
  )


def preflight() -> dict[str, Any]:
  """Zero-motion synthetic check of cv2.aruco, PnP, intrinsics, and hand-eye."""
  check_cv2_aruco()
  spec = CharucoBoardSpec()
  k = np.array([[520.0, 0.0, 320.0], [0.0, 520.0, 240.0], [0.0, 0.0, 1.0]])
  d = np.zeros(5)
  t_ec_true = make_se3(
      cv2.Rodrigues(np.array([0.15, -0.05, 0.02]))[0], [0.02, -0.04, 0.06]
  )
  # Board lying face-up on tabletop: +X right, +Y toward -Y_base, +Z into table (-Z_base).
  t_bb_true = make_se3(np.diag([1.0, -1.0, -1.0]), [0.25, 0.08, 0.0])
  bc_base = t_bb_true[:3, 3] + t_bb_true[:3, :3] @ np.array(
      [spec.physical_size_m[0] * 0.5, spec.physical_size_m[1] * 0.5, 0.0]
  )
  offsets = [
      (0.0, 0.0, 0.42),
      (0.14, 0.05, 0.40),
      (-0.12, 0.08, 0.44),
      (0.05, -0.14, 0.39),
      (-0.10, -0.10, 0.41),
      (0.12, -0.06, 0.45),
  ]
  dets, t_bes = [], []
  for i, (dx, dy, dz) in enumerate(offsets):
    p_c = bc_base + np.array([dx, dy, dz])
    z_a = (bc_base - p_c) / np.linalg.norm(bc_base - p_c)
    up = np.array([math.sin(0.25 * i), math.cos(0.25 * i), 0.0])
    up = up - np.dot(up, z_a) * z_a
    y_a = -up / np.linalg.norm(up)
    x_a = np.cross(y_a, z_a)
    x_a /= np.linalg.norm(x_a)
    t_bc = make_se3(np.column_stack([x_a, np.cross(z_a, x_a), z_a]), p_c)
    det = detect_charuco(
        _render_synthetic_board_view(spec, k, invert_se3(t_bc) @ t_bb_true),
        spec,
        k,
        d,
        multiscale=False,
    )
    if det.t_cam_board is None:
      raise RuntimeError(f"Preflight detection failed on synthetic view {i}")
    dets.append(det)
    t_bes.append(t_bc @ invert_se3(t_ec_true))
  intr = calibrate_intrinsics_from_detections(dets, spec, (640, 480))
  eih = solve_eye_in_hand(t_bes, dets, spec, k, d, refine_reproj=True)
  err_mm, err_deg = pose_delta_mm_deg(eih["T_ee_cam"], t_ec_true)
  if err_mm > 3.0 or err_deg > 1.0 or intr["reproj_rmse_px"] > 1.5:
    raise RuntimeError(
        f"Preflight failed: ({err_mm:.2f}mm, {err_deg:.2f}deg, intr"
        f" {intr['reproj_rmse_px']:.2f}px)"
    )
  return {
      "ok": True,
      "cv2_version": getattr(cv2, "__version__", "unknown"),
      "hand_eye_err_mm": err_mm,
      "hand_eye_err_deg": err_deg,
      "intrinsics_rmse_px": intr["reproj_rmse_px"],
  }


def main(argv: Sequence[str] | None = None) -> int:
  p = argparse.ArgumentParser(description="ChArUco calibration core CLI.")
  sub = p.add_subparsers(dest="cmd", required=True)
  sub.add_parser("preflight")
  p_pdf = sub.add_parser("generate-board")
  add_board_args(p_pdf)
  p_pdf.add_argument("--output", required=True)
  p_pdf.add_argument("--paper", choices=("letter", "a4"), default="letter")
  p_pdf.add_argument("--dpi", type=int, default=300)
  p_in = sub.add_parser("calibrate-world-intrinsics")
  add_board_args(p_in)
  p_in.add_argument("--images-dir", required=True)
  p_in.add_argument("--output", required=True)
  p_s = sub.add_parser("solve")
  p_s.add_argument("--session-dir", required=True)
  p_s.add_argument("--robot-cal", default=None)
  args = p.parse_args(argv)
  if args.cmd == "preflight":
    print(json.dumps(preflight(), indent=2))
  elif args.cmd == "generate-board":
    print(
        "Wrote"
        f" {generate_board_pdf(board_spec_from_args(args), args.output, paper=args.paper, dpi=args.dpi)}"
    )
  elif args.cmd == "calibrate-world-intrinsics":
    spec = board_spec_from_args(args)
    dets, wh = [], None
    for f in sorted(pathlib.Path(args.images_dir).iterdir()):
      if f.suffix.lower() in (".png", ".jpg", ".jpeg", ".bmp"):
        im = read_image_safe(f)
        wh = (im.shape[1], im.shape[0])
        det = detect_charuco(im, spec)
        if det.n_corners >= 6:
          dets.append(det)
    if wh is None:
      raise RuntimeError(f"No images found in {args.images_dir}")
    res = calibrate_intrinsics_from_detections(dets, spec, wh)
    atomic_write_json(args.output, res)
    print(
        f"Calibrated {res['n_views']} views, RMSE={res['reproj_rmse_px']:.3f}px"
        f" -> {args.output}"
    )
  elif args.cmd == "solve":
    print(
        format_plain_english_report(
            solve_session(args.session_dir, robot_cal_path=args.robot_cal)
        )
    )
  return 0


if __name__ == "__main__":
  sys.exit(main())
