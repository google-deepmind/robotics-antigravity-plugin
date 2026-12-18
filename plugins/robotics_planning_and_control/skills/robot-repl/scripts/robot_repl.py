#!/usr/bin/env python3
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
"""Embodiment-agnostic live robot REPL daemon, client, and motion primitives.

Provides a persistent per-workspace Python runtime (Unix sockets with peer-UID
auth on POSIX; loopback TCP with random bearer token and user-only ACLs on
Windows) keeping robot handles, kinematics/IK, and camera grabbers alive across
agent turns, with:
  - Isolated `user_ns` execution so snippet variables never clobber internals.
  - Shared IK lock and per-arm motion locks for safe concurrent dual-arm calls.
  - Smooth cosine-eased joint interpolation (`move_q`) and closed-loop FK
    sag-trimming Cartesian moves (`go`, `nudge`).
  - Concurrent multi-camera JPEG tiling (`snap`) and ROI zooming (`crop`).
  - Guaranteed `park()` before `close()` on `stop`, `SIGINT`, or `SIGTERM`.
"""

from __future__ import annotations

import argparse
import ast
from collections.abc import Callable, Mapping, Sequence
import concurrent.futures
import contextlib
import ctypes
import dataclasses
import hashlib
import hmac
import importlib.util
import io
import json
import math
import os
import pathlib
import secrets
import signal
import socket
import stat
import struct
import sys
import threading
import time
import traceback
from typing import Any
import urllib.parse
import urllib.request

try:
  import fcntl
except ImportError:
  fcntl = None

import numpy as np

try:
  import cv2
except ImportError:
  cv2 = None

try:
  from PIL import Image
  from PIL import ImageDraw
  from PIL import ImageOps
except ImportError:
  Image = None
  ImageDraw = None
  ImageOps = None

DEFAULT_SOCKET_NAME = ".robot_repl.sock"


class ReplStoppedError(RuntimeError):
  """Raised when a motion primitive aborts because the REPL is stopping."""


@dataclasses.dataclass
class ArmAdapter:
  """Embodiment-agnostic callback bundle for one robot arm.

  Attributes:
    read_q: Zero-arg callable returning current arm joint positions (radians).
    cmd_q: Callable accepting target arm joint positions (`np.ndarray`).
    fk: Optional forward kinematics `fk(q) -> (pos_3, rot_3x3)` or `4x4` mat.
    ik: Optional inverse kinematics `ik(pos_3, rot_3x3, q_seed, **kw) -> q`.
    read_grip: Optional zero-arg callable returning current gripper value.
    cmd_grip: Optional callable commanding target gripper value using
      embodiment-native units and polarity (`grip_open_value`/
      `grip_closed_value` exposed via `state()[arm]`).
    read_eff: Optional zero-arg callable returning joint efforts/torques.
    park: Optional custom park callback run before `close()`.
    close: Optional teardown callback disabling torque/closing transport.
    abort: Optional zero-arg callback invoked immediately on `stop`/signal to
      interrupt in-flight trajectories before waiting for workers to exit.
    move_q: Optional trajectory callback `move_q(q_target, speed_rad_s)` used
      instead of streaming `cmd_q` steps for trajectory-based controllers.
    max_vel_rad_s: Per-arm speed ceiling enforced by `move_q` (rad/s).
    dt_s: Control period in seconds for smooth cosine interpolation.
    home_q: Optional rest pose; captured via `read_q()` at startup if `None`.
    grip_wait_s: Post-command settle time (s) used by `grip()` when
      `wait_s=None` (default `0.35`; set `0.0` when `cmd_grip` blocks).
    grip_open_value: Optional embodiment-native gripper value when open.
    grip_closed_value: Optional embodiment-native gripper value when closed.
    read_temp: Optional zero-arg callable returning motor temperatures (deg C)
      as a sequence or `{name: deg_c}` mapping (`None` omits thermal checks).
    temp_warn_c: Optional warning temperature threshold (deg C) logged once per
      command when `peak_temp_c >= temp_warn_c`.
    temp_max_c: Optional overheat cut-off temperature (deg C) blocking `move_q`
      and closing `grip` commands while still allowing opening toward
      `grip_open_value` and `park()`.
  """

  read_q: Callable[[], Sequence[float] | np.ndarray]
  cmd_q: Callable[[np.ndarray], None]
  fk: Callable[[np.ndarray], Any] | None = None
  ik: Callable[..., Sequence[float] | np.ndarray] | None = None
  read_grip: Callable[[], float] | None = None
  cmd_grip: Callable[[float], None] | None = None
  read_eff: Callable[[], Sequence[float] | np.ndarray] | None = None
  park: Callable[[], None] | None = None
  close: Callable[[], None] | None = None
  abort: Callable[[], None] | None = None
  move_q: Callable[[np.ndarray, float], None] | None = None
  max_vel_rad_s: float = 0.50
  dt_s: float = 0.02
  home_q: np.ndarray | None = None
  grip_wait_s: float = 0.35
  grip_open_value: float | None = None
  grip_closed_value: float | None = None
  read_temp: (
      Callable[[], Sequence[float] | Mapping[str, float] | np.ndarray] | None
  ) = None
  temp_warn_c: float | None = None
  temp_max_c: float | None = None


@dataclasses.dataclass
class ReplConfig:
  """Configuration returned by an adapter's `build_repl_config()`.

  Attributes:
    arms: Mapping from arm name (e.g., `"left"`, `"arm"`) to `ArmAdapter`.
    cameras: Mapping from camera name to zero-arg RGB `uint8` `(H, W, 3)` fn.
    extra_ns: Extra symbols injected into the REPL `user_ns` dictionary.
    close: Optional cell-level close callback run after all arms park.
    abort: Optional cell-level abort callback invoked immediately on
      `stop`/signal.
  """

  arms: dict[str, ArmAdapter]
  cameras: dict[str, Callable[[], np.ndarray]] = dataclasses.field(
      default_factory=dict
  )
  extra_ns: dict[str, Any] = dataclasses.field(default_factory=dict)
  close: Callable[[], None] | None = None
  abort: Callable[[], None] | None = None


def _parse_fk_result(raw: Any) -> tuple[np.ndarray, np.ndarray]:
  """Normalizes `(pos_3, rot_3x3)` or a `4x4` matrix into `(pos, rot)`."""
  if isinstance(raw, (tuple, list)) and len(raw) == 2:
    pos = np.asarray(raw[0], dtype=np.float64).reshape(3).copy()
    rot = np.asarray(raw[1], dtype=np.float64).reshape(3, 3).copy()
    return pos, rot
  mat = np.asarray(raw, dtype=np.float64)
  if mat.shape == (4, 4):
    return mat[:3, 3].copy(), mat[:3, :3].copy()
  raise ValueError(
      f"Expected fk() to return (pos_3, rot_3x3) or 4x4 matrix, got {type(raw)}"
  )


def _normalize_config(raw: ReplConfig | Mapping[str, Any]) -> ReplConfig:
  if isinstance(raw, ReplConfig):
    return raw
  if isinstance(raw, Mapping):
    return ReplConfig(
        arms=dict(raw["arms"]),
        cameras=dict(raw.get("cameras", {})),
        extra_ns=dict(raw.get("extra_ns", {})),
        close=raw.get("close"),
        abort=raw.get("abort"),
    )
  raise TypeError(
      "Adapter factory must return ReplConfig or dict, got"
      f" {type(raw).__name__}."
  )


_ERROR_ACCESS_DENIED = 5
_ERROR_ALREADY_EXISTS = 183
_STILL_ACTIVE = 259
_PROCESS_QUERY_LIMITED_INFORMATION = 0x1000
_SYNCHRONIZE = 0x00100000
_TOKEN_QUERY = 0x0008
_TOKEN_USER = 1
_SDDL_REVISION_1 = 1
_GENERIC_WRITE = 0x40000000
_CREATE_NEW = 1
_FILE_ATTRIBUTE_NORMAL = 0x80
_FILE_FLAG_OPEN_REPARSE_POINT = 0x00200000


class _SecurityAttributes(ctypes.Structure):
  _fields_ = [
      ("nLength", ctypes.c_uint32),
      ("lpSecurityDescriptor", ctypes.c_void_p),
      ("bInheritHandle", ctypes.c_int),
  ]


def _use_tcp_transport() -> bool:
  return sys.platform == "win32" or not hasattr(socket, "AF_UNIX")


def _win32_dlls() -> tuple[Any, Any]:
  """Loads and configures `kernel32` and `advapi32` Win32 DLL bindings."""
  kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
  advapi32 = ctypes.WinDLL("advapi32", use_last_error=True)

  kernel32.GetCurrentProcess.argtypes = []
  kernel32.GetCurrentProcess.restype = ctypes.c_void_p
  kernel32.OpenProcess.argtypes = [
      ctypes.c_uint32,
      ctypes.c_int,
      ctypes.c_uint32,
  ]
  kernel32.OpenProcess.restype = ctypes.c_void_p
  kernel32.GetExitCodeProcess.argtypes = [
      ctypes.c_void_p,
      ctypes.POINTER(ctypes.c_uint32),
  ]
  kernel32.GetExitCodeProcess.restype = ctypes.c_int
  kernel32.OpenMutexW.argtypes = [
      ctypes.c_uint32,
      ctypes.c_int,
      ctypes.c_wchar_p,
  ]
  kernel32.OpenMutexW.restype = ctypes.c_void_p
  kernel32.CreateMutexW.argtypes = [
      ctypes.c_void_p,
      ctypes.c_int,
      ctypes.c_wchar_p,
  ]
  kernel32.CreateMutexW.restype = ctypes.c_void_p
  kernel32.CloseHandle.argtypes = [ctypes.c_void_p]
  kernel32.CloseHandle.restype = ctypes.c_int
  kernel32.LocalFree.argtypes = [ctypes.c_void_p]
  kernel32.LocalFree.restype = ctypes.c_void_p
  kernel32.CreateFileW.argtypes = [
      ctypes.c_wchar_p,
      ctypes.c_uint32,
      ctypes.c_uint32,
      ctypes.c_void_p,
      ctypes.c_uint32,
      ctypes.c_uint32,
      ctypes.c_void_p,
  ]
  kernel32.CreateFileW.restype = ctypes.c_void_p
  kernel32.WriteFile.argtypes = [
      ctypes.c_void_p,
      ctypes.c_void_p,
      ctypes.c_uint32,
      ctypes.POINTER(ctypes.c_uint32),
      ctypes.c_void_p,
  ]
  kernel32.WriteFile.restype = ctypes.c_int

  advapi32.OpenProcessToken.argtypes = [
      ctypes.c_void_p,
      ctypes.c_uint32,
      ctypes.POINTER(ctypes.c_void_p),
  ]
  advapi32.OpenProcessToken.restype = ctypes.c_int
  advapi32.GetTokenInformation.argtypes = [
      ctypes.c_void_p,
      ctypes.c_int,
      ctypes.c_void_p,
      ctypes.c_uint32,
      ctypes.POINTER(ctypes.c_uint32),
  ]
  advapi32.GetTokenInformation.restype = ctypes.c_int
  advapi32.ConvertSidToStringSidW.argtypes = [
      ctypes.c_void_p,
      ctypes.POINTER(ctypes.c_void_p),
  ]
  advapi32.ConvertSidToStringSidW.restype = ctypes.c_int
  advapi32.ConvertStringSecurityDescriptorToSecurityDescriptorW.argtypes = [
      ctypes.c_wchar_p,
      ctypes.c_uint32,
      ctypes.POINTER(ctypes.c_void_p),
      ctypes.c_void_p,
  ]
  advapi32.ConvertStringSecurityDescriptorToSecurityDescriptorW.restype = (
      ctypes.c_int
  )
  return kernel32, advapi32


def _win32_last_error() -> int:
  return int(ctypes.get_last_error())


def _pid_is_alive_windows(pid: int) -> bool:
  kernel32, _ = _win32_dlls()
  handle = kernel32.OpenProcess(
      _PROCESS_QUERY_LIMITED_INFORMATION, 0, int(pid)
  )
  if not handle:
    return _win32_last_error() == _ERROR_ACCESS_DENIED
  try:
    exit_code = ctypes.c_uint32(0)
    if not kernel32.GetExitCodeProcess(handle, ctypes.byref(exit_code)):
      return False
    return int(exit_code.value) == _STILL_ACTIVE
  finally:
    kernel32.CloseHandle(handle)


def _pid_is_alive(pid: int) -> bool:
  if pid <= 0:
    return False
  if sys.platform == "win32":
    return _pid_is_alive_windows(pid)
  try:
    os.kill(pid, 0)
  except ProcessLookupError:
    return False
  except PermissionError:
    return True
  return True


def _windows_mutex_name(socket_path: pathlib.Path) -> str:
  norm = os.path.normcase(os.path.abspath(str(socket_path)))
  digest = hashlib.sha256(norm.encode("utf-8")).hexdigest()[:32]
  return f"Local\\robot_repl_{digest}"


def _windows_mutex_exists(socket_path: pathlib.Path) -> bool:
  kernel32, _ = _win32_dlls()
  name = _windows_mutex_name(socket_path)
  handle = kernel32.OpenMutexW(_SYNCHRONIZE, 0, name)
  if handle:
    kernel32.CloseHandle(handle)
    return True
  return _win32_last_error() == _ERROR_ACCESS_DENIED


def _acquire_windows_mutex(socket_path: pathlib.Path) -> int:
  kernel32, _ = _win32_dlls()
  name = _windows_mutex_name(socket_path)
  handle = kernel32.CreateMutexW(None, 0, name)
  if not handle:
    err = _win32_last_error()
    raise OSError(err, f"CreateMutexW failed for {name}: WinError {err}")
  if _win32_last_error() == _ERROR_ALREADY_EXISTS:
    kernel32.CloseHandle(handle)
    raise RuntimeError(
        f"A robot-repl server is already running for {socket_path}; "
        "use `stop` instead of launching a second."
    )
  return int(handle)


def _release_windows_mutex(handle: int | None) -> None:
  if handle:
    kernel32, _ = _win32_dlls()
    kernel32.CloseHandle(handle)


def _write_private_text_windows(path: pathlib.Path, content: str) -> None:
  """Atomically creates `path` with a user-only NTFS DACL and writes UTF-8."""
  kernel32, advapi32 = _win32_dlls()
  token_handle = ctypes.c_void_p()
  if not advapi32.OpenProcessToken(
      kernel32.GetCurrentProcess(), _TOKEN_QUERY, ctypes.byref(token_handle)
  ):
    err = _win32_last_error()
    raise PermissionError(f"OpenProcessToken failed: WinError {err}")

  sd_ptr = ctypes.c_void_p()
  try:
    needed = ctypes.c_uint32(0)
    advapi32.GetTokenInformation(
        token_handle, _TOKEN_USER, None, 0, ctypes.byref(needed)
    )
    if needed.value <= 0:
      err = _win32_last_error()
      raise PermissionError(f"GetTokenInformation size failed: WinError {err}")
    buf = ctypes.create_string_buffer(needed.value)
    if not advapi32.GetTokenInformation(
        token_handle, _TOKEN_USER, buf, needed.value, ctypes.byref(needed)
    ):
      err = _win32_last_error()
      raise PermissionError(f"GetTokenInformation failed: WinError {err}")
    psid = ctypes.c_void_p.from_buffer(buf).value
    if not psid:
      raise PermissionError("GetTokenInformation returned empty user SID.")

    sid_str_ptr = ctypes.c_void_p()
    if not advapi32.ConvertSidToStringSidW(psid, ctypes.byref(sid_str_ptr)):
      err = _win32_last_error()
      raise PermissionError(f"ConvertSidToStringSidW failed: WinError {err}")
    try:
      sid_str = ctypes.wstring_at(sid_str_ptr.value)
    finally:
      kernel32.LocalFree(sid_str_ptr)

    sddl = f"D:P(A;;FA;;;{sid_str})"
    if not advapi32.ConvertStringSecurityDescriptorToSecurityDescriptorW(
        sddl, _SDDL_REVISION_1, ctypes.byref(sd_ptr), None
    ):
      err = _win32_last_error()
      raise PermissionError(
          f"ConvertStringSecurityDescriptorToSecurityDescriptorW failed: "
          f"WinError {err}"
      )

    if path.is_symlink() or path.exists():
      path.unlink(missing_ok=True)

    sec_attrs = _SecurityAttributes(
        nLength=ctypes.sizeof(_SecurityAttributes),
        lpSecurityDescriptor=sd_ptr.value,
        bInheritHandle=0,
    )
    invalid_handle = ctypes.c_void_p(-1).value
    file_handle = kernel32.CreateFileW(
        str(path),
        _GENERIC_WRITE,
        0,
        ctypes.byref(sec_attrs),
        _CREATE_NEW,
        _FILE_ATTRIBUTE_NORMAL | _FILE_FLAG_OPEN_REPARSE_POINT,
        None,
    )
    if file_handle in (None, 0, -1, invalid_handle):
      err = _win32_last_error()
      raise OSError(err, f"CreateFileW failed for {path}: WinError {err}")

    raw_bytes = content.encode("utf-8")
    try:
      written_total = 0
      while written_total < len(raw_bytes):
        chunk = raw_bytes[written_total:]
        chunk_buf = ctypes.create_string_buffer(chunk, len(chunk))
        written_now = ctypes.c_uint32(0)
        ok = kernel32.WriteFile(
            file_handle,
            chunk_buf,
            len(chunk),
            ctypes.byref(written_now),
            None,
        )
        if not ok or written_now.value == 0:
          err = _win32_last_error()
          raise OSError(err, f"WriteFile failed for {path}: WinError {err}")
        written_total += int(written_now.value)
    except BaseException:
      kernel32.CloseHandle(file_handle)
      path.unlink(missing_ok=True)
      raise
    kernel32.CloseHandle(file_handle)
  finally:
    if sd_ptr.value:
      kernel32.LocalFree(sd_ptr)
    if token_handle.value:
      kernel32.CloseHandle(token_handle.value)


def _read_tcp_descriptor(socket_path: pathlib.Path) -> tuple[str, int, str]:
  """Reads and validates the Windows loopback TCP connection descriptor."""
  if socket_path.is_symlink():
    raise PermissionError(
        f"Refusing symlink socket descriptor {socket_path}."
    )
  flags = os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0)
  fd = os.open(str(socket_path), flags)
  with os.fdopen(fd, "r", encoding="utf-8") as fh:
    if not stat.S_ISREG(os.fstat(fh.fileno()).st_mode):
      raise PermissionError(
          f"Refusing non-regular socket descriptor {socket_path}."
      )
    text = fh.read(65537)
  if len(text) > 65536:
    raise ValueError(
        f"Socket descriptor {socket_path} exceeds 64 KiB limit."
    )
  raw = json.loads(text)
  if not isinstance(raw, Mapping):
    raise ValueError(
        f"Expected JSON descriptor object in {socket_path}, got "
        f"{type(raw).__name__}."
    )
  if raw.get("transport") != "tcp":
    raise ValueError(
        f"Unsupported REPL transport {raw.get('transport')!r} in {socket_path}."
    )
  host = raw.get("host")
  if host != "127.0.0.1":
    raise ValueError(f"Refusing non-loopback REPL host {host!r}.")
  port = raw.get("port")
  if isinstance(port, bool) or not isinstance(port, int) or not (1 <= port <= 65535):
    raise ValueError(f"Invalid REPL TCP port {port!r} in {socket_path}.")
  token = raw.get("token")
  if not isinstance(token, str) or len(token) < 32:
    raise ValueError(f"Invalid REPL auth token in {socket_path}.")
  return host, int(port), token


def _require_finite_array(values: Any, name: str) -> np.ndarray:
  arr = np.asarray(values, dtype=np.float64)
  if not np.all(np.isfinite(arr)):
    raise ValueError(f"Non-finite {name}: {arr.tolist()}")
  return arr


def _require_finite_float(
    value: Any,
    name: str,
    *,
    min_val: float | None = None,
    strict_pos: bool = False,
) -> float:
  fval = float(value)
  if not math.isfinite(fval):
    raise ValueError(f"{name} must be finite, got {value!r}.")
  if strict_pos and fval <= 0.0:
    raise ValueError(f"{name} must be > 0, got {value!r}.")
  if min_val is not None and fval < min_val:
    raise ValueError(f"{name} must be >= {min_val}, got {value!r}.")
  return fval


def _read_arm_temps(
    adapter: ArmAdapter,
) -> tuple[list[float] | dict[str, float], float] | None:
  """Reads optional motor temperatures (deg C) and peak temperature."""
  if adapter.read_temp is None:
    return None
  raw = adapter.read_temp()
  if raw is None:
    return None
  if isinstance(raw, Mapping):
    if not raw:
      return None
    temps_map: dict[str, float] = {}
    for key, val in raw.items():
      temps_map[str(key)] = _require_finite_float(val, f"temp_c[{key!r}]")
    return temps_map, max(temps_map.values())
  arr = _require_finite_array(raw, "temp_c").reshape(-1)
  if arr.size == 0:
    return None
  return arr.tolist(), float(np.max(arr))


def _check_peer_uid(conn: socket.socket) -> None:
  """Rejects Unix-socket peers whose effective UID != server EUID."""
  my_uid = os.geteuid()
  if hasattr(socket, "SO_PEERCRED"):
    cred = conn.getsockopt(
        socket.SOL_SOCKET, socket.SO_PEERCRED, struct.calcsize("iII")
    )
    _pid, peer_uid, _gid = struct.unpack("iII", cred)
    if peer_uid != my_uid:
      raise PermissionError(
          f"Rejected Unix socket peer UID {peer_uid} != {my_uid}."
      )
  elif sys.platform == "darwin":
    sol_local = getattr(socket, "SOL_LOCAL", 0)
    local_peercred = getattr(socket, "LOCAL_PEERCRED", 1)
    cred = conn.getsockopt(sol_local, local_peercred, 76)
    ver, peer_uid = struct.unpack_from("II", cred)
    if ver != 0 or peer_uid != my_uid:
      raise PermissionError(
          f"Rejected Unix socket peer UID {peer_uid} != {my_uid}."
      )
  else:
    raise PermissionError(
        f"Peer UID verification unsupported on platform {sys.platform!r}."
    )


def _read_pid_file_nofollow(pid_path: pathlib.Path) -> int:
  if pid_path.is_symlink():
    return -1
  flags = os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0)
  try:
    fd = os.open(str(pid_path), flags)
  except OSError:
    return -1
  try:
    with os.fdopen(fd, "r", encoding="utf-8") as fh:
      return int(fh.read().strip())
  except (OSError, ValueError):
    return -1


def _validate_unix_socket_path(
    socket_path: str | pathlib.Path,
) -> pathlib.Path:
  """Ensures `socket_path` fits the platform `AF_UNIX` sun_path byte limit."""
  sock_path = pathlib.Path(socket_path)
  max_bytes = 103 if sys.platform == "darwin" else 107
  encoded_len = len(os.fsencode(str(sock_path)))
  if encoded_len > max_bytes:
    raise ValueError(
        f"Unix socket path too long ({encoded_len} bytes > {max_bytes}-byte "
        f"AF_UNIX limit on {sys.platform}): {sock_path}. Pass a shorter "
        "--socket path (e.g. under $XDG_RUNTIME_DIR or a private 0o700 "
        "tempdir)."
    )
  return sock_path


def _check_socket_pid_available(socket_path: str | pathlib.Path) -> None:
  """Raises if `socket_path` is invalid or an active daemon already owns it."""
  if _use_tcp_transport():
    sock_path = pathlib.Path(socket_path)
    if _windows_mutex_exists(sock_path):
      raise RuntimeError(
          f"A robot-repl server is already running for {sock_path}. "
          "Use `stop` instead of launching a second."
      )
  else:
    sock_path = _validate_unix_socket_path(socket_path)
  pid_path = pathlib.Path(f"{sock_path}.pid")
  existing_pid = _read_pid_file_nofollow(pid_path)
  if _pid_is_alive(existing_pid) and existing_pid != os.getpid():
    raise RuntimeError(
        f"A robot-repl server is already running for {sock_path} "
        f"(pid={existing_pid}). Use `stop` instead of launching a second."
    )


def _close_config_transports(config: ReplConfig) -> None:
  """Closes arm/config transports once without parking or unlinking sockets."""
  seen_closes: list[Callable[[], None]] = []
  for adapter in config.arms.values():
    if adapter.close is not None and adapter.close not in seen_closes:
      seen_closes.append(adapter.close)
      try:
        adapter.close()
      except Exception:  # pylint: disable=broad-exception-caught
        traceback.print_exc(file=sys.stderr)
  if config.close is not None and config.close not in seen_closes:
    seen_closes.append(config.close)
    try:
      config.close()
    except Exception:  # pylint: disable=broad-exception-caught
      traceback.print_exc(file=sys.stderr)


def _send_json(conn: socket.socket, payload: Mapping[str, Any]) -> None:
  data = (json.dumps(dict(payload)) + "\n").encode("utf-8")
  conn.sendall(data)


def _recv_json(
    conn: socket.socket,
    *,
    max_bytes: int = 16 * 1024 * 1024,
    timeout_s: float | None = None,
) -> dict[str, Any] | None:
  if timeout_s is not None:
    conn.settimeout(float(timeout_s))
  chunks: list[bytes] = []
  total = 0
  while True:
    buf = conn.recv(65536)
    if not buf:
      break
    nl_idx = buf.find(b"\n")
    if nl_idx != -1:
      total += nl_idx
      if total > max_bytes:
        raise ValueError("RPC payload exceeds maximum allowed size.")
      chunks.append(buf[:nl_idx])
      break
    total += len(buf)
    if total > max_bytes:
      raise ValueError("RPC payload exceeds maximum allowed size.")
    chunks.append(buf)
  raw = b"".join(chunks).decode("utf-8", errors="strict").strip()
  if not raw:
    return None
  parsed = json.loads(raw)
  if not isinstance(parsed, dict):
    raise ValueError(
        f"Expected JSON object payload, got {type(parsed).__name__}."
    )
  return parsed


def _enhance_rgb(rgb: np.ndarray) -> np.ndarray:
  """Applies local contrast enhancement (CLAHE or autocontrast) to RGB."""
  arr = np.ascontiguousarray(rgb, dtype=np.uint8)
  if cv2 is not None:
    lab = cv2.cvtColor(arr, cv2.COLOR_RGB2LAB)
    l_chan, a_chan, b_chan = cv2.split(lab)
    clahe = cv2.createCLAHE(clipLimit=2.5, tileGridSize=(8, 8))
    merged = cv2.merge([clahe.apply(l_chan), a_chan, b_chan])
    return cv2.cvtColor(merged, cv2.COLOR_LAB2RGB)
  if Image is not None and ImageOps is not None:
    return np.asarray(
        ImageOps.autocontrast(Image.fromarray(arr, mode="RGB")),
        dtype=np.uint8,
    )
  return arr


def _annotate_rgb(rgb: np.ndarray, label: str) -> np.ndarray:
  """Draws a readable camera name badge on the top-left corner."""
  out = np.ascontiguousarray(rgb, dtype=np.uint8).copy()
  if cv2 is not None:
    cv2.rectangle(
        out,
        (0, 0),
        (min(out.shape[1], 14 * len(label) + 16), 28),
        (0, 0, 0),
        -1,
    )
    cv2.putText(
        out,
        label,
        (8, 20),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.55,
        (255, 255, 255),
        1,
        cv2.LINE_AA,
    )
    return out
  if Image is not None and ImageDraw is not None:
    pil_img = Image.fromarray(out, mode="RGB")
    draw = ImageDraw.Draw(pil_img)
    draw.rectangle(
        (0, 0, min(out.shape[1], 8 * len(label) + 16), 24), fill=(0, 0, 0)
    )
    draw.text((6, 5), label, fill=(255, 255, 255))
    return np.asarray(pil_img, dtype=np.uint8)
  return out


def _resize_rgb(rgb: np.ndarray, width: int, height: int) -> np.ndarray:
  if rgb.shape[1] == width and rgb.shape[0] == height:
    return rgb
  if cv2 is not None:
    interp = cv2.INTER_CUBIC if width > rgb.shape[1] else cv2.INTER_AREA
    return cv2.resize(rgb, (width, height), interpolation=interp)
  if Image is not None:
    resample = (
        Image.Resampling.BICUBIC
        if hasattr(Image, "Resampling")
        else Image.BICUBIC
    )
    return np.asarray(
        Image.fromarray(rgb, mode="RGB").resize((width, height), resample),
        dtype=np.uint8,
    )
  raise RuntimeError(
      "Neither `cv2` nor `PIL` is installed; cannot resize images."
  )


def _save_jpeg(rgb: np.ndarray, path: pathlib.Path, quality: int = 88) -> None:
  path.parent.mkdir(parents=True, exist_ok=True)
  arr = np.ascontiguousarray(rgb, dtype=np.uint8)
  if cv2 is not None:
    bgr = cv2.cvtColor(arr, cv2.COLOR_RGB2BGR)
    ok = cv2.imwrite(str(path), bgr, [cv2.IMWRITE_JPEG_QUALITY, int(quality)])
    if not ok:
      raise RuntimeError(f"Failed to write JPEG image to {path}")
    return
  if Image is not None:
    Image.fromarray(arr, mode="RGB").save(
        str(path), format="JPEG", quality=int(quality)
    )
    return
  raise RuntimeError(
      "Neither `cv2` nor `PIL` is installed; cannot save JPEG images."
  )


def _load_rgb(path: pathlib.Path) -> np.ndarray:
  if cv2 is not None:
    bgr = cv2.imread(str(path), cv2.IMREAD_COLOR)
    if bgr is None:
      raise FileNotFoundError(f"Could not read image: {path}")
    return cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
  if Image is not None:
    return np.asarray(Image.open(str(path)).convert("RGB"), dtype=np.uint8)
  raise RuntimeError(
      "Neither `cv2` nor `PIL` is installed; cannot load JPEG images."
  )


def _decode_rgb_bytes(raw: bytes, source_label: str) -> np.ndarray:
  if cv2 is not None:
    arr = np.frombuffer(raw, dtype=np.uint8)
    bgr = cv2.imdecode(arr, cv2.IMREAD_COLOR)
    if bgr is None:
      raise RuntimeError(f"Could not decode image from {source_label}")
    return cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
  if Image is not None:
    return np.asarray(
        Image.open(io.BytesIO(raw)).convert("RGB"), dtype=np.uint8
    )
  raise RuntimeError(
      "Neither `cv2` nor `PIL` is installed; cannot decode images."
  )


class _HttpOnlyRedirectHandler(urllib.request.HTTPRedirectHandler):
  """Rejects HTTP redirects pointing outside `http://` or `https://`."""

  def redirect_request(
      self,
      req: urllib.request.Request,
      fp: Any,
      code: int,
      msg: str,
      headers: Any,
      newurl: str,
  ) -> urllib.request.Request | None:
    scheme = urllib.parse.urlparse(newurl).scheme.lower()
    if scheme not in ("http", "https"):
      raise ValueError(f"Refusing non-HTTP(S) redirect target: {newurl!r}")
    return super().redirect_request(req, fp, code, msg, headers, newurl)


def _load_rgb_url(
    url: str, *, timeout_s: float = 5.0, max_bytes: int = 32 * 1024 * 1024
) -> np.ndarray:
  parsed = urllib.parse.urlparse(url)
  if parsed.scheme.lower() not in ("http", "https") or not parsed.netloc:
    raise ValueError(f"Invalid HTTP(S) camera URL: {url!r}")
  opener = urllib.request.OpenerDirector()
  opener.add_handler(urllib.request.HTTPHandler())
  if hasattr(urllib.request, "HTTPSHandler"):
    opener.add_handler(urllib.request.HTTPSHandler())
  opener.add_handler(urllib.request.HTTPErrorProcessor())
  opener.add_handler(_HttpOnlyRedirectHandler())
  req = urllib.request.Request(url, method="GET")
  with opener.open(req, timeout=float(timeout_s)) as resp:
    raw = resp.read(int(max_bytes) + 1)
  if len(raw) > max_bytes:
    raise ValueError(
        f"Image payload from {url} exceeded {max_bytes} byte limit."
    )
  return _decode_rgb_bytes(raw, url)


_IMAGE_CAMERA_SUFFIXES = frozenset({".jpg", ".jpeg", ".png", ".bmp", ".webp"})


def _parse_camera_source(raw: Any) -> int | str:
  if isinstance(raw, int):
    return raw
  text = str(raw).strip()
  return int(text) if text.isdigit() else text


def _is_http_camera_source(src: int | str) -> bool:
  if not isinstance(src, str):
    return False
  parsed = urllib.parse.urlparse(src)
  return parsed.scheme.lower() in ("http", "https") and bool(parsed.netloc)


def _is_image_camera_source(src: int | str) -> bool:
  return (
      isinstance(src, str)
      and not _is_http_camera_source(src)
      and pathlib.Path(src).suffix.lower() in _IMAGE_CAMERA_SUFFIXES
  )


def _looks_like_image_path(text: str) -> bool:
  return (
      os.sep in text
      or "/" in text
      or pathlib.Path(text).suffix.lower() in _IMAGE_CAMERA_SUFFIXES
  )


def _resolve_out_path(
    out_path: str | pathlib.Path | None,
    out: str | pathlib.Path | None,
    *,
    default: str | None = None,
) -> str | None:
  if out_path is not None and out is not None and str(out_path) != str(out):
    raise ValueError("Pass only one of out_path or out.")
  if out_path is not None:
    return str(out_path)
  if out is not None:
    return str(out)
  return default


def open_camera_callbacks(
    camera_specs: Sequence[str] | Mapping[str, Any] | None = None,
    *,
    flush_frames: int = 4,
    warmup_frames: int = 8,
    warmup_delay_s: float = 0.02,
    fourcc: str | None = "MJPG",
    width: int | None = 640,
    height: int | None = 480,
    fps: float | None = 15.0,
) -> tuple[dict[str, Callable[[], np.ndarray]], Callable[[], None]]:
  """Opens `cv2.VideoCapture` streams or image files for `name=source` specs.

  Returns `(cameras_dict, close_cameras_fn)`. Each camera callback returns an
  RGB `uint8` `(H, W, 3)` array (flushing stale OS buffer frames for live UVC
  streams, or reading a shared latest image file on demand).
  """
  if not camera_specs:
    return {}, (lambda: None)

  pairs: list[tuple[str, int | str]] = []
  if isinstance(camera_specs, Mapping):
    for name, src in camera_specs.items():
      pairs.append((str(name), _parse_camera_source(src)))
  else:
    for item in camera_specs:
      if "=" not in item:
        raise ValueError(
            f"Camera spec {item!r} must have `name=device_or_index` format."
        )
      name, src = item.split("=", 1)
      pairs.append((name.strip(), _parse_camera_source(src)))

  needs_cv2 = any(
      not _is_image_camera_source(src) and not _is_http_camera_source(src)
      for _, src in pairs
  )
  if needs_cv2 and cv2 is None:
    raise RuntimeError(
        "opencv-python (`cv2`) is required to open camera streams."
    )

  callbacks: dict[str, Callable[[], np.ndarray]] = {}
  captures: list[tuple[str, Any, threading.Lock]] = []
  try:
    for name, src in pairs:
      if _is_http_camera_source(src):
        img_url = str(src)
        callbacks[name] = lambda u=img_url: _load_rgb_url(u)
        continue
      if _is_image_camera_source(src):
        img_path = pathlib.Path(str(src))
        callbacks[name] = lambda p=img_path: _load_rgb(p)
        continue
      cap = cv2.VideoCapture(src)
      if not cap.isOpened():
        cap.release()
        raise RuntimeError(f"Failed to open camera {name!r} ({src!r}).")
      for prop_name, value in (
          ("CAP_PROP_BUFFERSIZE", 1),
          (
              "CAP_PROP_FOURCC",
              cv2.VideoWriter_fourcc(*fourcc)
              if fourcc and hasattr(cv2, "VideoWriter_fourcc")
              else None,
          ),
          ("CAP_PROP_FRAME_WIDTH", width),
          ("CAP_PROP_FRAME_HEIGHT", height),
          ("CAP_PROP_FPS", fps),
      ):
        if value is not None and hasattr(cv2, prop_name):
          try:
            cap.set(getattr(cv2, prop_name), value)
          except Exception:  # pylint: disable=broad-exception-caught
            pass
      for _ in range(max(0, int(warmup_frames))):
        cap.read()
        if warmup_delay_s > 0.0:
          time.sleep(float(warmup_delay_s))
      captures.append((name, cap, threading.Lock()))
  except BaseException:
    for _, cap, _ in captures:
      try:
        cap.release()
      except Exception:  # pylint: disable=broad-exception-caught
        pass
    raise

  def _make_reader(
      cam_name: str, cap_obj: Any, lock_obj: threading.Lock
  ) -> Callable[[], np.ndarray]:
    def _read() -> np.ndarray:
      with lock_obj:
        for _ in range(max(0, int(flush_frames))):
          cap_obj.grab()
        ok, bgr = cap_obj.read()
        if not ok or bgr is None:
          raise RuntimeError(f"Camera {cam_name!r} failed to capture a frame.")
        return cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)

    return _read

  for name, cap_obj, lock_obj in captures:
    callbacks[name] = _make_reader(name, cap_obj, lock_obj)

  def _close_all() -> None:
    for _, cap_obj, _ in captures:
      try:
        cap_obj.release()
      except Exception:  # pylint: disable=broad-exception-caught
        pass

  return callbacks, _close_all


def _tile_named_frames(
    named_frames: Sequence[tuple[str, np.ndarray]],
) -> np.ndarray:
  """Tiles `(name, rgb)` frames into a single horizontal or 2-column image."""
  annotated = [_annotate_rgb(frame, name) for name, frame in named_frames]
  if len(annotated) == 1:
    return annotated[0]
  target_h = max(int(img.shape[0]) for img in annotated)
  target_w = max(int(img.shape[1]) for img in annotated)
  cells = [_resize_rgb(img, target_w, target_h) for img in annotated]
  cols = 2 if len(cells) >= 4 else len(cells)
  rows = int(math.ceil(len(cells) / cols))
  canvas = np.zeros((rows * target_h, cols * target_w, 3), dtype=np.uint8)
  for idx, cell in enumerate(cells):
    row_i, col_i = divmod(idx, cols)
    y0, x0 = row_i * target_h, col_i * target_w
    canvas[y0 : y0 + target_h, x0 : x0 + target_w] = cell
  return canvas


class RobotReplServer:
  """Stateful local robot REPL server with drop-proof shutdown."""

  def __init__(
      self,
      config: ReplConfig | Mapping[str, Any],
      *,
      socket_path: str | pathlib.Path = DEFAULT_SOCKET_NAME,
      stop_grace_s: float = 2.0,
  ) -> None:
    self.config = _normalize_config(config)
    if not self.config.arms:
      raise ValueError("ReplConfig.arms must contain at least one ArmAdapter.")
    self.socket_path = pathlib.Path(socket_path)
    self.pid_path = pathlib.Path(f"{self.socket_path}.pid")
    self.stop_grace_s = _require_finite_float(
        stop_grace_s, "stop_grace_s", min_val=0.0
    )
    self._stop_event = threading.Event()
    self._abort_lock = threading.Lock()
    self._aborted = False
    self._ik_lock = threading.RLock()
    self._eval_lock = threading.Lock()
    self._arm_locks = {name: threading.Lock() for name in self.config.arms}
    self._snap_pool: concurrent.futures.ThreadPoolExecutor | None = (
        concurrent.futures.ThreadPoolExecutor(
            max_workers=max(1, len(self.config.cameras)),
            thread_name_prefix="repl-cam",
        )
        if self.config.cameras
        else None
    )
    self._home_q: dict[str, np.ndarray] = {}
    for name, adapter in self.config.arms.items():
      adapter.grip_wait_s = _require_finite_float(
          adapter.grip_wait_s, "grip_wait_s", min_val=0.0
      )
      if adapter.grip_open_value is not None:
        adapter.grip_open_value = _require_finite_float(
            adapter.grip_open_value, "grip_open_value"
        )
      if adapter.grip_closed_value is not None:
        adapter.grip_closed_value = _require_finite_float(
            adapter.grip_closed_value, "grip_closed_value"
        )
      if adapter.temp_warn_c is not None:
        adapter.temp_warn_c = _require_finite_float(
            adapter.temp_warn_c, "temp_warn_c", strict_pos=True
        )
      if adapter.temp_max_c is not None:
        adapter.temp_max_c = _require_finite_float(
            adapter.temp_max_c, "temp_max_c", strict_pos=True
        )
      if (
          adapter.temp_warn_c is not None
          and adapter.temp_max_c is not None
          and adapter.temp_warn_c > adapter.temp_max_c
      ):
        raise ValueError(
            f"Arm {name!r}: temp_warn_c ({adapter.temp_warn_c}) must be <= "
            f"temp_max_c ({adapter.temp_max_c})."
        )
      q0 = (
          _require_finite_array(
              adapter.home_q
              if adapter.home_q is not None
              else adapter.read_q(),
              f"home_q[{name!r}]",
          )
          .reshape(-1)
          .copy()
      )
      self._home_q[name] = q0
      adapter.home_q = q0.copy()
    self.user_ns: dict[str, Any] = {}
    self.reset_ns()
    self._closed = False
    self._sock: socket.socket | None = None
    self._pid_lock_fd: int | None = None
    self._auth_token: str | None = None
    self._win_mutex: int | None = None

  def _get_arm(self, arm: str) -> ArmAdapter:
    if arm not in self.config.arms:
      valid = sorted(self.config.arms.keys())
      raise KeyError(f"Unknown arm {arm!r}; available: {valid}")
    return self.config.arms[arm]

  def _trigger_abort(self) -> None:
    """Signals stop_event and runs each unique abort callback once."""
    self._stop_event.set()
    with self._abort_lock:
      if self._aborted:
        return
      self._aborted = True
    seen: list[Callable[[], None]] = []
    for adapter in self.config.arms.values():
      if adapter.abort is not None and adapter.abort not in seen:
        seen.append(adapter.abort)
    if self.config.abort is not None and self.config.abort not in seen:
      seen.append(self.config.abort)
    for fn in seen:
      try:
        fn()
      except Exception:  # pylint: disable=broad-exception-caught
        traceback.print_exc(file=sys.stderr)

  def _repl_sleep(self, seconds: float) -> None:
    dur = _require_finite_float(seconds, "seconds", min_val=0.0)
    if self._stop_event.wait(timeout=dur) or self._stop_event.is_set():
      raise ReplStoppedError("REPL server stopping; sleep aborted.")

  def reset_ns(self) -> None:
    """Restores built-in REPL helpers inside `user_ns` without reconnecting."""
    self.user_ns.clear()
    self.user_ns.update({
        "np": np,
        "math": math,
        "time": time,
        "sleep": self._repl_sleep,
        "arms": dict(self.config.arms),
        "home": {k: v.copy() for k, v in self._home_q.items()},
        "ik_lock": self._ik_lock,
        "state": self.state,
        "move_q": self.move_q,
        "go": self.go,
        "nudge": self.nudge,
        "grip": self.grip,
        "both": self.both,
        "snap": self.snap,
        "crop": self.crop,
        "park": self.park,
        "reset_ns": self.reset_ns,
    })
    for key, val in self.config.extra_ns.items():
      self.user_ns[key] = val

  def _check_arm_thermal(
      self, name: str, adapter: ArmAdapter
  ) -> dict[str, Any] | None:
    del name
    parsed = _read_arm_temps(adapter)
    if parsed is None:
      return None
    temps, peak = parsed
    if adapter.temp_max_c is not None and peak >= adapter.temp_max_c:
      status = "overheat"
    elif adapter.temp_warn_c is not None and peak >= adapter.temp_warn_c:
      status = "warn"
    else:
      status = "ok"
    return {"temp_c": temps, "peak_temp_c": peak, "temp_status": status}

  def _enforce_thermal_guard(
      self,
      arm: str,
      adapter: ArmAdapter,
      *,
      allow_grip_release: bool = False,
      target_grip: float | None = None,
  ) -> None:
    info = self._check_arm_thermal(arm, adapter)
    if info is None:
      return
    status = info["temp_status"]
    peak = info["peak_temp_c"]
    if status == "overheat":
      if (
          allow_grip_release
          and target_grip is not None
          and adapter.grip_open_value is not None
      ):
        open_val = float(adapter.grip_open_value)
        if abs(target_grip - open_val) <= 1e-6:
          return
        if adapter.read_grip is not None:
          cur_grip = float(adapter.read_grip())
          if math.isfinite(cur_grip) and abs(target_grip - open_val) < abs(
              cur_grip - open_val
          ):
            return
      raise RuntimeError(
          f"Arm {arm!r} overheated (peak {peak:.1f} C >= "
          f"{adapter.temp_max_c:.1f} C); call park({arm!r}) or let motors "
          "cool before further motion."
      )
    if status == "warn":
      sys.stderr.write(
          f"[robot-repl] Warning: arm {arm!r} motor peak temperature "
          f"{peak:.1f} C >= {adapter.temp_warn_c:.1f} C.\n"
      )

  def state(self, arm: str | None = None) -> dict[str, Any]:
    """Returns current joint, FK pose, gripper, effort, and temp readings."""
    names = [arm] if arm is not None else list(self.config.arms.keys())
    out: dict[str, Any] = {}
    for name in names:
      adapter = self._get_arm(name)
      q_arr = np.asarray(adapter.read_q(), dtype=np.float64).reshape(-1)
      entry: dict[str, Any] = {"q": q_arr.tolist()}
      if adapter.fk is not None:
        with self._ik_lock:
          pos, rot = _parse_fk_result(adapter.fk(q_arr))
        entry["pos"] = pos.tolist()
        entry["rot"] = rot.tolist()
      if adapter.read_grip is not None:
        entry["grip"] = float(adapter.read_grip())
      if adapter.grip_open_value is not None:
        entry["grip_open"] = float(adapter.grip_open_value)
      if adapter.grip_closed_value is not None:
        entry["grip_closed"] = float(adapter.grip_closed_value)
      if adapter.read_eff is not None:
        eff = np.asarray(adapter.read_eff(), dtype=np.float64).reshape(-1)
        entry["eff"] = eff.tolist()
      thermal = self._check_arm_thermal(name, adapter)
      if thermal is not None:
        entry.update(thermal)
      out[name] = entry
    return out

  def move_q(
      self,
      arm: str,
      q_target: Sequence[float] | np.ndarray,
      *,
      speed: float | None = None,
      dt_s: float | None = None,
      duration_s: float | None = None,
  ) -> np.ndarray:
    """Moves `arm` smoothly to `q_target` via cosine interpolation."""
    if self._stop_event.is_set():
      raise ReplStoppedError(f"REPL server stopping; move_q({arm!r}) aborted.")
    adapter = self._get_arm(arm)
    q1 = _require_finite_array(q_target, "q_target").reshape(-1)
    cap = max(
        1e-3,
        _require_finite_float(
            adapter.max_vel_rad_s, "max_vel_rad_s", strict_pos=True
        ),
    )
    eff_speed = (
        cap
        if speed is None
        else max(
            1e-3,
            min(_require_finite_float(speed, "speed", strict_pos=True), cap),
        )
    )
    step_dt = max(
        1e-4,
        _require_finite_float(
            adapter.dt_s if dt_s is None else dt_s, "dt_s", strict_pos=True
        ),
    )
    extra_dur = (
        _require_finite_float(duration_s, "duration_s", min_val=0.0)
        if duration_s is not None
        else 0.0
    )
    with self._arm_locks[arm]:
      if self._stop_event.is_set():
        raise ReplStoppedError(
            f"REPL server stopping; move_q({arm!r}) aborted."
        )
      self._enforce_thermal_guard(arm, adapter)
      q0 = _require_finite_array(adapter.read_q(), f"read_q[{arm!r}]").reshape(
          -1
      )
      if q0.shape != q1.shape:
        raise ValueError(
            f"Joint vector length mismatch for {arm!r}: "
            f"expected {q0.shape}, got {q1.shape}"
        )
      max_dq = float(np.max(np.abs(q1 - q0))) if q0.size else 0.0
      if max_dq < 1e-6:
        if adapter.move_q is not None:
          adapter.move_q(q1.copy(), eff_speed)
        else:
          adapter.cmd_q(q1.copy())
        return np.asarray(adapter.read_q(), dtype=np.float64).reshape(-1)
      if adapter.move_q is not None:
        adapter.move_q(q1.copy(), eff_speed)
        return np.asarray(adapter.read_q(), dtype=np.float64).reshape(-1)
      min_dur = 0.5 * math.pi * max_dq / eff_speed
      dur = max(0.04, min_dur, extra_dur)
      n_steps = max(2, int(math.ceil(dur / step_dt)))
      actual_dt = dur / n_steps
      for idx in range(1, n_steps + 1):
        if self._stop_event.is_set():
          raise ReplStoppedError(
              f"REPL server stopping; move_q({arm!r}) aborted."
          )
        ease = 0.5 * (1.0 - math.cos(math.pi * (idx / n_steps)))
        q_cmd = q0 + ease * (q1 - q0)
        t_start = time.monotonic()
        adapter.cmd_q(q_cmd)
        rem = actual_dt - (time.monotonic() - t_start)
        if rem > 0.0 and self._stop_event.wait(timeout=rem):
          raise ReplStoppedError(
              f"REPL server stopping; move_q({arm!r}) aborted."
          )
      return np.asarray(adapter.read_q(), dtype=np.float64).reshape(-1)

  def grip(
      self, arm: str, value: float, *, wait_s: float | None = None
  ) -> float | None:
    """Commands `arm`'s gripper (in embodiment-native units/polarity)."""
    if self._stop_event.is_set():
      raise ReplStoppedError(f"REPL server stopping; grip({arm!r}) aborted.")
    adapter = self._get_arm(arm)
    if adapter.cmd_grip is None:
      raise RuntimeError(f"Arm {arm!r} has no cmd_grip callback configured.")
    val_f = _require_finite_float(value, "value")
    eff_wait = adapter.grip_wait_s if wait_s is None else wait_s
    wait_f = _require_finite_float(eff_wait, "wait_s", min_val=0.0)
    with self._arm_locks[arm]:
      if self._stop_event.is_set():
        raise ReplStoppedError(f"REPL server stopping; grip({arm!r}) aborted.")
      self._enforce_thermal_guard(
          arm,
          adapter,
          allow_grip_release=True,
          target_grip=val_f,
      )
      adapter.cmd_grip(val_f)
      if wait_f > 0.0 and self._stop_event.wait(timeout=wait_f):
        raise ReplStoppedError(f"REPL server stopping; grip({arm!r}) aborted.")
      if adapter.read_grip is not None:
        return float(adapter.read_grip())
      return val_f

  def go(
      self,
      arm: str,
      pos: Sequence[float] | np.ndarray,
      rot: Sequence[Sequence[float]] | np.ndarray | None = None,
      *,
      q_seed: Sequence[float] | np.ndarray | None = None,
      grip: float | None = None,
      speed: float | None = None,
      trim_iters: int = 0,
      trim_tol_m: float = 0.002,
      trim_max_m: float = 0.03,
      settle_s: float = 0.05,
      **ik_kwargs: Any,
  ) -> dict[str, Any]:
    """Moves `arm` to Cartesian `(pos, rot)` with optional FK sag trim."""
    if self._stop_event.is_set():
      raise ReplStoppedError(f"REPL server stopping; go({arm!r}) aborted.")
    adapter = self._get_arm(arm)
    if adapter.fk is None or adapter.ik is None:
      raise RuntimeError(
          f"Arm {arm!r} requires both fk and ik callbacks for go()."
      )
    target_pos = _require_finite_array(pos, "pos").reshape(3)
    rot_arg = (
        _require_finite_array(rot, "rot").reshape(3, 3)
        if rot is not None
        else None
    )
    seed_arg = (
        _require_finite_array(q_seed, "q_seed").reshape(-1)
        if q_seed is not None
        else None
    )
    grip_f = _require_finite_float(grip, "grip") if grip is not None else None
    speed_f = (
        _require_finite_float(speed, "speed", strict_pos=True)
        if speed is not None
        else None
    )
    trim_n = int(trim_iters)
    if trim_n < 0:
      raise ValueError(f"trim_iters must be >= 0, got {trim_iters!r}.")
    tol_m = _require_finite_float(trim_tol_m, "trim_tol_m", min_val=0.0)
    max_m = _require_finite_float(trim_max_m, "trim_max_m", min_val=0.0)
    settle_f = _require_finite_float(settle_s, "settle_s", min_val=0.0)

    with self._ik_lock:
      q_live = np.asarray(adapter.read_q(), dtype=np.float64).reshape(-1)
      if seed_arg is None:
        seed_arr = q_live
      else:
        if seed_arg.shape != q_live.shape:
          raise ValueError(
              f"q_seed length mismatch for {arm!r}: "
              f"expected {q_live.shape}, got {seed_arg.shape}"
          )
        seed_arr = seed_arg
      if rot_arg is None:
        _, target_rot = _parse_fk_result(adapter.fk(q_live))
      else:
        target_rot = rot_arg
      q_goal = np.asarray(
          adapter.ik(target_pos, target_rot, seed_arr, **ik_kwargs),
          dtype=np.float64,
      ).reshape(-1)
    q_reached = self.move_q(arm, q_goal, speed=speed_f)

    trim_capped = False
    if trim_n > 0:
      bias = np.zeros(3, dtype=np.float64)
      trim_speed = min(
          float(adapter.max_vel_rad_s),
          speed_f if speed_f is not None else float(adapter.max_vel_rad_s),
          0.35,
      )
      for _ in range(trim_n):
        if self._stop_event.is_set():
          raise ReplStoppedError(f"REPL server stopping; go({arm!r}) aborted.")
        if settle_f > 0.0 and self._stop_event.wait(timeout=settle_f):
          raise ReplStoppedError(f"REPL server stopping; go({arm!r}) aborted.")
        q_cur = np.asarray(adapter.read_q(), dtype=np.float64).reshape(-1)
        with self._ik_lock:
          cur_pos, _ = _parse_fk_result(adapter.fk(q_cur))
        err = target_pos - cur_pos
        if float(np.linalg.norm(err)) <= tol_m:
          break
        next_bias = bias + err
        next_norm = float(np.linalg.norm(next_bias))
        if max_m > 0.0 and next_norm > max_m:
          next_bias = next_bias * (max_m / next_norm)
        elif max_m == 0.0:
          next_bias.fill(0.0)
        q_trim: np.ndarray | None = None
        chosen_bias = bias
        for scale in (1.0, 0.5):
          cand_bias = bias + scale * (next_bias - bias)
          with self._ik_lock:
            try:
              q_trim = np.asarray(
                  adapter.ik(
                      target_pos + cand_bias, target_rot, q_cur, **ik_kwargs
                  ),
                  dtype=np.float64,
              ).reshape(-1)
              chosen_bias = cand_bias
              break
            except ValueError:
              continue
        if q_trim is None:
          trim_capped = True
          break
        bias = chosen_bias
        q_reached = self.move_q(arm, q_trim, speed=trim_speed)

    grip_val: float | None = None
    if grip_f is not None:
      grip_val = self.grip(arm, grip_f)
    elif adapter.read_grip is not None:
      grip_val = float(adapter.read_grip())

    with self._ik_lock:
      final_pos, final_rot = _parse_fk_result(adapter.fk(q_reached))
    result: dict[str, Any] = {
        "q": q_reached.tolist(),
        "pos": final_pos.tolist(),
        "rot": final_rot.tolist(),
        "grip": grip_val,
    }
    if trim_capped:
      result["trim_capped"] = True
    return result

  def nudge(
      self,
      arm: str,
      dx: float = 0.0,
      dy: float = 0.0,
      dz: float = 0.0,
      *,
      rot: Sequence[Sequence[float]] | np.ndarray | None = None,
      grip: float | None = None,
      speed: float | None = None,
      trim_iters: int = 0,
      **ik_kwargs: Any,
  ) -> dict[str, Any]:
    """Increments `arm`'s live FK position by `(dx, dy, dz)` in meters."""
    adapter = self._get_arm(arm)
    if adapter.fk is None:
      raise RuntimeError(f"Arm {arm!r} requires fk callback for nudge().")
    delta = np.array(
        [
            _require_finite_float(dx, "dx"),
            _require_finite_float(dy, "dy"),
            _require_finite_float(dz, "dz"),
        ],
        dtype=np.float64,
    )
    with self._ik_lock:
      q_cur = np.asarray(adapter.read_q(), dtype=np.float64).reshape(-1)
      cur_pos, cur_rot = _parse_fk_result(adapter.fk(q_cur))
    target_pos = cur_pos + delta
    target_rot = cur_rot if rot is None else rot
    return self.go(
        arm,
        target_pos,
        target_rot,
        grip=grip,
        speed=speed,
        trim_iters=trim_iters,
        **ik_kwargs,
    )

  def both(self, actions: Mapping[str, Callable[[], Any]]) -> dict[str, Any]:
    """Runs arm action callables concurrently and returns `{name: result}`."""
    if not actions:
      return {}
    with concurrent.futures.ThreadPoolExecutor(
        max_workers=len(actions)
    ) as pool:
      futs = {name: pool.submit(fn) for name, fn in actions.items()}
      return {name: fut.result() for name, fut in futs.items()}

  def snap(
      self,
      cams: str | pathlib.Path | Sequence[str] | None = None,
      *,
      out_path: str | pathlib.Path | None = None,
      out: str | pathlib.Path | None = None,
      tile: bool = True,
      enhance: bool = False,
      quality: int = 88,
  ) -> list[str]:
    """Captures camera frames concurrently and saves tiled or split JPEGs."""
    if not self.config.cameras:
      raise RuntimeError("No cameras configured in ReplConfig.cameras.")
    resolved_out = _resolve_out_path(out_path, out, default=None)
    if cams is None:
      selected = list(self.config.cameras.keys())
    elif isinstance(cams, (str, pathlib.Path)):
      cam_str = str(cams)
      if cam_str in self.config.cameras:
        selected = [cam_str]
      elif resolved_out is None and _looks_like_image_path(cam_str):
        resolved_out = cam_str
        selected = list(self.config.cameras.keys())
      else:
        raise KeyError(
            f"Unknown camera {cam_str!r}; available:"
            f" {sorted(self.config.cameras.keys())}"
        )
    else:
      selected = list(cams)
    if not selected:
      raise ValueError("At least one camera must be selected.")
    for cam_name in selected:
      if cam_name not in self.config.cameras:
        raise KeyError(
            f"Unknown camera {cam_name!r}; available:"
            f" {sorted(self.config.cameras.keys())}"
        )
    if self._stop_event.is_set():
      raise ReplStoppedError("REPL server stopping; snap() aborted.")
    pool = self._snap_pool
    if pool is None:
      raise RuntimeError("REPL camera executor is shut down.")
    futs = {name: pool.submit(self.config.cameras[name]) for name in selected}
    frames: list[tuple[str, np.ndarray]] = []
    for name in selected:
      rgb = np.ascontiguousarray(futs[name].result(), dtype=np.uint8)
      if enhance:
        rgb = _enhance_rgb(rgb)
      frames.append((name, rgb))

    target = pathlib.Path("snap.jpg" if resolved_out is None else resolved_out)
    if tile:
      canvas = _tile_named_frames(frames)
      _save_jpeg(canvas, target, quality=quality)
      return [str(target)]

    saved: list[str] = []
    stem = target.stem
    suffix = target.suffix or ".jpg"
    for name, rgb in frames:
      per_cam = target.parent / f"{stem}_{name}{suffix}"
      _save_jpeg(_annotate_rgb(rgb, name), per_cam, quality=quality)
      saved.append(str(per_cam))
    return saved

  def crop(
      self,
      img_path: str | pathlib.Path,
      box_xyxy: Sequence[int | float],
      *,
      out_path: str | pathlib.Path = "crop.jpg",
      scale: float = 3.0,
      enhance: bool = False,
      quality: int = 90,
  ) -> str:
    """Crops `[x0, y0, x1, y1]` from `img_path`, upscales, and saves JPEG."""
    rgb = _load_rgb(pathlib.Path(img_path))
    height, width = int(rgb.shape[0]), int(rgb.shape[1])
    x0, y0, x1, y1 = [int(round(float(v))) for v in box_xyxy]
    x0 = max(0, min(x0, width - 1))
    y0 = max(0, min(y0, height - 1))
    x1 = max(x0 + 1, min(x1, width))
    y1 = max(y0 + 1, min(y1, height))
    patch = np.ascontiguousarray(rgb[y0:y1, x0:x1], dtype=np.uint8)
    if enhance:
      patch = _enhance_rgb(patch)
    scale_f = max(0.1, _require_finite_float(scale, "scale", strict_pos=True))
    if abs(scale_f - 1.0) > 1e-3:
      new_w = max(1, int(round(patch.shape[1] * scale_f)))
      new_h = max(1, int(round(patch.shape[0] * scale_f)))
      patch = _resize_rgb(patch, new_w, new_h)
    dest = pathlib.Path(out_path)
    _save_jpeg(patch, dest, quality=quality)
    return str(dest)

  def _default_park_locked(self, name: str, adapter: ArmAdapter) -> None:
    home_q = self._home_q[name]
    q0 = _require_finite_array(adapter.read_q(), f"read_q[{name!r}]").reshape(
        -1
    )
    max_dq = float(np.max(np.abs(home_q - q0))) if q0.size else 0.0
    if max_dq > 1e-3:
      park_speed = min(0.50, max(1e-3, float(adapter.max_vel_rad_s)))
      if adapter.move_q is not None:
        adapter.move_q(home_q.copy(), park_speed)
        return
      min_dur = max(0.3, 0.5 * math.pi * max_dq / park_speed)
      step_dt = max(1e-4, float(adapter.dt_s))
      n_steps = max(2, int(math.ceil(min_dur / step_dt)))
      actual_dt = min_dur / n_steps
      for idx in range(1, n_steps + 1):
        ease = 0.5 * (1.0 - math.cos(math.pi * (idx / n_steps)))
        t0 = time.monotonic()
        adapter.cmd_q(q0 + ease * (home_q - q0))
        rem = actual_dt - (time.monotonic() - t0)
        if rem > 0.0:
          time.sleep(rem)

  def _park_arm(self, name: str, adapter: ArmAdapter) -> None:
    with self._arm_locks[name]:
      if adapter.park is not None:
        adapter.park()
      else:
        self._default_park_locked(name, adapter)

  def park(self, arm: str | None = None) -> dict[str, bool]:
    """Parks one or all arms cleanly to their initial rest pose."""
    names = [arm] if arm is not None else list(self.config.arms.keys())
    results: dict[str, bool] = {}
    for name in names:
      adapter = self._get_arm(name)
      self._park_arm(name, adapter)
      results[name] = True
    return results

  def eval_code(self, code: str) -> dict[str, Any]:
    """Executes Python snippet in isolated `user_ns`, capturing output."""
    buf_out = io.StringIO()
    buf_err = io.StringIO()
    result_repr: str | None = None
    ok = True
    error_msg: str | None = None
    tb_text: str | None = None
    with self._eval_lock:
      try:
        tree = ast.parse(code, mode="exec")
        with (
            contextlib.redirect_stdout(buf_out),
            contextlib.redirect_stderr(buf_err),
        ):
          if tree.body and isinstance(tree.body[-1], ast.Expr):
            prefix = ast.Module(body=tree.body[:-1], type_ignores=[])
            tail = ast.Expression(body=tree.body[-1].value)
            if prefix.body:
              code_prefix = compile(prefix, "<repl>", "exec")
              exec(code_prefix, self.user_ns)  # pylint: disable=exec-used
            code_tail = compile(tail, "<repl>", "eval")
            val = eval(code_tail, self.user_ns)  # pylint: disable=eval-used
            if val is not None:
              self.user_ns["_"] = val
              result_repr = repr(val)
          else:
            code_all = compile(tree, "<repl>", "exec")
            exec(code_all, self.user_ns)  # pylint: disable=exec-used
      except BaseException as exc:  # pylint: disable=broad-exception-caught
        ok = False
        error_msg = f"{type(exc).__name__}: {exc}"
        tb_text = traceback.format_exc()
    return {
        "ok": ok,
        "stdout": buf_out.getvalue(),
        "stderr": buf_err.getvalue(),
        "repr": result_repr,
        "error": error_msg,
        "traceback": tb_text,
    }

  def _handle_request(self, req: Mapping[str, Any]) -> dict[str, Any]:
    action = str(req.get("action", "")).strip()
    if action == "ping":
      return {"ok": True, "pid": os.getpid(), "arms": list(self.config.arms)}
    if action == "state":
      return {"ok": True, "state": self.state(arm=req.get("arm"))}
    if action == "eval":
      return self.eval_code(str(req.get("code", "")))
    if action == "snap":
      paths = self.snap(
          cams=req.get("cams"),
          out_path=req.get("out_path"),
          out=req.get("out"),
          tile=bool(req.get("tile", True)),
          enhance=bool(req.get("enhance", False)),
          quality=int(req.get("quality", 88)),
      )
      return {"ok": True, "paths": paths}
    if action == "park":
      return {"ok": True, "parked": self.park(arm=req.get("arm"))}
    if action == "stop":
      self._trigger_abort()
      return {"ok": True, "stopping": True}
    return {"ok": False, "error": f"Unknown action: {action!r}"}

  def _serve_client(self, conn: socket.socket) -> None:
    try:
      expected_token = self._auth_token
      if self._closed or self._stop_event.is_set():
        return
      if expected_token is None:
        try:
          _check_peer_uid(conn)
        except PermissionError:
          return
      else:
        peer = conn.getpeername()
        if not peer or peer[0] != "127.0.0.1":
          return
      try:
        req = _recv_json(conn, timeout_s=10.0)
      except Exception as exc:  # pylint: disable=broad-exception-caught
        conn.settimeout(30.0)
        _send_json(conn, {"ok": False, "error": f"{type(exc).__name__}: {exc}"})
        return
      if req is None or self._closed:
        return
      if expected_token is not None:
        supplied = req.pop("token", None)
        if not isinstance(supplied, str) or not hmac.compare_digest(
            supplied, expected_token
        ):
          conn.settimeout(30.0)
          _send_json(
              conn,
              {
                  "ok": False,
                  "error": "PermissionError: Invalid or missing auth token.",
              },
          )
          return
      try:
        resp = self._handle_request(req)
      except Exception as exc:  # pylint: disable=broad-exception-caught
        resp = {
            "ok": False,
            "error": f"{type(exc).__name__}: {exc}",
            "traceback": traceback.format_exc(),
        }
      conn.settimeout(30.0)
      _send_json(conn, resp)
    except OSError:
      pass
    finally:
      conn.close()

  def _prepare_tcp_socket(self) -> socket.socket:
    self.socket_path.parent.mkdir(parents=True, exist_ok=True)
    mutex_handle = _acquire_windows_mutex(self.socket_path)
    desc_written = False
    pid_written = False
    sock: socket.socket | None = None
    try:
      existing_pid = _read_pid_file_nofollow(self.pid_path)
      if _pid_is_alive(existing_pid) and existing_pid != os.getpid():
        raise RuntimeError(
            f"A robot-repl server is already running for {self.socket_path} "
            f"(pid={existing_pid}). Use `stop` instead of launching a second."
        )
      sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
      if hasattr(socket, "SO_EXCLUSIVEADDRUSE"):
        sock.setsockopt(socket.SOL_SOCKET, socket.SO_EXCLUSIVEADDRUSE, 1)
      sock.bind(("127.0.0.1", 0))
      _, port = sock.getsockname()
      sock.listen(16)
      sock.settimeout(0.2)
      token = secrets.token_hex(32)
      descriptor = json.dumps({
          "transport": "tcp",
          "host": "127.0.0.1",
          "port": int(port),
          "token": token,
          "pid": int(os.getpid()),
      })
      _write_private_text_windows(self.socket_path, descriptor + "\n")
      desc_written = True
      _write_private_text_windows(self.pid_path, f"{int(os.getpid())}\n")
      pid_written = True
      self._auth_token = token
      self._win_mutex = mutex_handle
      return sock
    except BaseException:
      if sock is not None:
        try:
          sock.close()
        except OSError:
          pass
      if desc_written:
        self.socket_path.unlink(missing_ok=True)
      if pid_written and _read_pid_file_nofollow(self.pid_path) == os.getpid():
        self.pid_path.unlink(missing_ok=True)
      self._auth_token = None
      _release_windows_mutex(mutex_handle)
      raise

  def _prepare_unix_socket(self) -> socket.socket:
    if fcntl is None:
      raise RuntimeError("`fcntl` is required for AF_UNIX REPL sockets.")
    _validate_unix_socket_path(self.socket_path)
    self.socket_path.parent.mkdir(parents=True, exist_ok=True)
    if self.pid_path.is_symlink():
      self.pid_path.unlink(missing_ok=True)
    flags = os.O_RDWR | os.O_CREAT | getattr(os, "O_NOFOLLOW", 0)
    lock_fd = os.open(str(self.pid_path), flags, 0o600)
    pid_written = False
    sock: socket.socket | None = None
    socket_bound = False
    try:
      try:
        fcntl.flock(lock_fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
      except OSError as exc:
        raise RuntimeError(
            f"A robot-repl server is already running for {self.socket_path}; "
            "use `stop` instead of launching a second."
        ) from exc
      pid_st = os.fstat(lock_fd)
      if not stat.S_ISREG(pid_st.st_mode):
        raise PermissionError(
            f"Refusing non-regular PID lock file {self.pid_path}."
        )
      if pid_st.st_uid != os.geteuid():
        raise PermissionError(
            f"Refusing PID lock file {self.pid_path} owned by UID "
            f"{pid_st.st_uid} != {os.geteuid()}."
        )
      os.fchmod(lock_fd, 0o600)
      raw_pid = (
          os.pread(lock_fd, 64, 0).decode("utf-8", errors="ignore").strip()
      )
      if raw_pid:
        try:
          existing_pid = int(raw_pid)
        except ValueError:
          existing_pid = -1
        if _pid_is_alive(existing_pid) and existing_pid != os.getpid():
          raise RuntimeError(
              f"A robot-repl server is already running for {self.socket_path} "
              f"(pid={existing_pid}). Use `stop` instead of launching a second."
          )
      if self.socket_path.is_symlink() or self.socket_path.exists():
        self.socket_path.unlink(missing_ok=True)
      sock = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
      prev_umask = os.umask(0o177)
      try:
        sock.bind(str(self.socket_path))
      finally:
        os.umask(prev_umask)
      socket_bound = True
      os.chmod(self.socket_path, 0o600)
      sock.listen(16)
      sock.settimeout(0.2)
      os.ftruncate(lock_fd, 0)
      os.pwrite(lock_fd, f"{int(os.getpid())}\n".encode("utf-8"), 0)
      pid_written = True
      self._pid_lock_fd = lock_fd
      return sock
    except BaseException:
      if sock is not None:
        try:
          sock.close()
        except OSError:
          pass
      if socket_bound:
        self.socket_path.unlink(missing_ok=True)
      if pid_written and _read_pid_file_nofollow(self.pid_path) == os.getpid():
        self.pid_path.unlink(missing_ok=True)
      try:
        os.close(lock_fd)
      except OSError:
        pass
      raise

  def _prepare_socket(self) -> socket.socket:
    if _use_tcp_transport():
      return self._prepare_tcp_socket()
    return self._prepare_unix_socket()

  def shutdown(self) -> None:
    """Aborts motion, parks arms, closes transports, and cleans socket/PID."""
    if self._closed:
      return
    self._closed = True
    self._trigger_abort()
    lock_timeout = max(0.5, self.stop_grace_s)
    try:
      for name, adapter in self.config.arms.items():
        try:
          acquired = self._arm_locks[name].acquire(timeout=lock_timeout)
          if not acquired:
            sys.stderr.write(
                f"[robot-repl] Warning: arm {name!r} lock busy during "
                "shutdown; skipping park.\n"
            )
            continue
          try:
            if adapter.park is not None:
              adapter.park()
            else:
              self._default_park_locked(name, adapter)
          finally:
            self._arm_locks[name].release()
        except Exception:  # pylint: disable=broad-exception-caught
          traceback.print_exc(file=sys.stderr)
    finally:
      _close_config_transports(self.config)
      if self._snap_pool is not None:
        self._snap_pool.shutdown(wait=False)
        self._snap_pool = None
      if self._sock is not None:
        try:
          self._sock.close()
        except OSError:
          pass
        self._sock = None
      self.socket_path.unlink(missing_ok=True)
      if self._pid_lock_fd is not None:
        if _read_pid_file_nofollow(self.pid_path) == os.getpid():
          self.pid_path.unlink(missing_ok=True)
        try:
          os.close(self._pid_lock_fd)
        except OSError:
          pass
        self._pid_lock_fd = None
      elif _read_pid_file_nofollow(self.pid_path) == os.getpid():
        self.pid_path.unlink(missing_ok=True)
      if self._win_mutex is not None:
        _release_windows_mutex(self._win_mutex)
        self._win_mutex = None

  def serve(self, *, ready_event: threading.Event | None = None) -> None:
    """Binds the REPL socket and serves requests until stopped or signaled."""
    prev_sigint = None
    prev_sigterm = None
    prev_sighup = None
    prev_sigbreak = None
    is_main = threading.current_thread() is threading.main_thread()

    def _on_signal(signum: int, frame: Any) -> None:
      del signum, frame
      self._stop_event.set()

    if is_main:
      prev_sigint = signal.signal(signal.SIGINT, _on_signal)
      prev_sigterm = signal.signal(signal.SIGTERM, _on_signal)
      if hasattr(signal, "SIGHUP"):
        prev_sighup = signal.signal(signal.SIGHUP, _on_signal)
      if hasattr(signal, "SIGBREAK"):
        prev_sigbreak = signal.signal(signal.SIGBREAK, _on_signal)

    workers: concurrent.futures.ThreadPoolExecutor | None = None
    bound = False
    active_futs: set[concurrent.futures.Future[Any]] = set()
    futs_lock = threading.Lock()

    def _discard_fut(fut: concurrent.futures.Future[Any]) -> None:
      with futs_lock:
        active_futs.discard(fut)

    try:
      self._sock = self._prepare_socket()
      bound = True
      workers = concurrent.futures.ThreadPoolExecutor(max_workers=8)
      if ready_event is not None:
        ready_event.set()
      while not self._stop_event.is_set():
        try:
          conn, _ = self._sock.accept()
        except (TimeoutError, socket.timeout):
          continue
        except OSError:
          if self._stop_event.is_set():
            break
          raise
        fut = workers.submit(self._serve_client, conn)
        with futs_lock:
          active_futs.add(fut)
        fut.add_done_callback(_discard_fut)
    finally:
      self._trigger_abort()
      if workers is not None:
        with futs_lock:
          pending = [f for f in active_futs if not f.done()]
        if pending and self.stop_grace_s > 0.0:
          _, not_done = concurrent.futures.wait(
              pending, timeout=self.stop_grace_s
          )
          if not_done:
            sys.stderr.write(
                f"[robot-repl] Timed out waiting {self.stop_grace_s:.2f}s for"
                f" {len(not_done)} client worker(s); proceeding to shutdown.\n"
            )
        workers.shutdown(wait=False, cancel_futures=True)
      try:
        if bound:
          self.shutdown()
        elif not self._closed:
          self._closed = True
          _close_config_transports(self.config)
          if self._snap_pool is not None:
            self._snap_pool.shutdown(wait=False)
            self._snap_pool = None
      finally:
        if is_main:
          signal.signal(signal.SIGINT, prev_sigint)
          signal.signal(signal.SIGTERM, prev_sigterm)
          if hasattr(signal, "SIGHUP") and prev_sighup is not None:
            signal.signal(signal.SIGHUP, prev_sighup)
          if hasattr(signal, "SIGBREAK") and prev_sigbreak is not None:
            signal.signal(signal.SIGBREAK, prev_sigbreak)


class RobotReplClient:
  """Thin Unix-socket or authenticated loopback TCP client for `RobotReplServer`."""

  def __init__(
      self,
      socket_path: str | pathlib.Path = DEFAULT_SOCKET_NAME,
      *,
      timeout_s: float = 120.0,
  ) -> None:
    self.socket_path = pathlib.Path(socket_path)
    self.timeout_s = float(timeout_s)

  def request(
      self, payload: Mapping[str, Any], *, timeout_s: float | None = None
  ) -> dict[str, Any]:
    """Sends a JSON request to the running REPL server and returns reply."""
    wait_s = float(self.timeout_s if timeout_s is None else timeout_s)
    if _use_tcp_transport():
      host, port, token = _read_tcp_descriptor(self.socket_path)
      sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
      sock.settimeout(wait_s)
      try:
        sock.connect((host, port))
        _send_json(sock, {**dict(payload), "token": token})
        resp = _recv_json(sock)
        if resp is None:
          raise RuntimeError(
              f"Empty reply from robot-repl server at {self.socket_path}"
          )
        return resp
      finally:
        sock.close()

    sock = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
    sock.settimeout(wait_s)
    try:
      sock.connect(str(self.socket_path))
      _check_peer_uid(sock)
      _send_json(sock, payload)
      resp = _recv_json(sock)
      if resp is None:
        raise RuntimeError(
            f"Empty reply from robot-repl server at {self.socket_path}"
        )
      return resp
    finally:
      sock.close()

  def ping(self) -> dict[str, Any]:
    return self.request({"action": "ping"})

  def wait(
      self, *, timeout_s: float = 15.0, poll_s: float = 0.05
  ) -> dict[str, Any]:
    """Polls `ping()` until the server is ready or `timeout_s` elapses."""
    if not _use_tcp_transport():
      _validate_unix_socket_path(self.socket_path)
    total_s = _require_finite_float(timeout_s, "timeout_s", min_val=0.0)
    interval_s = _require_finite_float(poll_s, "poll_s", min_val=1e-3)
    deadline = time.monotonic() + total_s
    last_err = ""
    while True:
      remaining = deadline - time.monotonic()
      req_timeout = max(0.05, min(1.0, remaining if remaining > 0.0 else 0.05))
      try:
        resp = self.request({"action": "ping"}, timeout_s=req_timeout)
        if resp.get("ok"):
          return resp
        last_err = str(resp.get("error") or resp)
      except PermissionError:
        raise
      except (OSError, RuntimeError, ValueError) as exc:
        last_err = f"{type(exc).__name__}: {exc}"
      remaining = deadline - time.monotonic()
      if remaining <= 0.0:
        detail = f" ({last_err})" if last_err else ""
        return {
            "ok": False,
            "error": (
                f"Timed out after {total_s:.1f}s waiting for robot-repl at "
                f"{self.socket_path}{detail}"
            ),
        }
      time.sleep(min(interval_s, remaining))

  def state(self, arm: str | None = None) -> dict[str, Any]:
    return self.request({"action": "state", "arm": arm})

  def eval(
      self, code: str, *, timeout_s: float | None = None
  ) -> dict[str, Any]:
    return self.request({"action": "eval", "code": code}, timeout_s=timeout_s)

  def snap(
      self,
      cams: str | pathlib.Path | Sequence[str] | None = None,
      *,
      out_path: str | pathlib.Path | None = None,
      out: str | pathlib.Path | None = None,
      tile: bool = True,
      enhance: bool = False,
  ) -> dict[str, Any]:
    target_out = _resolve_out_path(out_path, out, default=None)
    if cams is None:
      cams_payload: list[str] | None = None
    elif isinstance(cams, (str, pathlib.Path)):
      cam_str = str(cams)
      if target_out is None and _looks_like_image_path(cam_str):
        target_out = cam_str
        cams_payload = None
      else:
        cams_payload = [cam_str]
    else:
      cams_payload = list(cams)
    resolved_out = os.path.abspath(
        "snap.jpg" if target_out is None else target_out
    )
    return self.request({
        "action": "snap",
        "cams": cams_payload,
        "out_path": resolved_out,
        "tile": bool(tile),
        "enhance": bool(enhance),
    })

  def park(self, arm: str | None = None) -> dict[str, Any]:
    return self.request({"action": "park", "arm": arm})

  def stop(self, *, wait_s: float = 30.0) -> dict[str, Any]:
    """Signals shutdown and waits until socket removal / process exit."""
    resp = self.request({"action": "stop"}, timeout_s=wait_s)
    pid_file = pathlib.Path(f"{self.socket_path}.pid")
    deadline = time.monotonic() + float(wait_s)
    cleaned = False
    while time.monotonic() < deadline:
      if not self.socket_path.exists() and not pid_file.exists():
        cleaned = True
        break
      time.sleep(0.05)
    if not cleaned and (self.socket_path.exists() or pid_file.exists()):
      return {
          **resp,
          "ok": False,
          "error": (
              f"Timed out after {float(wait_s):.1f}s waiting for "
              "robot-repl shutdown."
          ),
      }
    return resp


def _load_adapter_config(
    adapter_path: pathlib.Path, factory_name: str, adapter_args: str | None
) -> ReplConfig:
  resolved = pathlib.Path(os.path.abspath(str(adapter_path)))
  if not resolved.is_file():
    raise FileNotFoundError(f"Adapter script not found: {resolved}")
  adapter_dir = str(resolved.parent)
  if adapter_dir not in sys.path:
    sys.path.append(adapter_dir)
  spec = importlib.util.spec_from_file_location("_robot_repl_adapter", resolved)
  if spec is None or spec.loader is None:
    raise ImportError(f"Failed to load adapter module from {resolved}")
  mod = importlib.util.module_from_spec(spec)
  sys.modules[spec.name] = mod
  if __name__ in sys.modules:
    sys.modules.setdefault("robot_repl", sys.modules[__name__])
  spec.loader.exec_module(mod)
  factory = getattr(mod, factory_name)
  kwargs = json.loads(adapter_args) if adapter_args else {}
  if not isinstance(kwargs, dict):
    raise ValueError("--adapter-args must decode to a JSON object.")
  return _normalize_config(factory(**kwargs))


def _build_arg_parser() -> argparse.ArgumentParser:
  parser = argparse.ArgumentParser(
      description="Embodiment-agnostic live robot REPL server & CLI."
  )
  sub = parser.add_subparsers(dest="cmd", required=True)

  p_serve = sub.add_parser("serve", help="Start persistent robot REPL server.")
  p_serve.add_argument("--adapter", required=True, type=pathlib.Path)
  p_serve.add_argument("--factory", default="build_repl_config")
  p_serve.add_argument("--adapter-args", default=None)
  p_serve.add_argument("--socket", default=DEFAULT_SOCKET_NAME)

  p_wait = sub.add_parser(
      "wait", help="Wait until REPL server responds to ping."
  )
  p_wait.add_argument("--socket", default=DEFAULT_SOCKET_NAME)
  p_wait.add_argument("--timeout", type=float, default=15.0)

  p_eval = sub.add_parser("eval", help="Evaluate Python code in live REPL.")
  p_eval.add_argument("--socket", default=DEFAULT_SOCKET_NAME)
  p_eval.add_argument("--timeout", type=float, default=120.0)
  eval_src = p_eval.add_mutually_exclusive_group()
  eval_src.add_argument("--code", default=None)
  eval_src.add_argument(
      "--file",
      type=pathlib.Path,
      default=None,
      help="Read Python snippet from a UTF-8 file.",
  )

  p_state = sub.add_parser("state", help="Print live arm states.")
  p_state.add_argument("--socket", default=DEFAULT_SOCKET_NAME)
  p_state.add_argument("--arm", default=None)

  p_snap = sub.add_parser("snap", help="Capture and save camera snapshots.")
  p_snap.add_argument("--socket", default=DEFAULT_SOCKET_NAME)
  p_snap.add_argument("--out", default="snap.jpg")
  p_snap.add_argument("--cams", default=None, help="Comma-separated camera IDs")
  p_snap.add_argument("--no-tile", action="store_true")
  p_snap.add_argument("--enhance", action="store_true")

  p_park = sub.add_parser("park", help="Park arm(s) without closing server.")
  p_park.add_argument("--socket", default=DEFAULT_SOCKET_NAME)
  p_park.add_argument("--arm", default=None)

  p_stop = sub.add_parser("stop", help="Park, close, and stop REPL server.")
  p_stop.add_argument("--socket", default=DEFAULT_SOCKET_NAME)
  p_stop.add_argument("--timeout", type=float, default=30.0)
  return parser


def main(argv: Sequence[str] | None = None) -> int:
  args = _build_arg_parser().parse_args(argv)
  if args.cmd == "serve":
    _check_socket_pid_available(args.socket)
    cfg = _load_adapter_config(args.adapter, args.factory, args.adapter_args)
    try:
      server = RobotReplServer(cfg, socket_path=args.socket)
    except BaseException:
      _close_config_transports(cfg)
      raise
    server.serve()
    return 0

  client = RobotReplClient(
      args.socket, timeout_s=getattr(args, "timeout", 120.0)
  )
  if args.cmd == "wait":
    resp = client.wait(timeout_s=args.timeout)
    print(json.dumps(resp, indent=2))
    return 0 if resp.get("ok") else 1

  if args.cmd == "eval":
    if args.file is not None:
      code = args.file.read_text(encoding="utf-8")
    elif args.code is not None:
      code = args.code
    else:
      code = sys.stdin.read()
    resp = client.eval(code, timeout_s=args.timeout)
    if resp.get("stdout"):
      sys.stdout.write(resp["stdout"])
    if resp.get("repr") is not None:
      print(resp["repr"])
    if resp.get("stderr"):
      sys.stderr.write(resp["stderr"])
    if not resp.get("ok"):
      sys.stderr.write(resp.get("traceback") or f"{resp.get('error')}\n")
      return 1
    return 0

  if args.cmd == "state":
    resp = client.state(arm=args.arm)
    print(json.dumps(resp.get("state", resp), indent=2))
    return 0 if resp.get("ok") else 1

  if args.cmd == "snap":
    cams = (
        [c.strip() for c in args.cams.split(",") if c.strip()]
        if args.cams
        else None
    )
    resp = client.snap(
        cams=cams,
        out_path=args.out,
        tile=not args.no_tile,
        enhance=args.enhance,
    )
    if not resp.get("ok"):
      sys.stderr.write(resp.get("traceback") or f"{resp.get('error')}\n")
      return 1
    for path in resp.get("paths", []):
      print(path)
    return 0

  if args.cmd == "park":
    resp = client.park(arm=args.arm)
    print(json.dumps(resp, indent=2))
    return 0 if resp.get("ok") else 1

  if args.cmd == "stop":
    resp = client.stop(wait_s=args.timeout)
    print(json.dumps(resp, indent=2))
    return 0 if resp.get("ok") else 1

  return 2


if __name__ == "__main__":
  sys.modules.setdefault("robot_repl", sys.modules[__name__])
  sys.exit(main())
