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

"""Modbus RTU driver for Robotiq 2F-85/2F-140/Hand-E grippers.

Communicates over RS-485 USB-serial adapters at 115200 8N1 (default unit ID 9)
using standard Modbus RTU function codes 0x10 (Preset Multiple Registers at
0x03E8) and 0x04 (Read Input Registers at 0x07D0).
"""

from __future__ import annotations

from collections.abc import Sequence
import dataclasses
import importlib
import math
import os
import pathlib
import struct
import threading
import time
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
  import fr3_config  # pylint: disable=g-import-not-at-top

try:
  import serial  # pytype: disable=import-error
except ImportError:
  serial: Any = None

DEFAULT_UNIT_ID = 9
DEFAULT_BAUDRATE = 115200
DEADTIME_S = 0.160
EMPTY_CLOSE_MIN_RATIO = 0.80
ROBOTIQ_2F85_MAX_OPENING_MM = 85.0
GRASP_SHORTFALL_MARGIN_RATIO = 0.025
MIN_CALIBRATED_STROKE_EXCURSION = 0.50

ACTION_REG_START = 0x03E8
STATUS_REG_START = 0x07D0

ROBOTIQ_FTDI_VID = 0x0403
ROBOTIQ_FTDI_PID = 0x6015  # FT231X RS-485 adapter used by Robotiq grippers.
TELEOP_FTDI_PID = 0x6014  # FT232H / Dynamixel U2D2 teleop adapter (ignored).
WELL_KNOWN_UDEV_SYMLINKS: tuple[tuple[fr3_config.ArmSide, str], ...] = (
    ("left", "/dev/robotiq_gripper_left"),
    ("right", "/dev/robotiq_gripper_right"),
)


def _parse_unit_ratio(name: str, raw: float | None) -> float | None:
  if raw is None:
    return None
  value = float(raw)
  if not math.isfinite(value) or not 0.0 <= value <= 1.0:
    raise ValueError(f"{name} must be finite in [0.0, 1.0], got {raw!r}")
  return round(value, 6)


def validate_calibrated_ratios(
    open_ratio: float | None, closed_ratio: float | None
) -> tuple[float | None, float | None]:
  """Validates optional calibrated open/closed gripper ratios in [0.0, 1.0]."""
  open_val = _parse_unit_ratio("open_ratio", open_ratio)
  closed_val = _parse_unit_ratio("closed_ratio", closed_ratio)
  if open_val is not None and closed_val is not None and closed_val <= open_val:
    raise ValueError(
        f"closed_ratio ({closed_val}) must exceed open_ratio ({open_val})"
    )
  return open_val, closed_val


def crc16_modbus(data: bytes) -> int:
  """Computes the 16-bit Modbus RTU CRC (reflected polynomial 0xA001)."""
  crc = 0xFFFF
  for byte in bytes(data):
    crc ^= byte
    for _ in range(8):
      crc = ((crc >> 1) ^ 0xA001) if (crc & 0x0001) else (crc >> 1)
  return crc & 0xFFFF


def closure_to_raw(closure_0_to_1: float) -> int:
  """Maps normalized closure in [0.0, 1.0] (0=open, 1=closed) to [0, 255]."""
  value = float(closure_0_to_1)
  if not math.isfinite(value):
    raise ValueError(f"closure_0_to_1 must be finite, got {closure_0_to_1!r}")
  return int(round(max(0.0, min(1.0, value)) * 255.0))


def _validate_modbus_addr(unit_id: int, start_reg: int) -> tuple[int, int]:
  sid, reg = int(unit_id), int(start_reg)
  if not 0 <= sid <= 247:
    raise ValueError(f"Invalid Modbus unit_id: {unit_id}")
  if not 0 <= reg <= 0xFFFF:
    raise ValueError(f"Invalid start_reg: {start_reg:#x}")
  return sid, reg


def build_write_registers_frame(
    unit_id: int, start_reg: int, values: Sequence[int]
) -> bytes:
  """Builds a Modbus RTU function 0x10 (Preset Multiple Registers) frame."""
  sid, reg = _validate_modbus_addr(unit_id, start_reg)
  regs = [int(val) & 0xFFFF for val in values]
  if not 1 <= len(regs) <= 123:
    raise ValueError(f"Invalid register count: {len(regs)}")
  header = struct.pack(">BBHHB", sid, 0x10, reg, len(regs), len(regs) * 2)
  payload = header + b"".join(struct.pack(">H", val) for val in regs)
  return payload + struct.pack("<H", crc16_modbus(payload))


def build_read_input_registers_frame(
    unit_id: int, start_reg: int, count: int
) -> bytes:
  """Builds a Modbus RTU function 0x04 (Read Input Registers) frame."""
  sid, reg = _validate_modbus_addr(unit_id, start_reg)
  if not 1 <= int(count) <= 125:
    raise ValueError(f"Invalid register count: {count}")
  payload = struct.pack(">BBHH", sid, 0x04, reg, int(count))
  return payload + struct.pack("<H", crc16_modbus(payload))


@dataclasses.dataclass(frozen=True)
class RobotiqPortInfo:
  """Metadata for one discovered FTDI 0403:6015 Robotiq RS-485 serial port."""

  path: str
  device: str
  serial_number: str = ""
  side: fr3_config.ArmSide | None = None
  udev_symlink: str | None = None
  latency_timer_ms: int | None = None


@dataclasses.dataclass(frozen=True)
class RobotiqStatus:
  """Decoded 6-byte status block from Robotiq registers 0x07D0..0x07D2."""

  activated: bool
  goto_active: bool
  obj_status: int
  fault: int
  requested_pos_raw: int
  measured_pos_raw: int
  current_ma: float
  calibrated_open_ratio: float | None = None
  calibrated_closed_ratio: float | None = None

  @property
  def position_ratio(self) -> float:
    """Measured closure ratio in [0.0, 1.0] (0.0 = open, 1.0 = closed)."""
    return max(0.0, min(1.0, float(self.measured_pos_raw) / 255.0))

  @property
  def empty_close_threshold(self) -> float:
    """Closure ratio at or above which jaws are treated as empty-closed."""
    if self.calibrated_closed_ratio is None:
      return EMPTY_CLOSE_MIN_RATIO
    thresh = float(self.calibrated_closed_ratio) - GRASP_SHORTFALL_MARGIN_RATIO
    return max(0.0, min(1.0, thresh))

  @property
  def estimated_jaw_gap_mm(self) -> float:
    """Estimated jaw opening in mm using calibrated stops when available."""
    open_r = (
        0.0 if self.calibrated_open_ratio is None
        else float(self.calibrated_open_ratio)
    )
    closed_r = (
        1.0 if self.calibrated_closed_ratio is None
        else float(self.calibrated_closed_ratio)
    )
    span = closed_r - open_r
    if span <= 1e-6:
      return 0.0
    frac_open = max(0.0, min(1.0, (closed_r - self.position_ratio) / span))
    return round(ROBOTIQ_2F85_MAX_OPENING_MM * frac_open, 2)

  @property
  def is_object_grasped(self) -> bool:
    """True when jaws stalled on an object before the empty-close stop."""
    return (
        self.obj_status == 2
        and self.position_ratio < self.empty_close_threshold
    )

  @property
  def is_empty_closed(self) -> bool:
    """True when jaws reached the empty-close stop without holding an object."""
    return (
        self.position_ratio >= self.empty_close_threshold
        and self.obj_status in (2, 3)
    )

  @classmethod
  def from_status_bytes(
      cls,
      status_bytes: bytes,
      *,
      calibrated_open_ratio: float | None = None,
      calibrated_closed_ratio: float | None = None,
  ) -> RobotiqStatus:
    """Decodes 6 register data bytes (0x07D0..0x07D2) into a RobotiqStatus."""
    if len(status_bytes) < 6:
      raise ValueError(
          f"Expected 6 Robotiq status bytes, got {len(status_bytes)}"
      )
    b0 = status_bytes[0]
    b2, b3, b4, b5 = status_bytes[2:6]
    # Robotiq spec: gSTA==0 reset, gSTA==1 activating, gSTA==3 activated.
    return cls(
        activated=bool((b0 & 0x01) == 1 and ((b0 >> 4) & 0x03) == 3),
        goto_active=bool(((b0 >> 3) & 0x01) == 1),
        obj_status=int((b0 >> 6) & 0x03),
        fault=int(b2 & 0x0F),
        requested_pos_raw=int(b3),
        measured_pos_raw=int(b4),
        current_ma=float(b5) * 10.0,
        calibrated_open_ratio=calibrated_open_ratio,
        calibrated_closed_ratio=calibrated_closed_ratio,
    )


@dataclasses.dataclass(frozen=True)
class RobotiqProbeResult:
  """Result of a non-actuating Modbus 0x04 read-only gripper health probe."""

  port: str
  connected: bool
  activated: bool = False
  fault_code: int | None = None
  position_ratio: float | None = None
  status: RobotiqStatus | None = None
  error: str | None = None


@dataclasses.dataclass(frozen=True)
class StrokeCalibrationResult:
  """Measured free-air stroke calibration stops for a Robotiq gripper."""

  open_ratio: float
  closed_ratio: float
  open_raw: int
  closed_raw: int
  excursion: float
  stroke_ok: bool

  @property
  def empty_close_threshold(self) -> float:
    """Grasp-vs-empty closure ratio threshold derived from `closed_ratio`."""
    return round(
        max(0.0, min(1.0, self.closed_ratio - GRASP_SHORTFALL_MARGIN_RATIO)), 6
    )


def read_latency_timer_ms(device: str) -> int | None:
  """Reads Linux sysfs FTDI `latency_timer` in milliseconds, or `None`."""
  path = (
      pathlib.Path("/sys/bus/usb-serial/devices")
      / pathlib.Path(device).name
      / "latency_timer"
  )
  try:
    return int(path.read_text(encoding="utf-8").strip())
  except (OSError, ValueError):
    return None


def discover_robotiq_ports(
    *,
    udev_symlinks: Sequence[
        tuple[fr3_config.ArmSide, str]
    ] = WELL_KNOWN_UDEV_SYMLINKS,
    by_id_dir: pathlib.Path = pathlib.Path("/dev/serial/by-id"),
) -> tuple[RobotiqPortInfo, ...]:
  """Finds FTDI 0403:6015 Robotiq RS-485 ports, ignoring 0403:6014 teleop."""
  # Assigns side="left"/"right" strictly from udev symlinks; never guesses
  # left/right by alphabetical FTDI serial sort.
  try:
    list_ports = importlib.import_module("serial.tools.list_ports")
  except ImportError as exc:
    raise RuntimeError(
        "pyserial is required for Robotiq port discovery."
    ) from exc
  udev_by_real = {
      os.path.realpath(link): (side, link)
      for side, link in udev_symlinks
      if pathlib.Path(link).exists()
  }
  by_id_by_real: dict[str, str] = {}
  if by_id_dir.is_dir():
    for entry in sorted(by_id_dir.iterdir(), key=lambda item: item.name):
      if entry.exists():
        by_id_by_real.setdefault(os.path.realpath(str(entry)), str(entry))

  discovered: list[RobotiqPortInfo] = []
  seen: set[str] = set()
  for info in list_ports.comports():
    if info.vid != ROBOTIQ_FTDI_VID or info.pid != ROBOTIQ_FTDI_PID:
      continue
    real_dev = os.path.realpath(str(info.device))
    if real_dev in seen:
      continue
    seen.add(real_dev)
    side, udev_link = udev_by_real.get(real_dev, (None, None))
    discovered.append(
        RobotiqPortInfo(
            path=udev_link or by_id_by_real.get(real_dev) or real_dev,
            device=real_dev,
            serial_number=str(info.serial_number or ""),
            side=side,
            udev_symlink=udev_link,
            latency_timer_ms=read_latency_timer_ms(real_dev),
        )
    )
  rank: dict[fr3_config.ArmSide, int] = {"left": 0, "right": 1}
  discovered.sort(
      key=lambda item: (
          2 if item.side is None else rank.get(item.side, 2),
          item.path,
      )
  )
  return tuple(discovered)


def _open_default_serial(port: str, baudrate: int, timeout_s: float) -> Any:
  if serial is None:
    raise RuntimeError(
        "pyserial is required for Robotiq RS-485 hardware communication."
    )
  return serial.Serial(
      port=port,
      baudrate=baudrate,
      bytesize=8,
      parity="N",
      stopbits=1,
      timeout=timeout_s,
      write_timeout=max(timeout_s, 0.5),
  )


class RobotiqGripper:
  """Thread-safe Modbus RTU driver for a single Robotiq 2F-85/2F-140/Hand-E."""

  def __init__(
      self,
      port: str,
      *,
      baudrate: int = DEFAULT_BAUDRATE,
      unit_id: int = DEFAULT_UNIT_ID,
      timeout_s: float = 0.2,
      open_ratio: float | None = None,
      closed_ratio: float | None = None,
  ) -> None:
    """Initializes Modbus RTU connection settings for a Robotiq gripper."""
    self.port = str(port)
    self.baudrate = int(baudrate)
    self.unit_id = int(unit_id)
    self.timeout_s = float(timeout_s)
    self._serial: Any = None
    self._lock = threading.Lock()
    self.open_ratio: float | None = None
    self.closed_ratio: float | None = None
    self.set_calibrated_ratios(open_ratio=open_ratio, closed_ratio=closed_ratio)

  def set_calibrated_ratios(
      self,
      *,
      open_ratio: float | None = None,
      closed_ratio: float | None = None,
  ) -> None:
    """Sets validated open and empty-closed stop ratios for grasp detection."""
    open_val, closed_val = validate_calibrated_ratios(open_ratio, closed_ratio)
    with self._lock:
      self.open_ratio, self.closed_ratio = open_val, closed_val

  def connect(self) -> None:
    """Opens the underlying serial transport if not already connected."""
    with self._lock:
      if self._serial is None:
        self._serial = _open_default_serial(
            self.port, self.baudrate, self.timeout_s
        )

  def close(self) -> None:
    """Closes the serial port if open."""
    with self._lock:
      if self._serial is not None:
        self._serial.close()
        self._serial = None

  def __enter__(self) -> RobotiqGripper:
    """Connects to the gripper when entering a context manager."""
    self.connect()
    return self

  def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
    """Closes the serial port when exiting a context manager."""
    self.close()

  def read_status(self) -> RobotiqStatus:
    """Reads 3 input registers starting at 0x07D0 and returns RobotiqStatus."""
    self._ensure_connected()
    frame = build_read_input_registers_frame(self.unit_id, STATUS_REG_START, 3)
    with self._lock:
      resp = self._transact_unlocked(frame, expected_len=11)
      open_r, closed_r = self.open_ratio, self.closed_ratio
    if resp[1] != 0x04:
      raise RuntimeError(
          f"Unexpected Modbus read fn {resp[1]:#x} (expected 0x04)"
      )
    if resp[2] != 6:
      raise RuntimeError(f"Unexpected Modbus byte count {resp[2]} (expected 6)")
    return RobotiqStatus.from_status_bytes(
        resp[3:9],
        calibrated_open_ratio=open_r,
        calibrated_closed_ratio=closed_r,
    )

  def activate(self, *, reset_first: bool = False) -> RobotiqStatus:
    """Activates the Robotiq gripper (triggers jaw calibration if needed)."""
    self._ensure_connected()
    if reset_first:
      self._write_action_registers(0x0000, 0x0000, 0x0000)
      time.sleep(0.05)

    self._write_action_registers(0x0100, 0x0000, 0x0000)
    deadline = time.monotonic() + 3.0
    status = self.read_status()
    while not status.activated and time.monotonic() < deadline:
      time.sleep(0.05)
      status = self.read_status()
    if not status.activated:
      raise TimeoutError(
          f"Robotiq gripper on {self.port} did not activate within 3.00 s "
          f"(last status={status!r})"
      )
    return status

  def move_normalized(
      self,
      closure_0_to_1: float,
      *,
      speed: float = 0.5,
      force: float = 0.5,
      wait: bool = True,
      timeout_s: float | None = None,
  ) -> RobotiqStatus:
    """Commands normalized jaw closure in [0.0, 1.0] (0.0=open, 1.0=closed)."""
    self._ensure_connected()
    if timeout_s is not None:
      eff_timeout_s = float(timeout_s)
      if not 0.0 < eff_timeout_s < float("inf"):
        raise ValueError(f"timeout_s must be finite and > 0, got {timeout_s!r}")
    else:
      eff_timeout_s = max(1.5, min(8.0, 0.8 + 0.30 / max(float(speed), 0.05)))

    pre_status = self.read_status()
    if not pre_status.activated:
      pre_status = self.activate()

    pos_raw = closure_to_raw(closure_0_to_1)
    speed_raw, force_raw = closure_to_raw(speed), closure_to_raw(force)
    self._write_action_registers(
        0x0900, pos_raw & 0xFF, ((speed_raw & 0xFF) << 8) | (force_raw & 0xFF)
    )
    if not wait:
      return self.read_status()

    time.sleep(DEADTIME_S)
    status = self.read_status()
    deadline = time.monotonic() + eff_timeout_s
    stable_stall_polls = 0
    prev_stall_raw: int | None = None
    while time.monotonic() < deadline:
      if status.requested_pos_raw == pos_raw and status.obj_status in (1, 2, 3):
        if status.obj_status in (1, 2):
          # Debounce stall across 2 settled polls for compliant pad creep.
          is_stable = (
              prev_stall_raw is not None
              and abs(status.measured_pos_raw - prev_stall_raw) <= 1
          )
          if is_stable and stable_stall_polls >= 1:
            return status
          stable_stall_polls = stable_stall_polls + 1 if is_stable else 1
          prev_stall_raw = status.measured_pos_raw
        else:
          return status
      elif (
          status.requested_pos_raw == pos_raw
          and abs(status.measured_pos_raw - pos_raw) <= 3
          and not status.goto_active
      ):
        return status
      else:
        stable_stall_polls, prev_stall_raw = 0, None
      time.sleep(0.03)
      status = self.read_status()
    return status

  def calibrate_stroke(
      self,
      *,
      speed: float = 0.5,
      force: float = 0.5,
      leave_closed: bool = False,
  ) -> StrokeCalibrationResult:
    """Measures free-air open and empty-closed stop ratios and updates self."""
    self.activate()
    st_open = self.move_normalized(0.0, speed=speed, force=force, wait=True)
    st_closed = self.move_normalized(1.0, speed=speed, force=force, wait=True)
    st_final = (
        st_open
        if leave_closed
        else self.move_normalized(0.0, speed=speed, force=force, wait=True)
    )
    open_r = round(float(st_final.position_ratio), 6)
    closed_r = round(float(st_closed.position_ratio), 6)
    excursion = round(
        min(closed_r - float(st_open.position_ratio), closed_r - open_r), 6
    )
    stroke_ok = (
        st_closed.obj_status in (2, 3)
        and st_final.obj_status in (2, 3)
        and closed_r >= EMPTY_CLOSE_MIN_RATIO
        and excursion >= MIN_CALIBRATED_STROKE_EXCURSION
        and closed_r > open_r
    )
    if stroke_ok:
      self.set_calibrated_ratios(open_ratio=open_r, closed_ratio=closed_r)
    return StrokeCalibrationResult(
        open_ratio=open_r,
        closed_ratio=closed_r,
        open_raw=int(st_final.measured_pos_raw),
        closed_raw=int(st_closed.measured_pos_raw),
        excursion=excursion,
        stroke_ok=stroke_ok,
    )

  def _ensure_connected(self) -> None:
    if self._serial is None:
      self.connect()

  def _read_exact_unlocked(self, ser: Any, expected_len: int) -> bytes:
    buf = bytearray()
    deadline = time.monotonic() + max(self.timeout_s, 0.05)
    while len(buf) < expected_len:
      chunk = ser.read(expected_len - len(buf))
      if chunk:
        buf.extend(chunk)
      elif time.monotonic() >= deadline:
        break
    return bytes(buf)

  def _reset_serial_buffers_unlocked(self, ser: Any) -> None:
    ser.reset_input_buffer()
    reset_out = getattr(ser, "reset_output_buffer", None)
    if callable(reset_out):
      reset_out()

  def _transact_unlocked(self, request: bytes, expected_len: int) -> bytes:
    """Sends a Modbus RTU frame and retries transient timeout or CRC errors."""
    if self._serial is None:
      raise RuntimeError(f"Robotiq port {self.port!r} is not connected.")
    ser = self._serial
    ser_to = getattr(serial, "SerialTimeoutException", None)
    retryable: tuple[type[BaseException], ...] = (
        (TimeoutError, ser_to)
        if isinstance(ser_to, type) and issubclass(ser_to, BaseException)
        else (TimeoutError,)
    )
    for attempt in range(3):
      try:
        ser.reset_input_buffer()
        ser.write(request)
        ser.flush()
        response = self._read_exact_unlocked(ser, expected_len)
        if len(response) < expected_len:
          raise TimeoutError(
              f"Short Modbus RTU response on {self.port}: "
              f"got {len(response)}/{expected_len} bytes ({response.hex()})"
          )
      except retryable:
        if attempt + 1 >= 3:
          raise
        self._reset_serial_buffers_unlocked(ser)
        time.sleep(0.02)
        continue
      if response[0] != self.unit_id:
        raise RuntimeError(
            f"Unexpected Modbus unit ID {response[0]} "
            f"(expected {self.unit_id})"
        )
      if response[1] & 0x80:
        code = response[2] if len(response) > 2 else -1
        raise RuntimeError(
            f"Modbus exception fn={response[1]:#x} code={code:#x}"
        )
      rx_crc = struct.unpack("<H", response[-2:])[0]
      calc_crc = crc16_modbus(response[:-2])
      if rx_crc != calc_crc:
        if attempt + 1 < 3:
          self._reset_serial_buffers_unlocked(ser)
          time.sleep(0.02)
          continue
        raise RuntimeError(
            f"Modbus CRC mismatch on {self.port}: "
            f"got {rx_crc:#06x}, expected {calc_crc:#06x}"
        )
      return response
    raise RuntimeError(f"Modbus RTU exhausted 3 attempts on {self.port!r}.")

  def _write_action_registers(self, reg0: int, reg1: int, reg2: int) -> None:
    self._ensure_connected()
    frame = build_write_registers_frame(
        self.unit_id, ACTION_REG_START, (reg0, reg1, reg2)
    )
    with self._lock:
      resp = self._transact_unlocked(frame, expected_len=8)
    if resp[1] != 0x10:
      raise RuntimeError(
          f"Unexpected Modbus write fn {resp[1]:#x} (expected 0x10)"
      )


def probe_gripper_readonly(
    port: str,
    *,
    baudrate: int = DEFAULT_BAUDRATE,
    unit_id: int = DEFAULT_UNIT_ID,
    timeout_s: float = 0.2,
    open_ratio: float | None = None,
    closed_ratio: float | None = None,
) -> RobotiqProbeResult:
  """Probes a Robotiq gripper via read-only Modbus 0x04 without jaw motion."""
  if not port:
    return RobotiqProbeResult(
        port="", connected=False, error="No gripper serial port specified."
    )
  try:
    with RobotiqGripper(
        port=port,
        baudrate=baudrate,
        unit_id=unit_id,
        timeout_s=timeout_s,
        open_ratio=open_ratio,
        closed_ratio=closed_ratio,
    ) as gripper:
      status = gripper.read_status()
  except (OSError, RuntimeError, ValueError) as exc:
    return RobotiqProbeResult(
        port=str(port), connected=False, error=f"{type(exc).__name__}: {exc}"
    )
  return RobotiqProbeResult(
      port=str(port),
      connected=True,
      activated=status.activated,
      fault_code=status.fault,
      position_ratio=round(status.position_ratio, 6),
      status=status,
  )
