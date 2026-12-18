#!/usr/bin/env python3
# Copyright 2026 DeepMind Technologies Limited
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
"""Cross-platform keyboard teleop for XLeRobot 2-wheel differential base (macOS/Linux/Windows).

Zero extra dependencies beyond scservo_sdk (uses msvcrt on Windows,
termios/select on POSIX).

Controls:
  Up / W    : Forward
  Down / S  : Backward
  Left / A  : Turn Left
  Right / D : Turn Right
  + / -     : Adjust speed (200..2200 ticks/s)
  Space     : Stop immediately
  Q / Esc   : Quit (zeroes speed and disables torque)

Safety: dead-man timeout automatically stops the wheels ~0.35s after key
release,
and SIGINT/SIGTERM always run finally: to zero speed and disable torque.
"""

from __future__ import annotations

import argparse
import json
import os
import pathlib
import signal
import sys
import time
from typing import Any

from scservo_sdk import PacketHandler, PortHandler

ADDR_OP_MODE = 33
ADDR_TORQUE_ENABLE = 40
ADDR_GOAL_SPEED = 46
ADDR_LOCK = 55

_ABORT = False


def _on_signal(_signum: int, _frame: Any) -> None:
  global _ABORT
  _ABORT = True


def _encode_speed(v: int) -> int:
  v = int(round(v))
  return (0x8000 | min(abs(v), 2500)) if v < 0 else min(abs(v), 2500)


def _resolve_diff_wheels(
    w_cfg: dict[str, Any],
) -> tuple[tuple[str, int], tuple[str, int]]:
  """Resolve ((left_port, left_id), (right_port, right_id)) for single or split boards."""
  if "motors" in w_cfg:
    m = w_cfg["motors"]
    return (
        (str(m["left_wheel"]["port"]), int(m["left_wheel"]["id"])),
        (str(m["right_wheel"]["port"]), int(m["right_wheel"]["id"])),
    )
  p = str(w_cfg["port"])
  mids = w_cfg["motor_ids"]
  return (p, int(mids["left_wheel"])), (p, int(mids["right_wheel"]))


class CrossPlatformKeyReader:
  """Non-blocking key reader supporting Arrow keys + ASCII on Windows, Linux, and macOS."""

  def __init__(self) -> None:
    self._is_windows = os.name == "nt"
    self._fd: int | None = None
    self._old_term = None

  def __enter__(self) -> CrossPlatformKeyReader:
    if not self._is_windows:
      import termios
      import tty

      self._fd = sys.stdin.fileno()
      self._old_term = termios.tcgetattr(self._fd)
      tty.setcbreak(self._fd)
    return self

  def __exit__(self, *_exc: object) -> None:
    if (
        not self._is_windows
        and self._fd is not None
        and self._old_term is not None
    ):
      import termios

      termios.tcsetattr(self._fd, termios.TCSADRAIN, self._old_term)

  def read_key(self) -> str | None:
    """Return latest normalized key ('UP','DOWN','LEFT','RIGHT','ESC', or char)."""
    last: str | None = None
    while True:
      k = self._read_one()
      if k is None:
        return last
      last = k

  def _read_one(self) -> str | None:
    if self._is_windows:
      import msvcrt

      if not msvcrt.kbhit():
        return None
      ch = msvcrt.getch()
      if ch in (b"\x00", b"\xe0"):
        ch2 = msvcrt.getch()
        return {b"H": "UP", b"P": "DOWN", b"K": "LEFT", b"M": "RIGHT"}.get(ch2)
      if ch == b"\x1b":
        return "ESC"
      if ch == b"\x03":
        raise KeyboardInterrupt
      return ch.decode("ascii", errors="ignore")
    else:
      import select

      assert self._fd is not None
      r, _, _ = select.select([self._fd], [], [], 0)
      if not r:
        return None
      b1 = os.read(self._fd, 1)
      if b1 == b"\x1b":
        r2, _, _ = select.select([self._fd], [], [], 0.005)
        if r2:
          b2 = os.read(self._fd, 1)
          if b2 == b"[":
            r3, _, _ = select.select([self._fd], [], [], 0.005)
            if r3:
              b3 = os.read(self._fd, 1)
              return {
                  b"A": "UP",
                  b"B": "DOWN",
                  b"D": "LEFT",
                  b"C": "RIGHT",
              }.get(b3)
        return "ESC"
      if b1 == b"\x03":
        raise KeyboardInterrupt
      return b1.decode("ascii", errors="ignore")


def main() -> None:
  parser = argparse.ArgumentParser(
      description="Cross-platform keyboard teleop for XLeRobot wheels"
  )
  parser.add_argument(
      "--config",
      type=pathlib.Path,
      default=pathlib.Path("config/xlerobot_config.json"),
  )
  parser.add_argument(
      "--speed",
      type=int,
      default=1200,
      help="Initial speed (200..2200 ticks/s)",
  )
  parser.add_argument(
      "--hold-timeout",
      type=float,
      default=0.35,
      help="Auto-stop delay after key release (s)",
  )
  parser.add_argument(
      "--invert-forward",
      action="store_true",
      help="Flip forward/backward direction",
  )
  parser.add_argument(
      "--invert-turn",
      action="store_true",
      help="Flip left/right turn direction",
  )
  args = parser.parse_args()

  signal.signal(signal.SIGINT, _on_signal)
  if hasattr(signal, "SIGTERM"):
    signal.signal(signal.SIGTERM, _on_signal)

  cfg = json.loads(args.config.read_text())
  (l_port, left_id), (r_port, right_id) = _resolve_diff_wheels(
      cfg["parts"]["wheels"]
  )

  fwd_sign = -1 if args.invert_forward else 1
  turn_sign = -1 if args.invert_turn else 1

  packet = PacketHandler(0)
  buses: dict[str, PortHandler] = {}
  for p in sorted({l_port, r_port}):
    ph = PortHandler(p)
    if not ph.openPort():
      for b in buses.values():
        b.closePort()
      raise RuntimeError(f"Failed to open {p}")
    ph.setBaudRate(1_000_000)
    buses[p] = ph

  def set_wheels(l_spd: int, r_spd: int) -> None:
    packet.write2ByteTxRx(
        buses[l_port], left_id, ADDR_GOAL_SPEED, _encode_speed(l_spd)
    )
    packet.write2ByteTxRx(
        buses[r_port], right_id, ADDR_GOAL_SPEED, _encode_speed(r_spd)
    )

  speed = max(200, min(2200, args.speed))
  hold_timeout = args.hold_timeout
  last_cmd_time = 0.0
  cur_cmd = (0, 0)
  status = "STOPPED"

  print("=== XLeRobot Wheel Teleop (macOS / Linux / Windows) ===")
  print(
      f"Left wheel: {l_port} ID {left_id} | Right wheel: {r_port} ID {right_id}"
  )
  print("Hold Arrow keys (or W/A/S/D) to drive; release to auto-stop.")
  print("+/- = speed | Space = stop | Q or Esc = quit (torque OFF)\n")

  try:
    for p, mid in ((l_port, left_id), (r_port, right_id)):
      ph = buses[p]
      packet.write1ByteTxRx(ph, mid, ADDR_TORQUE_ENABLE, 0)
      packet.write1ByteTxRx(ph, mid, ADDR_LOCK, 0)
      packet.write1ByteTxRx(ph, mid, ADDR_OP_MODE, 1)
      packet.write1ByteTxRx(ph, mid, ADDR_LOCK, 1)
      packet.write2ByteTxRx(ph, mid, ADDR_GOAL_SPEED, 0)
      packet.write1ByteTxRx(ph, mid, ADDR_TORQUE_ENABLE, 1)
    time.sleep(0.05)

    with CrossPlatformKeyReader() as reader:
      while not _ABORT:
        key = reader.read_key()
        now = time.monotonic()
        new_cmd: tuple[int, int] | None = None

        if key in ("q", "Q", "ESC"):
          break
        elif key == " ":
          new_cmd = (0, 0)
          status = "STOPPED"
        elif key in ("+", "="):
          speed = min(2200, speed + 200)
        elif key in ("-", "_"):
          speed = max(200, speed - 200)
        elif key in ("UP", "w", "W"):
          # Outward-facing differential servos: left=-s, right=+s drives forward
          s = speed * fwd_sign
          new_cmd = (-s, s)
          status = "FORWARD"
          last_cmd_time = now
        elif key in ("DOWN", "s", "S"):
          s = speed * fwd_sign
          new_cmd = (s, -s)
          status = "BACKWARD"
          last_cmd_time = now
        elif key in ("LEFT", "a", "A"):
          # Pivot left: left wheel back (+t), right wheel forward (+t)
          t = int(speed * 0.75) * turn_sign
          new_cmd = (t, t)
          status = "TURN LEFT"
          last_cmd_time = now
        elif key in ("RIGHT", "d", "D"):
          # Pivot right: left wheel forward (-t), right wheel back (-t)
          t = int(speed * 0.75) * turn_sign
          new_cmd = (-t, -t)
          status = "TURN RIGHT"
          last_cmd_time = now
        elif cur_cmd != (0, 0) and (now - last_cmd_time) > hold_timeout:
          new_cmd = (0, 0)
          status = "STOPPED"

        if new_cmd is not None and new_cmd != cur_cmd:
          set_wheels(new_cmd[0], new_cmd[1])
          cur_cmd = new_cmd

        sys.stdout.write(
            f"\rState: {status:<10s} | Speed: {speed:4d} |"
            f" cmd=({cur_cmd[0]:+5d}, {cur_cmd[1]:+5d})   "
        )
        sys.stdout.flush()
        time.sleep(0.03)
  except KeyboardInterrupt:
    pass
  finally:
    for p, mid in ((l_port, left_id), (r_port, right_id)):
      try:
        packet.write2ByteTxRx(buses[p], mid, ADDR_GOAL_SPEED, 0)
        packet.write1ByteTxRx(buses[p], mid, ADDR_TORQUE_ENABLE, 0)
      except Exception:
        pass
    for ph in buses.values():
      ph.closePort()
    print("\nWheel teleop exited cleanly — torque OFF.")


if __name__ == "__main__":
  main()
