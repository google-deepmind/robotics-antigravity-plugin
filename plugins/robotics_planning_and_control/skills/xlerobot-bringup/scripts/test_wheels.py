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
"""Gentle XLeRobot 2-wheel differential base forward/backward test with encoder logging."""

from __future__ import annotations

import argparse
import json
import math
import pathlib
import signal
import time
from typing import Any

from scservo_sdk import COMM_SUCCESS, PacketHandler, PortHandler

ADDR_OP_MODE = 33
ADDR_TORQUE_ENABLE = 40
ADDR_GOAL_SPEED = 46
ADDR_LOCK = 55
ADDR_PRESENT_POS = 56

_ABORT = False


def _on_signal(_signum: int, _frame: Any) -> None:
  global _ABORT
  _ABORT = True


def _encode_speed(v: int) -> int:
  v = int(round(v))
  return (0x8000 | min(abs(v), 2500)) if v < 0 else min(abs(v), 2500)


def _unwrap_delta(prev: int, cur: int) -> int:
  d = cur - prev
  if d > 2048:
    d -= 4096
  elif d < -2048:
    d += 4096
  return d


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


def main() -> None:
  parser = argparse.ArgumentParser(
      description="Test XLeRobot differential wheels forward & backward"
  )
  parser.add_argument(
      "--config",
      type=pathlib.Path,
      default=pathlib.Path("config/xlerobot_config.json"),
  )
  parser.add_argument(
      "--distance-cm",
      type=float,
      default=30.0,
      help="Target distance each way (cm)",
  )
  parser.add_argument(
      "--wheel-diam-cm", type=float, default=10.0, help="Wheel diameter (cm)"
  )
  parser.add_argument(
      "--speed",
      type=int,
      default=1200,
      help="Cruise speed in ticks/s (<= 2500)",
  )
  parser.add_argument(
      "--ramp-s",
      type=float,
      default=0.3,
      help="Acceleration/deceleration ramp (s)",
  )
  args = parser.parse_args()

  signal.signal(signal.SIGINT, _on_signal)
  if hasattr(signal, "SIGTERM"):
    signal.signal(signal.SIGTERM, _on_signal)

  cfg = json.loads(args.config.read_text())
  (l_port, left_id), (r_port, right_id) = _resolve_diff_wheels(
      cfg["parts"]["wheels"]
  )

  circ_cm = math.pi * args.wheel_diam_cm
  target_ticks = (args.distance_cm / circ_cm) * 4096.0
  cruise_s = max(0.2, (target_ticks / max(args.speed, 100)) - args.ramp_s)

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

  def read_pos(p: str, mid: int) -> int | None:
    v, c, _ = packet.read2ByteTxRx(buses[p], mid, ADDR_PRESENT_POS)
    return int(v) if c == COMM_SUCCESS else None

  def set_wheels(spd: int) -> None:
    # Outward-facing differential servos: left=-spd, right=+spd drives forward
    packet.write2ByteTxRx(
        buses[l_port], left_id, ADDR_GOAL_SPEED, _encode_speed(-spd)
    )
    packet.write2ByteTxRx(
        buses[r_port], right_id, ADDR_GOAL_SPEED, _encode_speed(spd)
    )

  def drive_trapezoid(label: str, peak_spd: int) -> None:
    pl, pr = read_pos(l_port, left_id), read_pos(r_port, right_id)
    tot_l, tot_r = 0, 0

    def sample() -> None:
      nonlocal pl, pr, tot_l, tot_r
      cl, cr = read_pos(l_port, left_id), read_pos(r_port, right_id)
      if cl is not None and pl is not None:
        tot_l += _unwrap_delta(pl, cl)
        pl = cl
      if cr is not None and pr is not None:
        tot_r += _unwrap_delta(pr, cr)
        pr = cr

    steps = 10
    for i in range(1, steps + 1):
      if _ABORT:
        return
      set_wheels(int(peak_spd * i / steps))
      time.sleep(args.ramp_s / steps)
      sample()
    t_end = time.monotonic() + cruise_s
    while time.monotonic() < t_end and not _ABORT:
      time.sleep(0.05)
      sample()
    for i in range(steps - 1, -1, -1):
      set_wheels(int(peak_spd * i / steps))
      time.sleep(args.ramp_s / steps)
      sample()
    set_wheels(0)
    time.sleep(0.1)
    sample()
    ratio = abs(tot_l) / max(abs(tot_r), 1)
    print(
        f"{label}: ID {left_id} = {tot_l:+5d} ticks, ID {right_id} ="
        f" {tot_r:+5d} ticks (ratio {ratio:.3f})"
    )

  try:
    for p, mid in ((l_port, left_id), (r_port, right_id)):
      ph = buses[p]
      packet.write1ByteTxRx(ph, mid, ADDR_TORQUE_ENABLE, 0)
      packet.write1ByteTxRx(ph, mid, ADDR_LOCK, 0)
      packet.write1ByteTxRx(ph, mid, ADDR_OP_MODE, 1)  # Velocity/wheel mode
      packet.write1ByteTxRx(ph, mid, ADDR_LOCK, 1)
      packet.write2ByteTxRx(ph, mid, ADDR_GOAL_SPEED, 0)
      packet.write1ByteTxRx(ph, mid, ADDR_TORQUE_ENABLE, 1)
    time.sleep(0.05)

    drive_trapezoid(
        f"1) Forward (+{args.speed}, ~{args.distance_cm:.0f} cm)", +args.speed
    )
    time.sleep(0.6)
    if not _ABORT:
      drive_trapezoid(
          f"2) Backward (-{args.speed}, ~{args.distance_cm:.0f} cm)",
          -args.speed,
      )
  finally:
    for p, mid in ((l_port, left_id), (r_port, right_id)):
      try:
        packet.write2ByteTxRx(buses[p], mid, ADDR_GOAL_SPEED, 0)
        packet.write1ByteTxRx(buses[p], mid, ADDR_TORQUE_ENABLE, 0)
      except Exception:
        pass
    for ph in buses.values():
      ph.closePort()
    print("Done — wheels stopped with torque OFF.")


if __name__ == "__main__":
  main()
