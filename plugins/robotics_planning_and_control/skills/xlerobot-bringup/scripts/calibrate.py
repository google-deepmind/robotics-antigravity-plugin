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
"""General XLeRobot read-only check, torque-OFF discovery, and 3-step calibration.

Supports any XLeRobot board wiring (v0.3.0 3-omniwheel or v0.4.0 2-wheel
differential, head/wheels on either board, any auxiliary motor IDs >= 7):
  - --check       : Read-only scan of all connected boards, voltages, bounds,
  modes
  - --discover    : Torque-OFF wiggle-to-identify (left_arm vs right_arm, head
                    pan/tilt IDs, wheel IDs) -> saves topology to config JSON
  - --sync-eeprom : Validate and export existing onboard EEPROM calibrations
  into
                    LeRobot cache + save current folded rest_pose
  - --part        : 3-step interactive calibration (middle -> sweep ->
  rest_pose)
                    reading discovered port & motor IDs from config JSON
"""

from __future__ import annotations

import argparse
import json
import os
import pathlib
import sys
import threading
import time
from typing import Any

from scservo_sdk import COMM_SUCCESS, PacketHandler, PortHandler

ARM_BODY_JOINTS = (
    "shoulder_pan",
    "shoulder_lift",
    "elbow_flex",
    "wrist_flex",
    "wrist_roll",
)
ARM_MOTORS = ARM_BODY_JOINTS + ("gripper",)
ARM_IDS = {name: idx for idx, name in enumerate(ARM_MOTORS, start=1)}

URDF_NOMINAL_SPAN_DEG = {
    "shoulder_pan": 220.0,
    "shoulder_lift": 200.0,
    "elbow_flex": 194.0,
    "wrist_flex": 190.0,
    "wrist_roll": 320.0,
    "gripper": 110.0,
}

# Feetech STS3215 registers (Protocol 0, 1 Mbps)
ADDR_MIN_POS = 9
ADDR_MAX_POS = 11
ADDR_HOMING_OFFSET = 31
ADDR_OP_MODE = 33
ADDR_TORQUE_ENABLE = 40
ADDR_LOCK = 55
ADDR_PRESENT_POS = 56
ADDR_PRESENT_VOLT = 62
SIGN_BIT_HOMING = 11


def encode_sign_magnitude(value: int, sign_bit: int = SIGN_BIT_HOMING) -> int:
  max_mag = (1 << sign_bit) - 1
  mag = min(abs(int(value)), max_mag)
  return ((1 << sign_bit) | mag) if value < 0 else mag


def decode_sign_magnitude(raw: int, sign_bit: int = SIGN_BIT_HOMING) -> int:
  mag = int(raw) & ((1 << sign_bit) - 1)
  return -mag if (int(raw) & (1 << sign_bit)) else mag


def lerobot_cache_path(
    robot_id: str, subdir: str = "so101_follower"
) -> pathlib.Path:
  env_home = os.environ.get("HF_LEROBOT_HOME")
  base = (
      pathlib.Path(env_home).expanduser()
      if env_home
      else pathlib.Path.home() / ".cache" / "huggingface" / "lerobot"
  )
  return base / "calibration" / "robots" / subdir / f"{robot_id}.json"


def detect_serial_ports() -> list[str]:
  """Auto-detect USB serial ports cross-platform (macOS/Linux/Windows)."""
  from serial.tools import list_ports

  candidates: list[str] = []
  for p in list_ports.comports():
    dev = str(p.device)
    desc = f"{p.description or ''} {p.hwid or ''}".lower()
    if (
        "bluetooth" in dev.lower()
        or "debug-console" in dev.lower()
        or "bluetooth" in desc
    ):
      continue
    if p.vid is not None or any(
        tok in dev.lower()
        for tok in (
            "usbmodem",
            "usbserial",
            "wchusbserial",
            "ttyacm",
            "ttyusb",
            "com",
        )
    ):
      candidates.append(dev)
  return sorted(set(candidates))


def open_bus(
    port_path: str, baud: int = 1_000_000
) -> tuple[PortHandler, PacketHandler]:
  port = PortHandler(port_path)
  packet = PacketHandler(0)
  if not port.openPort():
    raise RuntimeError(f"Failed to open serial port {port_path}")
  if not port.setBaudRate(baud):
    port.closePort()
    raise RuntimeError(f"Failed to set baud {baud} on {port_path}")
  return port, packet


def read_pos(port: PortHandler, packet: PacketHandler, mid: int) -> int:
  for _ in range(3):
    val, comm, _ = packet.read2ByteTxRx(port, mid, ADDR_PRESENT_POS)
    if comm == COMM_SUCCESS:
      return int(val)
    time.sleep(0.01)
  raise RuntimeError(f"Failed to read Present_Position from motor ID {mid}")


def write_eeprom(
    port: PortHandler,
    packet: PacketHandler,
    mid: int,
    homing_offset: int,
    r_min: int,
    r_max: int,
) -> None:
  packet.write1ByteTxRx(port, mid, ADDR_TORQUE_ENABLE, 0)
  packet.write1ByteTxRx(port, mid, ADDR_LOCK, 0)
  packet.write1ByteTxRx(port, mid, ADDR_OP_MODE, 0)  # Position mode
  packet.write2ByteTxRx(
      port, mid, ADDR_HOMING_OFFSET, encode_sign_magnitude(homing_offset)
  )
  packet.write2ByteTxRx(port, mid, ADDR_MIN_POS, int(r_min))
  packet.write2ByteTxRx(port, mid, ADDR_MAX_POS, int(r_max))
  packet.write1ByteTxRx(port, mid, ADDR_LOCK, 1)
  time.sleep(0.02)


def ticks_to_pose(
    raw_ticks: dict[str, int], cal: dict[str, dict[str, int]]
) -> dict[str, float]:
  pose: dict[str, float] = {}
  for name, ticks in raw_ticks.items():
    r_min = cal[name]["range_min"]
    r_max = cal[name]["range_max"]
    if name == "gripper":
      pct = ((ticks - r_min) / max(r_max - r_min, 1)) * 100.0
      pose[name] = round(max(0.0, min(100.0, pct)), 1)
    else:
      mid = (r_min + r_max) / 2.0
      pose[name] = round((ticks - mid) * 360.0 / 4095.0, 2)
  return pose


def validate_eeprom_cal(
    cal: dict[str, dict[str, int]],
) -> tuple[bool, list[str], dict[str, float]]:
  """Validate EEPROM bounds (reject factory [0, 4095] on bounded joints)."""
  valid = True
  warnings: list[str] = []
  spans: dict[str, float] = {}
  for name, entry in cal.items():
    r_min, r_max = int(entry["range_min"]), int(entry["range_max"])
    span = round((r_max - r_min) * 360.0 / 4095.0, 1)
    spans[name] = span
    if not 0 <= r_min < r_max <= 4095:
      valid = False
      warnings.append(f"{name}: invalid bounds [{r_min}, {r_max}]")
      continue
    if name != "wrist_roll" and (r_min, r_max) == (0, 4095):
      valid = False
      warnings.append(f"{name}: factory uncalibrated bounds [0, 4095]")
      continue
    nom = URDF_NOMINAL_SPAN_DEG.get(name)
    if nom and not (0.7 * nom <= span <= 1.3 * nom):
      warnings.append(
          f"{name}: span {span} deg is outside 70-130% of nominal {nom} deg"
      )
  return valid, warnings, spans


def load_config(config_path: pathlib.Path) -> dict[str, Any]:
  if config_path.exists():
    return json.loads(config_path.read_text())
  return {}


def save_config(config_path: pathlib.Path, data: dict[str, Any]) -> None:
  config_path.parent.mkdir(parents=True, exist_ok=True)
  config_path.write_text(json.dumps(data, indent=2) + "\n")


def _poll_motion(
    buses: dict[str, tuple[PortHandler, PacketHandler]],
    candidates: list[tuple[str, int]],
    prompt: str,
    threshold_ticks: int = 45,
    timeout_s: float = 12.0,
) -> tuple[str, int] | None:
  """Wait (torque OFF) until one candidate motor moves by >= threshold_ticks."""
  baseline = {
      (p, mid): read_pos(buses[p][0], buses[p][1], mid) for p, mid in candidates
  }
  print(f"\n{prompt} (waiting up to {timeout_s:.0f}s; Ctrl-C to skip)...")
  t_end = time.monotonic() + timeout_s
  while time.monotonic() < t_end:
    best_key = None
    best_delta = 0
    for p, mid in candidates:
      cur = read_pos(buses[p][0], buses[p][1], mid)
      d = abs(cur - baseline[(p, mid)])
      d = min(d, 4096 - d)
      if d > best_delta:
        best_delta = d
        best_key = (p, mid)
    if best_key is not None and best_delta >= threshold_ticks:
      print(
          f"  Detected motion on {best_key[0]} ID {best_key[1]}"
          f" (delta={best_delta} ticks)"
      )
      return best_key
    time.sleep(0.05)
  print("  No motion detected within timeout.")
  return None


def run_discover(config_path: pathlib.Path) -> None:
  """Torque-OFF discovery of dual-arm boards, head pan/tilt IDs, and wheel IDs."""
  ports = detect_serial_ports()
  if not ports:
    raise RuntimeError(
        "No USB serial ports detected. Check USB hub and cables."
    )

  buses: dict[str, tuple[PortHandler, PacketHandler]] = {}
  board_ids: dict[str, list[int]] = {}
  try:
    for p in ports:
      ph, pk = open_bus(p)
      buses[p] = (ph, pk)
      ids: list[int] = []
      for mid in range(1, 21):
        _, comm, _ = pk.ping(ph, mid)
        if comm == COMM_SUCCESS:
          pk.write1ByteTxRx(ph, mid, ADDR_TORQUE_ENABLE, 0)
          ids.append(mid)
      if ids:
        board_ids[p] = ids
        print(f"Found board {p}: motor IDs {ids}")
      else:
        print(
            f"Port {p}: 0 motors responded (check 12V power / USB-SERVO jumper)"
        )

    arm_boards = [
        p for p, ids in board_ids.items() if all(i in ids for i in range(1, 7))
    ]
    if not arm_boards:
      raise RuntimeError("No board with SO-101 arm IDs 1..6 found.")

    cfg = load_config(config_path)
    parts = cfg.setdefault("parts", {})

    if len(arm_boards) == 1:
      left_port = arm_boards[0]
      right_port = None
      print(f"\nOnly 1 arm board found ({left_port}); assigning as left_arm.")
    else:
      arm_candidates = [(p, mid) for p in arm_boards for mid in range(1, 7)]
      hit = _poll_motion(
          buses,
          arm_candidates,
          "[1/3] Gently wiggle the LEFT arm (or squeeze Left gripper)...",
      )
      if hit is None:
        raise RuntimeError("Could not identify Left arm (no motion detected).")
      left_port = hit[0]
      right_port = next(p for p in arm_boards if p != left_port)
      print(f"  => left_arm = {left_port}, right_arm = {right_port}")

    parts.setdefault("left_arm", {})["port"] = left_port
    parts["left_arm"].setdefault("robot_id", "xlerobot_left")
    if right_port:
      parts.setdefault("right_arm", {})["port"] = right_port
      parts["right_arm"].setdefault("robot_id", "xlerobot_right")

    aux = [(p, mid) for p, ids in board_ids.items() for mid in ids if mid > 6]
    if aux:
      print(f"\nAuxiliary motors (ID > 6) detected: {aux}")
      head_pan = _poll_motion(
          buses,
          aux,
          "[2/3] Gently PAN the head left/right by hand (wait to skip if no"
          " head)...",
          timeout_s=10.0,
      )
      head_port = None
      head_ids: dict[str, int] = {}
      if head_pan is not None:
        head_port = head_pan[0]
        head_ids["head_pan"] = head_pan[1]
        remaining_on_head = [
            (p, m) for p, m in aux if p == head_port and m != head_pan[1]
        ]
        if len(remaining_on_head) == 1:
          head_ids["head_tilt"] = remaining_on_head[0][1]
          print(
              f"  => Auto-matched head_tilt = {head_port} ID"
              f" {head_ids['head_tilt']}"
          )
        elif remaining_on_head:
          head_tilt = _poll_motion(
              buses,
              remaining_on_head,
              "[3/3] Gently TILT the head up/down by hand...",
              timeout_s=10.0,
          )
          if head_tilt is not None:
            head_ids["head_tilt"] = head_tilt[1]

        parts.setdefault("head", {}).update({
            "port": head_port,
            "robot_id": "xlerobot_head",
            "motor_ids": head_ids,
        })

      used_head = (
          {(head_port, mid) for mid in head_ids.values()}
          if head_port
          else set()
      )
      wheel_aux = [item for item in aux if item not in used_head]
      if wheel_aux:
        if len(wheel_aux) == 2:
          lw_hit = _poll_motion(
              buses,
              wheel_aux,
              "[4/4] Gently turn/nudge the LEFT wheel slightly by hand (wait to"
              " skip)...",
              timeout_s=10.0,
          )
          if lw_hit is not None:
            left_item = lw_hit
            right_item = next(item for item in wheel_aux if item != left_item)
          else:
            print(
                "  (Skipped; defaulting first -> left_wheel, second ->"
                " right_wheel)"
            )
            left_item, right_item = wheel_aux[0], wheel_aux[1]
          if left_item[0] == right_item[0]:
            parts["wheels"] = {
                "port": left_item[0],
                "motor_ids": {
                    "left_wheel": left_item[1],
                    "right_wheel": right_item[1],
                },
                "operating_mode": 1,
            }
          else:
            parts["wheels"] = {
                "motors": {
                    "left_wheel": {"port": left_item[0], "id": left_item[1]},
                    "right_wheel": {"port": right_item[0], "id": right_item[1]},
                },
                "operating_mode": 1,
            }
        elif len(wheel_aux) == 3:
          w1 = _poll_motion(
              buses,
              wheel_aux,
              "[4/5] Gently turn wheel 1 by hand (wait to skip)...",
              timeout_s=10.0,
          )
          rem = [item for item in wheel_aux if item != w1] if w1 else wheel_aux
          w2 = (
              _poll_motion(
                  buses,
                  rem,
                  "[5/5] Gently turn wheel 2 by hand (wait to skip)...",
                  timeout_s=10.0,
              )
              if w1
              else None
          )
          ordered = (
              [w1, w2, next(i for i in wheel_aux if i not in (w1, w2))]
              if (w1 and w2)
              else wheel_aux
          )
          ports_set = {p for p, _ in ordered}
          if len(ports_set) == 1:
            parts["wheels"] = {
                "port": ordered[0][0],
                "motor_ids": {
                    f"wheel_{idx+1}": m for idx, (_, m) in enumerate(ordered)
                },
                "operating_mode": 1,
            }
          else:
            parts["wheels"] = {
                "motors": {
                    f"wheel_{idx+1}": {"port": p, "id": m}
                    for idx, (p, m) in enumerate(ordered)
                },
                "operating_mode": 1,
            }
        else:
          print(
              f"  [note] Found {len(wheel_aux)} extra motors ({wheel_aux});"
              " saving as wheels."
          )
          parts["wheels"] = {
              "motors": {
                  f"wheel_{idx+1}": {"port": p, "id": m}
                  for idx, (p, m) in enumerate(wheel_aux)
              },
              "operating_mode": 1,
          }
        print(f"  => wheels = {parts['wheels']}")

    save_config(config_path, cfg)
    print(f"\nSaved discovered topology -> {config_path}")
  finally:
    for ph, _ in buses.values():
      try:
        ph.closePort()
      except Exception:
        pass


def run_calibration(
    port_path: str,
    part: str,
    robot_id: str,
    motor_ids: dict[str, int],
    config_path: pathlib.Path,
) -> None:
  is_head = part == "head"
  names = list(motor_ids.keys())

  port, packet = open_bus(port_path)
  try:
    for name, mid in motor_ids.items():
      _, comm, _ = packet.ping(port, mid)
      if comm != COMM_SUCCESS:
        raise RuntimeError(
            f"Motor {name} (ID {mid}) did not respond on {port_path}"
        )
      packet.write1ByteTxRx(port, mid, ADDR_TORQUE_ENABLE, 0)

    print(
        f"\n=== Calibrating {part} ({robot_id}) on {port_path} (IDs"
        f" {motor_ids}) ==="
    )
    print("Torque is OFF on all motors.")

    if is_head:
      input(
          "\n[Step 1/3] Point the HEAD straight forward & level (middle of"
          " pan/tilt), then press Enter..."
      )
    else:
      input(
          f"\n[Step 1/3] Hold the {part} at the MIDDLE of every joint's range"
          " (base forward, shoulder upright, elbow ~90 deg, wrist straight,"
          " gripper half-open), then press Enter..."
      )

    for mid in motor_ids.values():
      write_eeprom(port, packet, mid, homing_offset=0, r_min=0, r_max=4095)
    time.sleep(0.05)

    homing_offsets: dict[str, int] = {}
    for name, mid in motor_ids.items():
      raw = read_pos(port, packet, mid)
      offset = raw - 2047
      if offset > 2047:
        offset -= 4096
      elif offset < -2048:
        offset += 4096
      homing_offsets[name] = offset
      write_eeprom(port, packet, mid, homing_offset=offset, r_min=0, r_max=4095)
      if abs(offset) > 1500:
        print(
            f"  [note] {name} (ID {mid}) has large Homing_Offset={offset:+d} "
            f"(raw={raw}); avoid sweeping past 0/4095."
        )
    time.sleep(0.05)
    print("Homing offsets saved:", homing_offsets)

    if is_head:
      print(
          "\n[Step 2/3] Sweep head_pan ONLY ±90° (never a full 360° across"
          " 0/4095) and sweep head_tilt through its safe min-to-max range."
      )
    else:
      print(
          "\n[Step 2/3] Smoothly sweep ALL joints through their full min-to-max"
          " range (watch wrist camera cables on wrist_roll!)."
      )
    print("Press Enter when finished sweeping...")

    stop_evt = threading.Event()
    mins = {name: 4095 for name in names}
    maxs = {name: 0 for name in names}

    def sampler() -> None:
      while not stop_evt.is_set():
        for name, mid in motor_ids.items():
          try:
            p = read_pos(port, packet, mid)
            if p < mins[name]:
              mins[name] = p
            if p > maxs[name]:
              maxs[name] = p
          except RuntimeError:
            pass
        time.sleep(0.02)

    t = threading.Thread(target=sampler, daemon=True)
    t.start()
    try:
      input()
    finally:
      stop_evt.set()
      t.join(timeout=1.0)

    cal: dict[str, dict[str, int]] = {}
    for name, mid in motor_ids.items():
      r_min = max(0, min(4095, mins[name]))
      r_max = max(0, min(4095, maxs[name]))
      if name == "head_pan" and (r_max - r_min) > 3000:
        print(
            "  [safety] Clamping head_pan bounds to [1024, 3072] (±90°) to"
            " prevent 0/4095 wrap."
        )
        r_min, r_max = 1024, 3072
      if r_min >= r_max:
        raise RuntimeError(
            f"Invalid sweep for {name}: min={r_min}, max={r_max}"
        )
      if name == "wrist_roll":
        write_eeprom(port, packet, mid, homing_offsets[name], 0, 4095)
      else:
        write_eeprom(port, packet, mid, homing_offsets[name], r_min, r_max)
      cal[name] = {
          "id": mid,
          "drive_mode": 0,
          "homing_offset": homing_offsets[name],
          "range_min": r_min,
          "range_max": r_max,
      }

    subdir = "xlerobot_head" if is_head else "so101_follower"
    cal_path = lerobot_cache_path(robot_id, subdir=subdir)
    cal_path.parent.mkdir(parents=True, exist_ok=True)
    cal_path.write_text(json.dumps(cal, indent=2) + "\n")

    _, warnings, spans = validate_eeprom_cal(cal)
    print("Spans (deg):", spans)
    for w in warnings:
      print(f"  [heads-up] {w}")
    print(f"Saved calibration -> {cal_path}")

    input(
        f"\n[Step 3/3] Place the {part} in your desired RESTING / PARK pose "
        "(torque is OFF), then press Enter to save..."
    )
    rest_ticks = {
        name: read_pos(port, packet, mid) for name, mid in motor_ids.items()
    }
    rest_pose = ticks_to_pose(rest_ticks, cal)

    cfg = load_config(config_path)
    entry = cfg.setdefault("parts", {}).setdefault(part, {})
    entry.update({
        "port": port_path,
        "robot_id": robot_id,
        "calibration_file": str(cal_path),
        "rest_pose": rest_pose,
        "rest_ticks": rest_ticks,
    })
    if is_head:
      entry["motor_ids"] = motor_ids
    save_config(config_path, cfg)
    print("Saved rest_pose:", rest_pose)
    print(f"Updated workspace config -> {config_path}\nDone!")
  finally:
    for mid in motor_ids.values():
      try:
        packet.write1ByteTxRx(port, mid, ADDR_TORQUE_ENABLE, 0)
      except Exception:
        pass
    port.closePort()


def run_check() -> None:
  ports = detect_serial_ports()
  print(f"Detected serial ports ({len(ports)}): {ports}\n")
  for p in ports:
    print(f"=== {p} ===")
    port, packet = open_bus(p)
    try:
      for mid in range(1, 21):
        _, comm, _ = packet.ping(port, mid)
        if comm != COMM_SUCCESS:
          continue
        mn, _, _ = packet.read2ByteTxRx(port, mid, ADDR_MIN_POS)
        mx, _, _ = packet.read2ByteTxRx(port, mid, ADDR_MAX_POS)
        ho = decode_sign_magnitude(
            packet.read2ByteTxRx(port, mid, ADDR_HOMING_OFFSET)[0]
        )
        mode, _, _ = packet.read1ByteTxRx(port, mid, ADDR_OP_MODE)
        tq, _, _ = packet.read1ByteTxRx(port, mid, ADDR_TORQUE_ENABLE)
        pos = read_pos(port, packet, mid)
        volt, _, _ = packet.read1ByteTxRx(port, mid, ADDR_PRESENT_VOLT)
        mode_s = {0: "POS", 1: "WHEEL", 2: "PWM", 3: "STEP"}.get(
            mode, str(mode)
        )
        span = round((mx - mn) * 360.0 / 4095.0, 1)
        print(
            f"  ID {mid:2d} | {mode_s:5s} | pos={pos:4d} | [{mn:4d},{mx:4d}]"
            f" ({span:5.1f}°) | off={ho:+5d} | tq={tq} | {volt/10:.1f}V"
        )
    finally:
      port.closePort()
    print()


def run_sync_eeprom(config_path: pathlib.Path) -> None:
  """Validate & export existing onboard EEPROM calibrations + record current rest_pose."""
  cfg = load_config(config_path)
  parts = cfg.get("parts", {})
  if not parts:
    raise RuntimeError(
        f"No discovered parts in {config_path}. Run --discover first."
    )

  all_valid = True
  for part_name in ("left_arm", "right_arm", "head"):
    part_cfg = parts.get(part_name)
    if not part_cfg or "port" not in part_cfg:
      continue
    is_head = part_name == "head"
    port_path = part_cfg["port"]
    robot_id = part_cfg.get("robot_id") or f"xlerobot_{part_name}"
    motor_ids = (
        {k: int(v) for k, v in part_cfg["motor_ids"].items()}
        if is_head and "motor_ids" in part_cfg
        else ARM_IDS
    )

    port, packet = open_bus(port_path)
    try:
      cal: dict[str, dict[str, int]] = {}
      rest_ticks: dict[str, int] = {}
      for name, mid in motor_ids.items():
        mn, c1, _ = packet.read2ByteTxRx(port, mid, ADDR_MIN_POS)
        mx, c2, _ = packet.read2ByteTxRx(port, mid, ADDR_MAX_POS)
        ho_raw, c3, _ = packet.read2ByteTxRx(port, mid, ADDR_HOMING_OFFSET)
        pos = read_pos(port, packet, mid)
        if not (c1 == c2 == c3 == COMM_SUCCESS):
          raise RuntimeError(
              f"Failed reading EEPROM for {part_name}.{name} (ID {mid})"
          )
        cal[name] = {
            "id": mid,
            "drive_mode": 0,
            "homing_offset": decode_sign_magnitude(ho_raw),
            "range_min": int(mn),
            "range_max": int(mx),
        }
        rest_ticks[name] = pos
    finally:
      port.closePort()

    valid, warnings, spans = validate_eeprom_cal(cal)
    print(f"Part {part_name} ({port_path}):")
    print(f"  Spans (deg): {spans}")
    for w in warnings:
      print(f"  [heads-up] {w}")
    if not valid:
      all_valid = False
      print(
          f"  INVALID/UNCALIBRATED EEPROM on {part_name} — run: "
          f"python3 scripts/calibrate.py --part {part_name}"
      )
      continue

    subdir = "xlerobot_head" if is_head else "so101_follower"
    cal_path = lerobot_cache_path(robot_id, subdir=subdir)
    cal_path.parent.mkdir(parents=True, exist_ok=True)
    cal_path.write_text(json.dumps(cal, indent=2) + "\n")

    rest_pose = ticks_to_pose(rest_ticks, cal)
    part_cfg.update({
        "robot_id": robot_id,
        "calibration_file": str(cal_path),
        "rest_pose": rest_pose,
        "rest_ticks": rest_ticks,
    })
    print(f"  Synced -> {cal_path}")
    print(f"  Rest pose: {rest_pose}")

  save_config(config_path, cfg)
  print(f"\nUpdated workspace config -> {config_path}")
  if not all_valid:
    sys.exit(2)


def main() -> None:
  parser = argparse.ArgumentParser(
      description=(
          "General XLeRobot read-only check, torque-OFF discovery, and 3-step"
          " calibration"
      )
  )
  parser.add_argument(
      "--check",
      action="store_true",
      help="Read-only scan of all connected boards",
  )
  parser.add_argument(
      "--discover",
      action="store_true",
      help=(
          "Torque-OFF wiggle discovery to map left_arm, right_arm, head, and"
          " wheels"
      ),
  )
  parser.add_argument(
      "--sync-eeprom",
      action="store_true",
      help=(
          "Validate & export existing onboard EEPROM calibrations and save"
          " current rest_pose"
      ),
  )
  parser.add_argument(
      "--port",
      type=str,
      help="Optional serial port override (defaults to config)",
  )
  parser.add_argument(
      "--part",
      choices=("left_arm", "right_arm", "head"),
      help="Subsystem to calibrate",
  )
  parser.add_argument(
      "--robot-id",
      type=str,
      help="Calibration ID (defaults to xlerobot_<part>)",
  )
  parser.add_argument(
      "--head-ids",
      type=int,
      nargs=2,
      metavar=("PAN_ID", "TILT_ID"),
      help=(
          "Optional override for head pan/tilt motor IDs (defaults to"
          " discovered config)"
      ),
  )
  parser.add_argument(
      "--config",
      type=pathlib.Path,
      default=pathlib.Path("config/xlerobot_config.json"),
      help="Workspace config JSON path",
  )
  args = parser.parse_args()

  if args.check:
    run_check()
    return
  if args.discover:
    run_discover(args.config)
    return
  if args.sync_eeprom:
    run_sync_eeprom(args.config)
    return
  if not args.part:
    parser.error(
        "Provide --check, --discover, --sync-eeprom, or --part"
        " <left_arm|right_arm|head>"
    )

  cfg = load_config(args.config)
  part_cfg = cfg.get("parts", {}).get(args.part, {})
  port_path = args.port or part_cfg.get("port")
  if not port_path:
    parser.error(
        f"No port found for {args.part}. Run --discover first or pass --port."
    )

  robot_id = (
      args.robot_id or part_cfg.get("robot_id") or f"xlerobot_{args.part}"
  )
  if args.part == "head":
    if args.head_ids:
      motor_ids = {"head_pan": args.head_ids[0], "head_tilt": args.head_ids[1]}
    elif "motor_ids" in part_cfg:
      motor_ids = {k: int(v) for k, v in part_cfg["motor_ids"].items()}
    else:
      motor_ids = {"head_pan": 7, "head_tilt": 8}
  else:
    motor_ids = ARM_IDS

  run_calibration(port_path, args.part, robot_id, motor_ids, args.config)


if __name__ == "__main__":
  main()
