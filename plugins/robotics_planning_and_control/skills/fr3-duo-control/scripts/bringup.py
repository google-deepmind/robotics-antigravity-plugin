#!/usr/bin/env python3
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
#
# /// script
# requires-python = ">=3.9,<3.13"
# dependencies = [
#     "mujoco",
#     "numpy",
#     "opencv-python",
#     "pylibfranka; sys_platform == 'linux' and platform_machine == 'x86_64'",
#     "pyrealsense2; sys_platform == 'linux' and platform_machine == 'x86_64'",
#     "pyserial",
#     "scipy",
# ]
# ///

"""Non-interactive JSON-first bring-up CLI for Franka Research 3 Duo."""

from __future__ import annotations

import argparse
from collections.abc import Collection, Mapping, Sequence
import concurrent.futures
import contextlib
import dataclasses
import grp
import importlib
import json
import math
import os
from pathlib import Path
import sys
from typing import Any, Literal

import fr3_arm_controller
import fr3_camera_controller
import fr3_config
import fr3_duo_robot
import fr3_model
import fr3_recording
import fr3_safety
import numpy as np
import robotiq_gripper_controller

_DEFAULT_ARM_IPS: tuple[tuple[fr3_config.ArmSide, str], ...] = (
    ("left", "172.16.0.2"),
    ("right", "172.16.1.2"),
)
_CONFLICT_PREFIXES = ("/dev/ttyUSB", "/dev/video", "/dev/robotiq_")
# Robotiq 2F-85 gFLT=0x09 means "no Modbus communication for > 1 s" (benign
# idle watchdog state cleared automatically on the next gripper command).
_BENIGN_IDLE_ROBOTIQ_FAULTS = frozenset({9})
_TABLE_MAX_FK_ERR_M = 0.005
_TABLE_MAX_Z_SPREAD_M = 0.025
_TABLE_MAX_ABS_Z_ADVISORY_M = 0.15


def _json_default(obj: Any) -> Any:
  """Serializes dataclasses, paths, and NumPy values to JSON primitives."""
  if isinstance(obj, fr3_config.RobotConfig):
    return obj.to_dict()
  if isinstance(obj, np.ndarray):
    return obj.tolist()
  if isinstance(obj, np.generic):
    return obj.item()
  if isinstance(obj, Path):
    return str(obj)
  if dataclasses.is_dataclass(obj) and not isinstance(obj, type):
    return dataclasses.asdict(obj)
  raise TypeError(f"Type {type(obj).__name__} is not JSON serializable")


def _import_camera_calibration() -> Any:
  return importlib.import_module("fr3_camera_calibration")


def _add_unique(items: list[str], message: str) -> None:
  if message and message not in items:
    items.append(message)


def _resolve_arm_sides(arm: str) -> tuple[fr3_config.ArmSide, ...]:
  """Resolves `'both'`, `'left'`, or `'right'` into canonical `ArmSide`s."""
  if arm == "both":
    return fr3_config.ARM_SIDES
  return (fr3_config.validate_arm_side(str(arm)),)


def _load_config(
    path: Path, *, allow_missing: bool = False
) -> tuple[fr3_config.RobotConfig, bool]:
  """Loads `RobotConfig` from `path`, failing fast on missing env paths."""
  existed = path.is_file()
  if not existed and allow_missing:
    return fr3_config.RobotConfig(), False
  if (
      not existed
      and os.environ.get(fr3_config.CONFIG_PATH_ENV_VAR, "").strip()
      and path == fr3_config.default_config_path()
  ):
    raise FileNotFoundError(f"Robot config file not found: {path}")
  return fr3_config.load_robot_config(path), existed


def _user_in_group(group_name: str) -> bool:
  try:
    gid = grp.getgrnam(group_name).gr_gid
    return gid == os.getgid() or gid in os.getgroups()
  except (KeyError, AttributeError, OSError):
    return False


def _check_usb_permissions(
    serial_paths: Sequence[str], video_paths: Sequence[str]
) -> list[str]:
  """Checks R/W access on discovered/configured serial and V4L2 nodes."""
  issues: list[str] = []
  for label, paths, group_name in (
      ("Serial port(s)", serial_paths, "dialout"),
      ("V4L2 camera node(s)", video_paths, "video"),
  ):
    bad, seen = [], set()
    for raw in paths:
      if not raw or not os.path.exists(raw):
        continue
      real = os.path.realpath(raw)
      if real in seen:
        continue
      seen.add(real)
      if not os.access(real, os.R_OK | os.W_OK):
        bad.append(raw)
    if bad:
      hint = ""
      if not _user_in_group(group_name):
        hint = (
            f" and user not in '{group_name}' "
            '(run: sudo usermod -aG video,dialout "$USER")'
        )
      issues.append(f"{label} ({', '.join(bad)}) lack R/W permission{hint}.")
  return issues


def find_conflicting_processes(
    extra_paths: Sequence[str] = (),
    *,
    proc_root: Path = Path("/proc"),
    own_pid: int | None = None,
) -> list[dict[str, Any]]:
  """Scans `/proc/<pid>/fd` for processes holding robot serial/video nodes."""
  if not proc_root.is_dir():
    return []
  extra_real = {
      os.path.realpath(p) for p in extra_paths if p and str(p).strip()
  }
  self_pid = os.getpid() if own_pid is None else int(own_pid)
  conflicts: list[dict[str, Any]] = []
  seen: set[tuple[int, str]] = set()
  try:
    entries = sorted(proc_root.iterdir(), key=lambda p: p.name)
  except OSError:
    return []

  for pid_dir in entries:
    if not pid_dir.name.isdigit() or int(pid_dir.name) == self_pid:
      continue
    pid = int(pid_dir.name)
    try:
      fd_entries = list((pid_dir / "fd").iterdir())
    except OSError:
      continue
    comm: str | None = None
    for fd_link in fd_entries:
      try:
        target = os.readlink(fd_link)
      except OSError:
        continue
      if not target.startswith("/dev/"):
        continue
      norm = os.path.realpath(target)
      matched = (
          target.startswith(_CONFLICT_PREFIXES)
          or norm.startswith(_CONFLICT_PREFIXES)
          or norm in extra_real
          or target in extra_real
      )
      if not matched or (pid, norm) in seen:
        continue
      seen.add((pid, norm))
      if comm is None:
        try:
          comm = (
              (pid_dir / "comm")
              .read_text(encoding="utf-8", errors="replace")
              .strip()
              or "?"
          )
        except OSError:
          comm = "unknown"
      conflicts.append({"pid": pid, "process": comm, "device_path": norm})
  return conflicts


def discover_fci_arp_candidates(
    *,
    exclude_ips: Collection[str] = (),
    prefer_prefixes: Collection[str] = (),
    max_candidates: int = 64,
    arp_path: Path = Path("/proc/net/arp"),
) -> list[str]:
  """Scans up to `max_candidates` `/proc/net/arp` IPv4 neighbors on TCP 1337."""
  excluded = {ip.strip() for ip in exclude_ips if ip and ip.strip()}
  preferred = tuple(p.strip() for p in prefer_prefixes if p and p.strip())
  ips: list[str] = []
  try:
    lines = arp_path.read_text(encoding="utf-8", errors="ignore").splitlines()
  except OSError:
    return []
  for line in lines[1:]:
    parts = line.split()
    if len(parts) < 3:
      continue
    ip, flags = parts[0].strip(), parts[2].strip()
    if (
        not ip
        or ip in excluded
        or ip.startswith("127.")
        or flags in ("0x0", "0x00")
    ):
      continue
    ips.append(ip)
  unique_ips = sorted(
      set(ips),
      key=lambda addr: (not any(addr.startswith(p) for p in preferred), addr),
  )[: max(0, int(max_candidates))]
  if not unique_ips:
    return []
  with concurrent.futures.ThreadPoolExecutor(
      max_workers=min(8, len(unique_ips))
  ) as pool:
    checks = list(
        pool.map(
            lambda addr: (
                addr,
                fr3_arm_controller.tcp_port_reachable(addr, timeout_s=0.25),
            ),
            unique_ips,
        )
    )
  return [addr for addr, ok in checks if ok]


def _collect_latency_advisories(
    ports: Sequence[robotiq_gripper_controller.RobotiqPortInfo],
    cfg: fr3_config.RobotConfig,
) -> list[str]:
  """Flags FTDI adapters with `latency_timer > 1 ms`."""
  advs: list[str] = []
  checked: set[str] = set()
  for port in ports:
    checked.add(os.path.realpath(port.device or port.path))
    if port.latency_timer_ms is not None and port.latency_timer_ms > 1:
      advs.append(
          f"FTDI latency_timer={port.latency_timer_ms} ms on {port.path} "
          f"({port.device}); lower to 1 ms."
      )
  for side in fr3_config.ARM_SIDES:
    port_path = cfg.arms.arm(side).gripper_port
    if not port_path or not os.path.exists(port_path):
      continue
    real = os.path.realpath(port_path)
    if real in checked:
      continue
    checked.add(real)
    lat = robotiq_gripper_controller.read_latency_timer_ms(real)
    if lat is not None and lat > 1:
      advs.append(
          f"FTDI latency_timer={lat} ms on {port_path} ({real}); "
          "lower to 1 ms."
      )
  return advs


def _render_fk_overlay(
    mj_model: Any,
    snapshot: Mapping[str, fr3_camera_controller.CameraFrame],
    left_q: Sequence[float],
    right_q: Sequence[float],
    hw_cal: Mapping[str, fr3_camera_controller.CameraCalibration] | None,
    out_path: Path,
) -> str | None:
  """Projects left/right pinch TCP FK onto 2x2 camera views and saves PNG."""
  try:
    cal = fr3_model.get_camera_calibration_opencv(mj_model, left_q, right_q)
    fr3_camera_controller.apply_rectified_camera_calibration(cal, hw_cal)
    p_l, _ = fr3_model.compute_arm_fk(mj_model, "left", left_q)
    p_r, _ = fr3_model.compute_arm_fk(mj_model, "right", right_q)
    tcp_positions: dict[fr3_config.ArmSide, np.ndarray] = {
        "left": p_l,
        "right": p_r,
    }
    overlay: dict[str, fr3_camera_controller.CameraFrame] = {}
    for cam in fr3_config.CANONICAL_CAMERAS:
      frm = snapshot.get(cam)
      if frm is None:
        continue
      tile, _ = fr3_duo_robot.draw_fk_crosshairs(
          frm.rgb, cal.get(cam), tcp_positions
      )
      overlay[cam] = dataclasses.replace(frm, rgb=tile)
    fr3_recording.save_rgb_png(
        fr3_camera_controller.render_contact_sheet(overlay), out_path
    )
    return str(out_path)
  except (RuntimeError, OSError, ValueError, KeyError, ImportError):
    return None


def _save_wrist_preview(
    snapshot: Mapping[str, fr3_camera_controller.CameraFrame],
    ser_a: str,
    ser_b: str,
    out_path: Path,
) -> str | None:
  """Saves side-by-side `A: serial=... | B: serial=...` wrist preview PNG."""
  frm_a = snapshot.get("wrist_camera_left")
  frm_b = snapshot.get("wrist_camera_right")
  if frm_a is None and frm_b is None:
    return None
  try:
    t_a = fr3_camera_controller.render_labeled_tile(
        None if frm_a is None else frm_a.rgb, f"A: serial={ser_a or 'MISSING'}"
    )
    t_b = fr3_camera_controller.render_labeled_tile(
        None if frm_b is None else frm_b.rgb, f"B: serial={ser_b or 'MISSING'}"
    )
    fr3_recording.save_rgb_png(
        np.ascontiguousarray(np.concatenate([t_a, t_b], axis=1)), out_path
    )
    return str(out_path)
  except (RuntimeError, OSError, ValueError, ImportError):
    return None


def _probe_cameras(
    cfg: fr3_config.RobotConfig,
    mj_model: Any,
    arms_out: Mapping[fr3_config.ArmSide, Mapping[str, Any]],
    *,
    no_cameras: bool,
    output_dir: Path | None,
    warnings_out: list[str],
    advisories_out: list[str],
) -> tuple[dict[str, Any], list[str]]:
  """Probes cameras read-only and saves contact/FK/wrist PNGs when requested."""
  mismatches = fr3_config.check_calibrated_camera_serials(cfg, warn=False)
  for msg in mismatches:
    _add_unique(warnings_out, msg)
  uncalibrated = [
      cam for cam in fr3_config.CANONICAL_CAMERAS
      if cam not in cfg.cameras.extrinsics
  ]
  if uncalibrated:
    _add_unique(
        advisories_out,
        f"Cameras using nominal CAD extrinsics (uncalibrated): {uncalibrated}; "
        "inspect fk_projection_overlay_2x2.png and run `bringup.py "
        "calibrate-cameras` unless the operator chooses to skip.",
    )
  cam_out: dict[str, Any] = {
      "skipped": bool(no_cameras), "discovered": [], "freshness": None,
      "serial_mismatches": mismatches, "uncalibrated_cameras": uncalibrated,
      "contact_sheet_path": None, "fk_projection_overlay_path": None,
      "wrist_preview_path": None, "error": None,
  }
  if no_cameras:
    _add_unique(advisories_out, "Cameras skipped (--no-cameras).")
    return cam_out, []

  discovered = fr3_camera_controller.discover_cameras()
  cam_out["discovered"] = [dataclasses.asdict(d) for d in discovered]
  video_paths = [d.device_path for d in discovered if d.device_path]
  wrists_bound = bool(
      cfg.cameras.wrist_left_serial and cfg.cameras.wrist_right_serial
  )
  zeds = [d for d in discovered if d.family == "zed"]
  rs_sers = sorted(
      d.serial for d in discovered if d.family == "realsense" and d.serial
  )
  ser_a, ser_b = cfg.cameras.wrist_left_serial, cfg.cameras.wrist_right_serial
  if not wrists_bound:
    rem = [s for s in rs_sers if s not in (ser_a, ser_b)]
    ser_a = ser_a or (rem.pop(0) if rem else "")
    ser_b = ser_b or (rem.pop(0) if rem else "")
  head_ser = cfg.cameras.head_serial or (
      zeds[0].serial if len(zeds) == 1 else ""
  )

  if wrists_bound:
    specs: Any = fr3_config.CamerasConfig(
        ser_a, ser_b, head_ser, cfg.cameras.zed_conf_path
    )
  else:
    s_cls = fr3_camera_controller.CameraStreamSpec
    specs = {}
    if zeds or head_ser:
      specs["head_stereo"] = s_cls(
          "head_stereo", head_ser, width=2560, height=720,
          zed_conf_path=cfg.cameras.zed_conf_path,
      )
    if ser_a:
      specs["wrist_camera_left"] = s_cls("wrist_camera_left", ser_a)
    if ser_b:
      specs["wrist_camera_right"] = s_cls("wrist_camera_right", ser_b)
    if not specs:
      cam_out["error"] = "No cameras configured or discovered."
      _add_unique(warnings_out, cam_out["error"])
      return cam_out, video_paths

  try:
    with fr3_camera_controller.Fr3DuoCameraController(specs=specs) as rig:
      freshness = rig.check_freshness(
          max_age_s=0.30, num_reads=3, interval_s=0.05
      )
      snapshot, hw_cal = rig.capture_all(), rig.get_hardware_calibration()
  except (RuntimeError, OSError, ImportError, ValueError) as exc:
    cam_out["error"] = f"{type(exc).__name__}: {exc}"
    _add_unique(warnings_out, f"Camera probe failed: {cam_out['error']}")
    return cam_out, video_paths

  cam_out["freshness"] = dataclasses.asdict(freshness)
  for err in freshness.errors:
    _add_unique(warnings_out, err)

  if output_dir is not None:
    output_dir.mkdir(parents=True, exist_ok=True)
    sheet_path = output_dir / "contact_sheet_2x2.png"
    with contextlib.suppress(RuntimeError, OSError, ValueError, ImportError):
      fr3_recording.save_rgb_png(
          fr3_camera_controller.render_contact_sheet(snapshot), sheet_path
      )
      cam_out["contact_sheet_path"] = str(sheet_path)
    if mj_model is not None:
      cam_out["fk_projection_overlay_path"] = _render_fk_overlay(
          mj_model, snapshot, arms_out["left"]["q_rad"],
          arms_out["right"]["q_rad"], hw_cal,
          output_dir / "fk_projection_overlay_2x2.png",
      )
    if not wrists_bound:
      preview = _save_wrist_preview(
          snapshot, ser_a, ser_b, output_dir / "wrist_preview.png"
      )
      cam_out["wrist_preview_path"] = preview
      if preview is not None:
        _add_unique(
            advisories_out,
            f"Wrist serials unbound; inspect {preview} "
            f"(A: serial={ser_a or 'MISSING'} | "
            f"B: serial={ser_b or 'MISSING'}) and run `bringup.py bind`.",
        )
  return cam_out, video_paths


def cmd_probe(args: argparse.Namespace) -> tuple[int, dict[str, Any]]:
  """Runs strictly read-only host, FCI, Desk/FK, Modbus, and camera probe."""
  cfg, cfg_exists = _load_config(args.config, allow_missing=True)
  if args.left_ip:
    cfg.arms.left.ip = str(args.left_ip).strip()
  if args.right_ip:
    cfg.arms.right.ip = str(args.right_ip).strip()

  rt = fr3_config.resolve_realtime_config("auto")
  menagerie = fr3_model.find_menagerie_dir()
  warnings_out: list[str] = []
  advisories_out: list[str] = []
  mj_model: Any = None
  if menagerie is None:
    _add_unique(warnings_out, "MuJoCo Menagerie assets not found.")
  else:
    try:
      mj_model, _ = fr3_model.build_fr3_duo_mjcf(cfg, menagerie_dir=menagerie)
    except (RuntimeError, OSError, ValueError) as exc:
      _add_unique(warnings_out, f"Failed to build Duo MJCF: {exc}")

  arms_out: dict[fr3_config.ArmSide, dict[str, Any]] = {}
  for side in fr3_config.ARM_SIDES:
    ip = cfg.arms.arm(side).ip
    tcp_ok = fr3_arm_controller.tcp_port_reachable(ip) if ip else False
    res = fr3_arm_controller.probe_arm_readonly(
        side, ip, mj_model,
        realtime_cfg_name=rt.realtime_config, tcp_reachable=tcp_ok,
    )
    for msg in res.warnings:
      _add_unique(warnings_out, msg)
    if tcp_ok and not res.connected:
      _add_unique(
          warnings_out,
          f"FR3 {side} ({ip}): TCP 1337 reachable but FCI probe failed.",
      )
    for adv in res.advisories:
      _add_unique(advisories_out, adv)
    arms_out[side] = {
        **dataclasses.asdict(res), "ip": ip, "tcp_1337_reachable": tcp_ok
    }

  discovered_fci_ips: list[str] = []
  if any(not arms_out[s]["tcp_1337_reachable"] for s in fr3_config.ARM_SIDES):
    configured_ips = [
        arms_out[s]["ip"] for s in fr3_config.ARM_SIDES if arms_out[s]["ip"]
    ]
    prefixes = [
        f"{ip.rsplit('.', 1)[0]}." for ip in configured_ips if "." in ip
    ]
    discovered_fci_ips = discover_fci_arp_candidates(
        exclude_ips=configured_ips, prefer_prefixes=prefixes
    )
    if discovered_fci_ips:
      _add_unique(
          advisories_out,
          "Reachable FCI candidate IP(s) on local ARP table: "
          f"{discovered_fci_ips}; confirm robot-left (+Y) vs robot-right (-Y) "
          "and run `bringup.py bind --left-ip <L> --right-ip <R>`.",
      )

  try:
    ports = robotiq_gripper_controller.discover_robotiq_ports()
  except RuntimeError as exc:
    ports = ()
    _add_unique(warnings_out, str(exc))

  grippers_out: dict[str, Any] = {
      "discovered_ports": [dataclasses.asdict(p) for p in ports],
  }
  serial_paths = [p.device or p.path for p in ports]
  for side in fr3_config.ARM_SIDES:
    ac = cfg.arms.arm(side)
    if ac.gripper_port:
      serial_paths.append(ac.gripper_port)
      gp = robotiq_gripper_controller.probe_gripper_readonly(
          ac.gripper_port,
          open_ratio=ac.gripper_open_ratio,
          closed_ratio=ac.gripper_closed_ratio,
      )
      g_dict = dataclasses.asdict(gp)
      g_dict.pop("status", None)
      g_dict["configured"] = True
      g_dict["calibrated_ratios"] = (
          list(ac.gripper_ratios) if ac.gripper_ratios is not None else None
      )
      grippers_out[side] = g_dict
      if not gp.connected:
        _add_unique(
            warnings_out, f"Robotiq {side} ({ac.gripper_port}): {gp.error}"
        )
      elif gp.fault_code in _BENIGN_IDLE_ROBOTIQ_FAULTS:
        _add_unique(
            advisories_out,
            f"Robotiq {side} ({ac.gripper_port}) idle comms watchdog "
            f"fault={gp.fault_code} (benign; clears on next command).",
        )
      elif gp.fault_code:
        _add_unique(
            warnings_out,
            f"Robotiq {side} ({ac.gripper_port}) fault={gp.fault_code}",
        )
      if gp.connected and not gp.activated:
        _add_unique(
            advisories_out,
            f"Robotiq {side} ({ac.gripper_port}) unactivated; run "
            "`calibrate-grippers` or `activate_grippers()`.",
        )
    else:
      grippers_out[side] = {
          "port": "", "configured": False, "connected": False,
          "activated": False, "fault_code": None, "position_ratio": None,
          "calibrated_ratios": None, "error": "Not configured",
      }

  cameras_out, video_paths = _probe_cameras(
      cfg, mj_model, arms_out, no_cameras=bool(args.no_cameras),
      output_dir=args.output_dir, warnings_out=warnings_out,
      advisories_out=advisories_out,
  )
  usb_issues = _check_usb_permissions(serial_paths, video_paths)
  for issue in usb_issues:
    _add_unique(warnings_out, issue)
  conflicts = find_conflicting_processes([*serial_paths, *video_paths])
  for proc in conflicts:
    _add_unique(
        warnings_out,
        f"Process '{proc['process']}' (PID {proc['pid']}) holds "
        f"{proc['device_path']}.",
    )
  lat_advs = _collect_latency_advisories(ports, cfg)
  for adv in lat_advs:
    _add_unique(advisories_out, adv)

  missing = fr3_config.validate_robot_config_complete(cfg)
  arms_ok = all(
      arms_out[s]["connected"]
      and arms_out[s]["desk_audit"] is not None
      and bool(arms_out[s]["desk_audit"]["ok"])
      for s in fr3_config.ARM_SIDES
  )
  grips_ok = all(
      grippers_out[s]["connected"]
      and grippers_out[s]["fault_code"]
      in (None, 0, *_BENIGN_IDLE_ROBOTIQ_FAULTS)
      for s in fr3_config.ARM_SIDES
  )
  cams_ok = (
      not cameras_out["skipped"]
      and not cameras_out["serial_mismatches"]
      and cameras_out["freshness"] is not None
      and bool(cameras_out["freshness"]["ok"])
  )
  ready = (
      not missing and menagerie is not None and not usb_issues
      and not conflicts and arms_ok and grips_ok and cams_ok
  )
  return 0, {
      "command": "probe", "ok": True, "ready_for_motion": ready,
      "config_path": str(args.config), "config_exists": cfg_exists,
      "config_missing": missing,
      "host": {
          "preempt_rt": rt.is_preempt_rt,
          "realtime_config": rt.realtime_config,
          "max_speed_deg_s": rt.max_joint_speed_deg_s,
          "menagerie_found": menagerie is not None,
          "menagerie_dir": str(menagerie) if menagerie is not None else None,
          "usb_permission_issues": usb_issues,
          "conflicting_processes": conflicts,
          "latency_advisories": lat_advs,
          "discovered_fci_ips": discovered_fci_ips,
      },
      "arms": arms_out, "grippers": grippers_out, "cameras": cameras_out,
      "warnings": warnings_out, "advisories": advisories_out,
  }


def cmd_bind(args: argparse.Namespace) -> tuple[int, dict[str, Any]]:
  """Writes explicit and unambiguous auto-detected hardware bindings."""
  cfg, existed = _load_config(args.config, allow_missing=True)
  changes: dict[str, Any] = {}
  skipped: list[str] = []

  arm_bindings: tuple[tuple[fr3_config.ArmSide, str, Any], ...] = (
      ("left", "ip", args.left_ip),
      ("right", "ip", args.right_ip),
      ("left", "gripper_port", args.left_gripper),
      ("right", "gripper_port", args.right_gripper),
  )
  for side, attr, val in arm_bindings:
    if val is not None:
      clean = str(val).strip()
      setattr(cfg.arms.arm(side), attr, clean)
      changes[f"arms.{side}.{attr}"] = clean

  for attr, val in (
      ("wrist_left_serial", args.wrist_left_serial),
      ("wrist_right_serial", args.wrist_right_serial),
      ("head_serial", args.head_serial),
      ("zed_conf_path", args.zed_conf_path),
  ):
    if val is not None:
      clean = str(val).strip()
      setattr(cfg.cameras, attr, clean)
      changes[f"cameras.{attr}"] = clean

  if args.auto:
    for side, default_ip in _DEFAULT_ARM_IPS:
      if f"arms.{side}.ip" in changes:
        continue
      ac = cfg.arms.arm(side)
      if not existed or not ac.ip:
        if fr3_arm_controller.tcp_port_reachable(default_ip):
          ac.ip = default_ip
          changes[f"arms.{side}.ip"] = default_ip
        elif not existed:
          ac.ip = ""
          skipped.append(
              f"Default FR3 {side} IP {default_ip} unreachable; "
              f"pass --{side}-ip."
          )
    try:
      ports = robotiq_gripper_controller.discover_robotiq_ports()
    except RuntimeError:
      ports = ()
    unmapped = []
    for port in ports:
      if port.side is not None and port.side in fr3_config.ARM_SIDES:
        ac = cfg.arms.arm(port.side)
        if not ac.gripper_port:
          ac.gripper_port = port.path
          changes[f"arms.{port.side}.gripper_port"] = port.path
      else:
        unmapped.append(port.path)
    if unmapped and (
        not cfg.arms.left.gripper_port or not cfg.arms.right.gripper_port
    ):
      skipped.append(
          f"Unmapped Robotiq port(s) ({', '.join(unmapped)}); never guessed. "
          "Pulse via `calibrate-grippers --port` or pass `--left/right-gripper`"
      )
    cams = fr3_camera_controller.discover_cameras()
    zeds = [c for c in cams if c.family == "zed"]
    if len(zeds) == 1 and not cfg.cameras.head_serial:
      z_ser = zeds[0].serial
      conf = fr3_camera_controller.resolve_zed_conf_path(
          serial=z_ser, zed_conf_path=cfg.cameras.zed_conf_path
      )
      if not z_ser and conf is not None and conf.stem.lower().startswith("sn"):
        z_ser = conf.stem[2:]
      if z_ser:
        cfg.cameras.head_serial = z_ser
        changes["cameras.head_serial"] = z_ser
    elif len(zeds) > 1 and not cfg.cameras.head_serial:
      skipped.append(f"Multiple ZED cameras ({len(zeds)}); head_serial skipped")
    rs_sers = sorted(
        c.serial for c in cams if c.family == "realsense" and c.serial
    )
    if rs_sers and (
        not cfg.cameras.wrist_left_serial or not cfg.cameras.wrist_right_serial
    ):
      skipped.append(
          f"Ambiguous RealSense wrist serials ({', '.join(rs_sers)}); "
          "never guessed. Confirm `wrist_preview.png` and pass "
          "`--wrist-left-serial`/`--wrist-right-serial`."
      )

  if args.swap_wrists:
    cfg.cameras.wrist_left_serial, cfg.cameras.wrist_right_serial = (
        cfg.cameras.wrist_right_serial, cfg.cameras.wrist_left_serial,
    )
    changes["swapped_wrists"] = True
  if args.swap_grippers:
    cfg.arms.left.gripper_port, cfg.arms.right.gripper_port = (
        cfg.arms.right.gripper_port, cfg.arms.left.gripper_port,
    )
    cfg.arms.left.gripper_ratios, cfg.arms.right.gripper_ratios = (
        cfg.arms.right.gripper_ratios, cfg.arms.left.gripper_ratios,
    )
    changes["swapped_grippers"] = True

  fr3_config.save_robot_config(cfg, args.config)
  return 0, {
      "command": "bind", "ok": True, "config_path": str(args.config),
      "changes": changes, "skipped_ambiguous": skipped,
      "config": cfg.to_dict(),
      "config_missing": fr3_config.validate_robot_config_complete(cfg),
  }


def cmd_calibrate_table(args: argparse.Namespace) -> tuple[int, dict[str, Any]]:
  """Zero-motion FCI FK cuff-touch snapshot persisting `TableConfig`."""
  width_m, depth_m = float(args.width_m), float(args.depth_m)
  if (
      not math.isfinite(width_m) or width_m <= 0.0
      or not math.isfinite(depth_m) or depth_m <= 0.0
  ):
    return 2, {
        "command": "calibrate-table", "ok": False,
        "error": f"Invalid width_m={width_m!r} or depth_m={depth_m!r}.",
    }

  cfg, _ = _load_config(args.config)
  arms = _resolve_arm_sides(args.arm)
  mj_model, _ = fr3_model.build_fr3_duo_mjcf(cfg)
  if args.dry_run:
    return 0, {
        "command": "calibrate-table", "ok": True, "dry_run": True,
        "arms": list(arms),
        "current_table": (
            dataclasses.asdict(cfg.table) if cfg.table is not None else None
        ),
        "proposed_dimensions": {"width_m": width_m, "depth_m": depth_m},
        "config_missing": fr3_config.validate_robot_config_complete(cfg),
    }

  coords: dict[fr3_config.ArmSide, list[float]] = {}
  samples: dict[fr3_config.ArmSide, dict[str, Any]] = {}
  errors: list[str] = []
  for side in arms:
    ip = cfg.arms.arm(side).ip
    res = fr3_arm_controller.probe_arm_readonly(
        side, ip, mj_model, realtime_cfg_name="kIgnore"
    )
    mode = res.desk_audit.robot_mode if res.desk_audit is not None else None
    samples[side] = {
        "connected": res.connected, "tcp_pos_base_m": list(res.tcp_pos_base_m),
        "fk_pos_error_m": res.fk_pos_error_m, "robot_mode": mode,
        "connection_error": res.connection_error,
    }
    if not res.connected or len(res.tcp_pos_base_m) < 3:
      errors.append(f"FR3 {side} ({ip}) unreachable: {res.connection_error}")
      continue
    xyz = [float(v) for v in res.tcp_pos_base_m[:3]]
    if not all(math.isfinite(v) for v in xyz):
      errors.append(f"FR3 {side} non-finite tcp_pos_base_m={xyz!r}")
      continue
    if mode is None or not fr3_arm_controller.is_idle_robot_mode(mode):
      errors.append(f"FR3 {side} Desk robot_mode={mode!r} (expected kIdle).")
    fk = res.fk_pos_error_m
    if (
        fk is None
        or not math.isfinite(float(fk))
        or float(fk) > _TABLE_MAX_FK_ERR_M
    ):
      errors.append(f"FR3 {side} fk_pos_error_m ({fk!r}) exceeds 5.0 mm gate.")
    if len(res.q_rad) == 7 and all(math.isfinite(float(q)) for q in res.q_rad):
      _, r_ee = fr3_model.compute_arm_fk(mj_model, side, res.q_rad)
      tip_xyz = (
          np.asarray(xyz, dtype=np.float64)
          + fr3_model.CLOSED_GRIPPER_TIP_OFFSET_Z_M * r_ee[:, 2]
      ).tolist()
    else:
      tip_xyz = [
          xyz[0],
          xyz[1],
          xyz[2] - fr3_model.CLOSED_GRIPPER_TIP_OFFSET_Z_M,
      ]
    samples[side]["fingertip_pos_base_m"] = [
        round(float(v), 5) for v in tip_xyz
    ]
    coords[side] = tip_xyz

  if "left" in coords and "right" in coords:
    spread = abs(coords["left"][2] - coords["right"][2])
    if spread > _TABLE_MAX_Z_SPREAD_M:
      errors.append(
          f"Left/right Z spread {spread * 1000.0:.1f} mm > 25.0 mm "
          f"(left={coords['left'][2]:+.5f}, right={coords['right'][2]:+.5f})."
      )
  if errors:
    return 1, {
        "command": "calibrate-table", "ok": False, "dry_run": False,
        "arms": list(arms), "samples": samples, "errors": errors,
        "error": "; ".join(errors),
    }

  x_front = round(sum(v[0] for v in coords.values()) / len(coords), 6)
  z_m = round(sum(v[2] for v in coords.values()) / len(coords), 6)
  advisories: list[str] = []
  if abs(z_m) > _TABLE_MAX_ABS_Z_ADVISORY_M:
    advisories.append(
        f"Measured z_m={z_m:+.4f} m exceeds +/-0.15 m from Duo base; "
        "confirm closed fingertips rested on tabletop."
    )
  if x_front <= fr3_model.BRACKET_UNDERSIDE_FRONT_X_M:
    advisories.append(
        f"Measured x_front_m={x_front:+.4f} m <= bracket lip "
        f"({fr3_model.BRACKET_UNDERSIDE_FRONT_X_M:+.5f} m)."
    )

  cfg.table = fr3_config.TableConfig(
      z_m=z_m, x_front_m=x_front,
      width_m=round(width_m, 6), depth_m=round(depth_m, 6),
  )
  fr3_config.save_robot_config(cfg, args.config)
  return 0, {
      "command": "calibrate-table", "ok": True, "dry_run": False,
      "config_path": str(args.config), "arms": list(arms), "samples": samples,
      "table": dataclasses.asdict(cfg.table),
      "table_box_bounds": dataclasses.asdict(cfg.table_box_bounds),
      "advisories": advisories,
      "config_missing": fr3_config.validate_robot_config_complete(cfg),
  }


def _stroke_dict(
    cal: robotiq_gripper_controller.StrokeCalibrationResult, port: str
) -> dict[str, Any]:
  return {
      **dataclasses.asdict(cal),
      "port": port,
      "empty_close_threshold": cal.empty_close_threshold,
  }


def cmd_calibrate_grippers(
    args: argparse.Namespace,
) -> tuple[int, dict[str, Any]]:
  """Runs Robotiq stroke calibration (`0->1(->0)`) or single-port pulse."""
  leave_closed = bool(args.leave_closed)
  if args.port:
    port = str(args.port).strip()
    if args.dry_run:
      return 0, {
          "command": "calibrate-grippers", "ok": True, "dry_run": True,
          "port": port, "leave_closed": leave_closed,
      }
    with robotiq_gripper_controller.RobotiqGripper(port=port) as gripper:
      cal = gripper.calibrate_stroke(leave_closed=leave_closed)
    return (0 if cal.stroke_ok else 1), {
        "command": "calibrate-grippers", "ok": cal.stroke_ok, "dry_run": False,
        "leave_closed": leave_closed, "saved_config": False,
        "port_result": _stroke_dict(cal, port),
    }

  cfg, _ = _load_config(args.config)
  sides = _resolve_arm_sides(args.arm)
  missing_ports = [
      f"arms.{s}.gripper_port"
      for s in sides
      if not cfg.arms.arm(s).gripper_port
  ]
  if args.dry_run:
    return 0, {
        "command": "calibrate-grippers", "ok": True, "dry_run": True,
        "arms": {s: cfg.arms.arm(s).gripper_port for s in sides},
        "leave_closed": leave_closed, "missing_ports": missing_ports,
        "config_missing": fr3_config.validate_robot_config_complete(cfg),
    }
  if missing_ports:
    return 2, {
        "command": "calibrate-grippers", "ok": False, "dry_run": False,
        "error": f"Missing gripper_port: {', '.join(missing_ports)}",
        "config_missing": missing_ports,
    }

  results: dict[fr3_config.ArmSide, dict[str, Any]] = {}
  any_saved = False
  for side in sides:
    ac = cfg.arms.arm(side)
    with robotiq_gripper_controller.RobotiqGripper(
        port=ac.gripper_port
    ) as gripper:
      cal = gripper.calibrate_stroke(leave_closed=leave_closed)
    results[side] = _stroke_dict(cal, ac.gripper_port)
    if cal.stroke_ok:
      open_r, closed_r = robotiq_gripper_controller.validate_calibrated_ratios(
          cal.open_ratio, cal.closed_ratio
      )
      if open_r is not None and closed_r is not None:
        ac.gripper_ratios = (open_r, closed_r)
        any_saved = True

  if any_saved:
    fr3_config.save_robot_config(cfg, args.config)
  all_ok = all(r["stroke_ok"] for r in results.values())
  return (0 if all_ok else 1), {
      "command": "calibrate-grippers", "ok": all_ok, "dry_run": False,
      "config_path": str(args.config), "leave_closed": leave_closed,
      "saved_config": any_saved, "results": results,
      "config_missing": fr3_config.validate_robot_config_complete(cfg),
  }


def cmd_calibrate_cameras(
    args: argparse.Namespace,
) -> tuple[int, dict[str, Any]]:
  """Runs automated markerless extrinsic camera calibration."""
  cfg, _ = _load_config(args.config)
  missing = fr3_config.validate_robot_config_complete(cfg)
  if not args.dry_run and missing:
    return 2, {
        "command": "calibrate-cameras", "ok": False, "dry_run": False,
        "error": f"Incomplete config: {', '.join(missing)}",
        "config_missing": missing,
    }

  cal_mod = _import_camera_calibration()
  watcher_cm = (
      contextlib.nullcontext(None)
      if args.dry_run
      else fr3_safety.AbortWatcher()
  )
  with watcher_cm as watcher:
    report = cal_mod.run_markerless_extrinsic_calibration(
        cfg, mode="hardware", dry_run=bool(args.dry_run),
        cameras=args.cameras, output_dir=args.output_dir,
        abort_watcher=watcher,
    )

  saved_cams = list(report.saved_cameras)
  saved = False
  if (
      not args.dry_run
      and not report.aborted
      and report.updated_config is not None
      and (report.ok or bool(saved_cams))
  ):
    fr3_config.save_robot_config(report.updated_config, args.config)
    saved = True

  ok_or_aborted = report.aborted or report.ok
  out = dataclasses.asdict(report)
  out.pop("updated_config", None)
  out["command"] = "calibrate-cameras"
  out["saved_config"] = saved
  out["saved_cameras"] = saved_cams
  return (0 if ok_or_aborted else 1), out


def cmd_home(args: argparse.Namespace) -> tuple[int, dict[str, Any]]:
  """Homes left, right, or both arms with `allow_initial_table_lift=True`."""
  cfg, _ = _load_config(args.config)
  missing = fr3_config.validate_robot_config_complete(cfg)
  if not args.dry_run and missing:
    return 2, {
        "command": "home", "ok": False, "dry_run": False,
        "error": f"Incomplete config: {', '.join(missing)}",
        "config_missing": missing,
    }

  watcher_cm = (
      contextlib.nullcontext(None)
      if args.dry_run
      else fr3_safety.AbortWatcher()
  )
  with (
      fr3_duo_robot.Fr3DuoRobot(
          cfg, mode="hardware", dry_run=bool(args.dry_run)
      ) as robot,
      watcher_cm as watcher,
  ):
    arm_arg: fr3_config.ArmSide | Literal["both"]
    if args.arm == "both":
      arm_arg = "both"
    else:
      arm_arg = fr3_config.validate_arm_side(str(args.arm))
    res = robot.home(
        arm=arm_arg, abort_watcher=watcher, allow_initial_table_lift=True
    )

  return (0 if (res.ok or res.aborted) else 1), {
      **dataclasses.asdict(res),
      "command": "home", "arm": str(args.arm),
      "allow_initial_table_lift": True, "config_missing": missing,
  }


def build_parser() -> argparse.ArgumentParser:
  """Builds the 6-subcommand non-interactive argument parser."""
  parser = argparse.ArgumentParser(
      description="Non-interactive JSON-first FR3 Duo bring-up CLI."
  )
  sub = parser.add_subparsers(dest="command", required=True)
  default_cfg = fr3_config.default_config_path()

  def _add(name: str, help_text: str) -> argparse.ArgumentParser:
    sp = sub.add_parser(name, help=help_text)
    sp.add_argument(
        "--config",
        type=Path,
        default=default_cfg,
        help=(
            f"Robot config JSON path (defaults to "
            f"${fr3_config.CONFIG_PATH_ENV_VAR} or "
            f"{fr3_config.DEFAULT_CONFIG_PATH})."
        ),
    )
    return sp

  p_probe = _add("probe", "Pure read-only host, FCI, Modbus, camera probe.")
  p_probe.add_argument("--left-ip", type=str, default=None)
  p_probe.add_argument("--right-ip", type=str, default=None)
  p_probe.add_argument("--no-cameras", action="store_true")
  p_probe.add_argument("--output-dir", type=Path, default=None)

  p_bind = _add("bind", "Pure config write for IPs, grippers, cameras.")
  p_bind.add_argument("--auto", action="store_true")
  for flag in (
      "--left-ip", "--right-ip", "--left-gripper", "--right-gripper",
      "--wrist-left-serial", "--wrist-right-serial", "--head-serial",
      "--zed-conf-path",
  ):
    p_bind.add_argument(flag, type=str, default=None)
  p_bind.add_argument("--swap-wrists", action="store_true")
  p_bind.add_argument("--swap-grippers", action="store_true")

  p_tbl = _add("calibrate-table", "Zero-motion FCI FK cuff-touch snapshot.")
  p_tbl.add_argument(
      "--arm", choices=(*fr3_config.ARM_SIDES, "both"), default="left"
  )
  p_tbl.add_argument(
      "--width-m", type=float, default=fr3_config.DEFAULT_TABLE_WIDTH_M
  )
  p_tbl.add_argument(
      "--depth-m", type=float, default=fr3_config.DEFAULT_TABLE_DEPTH_M
  )
  p_tbl.add_argument("--dry-run", action="store_true")

  p_grip = _add(
      "calibrate-grippers", "Stroke-calibrate grippers or pulse one port."
  )
  p_grip.add_argument(
      "--arm", choices=("both", *fr3_config.ARM_SIDES), default="both"
  )
  p_grip.add_argument("--port", type=str, default=None)
  p_grip.add_argument("--leave-closed", action="store_true")
  p_grip.add_argument("--dry-run", action="store_true")

  p_cam = _add("calibrate-cameras", "Automated markerless camera cal.")
  p_cam.add_argument(
      "--cameras", choices=("all", "head", "wrists"), default="all"
  )
  p_cam.add_argument("--dry-run", action="store_true")
  p_cam.add_argument("--output-dir", type=Path, default=None)

  p_home = _add("home", "Home arm(s) with allow_initial_table_lift=True.")
  p_home.add_argument(
      "--arm", choices=("both", *fr3_config.ARM_SIDES), default="both"
  )
  p_home.add_argument("--dry-run", action="store_true")
  return parser


_DISPATCH: Mapping[str, Any] = {
    "probe": cmd_probe, "bind": cmd_bind,
    "calibrate-table": cmd_calibrate_table,
    "calibrate-grippers": cmd_calibrate_grippers,
    "calibrate-cameras": cmd_calibrate_cameras, "home": cmd_home,
}


def main(argv: Sequence[str] | None = None) -> int:
  """Parses CLI args, executes one atomic subcommand, and prints JSON."""
  args = build_parser().parse_args(argv)
  try:
    rc, payload = _DISPATCH[args.command](args)
  except Exception as exc:  # pylint: disable=broad-exception-caught
    rc = 1
    payload = {
        "command": args.command, "ok": False,
        "error": f"{type(exc).__name__}: {exc}",
    }
  print(json.dumps(payload, indent=2, default=_json_default))
  return int(rc)


if __name__ == "__main__":
  sys.exit(main())
