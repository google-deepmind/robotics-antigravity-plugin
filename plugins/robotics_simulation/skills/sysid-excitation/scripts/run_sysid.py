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
"""CLI for multi-robot SysID excitation planning, probing, and recording.

Dry-run by default: probes live controller metadata, prints stage plan and peak
% limits, and sends zero motion. Pass --execute for live or simulated motion.
"""

from __future__ import annotations

import argparse
from collections.abc import Sequence
import glob
import json
import os
from pathlib import Path
import subprocess
import sys
from typing import Any

# Allow running directly on robot hosts via `python3 path/to/run_sysid.py`.
_SCRIPT_DIR = str(Path(os.path.abspath(__file__)).parent)
if _SCRIPT_DIR not in sys.path:
  sys.path.insert(0, _SCRIPT_DIR)

from drivers import SimDriver, create_driver, render_excitation_preview  # pylint: disable=g-import-not-at-top
from excitation import build_excitation_plan, validate_plan  # pylint: disable=g-import-not-at-top
from safety_recorder import execute_plan  # pylint: disable=g-import-not-at-top
from specs import BUILTIN_BUILDERS, get_builtin_spec, spec_from_mjcf  # pylint: disable=g-import-not-at-top


def build_parser() -> argparse.ArgumentParser:
  """Constructs the plain argparse CLI."""
  p = argparse.ArgumentParser(
      prog="run_sysid.py",
      description=(
          "Safe multi-robot SysID excitation generator and telemetry recorder. "
          "Dry-run by default (zero motion); pass --execute to move the robot."
      ),
  )
  p.add_argument(
      "--robot",
      required=True,
      help=(
          f"Robot platform ({', '.join(sorted(BUILTIN_BUILDERS))}) or custom "
          "name when paired with --mjcf."
      ),
  )
  p.add_argument(
      "--arm",
      default="all",
      choices=("all", "left", "right", "arm"),
      help="Arm selection ('left' or 'right' required for trossen_wxai).",
  )
  p.add_argument(
      "--execute",
      action="store_true",
      help=(
          "Enable motion and telemetry recording (omitted = zero-motion"
          " dry-run)."
      ),
  )
  p.add_argument(
      "--use_sim",
      action="store_true",
      help="Run against coupled MuJoCo SimDriver instead of live hardware.",
  )
  p.add_argument(
      "--speed_scale",
      type=float,
      default=1.0,
      help="Speed scale multiplier in [0.05, 2.0] (default: 1.0).",
  )
  p.add_argument(
      "--acc_cap",
      type=float,
      default=None,
      help=(
          "Optional global joint acceleration cap override in rad/s^2 "
          "(default: use each robot's per-joint ddq_max)."
      ),
  )
  p.add_argument(
      "--output_dir",
      type=Path,
      default=Path("sysid_out"),
      help="Output directory for <arm>_telemetry.npz and segments.json.",
  )
  p.add_argument(
      "--mjcf",
      default=None,
      help="Optional MJCF XML path (for --use_sim override or custom robots).",
  )
  p.add_argument(
      "--auto_fold",
      action="store_true",
      help="Fold arm to folded_q before idle (recommended on trossen_wxai).",
  )
  p.add_argument(
      "--include_feedback_only",
      "--include_plain",
      dest="include_feedback_only",
      action="store_true",
      default=None,
      help="Include gentle feed-forward-off 'feedback_only' multi-sine stage.",
  )
  p.add_argument(
      "--effort_mode",
      choices=("motor", "external"),
      default="motor",
      help="Primary effort channel on trossen_wxai (motor or external).",
  )
  p.add_argument(
      "--left_ip",
      default=None,
      help="Override left-arm IP address (fr3_duo / trossen_wxai).",
  )
  p.add_argument(
      "--right_ip",
      default=None,
      help="Override right-arm IP address (fr3_duo / trossen_wxai).",
  )
  p.add_argument(
      "--left_channel",
      default="can_left",
      help="Left CAN channel for yam/yam_pro (default: can_left).",
  )
  p.add_argument(
      "--right_channel",
      default="can_right",
      help="Right CAN channel for yam/yam_pro (default: can_right).",
  )
  p.add_argument(
      "--arm_type",
      default=None,
      help="Optional i2rt ArmType override for yam/yam_pro (e.g. yam_pro).",
  )
  p.add_argument(
      "--gripper_type",
      default=None,
      help=(
          "Optional i2rt GripperType override for yam/yam_pro "
          "(default: linear_4310)."
      ),
  )
  p.add_argument(
      "--skip_probe",
      action="store_true",
      help="Skip live hardware probe during offline dry-run planning.",
  )
  p.add_argument(
      "--snapshot_cameras",
      default=None,
      help=(
          "Optional directory to capture Step 1 workspace camera JPEGs (auto-"
          "detects RealSense index4 / UVC index0 RGB nodes via OpenCV) and run"
          " a competing-process check in the same zero-motion preflight call."
      ),
  )
  p.add_argument(
      "--preview_image",
      default=None,
      help=(
          "Optional PNG path to render a MuJoCo simulation contact sheet of "
          "planned key/extreme poses (zero hardware motion; works with "
          "--skip_probe for offline preview before operator confirmation)."
      ),
  )
  return p


def _check_competing_processes() -> list[str]:
  """Returns warnings for any running robot-control processes on this host."""
  keywords = ("robot_server", "trossen_arm", "franka", "i2rt", "ros2")
  my_pid = str(os.getpid())
  hits: list[str] = []
  try:
    out = subprocess.run(
        ["ps", "-eo", "pid,args"],
        capture_output=True,
        text=True,
        timeout=2.0,
        check=False,
    ).stdout
  except OSError:
    return hits
  for line in out.splitlines()[1:]:
    parts = line.strip().split(None, 1)
    if len(parts) < 2 or parts[0] == my_pid:
      continue
    cmd = parts[1]
    if "run_sysid.py" in cmd:
      continue
    if any(kw in cmd for kw in keywords):
      hits.append(f"pid={parts[0]}: {cmd[:120]}")
  return hits


def _snapshot_cameras(out_dir: str) -> list[str]:
  """Captures RGB snapshots from local V4L2/UVC cameras if OpenCV is installed."""
  try:
    import cv2  # pylint: disable=g-import-not-at-top
  except ImportError:
    print(
        "NOTE: cv2 not installed in this Python; skipping camera snapshots.",
        file=sys.stderr,
    )
    return []

  out_path = Path(out_dir)
  out_path.mkdir(parents=True, exist_ok=True)
  candidates = sorted(glob.glob("/dev/v4l/by-id/*index4")) + sorted(
      glob.glob("/dev/v4l/by-id/*index0")
  )
  if not candidates:
    candidates = sorted(glob.glob("/dev/video*"))

  seen_real: set[str] = set()
  saved: list[str] = []
  for dev in candidates:
    real = os.path.realpath(dev)
    if real in seen_real:
      continue
    seen_real.add(real)
    cap = cv2.VideoCapture(real, getattr(cv2, "CAP_V4L2", 0))
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
    ok, frame = False, None
    for _ in range(5):
      ok, frame = cap.read()
    cap.release()
    if ok and frame is not None and getattr(frame, "ndim", 0) == 3:
      jpg = out_path / f"{os.path.basename(real)}.jpg"
      cv2.imwrite(str(jpg), frame)
      saved.append(str(jpg))
  return saved


def _resolve_spec(args: argparse.Namespace) -> Any:
  key = args.robot.strip().lower()
  if key in BUILTIN_BUILDERS:
    return get_builtin_spec(key)
  if args.mjcf:
    return spec_from_mjcf(args.mjcf, name=key)
  raise ValueError(
      f"Unknown robot {args.robot!r}. Use one of {sorted(BUILTIN_BUILDERS)} "
      "or pass --mjcf <path.xml>."
  )


def main(argv: Sequence[str] | None = None) -> int:
  parser = build_parser()
  args = parser.parse_args(argv)
  # Configure headless GL backend BEFORE any lazy `import mujoco` inside
  # _resolve_spec() or create_driver(). Only set `egl` on Linux (macOS and
  # Windows reject MUJOCO_GL=egl at import time).
  if (
      args.preview_image
      and sys.platform.startswith("linux")
      and not os.environ.get("DISPLAY")
  ):
    os.environ.setdefault("MUJOCO_GL", "egl")
  spec = _resolve_spec(args)

  plan = build_excitation_plan(
      spec,
      arm_arg=args.arm,
      speed_scale=args.speed_scale,
      acc_cap=args.acc_cap,
      include_feedback_only=args.include_feedback_only,
  )
  val_errors = validate_plan(spec, plan)
  if val_errors:
    print("PLAN VALIDATION FAILED:", file=sys.stderr)
    for err in val_errors:
      print(f"  - {err}", file=sys.stderr)
    return 2

  arm_ips: dict[str, str] | None = None
  if args.left_ip or args.right_ip:
    arm_ips = {}
    if args.left_ip:
      arm_ips["left"] = args.left_ip
    if args.right_ip:
      arm_ips["right"] = args.right_ip
  channels = {"left": args.left_channel, "right": args.right_channel}

  driver = None
  probe_meta: dict[str, Any] = {}
  try:
    if args.snapshot_cameras or (args.execute and not args.use_sim):
      competing = _check_competing_processes()
      if competing:
        print("=== Competing Process Warnings ===", file=sys.stderr)
        for hit in competing:
          print(f"  WARN: {hit}", file=sys.stderr)
    if args.snapshot_cameras:
      cam_files = _snapshot_cameras(args.snapshot_cameras)
      print(f"=== Preflight Camera Snapshots ({len(cam_files)}) ===")
      for f in cam_files:
        print(f"  {f}")

    if args.use_sim or not args.skip_probe or args.execute:
      driver = create_driver(
          spec,
          use_sim=args.use_sim,
          mjcf_path=args.mjcf,
          arm_ips=arm_ips,
          channels=channels,
          active_arms=tuple(plan.trajectories.keys()),
          arm_type=args.arm_type,
          gripper_type=args.gripper_type,
          effort_mode=args.effort_mode,
      )
      probe_meta = driver.probe()

    print("=== Live Probe Metadata ===")
    print(json.dumps(probe_meta, indent=2, sort_keys=True))
    print("\n=== Excitation Stage Plan ===")
    for line in plan.summary_lines(spec):
      print(line)

    if args.preview_image:
      preview_path = render_excitation_preview(
          spec, plan, args.preview_image, mjcf_path=args.mjcf
      )
      print("\n=== Excitation Preview Image ===")
      print(f"  {preview_path}")

    if not args.execute:
      print(
          "\nDRY-RUN COMPLETE: zero motion sent. Re-run with --execute to run."
      )
      return 0

    result = execute_plan(
        spec,
        driver,
        plan,
        output_dir=args.output_dir,
        use_sim=args.use_sim,
        auto_fold=args.auto_fold,
        probe_metadata=probe_meta,
    )
    print(f"\n=== Recording Complete (aborted={result.aborted}) ===")
    if result.abort_reason:
      print(f"Abort reason: {result.abort_reason}")
    for arm_name, npz_path in result.npz_paths.items():
      print(
          f"  {arm_name}: {npz_path} ({result.samples_per_arm[arm_name]}"
          " samples)"
      )
    if result.segments_path:
      print(f"  segments: {result.segments_path}")
    if isinstance(driver, SimDriver):
      m = driver.metrics()
      print(
          f"  sim: steps={m.steps} contacts={m.contact_count} "
          f"reflexes={m.reflex_count} "
          f"clearances(arm2arm={m.min_arm_to_arm_m:.3f}m, "
          f"forearm2scene={m.min_forearm_to_scene_m:.3f}m, "
          f"self={m.min_self_m:.3f}m)"
      )
    return 1 if result.aborted else 0
  finally:
    if driver is not None:
      driver.close()


if __name__ == "__main__":
  raise SystemExit(main())
