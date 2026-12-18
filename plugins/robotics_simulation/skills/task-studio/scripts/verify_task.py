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
"""Headless verification, IK resolution, and thumbnail renderer for Task Studio.

Runs gravity-settle stability checks at `t = 0` and in the goal state, verifies
100% goal-predicate satisfaction, solves collision-free damped-least-squares IK
for keyframe `arm_targets`, and optionally renders cross-platform 2x2 keyframe
thumbnails using `mujoco.mjrf` inside an isolated subprocess.
"""

from __future__ import annotations

import argparse
from collections.abc import Sequence
import json
import os
import pathlib
import subprocess
import sys
import tempfile
from typing import Any

# Allow standalone invocation without requiring a dotted package import path.
_SCRIPTS_DIR = os.path.dirname(os.path.abspath(__file__))
if _SCRIPTS_DIR not in sys.path:
  sys.path.insert(0, _SCRIPTS_DIR)

import mujoco  # pylint: disable=g-import-not-at-top
import task_core  # pylint: disable=g-import-not-at-top


def build_arg_parser() -> argparse.ArgumentParser:
  """Builds the CLI argument parser for `verify_task.py`."""
  parser = argparse.ArgumentParser(
      description=(
          'Verify MuJoCo task stability, goal predicates, collision-free'
          ' keyframe IK, and optional 2x2 keyframe thumbnails.'
      )
  )
  parser.add_argument(
      '--scene_xml',
      required=True,
      help='Path to the MuJoCo MJCF model XML file.',
  )
  parser.add_argument(
      '--task_spec',
      required=True,
      help='Path to task_spec.json or task_export_variants.json.',
  )
  parser.add_argument(
      '--variant_id',
      default='',
      help='Optional variant_id when task_spec contains multiple variants.',
  )
  parser.add_argument(
      '--write_resolved_json',
      default='',
      help=(
          'Optional path to write the spec back with resolved keyframe IK'
          ' solutions and rendered thumbnails (may equal --task_spec).'
      ),
  )
  parser.add_argument(
      '--settle_steps',
      type=int,
      default=200,
      help='Physics steps for initial and goal gravity-settle checks.',
  )
  parser.add_argument(
      '--max_drift_m',
      type=float,
      default=0.015,
      help='Maximum allowed free-body drift in meters during settle checks.',
  )
  parser.add_argument(
      '--resolve_ik',
      action=argparse.BooleanOptionalAction,
      default=True,
      help='Resolve keyframe arm_targets via collision-free DLS IK.',
  )
  parser.add_argument(
      '--force_ik',
      action=argparse.BooleanOptionalAction,
      default=False,
      help='Re-solve keyframe arm_targets even if arms.q is already populated.',
  )
  parser.add_argument(
      '--render_thumbnails',
      action=argparse.BooleanOptionalAction,
      default=True,
      help='Render 2x2 mjrf keyframe thumbnails when writing resolved JSON.',
  )
  parser.add_argument(
      '--thumb_sub_w',
      type=int,
      default=160,
      help='Width in pixels of each quadrant in the 2x2 thumbnail grid.',
  )
  parser.add_argument(
      '--thumb_sub_h',
      type=int,
      default=120,
      help='Height in pixels of each quadrant in the 2x2 thumbnail grid.',
  )
  parser.add_argument(
      '--json',
      action=argparse.BooleanOptionalAction,
      default=False,
      help=(
          'Print the verification report as JSON instead of human-readable'
          ' text.'
      ),
  )
  # Internal worker mode used to isolate Filament driver initialization.
  parser.add_argument(
      '--_render_worker',
      dest='render_worker',
      action='store_true',
      help=argparse.SUPPRESS,
  )
  parser.add_argument(
      '--_graphics_api',
      dest='graphics_api',
      default='default',
      help=argparse.SUPPRESS,
  )
  parser.add_argument(
      '--_software_rendering',
      dest='software_rendering',
      action='store_true',
      help=argparse.SUPPRESS,
  )
  parser.add_argument(
      '--_thumb_output',
      dest='thumb_output',
      default='',
      help=argparse.SUPPRESS,
  )
  return parser


def _write_back_keyframes(
    raw_spec: dict[str, Any],
    keyframes: list[dict[str, Any]],
    variant_id: str,
    out_path: pathlib.Path,
) -> None:
  """Merges updated keyframes into `raw_spec` and writes JSON to `out_path`."""
  variants = raw_spec.get('variants')
  if isinstance(variants, list) and variants:
    target_idx = 0
    if variant_id:
      for idx, item in enumerate(variants):
        if (
            isinstance(item, dict)
            and str(item.get('variant_id') or '') == variant_id
        ):
          target_idx = idx
          break
    if isinstance(variants[target_idx], dict):
      variants[target_idx]['keyframes'] = keyframes
  else:
    raw_spec['keyframes'] = keyframes
  out_path.parent.mkdir(parents=True, exist_ok=True)
  out_path.write_text(json.dumps(raw_spec, indent=2) + '\n', encoding='utf-8')


def _run_render_worker(args: argparse.Namespace) -> int:
  """Isolated subprocess entry point for `mjrf` keyframe thumbnail rendering."""
  model = mujoco.MjModel.from_xml_path(os.path.abspath(args.scene_xml))
  spec = task_core.load_task_spec(args.task_spec, variant_id=args.variant_id)
  thumbs = task_core.render_keyframe_thumbnails_mjrf(
      model,
      spec['keyframes'],
      sub_w=max(32, int(args.thumb_sub_w)),
      sub_h=max(32, int(args.thumb_sub_h)),
      graphics_api=str(args.graphics_api),
      software_rendering=bool(args.software_rendering),
  )
  with open(args.thumb_output, 'w', encoding='utf-8') as f:
    json.dump(thumbs, f)
  return 0


def _self_command_prefix() -> list[str]:
  """Returns the command prefix to re-invoke this script in a subprocess."""
  argv0 = sys.argv[0] if sys.argv else ''
  if (
      argv0
      and not argv0.endswith('.py')
      and os.path.isfile(argv0)
      and os.access(argv0, os.X_OK)
  ):
    return [os.path.abspath(argv0)]
  return [sys.executable, os.path.abspath(__file__)]


def render_thumbnails_isolated(
    scene_xml: str,
    spec_path: str,
    *,
    variant_id: str = '',
    sub_w: int = 160,
    sub_h: int = 120,
    timeout_sec: float = 60.0,
) -> tuple[list[dict[str, Any]], str]:
  """Renders 2x2 thumbnails in a subprocess; raises `RuntimeError` if unavailable."""
  attempts = (
      ('default', False),
      ('opengl', False),
      ('opengl', True),
      ('vulkan', True),
  )
  last_err = ''
  with tempfile.TemporaryDirectory(prefix='task_studio_thumbs_') as tmp_dir:
    thumb_out = os.path.join(tmp_dir, 'thumbs.json')
    for api_name, use_sw in attempts:
      cmd = [
          *_self_command_prefix(),
          '--scene_xml',
          os.path.abspath(scene_xml),
          '--task_spec',
          os.path.abspath(spec_path),
          '--thumb_sub_w',
          str(sub_w),
          '--thumb_sub_h',
          str(sub_h),
          '--_render_worker',
          '--_graphics_api',
          api_name,
          '--_thumb_output',
          thumb_out,
      ]
      if variant_id:
        cmd.extend(['--variant_id', variant_id])
      if use_sw:
        cmd.append('--_software_rendering')
      try:
        proc = subprocess.run(
            cmd,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            timeout=timeout_sec,
            check=False,
        )
      except (OSError, subprocess.TimeoutExpired) as exc:
        last_err = str(exc)
        continue
      if proc.returncode == 0 and os.path.isfile(thumb_out):
        try:
          with open(thumb_out, 'r', encoding='utf-8') as f:
            thumbs = json.load(f)
          if isinstance(thumbs, list):
            mode = f'{api_name}+software' if use_sw else api_name
            return thumbs, mode
        except (OSError, ValueError) as exc:
          last_err = str(exc)
      else:
        snippet = (proc.stderr or proc.stdout or '').strip().splitlines()
        last_err = snippet[-1] if snippet else f'exit code {proc.returncode}'
  raise RuntimeError(f'offscreen backend unavailable: {last_err}')


def main(argv: Sequence[str] | None = None) -> int:
  """Runs headless task verification and returns a POSIX exit code."""
  args = build_arg_parser().parse_args(argv)
  if args.render_worker:
    return _run_render_worker(args)

  scene_path = pathlib.Path(args.scene_xml).expanduser().resolve()
  spec_path = pathlib.Path(args.task_spec).expanduser().resolve()
  if not scene_path.is_file():
    print(f'[verify_task] Scene XML not found: {scene_path}', file=sys.stderr)
    return 1
  if not spec_path.is_file():
    print(f'[verify_task] Task spec not found: {spec_path}', file=sys.stderr)
    return 1

  model = mujoco.MjModel.from_xml_path(str(scene_path))
  with spec_path.open('r', encoding='utf-8') as f:
    raw_spec = json.load(f)
  if not isinstance(raw_spec, dict):
    print(
        f'[verify_task] Task spec must be a JSON object: {spec_path}',
        file=sys.stderr,
    )
    return 1
  spec = task_core.normalize_task_spec(raw_spec, variant_id=args.variant_id)

  ik_results: list[dict[str, Any]] = []
  if args.resolve_ik and spec['keyframes']:
    ik_results = task_core.resolve_keyframe_ik(
        model, spec, force=bool(args.force_ik)
    )

  report = task_core.verify_scene_and_goal(
      model,
      spec,
      settle_steps=max(0, int(args.settle_steps)),
      max_drift_m=float(args.max_drift_m),
  )
  report['task'] = spec['task']
  report['variant_id'] = spec['variant_id']
  report['keyframes'] = ik_results

  infeasible = [kf['id'] for kf in ik_results if not kf['feasible']]
  if infeasible:
    report['ok'] = False
    report['errors'].append(f'Infeasible IK keyframes: {infeasible}')

  out_path_str = str(args.write_resolved_json or '').strip()
  thumb_note = 'not requested'
  if out_path_str:
    out_path = pathlib.Path(out_path_str).expanduser().resolve()
    # Persist resolved keyframes first so the subprocess reads solved arm poses.
    _write_back_keyframes(
        raw_spec, spec['keyframes'], spec['variant_id'], out_path
    )

    if args.render_thumbnails and spec['keyframes']:
      try:
        thumbs, mode = render_thumbnails_isolated(
            str(scene_path),
            str(out_path),
            variant_id=spec['variant_id'],
            sub_w=int(args.thumb_sub_w),
            sub_h=int(args.thumb_sub_h),
        )
      except RuntimeError as exc:
        thumb_note = f'skipped thumbnails ({exc})'
      else:
        thumb_note = f'rendered {len(thumbs)} thumbnails ({mode})'
        if len(thumbs) == len(spec['keyframes']):
          for kf, thumb in zip(spec['keyframes'], thumbs):
            if isinstance(kf, dict):
              kf['thumbnail'] = thumb
          _write_back_keyframes(
              raw_spec, spec['keyframes'], spec['variant_id'], out_path
          )
    report['resolved_json'] = str(out_path)
  report['thumbnails'] = thumb_note

  if args.json:
    print(json.dumps(report, indent=2))
  else:
    status = 'PASS' if report['ok'] else 'FAIL'
    print(
        f"[verify_task] {status} | task={report['task']}"
        f" | init_drift={report['init_max_drift_m']:.4f} m"
        f" | goal_drift={report['goal_max_drift_m']:.4f} m"
        f" | goal_predicates={report['goal_predicates_passed']}/"
        f"{report['goal_predicates_total']}"
        f' | keyframes={len(ik_results)} | thumbnails={thumb_note}'
    )
    for err in report['errors']:
      print(f'  ERROR: {err}', file=sys.stderr)

  return 0 if report['ok'] else 1


if __name__ == '__main__':
  raise SystemExit(main())
