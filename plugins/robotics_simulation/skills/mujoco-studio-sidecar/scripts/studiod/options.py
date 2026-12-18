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
"""Command-line options for `studiod.py`."""

import argparse
from collections.abc import Mapping, Sequence
import dataclasses
import math
import os

DEFAULT_IDLE_TIMEOUT_SEC = 28800.0
DEFAULT_MAX_SESSIONS = 6


@dataclasses.dataclass(frozen=True)
class DaemonOptions:
  """Command-line configuration for studiod."""

  workspace_dir: str = ''
  scene_file: str = ''
  http_port: int = 0
  control_port: int = 0
  session_id: str = ''
  session_file: str = ''
  runtime_dir: str = ''
  sidecar_notify_url: str = ''
  scaffold: bool = True
  compact_ui: bool = True
  open_browser: bool = False
  trust_workspace_plugins: bool = False
  plugins: tuple[str, ...] = ()
  headless_test_steps: int = 0
  idle_timeout_sec: float = DEFAULT_IDLE_TIMEOUT_SEC
  max_sessions: int = DEFAULT_MAX_SESSIONS


def _env_idle_timeout_sec(env: Mapping[str, str] | None = None) -> float:
  """Resolves default idle timeout seconds from environment or built-in default."""
  env_map = os.environ if env is None else env
  raw = str(env_map.get('MUJOCO_STUDIO_IDLE_TIMEOUT_SEC', '') or '').strip()
  if not raw:
    return DEFAULT_IDLE_TIMEOUT_SEC
  try:
    val = float(raw)
  except ValueError:
    return DEFAULT_IDLE_TIMEOUT_SEC
  if math.isfinite(val) and val >= 0.0:
    return val
  return DEFAULT_IDLE_TIMEOUT_SEC


def _env_max_sessions(env: Mapping[str, str] | None = None) -> int:
  """Resolves default max concurrent sessions from environment or default."""
  env_map = os.environ if env is None else env
  raw = str(env_map.get('MUJOCO_STUDIO_MAX_SESSIONS', '') or '').strip()
  if not raw:
    return DEFAULT_MAX_SESSIONS
  try:
    val = int(raw)
  except ValueError:
    return DEFAULT_MAX_SESSIONS
  return val if val >= 0 else DEFAULT_MAX_SESSIONS


def _add_bool_flag(
    arg_parser: argparse.ArgumentParser,
    name: str,
    default: bool,
    help_text: str,
    *,
    aliases: Sequence[str] = (),
) -> None:
  """Adds `--flag`, `--no-flag`, and `--noflag` boolean flag variants."""
  arg_parser.add_argument(
      f'--{name}',
      *(f'--{alias}' for alias in aliases),
      dest=name,
      action='store_true',
      default=default,
      help=help_text,
  )
  arg_parser.add_argument(
      f'--no-{name}',
      f'--no{name}',
      *(f'--no-{alias}' for alias in aliases),
      dest=name,
      action='store_false',
      help=argparse.SUPPRESS,
  )


def build_arg_parser() -> argparse.ArgumentParser:
  """Builds the CLI parser for `studiod.py`."""
  arg_parser = argparse.ArgumentParser(
      description='Agent-controlled MuJoCo Studio Web daemon.'
  )
  arg_parser.add_argument(
      '--workspace_dir',
      default='',
      help=(
          'Visible simulation directory containing optional scene.xml, '
          'sim_plugin.py, viewer_plugin.py, and messages.py. Defaults to '
          'CWD (or ~/mujoco_studio_default when invoked from ~).'
      ),
  )
  arg_parser.add_argument(
      '--scene_file',
      default='',
      help='Optional explicit XML/URDF/MJB scene file name (e.g. scene.xml).',
  )
  arg_parser.add_argument(
      '--http_port',
      type=int,
      default=0,
      help='Port for MuJoCo WebViewer HTTP/WebSocket server (0 = free port).',
  )
  arg_parser.add_argument(
      '--control_port',
      type=int,
      default=0,
      help='Loopback port for Studio control & context API (0 = free port).',
  )
  arg_parser.add_argument(
      '--session_id',
      default='',
      help=(
          'Per-conversation session identifier for running isolated Studio'
          ' instances concurrently. Defaults to MUJOCO_STUDIO_SESSION_ID or'
          ' ANTIGRAVITY_CONVERSATION_ID when set; pass "default" to force the'
          ' legacy shared per-user session slot.'
      ),
  )
  arg_parser.add_argument(
      '--session_file',
      default='',
      help='Optional explicit path for session.json IPC discovery.',
  )
  arg_parser.add_argument(
      '--runtime_dir',
      default='',
      help=(
          'Out-of-workspace directory for runtime status and context snapshot '
          'files. Defaults to PLUGIN_DATA, ANTIGRAVITY_EXECUTABLE_DATA_DIR, '
          'or the OS temp directory ($TMPDIR / /tmp).'
      ),
  )
  arg_parser.add_argument(
      '--sidecar_notify_url',
      default='',
      help='Optional sidecar /_studio/notify URL to notify on startup/updates.',
  )
  _add_bool_flag(
      arg_parser,
      'scaffold',
      True,
      'Whether to scaffold starter plugin files when the workspace'
      ' has no scene XML or plugin files yet.',
  )
  _add_bool_flag(
      arg_parser,
      'compact_ui',
      True,
      'Collapse Options and Inspector sidebars on startup for narrow AuxPanes.',
  )
  _add_bool_flag(
      arg_parser,
      'open_browser',
      False,
      'Whether WebViewer should open a standalone browser tab on startup.',
  )
  _add_bool_flag(
      arg_parser,
      'trust_workspace_plugins',
      False,
      'Load sim_plugin.py and viewer_plugin.py from --workspace_dir. Disabled'
      ' by default so startup stays model-only unless explicitly enabled for a'
      ' trusted workspace.',
      aliases=('trust-workspace-plugins',),
  )
  arg_parser.add_argument(
      '--plugins',
      action='append',
      default=[],
      help=(
          'Comma-separated or repeated paths to extra MuJoCo Studio plugin .py'
          ' files to compose alongside the workspace scene (does not enable'
          ' untrusted workspace sim_plugin.py / viewer_plugin.py).'
      ),
  )
  arg_parser.add_argument(
      '--headless_test_steps',
      type=int,
      default=0,
      help='If > 0, runs this many sync iterations and exits cleanly.',
  )
  arg_parser.add_argument(
      '--idle_timeout_sec',
      type=float,
      default=None,
      help=(
          'Auto-shutdown daemon after this many idle seconds with no active'
          ' browser viewers or control API calls (default: 28800, or'
          ' MUJOCO_STUDIO_IDLE_TIMEOUT_SEC; 0 disables).'
      ),
  )
  arg_parser.add_argument(
      '--max_sessions',
      type=int,
      default=None,
      help=(
          'Maximum concurrent per-conversation Studio sessions before evicting'
          ' the least-recently-used inactive session (default: 6, or'
          ' MUJOCO_STUDIO_MAX_SESSIONS; 0 disables).'
      ),
  )
  return arg_parser


def parse_daemon_options(
    argv: Sequence[str] | None = None,
    *,
    env: Mapping[str, str] | None = None,
) -> DaemonOptions:
  """Parses `DaemonOptions` from `argv`."""
  arg_parser = build_arg_parser()
  ns = arg_parser.parse_args(argv)
  if ns.scene_file.endswith('.py'):
    arg_parser.error(
        '--scene_file must be a model file (XML, URDF, or MJB). Build Python'
        ' scenes in sim_plugin.py by handling LoadModelEvent instead.'
    )
  if ns.idle_timeout_sec is None:
    idle_timeout_sec = _env_idle_timeout_sec(env)
  else:
    idle_timeout_sec = float(ns.idle_timeout_sec)
    if not math.isfinite(idle_timeout_sec) or idle_timeout_sec < 0.0:
      arg_parser.error('--idle_timeout_sec must be a finite number >= 0.')
  if ns.max_sessions is None:
    max_sessions = _env_max_sessions(env)
  else:
    max_sessions = int(ns.max_sessions)
    if max_sessions < 0:
      arg_parser.error('--max_sessions must be >= 0.')
  plugin_paths: list[str] = []
  for raw_group in ns.plugins or ():
    for item in str(raw_group).split(','):
      cleaned = item.strip()
      if cleaned and cleaned not in plugin_paths:
        plugin_paths.append(cleaned)
  return DaemonOptions(
      workspace_dir=ns.workspace_dir,
      scene_file=ns.scene_file,
      http_port=ns.http_port,
      control_port=ns.control_port,
      session_id=ns.session_id,
      session_file=ns.session_file,
      runtime_dir=ns.runtime_dir,
      sidecar_notify_url=ns.sidecar_notify_url,
      scaffold=bool(ns.scaffold),
      compact_ui=bool(ns.compact_ui),
      open_browser=bool(ns.open_browser),
      trust_workspace_plugins=bool(ns.trust_workspace_plugins),
      plugins=tuple(plugin_paths),
      headless_test_steps=int(ns.headless_test_steps),
      idle_timeout_sec=idle_timeout_sec,
      max_sessions=max_sessions,
  )
