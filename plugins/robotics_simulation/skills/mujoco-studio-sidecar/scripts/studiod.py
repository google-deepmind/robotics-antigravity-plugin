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
"""MuJoCo Studio Web daemon for agent-driven live simulation.

Launches `mujoco.studio.launch_web` with hot-reload on the simulation scene
(and opt-in workspace plugins `sim_plugin.py` / `viewer_plugin.py` when
`--trust_workspace_plugins` is passed), Studio's built-in step control and
history plugins, and the daemon helpers in `studiod/plugins.py`.

Usage:
  - In a monorepo workspace: run target
  `...prod/plugins/robotics_simulation:studiod`
  - Standalone Python: `python3 studiod.py --workspace_dir=<dir>` (see `--help`)

This script shares its name with the `studiod/` package next to it. That is
fine because the script is only ever executed (as `__main__`), never imported:
inside it, `from studiod import ...` resolves to the package, which Python
prefers over a same-named module. When a plugin archive bundler strips empty
`__init__.py` files, the startup bootstrap registers `studiod/` in
`sys.modules` explicitly so `studiod.py` never shadows `studiod/`.
"""

from collections.abc import Callable, Sequence
import contextlib
import importlib.util
import logging
import os
import pathlib
import secrets
import sys
import threading
import time
import traceback
import types
from typing import Any

# Hermetic Python launchers do not add the script's directory to `sys.path`,
# and `mujoco-studio-sidecar` contains hyphens so `studiod/` cannot be
# imported by a workspace-rooted dotted path.
_SCRIPTS_DIR = os.path.dirname(os.path.abspath(__file__))
if _SCRIPTS_DIR not in sys.path:
  sys.path.insert(0, _SCRIPTS_DIR)

# Marketplace zip bundlers may strip empty `__init__.py` files, which would demote
# `studiod/` to a namespace package shadowed by `studiod.py` itself.
_STUDIOD_PKG_DIR = os.path.join(_SCRIPTS_DIR, 'studiod')
if (
    'studiod' not in sys.modules
    and os.path.isdir(_STUDIOD_PKG_DIR)
    and not os.path.isfile(os.path.join(_STUDIOD_PKG_DIR, '__init__.py'))
):
  _studiod_pkg = types.ModuleType('studiod')
  _studiod_pkg.__path__ = [_STUDIOD_PKG_DIR]
  _studiod_pkg.__package__ = 'studiod'
  sys.modules['studiod'] = _studiod_pkg

from studiod import discovery  # pylint: disable=g-import-not-at-top
from studiod import options  # pylint: disable=g-import-not-at-top
from studiod import scaffold  # pylint: disable=g-import-not-at-top

if __name__ == '__main__' and any(
    arg in ('-h', '--help') for arg in sys.argv[1:]
):
  options.parse_daemon_options()

try:
  from mujoco.studio import app as studio_app  # pylint: disable=g-import-not-at-top
  from mujoco.studio import launch_web  # pylint: disable=g-import-not-at-top
  from mujoco.studio import plugin  # pylint: disable=g-import-not-at-top
  from mujoco.studio import sim_history  # pylint: disable=g-import-not-at-top
  from mujoco.studio import step_control  # pylint: disable=g-import-not-at-top
  from mujoco.studio import viewer_handle  # pylint: disable=g-import-not-at-top
  from mujoco.studio import viewer_protocol  # pylint: disable=g-import-not-at-top
except ModuleNotFoundError as exc:
  if exc.name == 'mujoco' or (exc.name or '').startswith('mujoco.'):
    try:
      has_legacy_exp_studio = (
          importlib.util.find_spec('mujoco.experimental.studio') is not None
      )
    except (ModuleNotFoundError, ValueError):
      has_legacy_exp_studio = False
    if has_legacy_exp_studio:
      raise SystemExit(
          f'[studiod] Missing `mujoco.studio` ({exc}); found legacy '
          '`mujoco.experimental.studio` (3.x). Do NOT alias or bridge it via '
          '`.pth` or `sitecustomize` startup imports (which can trigger '
          'recursive `glfw` subprocess spawning on startup). Install '
          'MuJoCo 4.0.1+ into a clean environment:\n'
          '  pip install --upgrade "mujoco>=4.0.1"'
      ) from exc
    raise SystemExit(
        f'[studiod] Missing `mujoco.studio` ({exc}). Install MuJoCo 4.0.1+ '
        'into this Python environment:\n'
        '  pip install --upgrade "mujoco>=4.0.1"'
    ) from exc
  raise

from studiod import control  # pylint: disable=g-import-not-at-top
from studiod import plugins as daemon_plugins  # pylint: disable=g-import-not-at-top
from studiod import state  # pylint: disable=g-import-not-at-top

logger = logging.getLogger(__name__)

_SIDECAR_NOTIFY_TIMEOUT_SEC = 1.5
# Wait longer than one notification POST can take so any in-flight request
# finishes or times out before `session_stopped` is sent.
_SIDECAR_NOTIFIER_CLOSE_TIMEOUT_SEC = _SIDECAR_NOTIFY_TIMEOUT_SEC + 0.5


class _SidecarNotifier:
  """Sends best-effort sidecar notifications off the simulation thread.

  Coalesces repeated notifications of the same event type (latest wins) so a
  slow or unreachable sidecar neither blocks physics stepping nor builds up an
  unbounded backlog.
  """

  def __init__(
      self,
      send_fn: Callable[[str, dict[str, Any] | None], bool],
  ) -> None:
    self._send_fn = send_fn
    self._cond = threading.Condition()
    self._pending: dict[str, dict[str, Any] | None] = {}
    self._stopped = False
    self._thread = threading.Thread(
        target=self._run, name='studiod-sidecar-notify', daemon=True
    )
    self._thread.start()

  def enqueue(
      self, event_type: str, extra: dict[str, Any] | None = None
  ) -> None:
    """Queues the latest notification payload for `event_type`."""
    with self._cond:
      if self._stopped:
        return
      self._pending[event_type] = extra
      self._cond.notify()

  def close(self, timeout: float = _SIDECAR_NOTIFIER_CLOSE_TIMEOUT_SEC) -> None:
    """Stops the background worker and drops unsent notifications."""
    with self._cond:
      self._stopped = True
      self._pending.clear()
      self._cond.notify_all()
    self._thread.join(timeout=timeout)

  def _run(self) -> None:
    """Drains coalesced notifications on the background thread."""
    while True:
      with self._cond:
        while not self._pending and not self._stopped:
          self._cond.wait()
        if self._stopped:
          return
        event_type = next(iter(self._pending))
        extra = self._pending.pop(event_type)
      try:
        self._send_fn(event_type, extra)
      except Exception:  # pylint: disable=broad-exception-caught
        logger.debug('Background sidecar notification failed', exc_info=True)


def _load_workspace_plugins(
    workspace_dir: pathlib.Path,
    daemon_state: state.DaemonState,
    *,
    trust_workspace_plugins: bool = False,
) -> list[plugin.Plugin]:
  """Loads workspace plugins only when `trust_workspace_plugins` is True."""
  candidates = [
      (comp, workspace_dir / f'{comp}.py')
      for comp in ('sim_plugin', 'viewer_plugin')
      if (workspace_dir / f'{comp}.py').is_file()
  ]
  if not candidates:
    return []
  if not trust_workspace_plugins:
    names = ', '.join(path.name for _, path in candidates)
    logger.warning(
        'Skipping workspace plugin(s) %s in %s because'
        ' --trust_workspace_plugins is not set.',
        names,
        workspace_dir,
    )
    print(
        f'[studiod] Skipping workspace plugin(s) {names} in'
        f' {workspace_dir}; pass --trust_workspace_plugins to load'
        ' plugins for a trusted workspace.',
        flush=True,
    )
    return []
  workspace_str = os.path.abspath(os.fspath(workspace_dir))
  if workspace_str not in sys.path:
    sys.path.append(workspace_str)
  loaded: list[plugin.Plugin] = []
  for comp, py_path in candidates:
    try:
      loaded.extend(plugin.load_plugins([py_path]))
      daemon_state.record_status(comp, ok=True, error=None)
    except Exception:  # pylint: disable=broad-exception-caught
      tb = traceback.format_exc()
      err = (
          f'Failed to load {py_path.name} at startup (restart studiod after'
          ' fixing; hot reload cannot register a plugin that failed to load'
          f' at startup):\n{tb}'
      )
      logger.error('%s', err)
      daemon_state.record_status(
          comp, ok=False, error=err, startup_failed=True
      )
  return loaded


def _resolve_explicit_plugin_paths(
    plugin_paths: Sequence[str],
) -> list[pathlib.Path]:
  """Resolves and validates explicit `--plugins` file paths."""
  resolved_paths = [
      pathlib.Path(raw_path).expanduser().resolve() for raw_path in plugin_paths
  ]
  for py_path in resolved_paths:
    if not py_path.is_file():
      raise FileNotFoundError(f'--plugins path does not exist: {py_path}')
  return resolved_paths


def _load_explicit_plugins(
    plugin_paths: Sequence[str],
    daemon_state: state.DaemonState,
) -> list[plugin.Plugin]:
  """Loads explicitly passed `--plugins` files without enabling workspace ones."""
  resolved_paths = _resolve_explicit_plugin_paths(plugin_paths)
  loaded: list[plugin.Plugin] = []
  for py_path in resolved_paths:
    try:
      loaded.extend(plugin.load_plugins([py_path]))
    except Exception:  # pylint: disable=broad-exception-caught
      tb = traceback.format_exc()
      logger.error('Failed to load explicit plugin %s:\n%s', py_path, tb)
      print(
          f'[studiod] Failed to load plugin {py_path}:\n{tb}',
          flush=True,
      )
      daemon_state.record_status('sim_plugin', ok=False, error=tb)
  return loaded


def main(argv: Sequence[str] | None = None) -> None:
  """Runs the studiod WebViewer + control server loop."""
  opts = options.parse_daemon_options(argv)
  # Validate explicit --plugins paths before touching workspace files,
  # shutting down a running daemon, or binding background resources.
  _resolve_explicit_plugin_paths(opts.plugins)
  workspace_dir = discovery.resolve_workspace_dir(opts.workspace_dir)
  if opts.scaffold:
    created = scaffold.scaffold_workspace(workspace_dir, opts.scene_file)
    if created:
      print(f'[studiod] Scaffolded {created} in {workspace_dir}', flush=True)

  session_id = (
      discovery.sanitize_session_id(opts.session_id)
      if opts.session_file
      else discovery.resolve_session_id(opts.session_id)
  )
  session_paths = discovery.default_session_paths(
      opts.session_file, session_id=session_id
  )
  discovery.shutdown_previous_daemon_if_running(
      session_paths, session_id=session_id
  )

  instance_id = secrets.token_hex(16)
  control_token = secrets.token_hex(32)
  shutdown_event = threading.Event()
  control_port_holder: list[int] = [0]

  def _notify_sidecar(
      event_type: str, extra: dict[str, Any] | None = None
  ) -> bool:
    notify_url, notify_token = discovery.discover_sidecar_notify_target(
        opts.sidecar_notify_url, isolated_session=bool(opts.session_file)
    )
    if not notify_url:
      return False
    payload: dict[str, Any] = {
        'event': event_type,
        'session_id': session_id,
        'instance_id': instance_id,
        'pid': os.getpid(),
        'http_port': daemon_state.wait_for_viewer_http_port(timeout=0.05),
        'control_port': control_port_holder[0],
        'workspace_dir': str(daemon_state.workspace_dir),
        'workspace_name': daemon_state.workspace_dir.name,
        'runtime_dir': str(daemon_state.runtime_dir),
        'status_file': str(daemon_state.status_file),
        'snapshot_file': str(daemon_state.snapshot_file),
        'scene_source': daemon_state.scene_source_name(),
        'max_sessions': opts.max_sessions,
    }
    if extra:
      payload.update(extra)
    # Never transmit control_token over notify POSTs; callers read it from the
    # 0o600 session file on disk.
    payload.pop('control_token', None)
    headers = {'X-Studio-Notify-Token': notify_token} if notify_token else None
    return discovery.post_json(
        notify_url,
        payload,
        timeout=_SIDECAR_NOTIFY_TIMEOUT_SEC,
        headers=headers,
    )

  notifier = _SidecarNotifier(_notify_sidecar)

  runtime_dir = state.default_runtime_dir(
      workspace_dir, opts.runtime_dir, session_id=session_id
  )
  daemon_state = state.DaemonState(
      workspace_dir=workspace_dir,
      scene_file=opts.scene_file,
      runtime_dir=runtime_dir,
      on_status_changed=lambda status: notifier.enqueue(
          'status_changed', {'ok': status.get('ok', True)}
      ),
      session_id=session_id,
      instance_id=instance_id,
      idle_timeout_sec=opts.idle_timeout_sec,
  )

  unsubscribe_hot_reload = state.subscribe_hot_reload_status(
      state.make_hot_reload_status_listener(daemon_state)
  )

  daemon_sim_plugin = daemon_plugins.DaemonSimPlugin(daemon_state)
  daemon_viewer_plugin = daemon_plugins.DaemonViewerPlugin(
      daemon_state, compact_ui=opts.compact_ui
  )

  server, actual_control_port = control.start_control_server(
      daemon_state,
      daemon_sim_plugin,
      daemon_viewer_plugin.send_to_sim,
      control_token=control_token,
      control_port=opts.control_port,
      shutdown_event=shutdown_event,
  )
  control_port_holder[0] = actual_control_port
  prev_workspace_env = os.environ.get('MUJOCO_STUDIO_WORKSPACE_DIR')
  session_published = False
  watchdog_thread: threading.Thread | None = None
  watchdog_stop = threading.Event()

  try:
    os.environ['MUJOCO_STUDIO_WORKSPACE_DIR'] = str(workspace_dir)
    user_plugins = _load_workspace_plugins(
        workspace_dir,
        daemon_state,
        trust_workspace_plugins=opts.trust_workspace_plugins,
    )
    extra_plugins = _load_explicit_plugins(opts.plugins, daemon_state)
    all_user_plugins = [*user_plugins, *extra_plugins]
    hot_reload_spec = ','.join(
        ['model', *(type(p).__name__ for p in all_user_plugins)]
    )
    app_config = studio_app.Config(
        show_options=not opts.compact_ui,
        show_inspector=not opts.compact_ui,
    )
    # WebViewer scans a 20-port 8080..8099 window when `http_port=0`. Probe an
    # OS ephemeral port matching WebViewer's bind family when `--http_port=0`,
    # retrying once with a fresh ephemeral port on TOCTOU collision and falling
    # back to `http_port=0` on the final attempt.
    max_launch_attempts = 1 if opts.http_port > 0 else 3
    with contextlib.ExitStack() as stack:
      handle = None
      viewer_http_port = 0
      last_launch_err: Exception | None = None
      for idx in range(max_launch_attempts):
        if shutdown_event.is_set():
          break
        daemon_state.reset_viewer_http_port()
        if opts.http_port > 0:
          candidate_port = opts.http_port
        elif idx < max_launch_attempts - 1:
          candidate_port = discovery.allocate_free_port()
        else:
          candidate_port = 0
        config = viewer_protocol.ViewerConfig(
            title='MuJoCo Studio',
            gfx='web',
            http_port=candidate_port,
            open_browser=opts.open_browser,
            hot_reload=hot_reload_spec,
        )
        bound_http_port = 0
        try:
          with contextlib.ExitStack() as attempt_stack:
            candidate_handle = attempt_stack.enter_context(
                launch_web.launch(
                    config,
                    plugins=[
                        studio_app.App(app_config),
                        daemon_viewer_plugin,
                        daemon_sim_plugin,
                        step_control.StepControl(),
                        sim_history.SimHistory(),
                        *all_user_plugins,
                    ],
                )
            )
            bound_http_port = daemon_state.wait_for_viewer_http_port(
                timeout=10.0, is_alive_fn=candidate_handle.is_running
            )
            if shutdown_event.is_set():
              break
            if not candidate_handle.is_running() or bound_http_port <= 0:
              raise RuntimeError(
                  'WebViewer failed to start or bind an HTTP port '
                  f'(is_running={candidate_handle.is_running()}, '
                  f'http_port={bound_http_port}).'
              )
            stack.push(attempt_stack.pop_all())
            handle = candidate_handle
            viewer_http_port = bound_http_port
            break
        except RuntimeError as exc:
          if shutdown_event.is_set():
            break
          last_launch_err = exc
          is_last = idx == max_launch_attempts - 1
          if is_last or opts.http_port > 0 or bound_http_port > 0:
            raise
      if shutdown_event.is_set():
        return
      if handle is None:
        raise last_launch_err or RuntimeError('WebViewer failed to start.')

      if shutdown_event.is_set():
        daemon_sim_plugin.request_stop()
      session_payload = {
          'session_id': session_id,
          'instance_id': instance_id,
          'pid': os.getpid(),
          'http_port': viewer_http_port,
          'control_port': actual_control_port,
          'control_token': control_token,
          'workspace_dir': str(daemon_state.workspace_dir),
          'workspace_name': daemon_state.workspace_dir.name,
          'runtime_dir': str(daemon_state.runtime_dir),
          'status_file': str(daemon_state.status_file),
          'snapshot_file': str(daemon_state.snapshot_file),
          'scene_source': daemon_state.scene_source_name(),
          'started_at': time.time(),
          'idle_timeout_sec': opts.idle_timeout_sec,
          'max_sessions': opts.max_sessions,
          'auto_open_pane': True,
      }
      discovery.write_session_files(session_paths, session_payload)
      session_published = True
      notify_payload = {
          k: v for k, v in session_payload.items() if k != 'control_token'
      }
      notified_sidecar = _notify_sidecar('session_started', notify_payload)
      if (
          not notified_sidecar
          and opts.max_sessions > 0
          and session_id
          and not opts.session_file
          and opts.headless_test_steps <= 0
      ):
        discovery.enforce_max_sessions(
            opts.max_sessions, current_session_id=session_id
        )
      if opts.idle_timeout_sec > 0.0 and opts.headless_test_steps <= 0:
        watchdog_thread, _ = control.start_idle_watchdog(
            daemon_state,
            daemon_sim_plugin,
            opts.idle_timeout_sec,
            shutdown_event=shutdown_event,
            stop_event=watchdog_stop,
        )
      session_label = f' Session={session_id}' if session_id else ''
      print(
          f'[studiod] Ready: WebViewer=http://127.0.0.1:{viewer_http_port}'
          f' Control=http://127.0.0.1:{actual_control_port}'
          f'{session_label}'
          f' Workspace={daemon_state.workspace_dir}'
          f' Runtime={daemon_state.runtime_dir}',
          flush=True,
      )

      if opts.headless_test_steps > 0:
        for _ in range(opts.headless_test_steps):
          if not handle.is_running():
            break
          handle.sync()
      else:
        viewer_handle.run_sim_loop(handle)
  finally:
    shutdown_event.set()
    watchdog_stop.set()
    if watchdog_thread is not None:
      watchdog_thread.join(timeout=1.0)
    notifier.close()
    if session_published:
      if not opts.session_file or opts.headless_test_steps <= 0:
        discovery.remove_session_files(session_paths, pid=os.getpid())
      _notify_sidecar(
          'session_stopped',
          {'http_port': 0, 'control_port': 0},
      )
    unsubscribe_hot_reload()
    server.shutdown()
    server.server_close()
    if prev_workspace_env is None:
      os.environ.pop('MUJOCO_STUDIO_WORKSPACE_DIR', None)
    else:
      os.environ['MUJOCO_STUDIO_WORKSPACE_DIR'] = prev_workspace_env


if __name__ == '__main__':
  main()
