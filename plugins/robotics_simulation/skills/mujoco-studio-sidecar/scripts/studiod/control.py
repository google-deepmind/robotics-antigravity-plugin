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
"""Loopback HTTP control API used by the agent and the Node sidecar."""

from collections.abc import Callable
import hmac
import http.server
import json
import logging
import os
import threading
import time
from typing import Any
import urllib.parse

from mujoco.studio import messages
from studiod import discovery
from studiod import plugins
from studiod import state

logger = logging.getLogger(__name__)

CONTROL_TOKEN_HEADER = 'X-Studio-Control-Token'
_MAX_REQUEST_BODY_BYTES = 1048576


def _verify_target_identity(
    body: dict[str, Any], daemon_state: state.DaemonState
) -> tuple[bool, dict[str, Any]]:
  """Checks optional `pid`, `session_id`, and `instance_id` target guards."""
  if body.get('pid') is not None:
    try:
      req_pid = int(body['pid'])
    except (TypeError, ValueError):
      req_pid = -1
    if req_pid != os.getpid():
      return False, {
          'ok': False,
          'error': 'PID mismatch',
          'pid': os.getpid(),
      }
  if body.get('session_id') is not None:
    req_sid = discovery.sanitize_session_id(str(body['session_id']))
    if req_sid != daemon_state.session_id:
      return False, {
          'ok': False,
          'error': 'Session ID mismatch',
          'session_id': daemon_state.session_id,
      }
  if body.get('instance_id'):
    if daemon_state.instance_id and (
        str(body['instance_id']) != daemon_state.instance_id
    ):
      return False, {
          'ok': False,
          'error': 'Instance ID mismatch',
          'instance_id': daemon_state.instance_id,
      }
  return True, {}


def start_control_server(
    daemon_state: state.DaemonState,
    sim_plugin: plugins.DaemonSimPlugin,
    send_to_sim: Callable[[messages.Event], bool],
    *,
    control_token: str,
    control_port: int = 0,
    sim_timeout_sec: float = 5.0,
    shutdown_event: threading.Event | None = None,
) -> tuple[http.server.ThreadingHTTPServer, int]:
  """Starts a loopback HTTP server exposing status, context, and reload APIs.

  Requests are served on the server's own threads, which must not touch the
  model or data while the simulation thread may be stepping them. Reloads and
  fresh context captures are therefore sent to the simulation thread.

  Args:
    daemon_state: The daemon's shared state.
    sim_plugin: The daemon's sim plugin.
    send_to_sim: Queues an event for the simulation thread; returns False if it
      cannot be delivered.
    control_token: Non-empty per-daemon shared secret required via the
      `X-Studio-Control-Token` header on all endpoints.
    control_port: The port to listen on; 0 picks a free one.
    sim_timeout_sec: Seconds a request waits for the simulation thread.
    shutdown_event: Optional event set when shutdown is requested.

  Returns:
    The server and the port it listens on.
  """
  if not isinstance(control_token, str) or not control_token:
    raise ValueError('control_token must be a non-empty string')
  expected_token_bytes = control_token.encode('utf-8')

  def run_on_sim_thread(fn: Callable[[], None]) -> bool:
    """Runs `fn` on the simulation thread and waits up to `sim_timeout_sec`.

    If the simulation thread is busy for longer (e.g. in a slow step), `fn`
    still runs once it gets to it.

    Args:
      fn: Zero-argument callback to run on the simulation thread.

    Returns:
      True if `fn` finished within `sim_timeout_sec`, False otherwise.
    """
    if shutdown_event is not None and shutdown_event.is_set():
      return False
    done = threading.Event()
    if not send_to_sim(state.RunOnSimThreadEvent(fn=fn, done=done)):
      return False
    if shutdown_event is None:
      return done.wait(sim_timeout_sec)
    deadline = time.monotonic() + sim_timeout_sec
    while not done.is_set():
      if shutdown_event.is_set():
        return False
      remaining = deadline - time.monotonic()
      if remaining <= 0:
        return False
      if done.wait(min(0.05, remaining)):
        return True
    return True

  def capture_snapshot(
      event: state.RequestContextSnapshotEvent | None = None,
  ) -> dict[str, Any] | None:
    """Captures a context snapshot on the simulation thread, or None."""
    abandoned = threading.Event()
    captured: dict[str, Any] | None = None

    def capture() -> None:
      nonlocal captured
      if abandoned.is_set():
        return
      captured = sim_plugin.capture_context(event=event)

    if not run_on_sim_thread(capture):
      abandoned.set()
      return None
    return captured

  class ControlHandler(http.server.BaseHTTPRequestHandler):
    """Handles local HTTP requests from the agent or Node sidecar."""

    def log_message(self, fmt: str, *args: Any) -> None:
      del fmt, args

    def _send_json(self, status_code: int, payload: dict[str, Any]) -> None:
      body = json.dumps(payload, indent=2).encode('utf-8')
      self.send_response(status_code)
      self.send_header('Content-Type', 'application/json')
      self.send_header('Cache-Control', 'no-store')
      self.send_header('Content-Length', str(len(body)))
      try:
        self.end_headers()
        self.wfile.write(body)
      except ConnectionError:
        pass  # The client gave up waiting (e.g. curl --max-time).

    def _reject_cross_origin(self) -> bool:
      """Rejects cross-origin `Origin` or DNS-rebound `Host` headers."""
      if self.headers.get('Origin'):
        self._send_json(
            403,
            {
                'ok': False,
                'error': 'Cross-origin control requests are forbidden',
            },
        )
        return True
      raw_host = str(self.headers.get('Host', '') or '').strip()
      if raw_host:
        if any(ch in raw_host for ch in '@/\\?#'):
          hostname = ''
        else:
          try:
            hostname = (
                urllib.parse.urlsplit(f'http://{raw_host}').hostname or ''
            ).lower()
          except ValueError:
            hostname = ''
        if hostname not in ('127.0.0.1', 'localhost', '::1'):
          self._send_json(
              403,
              {
                  'ok': False,
                  'error': 'Non-loopback Host header is forbidden',
              },
          )
          return True
      return False

    def _reject_unauthorized(self) -> bool:
      """Rejects requests missing the daemon's shared-secret control token."""
      provided = self.headers.get(CONTROL_TOKEN_HEADER, '')
      if (
          not isinstance(provided, str)
          or not provided
          or not hmac.compare_digest(
              provided.encode('utf-8'), expected_token_bytes
          )
      ):
        self.close_connection = True
        self._send_json(
            403,
            {
                'ok': False,
                'error': 'Invalid or missing control token',
            },
        )
        return True
      return False

    def _read_json_body(self) -> tuple[int, str, dict[str, Any]]:
      """Reads and parses a JSON request body as `(status, error, body)`."""
      try:
        length = int(self.headers.get('Content-Length', '0') or '0')
      except ValueError:
        return 400, 'Invalid Content-Length header', {}
      if length < 0:
        return 400, 'Invalid Content-Length header', {}
      if length == 0:
        return 200, '', {}
      if length > _MAX_REQUEST_BODY_BYTES:
        return 413, 'Request body too large', {}
      content_type = str(self.headers.get('Content-Type', '') or '').lower()
      if 'application/json' not in content_type:
        return 415, 'Content-Type must be application/json', {}
      raw = self.rfile.read(length)
      try:
        parsed = json.loads(raw.decode('utf-8'))
        return 200, '', (parsed if isinstance(parsed, dict) else {})
      except (UnicodeDecodeError, json.JSONDecodeError):
        return 200, '', {}

    def do_OPTIONS(self) -> None:  # pylint: disable=invalid-name
      """Handles OPTIONS checks and rejects cross-origin or unauth requests."""
      if self._reject_cross_origin() or self._reject_unauthorized():
        return
      self._send_json(200, {'ok': True})

    def do_GET(self) -> None:  # pylint: disable=invalid-name
      """Serves `/_studio/status` and `/_studio/context` GET endpoints."""
      if self._reject_cross_origin() or self._reject_unauthorized():
        return
      parsed = urllib.parse.urlparse(self.path)
      params = urllib.parse.parse_qs(parsed.query)
      if parsed.path in ('/_studio/status', '/status'):
        is_probe = params.get('probe', ['0'])[0] in ('1', 'true', 'yes')
        if not is_probe:
          daemon_state.touch_activity()
        status = daemon_state.get_status()
        viewer_port = daemon_state.wait_for_viewer_http_port(timeout=0.05)
        status['viewer_http_port'] = viewer_port
        status['http_port'] = viewer_port
        status['daemon_connected'] = viewer_port > 0
        status['session_id'] = daemon_state.session_id
        status['instance_id'] = daemon_state.instance_id
        status['active_viewers'] = daemon_state.active_viewer_count()
        status['idle_seconds'] = round(daemon_state.idle_seconds(), 3)
        status['idle_timeout_sec'] = daemon_state.idle_timeout_sec
        self._send_json(200, status)
        return
      if parsed.path in ('/_studio/context', '/context'):
        daemon_state.touch_activity()
        fresh = params.get('fresh', ['0'])[0] in ('1', 'true', 'yes')
        snap = {} if fresh else daemon_state.get_latest_snapshot()
        if not snap:
          # Fall back to the last snapshot if the simulation thread is busy.
          fresh_snap = capture_snapshot()
          snap = (
              fresh_snap
              if fresh_snap is not None
              else daemon_state.get_latest_snapshot()
          )
        self._send_json(200, snap)
        return
      self._send_json(404, {'error': f'Unknown endpoint: {parsed.path}'})

    def do_POST(self) -> None:  # pylint: disable=invalid-name
      """Handles capture, reload, heartbeat, and shutdown POST endpoints."""
      if self._reject_cross_origin() or self._reject_unauthorized():
        return
      parsed = urllib.parse.urlparse(self.path)
      body_status, body_err, body = self._read_json_body()
      if body_status != 200:
        self.close_connection = True
        self._send_json(body_status, {'ok': False, 'error': body_err})
        return

      if parsed.path in (
          '/_studio/context/capture',
          '/_studio/capture',
          '/capture',
      ):
        daemon_state.touch_activity()
        note = str(body.get('note', 'Triggered via HTTP control API'))
        snap = capture_snapshot(state.RequestContextSnapshotEvent(note=note))
        if snap is not None:
          self._send_json(200, {'ok': True, 'snapshot': snap})
        else:
          self._send_json(
              503, {'ok': False, 'error': 'Simulation not ready or busy'}
          )
        return

      if parsed.path in ('/_studio/reload', '/reload'):
        daemon_state.touch_activity()
        # `reloaded` is False, and the status below is from before the reload,
        # if the simulation thread is busy (the reload stays queued) or no
        # viewer is running (the reload is dropped).
        reloaded = run_on_sim_thread(
            lambda: sim_plugin.reload_scene(preserve_state=True)
        )
        self._send_json(
            200,
            {
                'ok': True,
                'reloaded': reloaded,
                'status': daemon_state.get_status(),
            },
        )
        return

      if parsed.path in ('/_studio/heartbeat', '/heartbeat'):
        ok_id, err_payload = _verify_target_identity(body, daemon_state)
        if not ok_id:
          self._send_json(409, err_payload)
          return
        daemon_state.touch_activity()
        self._send_json(200, {'ok': True, 'idle_seconds': 0.0})
        return

      if parsed.path in ('/_studio/shutdown', '/shutdown'):
        ok_id, err_payload = _verify_target_identity(body, daemon_state)
        if not ok_id:
          self._send_json(409, err_payload)
          return
        if body.get('only_if_idle'):
          viewers = daemon_state.active_viewer_count()
          if viewers > 0:
            self._send_json(
                409,
                {
                    'ok': False,
                    'error': 'Session has active viewers',
                    'active_viewers': viewers,
                },
            )
            return
        if shutdown_event is not None:
          shutdown_event.set()
        sim_plugin.request_stop()
        self._send_json(200, {'ok': True})
        return

      self._send_json(404, {'error': f'Unknown endpoint: {parsed.path}'})

  server = http.server.ThreadingHTTPServer(
      ('127.0.0.1', control_port), ControlHandler
  )
  actual_port = int(server.server_address[1])
  thread = threading.Thread(
      target=server.serve_forever, name='studiod-control', daemon=True
  )
  thread.start()
  return server, actual_port


def start_idle_watchdog(
    daemon_state: state.DaemonState,
    sim_plugin: plugins.DaemonSimPlugin,
    idle_timeout_sec: float,
    *,
    shutdown_event: threading.Event | None = None,
    stop_event: threading.Event | None = None,
) -> tuple[threading.Thread | None, threading.Event]:
  """Starts a background thread stopping `studiod` once idle timeout elapses."""
  stop_ev = stop_event if stop_event is not None else threading.Event()
  if idle_timeout_sec <= 0.0:
    return None, stop_ev

  interval = min(5.0, max(0.02, idle_timeout_sec / 4.0))

  def _watch() -> None:
    while not stop_ev.wait(interval):
      idle = daemon_state.idle_seconds()
      if idle >= idle_timeout_sec and not daemon_state.has_active_viewers():
        logger.info(
            '[studiod] Shutting down after %.1fs idle (timeout=%.1fs).',
            idle,
            idle_timeout_sec,
        )
        if shutdown_event is not None:
          shutdown_event.set()
        sim_plugin.request_stop()
        return

  thread = threading.Thread(
      target=_watch, name='studiod-idle-watchdog', daemon=True
  )
  thread.start()
  return thread, stop_ev
