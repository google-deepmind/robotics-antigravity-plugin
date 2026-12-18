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
"""Port-free discovery between the daemon, the Node sidecar, and the agent.

The daemon and sidecar start independently on free ports and find each other
through small JSON files in a per-user temp location.
"""

from collections.abc import Mapping, Sequence
import ctypes
import getpass
import json
import logging
import os
import pathlib
import re
import socket
import stat
import sys
import tempfile
import time
from typing import Any
import urllib.error
import urllib.parse
import urllib.request

logger = logging.getLogger(__name__)

WORKSPACE_DIR_PREFIX = 'mujoco_studio_'
CONTROL_TOKEN_HEADER = 'X-Studio-Control-Token'


def _control_auth_headers(control_token: str) -> dict[str, str] | None:
  """Returns an auth header dict for `control_token` when non-empty and safe."""
  if not control_token or any(ch in control_token for ch in '\r\n\x00'):
    return None
  return {CONTROL_TOKEN_HEADER: control_token}


class _NoRedirectHandler(urllib.request.HTTPRedirectHandler):
  """Refuses HTTP 3xx redirects on local control/notify IPC calls."""

  def redirect_request(self, req, fp, code, msg, headers, newurl):  # pylint: disable=unused-argument
    raise urllib.error.HTTPError(
        req.full_url, code, 'Redirects disallowed on loopback IPC', headers, fp
    )


_LOOPBACK_OPENER = urllib.request.build_opener(
    urllib.request.ProxyHandler({}), _NoRedirectHandler()
)


def resolve_workspace_dir(
    explicit_dir: str = '',
    *,
    cwd: str | os.PathLike[str] | None = None,
    home: pathlib.Path | None = None,
) -> pathlib.Path:
  """Resolves the simulation workspace folder from flags, env, or active CWD.

  An omitted `--workspace_dir` defaults to the active working directory (or
  `~/mujoco_studio_default` when invoked directly from `~`). A bare name such
  as `--workspace_dir=harness` that does not exist under the working directory
  resolves to `~/mujoco_studio_harness`.

  Args:
    explicit_dir: Value of `--workspace_dir`, or empty to deduce automatically.
    cwd: Optional working directory override for tests.
    home: Optional home directory override for tests.

  Returns:
    Resolved `pathlib.Path` for the simulation workspace folder.
  """
  home_dir = (
      pathlib.Path(os.path.abspath(home))
      if home is not None
      else pathlib.Path.home()
  )
  raw_cwd = (
      os.fspath(cwd)
      if cwd is not None
      else (os.environ.get('BUILD_WORKING_DIRECTORY', '') or os.getcwd())
  )
  invoking_dir = pathlib.Path(os.path.abspath(raw_cwd))

  raw = explicit_dir or os.environ.get('MUJOCO_STUDIO_WORKSPACE_DIR', '')
  if not raw:
    if invoking_dir.resolve() == home_dir.resolve():
      return (home_dir / f'{WORKSPACE_DIR_PREFIX}default').resolve()
    return invoking_dir.resolve()

  expanded = pathlib.Path(raw).expanduser()
  if expanded.is_absolute():
    return pathlib.Path(os.path.abspath(expanded)).resolve()

  is_bare_name = (
      os.sep not in raw
      and (os.altsep is None or os.altsep not in raw)
      and raw not in ('.', '..')
  )
  if is_bare_name and not (invoking_dir / raw).exists():
    folder = (
        raw
        if raw.startswith(WORKSPACE_DIR_PREFIX)
        else f'{WORKSPACE_DIR_PREFIX}{raw}'
    )
    return (home_dir / folder).resolve()

  return (invoking_dir / expanded).resolve()


def _sanitize_uid_tag(raw: str) -> str:
  cleaned = re.sub(r'[^a-zA-Z0-9_.-]', '_', raw.strip().lower())
  return cleaned or 'default'


def _safe_getuser() -> str:
  try:
    return getpass.getuser()
  except Exception:  # pylint: disable=broad-exception-caught
    return ''


def uid_tag() -> str:
  """Returns a stable per-user tag for session and sidecar temp files."""
  getuid = getattr(os, 'getuid', None)
  if callable(getuid):
    try:
      return str(getuid())
    except AttributeError:
      pass
  raw = (
      os.environ.get('USERNAME')
      or os.environ.get('USER')
      or _safe_getuser()
      or 'default'
  )
  return _sanitize_uid_tag(raw)


def candidate_uid_tags() -> list[str]:
  """Returns UID tags to check when reading or writing shared temp files.

  On POSIX, `os.getuid()` is canonical. On Windows (`os.getuid` absent),
  different shells (PowerShell/cmd vs Git Bash/MSYS2) may populate `USERNAME`,
  `USER`, or neither, so discovery checks all plausible tags in priority order.
  """
  primary = uid_tag()
  getuid = getattr(os, 'getuid', None)
  if callable(getuid):
    try:
      getuid()
      return [primary]
    except AttributeError:
      pass
  tags = [primary]
  for raw in (
      os.environ.get('USERNAME', ''),
      os.environ.get('USER', ''),
      _safe_getuser(),
      'default',
  ):
    if not raw:
      continue
    for candidate in (_sanitize_uid_tag(raw), raw.strip()):
      if candidate and candidate not in tags:
        tags.append(candidate)
  return tags


def is_windows() -> bool:
  """Returns True when running on Windows."""
  return os.name == 'nt' or sys.platform.startswith('win')


def _is_in_isolated_pid_namespace() -> bool:
  """Returns True inside a Linux user/PID namespace hiding host PIDs."""
  if not sys.platform.startswith('linux'):
    return False
  if os.getpid() == 1:
    return True
  getuid = getattr(os, 'getuid', None)
  if not callable(getuid):
    return False
  uid = getuid()
  if uid <= 0:
    return False
  try:
    return os.stat('/proc/1').st_uid == uid
  except OSError:
    return False


_win_kernel32: Any = None


def _get_win_kernel32() -> Any:
  """Returns a private 64-bit-safe `kernel32` WinDLL binding on Windows."""
  global _win_kernel32
  if _win_kernel32 is not None:
    return _win_kernel32
  win_dll = getattr(ctypes, 'WinDLL', None)
  if win_dll is None:
    return None
  dll = win_dll('kernel32', use_last_error=True)
  dll.OpenProcess.argtypes = [ctypes.c_ulong, ctypes.c_int, ctypes.c_ulong]
  dll.OpenProcess.restype = ctypes.c_void_p
  dll.GetExitCodeProcess.argtypes = [
      ctypes.c_void_p,
      ctypes.POINTER(ctypes.c_ulong),
  ]
  dll.GetExitCodeProcess.restype = ctypes.c_int
  dll.CloseHandle.argtypes = [ctypes.c_void_p]
  dll.CloseHandle.restype = ctypes.c_int
  _win_kernel32 = dll
  return dll


def is_pid_alive(pid: int) -> bool:
  """Returns True when `pid` refers to a running OS process."""
  if pid <= 0:
    return False
  if is_windows():
    kernel32 = _get_win_kernel32()
    if kernel32 is None:
      return True
    handle = kernel32.OpenProcess(0x1000, 0, int(pid))
    if not handle:
      get_last_error = getattr(ctypes, 'get_last_error', None)
      if callable(get_last_error) and get_last_error() == 5:
        return True
      return False
    try:
      exit_code = ctypes.c_ulong(0)
      if not kernel32.GetExitCodeProcess(handle, ctypes.byref(exit_code)):
        return False
      return int(exit_code.value) == 259
    finally:
      kernel32.CloseHandle(handle)
  try:
    os.kill(int(pid), 0)
    return True
  except ProcessLookupError:
    return False
  except PermissionError:
    return True
  except OSError:
    return False


def _candidate_shared_tmp_dirs() -> list[pathlib.Path]:
  """Returns OS temp directories to search (`tempfile.gettempdir()` + `/tmp`)."""
  primary = pathlib.Path(tempfile.gettempdir())
  dirs = [primary]
  if is_windows():
    return dirs
  slash_tmp = pathlib.Path('/tmp')
  try:
    same = primary.resolve() == slash_tmp.resolve()
  except OSError:
    same = str(primary) == '/tmp'
  if not same:
    dirs.append(slash_tmp)
  return dirs


_WINDOWS_RESERVED_STEMS = frozenset({
    'con',
    'prn',
    'aux',
    'nul',
    *(f'com{i}' for i in range(1, 10)),
    *(f'lpt{i}' for i in range(1, 10)),
})


def sanitize_session_id(raw: str) -> str:
  """Sanitizes a conversation/session ID for safe use in session filenames.

  Returns `''` when `raw` is empty or `'default'` (selecting the legacy shared
  per-user session slot).

  Args:
    raw: Unsanitized session or conversation ID.

  Returns:
    Sanitized ASCII filename-safe identifier, or `''` for the default slot.
  """
  cleaned = re.sub(r'[^a-zA-Z0-9_.-]', '_', str(raw or '').strip())
  cleaned = cleaned.lstrip('.')[:128]
  if not cleaned or cleaned.lower() == 'default':
    return ''
  if cleaned.split('.', 1)[0].lower() in _WINDOWS_RESERVED_STEMS:
    cleaned = f's_{cleaned}'[:128]
  return cleaned


def resolve_session_id(
    explicit_session_id: str = '',
    *,
    env: Mapping[str, str] | None = None,
) -> str:
  """Resolves the active session ID from `--session_id` or environment vars.

  Explicit `--session_id=default` forces the legacy shared slot (`''`) even
  when `ANTIGRAVITY_CONVERSATION_ID` is present in the environment.

  Args:
    explicit_session_id: Raw `--session_id` CLI option value.
    env: Optional environment mapping for tests (defaults to `os.environ`).

  Returns:
    Sanitized session ID, or `''` for the legacy shared per-user session.
  """
  explicit_trimmed = str(explicit_session_id or '').strip()
  if explicit_trimmed:
    return sanitize_session_id(explicit_trimmed)
  env_map = os.environ if env is None else env
  env_sid = (
      str(env_map.get('MUJOCO_STUDIO_SESSION_ID', '') or '').strip()
      or str(env_map.get('ANTIGRAVITY_CONVERSATION_ID', '') or '').strip()
  )
  return sanitize_session_id(env_sid)


def allocate_free_port() -> int:
  """Allocates an unused OS-assigned ephemeral TCP port matching WebViewer.

  Probes dual-stack IPv6 (`::` with `IPV6_V6ONLY=0`) first so the chosen port
  matches `WebViewer`'s default public socket bind on dual-stack and IPv6-only
  hosts, falling back to IPv4 `0.0.0.0` when IPv6 is unavailable.

  Returns:
    An unused ephemeral TCP port number.
  """
  sock6: socket.socket | None = None
  try:
    sock6 = socket.socket(socket.AF_INET6, socket.SOCK_STREAM)
  except OSError:
    sock6 = None
  if sock6 is not None:
    with sock6:
      try:
        sock6.setsockopt(socket.IPPROTO_IPV6, socket.IPV6_V6ONLY, 0)
      except OSError:
        pass
      try:
        sock6.bind(('::', 0))
        return int(sock6.getsockname()[1])
      except OSError:
        pass
  with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock4:
    sock4.bind(('0.0.0.0', 0))
    return int(sock4.getsockname()[1])


def default_session_paths(
    explicit_path: str = '',
    *,
    session_id: str = '',
) -> list[pathlib.Path]:
  """Returns the candidate `session.json` paths shared with the Node sidecar.

  An explicit `--session_file` is the only path: it must not also publish to
  (or shut down the daemon registered in) the shared per-user file, which is
  what tests and private runs use the flag to avoid.

  When `session_id` is non-empty, returns per-session paths under
  `<dir>/sessions/<session_id>.json` and
  `<tmp>/mujoco_studio_sessions_<uid>/<session_id>.json` so multiple
  conversations can run independent daemons concurrently without shutting each
  other down.

  Args:
    explicit_path: Value of `--session_file`, or empty for the defaults.
    session_id: Optional sanitized per-conversation session identifier.
  """
  if explicit_path:
    return [pathlib.Path(explicit_path)]
  clean_sid = sanitize_session_id(session_id)
  paths: list[pathlib.Path] = []
  plugin_data = os.environ.get('PLUGIN_DATA', '')
  exec_data = os.environ.get('ANTIGRAVITY_EXECUTABLE_DATA_DIR', '')
  if clean_sid:
    for sess_dir in candidate_session_dirs():
      candidate = sess_dir / f'{clean_sid}.json'
      if candidate not in paths:
        paths.append(candidate)
    return paths

  if plugin_data:
    paths.append(pathlib.Path(plugin_data) / 'session.json')
  if exec_data:
    paths.append(pathlib.Path(exec_data) / 'session.json')
  for tmp_dir in _candidate_shared_tmp_dirs():
    for tag in candidate_uid_tags():
      candidate = tmp_dir / f'mujoco_studio_session_{tag}.json'
      if candidate not in paths:
        paths.append(candidate)
  return paths


def candidate_session_dirs() -> list[pathlib.Path]:
  """Returns candidate per-conversation session directories for this user."""
  dirs: list[pathlib.Path] = []
  plugin_data = os.environ.get('PLUGIN_DATA', '')
  exec_data = os.environ.get('ANTIGRAVITY_EXECUTABLE_DATA_DIR', '')
  if plugin_data:
    dirs.append(pathlib.Path(plugin_data) / 'sessions')
  if exec_data:
    dirs.append(pathlib.Path(exec_data) / 'sessions')
  for tmp_dir in _candidate_shared_tmp_dirs():
    for tag in candidate_uid_tags():
      candidate = tmp_dir / f'mujoco_studio_sessions_{tag}'
      if candidate not in dirs:
        dirs.append(candidate)
  return dirs


def default_sidecar_info_path() -> pathlib.Path:
  """Returns the primary path where `main.mjs` publishes its sidecar port."""
  explicit = os.environ.get('MUJOCO_STUDIO_SIDECAR_FILE', '')
  if explicit:
    return pathlib.Path(explicit)
  return (
      pathlib.Path(tempfile.gettempdir())
      / f'mujoco_studio_sidecar_{uid_tag()}.json'
  )


def candidate_sidecar_info_paths() -> list[pathlib.Path]:
  """Returns candidate paths where `main.mjs` may publish its sidecar port."""
  explicit = os.environ.get('MUJOCO_STUDIO_SIDECAR_FILE', '')
  if explicit:
    return [pathlib.Path(explicit)]
  paths: list[pathlib.Path] = []
  plugin_data = os.environ.get('PLUGIN_DATA', '')
  if plugin_data:
    paths.append(pathlib.Path(plugin_data) / 'sidecar.json')
  exec_data = os.environ.get('ANTIGRAVITY_EXECUTABLE_DATA_DIR', '')
  if exec_data:
    paths.append(pathlib.Path(exec_data) / 'sidecar.json')
  for tmp_dir in _candidate_shared_tmp_dirs():
    for tag in candidate_uid_tags():
      candidate = tmp_dir / f'mujoco_studio_sidecar_{tag}.json'
      if candidate not in paths:
        paths.append(candidate)
  return paths


def discover_sidecar_notify_target(
    explicit_url: str = '', *, isolated_session: bool = False
) -> tuple[str, str]:
  """Resolves `(notify_url, notify_token)` from flags or safe sidecar info."""
  env_token = str(os.environ.get('MUJOCO_STUDIO_NOTIFY_TOKEN', '') or '')
  if isolated_session and not explicit_url:
    return '', ''
  best_port = 0
  best_token = ''
  best_started_at = -1.0
  explicit_port = 0
  if explicit_url:
    try:
      parsed_explicit = urllib.parse.urlparse(explicit_url)
      if (parsed_explicit.hostname or '').lower() in (
          '127.0.0.1',
          'localhost',
          '::1',
      ):
        explicit_port = int(parsed_explicit.port or 0)
    except ValueError:
      explicit_port = 0
  can_check_pid = not _is_in_isolated_pid_namespace()
  for info_path in candidate_sidecar_info_paths():
    if not _is_safe_owned_path(info_path, expect_dir=False):
      continue
    try:
      data = json.loads(info_path.read_text(encoding='utf-8'))
      pid = int(data.get('pid', 0) or 0)
      if pid > 0 and can_check_pid and not is_pid_alive(pid):
        continue
      port = int(data.get('web_port', 0))
      tok = str(data.get('notify_token', '') or '')
      if explicit_port > 0 and port == explicit_port and tok:
        return explicit_url, (env_token or tok)
      started_at = float(data.get('started_at', 0) or info_path.stat().st_mtime)
      if 1 <= port <= 65535 and started_at >= best_started_at:
        best_started_at = started_at
        best_port = port
        best_token = tok
    except Exception:  # pylint: disable=broad-exception-caught
      continue
  if explicit_url:
    return explicit_url, env_token
  if best_port > 0:
    return (
        f'http://127.0.0.1:{best_port}/_studio/notify',
        (env_token or best_token),
    )
  return '', ''


def discover_sidecar_notify_url(
    explicit_url: str = '', *, isolated_session: bool = False
) -> str:
  """Resolves the sidecar `/_studio/notify` URL from flags or sidecar info."""
  url, _ = discover_sidecar_notify_target(
      explicit_url, isolated_session=isolated_session
  )
  return url


def get_json(
    url: str,
    timeout: float = 0.5,
    *,
    headers: Mapping[str, str] | None = None,
) -> dict[str, Any] | None:
  """Sends a best-effort JSON GET request and returns a dict on HTTP 2xx."""
  if not url:
    return None
  try:
    req_headers = dict(headers) if headers else {}
    req = urllib.request.Request(url, headers=req_headers, method='GET')
    parsed = urllib.parse.urlparse(url)
    opener = (
        _LOOPBACK_OPENER
        if parsed.hostname in ('127.0.0.1', 'localhost', '::1')
        else urllib.request.build_opener()
    )
    with opener.open(req, timeout=timeout) as resp:
      if not (200 <= resp.status < 300):
        return None
      payload = json.loads(resp.read().decode('utf-8'))
      return payload if isinstance(payload, dict) else None
  except Exception:  # pylint: disable=broad-exception-caught
    return None


def post_json(
    url: str,
    payload: dict[str, Any],
    timeout: float = 1.0,
    *,
    headers: Mapping[str, str] | None = None,
) -> bool:
  """Sends a best-effort JSON POST request and returns True on HTTP 2xx."""
  if not url:
    return False
  try:
    body = json.dumps(payload).encode('utf-8')
    req_headers = {'Content-Type': 'application/json'}
    if headers:
      req_headers.update(headers)
    req = urllib.request.Request(
        url,
        data=body,
        headers=req_headers,
        method='POST',
    )
    parsed = urllib.parse.urlparse(url)
    opener = (
        _LOOPBACK_OPENER
        if parsed.hostname in ('127.0.0.1', 'localhost', '::1')
        else urllib.request.build_opener()
    )
    with opener.open(req, timeout=timeout) as resp:
      return 200 <= resp.status < 300
  except Exception:  # pylint: disable=broad-exception-caught
    return False


def _is_private_session_dir(path: pathlib.Path) -> bool:
  return path.name.startswith('mujoco_studio_sessions_') or (
      path.name == 'sessions'
  )


def _is_safe_owned_path(path: pathlib.Path, *, expect_dir: bool) -> bool:
  """Verifies via lstat that `path` is non-symlink, owned by UID, not writable by others."""
  try:
    st = os.lstat(path)
  except OSError:
    return False
  if stat.S_ISLNK(st.st_mode):
    return False
  if expect_dir and not stat.S_ISDIR(st.st_mode):
    return False
  if not expect_dir and not stat.S_ISREG(st.st_mode):
    return False
  getuid = getattr(os, 'getuid', None)
  if callable(getuid):
    if st.st_uid != getuid():
      return False
    if (st.st_mode & 0o022) != 0:
      return False
  return True


def _is_safe_session_file(path: pathlib.Path) -> bool:
  if not _is_safe_owned_path(path, expect_dir=False):
    return False
  if _is_private_session_dir(path.parent):
    return _is_safe_owned_path(path.parent, expect_dir=True)
  return True


def _ensure_safe_parent_dir(parent: pathlib.Path) -> None:
  """Creates/validates `parent`, enforcing 0o700 + owner check on session dirs."""
  if not _is_private_session_dir(parent):
    parent.mkdir(parents=True, exist_ok=True)
    return
  getuid = getattr(os, 'getuid', None)
  try:
    st = os.lstat(parent)
  except FileNotFoundError:
    parent.mkdir(mode=0o700, parents=True, exist_ok=True)
    st = os.lstat(parent)
  if stat.S_ISLNK(st.st_mode) or not stat.S_ISDIR(st.st_mode):
    raise PermissionError(
        f'Unsafe session directory (not a real dir): {parent}'
    )
  if callable(getuid):
    if st.st_uid != getuid():
      raise PermissionError(f'Session directory not owned by user: {parent}')
    if (st.st_mode & 0o077) != 0:
      os.chmod(parent, 0o700)
    st = os.lstat(parent)
    if (
        stat.S_ISLNK(st.st_mode)
        or not stat.S_ISDIR(st.st_mode)
        or st.st_uid != getuid()
        or (st.st_mode & 0o022) != 0
    ):
      raise PermissionError(f'Session directory permissions unsafe: {parent}')


def shutdown_previous_daemon_if_running(
    session_paths: Sequence[pathlib.Path],
    *,
    session_id: str = '',
) -> None:
  """Stops any previously running studiod so ports/sessions don't clash."""
  can_check_pid = not _is_in_isolated_pid_namespace()
  for path in session_paths:
    if not _is_safe_session_file(path):
      continue
    try:
      data = json.loads(path.read_text(encoding='utf-8'))
      old_pid = int(data.get('pid', 0))
      old_control_port = int(data.get('control_port', 0))
      if old_pid <= 0 or old_pid == os.getpid():
        continue
      if can_check_pid and not is_pid_alive(old_pid):
        path.unlink(missing_ok=True)
        continue
      if 1 <= old_control_port <= 65535:
        target_sid = sanitize_session_id(
            str(data.get('session_id', session_id) or '')
        )
        req_body: dict[str, Any] = {
            'pid': old_pid,
            'session_id': target_sid,
            'reason': 'Superseded by new studiod instance',
        }
        old_instance = str(data.get('instance_id', '') or '')
        if old_instance:
          req_body['instance_id'] = old_instance
        old_control_token = str(data.get('control_token', '') or '')
        post_json(
            f'http://127.0.0.1:{old_control_port}/_studio/shutdown',
            req_body,
            timeout=0.5,
            headers=_control_auth_headers(old_control_token),
        )
        time.sleep(0.15)
    except Exception:  # pylint: disable=broad-exception-caught
      continue


def enforce_max_sessions(
    max_sessions: int,
    *,
    current_session_id: str,
    session_dirs: Sequence[pathlib.Path] | None = None,
    check_pid_liveness: bool = True,
) -> list[str]:
  """Evicts oldest inactive named sessions exceeding `max_sessions`."""
  clean_current = sanitize_session_id(current_session_id)
  if max_sessions <= 0 or not clean_current:
    return []
  dirs = (
      list(session_dirs)
      if session_dirs is not None
      else candidate_session_dirs()
  )
  can_check_pid = check_pid_liveness and not _is_in_isolated_pid_namespace()
  live_by_sid: dict[str, dict[str, Any]] = {}

  for sess_dir in dirs:
    if not _is_safe_owned_path(sess_dir, expect_dir=True):
      continue
    try:
      entries = list(sess_dir.iterdir())
    except OSError:
      continue
    for fpath in entries:
      if fpath.name.startswith('.') or fpath.suffix != '.json':
        continue
      if not _is_safe_session_file(fpath):
        continue
      fallback_sid = sanitize_session_id(fpath.stem)
      try:
        stat_res = fpath.stat()
        parsed = json.loads(fpath.read_text(encoding='utf-8'))
      except Exception:  # pylint: disable=broad-exception-caught
        continue
      if not isinstance(parsed, dict):
        continue
      sid = sanitize_session_id(
          str(parsed.get('session_id', '') or fallback_sid)
      )
      if not sid:
        continue
      try:
        pid = int(parsed.get('pid', 0) or 0)
        http_port = int(parsed.get('http_port', 0) or 0)
        control_port = int(parsed.get('control_port', 0) or 0)
        started_at = float(parsed.get('started_at', 0) or stat_res.st_mtime)
        raw_max = parsed.get('max_sessions')
        pinned = raw_max is not None and int(raw_max) == 0
      except (TypeError, ValueError):
        continue
      if not (1 <= http_port <= 65535):
        continue
      if can_check_pid and pid > 0 and not is_pid_alive(pid):
        remove_session_files([fpath], pid=pid)
        continue
      prev = live_by_sid.get(sid)
      if prev is None or started_at >= float(prev['started_at']):
        live_by_sid[sid] = {
            'session_id': sid,
            'pid': pid,
            'http_port': http_port,
            'control_port': control_port,
            'control_token': str(parsed.get('control_token', '') or ''),
            'instance_id': str(parsed.get('instance_id', '') or ''),
            'started_at': started_at,
            'pinned': pinned,
        }

  if len(live_by_sid) <= max_sessions:
    return []

  excess = len(live_by_sid) - max_sessions
  now = time.time()
  candidates: list[tuple[float, float, str, dict[str, Any]]] = []
  for sid, item in live_by_sid.items():
    if sid == clean_current or item.get('pinned'):
      continue
    ctrl_port = int(item['control_port'])
    if not (1 <= ctrl_port <= 65535):
      continue
    ctrl_headers = _control_auth_headers(
        str(item.get('control_token', '') or '')
    )
    status = get_json(
        f'http://127.0.0.1:{ctrl_port}/_studio/status?probe=1',
        timeout=0.4,
        headers=ctrl_headers,
    )
    if status is not None:
      try:
        if int(status.get('active_viewers', 0) or 0) > 0:
          continue
      except (TypeError, ValueError):
        pass
      try:
        idle_sec = float(status.get('idle_seconds', 0.0) or 0.0)
      except (TypeError, ValueError):
        idle_sec = max(0.0, now - float(item['started_at']))
    else:
      idle_sec = max(0.0, now - float(item['started_at']))
    candidates.append((-idle_sec, float(item['started_at']), sid, item))

  candidates.sort(key=lambda entry: (entry[0], entry[1], entry[2]))
  evicted: list[str] = []
  for _, _, sid, item in candidates:
    if len(evicted) >= excess:
      break
    req_body: dict[str, Any] = {
        'pid': item['pid'],
        'session_id': sid,
        'only_if_idle': True,
        'reason': 'LRU session cap exceeded',
    }
    if item['instance_id']:
      req_body['instance_id'] = item['instance_id']
    if post_json(
        f'http://127.0.0.1:{item["control_port"]}/_studio/shutdown',
        req_body,
        timeout=0.5,
        headers=_control_auth_headers(str(item.get('control_token', '') or '')),
    ):
      evicted.append(sid)
  return evicted


def atomic_write_text(
    path: pathlib.Path, content: str, *, private: bool = False
) -> None:
  """Atomically writes UTF-8 text to `path`, tolerating Windows file locks."""
  if private:
    _ensure_safe_parent_dir(path.parent)
    try:
      existing = os.lstat(path)
    except FileNotFoundError:
      existing = None
    if existing is not None:
      getuid = getattr(os, 'getuid', None)
      if stat.S_ISLNK(existing.st_mode) or not stat.S_ISREG(existing.st_mode):
        raise PermissionError(f'Refusing to overwrite non-regular file: {path}')
      if callable(getuid) and existing.st_uid != getuid():
        raise PermissionError(f'Refusing to overwrite unowned file: {path}')
  else:
    path.parent.mkdir(parents=True, exist_ok=True)

  tmp_path: pathlib.Path | None = None
  try:
    with tempfile.NamedTemporaryFile(
        mode='w',
        encoding='utf-8',
        dir=str(path.parent),
        prefix=f'.{path.name}.',
        suffix='.tmp',
        delete=False,
    ) as tmp_file:
      tmp_path = pathlib.Path(tmp_file.name)
      tmp_file.write(content)
    if private and not is_windows():
      try:
        os.chmod(tmp_path, 0o600)
      except OSError:
        pass
    last_err: OSError | None = None
    for attempt in range(5):
      try:
        tmp_path.replace(path)
        return
      except OSError as exc:
        last_err = exc
        time.sleep(0.01 * (attempt + 1))
    # On POSIX, fail closed for private files rather than falling back to a
    # non-atomic in-place write that could race in shared directories like /tmp.
    if private and not is_windows():
      if last_err is not None:
        raise last_err
      raise OSError(f'Could not atomically replace private file: {path}')
    # On Windows, NTFS may deny os.replace while a reader holds a handle open;
    # fall back to an in-place write so status/session updates are not lost.
    try:
      if path.is_symlink():
        raise PermissionError(f'Refusing to overwrite symlink: {path}')
      path.write_text(content, encoding='utf-8')
    except OSError as exc:
      if last_err is not None:
        raise last_err from exc
      raise
  finally:
    if tmp_path is not None:
      try:
        if tmp_path.exists():
          tmp_path.unlink()
      except OSError:
        pass


def write_session_files(
    session_paths: Sequence[pathlib.Path], session_payload: dict[str, Any]
) -> None:
  serialized = json.dumps(session_payload, indent=2)
  for path in session_paths:
    try:
      atomic_write_text(path, serialized, private=True)
    except OSError:
      logger.debug('Could not write session file %s', path, exc_info=True)


def remove_session_files(
    session_paths: Sequence[pathlib.Path], *, pid: int | None = None
) -> None:
  """Removes session files owned by `pid` (or unconditionally if `pid` is None)."""
  for path in session_paths:
    if not _is_safe_session_file(path):
      continue
    try:
      if pid is not None:
        data = json.loads(path.read_text(encoding='utf-8'))
        if int(data.get('pid', 0)) != pid:
          continue
      path.unlink(missing_ok=True)
    except Exception:  # pylint: disable=broad-exception-caught
      logger.debug('Could not remove session file %s', path, exc_info=True)
