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
"""Built-in Studio plugins registered by `studiod.py`."""

import inspect
import logging
import os
import time
import traceback
from typing import Any

from mujoco.studio import app as studio_app
from mujoco.studio import messages
from mujoco.studio import plugin
from studiod import sim_state
from studiod import state

logger = logging.getLogger(__name__)


def _handle_supports_keep_state(handle: Any) -> bool:
  """Returns whether `handle.reload` accepts `keep_state`."""
  try:
    return 'keep_state' in inspect.signature(handle.reload).parameters
  except (TypeError, ValueError):
    return False


class DaemonSimPlugin(plugin.SimPlugin):
  """Sim-side helper plugin for scene loading, state preservation, and context."""

  def __init__(self, daemon_state: state.DaemonState) -> None:
    self._daemon_state = daemon_state
    self._preserved_state: sim_state.PreservedSimState | None = None
    self._capture_on_load: bool = True

  # Below Priority.INTERNAL so StepControl and SimHistory finish their own init
  # before the first model loads; otherwise they reset after it and the first
  # reload loses pause and speed.
  @messages.handler(priority=messages.Priority.INTERNAL - 1)
  def on_sim_init(self, event: plugin.SimInitEvent) -> None:
    del event
    self.reload_scene(preserve_state=False)

  def reload_scene(self, preserve_state: bool = True) -> None:
    """Dispatches LoadModelEvent for the workspace scene."""
    scene_path = self._daemon_state.resolve_scene_path()
    path = str(scene_path) if scene_path is not None else ''
    prev_capture = self._capture_on_load
    self._capture_on_load = preserve_state
    if not preserve_state:
      self._preserved_state = None
    try:
      normalized_path = os.path.abspath(path) if path else ''
      if (
          preserve_state
          and normalized_path
          and normalized_path == self.handle.model_path
          and _handle_supports_keep_state(self.handle)
      ):
        self.handle.reload(keep_state=True)
      else:
        self.handle.dispatch(messages.LoadModelEvent(path=path))
      if scene_path is None and self.handle.model is None:
        self._daemon_state.record_status(
            'scene',
            ok=False,
            error=(
                f'No scene XML in {self._daemon_state.workspace_dir} and no'
                ' sim plugin handled LoadModelEvent. Add scene.xml, or an'
                ' on_load_model handler that calls self.handle.set_model()'
                ' and pass --trust_workspace_plugins for a trusted workspace.'
            ),
        )
    except Exception:  # pylint: disable=broad-exception-caught
      tb = traceback.format_exc()
      logger.error('Scene load error:\n%s', tb)
      component = 'scene' if scene_path is not None else 'sim_plugin'
      self._daemon_state.record_status(component, ok=False, error=tb)
    finally:
      self._capture_on_load = prev_capture

  def capture_context(
      self, event: state.RequestContextSnapshotEvent | None = None
  ) -> dict[str, Any] | None:
    """Captures a context snapshot on the simulation thread, or None."""
    if self.handle.model is None or self.handle.data is None:
      return None
    return self._daemon_state.capture_context_snapshot(
        self.handle.model, self.handle.data, event=event
    )

  def request_stop(self) -> None:
    """Asks the simulation loop to stop; callable from any thread."""
    handle = self._handle
    if handle is None:
      return
    if hasattr(handle, 'request_stop'):
      handle.request_stop()
    else:
      # Fallback for MuJoCo releases before ViewerHandle.request_stop();
      # close() skips ExitEvent on sim plugins when _is_running is False.
      handle._is_running = False  # pylint: disable=protected-access

  @messages.handler(priority=messages.Priority.CRITICAL)
  def on_load_model(self, event: messages.LoadModelEvent) -> None:
    # When ViewerHandle.reload(keep_state=True) is available, Studio itself
    # preserves full state on file hot-reloads (and leaves plain Reload clean);
    # keep the fallback for older releases and Python-built scenes whose
    # plugins still call handle.reload() without keep_state.
    if (event.path or self.handle.model_path) and _handle_supports_keep_state(
        self.handle
    ):
      return
    if (
        self._capture_on_load
        and self.handle.model is not None
        and self.handle.data is not None
    ):
      self._preserved_state = sim_state.capture_preserved_state(
          self.handle.model, self.handle.data
      )

  @messages.handler(priority=messages.Priority.CRITICAL)
  def on_post_model(self, event: messages.PostModelEvent) -> None:
    if self._preserved_state is not None:
      sim_state.apply_preserved_state(
          event.model, event.data, self._preserved_state
      )
      self._preserved_state = None
    self._daemon_state.record_status(
        'scene',
        ok=True,
        error=None,
        source=(
            os.path.basename(event.path)
            if event.path
            else self._daemon_state.scene_source_name()
        ),
    )

  @messages.handler(priority=messages.Priority.CRITICAL)
  def on_reset(self, event: messages.ResetEvent) -> None:
    del event
    self._preserved_state = None

  @messages.handler(priority=messages.Priority.LIBRARY)
  def on_post_step(self, event: messages.PostStepEvent) -> None:
    self._daemon_state.record_trajectory_sample(event.model, event.data)

  @messages.handler(priority=messages.Priority.CRITICAL)
  def on_run_on_sim_thread(self, event: state.RunOnSimThreadEvent) -> bool:
    try:
      event.fn()
    except Exception:  # pylint: disable=broad-exception-caught
      # A failed request must not stop the simulation loop.
      logger.exception('Request from the control server failed.')
    finally:
      event.done.set()
    return True

class DaemonViewerPlugin(plugin.ViewerPlugin):
  """Viewer-side helper plugin for port discovery and UI metadata."""

  def __init__(
      self,
      daemon_state: state.DaemonState,
      *,
      compact_ui: bool = True,
  ) -> None:
    self._daemon_state = daemon_state
    self._compact_ui = compact_ui
    self._app: studio_app.App | None = None
    self._last_ui_key: tuple[int, int, int, float] | None = None
    self._last_gui_touch_mono: float = 0.0

  def send_to_sim(self, event: messages.Event) -> bool:
    """Queues `event` for the simulation thread; callable from any thread.

    Args:
      event: The event to enqueue for the simulation thread.

    Returns:
      True if queued, or False if the viewer is not running (yet, or any more).
    """
    viewer = self._viewer
    if viewer is None:
      return False
    try:
      viewer.send_to_sim(event)
    except RuntimeError:  # The viewer has closed.
      return False
    return True

  @messages.handler(priority=messages.Priority.CRITICAL)
  def on_viewer_init(self, event: plugin.ViewerInitEvent) -> None:
    viewer = event.viewer
    port = getattr(viewer, 'port', 0)
    if port:
      self._daemon_state.set_viewer_http_port(int(port))

    def _count_viewers() -> int:
      web_srv = getattr(viewer, '_web_server', None)
      if web_srv is not None:
        cnt = getattr(web_srv, 'viewer_count', None)
        if cnt is not None:
          return int(cnt)
      return 0

    self._daemon_state.set_viewer_client_count_fn(_count_viewers)

  @messages.handler(priority=messages.Priority.CRITICAL)
  def on_app_init(self, event: studio_app.InitEvent) -> None:
    self._app = event.app
    if self._compact_ui and hasattr(event.app, 'config'):
      event.app.config.show_options = False
      event.app.config.show_inspector = False

  @messages.handler(priority=messages.Priority.LIBRARY)
  def on_build_gui(self, event: messages.BuildGuiEvent) -> None:
    del event
    now_mono = time.monotonic()
    if now_mono - self._last_gui_touch_mono >= 1.0:
      self._last_gui_touch_mono = now_mono
      self._daemon_state.touch_activity()
    selected_body = -1
    history_idx = 0
    history_size = 0
    head_time = 0.0
    if self._app is not None:
      ux_state = getattr(self._app, 'ux_state', None)
      if ux_state is not None:
        selected_body = int(getattr(ux_state, 'selected_body_id', -1))
        history_idx = int(getattr(ux_state, 'history_index', 0))
        history_size = int(getattr(ux_state, 'history_size', 0))
        head_time = float(getattr(ux_state, 'sim_head_time', 0.0))
      self._daemon_update_ui(
          selected_body, history_idx, history_size, head_time
      )

  def _daemon_update_ui(
      self,
      selected_body: int,
      history_idx: int,
      history_size: int,
      head_time: float,
  ) -> None:
    key = (selected_body, history_idx, history_size, round(head_time, 3))
    if key == self._last_ui_key:
      return
    self._last_ui_key = key
    self._daemon_state.update_ui_metadata(
        selected_body, history_idx, history_size, head_time
    )
