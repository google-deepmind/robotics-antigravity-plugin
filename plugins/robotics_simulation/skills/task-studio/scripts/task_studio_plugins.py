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
"""Composable MuJoCo Studio plugins for interactive task validation.

Defines `TaskStudioSimPlugin` and `TaskStudioViewerPlugin` directly in this
module so they can be composed onto any MuJoCo Studio scene via `--plugins`
or passed in Python via `plugins=[...]`.
"""

from __future__ import annotations

from collections.abc import Mapping
import contextlib
import copy
import logging
import math
import os
import pathlib
import sys
import textwrap
import time
from typing import Any
import zlib

# Allow loading via `plugin.load_plugins([path])` or standalone imports without
# requiring a dotted package path across hyphenated skill folders.
_SCRIPTS_DIR = os.path.dirname(os.path.abspath(__file__))
if _SCRIPTS_DIR not in sys.path:
  sys.path.insert(0, _SCRIPTS_DIR)

import mujoco  # pylint: disable=g-import-not-at-top
from mujoco.studio import messages  # pylint: disable=g-import-not-at-top
from mujoco.studio import plugin  # pylint: disable=g-import-not-at-top
from mujoco.studio import sim  # pylint: disable=g-import-not-at-top
from mujoco.studio import ux  # pylint: disable=g-import-not-at-top
from mujoco.studio import viewer_utils  # pylint: disable=g-import-not-at-top
from mujoco.studio.app import plugins as app_plugins  # pylint: disable=g-import-not-at-top
import numpy as np  # pylint: disable=g-import-not-at-top
import task_core  # pylint: disable=g-import-not-at-top
import task_messages  # pylint: disable=g-import-not-at-top

imgui = app_plugins.imgui
logger = logging.getLogger(__name__)


def _view_camera(
    model: mujoco.MjModel,
    data: mujoco.MjData,
    camera: mujoco.MjvCamera,
    aspect: float,
) -> Any:
  """Derives the GL camera, falling back to mjv_camera2GLCamera."""
  view_camera_fn = getattr(ux, 'view_camera', None)
  if callable(view_camera_fn):
    return view_camera_fn(model, data, camera, aspect)
  return mujoco.mjv_camera2GLCamera(model, data, camera)


def _pick_scene(
    model: mujoco.MjModel,
    data: mujoco.MjData,
    camera: mujoco.MjvCamera,
    gl_cam: Any,
    mouse_x: float,
    mouse_y: float,
    aspect: float,
    vis_options: mujoco.MjvOption,
    tol: float,
) -> Any:
  """Picks a body under the cursor across MuJoCo 4.0 and 4.1+ ux.Pick APIs."""
  if mujoco.mj_version() >= 4_001_000:  # compat(mujoco<4.1.0)
    return ux.Pick(
        model, data, gl_cam, mouse_x, mouse_y, aspect, vis_options, tol
    )
  return ux.Pick(model, data, camera, mouse_x, mouse_y, aspect, vis_options)


def _move_perturb(
    model: mujoco.MjModel,
    data: mujoco.MjData,
    camera: mujoco.MjvCamera,
    perturb: mujoco.MjvPerturb,
    action: int,
    mouse_dx: float,
    mouse_dy: float,
    aspect: float,
) -> None:
  """Applies a perturbation move across MuJoCo 4.0 and 4.1+ ux.MovePerturb."""
  if mujoco.mj_version() >= 4_001_000:  # compat(mujoco<4.1.0)
    ux.MovePerturb(
        model, data, camera, perturb, action, mouse_dx, mouse_dy, aspect
    )
  else:
    ux.MovePerturb(model, data, camera, perturb, action, mouse_dx, mouse_dy)


def _touch_pick_tolerance(scene_h: float) -> float:
  """Returns normalized touch pick tolerance, or 0 on desktop / older wheels."""
  is_touch = getattr(ux, 'is_touch_screen', None)
  touch_px = getattr(ux, 'TOUCH_PICK_TOLERANCE_PX', 0.0)
  if callable(is_touch) and is_touch():
    return float(touch_px) / scene_h
  return 0.0


_PRIMITIVE_GEOM_TYPES = frozenset({
    int(mujoco.mjtGeom.mjGEOM_SPHERE),
    int(mujoco.mjtGeom.mjGEOM_CAPSULE),
    int(mujoco.mjtGeom.mjGEOM_ELLIPSOID),
    int(mujoco.mjtGeom.mjGEOM_CYLINDER),
    int(mujoco.mjtGeom.mjGEOM_BOX),
})

_COLLISION_MODES = (
    (0, 'Off', 'Show normal scene visuals.'),
    (1, 'Hulls', 'Show collision hulls only, hiding visual-only geoms.'),
    (2, 'Overlay', 'Overlay collision hulls on translucent visuals.'),
)
_PHYSICS_MODES = (
    (
        0,
        'Paused',
        (
            'Pause physics stepping for kinematic posing (dragged objects and'
            ' drawers ignore contacts while paused).'
        ),
    ),
    (
        1,
        'Running',
        'Run normal scene physics with model gravity, springs, and viscosity.',
    ),
    (
        2,
        'Posing',
        (
            'Viscous posing mode: runs physics with gravity and passive springs'
            ' disabled and air damping added so stacks of bowls or trays full'
            ' of objects stay together while dragged.'
        ),
    ),
)
_VISCOUS_POSE_VISCOSITY = 10.0
_HOVER_PICK_INTERVAL_SEC = 0.05
_PUSH_DIRECTION_MODES = (
    (0, 'Rand', 'Random horizontal perturbation with slight lift.'),
    (1, '+X', 'Push along world +X axis.'),
    (2, '-X', 'Push along world -X axis.'),
    (3, '+Y', 'Push along world +Y axis.'),
    (4, '-Y', 'Push along world -Y axis.'),
    (5, '+Z', 'Lift along world +Z axis.'),
)
_PUSH_AXIS_VECTORS: dict[int, tuple[float, float, float]] = {
    1: (1.0, 0.0, 0.0),
    2: (-1.0, 0.0, 0.0),
    3: (0.0, 1.0, 0.0),
    4: (0.0, -1.0, 0.0),
    5: (0.0, 0.0, 1.0),
}
_GOLDEN_ANGLE_RAD = 2.399963229728653
_MAX_PLUGIN_EXTRA_GEOMS = 256
_SPEC_POLL_INTERVAL_SEC = 0.5
_SNAPSHOT_PUBLISH_INTERVAL_SEC = 0.05
_KEYFRAME_MOVE_CLEAR_THRESHOLD = 5e-3
_TOAST_DURATION_SEC = 4.5
_TOAST_FADE_SEC = 0.8
_ICON_FA_ELLIPSIS_V = '\uf142'


def _wrap_tooltip(text: str, width: int = 36) -> str:
  """Wraps tooltip paragraphs to a compact aspect ratio."""
  lines = [
      textwrap.fill(para.strip(), width=width) if para.strip() else ''
      for para in text.splitlines()
  ]
  return '\n'.join(lines)


def _text_disabled_wrapped(text: str) -> None:
  """Renders wrapped muted text (ImGui TextDisabled does not wrap)."""
  imgui.PushStyleColor(
      int(imgui.Col.Text),
      imgui.GetStyleColorVec4(int(imgui.Col.TextDisabled)),
  )
  try:
    imgui.TextWrapped(text)
  finally:
    imgui.PopStyleColor()


def _set_item_tooltip(text: str, *, allow_disabled: bool = False) -> None:
  """Shows a wrapped item tooltip, optionally when the item is disabled."""
  flags = int(imgui.HoveredFlags.ForTooltip)
  if allow_disabled:
    flags |= int(imgui.HoveredFlags.AllowWhenDisabled)
  if imgui.IsItemHovered(flags):
    imgui.SetTooltip(_wrap_tooltip(text))


def _equal_option_buttons(
    table_id: str,
    options: tuple[tuple[int, str, str], ...],
    current_idx: int,
    id_prefix: str,
    active_text_col: tuple[float, float, float, float],
) -> int | None:
  """Renders a 0-gap, full-width segmented control for 2+ sibling options."""
  table_flags = (
      int(imgui.TableFlags.SizingStretchSame)
      | int(imgui.TableFlags.NoPadOuterX)
      | int(imgui.TableFlags.NoPadInnerX)
  )
  style = imgui.GetStyle()
  rounding = float(getattr(style, 'FrameRounding', 4.0))
  border_sz = float(getattr(style, 'FrameBorderSize', 1.0))
  frame_h = float(imgui.GetFrameHeight())
  n_opts = len(options)
  clicked_idx: int | None = None
  imgui.PushStyleVar(int(imgui.StyleVar.CellPadding), imgui.Vec2(0.0, 0.0))
  try:
    if imgui.BeginTable(table_id, n_opts, table_flags):
      try:
        for idx, _, _ in options:
          imgui.TableSetupColumn(
              f'##{id_prefix}_col_{idx}',
              int(imgui.TableColumnFlags.WidthStretch),
              1.0,
          )
        imgui.TableNextRow()
        dl = imgui.GetWindowDrawList()
        for pos_idx, (idx, label, tip) in enumerate(options):
          imgui.TableNextColumn()
          avail_w = max(1.0, float(imgui.GetContentRegionAvail().x))
          pos = imgui.GetCursorScreenPos()
          clicked = imgui.InvisibleButton(
              f'{label}###{id_prefix}_{idx}', imgui.Vec2(avail_w, frame_h)
          )
          hovered = imgui.IsItemHovered()
          is_active = current_idx == idx

          if n_opts == 1:
            corners = int(imgui.DrawFlags.RoundCornersAll)
          elif pos_idx == 0:
            corners = int(imgui.DrawFlags.RoundCornersLeft)
          elif pos_idx == n_opts - 1:
            corners = int(imgui.DrawFlags.RoundCornersRight)
          else:
            corners = int(imgui.DrawFlags.RoundCornersNone)

          # Overlap the shared vertical border so adjacent segments share one
          # crisp 1 px hairline with zero gap.
          overlap = border_sz if (pos_idx > 0 and border_sz > 0.0) else 0.0
          p_min = imgui.Vec2(float(pos.x) - overlap, float(pos.y))
          p_max = imgui.Vec2(float(pos.x) + avail_w, float(pos.y) + frame_h)

          if is_active:
            bg_col = imgui.GetColorU32(imgui.Col.ButtonActive)
          elif hovered:
            bg_col = imgui.GetColorU32(imgui.Col.ButtonHovered)
          else:
            bg_col = imgui.GetColorU32(imgui.Col.Button)
          dl.AddRectFilled(
              p_min, p_max, bg_col, rounding=rounding, flags=corners
          )
          if border_sz > 0.0:
            dl.AddRect(
                p_min,
                p_max,
                imgui.GetColorU32(imgui.Col.Border),
                rounding=rounding,
                thickness=border_sz,
                flags=corners,
            )

          lbl_sz = imgui.CalcTextSize(label)
          text_pos = imgui.Vec2(
              float(pos.x) + (avail_w - float(lbl_sz.x)) * 0.5,
              float(pos.y) + (frame_h - float(lbl_sz.y)) * 0.5,
          )
          text_col = (
              imgui.GetColorU32(active_text_col)
              if is_active
              else imgui.GetColorU32(imgui.Col.Text)
          )
          dl.AddText(text_pos, text_col, label)
          imgui.SetItemTooltip(_wrap_tooltip(tip))
          if clicked:
            clicked_idx = idx
      finally:
        imgui.EndTable()
  finally:
    imgui.PopStyleVar()
  return clicked_idx


@contextlib.contextmanager
def _section_card(
    child_id: str,
    title: str,
    colors: Mapping[str, tuple[float, float, float, float]],
    *,
    summary: str = '',
    summary_color: tuple[float, float, float, float] | None = None,
    default_open: bool = True,
):
  """Renders a rounded bordered section card with a flat fold header."""
  normal_border = imgui.GetStyleColorVec4(int(imgui.Col.Border))
  normal_child_bg = imgui.GetStyleColorVec4(int(imgui.Col.ChildBg))
  card_child_flags = int(imgui.ChildFlags.Borders) | int(
      imgui.ChildFlags.AutoResizeY
  )
  card_win_flags = int(imgui.WindowFlags.NoScrollbar) | int(
      imgui.WindowFlags.NoScrollWithMouse
  )
  imgui.PushStyleVar(int(imgui.StyleVar.ChildRounding), 6.0)
  imgui.PushStyleVar(int(imgui.StyleVar.ChildBorderSize), 1.0)
  imgui.PushStyleVar(int(imgui.StyleVar.WindowPadding), imgui.Vec2(8.0, 8.0))
  imgui.PushStyleColor(int(imgui.Col.ChildBg), colors['section_bg'])
  imgui.PushStyleColor(int(imgui.Col.Border), colors['section_border'])
  try:
    visible = imgui.BeginChild(
        child_id, imgui.Vec2(0.0, 0.0), card_child_flags, card_win_flags
    )
    try:
      if not visible:
        yield False
      else:
        imgui.PushStyleColor(int(imgui.Col.Border), normal_border)
        imgui.PushStyleColor(int(imgui.Col.ChildBg), normal_child_bg)
        try:
          hdr_flags = (
              int(imgui.TreeNodeFlags.DefaultOpen) if default_open else 0
          )
          imgui.PushStyleColor(
              int(imgui.Col.Header), imgui.Vec4(0.0, 0.0, 0.0, 0.0)
          )
          imgui.PushStyleColor(
              int(imgui.Col.HeaderHovered), colors['section_header_hover']
          )
          imgui.PushStyleColor(
              int(imgui.Col.HeaderActive), colors['section_header_active']
          )
          try:
            is_open = bool(imgui.CollapsingHeader(title, hdr_flags))
          finally:
            imgui.PopStyleColor(3)
          if imgui.IsItemHovered():
            imgui.SetMouseCursor(int(imgui.MouseCursor.Hand))
          if summary:
            r_min = imgui.GetItemRectMin()
            r_max = imgui.GetItemRectMax()
            txt_sz = imgui.CalcTextSize(summary)
            tx = max(float(r_min.x), float(r_max.x) - float(txt_sz.x) - 4.0)
            ty = float(r_min.y) + 0.5 * (
                (float(r_max.y) - float(r_min.y)) - float(txt_sz.y)
            )
            if summary_color is not None:
              col_u32 = imgui.GetColorU32(summary_color)
            else:
              col_u32 = imgui.GetColorU32(imgui.Col.TextDisabled)
            imgui.GetWindowDrawList().AddText(
                imgui.Vec2(tx, ty), col_u32, summary
            )
          if is_open:
            imgui.Spacing()
          yield is_open
        finally:
          imgui.PopStyleColor(2)
    finally:
      imgui.EndChild()
  finally:
    imgui.PopStyleColor(2)
    imgui.PopStyleVar(3)


def _format_body_mass_label(
    model: mujoco.MjModel | None, body_name: str
) -> str:
  """Formats a movable body label with mass (e.g. 'medium_bowl (90 g)')."""
  if model is None:
    return body_name
  bid = task_core.resolve_body_id(model, body_name)
  if bid <= 0:
    return body_name
  subtree = float(model.body_subtreemass[bid])
  mass_kg = subtree if subtree > 0.0 else float(model.body_mass[bid])
  if mass_kg <= 0.0:
    return body_name
  if mass_kg < 1.0:
    return f'{body_name} ({round(mass_kg * 1000.0):d} g)'
  return f'{body_name} ({mass_kg:.2f} kg)'


class TaskStudioSimPlugin(plugin.SimPlugin):
  """Sim-side plugin evaluating declarative task predicates and actions."""

  _keyframe_qpos: np.ndarray | None = None
  _is_paused: bool = False
  _drag_joint_id: int = -1
  _drag_joint_target: float = 0.0
  _obb_cache: dict[int, Any] | None = None

  def __init__(self, spec_path: str = '', variant_id: str = '') -> None:
    self._explicit_spec_path = spec_path
    self._variant_id = variant_id
    self._spec_path: pathlib.Path | None = None
    self._spec_mtime: float = -1.0
    self._spec_revision: int = 0
    self._spec: dict[str, Any] | None = None
    self._load_error: str = ''
    self._obb_cache: dict[int, Any] = {}
    self._movable_bodies: tuple[str, ...] = ()
    self._active_keyframe_index: int = -1
    self._keyframe_qpos: np.ndarray | None = None
    self._is_paused: bool = False
    self._drag_joint_id: int = -1
    self._drag_joint_target: float = 0.0
    self._last_poll_mono: float = 0.0
    self._last_publish_mono: float = 0.0
    self._last_pass_signature: tuple[int, int, int, int, bool] = (
        -1,
        -1,
        -1,
        -1,
        False,
    )
    self._push_body_id: int = -1
    self._push_force: np.ndarray = np.zeros(3, dtype=np.float64)
    self._push_remaining_sec: float = 0.0

  def _clear_push(self, data: mujoco.MjData | None = None) -> None:
    if data is not None and 0 < self._push_body_id < data.xfrc_applied.shape[0]:
      data.xfrc_applied[self._push_body_id, :3] = 0.0
    self._push_body_id = -1
    self._push_force[:] = 0.0
    self._push_remaining_sec = 0.0

  def _clear_joint_drag(
      self,
      model: mujoco.MjModel | None = None,
      data: mujoco.MjData | None = None,
  ) -> None:
    if (
        model is not None
        and data is not None
        and 0 <= self._drag_joint_id < model.njnt
    ):
      dof_adr = int(model.jnt_dofadr[self._drag_joint_id])
      if 0 <= dof_adr < data.qfrc_applied.shape[0]:
        data.qfrc_applied[dof_adr] = 0.0
    self._drag_joint_id = -1
    self._drag_joint_target = 0.0

  def _ready_model_data(
      self,
  ) -> tuple[mujoco.MjModel, mujoco.MjData] | None:
    """Returns `(model, data)` when the handle and model are initialized."""
    if self._handle is None:
      return None
    model = self.handle.model
    data = self.handle.data
    if model is None or data is None:
      return None
    return model, data

  def _apply_joint_drag_force(
      self, model: mujoco.MjModel, data: mujoco.MjData
  ) -> None:
    """Applies a critically-damped PD force/torque to the dragged 1-DoF joint."""
    jid = self._drag_joint_id
    if not (0 <= jid < model.njnt):
      return
    dof_adr = int(model.jnt_dofadr[jid])
    qpos_adr = int(model.jnt_qposadr[jid])
    if not (0 <= dof_adr < model.nv and 0 <= qpos_adr < model.nq):
      return
    q_err = self._drag_joint_target - float(data.qpos[qpos_adr])
    q_vel = float(data.qvel[dof_adr])
    inv_w = max(float(model.dof_invweight0[dof_adr]), 1e-4)
    m_eff = 1.0 / inv_w
    damping = float(model.dof_damping[dof_adr])
    friction = float(model.dof_frictionloss[dof_adr])
    omega = 25.0
    kp = max(m_eff * omega * omega, damping * 14.0, 20.0)
    kd = max(0.0, 2.0 * m_eff * omega - damping)
    is_slide = int(model.jnt_type[jid]) == int(mujoco.mjtJoint.mjJNT_SLIDE)
    f_cap = min(
        80.0 if is_slide else 25.0,
        max(
            35.0 if is_slide else 12.0,
            10.0 * friction + (30.0 if is_slide else 10.0) * m_eff,
        ),
    )
    data.qfrc_applied[dof_adr] = float(
        np.clip(kp * q_err - kd * q_vel, -f_cap, f_cap)
    )

  def _load_spec_from_disk(
      self, *, model_path: str = '', explicit_path: str = ''
  ) -> None:
    resolved = task_core.find_task_spec(
        model_path=model_path,
        workspace_dir=os.environ.get('MUJOCO_STUDIO_WORKSPACE_DIR', ''),
        env_override=explicit_path or self._explicit_spec_path,
    )
    self._spec_path = resolved
    self._load_error = ''
    if resolved is None:
      self._spec = None
      self._spec_mtime = -1.0
      return
    try:
      self._spec = task_core.load_task_spec(
          resolved, variant_id=self._variant_id
      )
      self._spec_mtime = resolved.stat().st_mtime
      self._spec_revision += 1
    except (OSError, ValueError) as exc:
      logger.warning('Failed to load task spec %s: %s', resolved, exc)
      self._spec = None
      self._load_error = f'Failed to load {resolved.name}: {exc}'
      self._spec_revision += 1

  def _maybe_reload_spec(self) -> bool:
    # Note: Subscribe to Studio's file watcher once it
    # supports non-Python sidecar files like task_spec.json.
    now = time.monotonic()
    if now - self._last_poll_mono < _SPEC_POLL_INTERVAL_SEC:
      return False
    self._last_poll_mono = now
    if self._spec_path is None:
      return False
    try:
      mtime = self._spec_path.stat().st_mtime
    except OSError:
      return False
    if mtime != self._spec_mtime:
      self._load_spec_from_disk(explicit_path=str(self._spec_path))
      return True
    return False

  def _build_snapshot(
      self, model: mujoco.MjModel, data: mujoco.MjData
  ) -> task_messages.TaskStatusSnapshot:
    push_bid = self._push_body_id if self._push_remaining_sec > 0.0 else -1
    if push_bid > 0:
      push_force = (
          float(self._push_force[0]),
          float(self._push_force[1]),
          float(self._push_force[2]),
      )
    else:
      push_force = (0.0, 0.0, 0.0)
    if self._spec is None:
      return task_messages.TaskStatusSnapshot(
          spec_path=str(self._spec_path or ''),
          spec_revision=self._spec_revision,
          movable_bodies=self._movable_bodies,
          active_push_body_id=push_bid,
          active_push_force=push_force,
          is_paused=self._is_paused,
          error=self._load_error,
      )
    if self._obb_cache is None:
      self._obb_cache = {}
    ev = task_core.evaluate_predicates(
        model, data, self._spec, obb_cache=self._obb_cache
    )
    preds = tuple(
        task_messages.PredicateStatus(
            id=p['id'],
            description=p['description'],
            passed=p['passed'],
            progress=p['progress'],
            telemetry=p['telemetry'],
        )
        for p in ev['predicates']
    )
    keyframes = [kf for kf in self._spec['keyframes'] if isinstance(kf, dict)]
    return task_messages.TaskStatusSnapshot(
        spec_path=str(self._spec_path or ''),
        task_name=self._spec['task'],
        variant_id=self._spec['variant_id'],
        instruction=self._spec['instruction'],
        spec_revision=self._spec_revision,
        passed_count=ev['passed_count'],
        total_count=ev['total_count'],
        binary_progress=ev['binary_progress'],
        smooth_progress=ev['smooth_progress'],
        predicates=preds,
        movable_bodies=self._movable_bodies,
        keyframe_labels=tuple(
            str(kf.get('label') or kf.get('id') or f'Keyframe {i}')
            for i, kf in enumerate(keyframes)
        ),
        keyframe_feasible=tuple(
            bool(kf.get('feasible', True)) for kf in keyframes
        ),
        active_keyframe_index=self._active_keyframe_index,
        active_push_body_id=push_bid,
        active_push_force=push_force,
        is_paused=self._is_paused,
        error=self._load_error,
    )

  def _publish_snapshot(
      self, model: mujoco.MjModel, data: mujoco.MjData, *, force: bool = False
  ) -> None:
    snap = self._build_snapshot(model, data)
    now = time.monotonic()
    sig = (
        snap.passed_count,
        snap.total_count,
        snap.active_push_body_id,
        snap.active_keyframe_index,
        snap.is_paused,
    )
    if (
        force
        or sig != self._last_pass_signature
        or now - self._last_publish_mono >= _SNAPSHOT_PUBLISH_INTERVAL_SEC
    ):
      self._last_pass_signature = sig
      self._last_publish_mono = now
      self.handle.send_to_viewer(snap)

  @messages.handler
  def on_post_model(self, event: messages.PostModelEvent) -> None:
    self._clear_push(event.data)
    self._clear_joint_drag(event.model, event.data)
    self._active_keyframe_index = -1
    self._keyframe_qpos = None
    self._obb_cache = {}
    self._movable_bodies = tuple(task_core.list_movable_bodies(event.model))
    self._load_spec_from_disk(model_path=event.path)
    self._publish_snapshot(event.model, event.data, force=True)

  @messages.handler
  def on_reset(self, event: messages.ResetEvent) -> None:
    del event
    self._active_keyframe_index = -1
    self._keyframe_qpos = None
    ready = self._ready_model_data()
    if ready is None:
      self._clear_push(None)
      self._clear_joint_drag(None, None)
      return
    model, data = ready
    self._clear_push(data)
    self._clear_joint_drag(model, data)
    self._publish_snapshot(model, data, force=True)

  @messages.handler
  def on_pre_step(self, event: messages.PreStepEvent) -> None:
    if self._maybe_reload_spec():
      self._publish_snapshot(event.model, event.data, force=True)
    if (
        self._push_remaining_sec > 0.0
        and 0 < self._push_body_id < event.model.nbody
    ):
      event.data.xfrc_applied[self._push_body_id, :3] = self._push_force
    if self._drag_joint_id >= 0 and not self._is_paused:
      self._apply_joint_drag_force(event.model, event.data)

  @messages.handler
  def on_post_step(self, event: messages.PostStepEvent) -> None:
    if (
        self._push_remaining_sec > 0.0
        and 0 < self._push_body_id < event.model.nbody
    ):
      self._push_remaining_sec -= max(float(event.model.opt.timestep), 1e-4)
      if self._push_remaining_sec <= 0.0:
        self._clear_push(event.data)
    # Clear the active keyframe highlight once any joint or free body moves
    # away from the applied keyframe (via 3D drag, joint sliders, or physics).
    if (
        self._active_keyframe_index >= 0
        and self._keyframe_qpos is not None
        and event.data.qpos.size > 0
        and self._keyframe_qpos.shape == event.data.qpos.shape
        and float(np.max(np.abs(event.data.qpos - self._keyframe_qpos)))
        > _KEYFRAME_MOVE_CLEAR_THRESHOLD
    ):
      self._active_keyframe_index = -1
      self._keyframe_qpos = None
    self._publish_snapshot(event.model, event.data, force=False)

  @messages.handler
  def on_apply_goal(self, event: task_messages.ApplyGoalEvent) -> None:
    del event
    ready = self._ready_model_data()
    if self._spec is None or ready is None:
      return
    model, data = ready
    self._clear_push(data)
    self._clear_joint_drag(model, data)
    task_core.apply_goal_state(model, data, self._spec)
    self._active_keyframe_index = -1
    self._keyframe_qpos = None
    self._publish_snapshot(model, data, force=True)

  @messages.handler
  def on_align_predicate(
      self, event: task_messages.AlignPredicateEvent
  ) -> None:
    ready = self._ready_model_data()
    if self._spec is None or ready is None:
      return
    model, data = ready
    for pred in self._spec['predicates']:
      if pred['id'] == event.predicate_id:
        self._clear_push(data)
        self._clear_joint_drag(model, data)
        task_core.apply_predicate_align(model, data, pred)
        self._active_keyframe_index = -1
        self._keyframe_qpos = None
        self._publish_snapshot(model, data, force=True)
        return

  @messages.handler
  def on_apply_keyframe(self, event: task_messages.ApplyKeyframeEvent) -> None:
    ready = self._ready_model_data()
    if self._spec is None or ready is None:
      return
    model, data = ready
    keyframes = self._spec['keyframes']
    if not 0 <= event.index < len(keyframes):
      return
    self._clear_push(data)
    self._clear_joint_drag(model, data)
    task_core.apply_keyframe(model, data, keyframes[event.index])
    self._active_keyframe_index = int(event.index)
    self._keyframe_qpos = np.array(data.qpos, dtype=np.float64)
    if event.pause:
      self.handle.dispatch(
          messages.RequestPauseEvent(pause_state=sim.PauseState.NORMAL_PAUSED)
      )
    self._publish_snapshot(model, data, force=True)

  @messages.handler
  def on_push_body(self, event: task_messages.PushBodyEvent) -> None:
    ready = self._ready_model_data()
    if ready is None:
      return
    model, data = ready
    bid = task_core.resolve_body_id(model, event.body_name)
    if bid <= 0:
      return
    self._clear_push(data)
    self._clear_joint_drag(model, data)
    self._active_keyframe_index = -1
    self._keyframe_qpos = None
    self._push_body_id = bid
    self._push_force = np.asarray(event.force_n[:3], dtype=np.float64)
    self._push_remaining_sec = max(
        float(event.duration_sec), float(model.opt.timestep)
    )
    # Unpause automatically so force perturbations give immediate feedback.
    self.handle.dispatch(
        messages.RequestPauseEvent(pause_state=sim.PauseState.UNPAUSED)
    )
    self._publish_snapshot(model, data, force=True)

  @messages.handler
  def on_drag_joint(self, event: task_messages.DragJointEvent) -> None:
    ready = self._ready_model_data()
    if ready is None:
      return
    model, data = ready
    if not event.active or not (0 <= event.joint_id < model.njnt):
      self._clear_joint_drag(model, data)
      return
    jid = int(event.joint_id)
    if self._drag_joint_id >= 0 and self._drag_joint_id != jid:
      self._clear_joint_drag(model, data)
    qpos_adr = int(model.jnt_qposadr[jid])
    dof_adr = int(model.jnt_dofadr[jid])
    target_q = float(event.target_q)
    if bool(model.jnt_limited[jid]):
      lo, hi = float(model.jnt_range[jid, 0]), float(model.jnt_range[jid, 1])
      target_q = max(lo, min(hi, target_q))
    self._active_keyframe_index = -1
    self._keyframe_qpos = None
    if self._is_paused:
      # Kinematic edit while paused: touch only this joint's qpos/qvel.
      self._clear_joint_drag(model, data)
      data.qpos[qpos_adr] = target_q
      if 0 <= dof_adr < data.qvel.shape[0]:
        data.qvel[dof_adr] = 0.0
      mujoco.mj_forward(model, data)
      self._publish_snapshot(model, data, force=True)
    else:
      self._drag_joint_id = jid
      self._drag_joint_target = target_q
      self._apply_joint_drag_force(model, data)

  @messages.handler
  def on_reload_spec(self, event: task_messages.ReloadTaskSpecEvent) -> None:
    del event
    model_path = self.handle.model_path if self._handle is not None else ''
    self._load_spec_from_disk(model_path=model_path)
    ready = self._ready_model_data()
    if ready is not None:
      self._publish_snapshot(ready[0], ready[1], force=True)

  @messages.handler
  def on_step_control(self, event: messages.StepControlSnapshot) -> None:
    paused = event.pause_state != sim.PauseState.UNPAUSED
    if paused != self._is_paused:
      self._is_paused = paused
      ready = self._ready_model_data()
      if paused:
        if ready is not None:
          self._clear_joint_drag(ready[0], ready[1])
        else:
          self._clear_joint_drag(None, None)
      if ready is not None:
        self._publish_snapshot(ready[0], ready[1], force=True)

  @messages.handler
  def on_request_pause(self, event: messages.RequestPauseEvent) -> None:
    paused = event.pause_state != sim.PauseState.UNPAUSED
    if paused != self._is_paused:
      self._is_paused = paused
      ready = self._ready_model_data()
      if paused:
        if ready is not None:
          self._clear_joint_drag(ready[0], ready[1])
        else:
          self._clear_joint_drag(None, None)
      if ready is not None:
        self._publish_snapshot(ready[0], ready[1], force=True)

  @messages.handler
  def on_hot_reload(self, event: messages.HotReloadEvent) -> None:
    if self in event.plugins:
      ready = self._ready_model_data()
      if ready is not None:
        self._publish_snapshot(ready[0], ready[1], force=True)


class TaskStudioViewerPlugin(plugin.ViewerPlugin):
  """Viewer-side ImGui panel, 3D predicate overlays, and keyframe gallery."""

  # Class-level defaults keep newly added fields visible across hot reloads
  # where the existing plugin instance is preserved without re-running __init__.
  _hovered_pred_id: str | None = None
  _hovered_kf_index: int = -1
  _keyframe_nav_active: bool = False
  _pending_active_kf_index: int = -1
  _scroll_to_kf_index: int = -1
  _keyframes_floating_hud: bool = True
  _pause_on_keyframe: bool = True
  _task_win_rect: tuple[float, float, float, float] | None = None
  _push_force_n: float = 5.0
  _push_rand_step: int = 0
  _last_perturb_select: int = 0
  _applied_initial_camera: bool = False
  _show_action_toast: bool = True
  _toast_text: str = ''
  _toast_until_mono: float = 0.0
  _keyframes_hud_top_y: float | None = None
  _direct_drag_enabled: bool = True
  _app: Any = None
  _is_paused_fallback: bool = False
  _drag_mode: str = ''
  _drag_body_id: int = 0
  _drag_body_name: str = ''
  _drag_artic: dict[str, Any] | None = None
  _drag_last_hover_pick_mono: float = 0.0
  _drag_hover_pickable: bool = False

  def __init__(
      self,
      spec_path: str = '',
      variant_id: str = '',
      *,
      show_keyframes: bool = True,
      default_ghost_samples: int = 24,
  ) -> None:
    self._explicit_spec_path = spec_path
    self._variant_id = variant_id
    self.show_keyframes = show_keyframes
    self._ghost_samples = max(0, int(default_ghost_samples))
    self._sample_seed = 0

    self._snapshot = task_messages.TaskStatusSnapshot()
    self._spec: dict[str, Any] | None = None
    self._loaded_spec_path: str = ''
    self._loaded_spec_revision: int = -1

    self._selected_pred_id: str | None = None
    self._hovered_pred_id: str | None = None
    self._hovered_kf_index: int = -1
    self._keyframes_floating_hud: bool = True
    self._pause_on_keyframe: bool = True
    self._task_win_rect: tuple[float, float, float, float] | None = None
    self._cached_samples_key: tuple[Any, ...] | None = None
    self._cached_rel_samples: dict[str, list[dict[str, Any]]] = {}
    self._body_obbs: dict[int, tuple[np.ndarray, np.ndarray]] = {}
    self._owned_geoms: list[mujoco.MjvGeom] = []

    self._collision_mode: int = 0
    self._vis_snapshot: dict[str, Any] | None = None

    self._push_body_idx: int = 0
    self._push_force_n: float = 5.0
    self._push_rand_step: int = 0
    self._last_perturb_select: int = 0
    self._applied_initial_camera: bool = False
    self._show_action_toast: bool = True
    self._toast_text: str = ''
    self._toast_until_mono: float = 0.0
    self._keyframes_hud_top_y: float | None = None
    self._direct_drag_enabled: bool = True
    self._app: Any = None
    self._is_paused_fallback: bool = False
    self._drag_mode: str = ''
    self._drag_body_id: int = 0
    self._drag_body_name: str = ''
    self._drag_artic: dict[str, Any] | None = None
    self._drag_last_hover_pick_mono: float = 0.0
    self._drag_hover_pickable: bool = False
    self._keyframe_nav_active: bool = False
    self._pending_active_kf_index: int = -1
    self._scroll_to_kf_index: int = -1

    self._thumb_textures: dict[int, tuple[int, int, int]] = {}
    self._thumb_revision: int = -1

    self._task_window_open: bool = True
    self._keyframes_window_open: bool = True

  # -------------------------------------------------------------------------
  # Spec metadata and owned extra_geoms management
  # -------------------------------------------------------------------------

  def _sync_viewer_spec(self, spec_path: str, revision: int) -> None:
    if (
        spec_path == self._loaded_spec_path
        and revision == self._loaded_spec_revision
    ):
      return
    self._loaded_spec_path = spec_path
    self._loaded_spec_revision = revision
    self._cached_samples_key = None
    self._cached_rel_samples = {}
    self._thumb_revision = -1
    target = spec_path or self._explicit_spec_path
    if not target:
      self._spec = None
      return
    try:
      self._spec = task_core.load_task_spec(
          target, variant_id=self._variant_id or self._snapshot.variant_id
      )
    except (OSError, ValueError) as exc:
      logger.debug('Viewer failed to load task spec %s: %s', target, exc)
      self._spec = None
      return
    self._apply_spec_camera_view()

  def _apply_spec_camera_view(self) -> None:
    """Applies the spec's `camera_view` once per loaded model."""
    if (
        self._applied_initial_camera
        or self._viewer is None
        or self._spec is None
    ):
      return
    cam_view = self._spec.get('camera_view')
    if not isinstance(cam_view, dict):
      return
    pos = np.asarray(cam_view['pos'], dtype=np.float64)
    target = np.asarray(cam_view['target'], dtype=np.float64)
    diff = target - pos
    dist = float(np.linalg.norm(diff))
    if dist <= 1e-6:
      return
    fwd = diff / dist
    elevation = float(
        np.clip(
            math.degrees(math.asin(float(np.clip(fwd[2], -1.0, 1.0)))),
            -89.0,
            89.0,
        )
    )
    horiz = math.hypot(float(fwd[0]), float(fwd[1]))
    azimuth = (
        math.degrees(math.atan2(float(fwd[1]), float(fwd[0])))
        if horiz > 1e-9
        else 90.0
    )
    cam = self.viewer.camera
    cam.type = int(mujoco.mjtCamera.mjCAMERA_FREE)
    cam.lookat[:] = target
    cam.distance = dist
    cam.azimuth = azimuth
    cam.elevation = elevation
    self._applied_initial_camera = True

  def _find_spec_predicate(self, pred_id: str) -> dict[str, Any] | None:
    if self._spec is None:
      return None
    for pred in self._spec['predicates']:
      if pred['id'] == pred_id:
        return pred
    return None

  def _remove_owned_geoms(self) -> None:
    if not self._owned_geoms or self._viewer is None:
      self._owned_geoms.clear()
      return
    owned_ids = {id(g) for g in self._owned_geoms}
    self.viewer.extra_geoms[:] = [
        g for g in self.viewer.extra_geoms if id(g) not in owned_ids
    ]
    self._owned_geoms.clear()

  def _add_owned_geom(
      self,
      geom_type: int,
      size: np.ndarray | tuple[float, float, float],
      pos: np.ndarray,
      mat: np.ndarray,
      rgba: tuple[float, float, float, float],
  ) -> None:
    if len(self._owned_geoms) >= _MAX_PLUGIN_EXTRA_GEOMS:
      return
    geom = mujoco.MjvGeom()
    mujoco.mjv_initGeom(
        geom,
        int(geom_type),
        np.asarray(size, dtype=np.float64).reshape(3),
        np.asarray(pos, dtype=np.float64).reshape(3),
        np.asarray(mat, dtype=np.float64).reshape(9),
        np.asarray(rgba, dtype=np.float32).reshape(4),
    )
    self._owned_geoms.append(geom)
    self.viewer.extra_geoms.append(geom)

  def _add_box_overlay(
      self,
      box: task_core.Box3D,
      ref_pos: np.ndarray,
      ref_rot: np.ndarray,
      rgba: tuple[float, float, float, float],
  ) -> None:
    self._add_owned_geom(
        int(mujoco.mjtGeom.mjGEOM_BOX),
        np.maximum(box.half_extents, 0.002),
        ref_pos + ref_rot @ box.center,
        ref_rot,
        rgba,
    )

  def _focus_camera_on_predicate(self, pred: dict[str, Any]) -> None:
    if self._viewer is None or pred['type'] != 'relative_pose':
      return
    ref_bodies = pred.get('reference_bodies') or (pred['reference_body'],)
    tol_box: task_core.Box3D = pred['tolerance_box']
    pts = []
    for rname in ref_bodies:
      ref_pose = task_core.get_body_pose(
          self.viewer.model, self.viewer.data, rname
      )
      if ref_pose is None:
        continue
      rpos, rrot = ref_pose
      pts.append(
          rpos + (task_core._UNIT_CUBE_SIGNS * tol_box.half_extents + tol_box.center) @ rrot.T  # pylint: disable=protected-access
      )
    if not pts:
      return
    all_pts = np.vstack(pts)
    bmin, bmax = all_pts.min(axis=0), all_pts.max(axis=0)
    diag = float(np.linalg.norm(bmax - bmin))
    self.viewer.camera.type = int(mujoco.mjtCamera.mjCAMERA_FREE)
    self.viewer.camera.lookat[:] = 0.5 * (bmin + bmax)
    self.viewer.camera.distance = float(
        np.clip(max(0.45, diag * 2.5), 0.35, 1.8)
    )

  def _notify(self, text: str) -> None:
    """Shows a transient action confirmation pill in the viewport."""
    self._toast_text = text
    self._toast_until_mono = time.monotonic() + _TOAST_DURATION_SEC

  def _is_sim_paused(self) -> bool:
    """Returns whether physics is currently paused."""
    if self._app is not None:
      return (
          self._app.step_control_state.get_pause_state()
          != sim.PauseState.UNPAUSED
      )
    return self._is_paused_fallback

  def _physics_mode_index(self) -> int:
    """Returns active index for Physics: 0=Paused, 1=Running, 2=Viscous."""
    if self._is_sim_paused():
      return 0
    return 2 if self._is_viscous_pose_active() else 1

  def _set_pause_state(self, paused: bool) -> None:
    state = sim.PauseState.NORMAL_PAUSED if paused else sim.PauseState.UNPAUSED
    self._is_paused_fallback = bool(paused)
    if self._app is not None:
      self._app.step_control_state.set_pause_state(state)
    if self._viewer is not None:
      self.viewer.send_to_sim(messages.RequestPauseEvent(pause_state=state))

  def _is_viscous_pose_active(self) -> bool:
    """Matches Studio's Options -> Physics -> Viscous posing mode predicate."""
    if self._viewer is None or self.viewer.model is None:
      return False
    opt = self.viewer.model.opt
    dsbl = int(opt.disableflags)
    return (
        bool(dsbl & int(mujoco.mjtDisableBit.mjDSBL_GRAVITY))
        and bool(dsbl & int(mujoco.mjtDisableBit.mjDSBL_SPRING))
        and float(opt.viscosity) >= _VISCOUS_POSE_VISCOSITY
    )

  def _apply_viscous_opt(self, enabled: bool) -> None:
    if self._viewer is None or self.viewer.model is None:
      return
    enabled = bool(enabled)
    if enabled == self._is_viscous_pose_active():
      return
    opt = self.viewer.model.opt
    mask = int(mujoco.mjtDisableBit.mjDSBL_GRAVITY) | int(
        mujoco.mjtDisableBit.mjDSBL_SPRING
    )
    if enabled:
      opt.disableflags = int(opt.disableflags) | mask
      opt.viscosity = float(opt.viscosity) + _VISCOUS_POSE_VISCOSITY
    else:
      opt.disableflags = int(opt.disableflags) & ~mask
      opt.viscosity = max(0.0, float(opt.viscosity) - _VISCOUS_POSE_VISCOSITY)
    self.viewer.send_to_sim(
        messages.MjOptionSnapshot(opt=copy.deepcopy(self.viewer.model.opt))
    )

  def set_physics_mode(self, mode: int) -> None:
    """Sets Physics mode: 0=Paused, 1=Running (normal), 2=Viscous posing."""
    if self._viewer is None or self.viewer.model is None:
      return
    mode = int(mode)
    if mode == 0:
      if not self._is_sim_paused():
        self._set_pause_state(True)
      self._notify('Physics paused (kinematic posing)')
    elif mode == 1:
      self._apply_viscous_opt(False)
      if self._is_sim_paused():
        self._set_pause_state(False)
      self._notify('Physics running')
    elif mode == 2:
      self._apply_viscous_opt(True)
      if self._is_sim_paused():
        self._set_pause_state(False)
      self._notify('Viscous posing ON (no gravity)')

  def set_viscous_pose(self, enabled: bool) -> None:
    """Toggles Studio's Viscous posing mode and syncs `model.opt` to sim."""
    self.set_physics_mode(2 if enabled else 1)

  def _resolve_draggable_free_body(
      self, model: mujoco.MjModel, body_id: int
  ) -> tuple[int, str] | None:
    """Returns `(body_id, name)` if `body_id` belongs to a free/mocap body."""
    if not (0 < body_id < model.nbody):
      return None
    root_id = int(model.body_rootid[body_id])
    for bid in (body_id, root_id):
      if not (0 < bid < model.nbody):
        continue
      is_mocap = int(model.body_mocapid[bid]) >= 0
      is_free = int(model.body_jntnum[bid]) > 0 and int(
          model.jnt_type[int(model.body_jntadr[bid])]
      ) == int(mujoco.mjtJoint.mjJNT_FREE)
      if is_free or is_mocap:
        bname = (
            mujoco.mj_id2name(model, int(mujoco.mjtObj.mjOBJ_BODY), bid)
            or f'body_{bid}'
        )
        return bid, bname
    return None

  def _format_artic_status(self, artic: dict[str, Any], q_val: float) -> str:
    unit = (
        'm' if artic['jnt_type'] == int(mujoco.mjtJoint.mjJNT_SLIDE) else 'rad'
    )
    range_str = ''
    if artic['limited']:
      lo, hi = artic['range']
      range_str = f' [{lo:.2f}, {hi:.2f}]'
    return f"{artic['body_name']}: {q_val:.3f} {unit}{range_str}"

  def _end_direct_drag(
      self, model: mujoco.MjModel | None, data: mujoco.MjData | None
  ) -> None:
    """Finishes an active direct drag and syncs clean zeroed forces/vels."""
    mode = self._drag_mode
    artic = self._drag_artic
    bname = self._drag_body_name
    bid = self._drag_body_id
    self._drag_mode = ''
    self._drag_artic = None
    self._drag_body_id = 0
    self._drag_body_name = ''
    if self._viewer is None or model is None or data is None:
      return
    if mode == 'free':
      self.viewer.perturb.active = 0
      data.xfrc_applied[:] = 0.0
      viewer_utils.apply_perturb(
          self.viewer, model, data, is_paused=self._is_sim_paused()
      )
      if 0 < bid < model.nbody:
        pos = data.xpos[bid]
        self._notify(
            f'Released {bname} [{pos[0]:.3f}, {pos[1]:.3f}, {pos[2]:.3f}]'
        )
      elif bname:
        self._notify(f'Released {bname}')
    elif mode == 'articulated' and artic is not None:
      self.viewer.send_to_sim(
          task_messages.DragJointEvent(joint_id=artic['joint_id'], active=False)
      )
      q_val = float(data.qpos[artic['qpos_adr']])
      self._notify(f'Released {self._format_artic_status(artic, q_val)}')

  def _status_bar_window(self) -> tuple[float, float, float, float] | None:
    """Returns the viewer status bar rect, or None on older MuJoCo wheels."""
    if self._viewer is None:
      return None
    return getattr(self._viewer, 'status_bar_window', None)

  def _handle_direct_drag(self) -> bool:
    """Trackpad-friendly Cmd/Ctrl+Left-drag for free bodies and 1-DoF joints.

    Returns:
      True on frames where an active direct drag consumes the pointer so stock
      Studio's `App._on_update` does not override it with rotation.
    """
    # Note: Upstream trackpad-friendly single-modifier
    # translation and passive 1-DoF articulated joint dragging into Studio's
    # built-in mouse perturbation controls so this plugin override is unneeded.
    if (
        not self._direct_drag_enabled
        or self._viewer is None
        or self.viewer.model is None
        or self.viewer.data is None
    ):
      if self._drag_mode:
        self._end_direct_drag(
            self.viewer.model if self._viewer is not None else None,
            self.viewer.data if self._viewer is not None else None,
        )
      return False

    model = self.viewer.model
    data = self.viewer.data
    io = imgui.GetIO()
    sb = self._status_bar_window()
    bottom_inset = float(sb[3]) if sb is not None else 0.0
    scene_w = float(io.DisplaySize.x)
    scene_h = float(io.DisplaySize.y) - max(0.0, bottom_inset)
    if scene_w <= 0.0 or scene_h <= 0.0:
      if self._drag_mode:
        self._end_direct_drag(model, data)
      return False

    mouse_x = float(io.MousePos.x) / scene_w
    mouse_y = float(io.MousePos.y) / scene_h
    mouse_dx = float(io.MouseDelta.x) / scene_w
    mouse_dy = float(io.MouseDelta.y) / scene_h
    aspect = scene_w / scene_h
    left_down = bool(imgui.IsMouseDown(imgui.MouseButton.Left))
    left_clicked = bool(imgui.IsMouseClicked(imgui.MouseButton.Left))
    ctrl_held = bool(io.KeyCtrl)

    # 1. End an active drag cleanly on mouse release or modifier release.
    if self._drag_mode and (not left_down or not ctrl_held):
      self._end_direct_drag(model, data)
      return True

    # 2. Continue an active direct drag.
    if self._drag_mode:
      imgui.SetMouseCursor(int(imgui.MouseCursor.ResizeAll))
      if self._drag_mode == 'free':
        perturb = self.viewer.perturb
        if io.KeyShift:
          action = int(mujoco.mjtMouse.mjMOUSE_MOVE_V)
          mode_lbl = 'lift Z'
        else:
          action = int(mujoco.mjtMouse.mjMOUSE_MOVE_H)
          mode_lbl = 'tabletop'
        active_bit = int(mujoco.mjtPertBit.mjPERT_TRANSLATE)
        if perturb.active != active_bit:
          ux.InitPerturb(model, data, self.viewer.camera, perturb, active_bit)
        if mouse_dx != 0.0 or mouse_dy != 0.0:
          _move_perturb(
              model,
              data,
              self.viewer.camera,
              perturb,
              action,
              mouse_dx,
              mouse_dy,
              aspect,
          )
        viewer_utils.apply_perturb(
            self.viewer, model, data, is_paused=self._is_sim_paused()
        )
        self._notify(f'Dragging {self._drag_body_name} ({mode_lbl})')
        return True

      if self._drag_mode == 'articulated' and self._drag_artic is not None:
        artic = self._drag_artic
        gl_cam = _view_camera(model, data, self.viewer.camera, aspect)
        ray_pos, ray_dir = task_core.make_pick_ray(
            gl_cam, mouse_x, mouse_y, aspect
        )
        q_new = task_core.compute_articulated_drag_q(
            jnt_type=artic['jnt_type'],
            start_q=artic['start_q'],
            axis=artic['axis'],
            anchor=artic['anchor'],
            grab_point=artic['grab_point'],
            plane_normal=artic['plane_normal'],
            use_angular_plane=artic['use_angular_plane'],
            ray_pos=ray_pos,
            ray_dir=ray_dir,
            cam_fwd=artic['cam_fwd'],
            limited=artic['limited'],
            q_range=artic['range'],
        )
        if self._is_sim_paused():
          data.qpos[artic['qpos_adr']] = q_new
          dof_adr = artic['dof_adr']
          if 0 <= dof_adr < data.qvel.shape[0]:
            data.qvel[dof_adr] = 0.0
          mujoco.mj_forward(model, data)
        self.viewer.send_to_sim(
            task_messages.DragJointEvent(
                joint_id=artic['joint_id'], target_q=q_new, active=True
            )
        )
        self.viewer.perturb.active = 0
        self._notify(self._format_artic_status(artic, q_new))
        return True

    # 3. Start a drag on Cmd/Ctrl + Left-click, or show grab cursor on hover.
    in_scene = (
        ctrl_held
        and not io.WantCaptureMouse
        and 0.0 <= float(io.MousePos.y) < scene_h
    )
    if not in_scene:
      self._drag_hover_pickable = False
      return False

    tol = _touch_pick_tolerance(scene_h)
    if left_clicked:
      gl_cam = _view_camera(model, data, self.viewer.camera, aspect)
      picked = _pick_scene(
          model,
          data,
          self.viewer.camera,
          gl_cam,
          mouse_x,
          mouse_y,
          aspect,
          self.viewer.vis_options,
          tol,
      )
      if picked.body > 0:
        artic = task_core.find_passive_articulated_joint(
            model, int(picked.body)
        )
        if artic is not None:
          jid = artic['joint_id']
          grab_pt = np.asarray(picked.point, dtype=np.float64)
          axis = np.asarray(data.xaxis[jid], dtype=np.float64).copy()
          anchor = np.asarray(data.xanchor[jid], dtype=np.float64).copy()
          cam_fwd = np.asarray(gl_cam.forward, dtype=np.float64).copy()
          plane_normal, use_angular = task_core.choose_articulated_drag_plane(
              artic['jnt_type'], axis, anchor, grab_pt, cam_fwd
          )
          start_q = float(data.qpos[artic['qpos_adr']])
          self._drag_artic = {
              **artic,
              'start_q': start_q,
              'grab_point': grab_pt,
              'axis': axis,
              'anchor': anchor,
              'cam_fwd': cam_fwd,
              'plane_normal': plane_normal,
              'use_angular_plane': use_angular,
          }
          self._drag_mode = 'articulated'
          self._clear_keyframe_nav()
          self.viewer.perturb.active = 0
          self.viewer.send_to_sim(
              task_messages.DragJointEvent(
                  joint_id=jid, target_q=start_q, active=True
              )
          )
          imgui.SetMouseCursor(int(imgui.MouseCursor.ResizeAll))
          self._notify(self._format_artic_status(artic, start_q))
          return True

        free_hit = self._resolve_draggable_free_body(model, int(picked.body))
        if free_hit is not None:
          _, bname = free_hit
          perturb = self.viewer.perturb
          perturb.select = int(picked.body)
          perturb.flexselect = int(picked.flex)
          perturb.skinselect = int(picked.skin)
          xmat = np.asarray(
              data.xmat[int(picked.body)], dtype=np.float64
          ).reshape(3, 3)
          perturb.localpos = xmat.T @ (
              np.asarray(picked.point, dtype=np.float64)
              - np.asarray(data.xpos[int(picked.body)], dtype=np.float64)
          )
          self._last_perturb_select = int(picked.body)
          if bname in self._snapshot.movable_bodies:
            self._push_body_idx = self._snapshot.movable_bodies.index(bname)
          ux.InitPerturb(
              model,
              data,
              self.viewer.camera,
              perturb,
              int(mujoco.mjtPertBit.mjPERT_TRANSLATE),
          )
          self._drag_mode = 'free'
          self._clear_keyframe_nav()
          self._drag_body_id = int(picked.body)
          self._drag_body_name = bname
          imgui.SetMouseCursor(int(imgui.MouseCursor.ResizeAll))
          self._notify(f'Dragging {bname}')
          return True
      return False

    # Hover cue while holding Cmd/Ctrl over a draggable body or 1-DoF joint.
    now = time.monotonic()
    if (
        mouse_dx != 0.0
        or mouse_dy != 0.0
        or now - self._drag_last_hover_pick_mono >= _HOVER_PICK_INTERVAL_SEC
    ):
      self._drag_last_hover_pick_mono = now
      gl_cam = _view_camera(model, data, self.viewer.camera, aspect)
      picked = _pick_scene(
          model,
          data,
          self.viewer.camera,
          gl_cam,
          mouse_x,
          mouse_y,
          aspect,
          self.viewer.vis_options,
          tol,
      )
      self._drag_hover_pickable = picked.body > 0 and (
          task_core.find_passive_articulated_joint(model, int(picked.body))
          is not None
          or self._resolve_draggable_free_body(model, int(picked.body))
          is not None
      )
    if self._drag_hover_pickable:
      imgui.SetMouseCursor(int(imgui.MouseCursor.Hand))
    return False

  def _add_drag_guide_geom(self) -> None:
    """Draws a cyan 3D axis guide arrow while dragging a 1-DoF joint."""
    if (
        self._drag_mode != 'articulated'
        or self._drag_artic is None
        or self._viewer is None
        or self.viewer.data is None
    ):
      return
    jid = self._drag_artic['joint_id']
    bid = self._drag_artic['body_id']
    axis = np.asarray(self.viewer.data.xaxis[jid], dtype=np.float64)
    axis_n = float(np.linalg.norm(axis))
    if axis_n <= 1e-6:
      return
    axis_u = axis / axis_n
    anchor = (
        np.asarray(self.viewer.data.xpos[bid], dtype=np.float64)
        if self._drag_artic['jnt_type'] == int(mujoco.mjtJoint.mjJNT_SLIDE)
        else np.asarray(self.viewer.data.xanchor[jid], dtype=np.float64)
    )
    for sign in (1.0, -1.0):
      quat = np.zeros(4, dtype=np.float64)
      mujoco.mju_quatZ2Vec(quat, sign * axis_u)
      self._add_owned_geom(
          int(mujoco.mjtGeom.mjGEOM_ARROW),
          (0.004, 0.004, 0.09),
          anchor,
          task_core.quat_to_mat(quat),
          (0.16, 0.76, 0.96, 0.90),
      )

  def _sync_selection_to_target(self) -> None:
    """Syncs 3D viewport double-click selection into the Force Push Target."""
    if self._viewer is None or not self._snapshot.movable_bodies:
      return
    sel = int(self.viewer.perturb.select)
    if sel == self._last_perturb_select:
      return
    self._last_perturb_select = sel
    model = self.viewer.model
    if model is None or not (0 < sel < model.nbody):
      return
    movable = self._snapshot.movable_bodies
    candidates = (sel, int(model.body_rootid[sel]))
    for bid in candidates:
      if not (0 < bid < model.nbody):
        continue
      bname = mujoco.mj_id2name(model, int(mujoco.mjtObj.mjOBJ_BODY), bid)
      if bname and bname in movable:
        self._push_body_idx = movable.index(bname)
        self._notify(f'Selected {bname}')
        return

  def _add_push_force_arrow(self) -> None:
    """Draws an orange 3D arrow on the body currently receiving a force push."""
    if self._viewer is None:
      return
    model = self.viewer.model
    data = self.viewer.data
    if model is None or data is None:
      return
    push_bid = int(getattr(self._snapshot, 'active_push_body_id', -1))
    if not (0 < push_bid < model.nbody):
      return
    f_vec = np.asarray(
        getattr(self._snapshot, 'active_push_force', (0.0, 0.0, 0.0)),
        dtype=np.float64,
    )
    f_norm = float(np.linalg.norm(f_vec))
    if f_norm <= 1e-6:
      return
    quat = np.zeros(4, dtype=np.float64)
    mujoco.mju_quatZ2Vec(quat, f_vec / f_norm)
    arrow_mat = task_core.quat_to_mat(quat)
    arrow_len = float(np.clip(0.06 + 0.008 * f_norm, 0.07, 0.22))
    bpos = np.asarray(data.xpos[push_bid], dtype=np.float64)
    self._add_owned_geom(
        int(mujoco.mjtGeom.mjGEOM_ARROW),
        (0.006, 0.006, arrow_len),
        bpos + np.array([0.0, 0.0, 0.04], dtype=np.float64),
        arrow_mat,
        (0.96, 0.62, 0.04, 0.95),
    )

  def _update_predicate_overlay(self) -> None:
    if self._viewer is None or not self._selected_pred_id:
      return
    pred = self._find_spec_predicate(self._selected_pred_id)
    if pred is None or pred['type'] != 'relative_pose':
      return

    model = self.viewer.model
    data = self.viewer.data
    ref_bodies = pred.get('reference_bodies') or (pred['reference_body'],)
    ref_poses = []
    for rname in ref_bodies:
      rp = task_core.get_body_pose(model, data, rname)
      if rp is not None:
        ref_poses.append((rname, rp[0], rp[1]))
    if not ref_poses:
      return
    passed = any(
        p.id == self._selected_pred_id and p.passed
        for p in self._snapshot.predicates
    )

    bid = task_core.resolve_body_id(model, pred['body'])
    probe_pos = None
    top_pos = None
    if bid > 0:
      bpos = np.asarray(data.xpos[bid], dtype=np.float64)
      brot = np.asarray(data.xmat[bid], dtype=np.float64).reshape(3, 3)
      center_loc = pred['body_center_local']
      probe_pos = bpos + brot @ center_loc if center_loc is not None else bpos
      if (
          pred['top_offset_m'] is not None
          and pred['top_tolerance_box'] is not None
      ):
        top_pos = probe_pos + brot @ pred['top_offset_m']

    # 1. Green translucent tolerance boxes attached to every live reference body.
    any_origin_ok = False
    any_top_ok = False
    for _, rpos, rrot in ref_poses:
      origin_here = (
          probe_pos is not None
          and pred['tolerance_box'].contains(rrot.T @ (probe_pos - rpos))
      )
      any_origin_ok = any_origin_ok or origin_here
      box_alpha = 0.34 if (passed and origin_here) else 0.20
      self._add_box_overlay(
          pred['tolerance_box'],
          rpos,
          rrot,
          (0.13, 0.77, 0.37, box_alpha),
      )
      if pred['top_tolerance_box'] is not None:
        top_here = (
            top_pos is not None
            and pred['top_tolerance_box'].contains(rrot.T @ (top_pos - rpos))
        )
        any_top_ok = any_top_ok or top_here
        self._add_box_overlay(
            pred['top_tolerance_box'],
            rpos,
            rrot,
            (0.45, 0.90, 0.55, 0.26 if (passed and top_here) else 0.14),
        )

    # 2. Live origin (and optional top-point) probe spheres, green if inside
    # any reference body's tolerance box and red otherwise.
    if probe_pos is not None:
      self._add_owned_geom(
          int(mujoco.mjtGeom.mjGEOM_SPHERE),
          (0.008, 0.008, 0.008),
          probe_pos,
          np.eye(3, dtype=np.float64),
          (0.13, 0.85, 0.42, 0.95) if any_origin_ok else (0.94, 0.27, 0.27, 0.95),
      )
      if top_pos is not None:
        self._add_owned_geom(
            int(mujoco.mjtGeom.mjGEOM_SPHERE),
            (0.007, 0.007, 0.007),
            top_pos,
            np.eye(3, dtype=np.float64),
            (0.13, 0.85, 0.42, 0.95) if any_top_ok else (0.94, 0.27, 0.27, 0.95),
        )

    # 3. Cached blue accepted-pose ghosts transformed to each live reference
    # frame. Quantize reference position (2 cm) and rotation (0.05) so sliding
    # or hinging a reference re-filters ghosts against live collisions.
    ref_sig = tuple(
        (
            rname,
            round(float(rp[0]) / 0.02),
            round(float(rp[1]) / 0.02),
            round(float(rp[2]) / 0.02),
            tuple(round(float(v) / 0.05) for v in rrot.ravel()),
        )
        for rname, rp, rrot in ref_poses
    )
    cache_key = (
        self._selected_pred_id,
        self._ghost_samples,
        self._sample_seed,
        self._loaded_spec_revision,
        ref_sig,
    )
    if cache_key != self._cached_samples_key:
      self._cached_samples_key = cache_key
      per_ref_budget = 0.25 / max(1, len(ref_poses))
      by_ref: dict[str, list[dict[str, Any]]] = {}
      for ridx, (rname, _, _) in enumerate(ref_poses):
        seed = (
            zlib.crc32(f'{self._selected_pred_id}:{rname}'.encode('utf-8'))
            + self._sample_seed
            + ridx
        ) & 0xFFFFFFFF
        by_ref[rname] = task_core.sample_accepted_poses(
            model,
            pred,
            n_samples=self._ghost_samples,
            seed=seed,
            max_seconds=per_ref_budget,
            ref_body=rname,
            data=data,
            avoid_scene_collisions=True,
        )
      self._cached_rel_samples = by_ref
    if bid <= 0:
      return

    prim_geoms = [
        gid
        for gid in range(model.ngeom)
        if int(model.geom_bodyid[gid]) == bid
        and int(model.geom_type[gid]) in _PRIMITIVE_GEOM_TYPES
        and int(model.geom_group[gid]) <= 2
    ]
    obb_center, obb_half = self._body_obbs.get(
        bid, (np.zeros(3, dtype=np.float64), np.array([0.03, 0.03, 0.03]))
    )

    # Note: Render exact mesh ghosts via a native Studio
    # mesh extra_geom API once available, instead of OBB boxes for mesh bodies.
    samples_map = (
        self._cached_rel_samples
        if isinstance(self._cached_rel_samples, dict)
        else {}
    )
    for rname, rpos, rrot in ref_poses:
      for sample in samples_map.get(rname, ()):
        w_pos = rpos + rrot @ sample['rel_pos']
        w_mat = rrot @ task_core.quat_to_mat(sample['rel_quat'])
        is_canon = sample['canonical']
        rgba = (0.11, 0.31, 0.85, 0.38) if is_canon else (0.23, 0.51, 0.96, 0.20)
        if prim_geoms:
          for gid in prim_geoms:
            gpos = w_pos + w_mat @ np.asarray(
                model.geom_pos[gid], dtype=np.float64
            )
            gmat = w_mat @ task_core.quat_to_mat(model.geom_quat[gid])
            self._add_owned_geom(
                int(model.geom_type[gid]),
                np.asarray(model.geom_size[gid], dtype=np.float64),
                gpos,
                gmat,
                rgba,
            )
        else:
          self._add_owned_geom(
              int(mujoco.mjtGeom.mjGEOM_BOX),
              obb_half,
              w_pos + w_mat @ obb_center,
              w_mat,
              rgba,
          )
        if is_canon or pred['min_axis_cos'] is not None:
          arrow_len = float(max(0.03, np.max(obb_half) * 1.15))
          self._add_owned_geom(
              int(mujoco.mjtGeom.mjGEOM_ARROW),
              (0.003, 0.003, arrow_len),
              w_pos + w_mat @ obb_center,
              w_mat,
              (0.11, 0.31, 0.85, 0.72) if is_canon else (0.38, 0.65, 0.98, 0.40),
          )

  # -------------------------------------------------------------------------
  # Collision Hulls toggle over Viewer.vis_options
  # -------------------------------------------------------------------------

  def set_collision_mode(self, mode: int) -> None:
    """Sets collision inspection mode: 0=Off, 1=Hulls Only, 2=Overlay."""
    # Note: Delegate to a Studio-level collision inspection
    # preset on Viewer/App once exposed so multiple plugins stay synchronized.
    if self._viewer is None:
      return
    mode = int(mode) % len(_COLLISION_MODES)
    vis = self.viewer.vis_options
    flag_hull = int(mujoco.mjtVisFlag.mjVIS_CONVEXHULL)
    flag_trans = int(mujoco.mjtVisFlag.mjVIS_TRANSPARENT)

    if mode == 0:
      if self._vis_snapshot is not None:
        vis.geomgroup[:6] = self._vis_snapshot['geomgroup']
        vis.flags[flag_hull] = self._vis_snapshot['convexhull']
        vis.flags[flag_trans] = self._vis_snapshot['transparent']
        self._vis_snapshot = None
      self._collision_mode = 0
      return

    if self._vis_snapshot is None:
      self._vis_snapshot = {
          'geomgroup': [int(vis.geomgroup[i]) for i in range(6)],
          'convexhull': int(vis.flags[flag_hull]),
          'transparent': int(vis.flags[flag_trans]),
      }

    model = self.viewer.model
    group_has_geom = [False] * 6
    group_has_col = [False] * 6
    for gid in range(model.ngeom):
      grp = int(model.geom_group[gid])
      if 0 <= grp < 6:
        group_has_geom[grp] = True
        if (
            int(model.geom_contype[gid]) != 0
            or int(model.geom_conaffinity[gid]) != 0
        ):
          group_has_col[grp] = True

    for grp in range(6):
      if group_has_geom[grp]:
        vis.geomgroup[grp] = 1 if (mode == 2 or group_has_col[grp]) else 0
    vis.flags[flag_hull] = 1
    vis.flags[flag_trans] = 1 if mode == 2 else 0
    self._collision_mode = mode

  # -------------------------------------------------------------------------
  # Thumbnail texture upload
  # -------------------------------------------------------------------------

  def _ensure_thumbnails_uploaded(self) -> None:
    if (
        self._viewer is None
        or not self.show_keyframes
        or self._spec is None
        or self._thumb_revision == self._loaded_spec_revision
    ):
      return
    self._thumb_revision = self._loaded_spec_revision
    updated_textures: dict[int, tuple[int, int, int]] = {}
    for idx, kf in enumerate(self._spec['keyframes']):
      if not isinstance(kf, dict):
        continue
      decoded = task_core.decode_thumbnail_to_rgba(kf)
      if decoded is None:
        continue
      rgba_bytes, width, height = decoded
      prev_tex_id = self._thumb_textures.get(idx, (0, 0, 0))[0]
      try:
        tex_id = int(
            self.viewer.upload_image(prev_tex_id, rgba_bytes, width, height, 4)
        )
      except (NotImplementedError, RuntimeError, ValueError) as exc:
        logger.debug('Thumbnail upload failed for keyframe %d: %s', idx, exc)
        tex_id = 0
      if tex_id > 0:
        updated_textures[idx] = (tex_id, width, height)
    self._thumb_textures = updated_textures

  def _theme_colors(self) -> dict[str, Any]:
    bg = imgui.GetStyleColorVec4(int(imgui.Col.WindowBg))
    if 0.299 * bg.x + 0.587 * bg.y + 0.114 * bg.z > 0.5:
      palette = {
          'pass': (0.09, 0.55, 0.24, 1.0),
          'bar_pass': (0.13, 0.68, 0.32, 1.0),
          'bar_pending': (0.16, 0.52, 0.88, 1.0),
          'error': (0.78, 0.14, 0.14, 1.0),
          'canvas_bg': (
              max(0.0, float(bg.x) - 0.045),
              max(0.0, float(bg.y) - 0.040),
              max(0.0, float(bg.z) - 0.025),
              float(bg.w),
          ),
          'section_bg': (1.00, 1.00, 1.00, 1.0),
          'section_border': (0.81, 0.84, 0.89, 1.0),
          'section_header_hover': (0.93, 0.95, 0.98, 1.0),
          'section_header_active': (0.87, 0.91, 0.97, 1.0),
          'card_pending_bg': (0.968, 0.974, 0.984, 1.0),
          'card_pending_hover_bg': (0.935, 0.955, 0.985, 1.0),
          'card_pending_border': (0.82, 0.85, 0.90, 1.0),
          'card_pass_bg': (0.90, 0.98, 0.93, 1.0),
          'card_pass_hover_bg': (0.84, 0.96, 0.89, 1.0),
          'card_pass_border': (0.48, 0.80, 0.58, 1.0),
          'card_selected_border': (0.20, 0.50, 0.90, 1.0),
          'goal_bg': (0.92, 0.96, 1.00, 1.0),
          'goal_border': (0.64, 0.78, 0.96, 1.0),
          'goal_label': (0.14, 0.42, 0.78, 1.0),
          'active_btn_text': (1.00, 1.00, 1.00, 1.0),
      }
    else:
      palette = {
          'pass': (0.28, 0.88, 0.48, 1.0),
          'bar_pass': (0.18, 0.78, 0.40, 1.0),
          'bar_pending': (0.22, 0.68, 0.96, 1.0),
          'error': (0.96, 0.36, 0.36, 1.0),
          'canvas_bg': (
              max(0.0, float(bg.x) - 0.03),
              max(0.0, float(bg.y) - 0.03),
              max(0.0, float(bg.z) - 0.02),
              float(bg.w),
          ),
          'section_bg': (0.15, 0.16, 0.185, 1.0),
          'section_border': (0.27, 0.29, 0.34, 0.90),
          'section_header_hover': (0.21, 0.23, 0.27, 1.0),
          'section_header_active': (0.25, 0.28, 0.33, 1.0),
          'card_pending_bg': (0.20, 0.21, 0.24, 1.0),
          'card_pending_hover_bg': (0.24, 0.26, 0.30, 1.0),
          'card_pending_border': (0.31, 0.33, 0.38, 0.85),
          'card_pass_bg': (0.13, 0.24, 0.18, 1.0),
          'card_pass_hover_bg': (0.16, 0.29, 0.22, 1.0),
          'card_pass_border': (0.22, 0.62, 0.36, 0.90),
          'card_selected_border': (0.34, 0.62, 0.98, 1.0),
          'goal_bg': (0.14, 0.19, 0.27, 1.0),
          'goal_border': (0.28, 0.46, 0.72, 0.85),
          'goal_label': (0.48, 0.74, 1.00, 1.0),
          'active_btn_text': (0.95, 0.96, 0.98, 1.0),
      }
    return {k: imgui.Vec4(*v) for k, v in palette.items()}

  # -------------------------------------------------------------------------
  # Lifecycle and GUI builders
  # -------------------------------------------------------------------------

  @messages.handler
  def on_app_init(self, event: app_plugins.InitEvent) -> None:
    self._app = event.app

  @messages.handler
  def on_step_control(self, event: messages.StepControlSnapshot) -> None:
    self._is_paused_fallback = event.pause_state != sim.PauseState.UNPAUSED

  @messages.handler
  def on_request_pause(self, event: messages.RequestPauseEvent) -> None:
    self._is_paused_fallback = event.pause_state != sim.PauseState.UNPAUSED

  def _clear_keyframe_nav(self) -> None:
    self._keyframe_nav_active = False
    self._pending_active_kf_index = -1
    self._scroll_to_kf_index = -1

  def _apply_keyframe_index(
      self, idx: int, *, scroll_into_view: bool = False
  ) -> None:
    labels = self._snapshot.keyframe_labels
    if not (0 <= idx < len(labels)) or self._viewer is None:
      return
    # Clear predicate overlay so the applied pose is unobstructed.
    self._selected_pred_id = None
    self._keyframe_nav_active = True
    self._pending_active_kf_index = idx
    if scroll_into_view:
      self._scroll_to_kf_index = idx
    self.viewer.send_to_sim(
        task_messages.ApplyKeyframeEvent(
            index=idx, pause=self._pause_on_keyframe
        )
    )
    pause_note = ' (paused)' if self._pause_on_keyframe else ''
    self._notify(f'Applied #{idx} {labels[idx]}{pause_note}')

  def _handle_keyframe_arrow_navigation(self) -> bool:
    """Steps active keyframes with Left/Right arrows while a card is selected.

    Returns:
      True when an arrow key is consumed so stock Studio's paused history
      scrubber does not fire on the same frame.
    """
    if not self._keyframe_nav_active or not self.show_keyframes:
      return False
    labels = self._snapshot.keyframe_labels
    if not labels or self._viewer is None:
      self._clear_keyframe_nav()
      return False
    if imgui.GetIO().WantCaptureKeyboard:
      return False
    if self._pending_active_kf_index >= 0:
      cur_idx = self._pending_active_kf_index
    else:
      cur_idx = self._snapshot.active_keyframe_index
    if cur_idx < 0 or cur_idx >= len(labels):
      self._clear_keyframe_nav()
      return False
    if imgui.IsKeyChordPressed(imgui.Key.Escape):
      self._clear_keyframe_nav()
      return False
    delta = 0
    if imgui.IsKeyChordPressed(imgui.Key.LeftArrow):
      delta = -1
    elif imgui.IsKeyChordPressed(imgui.Key.RightArrow):
      delta = 1
    if delta == 0:
      return False
    next_idx = max(0, min(len(labels) - 1, cur_idx + delta))
    if next_idx != cur_idx:
      self._apply_keyframe_index(next_idx, scroll_into_view=True)
    return True

  @messages.handler
  def on_post_model(self, event: messages.PostModelEvent) -> None:
    self._remove_owned_geoms()
    self._selected_pred_id = None
    self._hovered_pred_id = None
    self._hovered_kf_index = -1
    self._clear_keyframe_nav()
    self._last_perturb_select = 0
    self._applied_initial_camera = False
    self._toast_text = ''
    self._toast_until_mono = 0.0
    self._keyframes_hud_top_y = None
    self._drag_mode = ''
    self._drag_body_id = 0
    self._drag_body_name = ''
    self._drag_artic = None
    self._drag_hover_pickable = False
    self._cached_samples_key = None
    self._cached_rel_samples = {}
    self._collision_mode = 0
    self._vis_snapshot = None
    self._thumb_textures.clear()
    self._thumb_revision = -1
    self._body_obbs = task_core.compute_body_obb_map(event.model)

  @messages.handler
  def on_task_status(self, snapshot: task_messages.TaskStatusSnapshot) -> None:
    self._snapshot = snapshot
    self._is_paused_fallback = bool(
        getattr(snapshot, 'is_paused', self._is_paused_fallback)
    )
    if self._pending_active_kf_index >= 0:
      if snapshot.active_keyframe_index == self._pending_active_kf_index:
        self._pending_active_kf_index = -1
    elif snapshot.active_keyframe_index < 0:
      self._keyframe_nav_active = False
    self._sync_viewer_spec(snapshot.spec_path, snapshot.spec_revision)

  @messages.handler(priority=messages.Priority.LIBRARY)
  def on_update(self, event: messages.UpdateEvent) -> bool:
    del event
    consumed = self._handle_direct_drag()
    if not consumed:
      consumed = self._handle_keyframe_arrow_navigation()
    self._sync_selection_to_target()
    self._remove_owned_geoms()
    self._update_predicate_overlay()
    self._add_push_force_arrow()
    self._add_drag_guide_geom()
    return consumed

  def build_task_gui(self) -> None:
    """Builds the main dockable Task Studio window."""
    if not self._task_window_open:
      return
    colors = self._theme_colors()
    display_h = float(imgui.GetIO().DisplaySize.y)
    max_h = max(360.0, display_h - 64.0) if display_h > 0.0 else 720.0
    imgui.SetNextWindowSizeConstraints(
        imgui.Vec2(384.0, 0.0), imgui.Vec2(384.0, max_h)
    )
    imgui.PushStyleColor(int(imgui.Col.WindowBg), colors['canvas_bg'])
    try:
      expanded, self._task_window_open = imgui.Begin(
          'Task Studio###TaskStudioWindow',
          self._task_window_open,
          int(imgui.WindowFlags.AlwaysAutoResize),
      )
    finally:
      imgui.PopStyleColor()
    try:
      if not expanded:
        self._task_win_rect = None
        return
      win_pos = imgui.GetWindowPos()
      win_size = imgui.GetWindowSize()
      self._task_win_rect = (
          float(win_pos.x),
          float(win_pos.y),
          float(win_size.x),
          float(win_size.y),
      )
      snap = self._snapshot
      layout_table_flags = int(imgui.TableFlags.SizingStretchSame) | int(
          imgui.TableFlags.NoPadOuterX
      )

      # Header + right-aligned kebab actions/settings menu.
      title = snap.task_name or 'No task_spec.json loaded'
      if snap.variant_id and snap.variant_id != snap.task_name:
        title = f'{title} ({snap.variant_id})'
      more_btn_max = None
      open_more_menu = False
      if imgui.BeginTable('##task_header', 2, layout_table_flags):
        try:
          imgui.TableSetupColumn(
              '##task_title', int(imgui.TableColumnFlags.WidthStretch), 1.0
          )
          imgui.TableSetupColumn(
              '##task_more', int(imgui.TableColumnFlags.WidthFixed)
          )
          imgui.TableNextRow()
          imgui.TableNextColumn()
          imgui.AlignTextToFramePadding()
          imgui.TextUnformatted(title)
          if snap.spec_path:
            imgui.SetItemTooltip(_wrap_tooltip(snap.spec_path))
          imgui.TableNextColumn()
          btn_sz = float(imgui.GetFrameHeight())
          if imgui.Button(
              f'{_ICON_FA_ELLIPSIS_V}###TaskStudioMore',
              imgui.Vec2(btn_sz, btn_sz),
          ):
            open_more_menu = True
          more_btn_max = imgui.GetItemRectMax()
          imgui.SetItemTooltip('More actions & settings')
        finally:
          imgui.EndTable()

      # Open and begin the popup at the same ID stack level (outside the table).
      if open_more_menu:
        imgui.OpenPopup('##TaskStudioMoreMenu')
      if more_btn_max is not None and imgui.IsPopupOpen('##TaskStudioMoreMenu'):
        imgui.SetNextWindowPos(
            more_btn_max, int(imgui.Cond.Appearing), imgui.Vec2(1.0, 0.0)
        )
      if imgui.BeginPopup('##TaskStudioMoreMenu'):
        try:
          if imgui.MenuItem('Reload task_spec.json###TaskStudioReload'):
            self.viewer.send_to_sim(task_messages.ReloadTaskSpecEvent())
            self._notify('Reloaded task_spec.json')
          imgui.Separator()
          kf_shown = self.show_keyframes and (
              self._keyframes_floating_hud or self._keyframes_window_open
          )
          changed_kf, new_kf_shown = imgui.Checkbox('Show Keyframes', kf_shown)
          if changed_kf:
            self.show_keyframes = new_kf_shown
            if new_kf_shown:
              self._keyframes_window_open = True
          changed_hud, new_hud = imgui.Checkbox(
              'Floating Keyframes cards', self._keyframes_floating_hud
          )
          if changed_hud:
            self._keyframes_floating_hud = new_hud
            if not new_hud and self.show_keyframes:
              self._keyframes_window_open = True
          imgui.SetItemTooltip(
              _wrap_tooltip(
                  'Pin keyframes as frameless floating cards at the'
                  ' bottom-left of the viewport instead of a dockable window.'
              )
          )
          _, self._pause_on_keyframe = imgui.Checkbox(
              'Pause on keyframe apply', self._pause_on_keyframe
          )
          imgui.SetItemTooltip(
              _wrap_tooltip(
                  'Pause physics automatically after clicking a keyframe card.'
              )
          )
          _, self._show_action_toast = imgui.Checkbox(
              'Show action notifications', self._show_action_toast
          )
          imgui.SetItemTooltip(
              _wrap_tooltip(
                  'Show a brief non-interactive confirmation pill in the'
                  ' viewport after Task Studio actions.'
              )
          )
          _, self._direct_drag_enabled = imgui.Checkbox(
              'Trackpad direct drag', self._direct_drag_enabled
          )
          imgui.SetItemTooltip(
              _wrap_tooltip(
                  'Cmd/Ctrl + Left-drag picks and moves free objects across'
                  ' the tabletop (+Shift: lift Z) and slides passive drawers'
                  ' or lids directly. Turn off to restore stock Studio'
                  ' perturbation controls.'
              )
          )
        finally:
          imgui.EndPopup()

      if snap.error:
        imgui.TextColored(colors['error'], snap.error)

      if not snap.spec_path and not snap.predicates:
        imgui.Separator()
        imgui.TextWrapped(
            'Place task_spec.json next to the scene XML (or set'
            ' TASK_STUDIO_SPEC) and reload.'
        )
        if imgui.Button('Reload task_spec.json'):
          self.viewer.send_to_sim(task_messages.ReloadTaskSpecEvent())
        return

      if snap.instruction:
        normal_border = imgui.GetStyleColorVec4(int(imgui.Col.Border))
        normal_child_bg = imgui.GetStyleColorVec4(int(imgui.Col.ChildBg))
        goal_child_flags = int(imgui.ChildFlags.Borders) | int(
            imgui.ChildFlags.AutoResizeY
        )
        goal_win_flags = int(imgui.WindowFlags.NoScrollbar) | int(
            imgui.WindowFlags.NoScrollWithMouse
        )
        imgui.PushStyleVar(int(imgui.StyleVar.ChildRounding), 6.0)
        imgui.PushStyleVar(int(imgui.StyleVar.ChildBorderSize), 1.0)
        imgui.PushStyleVar(
            int(imgui.StyleVar.WindowPadding), imgui.Vec2(8.0, 6.0)
        )
        imgui.PushStyleColor(int(imgui.Col.ChildBg), colors['goal_bg'])
        imgui.PushStyleColor(int(imgui.Col.Border), colors['goal_border'])
        try:
          goal_visible = imgui.BeginChild(
              '##goal_callout',
              imgui.Vec2(0.0, 0.0),
              goal_child_flags,
              goal_win_flags,
          )
          try:
            if goal_visible:
              imgui.PushStyleColor(int(imgui.Col.Border), normal_border)
              imgui.PushStyleColor(int(imgui.Col.ChildBg), normal_child_bg)
              try:
                imgui.TextColored(colors['goal_label'], 'Goal')
                imgui.TextWrapped(snap.instruction)
              finally:
                imgui.PopStyleColor(2)
          finally:
            imgui.EndChild()
        finally:
          imgui.PopStyleColor(2)
          imgui.PopStyleVar(3)
        imgui.Dummy(imgui.Vec2(0.0, 6.0))

      # 1. Interactive Control.
      phys_idx = self._physics_mode_index()
      ctrl_summary = _PHYSICS_MODES[phys_idx][1]
      if self._collision_mode > 0:
        ctrl_summary += f' · {_COLLISION_MODES[self._collision_mode][1]}'
      ctrl_summary_color = (
          colors['card_selected_border']
          if (phys_idx == 2 or self._collision_mode > 0)
          else None
      )
      with _section_card(
          '##section_control',
          '1. Interactive Control',
          colors,
          summary=ctrl_summary,
          summary_color=ctrl_summary_color,
      ) as ctrl_open:
        if ctrl_open:
          # Full-width equal pair for scene state actions.
          imgui.PushStyleVar(
              int(imgui.StyleVar.CellPadding), imgui.Vec2(3.0, 0.0)
          )
          try:
            if imgui.BeginTable('##scene_actions', 2, layout_table_flags):
              try:
                imgui.TableSetupColumn(
                    '##act_init', int(imgui.TableColumnFlags.WidthStretch), 1.0
                )
                imgui.TableSetupColumn(
                    '##act_goal', int(imgui.TableColumnFlags.WidthStretch), 1.0
                )
                imgui.TableNextRow()
                imgui.TableNextColumn()
                if imgui.Button('Initial', imgui.Vec2(-1.0, 0.0)):
                  self._selected_pred_id = None
                  self._clear_keyframe_nav()
                  self.viewer.send_to_sim(messages.ResetEvent())
                  self._notify('Reset to initial state')
                imgui.SetItemTooltip('Reset physics and objects\nto t = 0.')
                imgui.TableNextColumn()
                if imgui.Button('Goal State', imgui.Vec2(-1.0, 0.0)):
                  self._clear_keyframe_nav()
                  self.viewer.send_to_sim(task_messages.ApplyGoalEvent())
                  self._notify('Applied goal state')
                imgui.SetItemTooltip(
                    'Snap objects and joints\nto the spec goal state.'
                )
              finally:
                imgui.EndTable()
          finally:
            imgui.PopStyleVar()

          imgui.Spacing()
          label_w = float(imgui.CalcTextSize('Collision').x) + 8.0
          if imgui.BeginTable('##scene_modes', 2, layout_table_flags):
            try:
              imgui.TableSetupColumn(
                  '##mode_lbl', int(imgui.TableColumnFlags.WidthFixed), label_w
              )
              imgui.TableSetupColumn(
                  '##mode_ctl', int(imgui.TableColumnFlags.WidthStretch), 1.0
              )
              imgui.TableNextRow()
              imgui.TableNextColumn()
              imgui.AlignTextToFramePadding()
              imgui.TextUnformatted('Collision')
              imgui.TableNextColumn()
              clicked_col = _equal_option_buttons(
                  '##collision_modes',
                  _COLLISION_MODES,
                  self._collision_mode,
                  'CollisionMode',
                  colors['active_btn_text'],
              )
              if clicked_col is not None:
                self.set_collision_mode(clicked_col)
                self._notify(f'Collision: {_COLLISION_MODES[clicked_col][1]}')

              imgui.TableNextRow()
              imgui.TableNextColumn()
              imgui.AlignTextToFramePadding()
              imgui.TextUnformatted('Physics')
              imgui.TableNextColumn()
              clicked_phys = _equal_option_buttons(
                  '##physics_modes',
                  _PHYSICS_MODES,
                  phys_idx,
                  'PhysicsMode',
                  colors['active_btn_text'],
              )
              if clicked_phys is not None:
                self.set_physics_mode(clicked_phys)
            finally:
              imgui.EndTable()

          if snap.movable_bodies:
            imgui.SeparatorText('Force Push')
            bodies = list(snap.movable_bodies)
            self._push_body_idx = max(
                0, min(self._push_body_idx, len(bodies) - 1)
            )
            model = self._viewer.model if self._viewer is not None else None
            body_labels = [
                _format_body_mass_label(model, name) for name in bodies
            ]
            if imgui.BeginTable('##force_push_form', 2, layout_table_flags):
              try:
                imgui.TableSetupColumn(
                    '##fp_lbl', int(imgui.TableColumnFlags.WidthFixed), label_w
                )
                imgui.TableSetupColumn(
                    '##fp_ctl', int(imgui.TableColumnFlags.WidthStretch), 1.0
                )
                imgui.TableNextRow()
                imgui.TableNextColumn()
                imgui.AlignTextToFramePadding()
                imgui.TextUnformatted('Force')
                imgui.TableNextColumn()
                imgui.SetNextItemWidth(-1.0)
                _, self._push_force_n = imgui.SliderFloat(
                    '##push_force', self._push_force_n, 0.5, 50.0, '%.1f N'
                )
                imgui.SetItemTooltip(
                    _wrap_tooltip(
                        'Impulse magnitude applied for 0.25 s.\nCtrl + drag in'
                        ' the 3D view also applies interactive forces.'
                    )
                )
                imgui.TableNextRow()
                imgui.TableNextColumn()
                imgui.AlignTextToFramePadding()
                imgui.TextUnformatted('Target')
                imgui.TableNextColumn()
                imgui.SetNextItemWidth(-1.0)
                changed_body, new_body_idx = imgui.Combo(
                    '##push_body', self._push_body_idx, body_labels
                )
                if changed_body:
                  self._push_body_idx = new_body_idx
              finally:
                imgui.EndTable()

            imgui.Spacing()
            target_body = bodies[self._push_body_idx]
            f_mag = float(self._push_force_n)
            imgui.PushStyleVar(
                int(imgui.StyleVar.CellPadding), imgui.Vec2(2.0, 0.0)
            )
            try:
              if imgui.BeginTable(
                  '##push_dirs', len(_PUSH_DIRECTION_MODES), layout_table_flags
              ):
                try:
                  for dir_idx, _, _ in _PUSH_DIRECTION_MODES:
                    imgui.TableSetupColumn(
                        f'##push_col_{dir_idx}',
                        int(imgui.TableColumnFlags.WidthStretch),
                        1.0,
                    )
                  imgui.TableNextRow()
                  for dir_idx, dir_label, dir_tip in _PUSH_DIRECTION_MODES:
                    imgui.TableNextColumn()
                    if imgui.Button(
                        f'{dir_label}###PushDir_{dir_idx}',
                        imgui.Vec2(-1.0, 0.0),
                    ):
                      axis = _PUSH_AXIS_VECTORS.get(dir_idx)
                      if axis is not None:
                        vec = (
                            f_mag * axis[0],
                            f_mag * axis[1],
                            f_mag * axis[2],
                        )
                      else:
                        theta = (self._push_rand_step * _GOLDEN_ANGLE_RAD) % (
                            2.0 * math.pi
                        )
                        self._push_rand_step += 1
                        vec = (
                            f_mag * math.cos(theta) * 0.98,
                            f_mag * math.sin(theta) * 0.98,
                            f_mag * 0.20,
                        )
                      self._clear_keyframe_nav()
                      self.viewer.send_to_sim(
                          task_messages.PushBodyEvent(
                              body_name=target_body,
                              force_n=vec,
                              duration_sec=0.25,
                          )
                      )
                      self._notify(
                          f'Pushed {target_body} ({f_mag:.1f} N {dir_label})'
                      )
                    imgui.SetItemTooltip(
                        _wrap_tooltip(f'{dir_tip}\nUnpauses physics if paused.')
                    )
                finally:
                  imgui.EndTable()
            finally:
              imgui.PopStyleVar()

          imgui.Spacing()
          if self._direct_drag_enabled:
            _text_disabled_wrapped(
                'Cmd/Ctrl+Left-drag: move object or drawer · +Shift: lift Z'
            )
          else:
            _text_disabled_wrapped(
                'Double-click: select · Cmd/Ctrl+Right-drag: move ·'
                ' +Shift: tabletop · Cmd/Ctrl+Left-drag: rotate'
            )

      imgui.Dummy(imgui.Vec2(0.0, 6.0))

      # 2. Progress.
      all_passed = (
          snap.total_count > 0 and snap.passed_count == snap.total_count
      )
      pct = int(round(snap.binary_progress * 100.0))
      prog_summary = f'{snap.passed_count}/{snap.total_count} · {pct}%'
      with _section_card(
          '##section_progress',
          '2. Progress',
          colors,
          summary=prog_summary,
          summary_color=colors['pass'] if all_passed else None,
      ) as prog_open:
        if prog_open:
          if all_passed:
            status_text = (
                f'SUCCEEDED ({snap.passed_count}/{snap.total_count} - {pct}%)'
            )
          else:
            status_text = (
                f'IN PROGRESS ({snap.passed_count}/{snap.total_count} - {pct}%)'
            )
          imgui.PushStyleColor(
              int(imgui.Col.PlotHistogram),
              colors['bar_pass'] if all_passed else colors['bar_pending'],
          )
          try:
            bar_frac = (
                1.0
                if all_passed
                else max(snap.binary_progress, snap.smooth_progress * 0.85)
            )
            imgui.ProgressBar(bar_frac, imgui.Vec2(-1.0, 0.0), status_text)
          finally:
            imgui.PopStyleColor()

          # Per-predicate progress summary bars.
          # Use SizingStretchSame + explicit weights rather than
          # SizingStretchProp so Dear ImGui never divides 0/0 on frame 0. Split
          # % and PASS/PENDING into separate fixed columns with right-aligned %
          # so proportional fonts line up vertically across 0%..100% rows.
          if snap.predicates:
            pct_col_w = max(
                float(imgui.CalcTextSize('100%').x),
                float(imgui.CalcTextSize('88%').x),
            )
            state_col_w = max(
                float(imgui.CalcTextSize('PASS').x),
                float(imgui.CalcTextSize('PENDING').x),
            )
            if imgui.BeginTable('##progress_rows', 4, layout_table_flags):
              try:
                imgui.TableSetupColumn(
                    '##pred_name', int(imgui.TableColumnFlags.WidthStretch), 1.5
                )
                imgui.TableSetupColumn(
                    '##pred_bar', int(imgui.TableColumnFlags.WidthStretch), 1.0
                )
                imgui.TableSetupColumn(
                    '##pred_pct',
                    int(imgui.TableColumnFlags.WidthFixed),
                    pct_col_w,
                )
                imgui.TableSetupColumn(
                    '##pred_state',
                    int(imgui.TableColumnFlags.WidthFixed),
                    state_col_w,
                )
                for pred in snap.predicates:
                  imgui.TableNextRow()
                  imgui.TableNextColumn()
                  imgui.AlignTextToFramePadding()
                  imgui.TextUnformatted(pred.id)
                  imgui.TableNextColumn()
                  bar_color = (
                      colors['bar_pass']
                      if pred.passed
                      else colors['bar_pending']
                  )
                  imgui.PushStyleColor(int(imgui.Col.PlotHistogram), bar_color)
                  try:
                    imgui.ProgressBar(pred.progress, imgui.Vec2(-1.0, 0.0), '')
                  finally:
                    imgui.PopStyleColor()
                  imgui.TableNextColumn()
                  imgui.AlignTextToFramePadding()
                  pred_pct = int(round(pred.progress * 100.0))
                  pct_str = f'{pred_pct}%'
                  pct_w = float(imgui.CalcTextSize(pct_str).x)
                  if pct_col_w > pct_w:
                    imgui.SetCursorPosX(
                        float(imgui.GetCursorPosX()) + (pct_col_w - pct_w)
                    )
                  if pred.passed:
                    imgui.TextColored(colors['pass'], pct_str)
                  else:
                    imgui.TextDisabled(pct_str)
                  imgui.TableNextColumn()
                  imgui.AlignTextToFramePadding()
                  if pred.passed:
                    imgui.TextColored(colors['pass'], 'PASS')
                  else:
                    imgui.TextDisabled('PENDING')
              finally:
                imgui.EndTable()

      imgui.Dummy(imgui.Vec2(0.0, 6.0))

      # 3. Success conditions.
      n_preds = len(snap.predicates)
      if self._selected_pred_id is not None:
        cond_summary = '1 active'
        cond_summary_color = colors['card_selected_border']
      else:
        item_word = 'item' if n_preds == 1 else 'items'
        cond_summary = f'{n_preds} {item_word}'
        cond_summary_color = None
      with _section_card(
          '##section_conditions',
          '3. Success conditions',
          colors,
          summary=cond_summary,
          summary_color=cond_summary_color,
      ) as cond_open:
        if not cond_open:
          self._hovered_pred_id = None
        else:
          _text_disabled_wrapped('Click a card to toggle its 3D target region.')
          if imgui.BeginTable('##overlay_form', 2, layout_table_flags):
            try:
              imgui.TableSetupColumn(
                  '##ov_lbl', int(imgui.TableColumnFlags.WidthFixed)
              )
              imgui.TableSetupColumn(
                  '##ov_ctl', int(imgui.TableColumnFlags.WidthStretch), 1.0
              )
              imgui.TableNextRow()
              imgui.TableNextColumn()
              imgui.AlignTextToFramePadding()
              imgui.TextUnformatted('Ghosts:')
              imgui.TableNextColumn()
              imgui.SetNextItemWidth(-1.0)
              changed_n, new_n = imgui.SliderInt(
                  '##ghosts', self._ghost_samples, 0, 48
              )
              if changed_n:
                self._ghost_samples = max(0, min(48, int(new_n)))
            finally:
              imgui.EndTable()

          has_selection = self._selected_pred_id is not None
          imgui.Spacing()
          imgui.BeginDisabled(not has_selection)
          imgui.PushStyleVar(
              int(imgui.StyleVar.CellPadding), imgui.Vec2(3.0, 0.0)
          )
          try:
            if imgui.BeginTable('##overlay_actions', 4, layout_table_flags):
              try:
                for col_id in (
                    '##ov_snap',
                    '##ov_resample',
                    '##ov_focus',
                    '##ov_clear',
                ):
                  imgui.TableSetupColumn(
                      col_id, int(imgui.TableColumnFlags.WidthStretch), 1.0
                  )
                imgui.TableNextRow()
                imgui.TableNextColumn()
                if (
                    imgui.Button('Snap', imgui.Vec2(-1.0, 0.0))
                    and self._selected_pred_id
                ):
                  self._clear_keyframe_nav()
                  self.viewer.send_to_sim(
                      task_messages.AlignPredicateEvent(
                          predicate_id=self._selected_pred_id
                      )
                  )
                  self._notify(f'Snapped {self._selected_pred_id}')
                _set_item_tooltip(
                    (
                        'Snap selected body or joint to its target pose.'
                        if has_selection
                        else 'Select a condition card below first.'
                    ),
                    allow_disabled=True,
                )
                imgui.TableNextColumn()
                if imgui.Button('Resample', imgui.Vec2(-1.0, 0.0)):
                  self._sample_seed += 1
                  self._notify('Resampled accepted-pose ghosts')
                _set_item_tooltip(
                    (
                        'Resample accepted-pose ghosts.'
                        if has_selection
                        else 'Select a condition card below first.'
                    ),
                    allow_disabled=True,
                )
                imgui.TableNextColumn()
                if (
                    imgui.Button('Focus', imgui.Vec2(-1.0, 0.0))
                    and self._selected_pred_id
                ):
                  spec_pred = self._find_spec_predicate(self._selected_pred_id)
                  if spec_pred is not None:
                    self._focus_camera_on_predicate(spec_pred)
                _set_item_tooltip(
                    (
                        'Focus camera on the selected condition.'
                        if has_selection
                        else 'Select a condition card below first.'
                    ),
                    allow_disabled=True,
                )
                imgui.TableNextColumn()
                if imgui.Button('Clear', imgui.Vec2(-1.0, 0.0)):
                  self._selected_pred_id = None
                  self._notify('Cleared 3D overlay')
                _set_item_tooltip(
                    (
                        'Hide the 3D predicate overlay.'
                        if has_selection
                        else 'No condition card selected.'
                    ),
                    allow_disabled=True,
                )
              finally:
                imgui.EndTable()
          finally:
            imgui.PopStyleVar()
            imgui.EndDisabled()
          imgui.Spacing()

          normal_border = imgui.GetStyleColorVec4(int(imgui.Col.Border))
          normal_child_bg = imgui.GetStyleColorVec4(int(imgui.Col.ChildBg))
          card_child_flags = int(imgui.ChildFlags.Borders) | int(
              imgui.ChildFlags.AutoResizeY
          )
          card_win_flags = int(imgui.WindowFlags.NoScrollbar) | int(
              imgui.WindowFlags.NoScrollWithMouse
          )
          next_hovered_pred_id: str | None = None

          for card_idx, pred in enumerate(snap.predicates, start=1):
            imgui.PushID(pred.id)
            try:
              is_selected = self._selected_pred_id == pred.id
              is_hovered = self._hovered_pred_id == pred.id
              if pred.passed:
                card_bg = (
                    colors['card_pass_hover_bg']
                    if is_hovered
                    else colors['card_pass_bg']
                )
                card_border = (
                    colors['card_selected_border']
                    if is_selected
                    else colors['card_pass_border']
                )
              else:
                card_bg = (
                    colors['card_pending_hover_bg']
                    if is_hovered
                    else colors['card_pending_bg']
                )
                card_border = (
                    colors['card_selected_border']
                    if is_selected
                    else colors['card_pending_border']
                )

              imgui.PushStyleVar(int(imgui.StyleVar.ChildRounding), 6.0)
              imgui.PushStyleVar(
                  int(imgui.StyleVar.ChildBorderSize),
                  2.0 if is_selected else 1.0,
              )
              imgui.PushStyleVar(
                  int(imgui.StyleVar.WindowPadding), imgui.Vec2(8.0, 6.0)
              )
              imgui.PushStyleColor(int(imgui.Col.ChildBg), card_bg)
              imgui.PushStyleColor(int(imgui.Col.Border), card_border)
              try:
                card_visible = imgui.BeginChild(
                    f'##pred_card_{pred.id}',
                    imgui.Vec2(0.0, 0.0),
                    card_child_flags,
                    card_win_flags,
                )
                try:
                  if card_visible:
                    # Restore theme child background and border inside the card
                    # so nested widgets and tooltips do not inherit styling.
                    imgui.PushStyleColor(int(imgui.Col.Border), normal_border)
                    imgui.PushStyleColor(
                        int(imgui.Col.ChildBg), normal_child_bg
                    )
                    try:
                      content_start = imgui.GetCursorPos()
                      imgui.BeginGroup()
                      try:
                        if imgui.BeginTable(
                            '##pred_card_hdr', 2, layout_table_flags
                        ):
                          try:
                            imgui.TableSetupColumn(
                                '##pred_title',
                                int(imgui.TableColumnFlags.WidthStretch),
                                1.0,
                            )
                            imgui.TableSetupColumn(
                                '##pred_badge',
                                int(imgui.TableColumnFlags.WidthFixed),
                            )
                            imgui.TableNextRow()
                            imgui.TableNextColumn()
                            imgui.TextUnformatted(f'{card_idx}. {pred.id}')
                            imgui.TableNextColumn()
                            if pred.passed:
                              imgui.TextColored(colors['pass'], 'PASS')
                            else:
                              imgui.TextDisabled('PENDING')
                          finally:
                            imgui.EndTable()

                        if pred.description:
                          imgui.TextWrapped(pred.description)
                        if pred.telemetry:
                          _text_disabled_wrapped(pred.telemetry)
                      finally:
                        imgui.EndGroup()

                      content_h = max(1.0, float(imgui.GetItemRectSize().y))
                      card_w = max(
                          1.0,
                          float(imgui.GetWindowWidth())
                          - 2.0 * float(content_start.x),
                      )
                      imgui.SetCursorPos(content_start)
                      if imgui.InvisibleButton(
                          '##card_hit', imgui.Vec2(card_w, content_h)
                      ):
                        self._clear_keyframe_nav()
                        if is_selected:
                          self._selected_pred_id = None
                          self._notify('Cleared 3D overlay')
                        else:
                          self._selected_pred_id = pred.id
                          self._notify(f'Inspecting {pred.id}')
                          spec_pred = self._find_spec_predicate(pred.id)
                          if spec_pred is not None:
                            self._focus_camera_on_predicate(spec_pred)
                      if imgui.IsItemHovered():
                        next_hovered_pred_id = pred.id
                        imgui.SetMouseCursor(int(imgui.MouseCursor.Hand))
                      if is_selected:
                        card_tip = (
                            f'{pred.id}\nClick to hide 3D target overlay.'
                        )
                      else:
                        card_tip = (
                            f'{pred.id}\nClick to inspect 3D tolerance box'
                            ' and accepted-pose ghosts.'
                        )
                      imgui.SetItemTooltip(_wrap_tooltip(card_tip))
                    finally:
                      imgui.PopStyleColor(2)
                finally:
                  imgui.EndChild()
              finally:
                imgui.PopStyleColor(2)
                imgui.PopStyleVar(3)
              if card_idx < n_preds:
                imgui.Spacing()
            finally:
              imgui.PopID()

          self._hovered_pred_id = next_hovered_pred_id
    finally:
      imgui.End()

  def build_keyframes_gui(self) -> None:
    """Builds Task Keyframes as floating HUD cards or a dockable window."""
    self._keyframes_hud_top_y = None
    snap = self._snapshot
    floating_hud = self._keyframes_floating_hud
    if (
        not self.show_keyframes
        or not snap.keyframe_labels
        or (not floating_hud and not self._keyframes_window_open)
    ):
      return
    self._ensure_thumbnails_uploaded()
    has_thumbs = bool(self._thumb_textures)
    card_w = 188.0
    card_h = 186.0 if has_thumbs else 92.0

    io_size = imgui.GetIO().DisplaySize
    display_w = float(io_size.x)
    display_h = float(io_size.y)

    if floating_hud:
      # Pin frameless floating cards above the bottom status bar without
      # overlapping a right-hand Task Studio window.
      sb = self._status_bar_window()
      status_bar_h = float(sb[3]) if sb is not None else 28.0
      margin = 12.0
      hud_h = card_h + 10.0
      left_x = margin
      right_x = display_w - margin if display_w > 0.0 else 900.0
      if (
          self._task_win_rect is not None
          and display_w > 0.0
          and self._task_win_rect[0] > display_w * 0.45
      ):
        right_x = min(right_x, self._task_win_rect[0] - margin)
      natural_w = len(snap.keyframe_labels) * (card_w + 8.0) + 12.0
      hud_w = min(natural_w, max(card_w + 24.0, right_x - left_x))
      hud_y = (
          max(48.0, display_h - status_bar_h - hud_h - margin)
          if display_h > 0.0
          else 520.0
      )
      self._keyframes_hud_top_y = hud_y
      imgui.SetNextWindowPos(
          imgui.Vec2(left_x, hud_y), int(imgui.Cond.Always)
      )
      imgui.SetNextWindowSize(
          imgui.Vec2(hud_w, hud_h), int(imgui.Cond.Always)
      )
      hud_flags = (
          int(imgui.WindowFlags.NoTitleBar)
          | int(imgui.WindowFlags.NoBackground)
          | int(imgui.WindowFlags.NoDocking)
          | int(imgui.WindowFlags.NoMove)
          | int(imgui.WindowFlags.NoResize)
          | int(imgui.WindowFlags.NoCollapse)
          | int(imgui.WindowFlags.NoSavedSettings)
          | int(imgui.WindowFlags.NoScrollbar)
      )
      imgui.PushStyleVar(
          int(imgui.StyleVar.WindowPadding), imgui.Vec2(4.0, 4.0)
      )
      imgui.PushStyleVar(int(imgui.StyleVar.WindowBorderSize), 0.0)
      try:
        expanded, _ = imgui.Begin('###TaskKeyframesHud', None, hud_flags)
      finally:
        imgui.PopStyleVar(2)
    else:
      if display_h > 0.0:
        imgui.SetNextWindowPos(
            imgui.Vec2(12.0, max(48.0, display_h - card_h - 88.0)),
            int(imgui.Cond.FirstUseEver),
        )
      imgui.SetNextWindowSize(
          imgui.Vec2(860.0, card_h + 52.0), int(imgui.Cond.FirstUseEver)
      )
      expanded, self._keyframes_window_open = imgui.Begin(
          'Task Keyframes###TaskKeyframesWindow',
          self._keyframes_window_open,
          int(imgui.WindowFlags.HorizontalScrollbar),
      )
    try:
      if not expanded:
        return
      colors = self._theme_colors()
      spec_kfs = (self._spec or {}).get('keyframes') or ()
      card_child_flags = int(imgui.ChildFlags.Borders)
      card_win_flags = int(imgui.WindowFlags.NoScrollbar) | int(
          imgui.WindowFlags.NoScrollWithMouse
      )
      hdr_table_flags = int(imgui.TableFlags.SizingStretchSame) | int(
          imgui.TableFlags.NoPadOuterX
      )
      normal_border = imgui.GetStyleColorVec4(int(imgui.Col.Border))
      normal_child_bg = imgui.GetStyleColorVec4(int(imgui.Col.ChildBg))
      next_hovered_kf_index = -1

      if self._pending_active_kf_index >= 0:
        active_kf_idx = self._pending_active_kf_index
      else:
        active_kf_idx = snap.active_keyframe_index

      for idx, label in enumerate(snap.keyframe_labels):
        if idx > 0:
          imgui.SameLine()
        imgui.PushID(idx)
        is_active = active_kf_idx == idx
        is_hovered = self._hovered_kf_index == idx
        if is_active:
          card_bg = (
              colors['card_pass_hover_bg']
              if is_hovered
              else colors['card_pass_bg']
          )
          card_border = colors['bar_pass']
        else:
          card_bg = (
              colors['card_pending_hover_bg']
              if is_hovered
              else colors['card_pending_bg']
          )
          card_border = colors['card_pending_border']

        imgui.PushStyleVar(int(imgui.StyleVar.ChildRounding), 6.0)
        imgui.PushStyleVar(
            int(imgui.StyleVar.ChildBorderSize), 2.0 if is_active else 1.0
        )
        imgui.PushStyleVar(
            int(imgui.StyleVar.WindowPadding), imgui.Vec2(8.0, 6.0)
        )
        imgui.PushStyleColor(int(imgui.Col.ChildBg), card_bg)
        imgui.PushStyleColor(int(imgui.Col.Border), card_border)
        try:
          feasible = (
              snap.keyframe_feasible[idx]
              if idx < len(snap.keyframe_feasible)
              else True
          )
          desc = ''
          if idx < len(spec_kfs) and isinstance(spec_kfs[idx], dict):
            desc = str(spec_kfs[idx].get('description') or '')
          tip_tail = 'Click to apply · Left/Right arrows step while active.'
          tooltip = _wrap_tooltip(
              f'#{idx} {label}\n{desc}\n{tip_tail}'
              if desc
              else f'#{idx} {label}\n{tip_tail}'
          )

          card_visible = imgui.BeginChild(
              f'##kf_card_{idx}',
              imgui.Vec2(card_w, card_h),
              card_child_flags,
              card_win_flags,
          )
          try:
            if card_visible:
              # Restore theme border and child bg inside the card so inner
              # widgets and tooltips do not inherit card styling.
              imgui.PushStyleColor(int(imgui.Col.Border), normal_border)
              imgui.PushStyleColor(int(imgui.Col.ChildBg), normal_child_bg)
              try:
                content_start = imgui.GetCursorPos()
                imgui.BeginGroup()
                try:
                  if imgui.BeginTable('##kf_hdr', 2, hdr_table_flags):
                    try:
                      imgui.TableSetupColumn(
                          '##kf_title',
                          int(imgui.TableColumnFlags.WidthStretch),
                          1.0,
                      )
                      imgui.TableSetupColumn(
                          '##kf_badge', int(imgui.TableColumnFlags.WidthFixed)
                      )
                      imgui.TableNextRow()
                      imgui.TableNextColumn()
                      imgui.TextUnformatted(f'#{idx} {label}')
                      imgui.TableNextColumn()
                      badge_color = (
                          colors['pass'] if feasible else colors['error']
                      )
                      status_tag = 'FEASIBLE' if feasible else 'IK FAIL'
                      imgui.TextColored(badge_color, status_tag)
                    finally:
                      imgui.EndTable()

                  imgui.TextDisabled(desc or ' ')

                  tex_info = self._thumb_textures.get(idx)
                  inner_w = card_w - 16.0
                  if tex_info is not None:
                    tex_id, thumb_w, thumb_h = tex_info
                    disp_h = min(inner_w * (thumb_h / max(thumb_w, 1)), 126.0)
                    imgui.Image(tex_id, imgui.Vec2(inner_w, disp_h))
                  else:
                    _text_disabled_wrapped(
                        'Active keyframe'
                        if is_active
                        else 'Click card to apply.'
                    )
                finally:
                  imgui.EndGroup()

                hit_w = max(1.0, card_w - 2.0 * float(content_start.x))
                hit_h = max(1.0, card_h - 2.0 * float(content_start.y))
                imgui.SetCursorPos(content_start)
                if imgui.InvisibleButton(
                    '##kf_hit', imgui.Vec2(hit_w, hit_h)
                ):
                  self._apply_keyframe_index(idx)
                if imgui.IsItemHovered():
                  next_hovered_kf_index = idx
                  imgui.SetMouseCursor(int(imgui.MouseCursor.Hand))
                imgui.SetItemTooltip(tooltip)
              finally:
                imgui.PopStyleColor(2)
          finally:
            imgui.EndChild()
        finally:
          imgui.PopStyleColor(2)
          imgui.PopStyleVar(3)
          imgui.PopID()
        if idx == self._scroll_to_kf_index:
          imgui.SetScrollHereX(0.5)
          self._scroll_to_kf_index = -1

      self._hovered_kf_index = next_hovered_kf_index
      if floating_hud and imgui.IsWindowHovered(
          int(imgui.HoveredFlags.RootAndChildWindows)
      ):
        io = imgui.GetIO()
        wheel = float(io.MouseWheel)
        if wheel != 0.0 and not io.KeyShift and not io.KeyCtrl:
          scroll_max_x = float(imgui.GetScrollMaxX())
          if scroll_max_x > 0.0:
            imgui.SetScrollX(
                max(
                    0.0,
                    min(scroll_max_x, float(imgui.GetScrollX()) - wheel * 48.0),
                )
            )
    finally:
      imgui.End()

  def build_toast_gui(self) -> None:
    """Builds a transient non-interactive action confirmation pill."""
    if not self._show_action_toast or not self._toast_text:
      return
    remaining = self._toast_until_mono - time.monotonic()
    if remaining <= 0.0:
      self._toast_text = ''
      return
    alpha = max(0.0, min(1.0, remaining / _TOAST_FADE_SEC))
    io_size = imgui.GetIO().DisplaySize
    display_h = float(io_size.y)
    sb = self._status_bar_window()
    status_bar_h = float(sb[3]) if sb is not None else 28.0
    if self._keyframes_hud_top_y is not None:
      bottom_y = self._keyframes_hud_top_y - 8.0
    elif display_h > 0.0:
      bottom_y = max(60.0, display_h - status_bar_h - 12.0)
    else:
      bottom_y = 480.0
    colors = self._theme_colors()
    toast_flags = (
        int(imgui.WindowFlags.NoTitleBar)
        | int(imgui.WindowFlags.NoDocking)
        | int(imgui.WindowFlags.NoMove)
        | int(imgui.WindowFlags.NoResize)
        | int(imgui.WindowFlags.NoCollapse)
        | int(imgui.WindowFlags.NoSavedSettings)
        | int(imgui.WindowFlags.NoInputs)
        | int(imgui.WindowFlags.NoFocusOnAppearing)
        | int(imgui.WindowFlags.NoNav)
        | int(imgui.WindowFlags.AlwaysAutoResize)
    )
    imgui.SetNextWindowPos(
        imgui.Vec2(12.0, bottom_y),
        int(imgui.Cond.Always),
        imgui.Vec2(0.0, 1.0),
    )
    imgui.PushStyleVar(int(imgui.StyleVar.Alpha), alpha)
    imgui.PushStyleVar(int(imgui.StyleVar.WindowRounding), 6.0)
    imgui.PushStyleVar(
        int(imgui.StyleVar.WindowPadding), imgui.Vec2(10.0, 5.0)
    )
    imgui.PushStyleVar(int(imgui.StyleVar.WindowBorderSize), 1.0)
    imgui.PushStyleColor(int(imgui.Col.WindowBg), colors['card_pending_bg'])
    imgui.PushStyleColor(int(imgui.Col.Border), colors['card_pending_border'])
    try:
      expanded, _ = imgui.Begin('###TaskStatusToast', None, toast_flags)
      try:
        if expanded:
          imgui.TextUnformatted(self._toast_text)
      finally:
        imgui.End()
    finally:
      imgui.PopStyleColor(2)
      imgui.PopStyleVar(4)

  @messages.handler
  def on_build_gui(self, event: messages.BuildGuiEvent) -> None:
    del event
    self.build_task_gui()
    self.build_keyframes_gui()
    self.build_toast_gui()
