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
"""Typed MuJoCo Studio messages for Task Studio plugins."""

import dataclasses

from mujoco.studio import messages


@dataclasses.dataclass(frozen=True)
class PredicateStatus:
  """Live evaluation snapshot for a single declarative task predicate."""

  id: str
  description: str
  passed: bool = False
  progress: float = 0.0
  telemetry: str = ''


@dataclasses.dataclass(frozen=True)
class TaskStatusSnapshot(messages.Snapshot):
  """Latest task-evaluation telemetry streamed from sim to viewer."""

  spec_path: str = ''
  task_name: str = ''
  variant_id: str = ''
  instruction: str = ''
  spec_revision: int = 0
  passed_count: int = 0
  total_count: int = 0
  binary_progress: float = 0.0
  smooth_progress: float = 0.0
  predicates: tuple[PredicateStatus, ...] = ()
  movable_bodies: tuple[str, ...] = ()
  keyframe_labels: tuple[str, ...] = ()
  keyframe_feasible: tuple[bool, ...] = ()
  active_keyframe_index: int = -1
  active_push_body_id: int = -1
  active_push_force: tuple[float, float, float] = (0.0, 0.0, 0.0)
  is_paused: bool = False
  error: str = ''


@dataclasses.dataclass(frozen=True)
class ApplyGoalEvent(messages.Event):
  """Requests the sim to apply the spec's goal poses and joint targets."""


@dataclasses.dataclass(frozen=True)
class AlignPredicateEvent(messages.Event):
  """Requests the sim to snap one predicate's body or joint to its target."""

  predicate_id: str


@dataclasses.dataclass(frozen=True)
class ApplyKeyframeEvent(messages.Event):
  """Requests the sim to apply keyframe `index` and optionally pause physics."""

  index: int
  pause: bool = True


@dataclasses.dataclass(frozen=True)
class PushBodyEvent(messages.Event):
  """Requests a transient external force push on a movable body."""

  body_name: str
  force_n: tuple[float, float, float]
  duration_sec: float = 0.25


@dataclasses.dataclass(frozen=True)
class DragJointEvent(messages.Event):
  """Drives a passive 1-DoF joint during direct 3D viewport dragging.

  When physics is paused the sim sets only this joint's `qpos`; when running or
  in viscous posing mode the sim applies a damped spring torque/force in
  `qfrc_applied` so contacts carry and push objects naturally. Sending
  `active=False` ends the drag and clears the applied joint force.
  """

  joint_id: int
  target_q: float = 0.0
  active: bool = True


@dataclasses.dataclass(frozen=True)
class ReloadTaskSpecEvent(messages.Event):
  """Requests the sim to reload `task_spec.json` from disk."""
