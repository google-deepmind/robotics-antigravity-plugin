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

# /// script
# requires-python = ">=3.10"
# dependencies = [
#     "mujoco>=3.2.0",
#     "numpy>=1.24.0",
# ]
# ///

"""Embodied evaluation validator, CRN comparator, autopsy router, and wrench audit."""

from __future__ import annotations

import argparse
import collections
from collections.abc import Mapping, Sequence
import dataclasses
import functools
import json
import math
import pathlib
import sys

import mujoco
import numpy as np

_SCHEMA_VERSION = "1.0"
VALID_ROUTES = frozenset(
    "hardware_gap skill_gap camera_gap workspace_limit".split()
)
_ROUND: Mapping[str, int] = {
    "window_ms": 3,
    **dict.fromkeys(
        "peak_wrench_n base_slip_mm peak_instant_force_n"
        " peak_rolling_force_n max_slip_mm".split(),
        4,
    ),
    **dict.fromkeys("peak_instant_torque_nm peak_rolling_torque_nm".split(), 5),
    **dict.fromkeys(
        "baseline_success_rate candidate_success_rate success_delta"
        " mcnemar_p_value".split(),
        6,
    ),
}


class _JsonDataclass:
  """Mixin providing JSON serialization with standard per-field rounding."""

  @staticmethod
  def _ser(val: object, digits: int | None = None) -> object:
    if isinstance(val, _JsonDataclass):
      return val.to_dict()
    if isinstance(val, (list, tuple)):
      return [_JsonDataclass._ser(v, digits) for v in val]
    if isinstance(val, float) and digits is not None:
      return round(val, digits)
    return val

  def to_dict(self) -> dict[str, object]:
    if not dataclasses.is_dataclass(self):
      raise TypeError(f"{type(self).__name__} is not a dataclass")
    return {
        f.name: self._ser(getattr(self, f.name), _ROUND.get(f.name))
        for f in dataclasses.fields(self)
    }


@dataclasses.dataclass(frozen=True)
class EpisodeMetrics(_JsonDataclass):
  """Measured outcome and physical telemetry for one CRN evaluation seed."""

  seed: int
  success: bool
  safety_vetoes: int = 0
  blind_drops: int = 0
  peak_wrench_n: float = 0.0
  base_slip_mm: float = 0.0
  camera_occluded: bool = False
  ik_unreachable: bool = False
  failure_note: str = ""


@dataclasses.dataclass(frozen=True)
class EmbodiedEvalReport(_JsonDataclass):
  """Typed Robotics-to-CAD evaluation report (`EmbodiedEvalReport`)."""

  schema_version: str
  report_id: str
  bundle_id: str
  robot: str
  candidate_id: str
  episodes: tuple[EpisodeMetrics, ...]
  suggested_route: str | None = None

  @property
  def success_rate(self) -> float:
    return sum(e.success for e in self.episodes) / len(self.episodes)

  @property
  def total_safety_vetoes(self) -> int:
    return sum(e.safety_vetoes for e in self.episodes)

  @property
  def total_blind_drops(self) -> int:
    return sum(e.blind_drops for e in self.episodes)

  @property
  def max_wrench_n(self) -> float:
    return max(e.peak_wrench_n for e in self.episodes)

  @property
  def max_base_slip_mm(self) -> float:
    return max(e.base_slip_mm for e in self.episodes)

  def to_dict(self) -> dict[str, object]:
    return {
        **super().to_dict(),
        "summary": {
            "episode_count": len(self.episodes),
            "success_rate": round(self.success_rate, 6),
            "total_safety_vetoes": self.total_safety_vetoes,
            "total_blind_drops": self.total_blind_drops,
            "max_wrench_n": round(self.max_wrench_n, 4),
            "max_base_slip_mm": round(self.max_base_slip_mm, 4),
        },
    }


@dataclasses.dataclass(frozen=True)
class CrnComparisonResult(_JsonDataclass):
  """Paired Common Random Numbers statistical verdict between two candidates."""

  baseline_id: str
  candidate_id: str
  matched_seeds: int
  baseline_success_rate: float
  candidate_success_rate: float
  success_delta: float
  candidate_only_wins: int
  baseline_only_wins: int
  mcnemar_p_value: float
  candidate_safety_vetoes: int
  candidate_blind_drops: int
  verdict: str
  reasons: tuple[str, ...]


@dataclasses.dataclass(frozen=True)
class FailureAutopsy(_JsonDataclass):
  """Deterministic root-cause routing output for a co-design iteration."""

  route: str
  failed_episodes: int
  total_episodes: int
  evidence: tuple[str, ...]
  recommended_action: str


@dataclasses.dataclass(frozen=True)
class ContactWrenchSummary(_JsonDataclass):
  """Peak per-partner contact force, CoM torque, and XY slip in MuJoCo."""

  target_bodies: tuple[str, ...]
  steps_recorded: int
  window_ms: float
  peak_instant_force_n: float
  peak_rolling_force_n: float
  peak_instant_torque_nm: float
  peak_rolling_torque_nm: float
  max_slip_mm: float
  peak_step_index: int


def _as_str(val: object, name: str) -> str:
  if not isinstance(val, str) or not val.strip():
    raise ValueError(f"{name} must be a non-empty string, got {val!r}")
  return val.strip()


def _as_bool(val: object, name: str) -> bool:
  if not isinstance(val, bool):
    raise ValueError(f"{name} must be a boolean, got {val!r}")
  return val


def _as_int(val: object, name: str, min_val: int | None = None) -> int:
  if isinstance(val, bool) or not isinstance(val, int):
    raise ValueError(f"{name} must be an integer, got {val!r}")
  if min_val is not None and val < min_val:
    raise ValueError(f"{name} must be >= {min_val}, got {val}")
  return val


def _as_nonneg_float(val: object, name: str) -> float:
  if isinstance(val, bool) or not isinstance(val, (int, float)):
    raise ValueError(f"{name} must be a finite number, got {val!r}")
  num = float(val)
  if not math.isfinite(num) or num < 0.0:
    raise ValueError(f"{name} must be finite and >= 0, got {val!r}")
  return num


def validate_eval_report(raw: Mapping[str, object]) -> EmbodiedEvalReport:
  """Validates a raw JSON mapping against `EmbodiedEvalReport`."""
  req = "schema_version report_id bundle_id robot candidate_id episodes".split()
  if missing := [k for k in req if k not in raw]:
    raise ValueError(f"Missing required report keys: {', '.join(missing)}")

  schema_ver = _as_str(raw["schema_version"], "schema_version")
  if schema_ver != _SCHEMA_VERSION:
    raise ValueError(f"Unsupported schema_version {schema_ver!r}")

  raw_eps = raw["episodes"]
  bad = isinstance(raw_eps, (str, bytes)) or not isinstance(raw_eps, Sequence)
  if bad or not raw_eps:
    raise ValueError("episodes must be a non-empty list")

  episodes: list[EpisodeMetrics] = []
  seen: set[int] = set()
  for i, entry in enumerate(raw_eps):
    p = f"episodes[{i}]"
    if (
        not isinstance(entry, Mapping)
        or "seed" not in entry
        or "success" not in entry
    ):
      raise ValueError(f"{p} must be an object with 'seed' and 'success'")
    note = entry.get("failure_note", "")
    if not isinstance(note, str):
      raise ValueError(f"{p}.failure_note must be a string")
    g = entry.get
    ep = EpisodeMetrics(
        _as_int(entry["seed"], f"{p}.seed"),
        _as_bool(entry["success"], f"{p}.success"),
        _as_int(g("safety_vetoes", 0), f"{p}.safety_vetoes", 0),
        _as_int(g("blind_drops", 0), f"{p}.blind_drops", 0),
        _as_nonneg_float(g("peak_wrench_n", 0.0), f"{p}.peak_wrench_n"),
        _as_nonneg_float(g("base_slip_mm", 0.0), f"{p}.base_slip_mm"),
        _as_bool(g("camera_occluded", False), f"{p}.camera_occluded"),
        _as_bool(g("ik_unreachable", False), f"{p}.ik_unreachable"),
        note.strip(),
    )
    if ep.seed in seen:
      raise ValueError(f"Duplicate episode seed {ep.seed} in report")
    seen.add(ep.seed)
    episodes.append(ep)

  route: str | None = None
  if (raw_route := raw.get("suggested_route")) is not None:
    route = _as_str(raw_route, "suggested_route")
    if route not in VALID_ROUTES:
      raise ValueError(f"Invalid suggested_route: {route!r}")

  rid, bid, rob, cid = (
      _as_str(raw[k], k)
      for k in ("report_id", "bundle_id", "robot", "candidate_id")
  )
  return EmbodiedEvalReport(
      schema_ver, rid, bid, rob, cid, tuple(episodes), route
  )


def _exact_mcnemar_two_sided_p(wins_b: int, wins_c: int) -> float:
  """Computes overflow-safe exact two-sided McNemar binomial p-value."""
  n_disc = wins_b + wins_c
  if n_disc == 0:
    return 1.0
  k_min = min(wins_b, wins_c)
  tail = sum(math.comb(n_disc, i) for i in range(k_min + 1)) / (1 << n_disc)
  return min(1.0, 2.0 * tail)


def compare_crn_candidates(
    baseline: EmbodiedEvalReport,
    candidate: EmbodiedEvalReport,
    alpha: float = 0.05,
    max_base_slip_mm: float | None = None,
    max_wrench_n: float | None = None,
) -> CrnComparisonResult:
  """Compares paired CRN baseline and candidate reports with safety gates.

  Args:
    baseline: Baseline evaluation report.
    candidate: Candidate evaluation report sharing the exact same seed set.
    alpha: Two-sided McNemar significance threshold in (0, 1).
    max_base_slip_mm: Optional hard upper bound on per-episode `base_slip_mm`.
      When omitted (`None`), slip gating is skipped.
    max_wrench_n: Optional hard upper bound on per-episode `peak_wrench_n`.
      When omitted (`None`), wrench gating is skipped.
  """
  if not 0.0 < alpha < 1.0:
    raise ValueError(f"alpha must be in (0, 1), got {alpha}")
  if max_base_slip_mm is not None and (
      not math.isfinite(max_base_slip_mm) or max_base_slip_mm < 0.0
  ):
    raise ValueError("max_base_slip_mm must be finite and >= 0")
  if max_wrench_n is not None and (
      not math.isfinite(max_wrench_n) or max_wrench_n <= 0.0
  ):
    raise ValueError("max_wrench_n must be finite and > 0")
  base_map = {ep.seed: ep for ep in baseline.episodes}
  cand_map = {ep.seed: ep for ep in candidate.episodes}
  if base_map.keys() != cand_map.keys():
    miss = sorted(base_map.keys() - cand_map.keys())
    extra = sorted(cand_map.keys() - base_map.keys())
    raise ValueError(f"Paired CRN seed mismatch: missing={miss}, extra={extra}")

  wins_b = sum(
      cand_map[s].success and not e.success for s, e in base_map.items()
  )
  wins_c = sum(
      e.success and not cand_map[s].success for s, e in base_map.items()
  )
  p_val = _exact_mcnemar_two_sided_p(wins_b, wins_c)
  delta = candidate.success_rate - baseline.success_rate
  vetoes, blinds = candidate.total_safety_vetoes, candidate.total_blind_drops
  n_eps = len(candidate.episodes)
  slip_failures = (
      sum(e.base_slip_mm > max_base_slip_mm for e in candidate.episodes)
      if max_base_slip_mm is not None
      else 0
  )
  wrench_failures = (
      sum(e.peak_wrench_n > max_wrench_n for e in candidate.episodes)
      if max_wrench_n is not None
      else 0
  )
  reasons: list[str] = []

  if vetoes > 0 or blinds > 0 or slip_failures > 0 or wrench_failures > 0:
    verdict = "REJECT"
    if vetoes > 0:
      reasons.append(f"Hard safety gate failed: {vetoes} safety vetoes.")
    if blinds > 0:
      reasons.append(f"Hard verification gate failed: {blinds} blind drops.")
    if slip_failures > 0:
      reasons.append(
          f"Hard slip gate failed: {slip_failures}/{n_eps} exceeded"
          f" {max_base_slip_mm:.1f} mm slip."
      )
    if wrench_failures > 0:
      reasons.append(
          f"Hard wrench gate failed: {wrench_failures}/{n_eps} exceeded"
          f" {max_wrench_n:.1f} N wrench."
      )
  elif wins_b > wins_c and p_val < alpha:
    verdict = "ADOPT"
    reasons.append(f"Improved {delta:+.1%} (p={p_val:.4f}, b={wins_b}).")
  elif wins_c > wins_b and p_val < alpha:
    verdict = "REJECT"
    reasons.append(f"Regressed {delta:+.1%} (p={p_val:.4f}, c={wins_c}).")
  else:
    verdict = "INCONCLUSIVE"
    reasons.append(f"Inconclusive ({delta:+.1%}, p={p_val:.4f}).")

  return CrnComparisonResult(
      baseline.candidate_id,
      candidate.candidate_id,
      len(base_map),
      baseline.success_rate,
      candidate.success_rate,
      delta,
      wins_b,
      wins_c,
      p_val,
      vetoes,
      blinds,
      verdict,
      tuple(reasons),
  )


_ROUTE_ACTIONS: Mapping[str, str] = {
    "hardware_gap": (
        "Modify CAD/anchors and re-export via printable-cad-to-mujoco."
    ),
    "workspace_limit": (
        "Relocate fixtures inside reach or redesign handle offset."
    ),
    "camera_gap": (
        "Add unoccluded wrist scan pose, close-up crops, and a fail-closed"
        " visual verification gate."
    ),
    "skill_gap": (
        "Iterate controller waypoints, grasp force, or retries before CAD."
    ),
}


def route_failure_autopsy(
    report: EmbodiedEvalReport,
    max_wrench_n: float = 15.0,
    max_base_slip_mm: float = 3.0,
) -> FailureAutopsy:
  """Routes failures by precedence: hardware > workspace > camera > skill."""
  if max_wrench_n <= 0.0 or max_base_slip_mm < 0.0:
    raise ValueError("max_wrench_n must be > 0 and max_base_slip_mm >= 0")

  eps = report.episodes
  n = len(eps)
  n_fail = sum(not e.success for e in eps)
  n_veto = sum(e.safety_vetoes > 0 for e in eps)
  n_w = sum(e.peak_wrench_n > max_wrench_n for e in eps)
  n_s = sum(e.base_slip_mm > max_base_slip_mm for e in eps)
  n_u = sum(e.ik_unreachable for e in eps)
  n_c = sum(e.camera_occluded or e.blind_drops > 0 for e in eps)

  ev: list[str] = []
  if n_w or n_s or report.suggested_route == "hardware_gap":
    route = "hardware_gap"
    if n_w:
      ev.append(f"{n_w}/{n} exceeded {max_wrench_n:.1f} N wrench.")
    if n_s:
      ev.append(f"{n_s}/{n} exceeded {max_base_slip_mm:.1f} mm slip.")
    if not ev:
      ev.append("Flagged hardware_gap.")
  elif n_u or report.suggested_route == "workspace_limit":
    route = "workspace_limit"
    ev.append(
        f"{n_u}/{n} ik_unreachable." if n_u else "Flagged workspace_limit."
    )
  elif n_c or report.suggested_route == "camera_gap":
    route = "camera_gap"
    ev.append(
        f"{n_c}/{n} occlusion/blind drops." if n_c else "Flagged camera_gap."
    )
  else:
    route = "skill_gap"
    if n_fail:
      ev.append(f"{n_fail}/{n} failed within physical bounds.")

  if n_veto:
    ev.append(f"{n_veto}/{n} safety vetoes ({report.total_safety_vetoes}).")
  if route == "skill_gap" and not n_fail and not n_veto:
    ev.append(f"All {n} episodes succeeded with 0 safety vetoes.")
    action = "All episodes passed; no failure remediation is needed."
  else:
    action = _ROUTE_ACTIONS[route]
  return FailureAutopsy(route, n_fail, n, tuple(ev), action)


def _measure_step_contact_wrench(
    model: mujoco.MjModel,
    data: mujoco.MjData,
    target_body_ids: frozenset[int],
) -> tuple[np.ndarray, np.ndarray]:
  """Measures peak per-partner world-frame contact force and CoM torque."""
  z3 = functools.partial(np.zeros, 3, dtype=np.float64)
  pair_f: dict[tuple[int, int], np.ndarray] = collections.defaultdict(z3)
  pair_t: dict[tuple[int, int], np.ndarray] = collections.defaultdict(z3)
  buf = np.zeros(6, dtype=np.float64)

  for idx in range(int(data.ncon)):
    c = data.contact[idx]
    if c.efc_address < 0 or c.geom1 < 0 or c.geom2 < 0:
      continue
    b1, b2 = int(model.geom_bodyid[c.geom1]), int(model.geom_bodyid[c.geom2])
    in1, in2 = b1 in target_body_ids, b2 in target_body_ids
    if in1 == in2:
      continue
    tid, pid = (b2, b1) if in2 else (b1, b2)
    mujoco.mj_contactForce(model, data, idx, buf)
    rot = np.asarray(c.frame, dtype=np.float64).reshape((3, 3)).T
    sign = 1.0 if in2 else -1.0
    fw = sign * (rot @ buf[:3])
    lever = np.asarray(c.pos, float) - np.asarray(data.xipos[tid], float)
    tw = sign * (rot @ buf[3:]) + np.cross(lever, fw)
    pair_f[(tid, pid)] += fw
    pair_t[(tid, pid)] += tw

  if not pair_f:
    return z3(), z3()
  return (
      max(pair_f.values(), key=lambda v: float(np.linalg.norm(v))),
      max(pair_t.values(), key=lambda v: float(np.linalg.norm(v))),
  )


def _rolling_peak(values: Sequence[float], window_steps: int) -> float:
  if not values:
    return 0.0
  arr = np.asarray(values, dtype=np.float64)
  win = max(1, min(window_steps, len(arr)))
  cs = np.concatenate(([0.0], np.cumsum(arr)))
  return float(np.max((cs[win:] - cs[:-win]) / float(win)))


def step_and_record_contact_wrenches(
    model: mujoco.MjModel,
    data: mujoco.MjData,
    target_body_names: Sequence[str],
    n_steps: int,
    window_ms: float = 10.0,
    slip_body_names: Sequence[str] | None = None,
) -> ContactWrenchSummary:
  """Steps MuJoCo `n_steps` times and records peak contact wrench and XY slip.

  Pass only the unwelded baseplate body in `slip_body_names` when
  `target_body_names` includes articulated child bodies so hinge motion is not
  counted as base slip. Do not chunk a rollout across multiple calls, because
  each call resets `init_xy` and breaks the `window_ms` rolling window.
  """
  if n_steps < 1 or window_ms <= 0.0 or not target_body_names:
    raise ValueError("Invalid n_steps, window_ms, or target_body_names")
  resolved: dict[str, int] = {}
  for name in target_body_names:
    bid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, name)
    if bid < 0:
      raise ValueError(f"Body {name!r} not found in MuJoCo model")
    resolved[name] = int(bid)
  body_ids = frozenset(resolved.values())

  if slip_body_names is None:
    slip_body_ids = body_ids
  else:
    if not slip_body_names:
      raise ValueError("slip_body_names must not be empty when provided")
    slip_ids: list[int] = []
    for name in slip_body_names:
      bid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, name)
      if bid < 0:
        raise ValueError(f"Body {name!r} not found in MuJoCo model")
      slip_ids.append(int(bid))
    slip_body_ids = frozenset(slip_ids)

  mujoco.mj_forward(model, data)
  init_xy = {
      b: np.array(data.xpos[b, :2], dtype=np.float64) for b in slip_body_ids
  }
  f_mags, t_mags, max_slip_m = [], [], 0.0
  for _ in range(n_steps):
    mujoco.mj_step(model, data)
    fv, tv = _measure_step_contact_wrench(model, data, body_ids)
    f_mags.append(float(np.linalg.norm(fv)))
    t_mags.append(float(np.linalg.norm(tv)))
    for b, xy0 in init_xy.items():
      d_m = float(np.linalg.norm(data.xpos[b, :2] - xy0))
      max_slip_m = max(max_slip_m, d_m)

  dt = max(float(model.opt.timestep), 1e-6)
  win_steps = max(1, int(round((window_ms / 1000.0) / dt)))
  peak_idx = int(np.argmax(np.asarray(f_mags, dtype=np.float64)))
  return ContactWrenchSummary(
      tuple(resolved),
      n_steps,
      window_ms,
      max(f_mags),
      _rolling_peak(f_mags, win_steps),
      max(t_mags),
      _rolling_peak(t_mags, win_steps),
      max_slip_m * 1000.0,
      peak_idx,
  )


def build_arg_parser() -> argparse.ArgumentParser:
  """Constructs the CLI argument parser."""
  p = argparse.ArgumentParser(description="Validate, compare CRN, and autopsy.")
  sub = p.add_subparsers(dest="command", required=True)
  sub.add_parser("validate").add_argument(
      "--report", type=pathlib.Path, required=True
  )
  p_cmp = sub.add_parser("compare")
  p_cmp.add_argument("--baseline", type=pathlib.Path, required=True)
  p_cmp.add_argument("--candidate", type=pathlib.Path, required=True)
  p_cmp.add_argument("--alpha", type=float, default=0.05)
  p_cmp.add_argument("--max-base-slip-mm", type=float, default=None)
  p_cmp.add_argument("--max-wrench-n", type=float, default=None)
  p_aut = sub.add_parser("autopsy")
  p_aut.add_argument("--report", type=pathlib.Path, required=True)
  p_aut.add_argument("--max-wrench-n", type=float, default=15.0)
  p_aut.add_argument("--max-base-slip-mm", type=float, default=3.0)
  return p


def main(argv: Sequence[str] | None = None) -> int:
  """CLI entry point returning 0 on success and 1 on rejected comparison."""
  args = build_arg_parser().parse_args(argv)

  def _load(path: pathlib.Path) -> EmbodiedEvalReport:
    raw = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(raw, dict):
      raise ValueError(f"Report at {path} must be a JSON object")
    return validate_eval_report(raw)

  if args.command == "validate":
    out, rc = _load(args.report).to_dict(), 0
  elif args.command == "compare":
    b, c = _load(args.baseline), _load(args.candidate)
    res = compare_crn_candidates(
        b,
        c,
        float(args.alpha),
        max_base_slip_mm=args.max_base_slip_mm,
        max_wrench_n=args.max_wrench_n,
    )
    out, rc = res.to_dict(), 0 if res.verdict != "REJECT" else 1
  elif args.command == "autopsy":
    w, s = float(args.max_wrench_n), float(args.max_base_slip_mm)
    out, rc = route_failure_autopsy(_load(args.report), w, s).to_dict(), 0
  else:
    raise ValueError(f"Unsupported command: {args.command}")
  print(json.dumps(out, indent=2))
  return rc


if __name__ == "__main__":
  sys.exit(main())
