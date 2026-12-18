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
r"""Gemini video critic for robot gestures: checklist, rating and threshold.

Records the peak arm posture in four non-overlapping parts (upper arm, forearm,
wrist and hand alignment, and hand landmark), and enforces the posture score
cap in code.

Compares a rendered robot gesture with videos of people doing the gesture:

  checklist  Writes the 2-4 elements that define the gesture from the human
             videos, plus style differences to ignore.
  rate       Scores the robot clip against each human video (0-100) and marks
             every checklist element yes / partial / no. A partial element
             caps a score at 55 and a missing one at 40.
  calibrate  Sets the pass threshold from how human videos score: other
             people against the references, or each reference against itself.
  sheet      Writes a contact sheet of a video for visual inspection when no
             GEMINI_API_KEY is available.

Usage:
  python gesture_critic.py checklist --prompt "Wave hello" \
      --human a.mp4 b.mp4 --out checklist.json
  python gesture_critic.py rate --prompt "Wave hello" --human a.mp4 b.mp4 \
      --robot out/round0.mp4 --robot_closeup out/round0_closeup.mp4 \
      --checklist checklist.json --out out/round0_review.json
"""

from __future__ import annotations

import argparse
from collections.abc import Callable, Sequence
import concurrent.futures
import itertools
import json
import os
import pathlib
import re
import statistics
import sys
import tempfile
import time
from typing import Any

# Lets the sibling module import when this file is not run as a script.
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
# pylint: disable=g-import-not-at-top,wrong-import-position
import cv2
import gesture_video
import numpy as np

try:
  from google import genai  # pylint: disable=g-import-not-at-top
except ImportError:  # `sheet` works without the SDK.
  genai = None

DEFAULT_MODEL = "gemini-4-hydrogen"
DEFAULT_THRESHOLD = 70.0
THRESHOLD_FLOOR = 60.0
PARTIAL_MAX_SCORE = 55.0
MISSING_MAX_SCORE = 40.0
# Capability shim (remove when video models see fast motion natively):
# Gemini samples video at about 1 frame per second unless told otherwise, which
# misses quick repeated motions (a 3 Hz hand pump looks like a single raise).
# The clips are therefore replayed slower AND sampled at a higher rate: with
# these defaults the model sees 10 frames per second of the original motion.
DEFAULT_SLOWDOWN = 2.0
DEFAULT_SAMPLE_FPS = 5.0
# Waits between attempts when the model is overloaded (HTTP 429 / 5xx).
RETRY_WAITS_S = (10.0, 20.0, 40.0, 60.0, 60.0)
_MAX_INLINE_BYTES = 18 * 1024 * 1024
_MAX_HEIGHT = 480
_CALL_TIMEOUT_MS = 5 * 60 * 1000
_TRANSIENT = re.compile(
    r"\b(429|500|502|503|504)\b|UNAVAILABLE|RESOURCE_EXHAUSTED|overloaded"
    r"|high demand|DEADLINE|timed? ?out",
    re.IGNORECASE,
)
_NUMBERING = re.compile(r"^\s*(?:\d+[.)]|[-*])\s+")

DEFAULT_ROBOT_LIMITS = """\
- The robot's legs and base stay fixed; it does not step, squat or sit.
- Its clip always ends by returning to its rest pose, while the human video \
may stop during the hold.
- The motion is a few seconds long and blended smoothly between a few key \
poses, so very fast oscillations cannot be reproduced exactly.
- Its hands may have fewer fingers or fewer degrees of freedom than a human \
hand; compare the intended hand shape."""

# Each part is a str (text) or `(mime_type, bytes)`.
Part = str | tuple[str, bytes]
GenerateFn = Callable[[Sequence[Part], int], str]

_CHECKLIST_PROMPT = """\
The videos above each show a PERSON performing the same gesture. The \
instruction they illustrate is: "{prompt}". The videos play at 1/{slowdown:g} \
of real speed.

Write the checklist a judge will use to decide whether a ROBOT performs this \
gesture the way these people do.

Watch what the body actually does, in particular HOW each motion is made:
- which body part moves and where it hinges: the fingers, the hand at the \
wrist, the forearm at the elbow, the whole arm at the shoulder, the head, or \
the torso; and which parts stay still;
- the direction of travel relative to the person's own body: toward and away \
from the face, side to side, up and down, forward and back;
- whether the motion repeats. Step through the video and COUNT the \
back-and-forth (or up-and-down) cycles of the defining motion in each video. \
Small quick repeats count: a hand that is raised and then pumped, shaken or \
bounced several times is a repeated motion, not a single raise.

"elements": 2 to 4 short sentences, each one thing that ALL the videos share \
and without which an observer would not call it this gesture. Put the \
defining motion in its own element and state its body part, hinge, direction \
and repetition (e.g. "repeated at least 3 times"). Describe the body only: if \
the people hold an object, describe the hand and arm motion, not the object. \
Do NOT name a specific hand or arm (left or right) unless the instruction \
itself names one: say "one arm" instead. Do not make the starting or resting \
pose an element.

"posture": the pose of the gesturing arm at the PEAK of the gesture (the \
held pose, or the far end of the stroke), described in 4 non-overlapping \
parts relative to the person's own body so someone could reproduce it \
without the video:
- "upper_arm": where the upper arm points from the shoulder (down along the \
body, out to the side, forward, up) and roughly how high the elbow sits \
relative to the shoulder;
- "forearm": the elbow bend (straight, ~90 degrees, or sharp acute bend) and \
the direction the forearm itself runs from the elbow to the wrist (inward \
toward the midline, outward, straight up/vertical, forward, or backward);
- "wrist_and_hand": whether the wrist stays straight in line with the \
forearm or bends sharply (and which way), plus the hand shape, finger \
direction, and which way the palm faces;
- "hand_place": the body landmark the hand or fingertips end at or point to, \
on which side, and how close (touching, a few centimetres, far).
Write "" for a part that differs between the videos.

"ignore": differences that are personal style and must not count (e.g. which \
hand, speed, standing or sitting). Do NOT list the elbow, forearm or hand \
position here: they are judged through "posture".

ROBOT LIMITS:
{limits}
Leave out any element the robot cannot do under these limits, or restate it \
as the closest thing it can do.

Respond with ONLY JSON:
{{"description": "<two sentences: what the people do>",
 "cycles_per_video": [<cycles of the defining motion in video 1>, ...],
 "elements": ["<element>", "..."],
 "posture": {{"upper_arm": "", "forearm": "", "wrist_and_hand": "",
             "hand_place": ""}},
 "ignore": ["<style difference>", "..."]}}
"""

_POSTURE_PARTS = ("upper_arm", "forearm", "wrist_and_hand", "hand_place")
_POSTURE_ELEMENT = (
    "At the peak of the gesture the gesturing arm is posed like the people's: "
)

_POSTURE_RULE = """\
Posture: the LAST element describes the arm's pose at the peak of the \
gesture in 4 parts. Before marking it, pause VIDEO B at its peak and inspect \
BOTH the front/close-up view AND the 45-degree side view carefully. Write \
what the robot's arm ACTUALLY does for each part in "generated_posture", \
then mark each part in "posture_match":
- "yes": matches the people's direction, alignment, and landmark (minor \
  10-15 degree or few-centimetre embodiment differences are fine);
- "partial": right general direction/landmark, but noticeably off in height, \
  angle, or distance;
- "no": wrong segment direction, wrong wrist alignment, or wrong landmark. \
  In particular, check the 45-degree view for whether the forearm runs \
  vertical or backward instead of angling inward/forward like the human, and \
  check the close-up for whether the wrist is sharply bent (~45-90 degrees) \
  to compensate for a misaligned forearm when the human's wrist is straight \
  in line with the forearm. Body proportions do not excuse a wrong segment \
  direction or a sharply bent wrist where the human's is straight. For \
  cyclic motions (such as waving or pumping), check BOTH ends of the cycle \
  so the upper arm/elbow stays consistent rather than swinging wildly across \
  the torso or straightening unnaturally between strokes.
Mark the last element:
- "yes" ONLY if there are NO "no" parts and at most ONE "partial" part;
- "no" if two or more parts are "no";
- "partial" otherwise (any single "no", or two or more "partial").
For every part that is not "yes", add one entry to key_differences naming \
the part, what the robot does, and what the people do, and give a concrete \
joint/pose fix in suggestions.
"""

_RATE_PROMPT = """\
You are an expert in human gesture and motion analysis, evaluating a robot \
gesture generator.

VIDEO A is a REFERENCE clip of a HUMAN performing a gesture.
VIDEO B is a GENERATED clip of a ROBOT that is supposed to perform the same \
gesture.
The intended gesture (the prompt given to the robot) is: "{prompt}".
{views}

ROBOT LIMITS (what the robot in VIDEO B can physically do):
{limits}
Treat any difference that exists ONLY because of these limits like an \
embodiment difference: do not lower any score for it and do not list it in \
key_differences.

Judge how well the ROBOT's motion in VIDEO B matches the HUMAN's motion in \
VIDEO A. IGNORE differences that come only from embodiment or filming: \
appearance, body proportions, clothing, lighting, background, camera angle, \
framing and small offsets in start time.

Left/right always means each body's OWN left/right. Unless the prompt names a \
hand, the robot may use EITHER hand: do not penalize a different hand than \
the human's. Directions (left, right, up, down, forward) are relative to the \
body's own frame and are NEVER mirrored. If the robot's direction differs \
from the intended one by more than about 45 degrees, set \
direction_match=false and overall_match <= 40.

Essential elements: the elements below DEFINE this gesture. Check each one in \
VIDEO B and report them in "essential_elements" in the same order with the \
same wording:
{elements}
For each element decide what VIDEO B shows:
- "yes": clearly there AND made the way the element says (the same body part \
moves, hinging at the same joint, in the same direction, repeated as stated);
- "partial": there but much weaker, or made a different way than the element \
says (a different body part moves, a different direction, a single stroke \
where the element says repeated);
- "no": absent.
An element that names the left or right arm or hand is met by either one \
unless the prompt names a hand. Look at the close-up view for hand and head \
motion before deciding. Differences that are only personal style and must NOT \
lower any score: {ignore}.
{posture_rule}Repetition: {cycles_rule} COUNT the back-and-forth (or up-and-down) cycles \
of the defining motion in VIDEO A and in VIDEO B and report them as \
"reference_cycles" and "generated_cycles" (1 = performed once, no repeat). \
A missing or single repetition is NOT excused by embodiment or by the robot \
limits. If any element is "no": same_gesture=false and overall_match <= 40. \
Otherwise, if any is "partial": overall_match <= 55.

Score each dimension from 1 (very poor) to 5 (essentially identical): \
gesture_identity, arm_trajectory, hand_shape, timing_rhythm, naturalness. \
Give overall_match from 0 to 100 (100 = indistinguishable motion).

First describe each video's motion carefully, then score. Respond with ONLY \
JSON:
{{"reference_description": "<what the human does, phase by phase>",
 "generated_description": "<what the robot does, phase by phase>",
 "reference_cycles": 1, "generated_cycles": 1,
 "generated_posture": {{"upper_arm": "", "forearm": "", "wrist_and_hand": "",
                       "hand_place": ""}},
 "posture_match": {{"upper_arm": "yes|partial|no", "forearm": "yes|partial|no",
                   "wrist_and_hand": "yes|partial|no",
                   "hand_place": "yes|partial|no"}},
 "essential_elements": [{{"element": "<element>", "robot": "yes|partial|no"}}],
 "same_gesture": true, "direction_match": true,
 "gesture_identity": 1, "arm_trajectory": 1, "hand_shape": 1,
 "timing_rhythm": 1, "naturalness": 1, "overall_match": 0,
 "key_differences": ["<most important difference>", "..."],
 "suggestions": ["<concrete change to make the robot match better>", "..."]}}
"""

_HUMAN_VIEWS = (
    "VIDEO B here is a second PERSON, not a robot; judge it exactly as you"
    " would judge the robot."
)


def slow_video(path: str, slowdown: float = DEFAULT_SLOWDOWN) -> bytes:
  """Re-encodes a video `slowdown` times slower, at most 480 px high."""
  frames, fps = gesture_video.read_video(path)
  h, w = frames[0].shape[:2]
  scale = min(1.0, _MAX_HEIGHT / h)
  size = (int(w * scale) // 2 * 2, int(h * scale) // 2 * 2)
  if size != (w, h):
    frames = [cv2.resize(f, size) for f in frames]
  with tempfile.TemporaryDirectory() as tmp:
    out = os.path.join(tmp, "v.mp4")
    gesture_video.write_video(out, frames, fps / max(slowdown, 1e-6))
    return pathlib.Path(out).read_bytes()


def contact_sheet(
    path: str, columns: int = 4, rows: int = 2, tile_width: int = 640
) -> np.ndarray:
  """Evenly spaced frames of a video tiled into one RGB image."""
  frames, _ = gesture_video.read_video(path)
  picks = np.linspace(0, len(frames) - 1, columns * rows).astype(int)
  h, w = frames[0].shape[:2]
  size = (tile_width, int(h * tile_width / w) // 2 * 2)
  tiles = [cv2.resize(frames[i], size) for i in picks]
  return np.vstack(
      [np.hstack(tiles[r * columns : (r + 1) * columns]) for r in range(rows)]
  )


def with_retries(
    generate: GenerateFn,
    waits: Sequence[float] = RETRY_WAITS_S,
    sleep: Callable[[float], None] = time.sleep,
) -> GenerateFn:
  """Retries a model call that fails because the service is overloaded."""

  def retrying(parts: Sequence[Part], seed: int) -> str:
    for wait in waits:
      try:
        return generate(parts, seed)
      except Exception as e:  # pylint: disable=broad-exception-caught
        if not _TRANSIENT.search(str(e)):
          raise
        print(f"critic busy, retrying in {wait:g} s: {str(e)[:80]}")
        sleep(wait)
    return generate(parts, seed)

  return retrying


def make_generate(
    model: str, api_key: str, sample_fps: float = DEFAULT_SAMPLE_FPS
) -> GenerateFn:
  """Returns a `GenerateFn` that calls a Gemini model."""
  if genai is None:
    raise RuntimeError("install the SDK first: pip install google-genai")
  client = genai.Client(
      api_key=api_key,
      http_options=genai.types.HttpOptions(
          # Without a limit a stalled connection blocks the command forever.
          timeout=_CALL_TIMEOUT_MS,
          retry_options=genai.types.HttpRetryOptions(attempts=4),
      ),
  )

  def generate(parts: Sequence[Part], seed: int) -> str:
    contents = []
    for p in parts:
      if isinstance(p, str):
        contents.append(genai.types.Part(text=p))
      else:
        contents.append(
            genai.types.Part(
                inline_data=genai.types.Blob(data=p[1], mime_type=p[0]),
                video_metadata=genai.types.VideoMetadata(fps=sample_fps),
            )
        )
    config = genai.types.GenerateContentConfig(
        temperature=0.4, seed=seed, response_mime_type="application/json"
    )
    response = client.models.generate_content(
        model=model, contents=contents, config=config
    )
    return response.text or ""

  return with_retries(generate)


def _parse_json(text: str) -> dict[str, Any]:
  cleaned = re.sub(r"```(?:json)?", "", text or "").strip()
  start, end = cleaned.find("{"), cleaned.rfind("}")
  if start < 0 or end <= start:
    raise ValueError(f"no JSON object in model response: {text[:200]!r}")
  value = json.loads(cleaned[start : end + 1])
  if not isinstance(value, dict):
    raise ValueError("model response is not a JSON object")
  return value


def _count(value: Any) -> int | None:
  try:
    return max(0, int(round(float(value))))
  except (TypeError, ValueError):
    return None


def parse_review(text: str, human_cycles: int = 1) -> dict[str, Any]:
  """Parses one review and enforces the rubric's score caps.

  The caps are applied here as well as stated in the prompt, because the
  model sometimes marks an element "partial" and still returns a high score.

  Args:
    text: Raw model output.
    human_cycles: Times the people repeat the defining motion (from the
      checklist). When it is 2 or more and the review counts fewer than 2 cycles
      in the candidate, the score is capped like a partial element.

  Returns:
    The review with `overall_match` clipped to 0-100 and capped, and
    `single_stroke` set when the repetition cap applied.

  Raises:
    ValueError: If the output has no JSON object or no `overall_match`.
  """
  review = _parse_json(text)
  if "overall_match" not in review:
    raise ValueError("review has no overall_match")
  score = float(min(100.0, max(0.0, float(review["overall_match"]))))
  same = bool(review.get("same_gesture", True))
  if not bool(review.get("direction_match", True)):
    same, score = False, min(score, MISSING_MAX_SCORE)
  elements = []
  for item in review.get("essential_elements") or []:
    if isinstance(item, dict) and item.get("element"):
      mark = str(item.get("robot", "")).strip().lower()
      elements.append({
          "element": _NUMBERING.sub("", str(item["element"])).strip(),
          "robot": mark if mark in ("yes", "partial", "no") else "partial",
      })
  pm = review.get("posture_match")
  if isinstance(pm, dict) and elements:
    pvals = [
        str(pm.get(k, "")).strip().lower()
        for k in _POSTURE_PARTS
        if k in pm and str(pm.get(k, "")).strip()
    ]
    n_no = sum(v == "no" for v in pvals)
    n_part = sum(v == "partial" for v in pvals)
    if n_no >= 2:
      elements[-1]["robot"] = "no"
    elif n_no >= 1 or n_part >= 2:
      if elements[-1]["robot"] == "yes":
        elements[-1]["robot"] = "partial"
  marks = {e["robot"] for e in elements}
  if "no" in marks:
    same, score = False, min(score, MISSING_MAX_SCORE)
  elif "partial" in marks:
    score = min(score, PARTIAL_MAX_SCORE)
  robot_cycles = _count(review.get("generated_cycles"))
  single = bool(
      human_cycles >= 2 and robot_cycles is not None and robot_cycles < 2
  )
  if single:
    score = min(score, PARTIAL_MAX_SCORE)
  review.update(
      overall_match=score,
      same_gesture=same,
      essential_elements=elements,
      reference_cycles=_count(review.get("reference_cycles")),
      generated_cycles=robot_cycles,
      single_stroke=single,
  )
  return review


def checklist_cycles(checklist: dict[str, Any]) -> int:
  """Smallest number of cycles of the defining motion in any human video."""
  return max(1, int(checklist.get("human_cycles") or 1))


def _video_parts(label: str, data: bytes) -> list[Part]:
  return [f"{label}:", ("video/mp4", data)]


def _check_size(parts: Sequence[Part]) -> None:
  total = sum(len(p[1]) for p in parts if not isinstance(p, str))
  if total > _MAX_INLINE_BYTES:
    raise ValueError(
        f"videos total {total / 1e6:.1f} MB, above the 18 MB inline limit;"
        " trim the clips to the gesture (a few seconds each)"
    )


def write_checklist(
    generate: GenerateFn,
    prompt: str,
    human_videos: Sequence[bytes],
    limits: str = DEFAULT_ROBOT_LIMITS,
    slowdown: float = DEFAULT_SLOWDOWN,
) -> dict[str, Any]:
  """Writes the gesture's defining elements from the human videos."""
  parts: list[Part] = []
  for i, video in enumerate(human_videos):
    parts += _video_parts(f"HUMAN VIDEO {i + 1}", video)
  parts.append(
      _CHECKLIST_PROMPT.format(prompt=prompt, slowdown=slowdown, limits=limits)
  )
  _check_size(parts)
  checklist = _parse_json(generate(parts, 0))
  if not checklist.get("elements"):
    raise ValueError("the model returned a checklist with no elements")
  checklist["elements"] = [
      _NUMBERING.sub("", str(e)).strip() for e in checklist["elements"]
  ]
  checklist.setdefault("ignore", [])
  posture = checklist.get("posture") or {}
  posture = {
      k: str(posture.get(k) or "").strip()
      for k in _POSTURE_PARTS
      if str(posture.get(k) or "").strip()
  }
  checklist["posture"] = posture
  if posture:
    checklist["elements"].append(
        _POSTURE_ELEMENT
        + "; ".join(f"{k.replace('_', ' ')}: {v}" for k, v in posture.items())
    )
  counts = [_count(c) for c in checklist.get("cycles_per_video") or []]
  counts = [c for c in counts if c]
  checklist["cycles_per_video"] = counts
  # The smallest count: every person repeats the motion at least this often.
  checklist["human_cycles"] = min(counts) if counts else 1
  checklist["prompt"] = prompt
  return checklist


def rate_pair(
    generate: GenerateFn,
    prompt: str,
    human_video: bytes,
    candidate_video: bytes,
    checklist: dict[str, Any],
    *,
    closeup_video: bytes | None = None,
    limits: str = DEFAULT_ROBOT_LIMITS,
    slowdown: float = DEFAULT_SLOWDOWN,
    candidate_is_human: bool = False,
    seed: int = 0,
) -> dict[str, Any]:
  """One critic call: the candidate clip against one human video."""
  if candidate_is_human:
    views = _HUMAN_VIEWS
  else:
    views = (
        "VIDEO B shows ONE robot performance filmed by two synchronized"
        " cameras side by side: LEFT = front view, RIGHT = 45 degrees to the"
        " robot's front-left. Combine the views to judge the 3D motion; do"
        " not count repetitions twice."
    )
    if closeup_video:
      views += (
          " VIDEO C is a synchronized frontal close-up of the SAME robot"
          " performance; use it for hand and head details."
      )
  views += (
      f" All videos play at 1/{slowdown:g} of real speed; judge timing"
      " relative to each other."
  )
  parts = _video_parts("VIDEO A (human reference)", human_video)
  parts += _video_parts("VIDEO B (candidate)", candidate_video)
  if closeup_video and not candidate_is_human:
    parts += _video_parts("VIDEO C (close-up)", closeup_video)
  cycles = checklist_cycles(checklist)
  if cycles >= 2:
    cycles_rule = (
        f"the people repeat the defining motion at least {cycles} times, so"
        " a robot that does it only once shows a different gesture: mark the"
        ' element for that motion "partial".'
    )
  else:
    cycles_rule = "the people perform the defining motion once."
  posture_rule = _POSTURE_RULE if checklist.get("posture") else ""
  parts.append(
      _RATE_PROMPT.format(
          prompt=prompt,
          views=views,
          cycles_rule=cycles_rule,
          posture_rule=posture_rule,
          limits=limits,
          elements="\n".join(
              f"{i + 1}. {e}" for i, e in enumerate(checklist["elements"])
          ),
          ignore="; ".join(checklist.get("ignore") or []) or "none",
      )
  )
  _check_size(parts)
  return parse_review(generate(parts, seed), cycles)


def summarize(
    reviews: Sequence[dict[str, Any]],
    failed: int,
    threshold: float = DEFAULT_THRESHOLD,
) -> dict[str, Any]:
  """Averages the critic calls of one clip into a verdict."""
  if not reviews:
    return {"score": None, "passes": False, "failed_calls": failed}
  score = statistics.fmean(r["overall_match"] for r in reviews)
  same = statistics.fmean(float(r["same_gesture"]) for r in reviews) >= 0.5
  marks: dict[str, dict[str, int]] = {}
  for r in reviews:
    for e in r["essential_elements"]:
      counts = marks.setdefault(e["element"], {"yes": 0, "partial": 0, "no": 0})
      counts[e["robot"]] += 1
  robot_cycles = [
      r["generated_cycles"]
      for r in reviews
      if r.get("generated_cycles") is not None
  ]
  human_cycles = [
      r["reference_cycles"]
      for r in reviews
      if r.get("reference_cycles") is not None
  ]
  return {
      "score": round(score, 1),
      "threshold": threshold,
      # Cycles of the defining motion counted by each critic call.
      "cycles": {
          "human": human_cycles,
          "robot": robot_cycles,
          "single_stroke_calls": sum(
              bool(r.get("single_stroke")) for r in reviews
          ),
      },
      # A single call swings by a few points, so a pass within ~2 points of
      # the threshold can flip on a rerun.
      "passes": bool(score >= threshold and same),
      "same_gesture": same,
      "elements": [{"element": k, **v} for k, v in marks.items()],
      "failed_calls": failed,
      "reviews": [
          {
              "human": r.get("human"),
              "score": r["overall_match"],
              "saw": r.get("generated_description"),
              "robot_cycles": r.get("generated_cycles"),
              "robot_posture": r.get("generated_posture"),
              "posture_match": r.get("posture_match"),
              "key_differences": r.get("key_differences") or [],
              "suggestions": r.get("suggestions") or [],
          }
          for r in reviews
      ],
  }


def rate_clip(
    generate: GenerateFn,
    prompt: str,
    human_paths: Sequence[str],
    candidate: bytes,
    checklist: dict[str, Any],
    *,
    closeup: bytes | None = None,
    limits: str = DEFAULT_ROBOT_LIMITS,
    slowdown: float = DEFAULT_SLOWDOWN,
    samples: int = 2,
    threshold: float = DEFAULT_THRESHOLD,
    candidate_is_human: bool = False,
    rerate_margin: float = 2.0,
) -> dict[str, Any]:
  """Rates one clip against every human video, `samples` calls each.

  A single run varies by a couple of points, so when the mean lands within
  `rerate_margin` of the threshold (above or below) the clip is rated a second
  time and judged on the mean of all calls.

  Args:
    generate: Model call.
    prompt: The gesture instruction.
    human_paths: Human videos to rate against.
    candidate: The clip to rate (already slowed down).
    checklist: The gesture checklist.
    closeup: Close-up view of the same performance, if any.
    limits: Robot limits text.
    slowdown: Playback slowdown that was applied to the videos.
    samples: Critic calls per human video in each run.
    threshold: Score needed to pass.
    candidate_is_human: Whether the candidate clip shows a person.
    rerate_margin: Distance from the threshold that triggers the second run; 0
      disables it.

  Returns:
    The verdict from `summarize`, plus `run_scores` and `rerated`.
  """
  humans = {p: slow_video(p, slowdown) for p in human_paths}
  jobs = list(itertools.product(human_paths, range(samples)))

  def call(job: tuple[str, int]) -> dict[str, Any]:
    path, sample = job
    review = rate_pair(
        generate,
        prompt,
        humans[path],
        candidate,
        checklist,
        closeup_video=closeup,
        limits=limits,
        slowdown=slowdown,
        candidate_is_human=candidate_is_human,
        seed=100 * human_paths.index(path) + sample,
    )
    review["human"] = os.path.basename(path)
    return review

  reviews, failed, run_scores = [], 0, []
  for run in range(2):
    batch = []
    with concurrent.futures.ThreadPoolExecutor(8) as pool:
      shifted = [(p, s + run * samples) for p, s in jobs]
      for future in [pool.submit(call, j) for j in shifted]:
        try:
          batch.append(future.result())
        except Exception as e:  # pylint: disable=broad-exception-caught
          failed += 1
          print(f"critic call failed: {e}")
    reviews += batch
    if batch:
      run_scores.append(
          round(statistics.fmean(r["overall_match"] for r in batch), 1)
      )
    if not reviews or rerate_margin <= 0:
      break
    mean = statistics.fmean(r["overall_match"] for r in reviews)
    if abs(mean - threshold) > rerate_margin:
      break
  verdict = summarize(reviews, failed, threshold)
  verdict["run_scores"] = run_scores
  verdict["rerated"] = len(run_scores) > 1
  return verdict


def calibrate(
    generate: GenerateFn,
    prompt: str,
    reference_paths: Sequence[str],
    heldout_paths: Sequence[str],
    checklist: dict[str, Any],
    *,
    limits: str = DEFAULT_ROBOT_LIMITS,
    slowdown: float = DEFAULT_SLOWDOWN,
    margin: float = 2.0,
    samples: int = 2,
) -> dict[str, Any]:
  """Sets the pass threshold from how human videos score with this critic.

  With held-out videos of other people, each is scored against the reference
  videos: the threshold then means "as close to the references as another
  person". Without them, each reference video is scored against itself, which
  measures the critic's ceiling for a perfect match (well below 100 in
  practice).

  Args:
    generate: Model call.
    prompt: The gesture instruction.
    reference_paths: Human videos the robot is rated against.
    heldout_paths: Videos of other people; empty for self-calibration.
    checklist: The gesture checklist.
    limits: Robot limits text.
    slowdown: Playback slowdown.
    margin: Points subtracted from the human median for scoring noise.
    samples: Critic calls per pair of videos.

  Returns:
    The threshold, and for every scored video its score, element marks and
    reviews, so a low human score can be explained.

  Raises:
    ValueError: If no video could be scored.
  """
  if heldout_paths:
    mode = "heldout"
    pairs = [(path, list(reference_paths)) for path in heldout_paths]
  else:
    mode = "self"
    pairs = [(path, [path]) for path in reference_paths]
  clips = []
  for path, references in pairs:
    verdict = rate_clip(
        generate,
        prompt,
        references,
        slow_video(path, slowdown),
        checklist,
        limits=limits,
        slowdown=slowdown,
        samples=samples,
        candidate_is_human=True,
        rerate_margin=0.0,
    )
    if verdict["score"] is not None:
      clips.append({
          "clip": os.path.basename(path),
          "against": [os.path.basename(r) for r in references],
          "score": verdict["score"],
          "elements": verdict["elements"],
          "reviews": verdict["reviews"],
      })
  if not clips:
    raise ValueError("no human video could be scored")
  scores = [c["score"] for c in clips]
  median = statistics.median(scores)
  return {
      "mode": mode,
      "human_scores": scores,
      "human_median": median,
      # Below the floor the human videos disagree with each other, so the
      # threshold stops meaning "as good as another person".
      "threshold": max(THRESHOLD_FLOOR, median - margin),
      "floor_applied": median - margin < THRESHOLD_FLOOR,
      "clips": clips,
  }


def _text_arg(value: str) -> str:
  """A flag value that is either text or a path to a text file."""
  return pathlib.Path(value).read_text() if os.path.isfile(value) else value


def main(argv: list[str] | None = None) -> None:
  parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
  sub = parser.add_subparsers(dest="command", required=True)
  for cmd in ("checklist", "rate", "calibrate"):
    p = sub.add_parser(cmd)
    p.add_argument("--prompt", required=True, help="The gesture instruction.")
    p.add_argument("--out", required=True, help="Output JSON file.")
    p.add_argument("--model", default=DEFAULT_MODEL)
    p.add_argument("--slowdown", type=float, default=DEFAULT_SLOWDOWN)
    p.add_argument(
        "--sample_fps",
        type=float,
        default=DEFAULT_SAMPLE_FPS,
        help="Frames per second the model samples from the slowed videos.",
    )
    p.add_argument(
        "--robot_limits",
        default=DEFAULT_ROBOT_LIMITS,
        help="Text, or a file, listing what the robot physically cannot do.",
    )
  sub.choices["checklist"].add_argument("--human", nargs="+", required=True)
  p = sub.choices["rate"]
  p.add_argument("--human", nargs="+", required=True)
  p.add_argument("--robot", required=True, help="<name>.mp4 from gesture_sim.")
  p.add_argument("--robot_closeup", default="")
  p.add_argument("--checklist", required=True)
  p.add_argument("--samples", type=int, default=2)
  p.add_argument("--threshold", type=float, default=DEFAULT_THRESHOLD)
  p = sub.choices["calibrate"]
  p.add_argument("--reference", nargs="+", required=True)
  p.add_argument(
      "--heldout",
      nargs="*",
      default=[],
      help="Videos of other people; omit to score each reference on itself.",
  )
  p.add_argument("--checklist", required=True)
  # More calls than `rate`: one noisy self-rating shifts the threshold, and
  # with it every later verdict for this gesture.
  p.add_argument("--samples", type=int, default=4)
  p = sub.add_parser("sheet")
  p.add_argument("--video", required=True)
  p.add_argument("--out", required=True, help="Output .jpg file.")
  args = parser.parse_args(argv)

  if args.command == "sheet":
    sheet = cv2.cvtColor(contact_sheet(args.video), cv2.COLOR_RGB2BGR)
    cv2.imwrite(args.out, sheet)
    print(args.out)
    return
  api_key = os.environ.get("GEMINI_API_KEY", "")
  if not api_key:
    raise SystemExit(
        "GEMINI_API_KEY is not set. Without it, use `sheet` and judge the"
        " contact sheets yourself."
    )
  generate = make_generate(args.model, api_key, args.sample_fps)
  limits = _text_arg(args.robot_limits)
  if args.command == "checklist":
    result = write_checklist(
        generate,
        args.prompt,
        [slow_video(p, args.slowdown) for p in args.human],
        limits,
        args.slowdown,
    )
  else:
    checklist = json.loads(pathlib.Path(args.checklist).read_text())
    if args.command == "rate":
      closeup = args.robot_closeup
      result = rate_clip(
          generate,
          args.prompt,
          args.human,
          slow_video(args.robot, args.slowdown),
          checklist,
          closeup=slow_video(closeup, args.slowdown) if closeup else None,
          limits=limits,
          slowdown=args.slowdown,
          samples=args.samples,
          threshold=args.threshold,
      )
    else:
      result = calibrate(
          generate,
          args.prompt,
          args.reference,
          args.heldout,
          checklist,
          limits=limits,
          slowdown=args.slowdown,
          samples=args.samples,
      )
  pathlib.Path(args.out).write_text(json.dumps(result, indent=1))
  print(json.dumps(result, indent=1))
  if args.command == "rate" and result["score"] is None:
    raise SystemExit(
        "every critic call failed, so this clip was NOT rated (this is not a"
        " failed round): run the same command again."
    )


if __name__ == "__main__":
  main()
