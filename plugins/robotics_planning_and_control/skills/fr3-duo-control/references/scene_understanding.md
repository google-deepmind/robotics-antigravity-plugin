# Scene Understanding (`fr3_vqa.py`)

Interactive agents can inspect `Fr3DuoRobot.observe_scene(output_dir=...)` PNGs
directly via `read_file`. Use [`fr3_vqa.py`](../scripts/fr3_vqa.py) for
unattended in-script Gemini VQA or calibrated Decisions API gates over
`observe_scene()` frames (`head_camera_left`, `head_camera_right`,
`wrist_camera_left`, `wrist_camera_right`) and robot state when `GEMINI_API_KEY`
is set. For 2D-to-3D object detection, `0-1000` bbox/point prompts, and
ray-plane or stereo localization, see
[`rgb-object-localization`](../../rgb-object-localization/SKILL.md).

## 1. Closed-Set Decisions (`decide_scene`)

Use `decide_scene(obs, questions, cameras=..., resolution="medium")`
(`gemini-decision-1`, zero output tokens) for calibrated branching and
verification gates. `questions` is forwarded directly to
`client.decisions.create(...)` (see
https://aistudio.google.com/docs/decisions-api):

- **`noul` (yes/no):** Returns calibrated `P(true)` (`noul` in `[0.01, 0.99]`)
  and `confidence`. Add `criteria` (`true_description`, `false_description`) for
  ambiguous conditions.
- **`choice` (single-select):** Picks among 2–255 options (`criteria` map of
  option ID $\to$ description); returns `choice`, `probabilities`, `confidence`.
- **`score` (rubric):** Grades ordered discrete levels (`criteria` list);
  returns probability-weighted `score`, `probabilities`, `legend`, `confidence`.

```python
from fr3_vqa import decide_scene

res = decide_scene(
    obs,
    questions={
        "condition_met": {
            "type": "noul",
            "instructions": "Did the scene reach the expected post-condition?",
        },
        "next_branch": {
            "type": "choice",
            "instructions": "Which branch should execute next?",
            "criteria": {
                "proceed": "Target state verified; continue.",
                "retry": "Misaligned or incomplete; retry phase.",
                "abort": "Unexpected obstacle or unsafe state.",
            },
        },
    },
    cameras=("head_camera_left", "wrist_camera_left"),
    resolution="medium",  # "low" | "medium" | "high" | "ultra_high"
)
if res["status"] == "ok":
  ans = res["answers"]["condition_met"]
  passed = ans["noul"] >= 0.8 and ans["confidence"] >= 0.7
```

Use `confidence` to distinguish clear outcomes from uncertain ones (retry or
escalate to `ask_scene_vqa` / operator review when low).

### Gate Granularity & Telemetry Balance

Place `decide_scene` only at the **3-4 highest-uncertainty boundaries** of a
task:

1. Pre-descent alignment (before closing or contacting the target).
2. Post-grasp / lift retention (corroborating that the payload lifted cleanly).
3. Post-release stability (verifying the placed object did not shift or topple).
4. Optional initial workspace check when target presence/visibility is unsure.

At all other stages, rely on fast deterministic telemetry (`R9`
`RobotiqStatus.is_object_grasped`, `R8` FK error, `R5` `Fr3DuoSafetyChecker`,
and `R6` contact force) instead of VLM calls to keep disk I/O and latency low.

## 2. Open-Ended VQA (`ask_scene_vqa`)

Use `ask_scene_vqa(obs, question, cameras=..., config=...)`
(`gemini-4-hydrogen` default; optional `config` forwarded to
`client.models.generate_content(...)`) for open-ended reasoning, scene
inventory, or diagnosing unexpected failures. Balance latency against fidelity
by tuning thinking budget/level (`config`, e.g.
`ThinkingConfig(thinking_budget=...)` or `thinking_level`) and image resolution
(`media_resolution` in `config`, or `resolution` for `decide_scene`). For
composing `ask_scene_vqa` `0-1000` JSON pointing with `obs.depths` +
`fr3_model.deproject_pixel_to_base` (and `obs.z_table_m` ray-plane fallback),
see [agent_recipes.md](agent_recipes.md) §6.

## 3. Offline VLM Fallback & Mocked Live-API Tests

If `GEMINI_API_KEY` is unset or `google-genai` is missing, both functions write
camera PNGs, `contact_sheet_2x2.png`, `observation.json`, and
`decision_request.json` / `vqa_request.json` to `output_dir` (default: stage VQA
logs dir) and return `status == "fallback_saved"` for direct `read_file`
inspection.

To validate downstream VQA JSON parsing and `decide_scene` (`noul` / `choice` /
`score`) branching offline without a live `GEMINI_API_KEY`, pass a mocked
`client` (`ask_scene_vqa(..., client=fake_client)` or
`decide_scene(..., client=fake_client)`) returning canned `status="ok"`
responses (see `tests/fr3_vqa_test.py` for examples).
