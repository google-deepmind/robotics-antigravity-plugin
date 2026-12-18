# Runtime Skill Deployment & Visual Safety Gate

Once hardware geometry and manipulation skills converge in simulation and
physical trials, package a lean, task-specific `<task>_usage/SKILL.md` and run a
lightweight **two-stage runtime loop** instead of shipping exploratory design
prompts to the live robot cell:

1. **Motion-Settle Watcher:** A lightweight local loop on a fixed workspace
   camera that detects when human or scene motion has stopped.
2. **Fail-Closed Visual Safety Gate:** A multimodal Vision-Language Model (VLM)
   check executed before robot motion primitives run, guarded by strict
   code-level JSON verdict validation.

## 1. Single-Source-of-Truth Runtime `SKILL.md`

Store runtime visual-gate inspection prompts directly inside the generated
`<task>_usage/SKILL.md` using verbatim HTML comment delimiters so the human-
readable guide and the executed prompt never drift apart:

```markdown
## Visual Safety Gate Prompt

<!-- VISUAL_GATE_PROMPT:BEGIN name=workspace_audit -->
Inspect the overhead workspace image strictly by 3D geometry and alignment
(printed parts may appear in any filament color). Return ONLY one JSON object:
{
  "workspace_clear": bool,
  "fixture_seated": bool,
  "parts_aligned": bool,
  "target_present": bool,
  "action": "execute" | "repair" | "abort",
  "notes": "brief geometric evidence"
}
<!-- VISUAL_GATE_PROMPT:END -->
```

Extract the exact text between `<!-- VISUAL_GATE_PROMPT:BEGIN name=<block> -->`
and `<!-- VISUAL_GATE_PROMPT:END -->` verbatim at runtime (rejecting missing,
duplicate, or empty blocks) rather than duplicating prompt text in Python
source. Add optional named close-up blocks (for example
`name=alignment_closeup`) when tight joints or small alignment features span too
few pixels in a full-workspace frame.

## 2. Check-Fields-First & Color-Agnostic Prompt Rules

- **Geometry-first, color-agnostic wording:** Never condition pass/fail logic on
  a single printed filament color. Judge continuity, clearances, seating, and
  foreign obstacles strictly by 3D shape and spatial contacts, and verify
  prompts across multiple filament palettes and lighting angles.
- **Boolean check fields before `action`:** Require explicit boolean check keys
  before the final `action` key in the JSON schema so fast low-latency models
  cannot skip individual defect checks and jump straight to `"execute"`.
- **Fail-closed JSON verdict parsing:** Always enforce required boolean checks
  in code after parsing the model JSON response (stripping optional markdown
  code fences if present):
  - Reject malformed JSON, non-object JSON, or empty required-check lists.
  - Require every required check key to be present and strictly `bool`
    (`type(v) is bool and v is True`; reject `"true"` or `1`).
  - Reject any non-`"execute"` model `action` (such as `"repair"` or `"abort"`)
    even if every boolean check is `True`.
  - If any gate fails, override `verdict_ok = False` and return a safe action
    (`"abort"` or the model's requested `"repair"`/`"abort"`), even if the model
    claimed `"pass": true` or `"ready": true`.

## 3. Two-Stage Runtime Loop & Parallel Multi-Scale Crops

1. **Motion-Settle Watcher:** Monitor a fixed workspace camera using
   exposure-normalized frame-to-frame luminance differences
   (`|norm(I_t) - norm(I_{t-1})|`) with zero hardcoded camera-pose ROIs or color
   thresholds. Wait until the scene stays calm after human interaction.
2. **Unoccluded Wrist Scan & Parallel Close-Up Crops:** Move the arm to a clear
   overhead wrist-camera pose free of foreground jaw occlusion. When tight
   alignment features need higher visual resolution, dispatch whole-workspace
   and close-up crops in parallel so close-ups add zero extra wall-clock
   latency.
3. **Fail-Closed Visual Safety Gate & Execution Primitives:** Send the verbatim
   `<task>_usage/SKILL.md` prompt block and captured frames to your multimodal
   VLM checker (for example via the Gemini API), run the fail-closed verdict
   parser above over the JSON reply, and execute robot motion primitives only
   when `verdict_ok is True` and `action == "execute"`.
4. **Re-Audit After Recovery & Safe Teardown:** After any automated recovery
   action, re-run the visual safety gate immediately before executing the main
   task, and always wrap robot sessions in safe-retreat and torque-off teardown
   handlers.
