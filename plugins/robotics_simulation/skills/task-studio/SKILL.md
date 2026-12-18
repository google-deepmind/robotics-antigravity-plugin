---
name: task-studio
description: >-
  Author, verify, and inspect declarative MuJoCo tasks in MuJoCo Studio using
  composable plugins (TaskStudioSimPlugin, TaskStudioViewerPlugin) and
  verify_task.py: live 0-100% predicate progress, 3D tolerance boxes and
  accepted-pose ghosts, collision-hull inspection, gravity-settle checks,
  collision-free keyframe IK, and 2x2 thumbnails. Don't use for non-MuJoCo
  simulations or standalone HTML viewers.
metadata:
  publisher: google
---

# Task Studio (Composable MuJoCo Studio Plugins)

Task Studio adds declarative task validation directly inside **MuJoCo Studio**
(`mujoco>=4.0.1`) instead of maintaining a separate viewer. It ships as two
composable plugins (`TaskStudioSimPlugin` and `TaskStudioViewerPlugin`) plus a
headless verifier (`verify_task.py`) that work with any valid MuJoCo MJCF or
Python scene and any robot embodiment (single-arm, bimanual, mobile manipulator,
humanoid, or object-only scene).

**When to invoke:** For general requests to build a MuJoCo environment or
simulation scene (even with a manipulation goal such as picking up blocks),
start in `mujoco-studio-sidecar` first. Use `task-studio` when the user
explicitly asks for a task spec, declarative success predicates, keyframe IK
reachability checks, or the Task Studio UI, or opts in after the sidecar scene
is ready. Load this skill together with `mujoco-studio-sidecar` (when running in
the sidecar aux pane) and `mujoco-studio` (when composing or extending the
plugins in Python).

## 1. Step 0 — Parse Prompt into 3 Components & Confirm Before Building

When the user asks to create a new simulated task (for example, *"Create a
MuJoCo sim task where the robot ..."*), parse their prompt into **three
components** before authoring files:

1.  **Goal**: A **concise, high-level goal-state statement only**—never
    step-by-step instructions and never leaking the packing or stacking
    strategy—paired 1:1 with measurable success predicates (relative 3D pose
    bounds, orientation alignment, or joint-angle ranges). Keep `instruction`
    short and declarative so a policy must still figure out *how* to solve the
    task:
    *   **Bad (leaks solution):** *"Pack all four tableware containers (large
        terracotta bowl, medium sage bowl, and two dinner plates) into the two
        cabinet drawers—nesting the medium bowl inside the large bowl in the
        bottom drawer and stacking both plates in the top drawer—and close both
        drawers flush."*
    *   **Good (pure goal state):** *"Pack all four tableware containers into
        the two cabinet drawers and close both drawers completely."*
2.  **Initial Scene**: Target robot embodiment (MJCF path or Menagerie robot),
    workspace surface (table, shelf, or floor), task objects, initial poses, and
    articulated mechanisms (hinges, slides, lids, graspable handles).
3.  **Steps**: Enumerate **every individual atomic substep** in order—never
    group two separate grasps, two drawer pulls, or multiple object placements
    into one combined step or keyframe. Plan one atomic substep per arm action
    on each articulated handle and each movable container on the table (for
    example: *grasp top drawer pull → pull top drawer open → grasp plate 1 →
    place plate 1 in top drawer → grasp plate 2 → stack plate 2 in top drawer →
    close top drawer → grasp bottom drawer pull → pull bottom drawer open →
    grasp bowl 1 → place bowl 1 in bottom drawer → grasp bowl 2 → nest bowl 2 in
    bottom drawer → close bottom drawer*). Create **one dedicated Task Studio
    keyframe for every substep** (plus initial and final settled states; do not
    cap or collapse substeps to fit an arbitrary 8-keyframe limit) so arm
    reachability and collision-free grasp/place IK are verified individually for
    every container and handle.

### Mandatory Confirmation Gate & Default Asset Authoring

Always present your parsed **Goal**, **Initial Scene**, and complete atomic
**Steps** list back to the user in a short summary before generating scene or
spec files:

```markdown
Parsed Task Specification:
- **Goal:** <declarative goal-state instruction + measurable predicates>
- **Initial Scene:** <robot embodiment, workspace, objects, initial layout>
- **Steps:** <numbered atomic substeps — one handle/container action per step>
```

*   **Default to authoring new MuJoCo assets**: When the user does not name
    existing asset URIs/paths, **author new realistic, textured MuJoCo assets
    by default** (following `blender-creation`,
    `rules/mujoco_asset_standards.md`, and `mujoco-audit`). Do **not** stop to
    ask the user whether to reuse database/repo assets vs. create new assets;
    only reuse existing assets when the user explicitly requests or specifies
    them.
*   If the **Goal**, **target robot embodiment**, or **output path** is missing
    or genuinely ambiguous, stop and ask the user to confirm among 2–3 concrete
    options before authoring the scene.

## 2. Scene Authoring, Realistic Assets & Studio Lighting

*   **Realistic assets & collision-to-visual alignment (new assets by default)**:
    Do not use bare-box or flat-cylinder placeholders for task objects such as
    plates, bowls, dish racks, cabinets, drawers, mugs, or tools. Unless the
    user explicitly specifies existing assets to reuse, **generate new realistic
    textured `.obj` assets by default** following `blender-creation` (headless
    Blender or your environment's `bpy` runtime),
    `rules/mujoco_asset_standards.md`, and `mujoco-audit`:
    *   Put all visible geometry (table, furniture, task objects, robot links)
        in `group="2"` or default `group="0"`, and reserve `group="3"` strictly
        for collision-only hulls with non-zero alpha `rgba` so they remain
        visible when inspected.
    *   Every collision hull set must tightly match its visual mesh in position,
        scale, and silhouette. Decompose concave objects (bowls, plates, racks,
        open drawers, mugs) into matched convex hulls (base plus wall/rim
        segments or CoACD/VHACD hulls) so nesting, stacking, and insertion work
        without ghost collisions.
    *   Verify visual-to-collision alignment with `mujoco-audit` and by toggling
        **Collision (`Hulls` / `Overlay`)** in the Task Studio panel.
*   **Zero Z-fighting at contact planes**: Check mesh `z_min` for robot bases,
    cabinets, racks, and mats before placing them on a tabletop; never leave a
    flat base flange coplanar (`|Δz| < 0.5 mm`) or slightly sunk into the
    supporting surface.
*   **Filament PBR textures & lighting**:
    *   Declare `colorspace="sRGB"` on 8-bit PNG basecolor/albedo textures (and
        `colorspace="linear"` on normal, roughness, and metallic maps) so
        textures render with accurate brightness and saturation.
    *   Prefer physical lighting (`intensity="..."` on scene lights plus a
        `<light type="image" texture="ibl" .../>` environment light) with
        `<visual><headlight active="0"/></visual>`, so Filament uses PBR Neutral
        tone mapping and the unshadowed headlight does not wash out colors or
        suppress directional shadows.
    *   Keep shadow-casting `type="spot"` key lights reasonably close to the
        tabletop (`z ≈ 0.7–0.9 m` with a wide enough `cutoff` and tight `range`)
        so Studio's default 16-bit PCF shadow map stays sharp and grounded under
        thin objects like plates and bowls without requiring expensive custom
        shadow settings.

## 3. Declarative Task Spec (`task_spec.json`)

Place `task_spec.json` (or `task_export_variants.json`) next to `scene.xml` in
the workspace directory, or set `TASK_STUDIO_SPEC=/path/to/task_spec.json`.

Both the compact flat format and multi-variant `variants[]` format are
supported. Editing and saving `task_spec.json` hot-reloads the panel live
without restarting MuJoCo Studio.

```json
{
  "task": "mug_on_coaster",
  "instruction": "Place the blue mug upright on the cork coaster and close the drawer.",
  "camera_view": {
    "pos": [0.96, -0.36, 0.54],
    "target": [0.24, 0.0, 0.08]
  },
  "goal_state_poses": {
    "blue_mug": {"pos": [0.30, 0.0, 0.04], "quat": [1, 0, 0, 0]}
  },
  "goal_state_joints": {
    "drawer_slide": 0.0
  },
  "predicates": [
    {
      "id": "mug_on_coaster",
      "body": "blue_mug",
      "reference_body": "cork_coaster",
      "target_rel_pos": [0.0, 0.0, 0.035],
      "tolerance_m": [0.035, 0.035, 0.020],
      "min_axis_cos": 0.94,
      "description": "Mug base centered on coaster and upright (<= 20 deg)."
    },
    {
      "id": "drawer_closed",
      "type": "joint_range",
      "joint": "drawer_slide",
      "min_val": -0.005,
      "max_val": 0.015,
      "target_joint_qpos": {"drawer_slide": 0.0},
      "description": "Drawer pushed flush closed."
    }
  ],
  "keyframes": [
    {
      "id": "k00_initial",
      "label": "Initial (t=0)",
      "description": "All objects in initial tabletop poses."
    },
    {
      "id": "k01_grasp_mug",
      "label": "Grasp Mug",
      "arm_targets": {
        "left": {"pos": [0.10, -0.05, 0.08], "target_body": "blue_mug"}
      }
    }
  ]
}
```

### Schema Reference

*   **`instruction`**: Keep it concise and pure goal-state only. Do not leak
    step-by-step robot strategy or over-enumerate mesh details; put intermediate
    steps in `keyframes`.
*   **`camera_view`** *(optional)*: Initial Studio camera `{pos, target}`
    applied once when the model loads so the viewport frames the robot and
    tabletop workspace cleanly.
*   **`relative_pose` predicates**:
    *   `body`, `reference_body` (defaults to `"world"`) or `reference_bodies`
        (list of candidate reference bodies evaluated as OR so each moving
        container/drawer carries its own live tolerance box and accepted-pose
        ghosts), `target_rel_pos` (or `target_rel_pos_m`).
    *   `tolerance_m`: either half-widths `[dx, dy, dz]` around
        `target_rel_pos` or explicit intervals `{"x": [lo, hi], "y": [lo, hi],
        "z": [lo, hi]}` in the `reference_body` frame.
    *   Optional orientation and contact constraints: `target_rel_quat`,
        `min_axis_cos`, `allow_any_orientation`, `max_yaw_err_deg`,
        `yaw_symmetry_deg`, `body_center_local`, `top_offset_m` +
        `top_tolerance_m`, `exclude_body` + `exclude_box_m`, `max_speed_mps`,
        `forbid_reference_penetration` + `max_penetration_m`.
*   **`joint_range` predicates**:
    *   `joint` (or `joint_name`), `min_val`, `max_val`, and optional
        `target_joint_qpos`.
*   **`keyframes`**:
    *   Author **one dedicated keyframe per atomic substep** from the Step 0
        plan (starting at `k00_initial` and ending at the final settled goal
        keyframe). Never group two distinct grasps, two drawer pulls, or
        multiple container placements into a single keyframe: every container on
        the table (each plate, each bowl, etc.) and every articulated handle
        must have its own single-arm reach/grasp IK keyframe (and corresponding
        place/stack/nest keyframe) checked individually for reachability and
        collisions.
    *   **Select collision-free end-effector grasp poses (zero `ignore_bodies`
        shortcuts):** Align both the approach axis and the gripper's jaw-opening
        axis to the target geometry using full 6-DoF IK (for example, jaws
        opening vertically above/below a horizontal bar pull, or straddling
        radially across a bowl/plate rim with one finger inside and one
        outside), and keep wrist cameras and finger housings on the clear side
        away from fascias, walls, and neighboring objects. Verify **all** robot
        links (links, gripper housing, fingers, pads, struts, and wrist cameras)
        against **all** scene bodies—including the target object, pull bar,
        fascia, drawers, cabinet, table, and other objects—with zero
        penetrations deeper than `0.5 mm` (`dist < -0.0005 m` → `cols=0`). Never
        exclude the target object or articulated fixture to hide collisions.
    *   **Simulate a short closed-loop trajectory segment for every
        contact-changing keyframe:** Static collision-free IK alone does not
        guarantee a graspable or releasable pose. From each keyframe, step a
        short closed-loop physics trajectory (tracking the Cartesian `grasp_site`
        through position actuators via damped Jacobian steps) until the contact
        mode transitions stably with zero non-target collisions:
        *   **Grasp keyframes (objects):** close gripper → lift → hold; verify
            **bilateral** pad contact (both opposing pads touching the target),
            positive lift clearance (center of mass *and* lowest tilted edge
            clear the support surface), bounded in-hand slip and tilt during
            hold, and zero non-target collisions.
        *   **Articulated handle keyframes (drawers/doors/lids):** close gripper
            → pull or push along the joint axis; verify the joint moves cleanly
            toward the target state (or closes flush within goal tolerance)
            without slipping off or jamming.
        *   **Place/stack/nest keyframes:** open gripper → retract cleanly →
            settle; verify bounded pose drift, upright orientation, and
            snag-free retraction without tipping or disturbing neighbors.
    *   Each keyframe may carry full `qpos`, or delta fields from `t = 0`
        (`joint_qpos`, `object_poses`, `arms`, `arm_targets`), plus optional
        pre-rendered `thumbnail` (zlib-compressed RGBA8 written by
        `verify_task.py`) or `image_b64` (PNG).
    *   For `arm_targets`, `verify_task.py` automatically discovers arm hinge
        chains (`left`, `right`, or single `arm`, excluding finger/gripper
        joints) and prefers an end-effector site named with `pinch`, `tcp`,
        `grasp`, `ee`, `tool`, or `tip` on the distal link.

## 4. Headless Verification, IK Resolution, and Thumbnails

Before launching Studio, run `verify_task.py` to enforce the verification gates:

1.  **Initial gravity settle**: Steps the `t = 0` scene under gravity and checks
    that dynamic objects settle without excessive drift or explosion.
2.  **Goal stability and 100% predicates at rest**: Applies `goal_state_poses`
    and `goal_state_joints`, settles under gravity, and verifies both low drift
    and 100% predicate satisfaction.
3.  **Collision-free keyframe IK**: Solves damped-least-squares position IK for
    every keyframe's `arm_targets`, rejecting poses with non-target or self
    penetration above `2.5 mm` and reporting target contact for grasp poses.
    *(When authoring task generation scripts, also run the stricter all-link
    `dist < -0.0005 m` collision gate and short closed-loop physics
    contact-mode trajectory simulation described in Section 3 above.)*
4.  **2×2 Filament thumbnails**: Renders quad-view keyframe thumbnails via
    `mujoco.mjrf` in an isolated subprocess.

```bash
python3 skills/task-studio/scripts/verify_task.py \
  --scene_xml=<workspace_dir>/scene.xml \
  --task_spec=<workspace_dir>/task_spec.json \
  --write_resolved_json=<workspace_dir>/task_spec.json
```

Useful options:

*   `--settle_steps=200` and `--max_drift_m=0.015`: tune gravity-settle checks.
*   `--no-resolve_ik` / `--force_ik`: skip or force re-solving `arm_targets`.
*   `--no-render_thumbnails`: skip offscreen `mjrf` thumbnail generation.
    Thumbnail rendering tries the default Filament backend first and falls back
    to software rendering, skipping cleanly if no graphics backend is available;
    the viewer plugin automatically falls back to clickable text cards.
*   `--json`: emit the verification report as JSON.

The script exits with code `0` only when initial stability, goal stability,
100% goal predicates, and keyframe IK feasibility all pass.

## 5. Running in MuJoCo Studio

### Option A — Sidecar Aux Pane (`studiod.py --plugins`)

Compose Task Studio onto any workspace scene without modifying workspace
plugins (and without needing `--trust_workspace_plugins`):

```bash
python3 skills/mujoco-studio-sidecar/scripts/studiod.py \
  --workspace_dir=<workspace_dir> \
  --plugins=skills/task-studio/scripts/task_studio_plugins.py
```

If the workspace already uses its own trusted `sim_plugin.py` /
`viewer_plugin.py`, add `--trust_workspace_plugins` and both plugin sets run
side-by-side in the same MuJoCo Studio session. Surface only the `sidecar://`
pill in your reply—never emit `http://127.0.0.1:<http_port>/` links, which fail
with `ERR_CONNECTION_REFUSED` on remote/Cloudtop hosts.

### Option B — Standalone MuJoCo Studio Viewer (Native or Web)

```bash
# Native desktop viewer:
python -m mujoco.studio.viewer \
  --model=<workspace_dir>/scene.xml \
  --plugins=skills/task-studio/scripts/task_studio_plugins.py

# Web viewer (for local browser or sharing over HTTP):
python -m mujoco.studio.viewer \
  --gfx=web \
  --model=<workspace_dir>/scene.xml \
  --plugins=skills/task-studio/scripts/task_studio_plugins.py
```

### Option C — Composing or Forking in Python

Users building custom MuJoCo Studio apps can import and compose the plugin
classes directly alongside their own `SimPlugin` and `ViewerPlugin` instances:

```python
from mujoco.studio import app, launch_web, viewer_protocol
import task_studio_plugins

plugins = [
    app.App(),
    *app.SIM_PLUGINS,
    task_studio_plugins.TaskStudioSimPlugin(spec_path="task_spec.json"),
    task_studio_plugins.TaskStudioViewerPlugin(show_keyframes=True),
]
launch_web.run(viewer_protocol.ViewerConfig(gfx="web"), plugins=plugins)
```

## 6. Interactive Features & Pre-Share Visual QA Checklist

*   **Task Studio window** (foldable `1. Interactive Control`, `2. Progress`,
    and `3. Success conditions` sections, plus a `⋮` overflow menu for reload
    and display/interaction settings):
    *   **1. Interactive Control**:
        *   **Initial** and **Goal State** jump between `t = 0` and the settled
            goal configuration (syncing position-actuator targets).
        *   **Collision (`Off | Hulls | Overlay`)** switches collision-hull
            inspection over Studio's `vis_options` and restores your prior
            visibility groups and flags when switched back to `Off`.
        *   **Physics (`Paused | Running | Posing`)** switches between
            kinematic posing (`Paused`, synced with keyframe auto-pause and
            `Space`), normal simulation (`Running`), and Studio's Viscous
            posing mode (`Posing`, disabling gravity and passive springs and
            adding air damping so stacks of bowls or trays full of objects stay
            together when dragged).
        *   **Force Push** applies directional impulse pushes (`Rand`, `+X`,
            `-X`, `+Y`, `-Y`, `+Z`) to any movable body with a live 3D force
            arrow and auto-syncs the target dropdown when you double-click a
            body in the 3D scene.
        *   **Trackpad-friendly direct drag (`Cmd/Ctrl + Left-drag`)**: picks
            and translates free objects across the tabletop (`+Shift`: lift Z)
            and drags passive 1-DoF drawers, doors, or lids directly along
            their slide or hinge axis (kinematically when `Paused`, or via a
            damped joint spring when `Running` / `Posing` so contacts
            physically carry objects inside). Toggleable in the `⋮` menu to
            restore stock Studio controls.
    *   **2. Progress**:
        *   Displays the overall 0–100% pass bar plus one per-predicate progress
            bar with live status.
    *   **3. Success conditions**:
        *   Renders clickable state-tinted cards with live relative-pose or
            joint telemetry. Clicking a card focuses the camera and displays its
            3D **green tolerance box** (attached to the live `reference_body`
            frame), origin/top probe spheres, and **blue accepted-pose ghosts**
            via non-destructive owned `extra_geoms`.
        *   `Ghosts` defaults to `24` (slider `0–48`) and rejects samples
            that collide with any object or object part in the live scene (not
            only `reference_body`).
        *   Use the fixed toolbar above the cards (**Ghosts**, **Snap**,
            **Resample**, **Focus**, **Clear**) to inspect or snap the selected
            condition.
*   **Task Keyframes** (frameless floating card strip at the bottom-left by
    default, or switchable to a dockable window in `⋮`; disable with
    `show_keyframes=False`):
    *   Displays clickable 2×2 camera thumbnails (or compact text cards when
        thumbnails are absent) with IK feasibility badges.
    *   Clicking a card applies its joint/arm/object poses, syncs position
        actuators, pauses physics (configurable in `⋮`), and clears any active
        predicate overlay. While a card is selected, use the **Left / Right**
        arrow keys to step through keyframes; moving any object or joint clears
        the active selection automatically.
*   **Action notifications**:
    *   Shows a brief non-interactive fading confirmation pill above the
        keyframes strip after Task Studio actions and 3D drags (toggleable in
        `⋮`).

### Pre-Share Visual QA Checklist

Before sharing a task in MuJoCo Studio, inspect the initial state, **every
individual substep keyframe** (confirming every container and articulated handle
was individually reached and grasped without grouping), and the collision view:

*   [ ] Every task object, table, cabinet/rack, and robot link is visible
    (`group="0"` or `group="2"`), with crisp `sRGB` PBR textures, grounded
    shadows, and balanced studio lighting.
*   [ ] Zero Z-fighting at robot bases, cabinet bases, or tabletop contacts.
*   [ ] Collision hulls (`group="3"`) tightly match visual meshes (verified with
    **Collision → Hulls / Overlay**) and preserve hollow cavities for concave
    containers and drawers.
*   [ ] Every atomic substep keyframe has **one** ungrouped handle/container
    action, is reachable by the assigned arm(s), aligns end-effector jaws to the
    handle/rim geometry, and has **zero object-robot or self-collision
    penetrations** (`dist < -0.0005 m` → `cols=0`, checking all links including
    fingers, pads, and wrist cameras with **no** ignored target/cabinet bodies).
*   [ ] Every contact-changing keyframe passes a short closed-loop physics
    trajectory segment until the contact mode changes stably with zero
    non-target collisions: grasp → close/lift/hold (bilateral pad contact, clear
    lift, bounded slip), handle → close/pull-or-push (smooth joint motion), and
    place/stack/nest → open/retract/settle (bounded drift, upright, snag-free).
*   [ ] **Goal State** snaps cleanly and holds 100% under live gravity.
