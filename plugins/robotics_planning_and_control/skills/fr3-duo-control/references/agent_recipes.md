# FR3 Duo Agent Recipes

## 1. Pixel-to-3D Depth Deprojection & FK Pinch Overlay

```python
import fr3_duo_robot, fr3_model, fr3_recording

wl, hl = obs.calibration["wrist_camera_left"], obs.calibration["head_camera_left"]
z_m = float(obs.depths["wrist_camera_left"][v_w, u_w])  # 0.0 if invalid
if z_m <= 0.0:
  raise ValueError("Invalid/missing depth pixel (0.0 m)")
pt_base = fr3_model.deproject_pixel_to_base(u_w, v_w, z_m, wl.K, wl.T_base_cam)
# RGB-only head ray-plane intersection (no depth needed):
table_pt = fr3_model.intersect_pixel_plane_base(u_h, v_h, hl.K, hl.T_base_cam, obs.z_table_m)

tile, _ = fr3_duo_robot.draw_fk_crosshairs(
    obs.frames["head_camera_left"], hl, {"left": obs.state.left.tcp_pos_base}
)
fr3_recording.save_rgb_png(tile, "logs/fk_pinch_overlay.png")  # inspect via read_file
```

## 2. `episode_frames.jsonl` Analysis & Saved Observation Reload

```python
import json
from pathlib import Path
import fr3_vqa, numpy as np

rows = [
    json.loads(line)
    for line in Path("logs/run_01/episode_frames.jsonl").read_text(encoding="utf-8").splitlines()
    if line.strip()
]  # keys: frame_index, elapsed_s, timestamp_s, phase, event, state_16d, camera_timestamps
grasp = [r for r in rows if r["phase"] == "grasp"]
left_q_traj = np.array([r["state_16d"][0:7] for r in grasp], dtype=np.float64)
peak_left_grip = max((r["state_16d"][7] for r in grasp), default=0.0)

obs = fr3_vqa.load_saved_observation("logs/obs_01")  # observation.json, <cam>.png, <cam>_depth_m.npy
```

## 3. Standalone Hardware Smoke Test & Manual Calibration Capture

Run `dry_run=True` first (`R2`) and get `"go"` (`R1`) before `dry_run=False`.
Save hardware scripts to a `.py` file (never `<stdin>` heredocs) and guard
top-level code with `if __name__ == "__main__":` (`ArmWorkerProcess` uses
`multiprocessing` `spawn`, which re-imports the entry module):

```python
import math
from fr3_config import load_robot_config
from fr3_duo_robot import Fr3DuoRobot
from fr3_safety import AbortWatcher, clamp_q_to_padded_limits

if __name__ == "__main__":
  cfg = load_robot_config()  # honors $FR3_DUO_CONFIG or default config/robot_config.json
  with Fr3DuoRobot(cfg, mode="hardware", dry_run=True) as robot, AbortWatcher() as aw:
    q0 = list(robot.read_state().left.q_rad)
    q1 = clamp_q_to_padded_limits([q0[0] + math.radians(5.0), *q0[1:]]).tolist()
    res = robot.move_arm_waypoints("left", [q0, q1, q0], abort_watcher=aw)
```

Manual cuff-guided calibration capture (`>= 6` varied poses, then pass into
`fr3_camera_calibration.solve_extrinsics`):

```python
import fr3_camera_calibration, numpy as np
from fr3_config import load_robot_config
from fr3_duo_robot import Fr3DuoRobot

if __name__ == "__main__":
  cfg, samples = load_robot_config(), []
  with Fr3DuoRobot(cfg, mode="hardware", read_only=True, enable_depth=True) as robot:
    # Repeat per pose after cuff release (Desk kIdle):
    st = robot.read_state()
    assert max(np.max(np.abs(st.left.dq_rad)), np.max(np.abs(st.right.dq_rad))) <= 0.01
    samples.append(robot.observe_scene(include_depth=True))
  report = fr3_camera_calibration.solve_extrinsics(cfg, samples, output_dir="logs/cal")
```

## 4. Interactive Live REPL Cookbook (`robot-repl` + `Fr3Session`)

### 4.1 Launch Lifecycle & Mutual Exclusion (`R1`, `R2`, `R7`, `R11`)

Run `uv run scripts/bringup.py probe --output-dir logs/probe` first, and stop
[`robot-repl`](../../robot-repl/SKILL.md) before re-running `bringup.py`
(FCI/Modbus/camera handles are exclusive). Export
`FR3_DUO_CONFIG=/path/to/robot_config.json` once to avoid repeating `--config`
or `"config_path"`. Pass `"watch_stdin": true` for `q` + `Enter` aborts (`R3`),
and `"record_dir": ""` only to disable live `R7` MP4 recording (see
[SKILL.md](../SKILL.md) §3):

```bash
REPL=../robot-repl/scripts/robot_repl.py
ADAPTER=scripts/fr3_repl_adapter.py
# Keep socket paths short (Linux AF_UNIX limit is 107 bytes):
SOCK="${XDG_RUNTIME_DIR:-/tmp}/fr3_repl.sock"

# 1. Offline MuJoCo sim (depth + dynamic physics; omit "sim_physics" for kinematic):
python3 "$REPL" serve --adapter "$ADAPTER" --socket "$SOCK" \
  --adapter-args '{"mode": "sim", "enable_depth": true, "sim_physics": true}'

# 2. Hardware dry-run (R2, zero FCI actuation; omits "config_path" -> uses $FR3_DUO_CONFIG or default):
python3 "$REPL" serve --adapter "$ADAPTER" --socket "$SOCK" \
  --adapter-args '{"mode": "hardware", "dry_run": true}'

# 3. Live hardware inside a persistent terminal / tmux session (after explicit R1 "go"):
python3 "$REPL" serve --adapter "$ADAPTER" --socket "$SOCK" \
  --adapter-args '{"mode": "hardware", "dry_run": false, "enable_depth": true, "watch_stdin": true}'

# 4. Wait until ready, snap 2x2 view & inspect via read_file:
python3 "$REPL" wait --socket "$SOCK" --timeout 15
python3 "$REPL" snap --socket "$SOCK" --out logs/view.jpg

# 5. Clean teardown (guaranteed park -> MP4 flush -> FCI/camera close):
python3 "$REPL" stop --socket "$SOCK"
```

### 4.2 Hybrid Perceive-Nudge + Motion-Planning + `R6`/`R9` Idioms

Inside `robot_repl.py eval`, prefer FR3-native helpers over raw
`robot.move_arm_waypoints` or straight-line `go()`:

* **Free-space moves, continuous splines & safety pre-checks:** Use warm cached
  `planner("left")` + `move_arm(...)` / `move_bimanual(...)` (both clamp
  waypoints, hold `motion_lock` + `session.abort_watcher`, invalidate the camera
  cache, and raise `RuntimeError` if `not res.ok`). Both default to
  `continuous=True` (smooth $C^2$ spline coalescing interior knots `< 2 mrad`,
  switching to PCHIP on joint-limit / `-2.80 rad` J4 overshoot, and falling back
  to quintics on extreme curvature); chain non-pausing segments into one
  waypoint list, or pass `continuous=False` for exact pauses at tight corners.
  `both(...)` serializes arms on `motion_lock`; use `move_bimanual(...)` for
  true dual-arm sync (unequal-length lists are accepted directly; the shorter
  arm holds at its goal). Pre-filter candidate IK poses or tight strokes via
  `ok, reason = robot.check_trajectory_safety("left", wps)` (verifies linear
  quintic chords and does not prepend live `q_now`—include `q_now` as `wps[0]`
  for motion checks, or `[q_cand]` for a static check).
* **Micro-alignment & guarded contact (`R6`):** Keep `trim_iters=0` (default) on
  `go()` / `nudge()` near stiff surfaces (enabling `trim_iters > 0` builds up to
  `3 cm` bias into a table). Use `contact_move(...)` (`contact_force_n >= 4.5 N`,
  see [safety_rules.md](safety_rules.md) `R6`) on objects **above `z_table_m`**
  (not probing the table): it fails closed on IK ray drift near reach boundaries
  (use the nearer same-side arm), and you must size `max_distance_m` so the full
  stroke clears `z_table_m` + 2F-85 pad overhang
  ([hardware_limits.md](hardware_limits.md) §2) or `Fr3DuoSafetyChecker` rejects
  it before motion.
* **Large reorientations & tall-object retreat:** For `~180°` flips, split into
  horizontal yaw then `+90°` pitch, trying `q_seed=q_now` then fallback
  `q_seed=home[side]` (one 7-DOF seed per call) to avoid wrist singularities.
  After releasing tall objects, add their box to `mp.Scene3D` and run a
  vertical-first retreat before homing.
* **Gripper polarity, tabletop grasp floor (`R9`) & post-grasp lift:** Robotiq
  polarity is `0.0` = open, `1.0` = closed (opposite YAM/SO-101); verify grasps
  via `grip_status(side, ratio).is_object_grasped` (`R9`). Keep top-down
  tabletop grasps at `z >= z_table_m + 0.025..0.030 m` to clear the 2F-85's
  `+17.7 mm` closed-tip plunge ([hardware_limits.md](hardware_limits.md) §2).
  After closing, re-read live `q_rad` (`R5`) and re-plan vertical lift-off at
  `speed_deg_s=8` instead of reusing a pre-grasp lift (avoids `joint_reflex`).
* **Dynamic `<freejoint/>` physics in REPL:** See [mujoco_sim.md](mujoco_sim.md)
  §2; because `custom_spec` is a Python `MjSpec`, pass it from a tiny adapter
  factory calling `build_repl_config(custom_spec=spec, sim_physics=True)` rather
  than JSON `--adapter-args`, and call `step_sim(0.2)` in `eval` to settle props.
* **Metric observation, phases & `snap_fk`:** Call
  `obs = observe(include_depth=True)` for `obs.calibration`, `obs.depths`,
  `obs.z_table_m`, and `obs.table_box_bounds`; call `set_phase("grasp")` to tag
  MP4 phases. Call `info = snap_fk("logs/fk_view.jpg")` (cyan=left, orange=right
  + `1 cm` XY ticks) and read `info["projected"][cam].get(side)` (`None` if out
  of FOV).

```bash
python3 "$REPL" eval --socket "$SOCK" <<'EOF'
# 1. Metric observation + warm collision-checked free-space move
set_phase("approach")
obs = observe(include_depth=True)
pl = planner("left", gripper_cmd=0.0)
# (build Scene3D with obs.table_box_bounds + pl.add_other_arm_to_scene, plan, then:)
# move_arm("left", plan["waypoints"], speed_deg_s=15.0)
# or move_bimanual(left_wps, right_wps, speed_deg_s=15.0)

# 2. Visual micro-nudge (keep trim_iters=0 near surfaces) + FK crosshair check
set_phase("align")
nudge("left", dx=0.015, dy=-0.010, trim_iters=0)
fk_info = snap_fk("logs/pre_grasp_fk.jpg")  # info["projected"][cam].get("left")

# 3. Guarded vertical contact above table (R6) + R9 grasp check (1.0 = CLOSED)
set_phase("grasp")
c_res = contact_move("left", (0, 0, -1), max_distance_m=0.05, contact_force_n=5.0)
g_st = grip_status("left", 1.0)
print("contact:", c_res.contact_detected, "grasped:", g_st.is_object_grasped,
      "gap_mm:", round(g_st.estimated_jaw_gap_mm, 1))
EOF
```

### 4.3 Guarded Place-and-Release

Confirm contact and bounded lateral FK drift (`< 8 mm`) before opening the
gripper so a missed contact never releases mid-air:

```python
start_xy = np.asarray(state("left")["left"]["pos"][:2])
# Size max_distance_m so start_z - max_distance_m clears z_table_m + 2F-85 tip offset:
res = contact_move("left", (0, 0, -1), max_distance_m=0.06, contact_force_n=5.0)
drift_m = float(np.linalg.norm(res.final_tcp_pos_base[:2] - start_xy))
if not (res.ok and res.contact_detected and drift_m < 0.008):
  raise RuntimeError(f"No contact ({res.reason}); drift={drift_m:.4f} m")
grip_status("left", 0.0)  # contact confirmed; open gripper (0.0 = OPEN)
```

### 4.4 Reflex & E-Stop Recovery (`R4`)

* **Tabletop `cartesian_reflex` during jaw closure:** Open the gripper **first**
  (`grip_status(side, 0.0)` / `robot.move_gripper(side, 0.0)`) to relieve
  tabletop contact before calling `robot.recover_errors()` (otherwise the reflex
  cannot clear while jaws press the surface), then lift clear with
  `move_arm(side, [q_now, q_up], allow_initial_table_lift=True)` or `park(side)`
  and re-read `state()` before re-grasping.
* **Other minor Franka reflex (FCI still connected):** Relieve contact if
  needed, run `robot.recover_errors()` inside `eval`, and re-read `state()`.
* **Physical E-stop or dropped FCI socket:** Run
  `robot_repl.py stop --socket "$SOCK"` (or `Ctrl-C` in `tmux`), clear errors in
  Franka Desk, run `bringup.py probe` and re-activate grippers (`R4`), then
  restart `robot_repl.py serve`.

## 5. Multi-Phase State Sharing (`Fr3Session.context`)

`Fr3Session(robot, ..., context=...)` shallow-copies an optional initial mapping
into `session.context` so `run_phase(name, step)` closures share targets or arm
selections without outer mutable dicts (`s.planner(...)` already caches warm
planners internally):

```python
from fr3_config import default_sim_config
from fr3_duo_robot import Fr3DuoRobot
from fr3_session import Fr3Session

with Fr3Session(
    Fr3DuoRobot(default_sim_config(), mode="sim", enable_depth=True),
    context={"arm": "left"},
) as session:
  def perceive(s: Fr3Session) -> None:
    obs = s.robot.observe_scene(include_depth=True)
    s.context["q_now"] = obs.state.arm(s.context["arm"]).q_rad

  def plan(s: Fr3Session) -> None:
    pl = s.planner(s.context["arm"], gripper_cmd=0.0)
    s.context["ee_pos"], _ = pl.fk(s.context["q_now"])

  session.run_phase("perceive", perceive)
  session.run_phase("plan", plan)
```

## 6. VQA `0-1000` 3D Localization

Compose `fr3_vqa.ask_scene_vqa` `0-1000` pointing (`[y, x]`, see
[`rgb-object-localization`](../../rgb-object-localization/SKILL.md)) with
aligned wrist depth (`fr3_model.deproject_pixel_to_base`) and `z_table_m`
ray-plane fallback (`fr3_model.intersect_pixel_plane_base`):

```python
import json, re
import fr3_model, fr3_vqa, numpy as np

cam = "wrist_camera_left"  # wrist cams supply obs.depths; head_camera_* are RGB-only -> ray-plane
prompt = 'Locate "red cube". Return ONLY JSON: [{"label": "red cube", "point": [y, x]}] in 0-1000 coords.'
res = fr3_vqa.ask_scene_vqa(obs, prompt, cameras=(cam,))
if res["status"] != "ok":
  raise RuntimeError(f"VQA fallback saved: {res.get('output_dir')}")
m = re.search(r"\[.*\]", res["answer"], re.DOTALL)
if m is None:
  raise ValueError(f"Expected JSON list in VQA answer: {res['answer']!r}")
y_1k, x_1k = json.loads(m.group(0))[0]["point"]
h, w = obs.frames[cam].shape[:2]
u, v = x_1k * w / 1000.0, y_1k * h / 1000.0
ui, vi = int(np.clip(round(u), 0, w - 1)), int(np.clip(round(v), 0, h - 1))
cal, dmap = obs.calibration[cam], obs.depths.get(cam)
patch = dmap[max(0, vi - 4):vi + 5, max(0, ui - 4):ui + 5] if dmap is not None else np.empty(0)
valid = patch[np.isfinite(patch) & (patch > 0.0)]
if valid.size:
  pos_base = fr3_model.deproject_pixel_to_base(u, v, float(np.median(valid)), cal.K, cal.T_base_cam)
else:
  pos_base = fr3_model.intersect_pixel_plane_base(
      u, v, cal.K, cal.T_base_cam, obs.z_table_m  # add ~obj half-height for 3D props
  )
```
