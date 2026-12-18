---
name: fr3-duo-control
description: Franka Duo robot only (Franka Research 3 / FR3 Duo dual-arm cell with Robotiq 2F-85 grippers, ZED Mini and RealSense D405 cameras). Brings up, calibrates, homes, and controls it via pylibfranka on hardware or in MuJoCo sim. Use only when the user names Franka Duo, FR3 Duo, or fr3_duo.
metadata:
  publisher: google
---

# Franka Research 3 Duo Control (`fr3_duo`)

Operate a dual-arm **FR3 Duo** (`left`/`right` 7-DOF arms, Robotiq 2F-85
grippers, ZED Mini stereo, wrist RealSense D405 RGB-D) under `R1-R16`
([safety_rules.md](references/safety_rules.md)).

## 1. Setup Gate

1. **Offline sim:** `Fr3DuoRobot(default_sim_config(), mode="sim")` (no config
   or hardware needed).
2. **Returning/new hardware:** Follow
   [bringup_checklist.md](references/bringup_checklist.md) via
   [bringup.py](scripts/bringup.py). Run pure read-only
   `uv run scripts/bringup.py probe --output-dir logs/probe` first (~2 s). If
   `ready_for_motion` is true and `fk_projection_overlay_2x2.png` crosshairs sit
   centered on the fingertip pinch points, skip bring-up motion (`R2`); else run
   the needed `bind`, `calibrate-grippers`, `calibrate-table`, and `home` steps.
   For standard FR3 Duo mounts, `calibrate-cameras` is recommended whenever FK
   crosshairs look visibly offset or wrists are uncalibrated (ask `"go"` or
   `"skip"` to stay on nominal; head cameras safely fall back to nominal when
   needed). Require `validate_robot_config_complete(cfg) == []` before live
   motion.
3. **Verified HW (`R2`):** Run `Fr3DuoRobot(cfg, mode="hardware", dry_run=True)`
   first, then get explicit human `"go"` (`R1`) before `dry_run=False`.
4. **Env & GL:** Reuse one Python `3.9-3.12` venv (`uv venv --python 3.12 .venv`
   with `pylibfranka pyrealsense2 pyserial opencv-python numpy mujoco scipy
   pillow`) or `uv run scripts/bringup.py ...`. Leave `MUJOCO_GL` unset on
   desktop Linux (`fr3_model` defaults to `egl`; `osmesa` only if installed).

## 2. Frames & 13-Module API Card

* **Base:** `+X` forward (`[0.15, 0.95] m`), `+Y` robot-left / operator-right
  facing pedestal (`[-0.55, +0.55] m`; state both), `+Z` up (`z_table_m` ~
  `[-0.03, +0.05] m`).
* **State/TCP/Cameras:** `state_16d = [left_q1..q7, left_grip, right_q1..q7,
  right_grip]`; TCP `{side}/robotiq_gripper_{side}/pinch_site` (`0.145 m`,
  `+Z` approach, `±Y` jaw closing, `+X` `22 mm` pad width; open/closed
  `pad_box1` offsets in [hardware_limits.md](references/hardware_limits.md) §2);
  gripper `0.0`=`85 mm` open, `1.0`=`0 mm` closed (empty stall `0.82-0.91`); 4
  `1280x720` streams (`head_camera_{left,right}` ZED RGB-only;
  `wrist_camera_{left,right}` D405 `pyrealsense2` + opt aligned depth on wrists
  only in both sim and HW). Plain dataclasses only (attribute access).

| Module | Primary Symbols & Role |
| :--- | :--- |
| [bringup.py](scripts/bringup.py) | Non-interactive JSON CLI: `probe`, `bind`, `calibrate-table`, `calibrate-grippers`, `calibrate-cameras`, `home`. |
| [fr3_config.py](scripts/fr3_config.py) | `load_robot_config`, `save_robot_config`, `default_sim_config`, `validate_robot_config_complete`, `check_calibrated_camera_serials`, `resolve_realtime_config`, `cfg.z_table_m`, `cfg.table_box_bounds` (`TableBounds`). |
| [fr3_model.py](scripts/fr3_model.py) | `build_fr3_duo_spec`, `build_fr3_duo_mjcf`, `compute_arm_fk`, `estimate_external_wrench_base`, `get_camera_calibration_opencv`, `project_base_points_opencv`, `deproject_pixel_to_base`, `intersect_pixel_plane_base`, `FLANGE_TO_PINCH_POS_M`, `DEFAULT_REST_POSE_RAD`, `MIN_INTER_ARM_CLEARANCE_M`. |
| [fr3_safety.py](scripts/fr3_safety.py) | `AbortWatcher`, `Fr3DuoSafetyChecker` (enforces `J4 >= -2.80 rad` self-collision floor), `clamp_q_to_padded_limits` (J4 `[-2.9421, -0.2518]`), `validate_joint_waypoints`, `generate_quintic_trajectory`, `generate_continuous_spline_trajectory`, `simplify_joint_polyline`. |
| [fr3_arm_controller.py](scripts/fr3_arm_controller.py) | 1 kHz `ArmWorkerProcess`, Desk/FK audit (`probe_arm_readonly`, `audit_arm_desk_config`), `recover_pylibfranka_errors`. |
| [robotiq_gripper_controller.py](scripts/robotiq_gripper_controller.py) | `RobotiqGripper`, `RobotiqStatus` (`is_object_grasped`, `is_empty_closed`, `estimated_jaw_gap_mm`), `discover_robotiq_ports`, `probe_gripper_readonly`. |
| [fr3_camera_controller.py](scripts/fr3_camera_controller.py) | `Fr3DuoCameraController`, `V4L2Camera`, `CameraFrame`, `CameraCalibration` (`K`, `T_base_cam`, `T_ee_cam`, `intrinsics_tuple`, `mp_intrinsics`, `mj_pose`), `discover_cameras`, `apply_rectified_camera_calibration`, `render_contact_sheet`. |
| [fr3_camera_calibration.py](scripts/fr3_camera_calibration.py) | Markerless RGB-D + 4-bin Chamfer extrinsic solver (`run_markerless_extrinsic_calibration`). |
| [fr3_duo_robot.py](scripts/fr3_duo_robot.py) | `Fr3DuoRobot(config, mode="hardware"\|"sim", dry_run=False, read_only=False, enable_depth=False, realtime_mode="auto", custom_spec=None, sim_physics=False)`: `read_state` (`RobotState`/`ArmPoseState`), `observe_scene` (`SceneObservation`), `safety`, `check_trajectory_safety`, `activate_grippers`, `move_gripper`, `move_arm_waypoints`, `move_bimanual_waypoints` (`continuous=True` default), `move_cartesian_until_contact` (`ContactMoveResult`), `step_sim`, `close_thread_renderer`, `home`, `recover_errors`, `record_episode`, `stop_recording`, `draw_fk_crosshairs`. |
| [fr3_recording.py](scripts/fr3_recording.py) | Thread-safe `EpisodeRecorder` (`set_phase`, `episode_mosaic.mp4`, `episode_frames.jsonl`, `episode_summary.json`), `MosaicVideoWriter`, `save_rgb_png`. |
| [fr3_session.py](scripts/fr3_session.py) | Optional `Fr3Session(robot, abort_watcher=..., record_dir=..., context=...)` with warm cached `planner(arm)` (`solve_ik()["success"]`, `plan_arm()["solved"]`, `plan_cartesian_stroke()["solved"]`), shared `context` dict, and `run_phase(...)`. |
| [fr3_vqa.py](scripts/fr3_vqa.py) | Optional unattended `ask_scene_vqa` (`gemini-4-hydrogen`), `decide_scene` (`gemini-decision-1`), `load_saved_observation`. |
| [fr3_repl_adapter.py](scripts/fr3_repl_adapter.py) | [`robot-repl`](../robot-repl/SKILL.md) adapter layered on `Fr3Session` (`build_repl_config`, optional `custom_spec` / `sim_physics` + `step_sim`, and `snap_fk` FK-crosshair 2x2 JPEG overlay). |

## 3. Composition & Canonical Stacked Pattern

* **Interactive Live REPL
  ([`fr3_repl_adapter.py`](scripts/fr3_repl_adapter.py)):** After
  `bringup.py probe` reports `ready_for_motion`, serve
  [`robot-repl`](../robot-repl/SKILL.md) in a persistent terminal (e.g. `tmux`,
  `R11`)
  with `--adapter <skill_dir>/scripts/fr3_repl_adapter.py` (`sim` -> `hardware`
  `"dry_run": true` -> `"dry_run": false` after `"go"` per `R1`/`R2`;
  auto-records 4-cam MP4 on live HW per `R7`). Exposes `session`, `planner`,
  `run_phase`, `move_arm`, `move_bimanual`, `contact_move`, `grip_status`,
  `observe`, `snap_fk`, `set_phase`, `step_sim`, and `abort`. Always run
  `robot_repl.py stop` before re-running `bringup.py` or calibration CLIs. Full
  commands & hybrid patterns: [agent_recipes.md](references/agent_recipes.md)
  §4.

Re-read live `robot.read_state().arm(arm).q_rad` across skill or gripper
boundaries (`R5`), and inspect `observe_scene(output_dir=...)` PNGs via
`read_file` before contact/placement. `Fr3Session` also remains available for
warm cached per-arm planners and shared `session.context` across `run_phase`
stages.

```python
from pathlib import Path
import sys, tempfile

_SKILLS = Path(__file__).resolve().parents[2]
for s in ("fr3-duo-control", "motion-planning", "rgb-object-localization", "visual-servoing"):
  sys.path.insert(0, str(_SKILLS / s / "scripts"))

from fr3_config import load_robot_config
from fr3_duo_robot import Fr3DuoRobot
from fr3_safety import AbortWatcher, clamp_q_to_padded_limits
import fr3_model, ibvs, motion_planner as mp, rgb_localization

cfg = load_robot_config()  # honors $FR3_DUO_CONFIG or config/robot_config.json
with Fr3DuoRobot(cfg, mode="sim", enable_depth=True) as robot, AbortWatcher() as aw, robot.record_episode("logs/run_01") as rec, tempfile.TemporaryDirectory() as tmp:
  mjcf = Path(tmp) / "fr3_duo.xml"
  mjcf.write_text(robot.mjcf_xml, encoding="utf-8")
  planner = mp.RobotArmPlanner(mjcf_path=str(mjcf), arm="left", gripper_cmd=0.0)
  obs = robot.observe_scene()
  state, cal, bounds = obs.state, obs.calibration, obs.table_box_bounds
  scene = mp.Scene3D()
  scene.add_aligned_box("table", center=bounds.center, half_extents=bounds.half_extents, group="table")
  planner.add_other_arm_to_scene(scene, other_arm_q=state.right.q_rad, other_gripper_cmd=state.right.gripper_ratio)

  hl, wl = cal["head_camera_left"], cal["wrist_camera_left"]
  pose_3d = rgb_localization.ray_plane_contour_pose(mask_u8, hl.K, hl.T_base_cam, z_plane_m=obs.z_table_m)
  table_pt = fr3_model.intersect_pixel_plane_base(640.0, 360.0, hl.K, hl.T_base_cam, obs.z_table_m)

  rec.set_phase("approach")
  plan = planner.plan_arm(scene, state.left.q_rad, q_pregrasp)
  robot.move_arm_waypoints("left", [clamp_q_to_padded_limits(q).tolist() for q in plan["waypoints"]], abort_watcher=aw)

  rec.set_phase("grasp")
  step = ibvs.Ibvs(*wl.intrinsics_tuple).compute_step(u, v, z_depth, u_goal, v_goal, wl.T_ee_cam)
  contact = robot.move_cartesian_until_contact("left", direction=(0, 0, -1), max_distance_m=0.05, contact_force_n=5.0, abort_watcher=aw)
  g_status = robot.move_gripper("left", 1.0, abort_watcher=aw)

  rec.set_phase("lift")
  lift = planner.plan_cartesian_stroke(robot.read_state().left.q_rad, lift_pos, scene=scene)
  robot.move_arm_waypoints("left", [clamp_q_to_padded_limits(q).tolist() for q in lift["waypoints"]], abort_watcher=aw)
```

## 4. References

| Guide | Covers |
| :--- | :--- |
| [safety_rules.md](references/safety_rules.md) | `R1-R16` gates, 1 kHz RT isolation, `-Z` `2.8x` force under-read, `R9` grasp checks. |
| [bringup_checklist.md](references/bringup_checklist.md) | Env/firmware pins, 1-turn returning & 3-turn cold-start chat handoff, minimal config, cal gates. |
| [hardware_limits.md](references/hardware_limits.md) | Joint/accel/jerk limits, Duo base frame, Modbus registers, 4-cam specs, Linux USB/RS-485/V4L2 ops. |
| [mujoco_sim.md](references/mujoco_sim.md) | `mode="sim"`, dynamic `<freejoint/>` physics (`custom_spec`, `sim_physics=True`, `step_sim`), GL thread cleanup, `MjSpec` / Studio, JSONL replay. |
| [scene_understanding.md](references/scene_understanding.md) | Unattended `fr3_vqa.py` Decisions API (`decide_scene`), gate granularity, open-ended VQA (`ask_scene_vqa`), offline mocked tests. |
| [agent_recipes.md](references/agent_recipes.md) | Depth/VQA 3D localization, `Fr3Session.context`, FK overlay, JSONL reload, smoke tests, cal capture, Live REPL cookbook. |
