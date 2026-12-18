# Franka Research 3 Duo Safety Rules & Operational Rationale (`R1-R16`)

Follow `R1-R16` whenever operating, programming, or bringing up a dual-arm
**FR3 Duo** (`left`/`right` 7-DOF arms, Robotiq 2F-85 grippers, ZED Mini, D405).

## Summary of Rules `R1-R16`

| Rule | Title | Technical Enforcement & Operational Gate |
| :--- | :--- | :--- |
| **R1** | Confirm Desk & get `"go"` before live motion | Confirm Desk brakes open, FCI enabled, tilted Duo gravity vector + Robotiq 2F-85/wrist-camera payload configured. Before energizing live actuators, state arms, start/end poses, `z_min`, peak joint speed, and abort instructions, and wait for explicit human `"go"`. Never ask `"go"` for `--dry-run`, `read_only=True`, `bringup.py probe`, or software setup. |
| **R2** | Auto-run `--dry-run` first | Always run `--dry-run` (offline `Fr3DuoSafetyChecker` bounds, collision, and FK validation with zero hardware access) before requesting live `"go"`. **Once `config/robot_config.json` is populated and `bringup.py probe` reports `ready_for_motion`**, `--dry-run` the target task directly without re-running bring-up motion steps. For first-time bring-up, step `bringup.py probe -> bind -> calibrate-grippers -> calibrate-table -> calibrate-cameras -> home`, changing one variable per trial. |
| **R3** | Abort key on every motion (`q` + `Enter`) | `AbortWatcher` monitors stdin (`q` + `Enter`) and `SIGINT` (`Ctrl-C`), smoothly decelerating ($C^2$) and unwinding backwards along `travelled_waypoints` to `rest_pose` **without opening grippers** so held payloads are never dropped mid-air. |
| **R4** | Clean FCI stop & post-E-stop recovery | Never close a 1 kHz `pylibfranka` control loop mid-motion; decelerate to zero velocity/acceleration (`MotionFinished`) at `rest_pose` first. After any E-stop or Franka reflex, clear errors in Desk, restart FCI + Robotiq serial sessions, and re-run `bringup.py probe` and `bringup.py calibrate-grippers` (or `activate_grippers()`) before resuming motion. |
| **R5** | Speed, $C^2$ quintic, joint & clearance limits | Use $C^2$ quintics (`<= 15 deg/s` under `kIgnore`, `<= 30 deg/s` on `PREEMPT_RT` `kEnforce`, `<= 45 deg/s` explicit `realtime_mode="enforce"`), `0.100 rad` J4 margin (`[-2.9421, -0.2518] rad`), `<= 7.5 rad/s^2` / `3500 rad/s^3` on J1-J2 (`9.5` / `4500` on J3-J7), `>= 0.030 m` inter-arm clearance, `z_table_m` tabletop floor, and live `q_rad` re-reads across skill/gripper boundaries. |
| **R6** | Pre-flight cameras & free-air `tau_ext` | Verify all 4 canonical RGB streams (`age <= 0.30 s`, non-frozen digests) and free-air `tau_ext <= 6.5 N` (`tau_ext_hat_filtered <= 4.5 Nm`) before motion. For guarded contact (`move_cartesian_until_contact`), set **`contact_force_n >= 4.5 N` after tare** (`3-4 N` free-air posture drift); joint torque sensors under-read downward (`-Z`) contact by `~2.8x`, so cap `tau_ext <= 9.0 N` (probing) and `<= 18.0 N` (manipulation). |
| **R7** | Record video of every motion | Record continuous 4-camera MP4 + telemetry from before leaving `rest_pose` until returning cleanly to `rest_pose`. |
| **R8** | Forward kinematics (`fr3_model.py`) | Verify `fk_pos_error_m <= 5.0 mm` (`0.005 m`) between `fr3_model.compute_arm_fk` (`FLANGE_TO_PINCH_POS_M`) and Desk `O_T_EE` (`F_T_EE`-compensated) before motion. |
| **R9** | Honest grasp & contact verification | Never bypass tactile checks with geometry shortcuts (like `or tcp_dz <= ...`) or infer grasps from width alone; verify jaw travel shortfall (`RobotiqStatus.is_object_grasped`: `obj_status == 2` and `position_ratio < empty_close_threshold`, using calibrated per-arm `gripper_closed_ratio - 0.025` when saved) corroborated by load delta or multi-view vision. |
| **R10** | Re-verify after drift or bumps | Re-run `bringup.py probe` (and `bringup.py calibrate-table` / `calibrate-cameras` if geometry or mounts shifted) after bumps or hardware changes. |
| **R11** | Interactive abortable terminal (recommend `tmux`) | Run live hardware CLIs and control scripts in a persistent interactive terminal (recommended: a `tmux` session, e.g., `robot`) so the operator can watch telemetry and issue `q` + `Enter` aborts. |
| **R12** | Keep `robot_config.json` current | Update `config/robot_config.json` after calibration or hardware changes (optionally keep concise session notes such as `NOTES.md` if helpful). |
| **R13** | Clean single-purpose scripts | Write self-checking scripts with `--dry-run` and JSON config; keep `--dry-run` tests green before hardware runs. |
| **R14** | Concise stage summary *(recommended)* | After bring-up or hardware runs, concisely report outcome, key metrics/overlays, any concerns, and the next human action needed. |
| **R15** | Auto-advance non-motion stages | Auto-advance across software, `--dry-run`, and read-only checks; pause only for physical human actions or `R1` live-motion `"go"`. |
| **R16** | Human safety & E-stop first | Keep the physical E-stop within immediate operator reach and ensure actuators are idle before any human touches the arms, cables, or workspace. |

## 1. Pre-Flight & Franka Desk Rationale (`R1`, `R2`, `R6`, `R8`)

* **Tilted Duo Gravity & Payload (`R1`, `R6`):** Angled pedestals tilt `link0`
  `+Z` off vertical; default `(0, 0, -9.81)` gravity or `0 kg` payload (ignoring
  `~0.95 kg` 2F-85 + wrist D405) causes `> 15 N` free-air `tau_ext` and droop.
* **`--dry-run` vs. `read_only=True` (`R2`):** `--dry-run` checks MuJoCo safety
  offline with zero hardware access; `read_only=True` reads live FCI/cameras
  while raising `RuntimeError` on actuation.
* **Non-Frozen Digests (`R6`):** Stalled USB buffers can advance timestamps
  with repeated frames; `check_freshness` verifies `age <= 0.30 s` and changing
  pixels.

## 2. 1 kHz FCI Streaming, Limits & Boundary Sync (`R3`, `R4`, `R5`)

* **1 kHz Isolation (`R4`, `R5`):** Each arm runs in an isolated
  `ArmWorkerProcess` (GC paused) with $C^2$ quintics (`v=a=0`, `MotionFinished`)
  to prevent `communication_constraints_violation`. Non-`PREEMPT_RT` defaults to
  `realtime_mode="auto"` (on `Fr3DuoRobot` / `fr3_camera_calibration`) ->
  `kIgnore` (`<= 15 deg/s`; `max_joint_speed_deg_s` up to `45 deg/s` on RT).
* **Floor & Lift-Off (`R5`):** Fit `z_at_xy(x, y)` if table pitch is nonzero;
  keep `allow_initial_table_lift=False` in tasks (`bringup.py home` sets `True`
  for `<= 0.015 m` upward lift-off).
* **Boundary `q_rad` Sync (`R5`):** Re-read
  `robot.read_state().arm(arm).q_rad` across skill or gripper boundaries;
  `Fr3DuoRobot` snaps `<= 5e-3 rad` jitter onto `wps[0]` on multi-knot moves
  and prepends live `q_start` on `> 5e-3 rad` drift (or single-waypoint
  `> 1e-4 rad`), so stale `q_at_grasp` waypoints can plunge into the table and
  trip `cartesian_reflex`.

## 3. External Force/Torque (`tau_ext`) Without Wrist FT (`R6`, `R9`)

* **Coupled `6x7` SVD:** `fr3_model.estimate_external_wrench_base` computes
  `base`-frame `+w_env_on_robot` via `mj_rne` (`qvel=0`) and coupled `6x7`
  spatial Jacobian SVD (`s_floor=0.05`); never split `3x3` blocks.
* **`-Z` `~2.8x` Under-Read (`R6`):** Downward contact under-reads by `~2.8x`
  (`~13.7 N` `tau_ext` ≈ `~38.4 N` physical) with `3-4 N` posture drift. Use
  `contact_force_n >= 4.5 N` after tare, cap `tau_ext <= 9.0 N` (probe) /
  `<= 18.0 N` (manip), and E-stop on wrist bowing or pad deflection.
* **Grasp Verification (`R9`):** Empty pads stall at `0.82-0.91` (`~26 N`).
  Require nonzero travel + `RobotiqStatus.is_object_grasped` (`obj_status == 2`,
  `position_ratio < calibrated_closed_ratio - 0.025`, or `< 0.80` uncalibrated)
  corroborated by load delta or camera views.
