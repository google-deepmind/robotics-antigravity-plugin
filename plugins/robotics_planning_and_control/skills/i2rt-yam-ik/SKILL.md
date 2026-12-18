---
name: i2rt-yam-ik
description: Solves 6-DOF inverse kinematics for the I2RT YAM and YAM Pro robot arm using Mink + DAQP on combined YAM + gripper MJCF. Use only when computing joint targets or local Cartesian moves on an I2RT YAM or YAM Pro robot arm. Don't use for non-YAM inverse kinematics, general quadratic programming (QP) solvers, or non-robotics tasks.
metadata:
  publisher: google
---

# I2RT YAM Inverse Kinematics (`mink` + `daqp` via [`YamIk`](scripts/yam_ik.py))

Use bundled [`YamIk`](scripts/yam_ik.py) (`pip install mink daqp mujoco`, `<1 ms`/solve on Linux & macOS) parameterized by `arm_type` (`"yam"` or `"yam_pro"`) and `gripper_type` (`"linear_4310"`, `"crank_4310"`, `"linear_3507"`, `"flexible_4310"`, etc.) via `combine_arm_and_gripper_xml` — **never** load standalone `yam.xml` when driving a gripper-equipped arm because bare `yam.xml` has `nsite = 0`:

1. **Dynamic `grasp_site` Jaw-Closing Axis & Wrist Camera Extrinsics**:
   - YAM has 3 parallel pitch axes (`J2 || J3 || J4`) and a `74.0 mm` `J4-J5`
     non-spherical wrist offset.
   - `+Z_site` is always the forward approach vector, while the parallel-jaw
     closing stroke is **`±X_site` in `i2rt >= v1.4.7`** (flange-aligned TCP)
     and **`±Y_site` in older `i2rt` / `mujoco_menagerie` XMLs**. `YamIk`
     introspects the finger slide axis directly from `self.model`
     (`ik.closing_axis_site` and `ik.jaw_perp_axis_site`)—never hardcode
     `+X_site` or `±Y_site` by hand.
   - For wrist-mounted D405 CAD priors, call `ik.wrist_cam_extrinsic()` (which
     maps the rigid flange D405 mount into the loaded model's exact
     `grasp_site` frame) and verify sign with a single hover step.
   - Use `ik.make_grasp_pose(pos, approach_dir, jaw_perp_axis=...)` (for
     arbitrary 3D approach vectors — top-down, angled, or side grasps) or
     `q, tilt_deg = ik.solve_topdown(x, y, z, obj_yaw_rad=None,
     max_tilt_deg=...)` (tries `0°` first and incrementally relaxes outward
     radial tilt `0° → 2° → 5° → 8° → 10° → 12° → 15° → 20°` only when YAM's
     `J4 ∈ [-97°, +90°]` limit blocks `0°`, returning the exact `tilt_deg`
     actually used so `ik.solve()` never silently alters orientation):
     - **Keep `max_tilt_deg=0.0`** for **table-level grasps (`z < 10 cm`)**,
       **2D wrist-Jacobian calibration (`fit_wrist_jacobian`)**, and **visual
       servoing** where constant `0°` pitch matters (tilting past `~10°` lifts
       the trailing jaw above small objects like markers).
     - **Opt into `max_tilt_deg=20.0`** for **hover/transit waypoints
       (`z >= 10 cm`)** where `J4` routinely hits `-97°` at `0°` and slight
       outward tilt is harmless (or `<= 8–10°` at extreme outer-reach grasps);
       always use `ik.fk(q)` for exact 3D transforms. In
       [`robot-repl`](../robot-repl/SKILL.md), call
       `q, tilt = solve_topdown(x, y, z, max_tilt_deg=20.0)` (or
       `ik_solvers[arm].solve_topdown(...)` on bimanual) + `move_q(arm, q)`
       rather than passing `max_tilt_deg` to `go()`.
     - Pass `jaw_perp_axis=None` (`obj_yaw_rad=None`) for symmetric objects to
       keep wrist roll `J6` near neutral `0`.
     - For anisotropic objects where jaws must close perpendicular to a target
       axis `a`, pass `jaw_perp_axis=a` (`YamIk` aligns
       `ik.jaw_perp_axis_site || ±a` so `ik.closing_axis_site` closes across
       the object, wrapped by `±pi` around `J6 = 0` so `J6` stays inside
       `[-2.094, 2.094] rad`).
2. **Reliable Seeding & Mandatory FK Verification ([yam_ik.py](scripts/yam_ik.py))**:
   - Instantiate `ik = YamIk(arm_type=..., gripper_type=...)` once and call `q_goal = ik.solve(T_target, q_seed=...)`.
   - `Q_DEFAULT_SEED = [0.0, 1.2, 1.2, -1.2, 0.0, 0.0]` avoids stalling against `J4 in [-1.693, 1.571] rad` on downward grasps; pass `q_seed=q_actual[:6]` for local moves so `PostureTask` regularizes smoothly around the current configuration.
   - `YamIk.solve` enforces `solver="daqp"`, `ConfigurationLimit`, non-adjacent self-collision limits, frozen gripper DOFs (clamped to each model's `jnt_range`), fresh re-seeding every call, and strict MuJoCo FK verification (`pos_err <= 2 mm`), raising `ValueError` before motion if any phase waypoint is unreachable.
