---
name: workspace-calibration
description: >-
  Lazy cross-session robot workspace calibration (.robot_calibration.json) and
  tested helpers for surface-height probing, wrist hand-eye checks or local
  Jacobians, camera staleness, and on-demand interactive 3D fixed-camera PnP.
  Use when calibrating, verifying, or reusing spatial, camera, surface-height,
  or gripper calibration for robotic manipulation. Don't use for non-robot
  camera calibration or non-robotics tasks.
metadata:
  publisher: google
---

# Lazy Workspace Calibration ([`calibration.py`](scripts/calibration.py))

Use bundled [`calibration.py`](scripts/calibration.py) (`numpy opencv-python`)
for lazy, capability-keyed memoization in `.robot_calibration.json` (following
[`physical_robot_safety.md`](../../rules/physical_robot_safety.md)). **Nudge
first in [`robot-repl`](../robot-repl/SKILL.md); calibrate on demand:** whether
running one-shot tasks or preparing an unattended script (calibrate/probe live,
then `stop` before freezing), prefer live visual nudging over blind batch
scripts. In simulation, read model parameters directly (never share caches with
real); skip fixed-camera calibration when a wrist camera alone suffices, and
skip surface probing when RGB-D depth or visual nudging already gives Z.

1. **Cache, Intrinsics & Staleness**:
   - Store poses in the **robot base frame** and camera extrinsics in **OpenCV
     optical axes** (`+X` right, `+Y` down, `+Z` forward).
   - Call `load_calibration` / `save_calibration`, rescale `K` on resolution
     changes with `scale_intrinsics(K, from_wh, to_wh)`, and guard fixed-camera
     `T_world_cam` / `H` with `border_fingerprint(img)` and `is_border_stale`.
2. **Surface Height (Visual First; Optional `probe_surface_z`)**:
   - Skip probing for qualitative visual nudging. When an unattended script
     needs metric `surface_z`/`surface_z_cmd`, default to stepping closed jaws
     to a clear patch in `robot-repl` (`snap` + `read_file`), or read RGB-D.
   - Optionally call `probe_surface_z(..., mode="compliant"|"stiff", read_force_fn=...)`
     with un-trimmed moves (`trim_iters=0`) and force or straight-down views,
     **checking camera(s) to visually verify contact** (fall back to visual nudging
     on untested/squishy surfaces). Strongly avoid hand-rolling `|z_fk - z_cmd|`.
3. **Interactive 3D Fixed-Camera Calibration (On Demand)**:
   - Run full 3D overhead calibration only when the task needs metric rays
     across heights or a fast unattended/VLM-off script (e.g., overhead-only
     setup with no wrist CAD prior, or raised/multi-height targets where 2D
     homography suffers off-plane parallax).
   - Drive a live [`robot-repl`](../robot-repl/SKILL.md) nudge-look-nudge loop
     to capture **at least 8 non-coplanar poses** spanning multiple Z heights
     and image quadrants, recording actual FK `p_fk` and visually verified
     end-effector landmark pixels `(u, v)`.
   - Fit extrinsics with `cv2.solvePnP` using known/nominal intrinsics `K` (or a
     bounded focal-length scan — avoid unconstrained free-`fx` optimization on
     shallow Z spans). Verify by overlaying projected FK points/axes on a fresh
     frame and confirming with a live hover nudge before trusting it; persist
     `K`, `dist`, `T_world_cam`, and `border_fingerprint` in
     `.robot_calibration.json`.
   - Use `fit_plane_homography` only as a coarse single-plane seed for a wrist
     camera or when flat-tabletop localization suffices.
4. **Hand-Eye (`verify_wrist_extrinsic_sign` / `fit_wrist_jacobian`) & Gripper**:
   - *CAD `T_ee_cam` prior exists*: Check axis sign once when populating the
     cache (or if the mount was bumped) via `verify_wrist_extrinsic_sign(...)`.
   - *Extrinsics unknown*: Execute two orthogonal hover nudges and call
     `fit_wrist_jacobian(duv_dx, duv_dy, step_x_m, step_y_m)` to get `J_xy_uv`,
     then step with `jacobian_step_xy(J_xy_uv, uv_target, uv_ref)`.
   - Record `closing_axis_ee`, `open_cmd`, `closed_cmd`, and
     `gripper_empty_closed` once in `.robot_calibration.json`.
