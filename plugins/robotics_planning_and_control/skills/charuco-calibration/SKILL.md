---
name: charuco-calibration
description: >-
  Calibrates robot workcells (intrinsics, eye-in-hand and world extrinsics,
  table plane, latency, and joint offsets) from one printed ChArUco sheet. Use
  only when the user asks for ChArUco or printed-board robot/camera calibration.
  Don't use for boardless workspace-calibration, quick tabletop probing before
  manipulation, or non-robot cameras.
metadata:
  publisher: google
---

# Single-Sheet ChArUco Workcell Calibration

Calibrate any fixed- or floating-base robot workcell from a single printed
ChArUco sheet lying flat on the tabletop using bundled scripts (following
[`physical_robot_safety.md`](../../rules/physical_robot_safety.md)):

- [`scripts/charuco_lib.py`](scripts/charuco_lib.py) — exact-scale board PDF
  generator, multi-scale detector, solvers, uncertainty, ChArUco board-line
  overlays, safe I/O, and offline CLI (`preflight`, `generate-board`,
  `calibrate-world-intrinsics`, `solve`).
- [`scripts/calibration_runner.py`](scripts/calibration_runner.py) —
  embodiment-agnostic runner (`discover`, `wave-calibrate`, `sweep-capture`)
  over 3 minimal `Protocol` interfaces (`CameraStream`, `KinematicsBackend`,
  `ArmBackend`), plus `V4L2CameraStream` and optional `RealSenseCameraStream`.
- [`scripts/yam_calibration_runner.py`](scripts/yam_calibration_runner.py) —
  thin I2RT YAM adapter wiring stock `i2rt` and `yam_ik`.
- [`scripts/trossen_calibration_runner.py`](scripts/trossen_calibration_runner.py)
  — thin Trossen WidowX AI (`wxai_v0`) adapter wiring `trossen_arm`, MuJoCo
  `wxai_follower.xml` FK/IK, RealSense EEPROM V4L2 resolution (`rs-v4l2://`),
  and `bimanual-solve`.
- [`scripts/wave_dashboard.py`](scripts/wave_dashboard.py) — live browser
  dashboard for `wave-calibrate` showing the live camera stream, detected
  corners, captured views with validity and per-view RMSE, 6x4 coverage map,
  3D perspective next-pose target guide, and an interactive `--demo` simulator.
- [`scripts/edge_wireframe_fit.py`](scripts/edge_wireframe_fit.py) — mask-free
  6-DoF end-effector wireframe-to-edge alignment used by `solve_session` to
  verify `T_ee_cam` against static wrist-camera edges and unlock last-joint
  zero-offset estimation.

## 0. Host Environment & Preflight (Zero Motion)

Prefer an isolated `uv` run or dedicated virtualenv over system `/usr/bin/python3`
(which often ships broken NumPy 2.x / `cv2` ABI mismatches). **Do not**
recursively scan or grep host directories hunting for random venvs:

```bash
# Recommended: PEP 723 inline dependencies (auto-provisions Python 3.10–3.12 + cv2.aruco)
uv run scripts/charuco_lib.py preflight

# Or dedicated venv (also used for YAM when `i2rt` is installed from source):
# uv venv --python 3.12 .venv && uv pip install --python .venv/bin/python \
#   numpy "opencv-contrib-python-headless>=4.7" mujoco trossen-arm
python3 -c "import cv2; assert hasattr(cv2, 'aruco')" && python3 scripts/charuco_lib.py preflight
```

- `charuco_lib.py` and `trossen_calibration_runner.py` declare PEP 723
  `# /// script` metadata so `uv run` works with zero manual installs.
- `mujoco`, `pyrealsense2`, `i2rt`, `mink`, and `scipy` are lazy-imported only
  when needed. Both OpenCV `4.6` and `4.7+` ChArUco APIs are supported.

## 1. Print the Exact-Scale ChArUco Board

Always ask the user whether they already have a printed ChArUco sheet on hand or
would like you to generate a single-page Letter or A4 **PDF** (never print a
PNG) for printing:

```bash
python3 scripts/charuco_lib.py generate-board \
  --output charuco_7x5_30mm.pdf --paper letter --dpi 300 \
  --squares-x 7 --squares-y 5 --square-mm 30 --marker-mm 22 \
  --aruco-dict DICT_5X5_100
```

1. Print at **100% / Actual Size** (disable "Fit to page" / "Shrink to fit").
2. Keep the sheet **completely flat and rigid — never fold, bend, or crease
   it**. Tape it completely flat on the tabletop or mount it on a rigid flat
   backing board (clipboard, hardcover book, or foam board) — loose paper curls
   at the edges, inflating reprojection error and apparent tabletop tilt.
3. Measure the printed **`100.0 mm` ruler bar** with a physical ruler and
   confirm the reading before running `sweep-capture`. If it reads e.g.
   `99.4 mm`, pass `--scale-x 0.994 --scale-y 0.994` to every capture command.
   If mounted on rigid backing, pass `--board-thickness-mm <mm>` so the tabletop
   height subtracts board thickness along the table normal.
4. `session_info.json` automatically persists `board_spec` (including
   `aruco_dict`, scales, and thickness) so offline `solve` always matches capture.

## 2. Core Design & Capability Rules

- **Two camera mounts only**: `mount="world"` (static overhead/side cameras) and
  `mount="link"` (rigidly mounted to any moving link such as wrist, torso, or
  head).
- **Never guess camera intrinsics for solving**:
  - **World (fixed) cameras** must have verified `(K, D)` from SDK/EEPROM (e.g.
    RealSense), a prior calibration JSON, or Setup 1 (`wave-calibrate`). Any
    world camera lacking verified `K` has its 3D pose skipped with an explicit
    reason.
  - **Link (wrist) cameras** do **not** need handheld `wave-calibrate` — when
    factory/prior `(K, D)` is absent, `discover` uses a planning-only nominal
    FOV to plan the IK sweep, and `solve` calibrates real `(K, D)` directly from
    the multi-view arm sweep before solving eye-in-hand.
- **Fixed vs. floating base**: `plan_capabilities(..., base_type="fixed" |
  "floating")` reports what is observable (eye-in-hand, intrinsics, pairwise
  camera transforms, latency; depth bias is currently library-only via
  `charuco_lib.solve_depth_calibration`) and skips unobservable quantities
  (e.g. static `T_base_cam` and tabletop `z` on a floating base).
- **Arbitrary N-DoF**: Never assume 6-DoF; aside from the single smooth
  pre-sweep end-effector open step (which exposes fingers/tools for wireframe
  verification), trailing gripper/hand joints are copied verbatim and held fixed
  on every arm command.

## 3. Mandatory Safety Gates

Before running any robot motion (`sweep-capture`):

1. **Explicit user confirmation (separate from `discover`)**: Run zero-motion
   `discover` first, inspect `discover_overview.png`, and then explicitly ask
   the user to confirm the workspace is clear before passing `--confirm-motion`
   to `sweep-capture` (or let them type `YES` at the prompt). Do not bundle
   `discover` and `sweep-capture` into a single turn without an explicit
   motion-clear confirmation in between.
2. **Offline IK pre-verification**: `discover` verifies 100% of sweep poses
   (and interpolated joint-space transition midpoints) before any motor moves,
   enforcing `>= 0.25 rad` joint-limit margin, `z >= z_board + 0.16 m` tabletop
   clearance for both end-effector and camera, base-column keep-out, a viewing
   tilt cap (`--max-tilt-deg 48`, hard cap `55 deg`), and optional cable-stop
   wrist roll clamp (`--wrist-roll-joint -1 --max-wrist-roll-deg 60`).
3. **Bounded motion & park-on-exit**: Stall-clamped quintic moves default to
   `<= 0.50 rad/s` (hard cap `0.80 rad/s`, `max_step_s=0.03`, `>= 2 ms` yield).
   `try/finally` plus `SIGINT`/`SIGTERM` handlers always return smoothly to the
   park pose (`<= 0.50 rad/s`) before closing hardware. Aside from the smooth
   pre-sweep end-effector open step, gripper joints are held fixed during all
   arm motions.

## 4. Two-Setup Calibration Workflow

### Step A — Zero-Motion `discover` (< 5 s)

Run `discover` directly — **do not** write ad-hoc camera snapshot scripts first.
`discover` captures `discover_overview.png` across all cameras (`world` before
arm bus), fails fast and skips unresponsive `--world-cam` streams after
`--cam-timeout-s` (default `3 s`), prints per-camera corner counts (plus exact
flag hints such as `--board-hint-xyz` if `0 poses` are planned), pre-verifies
100% of look-at candidates with IK, selects 8–16 diverse poses via greedy
submodular `6x4` image-grid plus `3x3` tilt-direction coverage (including safe
30–48 deg tilts), orders them with clearance-checked nearest neighbor in joint
space, and writes `verified_sweep.npz`. If `0 corners` are detected across all
cameras, inspect `discover_overview.png`: when no ChArUco board is visible on
the tabletop, offer to generate and share the exact-scale printable PDF via
`charuco_lib.py generate-board` (Section 1) rather than assuming the user
already has one printed. If any **world** camera reports `intrinsics=no`, offer
to calibrate its lens first with `wave-calibrate` (Step B, ~20–30 s, zero robot
motion) before running `sweep-capture`. Do **not** run `wave-calibrate` for a
`link` (wrist) camera — the arm sweep calibrates wrist `(K, D)` automatically:

```bash
python3 scripts/yam_calibration_runner.py discover \
  --session-dir charuco_session \
  --wrist-cam wrist=rs:// \
  --world-cam top=/dev/video0:intrinsics_top.json
```

### Step B — Setup 1: `wave-calibrate` (~20–30 s, World Cameras Only, Zero Robot Motion)

Only needed when `discover` reports `intrinsics=no` for a **fixed `world`
camera** (e.g., a non-RealSense USB overhead/side camera without factory EEPROM
`(K, D)`). Never use `wave-calibrate` for a `link` (wrist) camera mounted on an
arm — `sweep-capture` calibrates wrist intrinsics automatically. Explicitly ask
the user whether they want to run `wave-calibrate` for that world camera before
`sweep-capture` or skip it.

Before the user moves the board, **explicitly tell them**:
- **Keep the ChArUco board completely flat and rigid — it cannot be folded,
  bent, or curled** (mount a paper printout on a rigid flat backing such as a
  clipboard, hardcover book, or foam board; bending ruins lens calibration).
- Open the **live browser dashboard** served by default
  (`http://127.0.0.1:8765`, configurable via `--dashboard-host` /
  `--dashboard-port` or disabled with `--no-dashboard`) showing a clean,
  zero-jump live camera feed with a sticky 3D wireframe target following a
  minimum-effort continuous perimeter tour (center anchor → one clockwise ring
  with gentle inward tilts → optional interior refinement), a single calm live
  cue with hold-steady bar, and topbar controls to **Skip** (skip an
  unreachable target area), **Capture** (or `Space` to manually capture the
  current sharp frame if a spot is physically tight), **Pause**, or **Finish**
  early. Secondary diagnostics (captured view thumbnails, outlier hints, lens
  metrics, `K` stability, and Guided/Free-wave or display toggles) live inside
  the collapsed **Details & Advanced** drawer below the video.

In guided mode, capture waits until the board matches the blue target's
position, 3D tilt, and approximate distance and is held steady briefly (~0.3 s)
so mid-transit motion never triggers accidental captures or jumps the target.
Capture auto-stops cleanly as early as 10 views (default `--target-views 12`)
once 6x4 grid coverage (`--min-coverage`, default `0.90`), live RMSE
(`--max-rmse-px`, default `1.0`), all 4 tilt directions, multi-depth views, and
`K` stability (`|Δfx|/fx, |Δfy|/fy < 0.5%`, `|Δcx|, |Δcy| < 1.5 px`) converge
within `--max-duration-s` (default `600 s` with live dashboard starting after
first board detection, `120 s` with `--no-dashboard`; `--min-center-shift-px`
default `35 px`) — or click **Finish** early if an extreme edge cell is
physically unreachable (stopping before convergence displays an amber
*Stopped Early (Incomplete)* warning). Verify `fx ≈ fy` within ~2% on
square-pixel webcams; `wave-calibrate` saves `intrinsics_<cam>.json` and a
raw-vs-undistorted verification image `wave_intrinsics_<cam>.png`:

```bash
python3 scripts/yam_calibration_runner.py wave-calibrate \
  --camera top=/dev/video0 --mount world --output-dir charuco_session
```

### Step C — Setup 2: `sweep-capture` (~25–40 s, Hands-Free Sweep)

Executes 4 stages with live line-buffered progress (`flush=True`):
1. **[1/4] World static captures**: Grabs ~5 frames per world camera *before*
   opening the arm bus (avoids USB contention); unresponsive `--world-cam`
   streams fail fast (`--cam-timeout-s`, default `3 s`) and are skipped with a
   warning.
2. **[2/4] Ordered link-camera sweep**: Opens the end-effector so
   fingers/tools give strong 3D silhouette edges in the wrist camera, opens one
   live stream (`30 fps`), moves smoothly, dwells until rolling `0.20 s`
   encoder excursion `<= 0.002 rad` (`0.35–2.0 s`, tolerating static PD droop),
   flushes buffered frames, records midpoint `(q_before + q_after) / 2` (plus
   `q_full`), and writes every sample immediately.
3. **[3/4] Latency wave (~3.5 s, same live stream)**: Runs smooth excitation on
   2 joint-limit-safe joints directly from the settled final sweep pose
   (override with `--wave-joint`) — using native non-blocking back-and-forth
   moves when `arm.start_move_to` is implemented, or a raised-cosine `0.5 Hz`
   sine wave otherwise — timestamps proprio *after* each read, and defers
   common-corner tracking (2×-downsampled on HD frames) until *after* the arm
   parks (no elevated-arm CPU stall). Cross-correlates visual vs. joint speed
   (marks `r < 0.60` inconclusive and non-physical negative lag `< -5 ms` as
   `WARN`). Add `--with-repeatability` to measure bidirectional approach spread.
4. **[4/4] Return to park & offline solve**: Parks smoothly, closes hardware,
   tracks latency frames, runs `charuco_lib.solve_session`, saves board
   overlays/report, and merge-saves into `.robot_calibration.json`.

```bash
python3 scripts/yam_calibration_runner.py sweep-capture \
  --session-dir charuco_session --confirm-motion \
  --wrist-cam wrist=rs:// --world-cam top=/dev/video0:intrinsics_top.json \
  --robot-cal .robot_calibration.json
```

### Trossen WidowX AI (`wxai_v0`) Quickstart

`rs-v4l2://<SN>` reads RealSense factory EEPROM `(K, D)` directly and defaults
to `1280x720` (no `wave-calibrate` needed for RealSense cameras). Get `<SN>`
from `rs-enumerate-devices -s` (not `/dev/v4l/by-id/`, which shows USB ASIC
serials). If `trossen-arm` hits a controller firmware version mismatch,
`trossen_calibration_runner.py` automatically detects the controller's minor
version and re-execs itself via `uv run --with "trossen-arm==<M>.<m>.*"`. Pass
`--board-hint-xyz` (approximate board center in base frame) when the parked
gripper occludes the board:

```bash
uv run scripts/trossen_calibration_runner.py discover \
  --arm-ip 192.0.2.10 --xml-path trossen_wxai/wxai_follower.xml \
  --session-dir session_left --board-hint-xyz 0.41 0.0 0.0 \
  --wrist-cam wrist_left=rs-v4l2://<WRIST_SN> --world-cam overhead=rs-v4l2://<OVERHEAD_SN>
uv run scripts/trossen_calibration_runner.py sweep-capture \
  --arm-ip 192.0.2.10 --xml-path trossen_wxai/wxai_follower.xml \
  --session-dir session_left --confirm-motion --robot-cal .robot_calibration.json \
  --wrist-cam wrist_left=rs-v4l2://<WRIST_SN> --world-cam overhead=rs-v4l2://<OVERHEAD_SN>
# After running both left and right arms sequentially (omit --world-cam on the second arm to avoid duplicate capture):
uv run scripts/trossen_calibration_runner.py bimanual-solve \
  --left-session session_left --right-session session_right --robot-cal .robot_calibration.json
```

Re-run solving offline anytime without hardware:

```bash
uv run scripts/charuco_lib.py solve \
  --session-dir charuco_session --robot-cal .robot_calibration.json
```

## 5. Adapting to Another Robot

Implement the 3 minimal `Protocol` classes in `calibration_runner.py`
(`CameraStream`, `KinematicsBackend`, `ArmBackend`) following
[`scripts/yam_calibration_runner.py`](scripts/yam_calibration_runner.py). If
your robot exposes a native smooth joint move, implement `arm.move_to(q_full,
max_vel_rad_s)` (used by `move_arm_smooth`) and optionally
`arm.start_move_to(q_full, max_vel_rad_s) -> float` (non-blocking move returning
its duration in seconds, used during the `[3/4]` latency wave).

## 6. Plain-English Reporting Guide

Always communicate results in plain everyday English (avoid statistical jargon
such as "VIF") across four sections:

1. **Health checks (with plain-English meanings)**:
   - *Robot model vs. camera motion*: compares arm rotation angles predicted by
     the URDF/MJCF model against rotations seen by the wrist camera (flags
     `WARN` above `1.5 deg`).
   - *Board alignment error*: average corner reprojection error (`before ->
     after` in px) and mount shift from CAD prior (mm, deg).
   - *Tabletop height & tilt*: measured relative to robot base `z = 0` (minus
     board thickness).
   - *Camera-to-encoder lag*: measured by smoothly oscillating 2 joints for
     ~3.5 s and matching visual corner speed against encoder speed (`r >= 0.60`
     required).
   - *Joint zero-offsets*: applied only if held-out sweep views improve and
     sweep poses separate joint offsets from camera mount tilt; otherwise
     skipped with a plain-English explanation.
   - *End-effector wireframe check*: when a MuJoCo XML is available and the
     wrist camera sees the end-effector, aligns the 3D end-effector wireframe
     to static image edges (`WARN` if ChArUco disagrees by `> 5 mm`) and tests
     wireframe-anchored joint offsets (including the last wrist joint).
2. **Fitted parameters (Before -> After)**: Show actual numerical before and
   after values for every fitted parameter—wrist camera `T_ee_cam` position
   (mm) and roll/pitch/yaw (deg), lens intrinsics check, each accepted joint
   zero-offset (deg), tabletop surface height/tilt, and world camera poses.
3. **Uncertainty**: 1-sigma spread (mm, deg) across resampled sweep views.
4. **Visual verification overlays**: Open and inspect the saved
   `overlay_<cam>.png` images showing projected lines over the ChArUco board
   (green solved border, square grid lines, and RGB XYZ axes, plus an orange
   before-border when a prior pose is available).
