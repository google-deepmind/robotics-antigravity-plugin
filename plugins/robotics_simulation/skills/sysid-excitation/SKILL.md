---
name: sysid-excitation
description: >-
  Generates safe rest-to-rest SysID excitation, records telemetry, and fits
  MuJoCo dynamics with mujoco.sysid (FR3 Duo, Trossen WXAI, YAM / YAM Pro, or
  custom arms). Use only when the user asks for robot system identification
  (SysID), dynamics fitting, or SysID excitation runs. Don't use for robot
  bringup, manipulation, episode recording, calibration, RL, or non-robotics
  tasks.
metadata:
  publisher: google
---

# Multi-Robot SysID Excitation & Telemetry Recording

Generates five orthogonal rest-to-rest C2 excitation stages (`hold`, `pass`,
`step`, `dynamic`, `validation` + `repeat`, plus optional feed-forward-off
`feedback_only`) with a per-tick real-time safety envelope, drop-proof park/teardown,
and `allow_pickle=False` telemetry recording.

Bundled scripts (plain Python stdlib + `numpy`, lazy SDK imports, optional
`mujoco` for simulation):

-   [specs.py](scripts/specs.py) — built-in configs (`fr3_duo`, `trossen_wxai`,
    `yam`, `yam_pro`) plus `spec_from_mjcf` and `spec_from_limits`.
-   [excitation.py](scripts/excitation.py) — C2 quintic blends, S-curve speed
    passes, windowed multi-sines, up-chirp tails, and bimanual mirroring.
-   [drivers.py](scripts/drivers.py) — thin lazy-SDK hardware drivers and
    coupled MuJoCo `SimDriver` with contact/reflex/clearance checks.
-   [safety_recorder.py](scripts/safety_recorder.py) — real-time safety
    envelope, `SIGINT`/`SIGTERM` C2 smooth stop + drop-proof park, and
    `.npz`/`segments.json` I/O.
-   [run_sysid.py](scripts/run_sysid.py) — plain `argparse` CLI (dry-run by
    default).
-   [fit_sysid.py](scripts/fit_sysid.py) — fits `armature`, `frictionloss`,
    `damping`, and optional `(kp, kv)` gains from recorded telemetry via
    `mujoco.sysid` (`pip install "mujoco[sysid]"`).
-   [report_html.py](scripts/report_html.py) — generates a self-contained
    interactive `sysid_report.html` (before/after tracking error bars,
    real-vs-sim trajectory overlays, repeatability floor, and identified
    parameters table; reserve `ux_report.html` for end-to-end session UX
    reports).

## Operator Workflow (Follow In Order)

Always run Steps 1–5 in sequence before moving physical hardware. Never skip
directly to `--execute`. After telemetry is recorded and verified, run Step 6 to
identify model parameters with `mujoco.sysid`.

### Step 1: Preflight Env Check, Zero-Motion Probe & Camera Check

1.  **Preflight environment check** (before moving hardware or starting Step 6):
    verify the robot host Python has the target SDK (e.g. `trossen_arm`,
    `pylibfranka`, `i2rt`). Locally, prefer `uv run` (both `fit_sysid.py` and
    `report_html.py` include PEP-723 inline dependencies for cached `< 50 ms`
    startup), or verify `mujoco.sysid.optimize` in your local Python:

```bash
# On robot host (example: Trossen WXAI):
python3 -c "import numpy, trossen_arm; print('robot sdk ok')"
# Locally (for Step 6 fitting; skip if using `uv run`):
python3 -c "import mujoco, mujoco.sysid; assert hasattr(mujoco.sysid, 'optimize'); print('mujoco[sysid] ok')"
```

*(If `uv` is unavailable and `mujoco.sysid.optimize` is missing locally while
`python3 -m venv` is unavailable, install the extras into a scratch directory:
`pip install --target=/tmp/sysid_pydeps absl-py colorama jinja2 matplotlib
plotly pyyaml scipy tabulate typing_extensions` and run Step 6 with
`PYTHONPATH=/tmp/sysid_pydeps`.)*

2.  **One-shot zero-motion preflight** (camera snapshots + competing-process
    check + live controller probe + stage plan in a single command):

```bash
python3 scripts/run_sysid.py \
  --robot={robot} --arm={arm} --speed_scale=1.0 \
  --snapshot_cameras=/tmp/sysid_preflight_cams
```

*(Pass `--acc_cap=3.0` if you want a conservative flat acceleration cap instead
of the robot's per-joint `ddq_max`. Inspect the saved overhead and wrist camera
JPEGs to confirm the tabletop is clear, cables have slack, the E-stop is within
reach, and no humans or tools are inside the arm sweep volume.)*

3.  Verify the printed probe metadata against the physical rig:
    -   **`fr3_duo`**: confirm live firmware dynamics model (`fr3` v1 vs
        `fr3v2`), configured payload (`m_ee`, `m_load`, `F_x_Cee`, `I_ee`), and
        base mount tilt (`O_ddP_O`) directly from the robot rather than trusting
        static launch files.
    -   **`trossen_wxai`**: pass `--left_ip` / `--right_ip` if the arms are not
        at the default `192.168.1.2` / `192.168.1.3` (check `ip neigh` on the
        host if the first probe times out), confirm the opposite arm is folded
        before single-arm execution (`--arm=left` or `--arm=right`; `--arm=all`
        is rejected), and decide `--effort_mode=motor|external` plus
        `--auto_fold`.
    -   **`yam` / `yam_pro`**: confirm `use_gravity_comp`, `gravity_comp_factor`,
        `kp`, and `kd` match the live CAN channels (`--left_channel`,
        `--right_channel`).

### Step 2: Visual Excitation Preview & Offline MuJoCo Verification

Inspect the dry-run summary printed by Step 1:

-   Verify every stage (`hold`, `pass`, `step`, `dynamic`, `validation`,
    `repeat`, and `feedback_only` when feed-forward is supported) is listed.
-   Verify peak range `%`, velocity `%`, acceleration `%`, and minimum joint
    limit margin (`>= 0.12 rad`) look conservative for the physical cell.
-   **Render and show a visual excitation preview before moving hardware**
    whenever a MuJoCo model is available (locally or on the host). Pass
    `--preview_image` during dry-run (zero hardware motion; add `--skip_probe`
    when running offline on a workstation) to generate a studio-lit contact
    sheet of the folded/park, home, distinct `hold`, and extreme-excursion /
    peak-dynamic poses:

```bash
python3 scripts/run_sysid.py \
  --robot={robot} --arm={arm} --speed_scale=1.0 --skip_probe \
  --preview_image=/tmp/sysid_preview.png
```

*(Alternatively, play back the planned trajectory in an interactive MuJoCo
Studio viewer if the operator prefers a live 3D demo.)*

-   Optionally run full closed-loop offline MuJoCo verification to check
    clearances (`>= 0.15 m` arm-to-arm, forearm-to-scene, self) and zero
    contacts:

```bash
python3 scripts/run_sysid.py \
  --robot={robot} --arm={arm} --use_sim --execute --output_dir=/tmp/sysid_sim
```

### Step 3: Explicit Operator Confirmation

Before running live hardware motion, present the operator with:

-   The rendered Step 2 extreme-pose preview image (or live MuJoCo Studio demo)
    so the operator can visually inspect the planned sweep envelope ahead of
    time, alongside the Step 1 workspace camera snapshots.
-   Target robot, active arm(s), and folded arm(s).
-   Probed controller metadata (firmware model / payload / gains / mount).
-   Total duration, peak `%` limits, `--speed_scale`, and `--acc_cap`.
-   Output directory for telemetry.

Wait for explicit user confirmation before passing `--execute` on hardware.

### Step 4: Live Recording with Real-Time Safety Envelope

Run live recording only after confirmation:

```bash
python3 scripts/run_sysid.py \
  --robot={robot} --arm={arm} --speed_scale=1.0 \
  --output_dir={output_dir} --execute
```

Add `--auto_fold` on `trossen_wxai` so the arm folds cleanly before switching to
idle.

Every control tick during both homing and playback enforces:

1.  Command and measured `q` inside the trajectory box and hardware limits.
2.  30 ms lookahead (`q + 0.03 * dq`) inside the trajectory box.
3.  Measured speed `<= 1.1 * dq_max`.
4.  Tracking error `<= 0.25 rad` (stiff servo) or `<= 0.30 rad` (compliant
    impedance; widened in sim).
5.  Velocity divergence `|dq_meas - dq_cmd|` within bounds.
6.  Torque cap `<= 0.85 * tau_max` (debounced over 2 consecutive ticks).
7.  Ringing guard: 6 reversals `>= 0.015 rad` within any `0.40 s` window.

### Step 5: Drop-Proof Park, Teardown & Output Verification

On normal completion or `Ctrl-C`/`SIGTERM`, the runner executes a C2 smooth
deceleration to rest (`dq = 0, ddq = 0`) and blends smoothly to `park_q` (or
`folded_q` with `--auto_fold`) at `<= 0.30 rad/s` with safety guards active
before calling `driver.idle()` and `driver.close()`. On a safety or hardware
fault abort (or mid-park safety trip), the runner smoothly decelerates and holds
the stopped pose under torque until the operator secures the arm and confirms
release (Enter on TTY, or `SIGINT`/`SIGTERM` when non-interactive) rather than
driving blind or dropping torque mid-air.

Verify the saved artifacts in `{output_dir}`:

-   `<arm>_telemetry.npz` (loadable with `np.load(..., allow_pickle=False)`):
    `t`, `q_cmd`, `q_meas`, `dq_meas`, `tau_j`, `t_obs_ns`, `t_cmd_ns`,
    `metadata_json`, `aborted`, plus optional `tau_j_d`, `q_ref`, `dq_ref`,
    `seam_indices`, and `ft_wrench`.
-   `segments.json`: labeled stage windows with `arm`, `kind`, `t0`, `t1`,
    `idx0`, `idx1`, `pose`, `speed`, `direction`, `after_dwell`, `cycle`, and
    `feedforward`.

### Step 6: Fit Dynamics & Actuator Parameters with `mujoco.sysid`

Once the recorded `<arm>_telemetry.npz` and `segments.json` are verified, run
`fit_sysid.py` (uses PEP-723 `uv run` for cached zero-setup execution, or
`python3` with `pip install "mujoco[sysid]"`):

```bash
uv run scripts/fit_sysid.py \
  --robot={robot} --arm={arm} --input_dir={output_dir} \
  --optimizer=scipy_parallel_fd --max_iters=20
```

*(On bimanual arms, run `left` and `right` fits in parallel—or launch the `left`
fit locally in the background while `right` records on hardware—to cut wall time
in half. Pass `--mujoco_default_report` if you also want the extra
`mujoco.sysid.default_report` plots in addition to `sysid_report.html`.)*

Add `--mjcf=/path/to/model.xml` for custom arms, single-arm XMLs, or when running
outside a repo checkout (built-in robots otherwise auto-resolve their Menagerie
XML via `MUJOCO_MENAGERIE_DIR`, `BUILD_WORKSPACE_DIRECTORY`, or parent repo
directories). Gravity compensation is auto-detected from `metadata_json` (pass
`--gravcomp` only for legacy logs without probe metadata): when active,
`fit_sysid.py` automatically fits per-body `gravcomp` on gravity-loaded links to
capture imperfect firmware compensation; when inactive, it automatically fits
gravity-loaded link masses (scaling nominal inertia proportionally). Actuator
`(kp, kv)` gains are frozen by default on arms with exact SI firmware gains
(`yam`, `yam_pro`, `fr3_duo`) and fitted on `trossen_wxai`/custom arms (override
with `--fit_gains`, `--no_gains`, `--no_gravcomp`, `--exclude_feedforward`, or
`--freeze_kp=joint1`). Contacts are disabled during free-space rollouts for
speed and restored in the exported XML. When finite `tau_j` torque telemetry is
recorded (except link-side torque sensors like FR3 `tau_J`), `fit_sysid.py`
automatically adds `mjSENS_ACTUATORFRC` torque residuals (adding live
`qfrc_gravcomp` when `gravcomp` is active and `effort_mode != external`) so
`kp`, `armature`, `damping`, and `frictionloss` are all uniquely anchored in
Newton-meters; under `gravcomp` without torque telemetry, `kp` is auto-frozen to
prevent scale symmetry.

`fit_sysid.py` automatically:

1.  Splits moving `pass`, `step`, `dynamic`, and `feedback_only` windows into
    training `ModelSequences` (prepending `0.5 s` approach pre-roll on `pass`),
    keeping `validation` and `repeat` strictly held out and `hold` diagnostic-only
    for static gravity-sag and position-hysteresis reporting.
2.  Attaches `mjSENS_JOINTPOS` sensors (`<joint>_pos`), maps full-model
    controls (`model.nu`) with non-active/folded arms held at their safe pose,
    and optimizes `armature`, `frictionloss`, `damping`, and position-actuator
    `(kp, kv)` via `mujoco.sysid.optimize`.
3.  Reports nominal vs. identified tracking RMSE (mrad/joint) on both train and
    held-out `validation`/`repeat`, the single-run hardware repeatability floor
    (`RMS(q_meas[validation] - q_meas[repeat]) / sqrt(2)`), 95% confidence half-widths,
    strong parameter correlations (`|r| >= 0.8`), and poorly identified flags.
4.  Writes `identified_params.json`, `identified_{robot}_{arm}.xml`, and
    `sysid_report.html` into `{output_dir}/sysid_fit_{arm}` (or `--output_dir`).
    When the live driver reports firmware friction compensation tables
    (`friction_coulomb` / `friction_viscous` in `probe` metadata — supported
    across Trossen WXAI and any built-in or custom driver that populates those
    keys), the exported MJCF keeps **effective (post-comp)** friction for
    sim-to-real parity while `identified_params.json`, CLI output, and
    `sysid_report.html` also report **estimated physical friction**
    (`effective + firmware_comp`) and flag cross-arm compensation asymmetry. If
    any parameters are flagged as `at bound`, `interval contains nominal`, or
    `wide interval`, re-run with `--freeze_params=<names>`.

To combine bimanual (or single-arm) fits into a single interactive HTML report
with Real-vs-Sim trajectory overlays and a Step 1 workspace camera photo:

```bash
uv run scripts/report_html.py \
  --fit_dirs=left={left_fit_dir},right={right_fit_dir} \
  --telemetry_dirs=left={left_tel_dir},right={right_tel_dir} \
  --mjcf=/path/to/model.xml \
  --camera_image=overview.jpg --camera_caption="Step 1 preflight view" \
  --title="SysID Report: {host}" \
  --output={report_dir}/sysid_report.html
```

## Excitation Stages Reference

Stage        | Design Purpose                      | Key Invariants
:----------- | :---------------------------------- | :-------------
`hold`       | Static gravity sag & hysteresis     | 2 static poses (`home_q` + loaded pose) approached from `+`/`-` (`±0.03 rad`, `<= 0.35 rad/s`, `<= 1.0 rad/s^2`); `1.0 s` hold, settle `abs(dq) <= 0.015 rad/s` and `ptp(q) <= 0.0015 rad` (200 ms); diagnostic-only (excluded from default training)
`pass`       | Coulomb, viscous, & load friction   | Synchronized uniform-span C2 S-curves (`>= 0.35 s`) at `0.03/0.15/0.55 rad/s` (slow pass with `<= 0.02 rad` breakaway after `0.60 s` dwell) + gravity-loaded pose 1 med speed
`step`       | Dead time, rise time, overshoot     | Simultaneous `0.03 rad` quintic step away from nearer limit, `0.6 s` hold, up to 3 cycles (auto-skips cycle 3 at rest seam if cycles 1–2 agree within `2 mrad`)
`dynamic`    | Coupled inertia, Coriolis, delay    | `~6 s` C2 flat-top windowed odd-harmonic multi-sine (velocity-balanced weights, min vel-corr phases) + `~1.5 s` up-chirp tail (to `2.2 Hz`), 1 cycle
`validation` | Held-out generalization             | `~2.5 s` distinct-frequency C2 flat-top windowed multi-sine (disjoint from `dynamic`)
`repeat`     | Single-run repeatability floor      | Bit-identical back-to-back copy of `validation` (scaled by `1 / sqrt(2)`)
`feedback_only` | Separate `kv` vs vel feed-forward | Optional `~4 s` gentle multi-sine with feed-forward disabled (auto on `trossen_wxai`)

## Recipe: Running SysID on an Arbitrary New Robot

To run the exact same 5 stages on a new arm:

1.  **Build a `RobotSpec`** from an MJCF file or raw joint limits (defaults to
    conservative `<= 0.50 rad/s` speed cap for uncalibrated arms):

```python
from specs import spec_from_limits, spec_from_mjcf

# Option A: directly from MJCF XML (works with or without mujoco installed)
spec = spec_from_mjcf("/path/to/my_arm.xml", name="my_arm", cmd_hz=100.0)

# Option B: from raw joint limits
spec = spec_from_limits(
    "my_arm",
    q_min=[-2.8, -1.5, -2.5, -2.0, -2.0, -3.0],
    q_max=[2.8, 1.5, 2.5, 2.0, 2.0, 3.0],
    home_q=[0.0, 0.3, -1.0, 0.0, 0.5, 0.0],
    park_q=[0.0, 0.1, -0.4, 0.0, 0.2, 0.0],
    dq_max=0.50,
    ddq_max=2.0,
    tau_max=[40, 40, 25, 12, 12, 8],
    kp=[100, 100, 80, 40, 30, 20],
)
```

2.  **Verify offline in MuJoCo first** using the CLI or `SimDriver`:

```bash
python3 scripts/run_sysid.py \
  --robot=my_arm --arm=arm --mjcf=/path/to/my_arm.xml \
  --use_sim --execute --output_dir=/tmp/my_arm_sim
```

3.  **Implement a thin `RobotDriver` subclass** (~40 lines) with `probe()`,
    `activate()`, `read_states()`, `send_commands()`, `idle()`, and `close()`,
    then pass it to `execute_plan(spec, driver, plan, output_dir=...)` from
    [safety_recorder.py](scripts/safety_recorder.py). Keep SDK imports lazy
    inside methods and never disable torque before `execute_plan`'s smooth park
    completes.

### Excitation Richness & Unseen-Robot Checklist

Safety checks (joint/vel/acc ceilings, clearances, rest seams) alone do **not**
catch under-excited joints—a 1 mm jitter passes every safety gate while yielding
unidentifiable dynamics. Before running live on any unseen robot, verify:

1.  **Check per-stage, per-joint motion—not just global peak `%`:** Inspect
    `min_joint_ptp` and `min_joint_dq` printed per stage in the dry-run summary.
    High-amplitude `pass` sweeps or base joints can mask near-zero wrist motion
    in `dynamic`, `validation`, or `feedback_only`. Target `>= 0.06–0.15 rad` PTP and
    `>= 0.15 rad/s` on every joint in every multi-sine stage.
2.  **Keep multi-sine base harmonics inside the acceleration bandwidth:** Under
    `ddq_cap`, a sinusoid at frequency `f` cannot exceed
    `A <= ddq_cap / (2*pi*f)^2`. Pair a low base band (`0.15–0.85 Hz`) with a
    unique higher harmonic weighted `~1/h^2`, and scale each joint **up or
    down** to its limit envelope (never clamp the scale factor to `<= 1.0`).
3.  **Verify folded/cradle encoder offsets from the live probe:** Real arms
    resting on mechanical stops routinely read `0.005–0.02 rad` past nominal
    `q_min = 0`. Check `q_init` before homing and allow a bounded homing
    cradle-liftoff margin while keeping strict hardware limits during playback.
4.  **Audit `segments.json` after adaptive skips:** Confirm skipped cycles do
    not appear in `segments.json` and every recorded window's duration matches
    its planned stage before running `fit_sysid.py`.
