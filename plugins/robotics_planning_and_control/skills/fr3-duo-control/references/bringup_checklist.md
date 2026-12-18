# Franka Research 3 Duo Bring-Up Checklist

Use [bringup.py](../scripts/bringup.py) (6 non-interactive JSON subcommands,
zero `input()` prompts) under `R1-R16` ([safety_rules.md](safety_rules.md)).
Every motion subcommand supports `--dry-run` (`R2`).

## 1. Environment & Firmware Pins

* **Python/uv & firmware:** `pylibfranka` Linux wheels require Python `3.9-3.12`
  (`uv run scripts/bringup.py ...` or one `.venv` with `pylibfranka pyrealsense2
  pyserial opencv-python numpy mujoco scipy pillow`). FR3 `>= 5.7.0` pairs with
  `pylibfranka >= 0.14` (else `IncompatibleLibraryVersionException`).
* **Assets & host:** `fr3_model.py` auto-caches `mujoco_menagerie` in
  `$XDG_CACHE_HOME/mujoco_menagerie` (`~/.cache/mujoco_menagerie`). Run live HW
  unsandboxed on the Linux PC (see [hardware_limits.md](hardware_limits.md) §5
  for USB/RS-485, `video`/`dialout`, `fuser -v`).

## 2. Returning Session (1 Turn, ~95% of Runs)

Run `uv run scripts/bringup.py probe --output-dir logs/probe` (~2 s, pure
read-only, zero writes/motion; if a [`robot-repl`](../../robot-repl/SKILL.md)
daemon is running, run `robot_repl.py stop` first so FCI/Modbus/cameras are
free). One JSON payload reports host (`PREEMPT_RT` cap,
USB perms, `/proc` PIDs, FTDI `latency_timer`), arms (FCI, `kIdle`, errors,
tilted `O_ddP_O` tilt/swap, payload, `tau_ext <= 6.5 N`, `fk_err <= 5 mm`),
grippers (`0403:6015` + live Modbus `0x04`), cameras (serials, `R6` freshness,
`contact_sheet_2x2.png`, `fk_projection_overlay_2x2.png`,
`uncalibrated_cameras`), and `ready_for_motion`. Auto-skip bring-up (`R2`) when
`ready_for_motion` is true and the cyan/orange `+` crosshairs in
`fk_projection_overlay_2x2.png` sit centered on the fingertip pinch seam (not
off to one side of the jaws); then `--dry-run` your task, ask `"go"` (`R1`), and
run live. Otherwise fix the flagged item, or on standard FR3 Duo mounts when FK
crosshairs look visibly offset (especially the wrists), dry-run
`calibrate-cameras` and ask `"go"` (or `"skip"` to stay on nominal; head cameras
safely fall back to nominal when needed).

## 3. Cold-Start Cell Setup (`<= 3` Chat Turns)

1. **Turn 1 (`probe` -> 1 bundled prompt):** Run `bringup.py probe --output-dir
   logs/probe`. Inspect JSON + `wrist_preview.png`; ask only what failed or is
   ambiguous: (a) FCI IPs/Desk fixes (state robot-left `+Y`/operator-right and
   robot-right `-Y`/operator-left), (b) confirm `wrist_preview.png` `A=left /
   B=right` (or swap), (c) table size (`1.22 x 0.74 m`) + `"go"` (`R1`, E-stop
   `R16`) for grippers.
2. **Turn 2 (`bind` + `calibrate-grippers --leave-closed` -> cuff touch):**
   Save bindings with `bind` (`--auto` writes unambiguous detections only;
   `--swap-wrists`/`--swap-grippers`; without udev, pulse 1 port via
   `calibrate-grippers --port <path>` after `"go"`). Run `calibrate-grippers
   --leave-closed --dry-run` -> `"go"` -> live (`R9` `gripper_ratios`, closed
   `0.145 m` pinch). Show
   [cuff_touch_explainer.gif](../assets/cuff_touch_explainer.gif) (plus
   [fr3_duo_dimensions_reference.png](../assets/fr3_duo_dimensions_reference.png)
   if custom): human holds left cuff, rests closed fingertips on table front
   edge, releases (`Idle`), replies `"ready"`.
3. **Turn 3 (`calibrate-table` + `calibrate-cameras` + `home`):** Run
   `calibrate-table --arm left` (zero-motion FK projecting closed 2F-85 pad
   tips `17.7 mm` past `pinch_site` to the physical tabletop; `--arm both`
   checks `|z_l - z_r| <= 25 mm`; `--width-m`/`--depth-m` if custom), then
   re-run `probe` and inspect `fk_projection_overlay_2x2.png` inline. On
   standard FR3 Duo mounts, whenever wrist cameras are uncalibrated or any
   crosshair visibly misses the closed fingertip pinch seam, recommend
   `calibrate-cameras`: ask the operator to clear loose props off the table (so
   `table_z_mae` is unskewed), dry-run `calibrate-cameras --dry-run`, and ask
   `"go"` (or `"skip"` to keep nominal extrinsics; `--cameras all|head|wrists`,
   passing wrist/head groups save independently via `saved_cameras`, and head
   cameras safely fall back to nominal when needed). If `calibrate-cameras`
   returns `gate_failed` or `partial_gate_failed`, show
   `calibration_verification_2x2.png` + per-camera metrics (noting
   `saved_cameras` persisted while failed cameras stayed on nominal) and ask
   once whether to retry or proceed as-is (never retry in a loop or block).
   Finish with `home --dry-run` -> `"go"` -> `home`.

```bash
uv run scripts/bringup.py probe --output-dir logs/probe
uv run scripts/bringup.py bind --auto --wrist-left-serial <L> --wrist-right-serial <R>
uv run scripts/bringup.py calibrate-grippers --leave-closed --dry-run  # live after "go"
uv run scripts/bringup.py calibrate-table --arm left
uv run scripts/bringup.py calibrate-cameras --dry-run --output-dir logs/cal
uv run scripts/bringup.py home --dry-run  # live after "go"
```

## 4. Minimal `config/robot_config.json` Schema & Calibration Sign-Off

Presence of `table` confirms geometry (`validate_robot_config_complete` gates on
`arms.{left,right}.{ip,gripper_port}`, `cameras.wrist_{left,right}_serial`, and
`table`). Optional `intrinsics_px`/`width`/`height` on `extrinsics[cam]` and
`zed_conf_path` offline:

```json
{
  "arms": {
    "left":  {"ip": "172.16.0.2", "gripper_port": "/dev/robotiq_gripper_left", "gripper_ratios": [0.012, 0.878]},
    "right": {"ip": "172.16.1.2", "gripper_port": "/dev/robotiq_gripper_right", "gripper_ratios": [0.012, 0.882]}
  },
  "cameras": {
    "wrist_left_serial": "218622274101", "wrist_right_serial": "218622274202",
    "head_serial": "12345678", "zed_conf_path": "",
    "extrinsics": {
      "head_camera_left":   {"pos_m": [0.069, 0.0, 0.230], "quat_wxyz": [0.643, 0.293, -0.293, -0.643], "serial": "12345678"},
      "head_camera_right":  {"pos_m": [0.069, -0.063, 0.230], "quat_wxyz": [0.643, 0.293, -0.293, -0.643], "serial": "12345678"},
      "wrist_camera_left":  {"pos_m": [0.064, 0.0, 0.173], "quat_wxyz": [0.123, 0.696, 0.696, 0.123], "serial": "218622274101"},
      "wrist_camera_right": {"pos_m": [0.064, 0.0, 0.173], "quat_wxyz": [0.123, 0.696, 0.696, 0.123], "serial": "218622274202"}
    }
  },
  "table": {"z_m": 0.002, "x_front_m": 0.334, "width_m": 1.22, "depth_m": 0.74}
}
```

* **Calibration sign-off (`camera_calibration_report.json`):** Held-out
  (`>= 20%` poses) `holdout_edge_rms_px <= 4.5 px`, `|delta_pos_mm| <= 80 mm`,
  `delta_rot_deg <= 15 deg` (wrists also check `holdout_depth_mae_mm <= 12 mm`,
  `holdout_3d_rms_mm <= 8 mm`, `holdout_table_z_mae_mm <= 12 mm`). Always show
  and inspect `calibration_verification_2x2.png` inline before sign-off.
