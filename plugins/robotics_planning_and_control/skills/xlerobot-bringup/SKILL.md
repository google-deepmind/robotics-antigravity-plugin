---
name: xlerobot-bringup
description: >-
  Guides physical XLeRobot (dual SO-101 arms, optional 2-DOF pan/tilt head, and
  optional mobile wheel base) bring-up: Feetech SDK check, dual-bus Left/Right
  and module discovery, 3-step calibration, optional camera discovery and
  wrist-camera matching, and safe dual-arm/head/wheel smoke testing. Use only
  when setting up, calibrating, checking, or bringing up a physical XLeRobot.
  Don't use for single-arm SO-101 only (use so101-bringup) or non-XLeRobot
  tasks.
metadata:
  publisher: google
---

# XLeRobot Hardware Bring-Up

Bring up a physical **XLeRobot** (two 6-DOF SO-101 follower arms, optional
2-DOF pan/tilt head, optional 2-wheel differential or 3-omniwheel base, and
optional USB cameras across two Feetech STS3215 serial controller boards):

1.  **Stage 0 — Environment Check**:
    -   Verify `scservo_sdk` (`feetech-servo-sdk`), `pyserial`, `numpy`, and
        `cv2` (`opencv-python`) are importable in the active Python environment
        (no `torch` required for bring-up; install missing packages with
        `pip install --prefer-binary`). Optionally check `lerobot` and `placo`
        if running teleop, datasets, policies, or IK.

2.  **Stage 1 — Dual-Bus Discovery, Role Identification & Calibration (Torque OFF)**:
    -   **General bus & ID rule** (IDs only need to be unique *per controller
        board*, not globally — do **not** assume which board holds the head vs.
        wheels, or exact auxiliary IDs):
        -   Each SO-101 arm uses `IDs 1–6` on its own controller board.
        -   Any auxiliary motors sharing a board (pan/tilt head, 2-wheel
            differential base, or 3-omniwheel base) must use unique IDs `>= 7`
            on that board (commonly `7–8` for head and `7–9` or `9–10` for
            wheels, depending on XLeRobot version and wiring).
    -   **Fresh motors only**: Brand-new STS3215 servos default to `ID 1` and
        will collide with `shoulder_pan` (`ID 1`). Unplug the arm so **only one
        motor** is connected to the board (with 12V power), assign its ID,
        verify via ping, and label it physically.
    -   **Read-only bus check**: Run [`scripts/calibrate.py`](scripts/calibrate.py)
        `--check` to confirm both USB serial ports enumerate, all servos respond
        at `1,000,000` bps with healthy `~12V` supply and `Torque_Enable = 0`,
        and inspect existing EEPROM bounds/offsets.
    -   **Identify Left vs. Right boards & Head vs. Wheels *before* calibrating**:
        Run [`scripts/calibrate.py`](scripts/calibrate.py) `--discover` (keeps
        `Torque_Enable = 0` on every motor):
        1.  Gently wiggle the **Left arm** (or squeeze the Left gripper) →
            automatically maps `left_arm` and `right_arm` serial ports.
        2.  If auxiliary IDs (`> 6`) exist, gently pan/tilt the **head** by hand
            → automatically maps the head's board and `head_pan` / `head_tilt`
            IDs, and assigns any remaining auxiliary IDs as `wheels` (for
            2-wheel bases, a quick nudge on the **Left wheel** also maps
            `left_wheel` vs. `right_wheel`).
        3.  Saves the discovered topology to `config/xlerobot_config.json`.
        *(Hands-free alternative if the user prefers not to touch the robot:
        gently open/close only Board A's gripper `ID 6` by ~`+250` ticks with
        torque OFF in `finally:` and observe which arm moved.)*
    -   **Calibration reuse or 3-step interactive calibration (arms + head;
        wheels skip position calibration)**:
        -   If all position servos already have valid onboard EEPROM bounds &
            offsets (from `--check`), place the robot in its folded resting
            pose and run `python3 scripts/calibrate.py --sync-eeprom` to export
            EEPROM calibrations into `$HF_LEROBOT_HOME` and save `rest_pose` /
            `rest_ticks` into `config/xlerobot_config.json`.
        -   Otherwise (or if recalibrating), keep torque OFF and run in an
            interactive terminal (reads the discovered port & motor IDs from
            `config/xlerobot_config.json`):
        ```bash
        python3 scripts/calibrate.py --part left_arm
        python3 scripts/calibrate.py --part right_arm
        python3 scripts/calibrate.py --part head   # if equipped
        ```
        1.  Hold the subsystem at the **middle** of every joint's travel → `Enter`
            (sets `Homing_Offset` so `2048` is centered).
        2.  Sweep all joints smoothly through their **full min–max range** →
            `Enter` (writes STS3215 EEPROM bounds + LeRobot JSON cache).
            *   **Head pan**: Only sweep **`±90°`** (never a full 360° across
                `0 / 4095`) to prevent encoder wrap spins and camera cable
                twisting. Watch wrist camera cables on `wrist_roll`.
        3.  Place the subsystem in the desired **folded resting / park pose** →
            `Enter` (saves `rest_pose` & `rest_ticks` to
            `config/xlerobot_config.json`).
    -   **Span heads-up**: Flag any arm joint outside `~70%–130%` of nominal
        SO-101 URDF spans (`220°, 200°, 194°, 190°, 320°, 110°`).

3.  **Stage 2 — Camera Discovery & Wrist Matching (Optional)**:
    -   Skip if running without cameras.
    -   Capture a quick still from each OS camera (~0.8s auto-exposure settle;
        skip built-in laptop webcams; if external frames are black `mean < 1`,
        check lens caps).
    -   Label roles from the stills: `head` (wide view of both arms/workspace)
        and `wrist` cameras (gripper jaws visible; record any `90°` mount
        rotation in `config/xlerobot_config.json`).
    -   **Match `left_wrist` vs. `right_wrist`**: Either compare the wrist views
        against the `head` camera scene, wave a hand in front of the left wrist
        camera, or gently flutter the already-identified `left_arm` gripper
        (`ID 6`, `+250` ticks, torque OFF in `finally:`) and check which wrist
        camera has the higher frame difference. Save indices & rotations to
        `config/xlerobot_config.json`.

4.  **Stage 3 — Safe Smoke Test & Wheel Tools**:
    -   **Coordinated wave smoke test ([`scripts/smoke_test.py`](scripts/smoke_test.py))**:
        Reads all ports, motor IDs, calibrations, and `rest_ticks` dynamically
        from `config/xlerobot_config.json`. Validate offline with `--dry-run`,
        confirm workspace clearance, then run live (`--no-head` if no head; pass
        `--wheels` only with clear floor space to pair a gentle forward/backward
        roll with the dual-arm wave and head look). Unfolds via a cleared
        pre-park pose (`1.00 rad/s` cap, cosine interpolation) and folds smoothly
        back to `rest_pose` with torque OFF in `finally:` + `SIGINT`/`SIGTERM`.
    -   **Wheel verification & teleop** (2-wheel differential base): Use
        [`scripts/test_wheels.py`](scripts/test_wheels.py) for a ~30 cm
        trapezoidal forward/back check with encoder ratio logging, and
        [`scripts/teleop_wheels.py`](scripts/teleop_wheels.py) for dead-man-safe
        Arrow/WASD keyboard driving.

## XLeRobot Hardware & Safety Notes

-   **Safe torque-on & seam guards**: Always pre-sync `Goal_Position =
    Present_Position` and write a hardware speed cap (`Goal_Speed = 650`,
    ~`1.00 rad/s`) *before* `Torque_Enable = 1`. Refuse to energize if any
    position motor's `Present_Position` is near `0 / 4095` or outside EEPROM
    bounds, and keep `head_pan` clamped (e.g., `[1024, 3072]`, `±90°`).
-   **Calibrated limits & safe folding (arms & head)**: Default speed
    `0.50–1.00 rad/s`, hard speed cap **`1.00 rad/s` (`~57°/s`)** (matching
    `so101-bringup`), staying within calibrated joint ranges (`~5°` margin).
    Pass through a cleared pre-park pose (`shoulder_lift ≈ -48°`, `elbow_flex ≈
    +48°`, `wrist_flex ≈ +15°`, `wrist_roll ≈ 0°`) before panning or folding
    into `rest_pose`.
-   **Wheel base**: Wheels run in velocity mode (`Operating_Mode = 1`, register
    `33`); `Goal_Speed` (register `46`) uses bit 15 (`0x8000`) for direction;
    default `1200 ticks/s` (`~1.84 rad/s` / `~18 RPM`), soft cap `2200 ticks/s`
    (`~3.37 rad/s` / `~32 RPM`; STS3215 12V ceiling `~3400 ticks/s` / `~50 RPM`).
    Always zero speed + disable torque in `finally:`. On 2-wheel differential
    builds, outward-facing shafts use `left = -s, right = +s` for forward; if
    the cart curves while encoder travel ratio is ~`1.00`, re-square the IKEA
    RÅSKOG frame flat on the floor or shim the floating wheel/caster.
-   **Controller boards & cabling**: Waveshare Bus Servo Adapter (A) (SKU
    `25514`) requires both 12V servo power and the yellow jumper on **`B`
    (`USB-SERVO`)** (not `A: UART-SERVO`). Zip-tie USB-C cables to the cart
    frame for strain relief so tugs don't shear the SMD USB-C port, and keep
    anti-slip grip tape on the 3D-printed gripper jaws.
