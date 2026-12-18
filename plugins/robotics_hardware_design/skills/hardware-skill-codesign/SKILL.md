---
name: hardware-skill-codesign
description: >-
  Co-designs 3D-printable robot tools, jigs, fixtures, and articulated desktop
  robots with manipulation skills, dual-source electrical/BOM checks, modular
  swappable parts, fail-early photo/coupon/multimeter gates, and IKEA-simple
  hobbyist build packs. Use when building or iterating custom robot hardware
  with skills or sim. Don't use for fixed-hardware control (sim2real-iteration,
  pick-and-place), standalone CAD, or GPU RL (mujoco-playground-rl).
metadata:
  publisher: google
---

# Hardware & Manipulation Skill Co-Design

Supports **two tracks** inside one verified loop:

-   **Zero-electronics fast path** *(passive toys, tools, jigs — skip
    `parts_manifest.json`, `Ngspice`, ERC, and sticker/multimeter checks; still
    run `n_solids == 1`, `≥ 2.0 mm` hole-wall ligaments, `0.0 mm³` ROM sweep,
    `≤ 3.5%` overhang, and `check_print_and_export.py`)*
-   **Dual-frame articulated-lever note:** Export two STLs per moving part
    (`part_print.stl` flat at `z = 0` for printability checks;
    `part_asm_frame.stl` pivot-centered for separate `coacd` + MuJoCo hinge
    assembly).
-   **Articulated Robot Hardware & IKEA-Simple Hobbyist Build Packs** (§6):
    takes COTS actuators, electronics, and power supplies from a verified
    `parts_manifest.json` to a reproducible, easy-to-assemble, easy-to-repair
    desktop or walking robot.

Pairs [`codesign_report.py`](scripts/codesign_report.py) (Common Random Numbers
(CRN) scoring, failure autopsy routing, and MuJoCo contact-wrench/slip auditing)
with
[`references/runtime_skill_deployment.md`](references/runtime_skill_deployment.md)
(runtime skill packaging and fail-closed Vision-Language Model (VLM)
verification).

## Core Principles

Seven rules govern both tracks:

1.  **Hardware last, COTS & alternatives first:** Start with what bare arms or
    in-hand/common off-the-shelf parts can do. Favor **de facto standard
    footprints** with `≥ 2–3` drop-in alternatives (e.g., `SG90 / MG90S / SG92R`
    9 g servos, `M3×12` screws, `5 V / 3 A` USB-C power) over single-vendor
    parts.
2.  **Smallest testable slice first:** Ship a working **Phase 1 tethered slice**
    today; defer camera, audio, or battery packs until core mechanics and
    control work.
3.  **Fail early at the cheapest layer:** Catch bugs strictly in cost order:
    `specs/parts_manifest & electrical math → Ngspice/ERC (when powered) →`
    `B-Rep/FEA/wall/driver/insertion/ROM sweeps → MuJoCo sim → test_coupon +`
    `calipers + multimeter + photo checks → full print → assembly → in-air`
    `power + thermal check`.
4.  **Modular, easy-to-replace design:** Keep brackets, keeper clips, snap
    trays, and horn interfaces as small (`1–15 g`), independently reprintable
    parts — if a clone varies or a clip cracks after assembly, the builder swaps
    one 15-minute piece instead of reprinting the whole body.
5.  **Realistic physics, co-designed `(CAD, skill)`:** Use real infill mass,
    stiff contact, unanchored `<freejoint>` bases, actual gripper asymmetry,
    conservative low-voltage stall caps, and decomposed hulls with per-cavity
    probes (`coacd` preferred; `floor.priority="1"` on low-friction sweeps —
    remember `priority="1"` also overrides `condim`, `solref`, and `solimp` on
    floor-part contacts!).
6.  **IKEA-simple, print- & assembly-first, printer-agnostic CAD:** Flat bed
    pose (`z = 0`), `≤ 3.5%` overhangs (`supports OFF`; note
    `check_print_and_export.py` defaults to `≤ 5%` / `≥ 25 mm²` — aim for the
    stricter `≤ 3.5%` / `≥ 50 mm²` target!), light-gray main shells (holes pop!)
    with high-contrast orange clips/knobs, `≤ 1–2` screw sizes to buy (`M3×12`
    preferred), `0` glue/heat-set inserts/solder where possible, `≥ 2.0 mm`
    hole-wall ligaments, `Ø8×55 mm` screwdriver access, gravity-safe snap
    catches, and linear insertion paths. Keep slicing docs **printer-agnostic**
    (specify bed size, nozzle, layers, walls, infill — never lock instructions
    to one printer brand!).
7.  **Guide the builder + honest status:** Pair objective checks (calipers, test
    coupon, multimeter, `--dry-run`) with visual photo checks (sticker voltage,
    `#1..#N` post-print overlay). Clearly separate **sim-verified** vs.
    **physically verified**, and label any pure-Python ERC check honestly.

### Tool Routing (Optional-First, Both Tracks)

-   When designing from scratch without an installed CAD plugin (and no supplied
    `.stl`/`.step`), surface a one-click **CAD and Simulation** (or matching
    CAD/FEA plugin) install card if available, or fall back cleanly when the
    user declines (e.g., `"continue with build123d"`, `SolidCraft`, or
    `FreeCAD`).
-   When installed, delegate parametric CAD, COTS lookups, B-Rep/DFM checks,
    `Ngspice`, `KiCad`, `CalculiX`, and offline 3D/sim viewers to the plugin
    first.
-   Open-source local fallback stack: `build123d` / `CadQuery` / `FreeCAD`,
    `trimesh` + `manifold3d`, `coacd`, `Gmsh` + `CalculiX`, `Ngspice`, `SKiDL` /
    `KiCad`, `MuJoCo`, and `Blender`.

## 1. Escalate Hardware Only When Needed

Never jump straight to custom CAD when a software or setup change solves the
task:

1.  **Bare Arm & Existing Tools First:** Benchmark the unmodified arm and
    existing tabletop tools on stratified held-out seeds. Order existing tools
    **refusal-first** (tools that decline cleanly via Inverse Kinematics (IK) or
    clearance checks run before tools whose failed stroke disturbs the scene).
2.  **Simple Jig or Gripper Adapter:** Escalate to a simple Fused Deposition
    Modeling (FDM) 3D-printed fixture, funnel, or jaw pad only after diagnosing
    a repeatable physical impossibility with the bare arm and existing tools.
3.  **Custom Printable Tool or Fixture Kit:** Design custom multi-part hardware
    or a specialist toolkit plus routing skill only when a simple jig or adapter
    cannot satisfy reach, grasp-span, or contact-angle requirements.

## 2. Coupled `(Geometry, Skill)` CRN Co-Evolution

Never evaluate a new geometry with a stale controller—superior hardware often
scores `0%` until grasp height, approach yaw, or retry logic adapts.

-   **Maintain `2–4` distinct niches (`A/B/C`):** Explore mechanically distinct
    topologies (e.g., beveled scoop vs. hooked rake vs. compliant cradle)
    instead of tuning one dimension in isolation.
-   **Successive halving with paired CRN:** Screen broadly on `3–4` shared
    seeds, iterate coupled `(geometry, skill)` mutations on `6–12` seeds, and
    certify finalists on `12+` strictly held-out seeds.
-   **Hard acceptance gates (`codesign_report.py compare` + `autopsy`):**
    Require matching seed sets, paired McNemar statistical significance
    (`p < 0.05`), **`0` safety vetoes**, and **`0` blind drops**. Pass optional
    `--max-base-slip-mm` / `--max-wrench-n` on `compare` (when omitted,
    `compare` skips slip/wrench gating) **and always run `autopsy` too** so a
    candidate cannot print `ADOPT` while still failing slip/wrench
    (`hardware_gap`)! Re-rank earlier hardware elites after any major skill
    breakthrough.

## 3. Sim-Realism Checks Before Printing

Before slicing STL files, test four failure modes that commonly pass idealized
simulations and fail on physical hardware:

-   **Unwelded baseplates and fixtures (`<freejoint>`):** Model unanchored bases
    as free bodies across realistic tabletop friction (`mu = 0.15..0.80`) and
    enforce `base_slip_mm <= 3.0 mm` (driving underside rubber-foot pockets in
    CAD or vertical low-shear grasps in skill).
-   **Hard-PLA bounce × real infill mass:** Sweep realistic printed infill
    masses with stiff contact `solref` (not over-damped putty) to catch rebound
    and lever kickback.
-   **Target gripper asymmetry:** Simulate the actual deployed gripper (for
    example, a single-hinged moving jaw vs. symmetric parallel jaws) so
    asymmetric push-off is exposed in sim. *(For SO-101, check
    `mujoco_menagerie/robotstudio_so101/so101.xml` — note its
    `collision_gripper` and `collision_gripper_mesh` defaults also set
    `priority="1"`, interacting with `floor.priority="1"`.)*
-   **Rolling `10 ms` peak contact wrench:** Measure peak instantaneous and
    `10 ms` rolling contact force, body-CoM lever-arm torque (`r x F`), and base
    slip via `step_and_record_contact_wrenches` in
    [`scripts/codesign_report.py`](scripts/codesign_report.py) (which sums
    per-partner `mj_contactForce` rather than `data.cfrc_ext`, avoiding
    Newton's-third-law cancellation). **Gotcha:** pass *only* the unwelded
    baseplate body via `slip_body_names` (passing articulated child bodies like
    a flag in `target_body_names` without narrowing `slip_body_names` mixes
    hinge motion into base slip), and avoid chunking calls (chunking resets
    `init_xy` and breaks the `10 ms` window).

## 4. Typed Handoff Contract (`ManipulationAssetBundle <-> EmbodiedEvalReport`)

-   **Forward (`CAD -> Robotics`):** Consume `bundle.json`
    (`ManipulationAssetBundle`) and MuJoCo XML (MJCF) exported by
    `printable-cad-to-mujoco` (or any compatible CAD backend) providing
    decomposed convex collision hulls, `grasp_sites`, `functional_tip_sites`,
    and `clearance_roles`.
-   **Reverse (`Robotics -> CAD`):** Emit `EmbodiedEvalReport` JSON linking back
    to the CAD bundle via `bundle_id` (`ManipulationAssetBundle.asset_name` or
    `<asset_name>@<rev>`):
    -   **Top-level fields:** `schema_version` (`"1.0"`), `report_id`,
        `bundle_id`, `robot`, `candidate_id`, non-empty `episodes`, optional
        `suggested_route`.
    -   **Per-episode fields:** `seed`, `success`, `safety_vetoes`,
        `blind_drops`, `peak_wrench_n`, `base_slip_mm`, `camera_occluded`,
        `ik_unreachable`, `failure_note`.
    -   Route every failure via `codesign_report.py autopsy` into one of four
        actionable buckets:
    -   `hardware_gap`: excessive contact wrench, baseplate slip, or geometric
        interference → mutate CAD geometry or print process.
    -   `workspace_limit`: IK unreachable or joint-limit clip → relocate fixture
        or redesign reach envelope.
    -   `camera_gap`: occlusion or blind drop → add wrist scan pose, multi-scale
        crop, or fail-closed visual verification gate.
    -   `skill_gap`: feasible reach, clean view, safe loads → refine controller
        waypoints, closure force, or retry logic.

Run with `uv run` (or directly with your project Python venv when `numpy`,
`mujoco`, `trimesh`, and `coacd` are already installed). For
`check_print_and_export.py`, repeat `--verify-cavity-probe-mm` for multi-bin
parts and use `=` syntax for negative probe coords
(`--verify-cavity-probe-mm=-60,0,54,10`); `verify_mjcf_cavity_clearance` can
also be imported directly in Python:

```bash
uv run scripts/codesign_report.py validate --report candidate_report.json
uv run scripts/codesign_report.py compare \
  --baseline baseline_report.json --candidate candidate_report.json \
  --max-wrench-n 15 --max-base-slip-mm 3
uv run scripts/codesign_report.py autopsy \
  --report candidate_report.json --max-wrench-n 15 --max-base-slip-mm 3
```

## 5. Real-Robot Loop & Runtime Skill Deployment

Print converged parts (supports OFF, printer-agnostic settings), execute staged
physical trials, and log measured slip, jaw clearance, and grasp misses back
into `EmbodiedEvalReport` to drive targeted CAD or skill updates. Once
real-world behavior converges, package a lean, color-agnostic
`<task>_usage/SKILL.md` runtime policy paired with a fail-closed VLM visual
safety gate following
[`references/runtime_skill_deployment.md`](references/runtime_skill_deployment.md).

## 6. Articulated Robot Hardware & Hobbyist Build Packs (Upgraded Workflow)

Use this track when building a multi-part articulated desktop or walking robot
around real Commercial Off-The-Shelf (COTS) actuators, controllers, and power
supplies. *(Skip electrical/`Ngspice`/ERC gates on zero-electronics passive toys
and tools — use §§1–5 instead.)*

### 6.1 Gate 0 — Parts Compatibility, Electrical & Alternatives (`parts_manifest.json`)

Before drawing any CAD, generate a lightweight `parts_manifest.json` (live
real-time price scraping is **not** required — record rough maker ranges and
note to verify availability on purchase day):

-   **Electrical contract:** min/max input voltage per actuator variant (flag
    lookalike variants like `5 V XL330` vs `12 V XC330`!), logic voltage
    (`3.3 V` vs `5 V`), idle + **simultaneous stall current × active motors**
    vs. controller board bus limit (e.g., `OpenRB-150` `3.0 A` max), and
    **anti-backfeed isolation** (e.g., `1N5819` Schottky diode or explicit
    "unplug laptop USB-C before external brick" rule).
-   **Drop-in alternatives (`≥ 2` where possible):** list compatible swap-ins
    sharing envelope/mounting/protocol (e.g., `MG90S ↔ SG92R ↔ MG90D`,
    `XIAO ESP32-S3 ↔ XIAO ESP32-C3 ↔ DevKitC / Pi Zero 2 W`,
    `XC330 ↔ XL330 (5 V hub!) ↔ U2D2 + Power Hub`) and note
    torque/current/voltage trade-offs.
-   **Modular repair map:** identify which small printed part (`< 15 g`) adapts
    each actuator, PCB, or joint so a clone mismatch or break takes one fast
    reprint instead of scrapping the main shell.
-   **Fastener simplicity (`have vs buy`):** target **`1` structural screw size
    (`M3×12` SHCS)** + drop-in cradles with keeper clips (eliminate `M2` ear and
    case-back screws); use keyed horn recess pockets so bundled center horn
    screws work without buying extra `M2` packs. Always separate screw lengths
    if `> 1` size is used (e.g., `M2×6` horn vs. `M2×8` case-back screws).

### 6.2 Pre-Print Digital Verification Loop

1.  **Electrical & power simulation (`Ngspice` + `KiCad`/`SKiDL` or typed
    ERC):**
    -   Run transient `Ngspice` stall-spike sims (`N` motors stalling together
        for `12–20 ms`) comparing **both** a short thick power cable
        (`≤ 0.25 Ω`) and a skinny phone cord (`~0.60 Ω`) — cable resistance
        dominates bulk cap size over a `15 ms` stall! Also simulate controller
        bus-limit overloads (e.g., `6× XL330` `9.0 A` stall > `OpenRB-150`
        `3.0 A` trace) and size an external power hub bypass when needed.
    -   Generate a clean wiring netlist / pin map (`KiCad`/`SKiDL` ERC or strict
        typed Python pin-table validation — label accurately!) covering power,
        GND, **logic-domain pull-ups** (tie `PCA9685 VCC → 3V3`, *not* `5 V`, on
        `3.3 V` MCUs so onboard `10 kΩ` I2C pull-ups don't over-voltage
        `SDA/SCL`), I2C rise time, and actuator channels.
2.  **Solids & parametric clearances:** Single valid solid per part
    (`len(solids()) == 1`, `.is_valid`); named constants for every actuator,
    PCB, hole, and clearance; `0.0 mm³` pairwise overlaps; mate graph union-find
    proving `1` connected robot component (+ standalone props).
3.  **Assembly, fastener & snap gates (all automated!):**
    -   **Hole-wall ligament check (`≥ 2.0 mm`):** sample 8 radial points at
        `r = hole_r + 1.95 mm` around every structural hole.
    -   **Screwdriver clearance (`Ø8 × 55 mm`):** sweep straight out along every
        screw's entry normal against parts present *at that assembly step*.
    -   **Linear insertion sweeps + cable/plug keep-outs:** catch trapped
        screws, blind dovetails, and blocked JST/USB connectors.
    -   **Gravity-safe snap catches:** upward-inserted snap parts (jaws, lids)
        include a mechanical catch tooth (allow `≤ 6 mm³` flex-snap overlap on
        the tooth only during insertion).
    -   **Full ROM B-Rep sweep:** `0.0 mm³` interference at every joint limit
        corner (exclude horns rotating *with* the child body).
4.  **Structural FEA (`Gmsh` + `CalculiX C3D10`):** Target `SF >= 1.5–2×`
    (ideally `≥ 3×` for PLA ankles/yokes), checking equilibrium (`< 0.1%` force
    error) and separating sharp-corner singularities from nominal load-path
    stress.
5.  **Printability in print orientation (NOT assembly orientation!):**
    -   Watertight STLs (`wt=True`), bed area `≥ 50 mm²`, `> 45°` overhang
        `≤ 3.5%`, `supports OFF` (plus
        [`printable-cad-to-mujoco`](../printable-cad-to-mujoco/SKILL.md)).
    -   Never raise text on a bed-contact face — **engrave `0.6 mm` deep**.
        Split two-sided decks into two flat-printing plates rather than midair
        bridges.
    -   When a CAD/FEA plugin is installed (such as `CAD and Simulation`), run
        its native STEP/B-Rep FDM DFM check to catch thin walls and narrow
        slivers, separating assembly-pose overhangs from true thin-wall defects
        (skip cleanly on a local B-Rep fallback).
6.  **MuJoCo & controller dry-run:** Real STL mass/CoM, conservative low-voltage
    stall caps (`≥ 1.5–2×` target; flag honestly if `1.25–1.5×` and note
    stronger drop-in servo!), `floor.priority="1"` for low-friction sweeps, and
    controller `--dry-run` (auto-detect variant models, refuse mixed-voltage
    buses, staggered torque-on, current/temp/voltage aborts, safe teardown).

### 6.3 Guided Hobbyist Fail-Early Walkthrough (Model + Builder Together)

Walk first-time builders through each stop-gate actively — ask for photos or
meter readings instead of rushing ahead:

1.  **Before printing full plates (`test_coupon.stl`, ~15 min / ~6–12 g):**
    Print a small calibration coupon (1 servo pocket + 1 keyed/round horn slot +
    `M3` clearance & pilot holes + 1 snap rib). Dry-fit real parts and measure
    tight spots with calipers; adjust one `SLIP` parameter and reprint only the
    tight modular part!
2.  **Pre-power hardware sticker/PSU photo check:** Ask for a photo of **all
    actuator side stickers/boxes, jumper positions, and the PSU label** to catch
    lookalike wrong-voltage parts (e.g., `5 V XL330` vs `12 V XC330`) before any
    wire touches power.
3.  **Post-print photo check (`#1..#N` overlay):** Lay all printed parts flat on
    a bright desk in one photo to verify count, orientation, clean
    brim/stringing removal, and clear holes.
4.  **Multimeter check before energizing:** Walk through `(a)` `V+`/`GND`
    continuity (no dead short!), `(b)` PSU output voltage & polarity (`+` vs
    `-`), `(c)` jumper position (`5V(DXL)` for 1-servo scan vs `VIN(DXL)` /
    external hub), and `(d)` laptop USB-C unplugged before external `5 V` brick
    (unless `1N5819` diode isolated).
5.  **Pre-bolt bench check (Phase 0):** Flash controller, assign unique bus IDs
    **one servo at a time**, and **center every joint at `90°` / `2048` before
    bolting horns**. Re-index horns mechanically if off by `90°`.
6.  **In-air first boot + 5-min thermal check:** Power up suspended in the air,
    run slow ROM sweep, monitor `Vin` / `Isum` / `Tmax`, listen for scraping,
    and confirm servo cases stay `< 55–60 °C`.
7.  **Plastic-thread rule:** Turn self-tapping screws straight in and stop the
    moment they seat snug. If a part cracks or loosens, reprint only that small
    modular part from `parts/`.

### 6.4 Hard Stop-Gates

-   **Do not slice or print** if any solid is invalid, any overlap `> 0.0 mm³`,
    any hole wall `< 2.0 mm`, any driver/insertion/ROM sweep collides, FEA
    `SF < 1.5`, or any cavity probe fails.
-   **Do not energize hardware** if actuator voltage stickers, jumpers, or PSU
    polarity are unverified, `V+`–`GND` shows a short, mixed-voltage servo
    models share one bus, or joints are not centered before bolting horns.

### 6.5 Hobbyist Delivery (`print_pack.zip` & IKEA Manual)

File / Artifact                              | Purpose for a first-time builder
-------------------------------------------- | --------------------------------
`PRINT_AND_BUILD_README.txt`                 | Start-here guide, `0a–0f` fail-early checklist, color/screw key, safe power & jumper rules, plastic-thread tip, and modular repair guide.
`parts_manifest.json`                        | Electrical contract (`V`, `A`, `N·m`), **drop-in alternatives**, `have vs buy` split, and small-part swap map.
`electrical/` (`*.cir`, `*.json`, ERC)       | `Ngspice` power-rail brownout checks + wiring pinout & ERC (labeled honestly).
`test_coupon.stl` & `.step`                  | Fast dry-fit coupon printed **before** full plates.
`plates/*.stl` (+ printer-agnostic settings) | Pre-oriented supports-off STLs + nozzle, layer, walls, infill, mass (no single-brand lock-in!).
`parts/*.step` & `*.stl`                     | Individual modular parts for fast single-piece reprint/edit.
Bright 2-sheet IKEA manual (`≤ 6` steps)     | Color-coded arrows (`BLUE=M3×12`, `GOLD/PINK=horn`, `GREEN=snap`), inspected with `read_file`, plus per-step screw tally.
Offline 3D / MuJoCo viewers + hero/FEA       | Interactive inspection via local side pane + static renders.
`firmware/` or `software/`                   | Runnable controller with model auto-detect, mixed-bus abort, staggered boot, slew/current caps, ROM clamps, and `--dry-run`.
