# Robotics Hardware Design

## Design, simulate, 3D-print, and co-evolve robot hardware

Go from a 3D CAD part or in-hand parts list to verified hardware on a simulated
or real robot. This plugin covers **both** 3D-printed tools, end-effectors,
jigs, trays, fixtures, and interactive scenes **and** articulated desktop or
walking robots — checking printability and mechanical assemblies before slicing,
exporting accurate [MuJoCo](https://mujoco.org) physics assets, running
fail-early checks before assembly or power, and packaging hobbyist build packs.

<p align="center">
  <img src="assets/infographic.png" alt="Robotics Hardware Design two-track loop: scope and COTS parts, CAD and pre-print verification, MuJoCo simulation, fail-early checks (calipers, sticker and labeled-part photo), and build and run outputs across the Tool & Scene Track and Articulated Robot Track" width="100%" />
</p>

## Examples

### 3D-printed modular ball track

A modular ball track taken end to end: designed in CAD, verified for
support-free printing and physics in MuJoCo, 3D-printed on a desktop printer,
and played by a real LeRobot SO-101 arm.

| Step 1: CAD design | Step 2: Simulation (MuJoCo) |
| :----------------: | :-------------------------: |
| <img src="assets/ball_track_cad.png" alt="3D CAD assembly of the support-free modular ball track" width="420" /> | <img src="assets/ball_track_sim.gif" alt="Modular ball track played by a LeRobot SO-101 arm in MuJoCo simulation" width="420" /> |

| Step 3: 3D printing | Step 4: Real robot |
| :-----------------: | :----------------: |
| <img src="assets/ball_track_print.png" alt="Real Bambu Lab H2D print bed with all 6 support-free modular ball track parts printed in red and white" width="420" /> | <img src="assets/ball_track_real.gif" alt="Same 3D-printed modular ball track played by a real LeRobot SO-101 arm" width="420" /> |

## Included skills

*   **`printable-cad-to-mujoco`**: Delegates optional-first CAD/FEA pre-export
    checks (B-Rep interference, insertion paths, DFM, FEA) when a CAD plugin is
    installed, checks `.stl` watertightness, build-plate fit, bed adhesion, and
    overhangs, decomposes concave pockets into tight convex collisions, and
    exports a MuJoCo asset with cavity probes.
*   **`hardware-skill-codesign`**: Covers both **Tool/Scene co-design** (bare
    arm escalation, paired `(CAD, skill)` CRN co-evolution, contact/slip checks,
    failure autopsy routing, visual runtime gates) and **Articulated Robot
    builds** (COTS-first Phase 1 scoping, pre-print B-Rep/FEA/ROM/MuJoCo checks,
    fail-early physical and photo checks, and hobbyist build packs).

## Works well with

*   **CAD and Simulation** (or an installed CAD/FEA plugin): Parametric CAD,
    COTS parts and datasheets, B-Rep interference and linear insertion-path
    checks, DFM, FEA, and interactive 3D viewers (optional-first; local B-Rep
    fallback via `SolidCraft`, `FreeCAD`, or `build123d`).
*   **Robotics Simulation (MuJoCo)**: Interactive MuJoCo Studio preview and
    physics audits.
*   **Robotics Planning & Control**: Real-robot arm bring-up, calibration, and
    closed-loop control (such as SO-101 or I2RT YAM).

## Example prompts

*   *"Check whether `parts_tray.stl` prints cleanly without supports on a
    220 mm build plate, decompose its concave pockets, and export a MuJoCo
    asset."*
*   *"Design a 3D-printed gripper finger extension in `build123d` for picking
    thin flat cards, verify overhangs and clearances, and test it in MuJoCo."*
*   *"Test whether a bare SO-101 arm can pick small parts from a shallow bin in
    MuJoCo; if it struggles, co-design a 3D-printed scoop or jaw adapter and
    updated grasp skill."*
*   *"Watch this clip of my 3D-printed fixture slipping on the desk, diagnose
    whether to fix the CAD or the motion, re-verify in MuJoCo, and export the
    updated `.stl`."*
*   *"Design a Phase 1 tethered articulated desktop servo robot around my
    in-hand servos and controller board, run FEA and MuJoCo checks, and package
    a `print_pack.zip` with a BOM, wiring card, and labeled-part build guide."*
*   *"Before I assemble or power up my printed robot parts, check this servo
    sticker photo for voltage mismatches and verify my `#1..#N` desk photo
    matches the print-pack part count and orientations."*

## Safety on real robots

> [!WARNING]
> A moving robot can injure people and damage equipment. Stay next to the
> robot, keep the workspace clear, and keep a way to cut power within reach.
> You are responsible for the safe operation of your robot.

## Learn more

You can find more about Gemini Robotics, including demos, at
[deepmind.google/models/gemini-robotics](https://deepmind.google/models/gemini-robotics/).
Share your examples and connect with other builders in
[GitHub Discussions](https://github.com/google-deepmind/robotics-antigravity-plugin/discussions)
or on [Discord](https://discord.gg/kScuEFk44z).

## License

Copyright 2026 Google LLC. Licensed under the
[Apache License 2.0](https://www.apache.org/licenses/LICENSE-2.0). Some skills
download third-party software and robot models, or call third-party services
such as the Gemini API, at run time. These are licensed by their owners under
their own terms.
