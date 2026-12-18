# Robotics Planning & Control

## Bring up, perceive, plan, and control real robots

The Robotics Planning & Control plugin takes a robot arm from hardware bring-up
and calibration to 3D perception, collision-free motion planning, visual
servoing, and closed-loop manipulation. It works on physical hardware and in
[MuJoCo](https://mujoco.org) simulation, with built-in physical safety rules
that cap joint speeds, protect motor heartbeats, and park arms safely on exit.

<p align="center">
  <img src="assets/infographic.png" alt="Robotics Planning and Control loop: bring up and calibrate, perceive in 3D from RGB, plan IK and collision-free paths, act with visual servoing, pick-and-place, and REPL, and stay safe with speed caps and safe park" width="100%" />
</p>

## Examples

### Cookie factory

An I2RT YAM Pro arm sorts cookies from a moving conveyor belt into two boxes,
using the same controller in MuJoCo simulation and on the real robot.

Simulation (MuJoCo) | Real robot
:-----------------: | :--------:
<img src="assets/cookie_factory_sim.gif" alt="Cookie sorting in MuJoCo simulation" width="420" /> | <img src="assets/cookie_factory_real.gif" alt="Cookie sorting on a real I2RT YAM Pro arm" width="420" />

### Soap store fulfillment

Bimanual I2RT YAM Pro arms fulfill incoming soap store orders on a real desk:
placing the packing box, picking the ordered soap bars, and inserting a printed
thank-you note.

<p align="center">
  <img src="assets/soap_store_real.gif" alt="Bimanual I2RT YAM Pro arms fulfilling soap store orders on a real desk" width="640" />
</p>

## Included skills and rules

*   **Bring-up and kinematics**: Hardware setup, CAN/serial transport, and smoke
    tests for SO-101 (`so101-bringup`), I2RT YAM and YAM Pro
    (`i2rt-yam-bringup`, `i2rt-yam-ik`), XLeRobot (`xlerobot-bringup`), and
    Franka Research 3 Duo (`fr3-duo-control`).
*   **Calibration**: Single-sheet printed ChArUco workcell calibration
    (`charuco-calibration`) and boardless cross-session surface, camera, and
    axis calibration (`workspace-calibration`).
*   **Perception and visual servoing**: Metric 3D object localization from
    RGB-only cameras (`rgb-object-localization`) and closed-loop eye-in-hand
    alignment (`visual-servoing`).
*   **Planning and manipulation**: Collision-free 6-DoF object and arm motion
    planning (`motion-planning`) and cross-embodiment pick-and-place
    (`pick-and-place`).
*   **Interactive control, iteration, and safety**: Live Python REPL for
    perceive-nudge control (`robot-repl`), staged video-based debugging
    (`iteration`), and built-in physical safety rules
    (`physical-robot-safety`).

## Works well with

*   **Robotics Simulation (MuJoCo)**: Build scenes, run MuJoCo Studio, and
    stress-test controllers in simulation before deploying to hardware.
*   **Robotics Hardware Design**: Print-check and co-design 3D-printable gripper
    fingers, mounts, and fixtures alongside manipulation skills.
*   **Robotics Overview**: Navigate the robotics plugin suite and package demos
    to share.

## Example prompts

*   *"Bring up my real SO-101 arm, check cameras, and run a wave smoke test."*
*   *"Bring up my I2RT YAM arm and calibrate the camera and tabletop plane with
    a printed ChArUco sheet."*
*   *"Pick up the blue marker from the table with my SO-101 arm and place it
    into the bin. Record a video."*
*   *"Plan a collision-free trajectory to place the pen deep inside the tall box
    without touching the walls."*
*   *"Use my FR3 Duo arms to sort the blocks on the table by color into two
    trays, then park safely when done."*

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
