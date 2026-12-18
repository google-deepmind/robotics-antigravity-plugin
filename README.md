# Robotics (`robotics-antigravity-plugin`)

[![Website](https://img.shields.io/badge/website-deepmind.google-0053d6)](https://deepmind.google/models/gemini-robotics/)
[![Discord](https://img.shields.io/badge/discord-join-5865F2)](https://discord.gg/kScuEFk44z)
[![Discussions](https://img.shields.io/badge/discussions-GitHub-2ea44f)](https://github.com/google-deepmind/robotics-antigravity-plugin/discussions)
[![License](https://img.shields.io/github/license/google-deepmind/robotics-antigravity-plugin)](https://github.com/google-deepmind/robotics-antigravity-plugin/blob/main/LICENSE)

## Advancing accessible robotics

The Antigravity Robotics plugin suite brings frontier spatial reasoning,
multimodal perception, and code generation directly into the real-time robot
loop across five focused plugins: **Robotics Overview**, **Robotics Simulation
(MuJoCo)**, **Robotics Planning & Control**, **Robotics Hardware Design**, and
**Human-Robot Interaction**. Your agent writes the controller, tests it in
[MuJoCo](https://mujoco.org) simulation, and runs the same code on a real robot
arm. You can also work in simulation only, with no robot hardware. This makes
closed-loop control, rapid hardware bring-up, and continuous robotics
applications fast and affordable enough for everyday use.

<p align="center">
  <img src="plugins/robotics_planning_and_control/assets/infographic.png" alt="Robotics Planning and Control loop: bring up and calibrate, perceive in 3D from RGB, plan IK and collision-free paths, act with visual servoing, pick-and-place, and REPL, and stay safe with speed caps and safe park" width="100%" />
</p>

## Examples

### Cookie factory

An I2RT YAM Pro arm sorts cookies from a moving conveyor belt into two boxes.

Simulation (MuJoCo) | Real robot
:-----------------: | :--------:
<img src="plugins/robotics_planning_and_control/assets/cookie_factory_sim.gif" alt="Cookie sorting in MuJoCo simulation" width="420" /> | <img src="plugins/robotics_planning_and_control/assets/cookie_factory_real.gif" alt="Cookie sorting on a real I2RT YAM Pro arm" width="420" />

## Example prompts

### Simulation only (no robot needed)

*   *"Generate a pelican riding a bicycle simulation in MuJoCo."*
*   *"Create a MuJoCo grocery sorting task using a LeRobot SO-101 arm.
    Scatter groceries of different shapes and sizes across a countertop, and
    have the robot sort them into designated bins without crushing fragile items
    or knocking anything over. Include randomized layouts. Show me some example
    successful trajectories."*
*   *"Build a realistic coffee shop scene in MuJoCo with bimanual Franka
    Research 3 robot arms, espresso machine, cups, and serving counter. Program
    the robot to pick up an empty cup, place it beneath the coffee dispenser,
    and deliver the finished drink onto a tray. All object movements must be
    driven by contact from the robot."*
*   *"In simulation, build my setup from these photos: one YAM Pro arm, a
    moving conveyor belt, two types of cookies, and two boxes. Use the YAM Pro
    arm to pick each cookie off the moving belt and place it in the matching
    box. Test it across several runs and show me a video."*

### Real robot

*   *"Bring up my real SO-101 arm and use it to pick up the blue marker
    from the table. Record a video."*
*   *"Bring up my real YAM arm and use it to wave hi. Record a video."*
*   *"Bring up my real YAM arm and use it to place the pen several inches
    deep inside the tall box without touching the walls. Record a video."*

## Installation

### Using with [Google Antigravity](https://antigravity.google/)

1.  Download and install the latest version of Google Antigravity from
    [antigravity.google](https://antigravity.google/).
2.  Install all five plugins directly from GitHub, install an individual
    domain plugin by subdirectory URL, or install from the Google Antigravity
    Marketplace:

    ```bash
    # Install all robotics plugins
    agy plugin install https://github.com/google-deepmind/robotics-antigravity-plugin

    # Or install a single domain plugin (for example, Robotics Simulation (MuJoCo))
    agy plugin install https://github.com/google-deepmind/robotics-antigravity-plugin/tree/main/plugins/robotics_simulation
    ```

    Or clone and copy the plugins manually and restart Google Antigravity:

    ```bash
    git clone https://github.com/google-deepmind/robotics-antigravity-plugin.git
    mkdir -p ~/.gemini/config/plugins
    cp -r robotics-antigravity-plugin/plugins/* ~/.gemini/config/plugins/
    ```

### Installing skills via `npx`

You can also install individual skills via [`npx`](https://docs.npmjs.com/cli/commands/npx):

```bash
npx skills add google-deepmind/robotics-antigravity-plugin
```

### MuJoCo skills

If you install the **Robotics Simulation (MuJoCo)** (`robotics-simulation`)
plugin from the Google Antigravity Marketplace, the seven
[MuJoCo](https://mujoco.org) API skills (`mujoco-python`,
`mujoco-spec-editing`, `mujoco-rendering`, `mujoco-accelerated`,
`mujoco-parity`, `mujoco-studio`, and `mujoco-gui`) are already bundled in its
Marketplace package.

If you install from this GitHub repository (which does not duplicate those
upstream skills), install the MuJoCo skills from the canonical
[MuJoCo repository](https://github.com/google-deepmind/mujoco/tree/main/doc/skills):

```bash
npx skills add google-deepmind/mujoco
```

The same skills also ship inside the `mujoco` Python package at
`pathlib.Path(mujoco.__file__).parent / 'doc' / 'skills'`.

For skills that call Gemini perception models, set `GEMINI_API_KEY` in your
environment before running.

## Share your examples

Built a cool robot or MuJoCo simulation workflow? Post a link to your example
repository, demo video, or prompt in
[GitHub Discussions](https://github.com/google-deepmind/robotics-antigravity-plugin/discussions)
or join the community on [Discord](https://discord.gg/kScuEFk44z).

## Repository layout

```text
robotics-antigravity-plugin/
├── plugins.json                         # Top-level plugin discovery manifest
└── plugins/
    ├── robotics_overview/               # Suite directory, plugin routing, and demo sharing (share-example)
    ├── robotics_simulation/             # MuJoCo simulation, Playground RL, asset authoring/auditing, SysID, and MuJoCo Studio sidecar
    ├── robotics_planning_and_control/   # Real-robot bring-up, calibration, 3D perception, motion planning, visual servoing, pick-and-place, and safety rules
    ├── robotics_hardware_design/        # Printable CAD-to-MuJoCo conversion and hardware-skill co-design
    └── human_robot_interaction/         # Expressive robot gestures and video-guided gesture imitation
```

See each plugin's README for full details:

*   [Robotics Overview](plugins/robotics_overview/README.md) (`robotics-overview`)
*   [Robotics Simulation (MuJoCo)](plugins/robotics_simulation/README.md) (`robotics-simulation`)
*   [Robotics Planning & Control](plugins/robotics_planning_and_control/README.md) (`robotics-planning-and-control`)
*   [Robotics Hardware Design](plugins/robotics_hardware_design/README.md) (`robotics-hardware-design`)
*   [Human-Robot Interaction](plugins/human_robot_interaction/README.md) (`human-robot-interaction`)

## Safety on real robots

> [!WARNING]
> A moving robot can injure people and damage equipment. Stay next to the
> robot, keep the workspace clear, and keep a way to cut power within reach.
> You are responsible for the safe operation of your robot.

## Contributing and security

*   **Contributing**: See [CONTRIBUTING.md](CONTRIBUTING.md) for our
    contribution policy, or
    [open an issue](https://github.com/google-deepmind/robotics-antigravity-plugin/issues)
    for bug reports and feature requests.
*   **Security**: Eligibility for the
    [Google Open Source Software Vulnerability Rewards Program](https://bughunters.google.com/open-source-security)
    is determined by the
    [Google Open Source Software Vulnerability Reward Program Rules](https://bughunters.google.com/about/rules/open-source/google-open-source-software-vulnerability-reward-program-rules).

## Learn more

You can find more about Gemini Robotics, including demos, at
[deepmind.google/models/gemini-robotics](https://deepmind.google/models/gemini-robotics/).

## License

Copyright 2026 Google LLC. Licensed under the
[Apache License 2.0](https://www.apache.org/licenses/LICENSE-2.0). Some skills
download third-party software and robot models, or call third-party services
such as the Gemini API, at run time. These are licensed by their owners under
their own terms.
