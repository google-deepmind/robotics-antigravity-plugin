# Robotics for Google Antigravity

[![Gemini Robotics](https://img.shields.io/badge/website-deepmind.google-0053d6)](https://deepmind.google/models/gemini-robotics/)
[![Discord](https://img.shields.io/badge/discord-join-5865F2)](https://discord.gg/kScuEFk44z)
[![Discussions](https://img.shields.io/badge/discussions-GitHub-2ea44f)](https://github.com/google-deepmind/robotics-antigravity-plugin/discussions)
[![License](https://img.shields.io/github/license/google-deepmind/robotics-antigravity-plugin)](LICENSE)

Ask [Google Antigravity](https://antigravity.google/) to build a
[MuJoCo](https://mujoco.org/) scene, write a robot controller, or design a part
for your 3D printer. These five plugins give your agent the skills and scripts
to test a task in simulation and run it on hardware. **You don't need a robot
to get started.**

![Robotics Overview helps you choose plugins and share demos. Robotics Simulation (MuJoCo) tests controllers, Robotics Planning & Control guides robot arms, Robotics Hardware Design creates printable parts, and Human-Robot Interaction teaches gestures from video.](plugins/overview.png)

[Quick start](#quick-start) · [Choose a plugin](#choose-a-plugin) ·
[Examples](#examples) · [Install from GitHub](#installation)

## Quick start

Install **Robotics Overview** from the [Google Antigravity](https://antigravity.google/)
Marketplace or [from GitHub](#installation). Then describe your task and ask
which plugin to install. For example:

> I want Nao to copy a wave from a video. Which robotics plugin should I
> install?

## Choose a plugin

| What you want to do | Plugin guide |
| :--- | :--- |
| Find the right plugin for your task | [Robotics Overview](plugins/robotics_overview/README.md) |
| Calibrate cameras, plan motions, or control a robot arm | [Robotics Planning & Control](plugins/robotics_planning_and_control/README.md) |
| Build scenes, train policies, or test a controller | [Robotics Simulation (MuJoCo)](plugins/robotics_simulation/README.md) |
| Teach a robot gestures from video | [Human-Robot Interaction](plugins/human_robot_interaction/README.md) |
| Design and test printable grippers, fixtures, or robots | [Robotics Hardware Design](plugins/robotics_hardware_design/README.md) |

To move from simulation to a real arm, add **Robotics Planning & Control**.
It includes setup guides for the SO-101, I2RT YAM and YAM Pro, XLeRobot, and
Franka Research 3 Duo.

> [!WARNING]
> A moving robot can injure people and damage equipment. A successful simulation
> doesn't guarantee safe motion. Read the [physical robot safety rules](plugins/robotics_planning_and_control/rules/physical_robot_safety.md)
> before running on hardware. Stay next to the robot, clear the workspace, and
> keep a way to cut power within reach. You are responsible for operating your
> robot safely.

## Examples

Try the prompts below to build your own versions of these demos.

### [Robotics Planning & Control](plugins/robotics_planning_and_control/README.md)

#### [Sort cookies off a moving conveyor (real-to-sim-to-real)](plugins/robotics_planning_and_control/README.md#cookie-factory)

Recreate a real workcell in MuJoCo, iterate on the controller in simulation, and
deploy the same code back to hardware. Here, an I2RT YAM Pro arm sorts cookies
from a moving conveyor belt into two boxes using the same controller in MuJoCo
and on the real robot.

| In MuJoCo | Real robot |
| :---: | :---: |
| <img src="plugins/robotics_planning_and_control/assets/cookie_factory_sim.gif" alt="Cookie sorting off a moving conveyor belt in MuJoCo simulation" width="420" /> | <img src="plugins/robotics_planning_and_control/assets/cookie_factory_real.gif" alt="Cookie sorting off a moving conveyor belt on a real I2RT YAM Pro arm" width="420" /> |

> Model this conveyor workcell in MuJoCo, write a controller for an I2RT YAM Pro
> arm to pick cookies off the moving belt and sort them into two boxes, verify
> it in simulation, and then prepare the same controller for the real arm.

#### [Pack an order with two arms](plugins/robotics_planning_and_control/README.md#soap-store-fulfillment)

Two I2RT YAM Pro arms pack a box with mint and citrus soaps. Watch the right
arm take a thank-you note straight from the printer and tuck it into the box.
The clip runs at 20× speed.

<p align="center">
  <img src="plugins/robotics_planning_and_control/assets/soap_store_real.gif" alt="Two YAM Pro arms pack mint and citrus soap and add a note from the printer, shown at 20× speed" width="640" />
</p>

> In MuJoCo, have two YAM Pro arms pack a box with one bar of soap each. Can
> they pick up both bars at once without bumping into each other?

### [Robotics Simulation (MuJoCo)](plugins/robotics_simulation/README.md): Can a pelican steer a bicycle with one wing?

The bicycle has no motors. The pelican pedals with its feet and steers with
its wings. The balance controller runs 500 times a second, keeping the bike
upright even when the pelican lets go with one wing to wave.

<p align="center">
  <img src="plugins/robotics_simulation/assets/pelican_bicycle.gif" alt="MuJoCo Studio compares the pelican steering with one wing and two, then tests ice, wind, and bumps" width="800" />
</p>

> Simulate a pelican riding a bicycle in MuJoCo. Compare three rides side by
> side: dry pavement, ice, and dry pavement with balance control turned off.
> Which riders stay upright?

[Follow the walkthrough](plugins/robotics_simulation/README.md#example-simulation-of-a-pelican-riding-a-bicycle)
from building the pelican in Blender to testing its balance in a crosswind.

### [Human-Robot Interaction](plugins/human_robot_interaction/README.md#human-video-to-simulation-nao): Teach Nao to shrug

In MuJoCo, Nao copies four gestures from short video clips. Gemini compares
Nao's movements with each reference so the agent can refine the poses and
timing.

| Reference clips | Nao in MuJoCo |
| :---: | :---: |
| <img src="plugins/human_robot_interaction/assets/nao_human.gif" alt="People shrug, open their arms, wave, and raise both hands" width="420" /> | <img src="plugins/human_robot_interaction/assets/nao_sim.gif" alt="Four simulated Nao robots perform the corresponding gestures" width="420" /> |

To try it, provide a MuJoCo model of Nao and use one of the
[six sample clips](plugins/human_robot_interaction/skills/gesture-refinement/README.md#sample-reference-videos).
Set `GEMINI_API_KEY` in your environment for the video comparison and other
skills that call the Gemini API.

> Make Nao shrug like the person in `shrug.mp4`. In MuJoCo, show me Nao's
> first and final attempts next to the reference. What changed?

A visual match doesn't check balance or motor torque. Validate the motion on
your robot's control system before trying it on hardware.

[Watch four tabletop Tinybots perform “Jingle Bells” together.](plugins/human_robot_interaction/README.md#bridging-large-embodiment-gaps-with-video-generated-references-tinybot)

### [Robotics Hardware Design](plugins/robotics_hardware_design/README.md): Build a ball track for an SO-101

A LeRobot SO-101 picks up a ball and drops it onto a six-piece track. Compare
how the ball rolls in MuJoCo and on the 3D-printed track.

| In MuJoCo | Real robot |
| :---: | :---: |
| <img src="plugins/robotics_hardware_design/assets/ball_track_sim.gif" alt="A simulated SO-101 arm drops a red ball onto a curved track" width="420" /> | <img src="plugins/robotics_hardware_design/assets/ball_track_real.gif" alt="A real SO-101 arm releases the ball onto the 3D-printed track" width="420" /> |

> Design a modular ball track that I can print without supports. In MuJoCo,
> have an SO-101 drop the ball onto the track. If it jumps the first bend,
> adjust the curve and show me both runs.

[See the CAD model and all six parts on the print bed.](plugins/robotics_hardware_design/README.md#3d-printed-modular-ball-track)

## Installation

To install just **Robotics Overview** with the [Google Antigravity](https://antigravity.google/) CLI, run:

```bash
agy plugin install https://github.com/google-deepmind/robotics-antigravity-plugin/tree/main/plugins/robotics_overview
```

Or install all five plugins:

```bash
agy plugin install https://github.com/google-deepmind/robotics-antigravity-plugin
```

**Using MuJoCo?** The live MuJoCo Studio viewer requires Python 3.11+ and
`mujoco>=4.0.1`. The Marketplace version of Robotics Simulation includes the
[MuJoCo API skills](https://github.com/google-deepmind/mujoco/tree/main/doc/skills).
For a GitHub install, add them separately with
[npx](https://docs.npmjs.com/cli/commands/npx/):

```bash
npx skills add google-deepmind/mujoco
```

<details>
<summary>Manual installation or individual skills</summary>

To install the plugins manually on macOS or Linux, run these commands and
restart Antigravity:

```bash
git clone https://github.com/google-deepmind/robotics-antigravity-plugin.git
mkdir -p ~/.gemini/config/plugins
for plugin in robotics-antigravity-plugin/plugins/*/; do
  cp -R "${plugin%/}" ~/.gemini/config/plugins/
done
```

If you only want individual skills rather than the full plugins, use:

```bash
npx skills add google-deepmind/robotics-antigravity-plugin
```

Installing individual skills does not install the plugins' rules or the
MuJoCo Studio side panel.

</details>

## Share your work

With **Robotics Overview** installed, ask:

> Package my robotics demo for GitHub Discussions.

Review the video, files, and transcript before posting in
[Show and tell](https://github.com/google-deepmind/robotics-antigravity-plugin/discussions/categories/show-and-tell),
or join the community on [Discord](https://discord.gg/kScuEFk44z).

## Contributing and security

[Open an issue](https://github.com/google-deepmind/robotics-antigravity-plugin/issues)
to report a bug or request a feature. We don't currently accept external pull
requests. See the [contribution policy](CONTRIBUTING.md) for details.

Eligibility for the
[Google Open Source Software Vulnerability Rewards Program](https://bughunters.google.com/open-source-security)
is determined by the
[program rules](https://bughunters.google.com/about/rules/open-source/google-open-source-software-vulnerability-reward-program-rules).

## License

Copyright 2026 Google LLC. Licensed under the [Apache License 2.0](LICENSE).
Some skills download third-party software and robot models, or call services
such as the Gemini API at run time. These are licensed by their owners under
their own terms.
