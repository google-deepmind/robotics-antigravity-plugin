# Robotics Simulation (MuJoCo)

## Build scenes, author assets, and validate robots in MuJoCo

The Robotics Simulation (MuJoCo) plugin brings [MuJoCo](https://mujoco.org)
directly into your agent workflow—no physical robot required. Stream live,
hot-reloading 3D scenes using the `mujoco-studio-sidecar` skill, author and
physics-audit 3D assets in Blender, train policies on GPUs in MuJoCo
Playground, fit real-robot dynamics with system identification, and
stress-test controllers before running on hardware.

<p align="center">
  <img src="assets/infographic.png" alt="Robotics Simulation (MuJoCo) workflow connected through live scene and UI iteration using hot-reload: Author (SimReady 3D assets and physics audits), Simulate (live MuJoCo Studio sidecar and hot reload), Design tasks (task specs and reachability), Train and tune (GPU RL in Playground and robot SysID), and Validate (perturbation gauntlet and sim-to-real). Tools: MuJoCo, MuJoCo Studio, MuJoCo Playground, Blender." width="100%" />
</p>

## Included skills and rules

### Sidecar iteration and workflow skills

*   `mujoco-studio-sidecar`: Streams a live, hot-reloading MuJoCo Studio web
    viewer into the sidecar pane via a background daemon.
*   `mujoco-studio-workflow` (rule): Routes interactive MuJoCo simulation and
    UI work through `mujoco-studio-sidecar` and `mujoco-studio` with live hot
    reload.

### Bundled MuJoCo skills

Seven skills bundled from the
[MuJoCo repository](https://github.com/google-deepmind/mujoco/tree/main/doc/skills):

*   `mujoco-python`: Core Python simulation lifecycle, stepping, sensors, CPU
    batching, and optimization.
*   `mujoco-spec-editing`: Procedural model authoring and editing with
    `MjSpec`.
*   `mujoco-studio`: Interactive MuJoCo Studio viewers, decoupled simulation
    and viewer plugins, and hot reload.
*   `mujoco-gui`: Dear ImGui and ImPlot UI layout and styling for MuJoCo
    Studio plugins.
*   `mujoco-rendering`: Offscreen RGB, depth, and segmentation rendering.
*   `mujoco-accelerated`: GPU and TPU batch simulation with MJX and MJWarp.
*   `mujoco-parity`: Physics parity checks between CPU MuJoCo and MJX or
    MJWarp.

### Authoring skills

*   `blender-creation`: Builds calibrated, articulated, PBR-textured MuJoCo
    assets and collision geometry using a headless Blender instance.
*   `mujoco-audit`: Validates and remediates MuJoCo assets with a 7-point
    static hygiene check and a 10-scenario physics test suite.
*   `mujoco-asset-standards` (rule): Defines canonical MJCF and `MjSpec`
    conventions for frames, naming, geom groups, collision geometry, mass, and
    PBR materials.
*   `mujoco-showcase-shot`: Renders studio-lit, 360-degree Filament PBR
    turntable videos and keyframe sheets for MuJoCo assets.

### Sim-to-real, GPU RL, and system identification

*   `mujoco-playground`: Runs the same controller across MuJoCo Playground
    simulation and real robot hardware.
*   `mujoco-playground-rl`: Trains policies on GPUs in MuJoCo Playground with
    Warp and RSL-RL.
*   `sysid-excitation`: Generates safe, rest-to-rest excitation trajectories,
    records telemetry, and fits MuJoCo dynamics with `mujoco.sysid`.

### Verification and controller iteration

*   `sim2real-gauntlet`: Stress-tests manipulation controllers across
    escalating perturbations, with safety grading, matched random scenarios,
    and `.mcap` logging.
*   `sim2real-iteration`: Guides iterative tuning of manipulation controllers
    with preflight scene and goal audits, deterministic episode forking, and
    benchmarking old and new versions on the same random scenarios.

### Example user skills

*   `task-studio`: Authors, inspects, and verifies declarative MuJoCo tasks in
    MuJoCo Studio using composable plugins, with live goal progress, 3D
    tolerance overlays, gravity-settle checks, and collision-free keyframe IK.

## Example: Simulation of a pelican riding a bicycle

This example creates a simulation of a pelican riding a bicycle and prepares
the technical walkthrough shown below, developed through live, hot-reloading
iteration using the `mujoco-studio-sidecar` skill (alongside `mujoco-studio`
and `mujoco-gui`).

<p align="center">
  <img src="assets/pelican_bicycle.gif" alt="Six-stage technical walkthrough of a pelican riding a bicycle, implemented and presented using the mujoco-studio-sidecar skill: Blender asset authoring, physics authoring with collision geometry, limb actuators, and static audit, island scene authoring with saddle mount and equality constraints, side-by-side 500 Hz balance control with two-wing steering versus one-wing waving, three-lane ablations comparing an icy road with control, dry road with control, and no control, and a perturbation gauntlet with a 20 N peak lateral wind gust and three road bumps." width="800" />
</p>

The walkthrough's six stages show how the plugin's skills work together, from
asset creation to controller verification:

1.  **Asset authoring (`blender-creation`)**: Generates articulated meshes,
    joints, and PBR textures for the pelican, bicycle, and coastal props using
    a headless Blender instance.
2.  **Physics authoring (`blender-creation`, `mujoco-audit`)**: Builds
    collision geometry, coupling sites, and the pelican's 14 wing and leg
    joint actuators alongside the bicycle's passive joints (zero bike
    actuators), then runs the static hygiene audit from `mujoco-audit`. Before
    running simulation, that audit checks XML structure and naming, mesh and
    UV validity, scale and collider alignment, visual and collision group
    separation, mass and inertia, self-contacts, and PBR materials.
3.  **Scene authoring (`mujoco-spec-editing`)**: Assembles the island
    boardwalk scene, mounts the pelican on the bicycle saddle, links the
    crankset to the rear wheel with one drivetrain joint equality, and
    connects the limbs with two foot-to-pedal and two wing-to-handlebar
    connect constraints.
4.  **Control**: Runs a 500 Hz balance and pedaling controller implemented in
    MuJoCo physics. The pelican steers by pushing and pulling the handlebars
    with its wings and pedals with its legs. Two cases are compared side by
    side: one with both wings steering the handlebars, and one where one wing
    releases to wave while the other keeps the bike balanced.
5.  **Ablations**: Compares three riders in parallel: one cycling with balance
    control on normal road friction, one with balance control on an icy road,
    and one with no balance control on normal road friction. The icy-road
    rider slides out and the uncontrolled rider wobbles and tips over. Only
    the controlled rider on dry pavement stays upright.
6.  **Gauntlet (`sim2real-gauntlet`)**: Stress-tests balance recovery against
    a 20 N peak lateral wind gust and three road bumps while plotting live
    roll, steering, and tire contact forces—the same disturbance-testing
    pattern `sim2real-gauntlet` automates for robot manipulation controllers.

## Works well with

*   **Robotics Overview**: Navigate the robotics plugin suite and package
    simulation demos to share.
*   **Robotics Planning & Control**: Bring up physical arms, calibrate
    cameras, and run closed-loop manipulation on real hardware.
*   **Robotics Hardware Design**: Check 3D-printable tools, mounts, and
    fixtures for printability and co-design them alongside manipulation skills
    in MuJoCo.
*   **Human-Robot Interaction**: Synthesize and refine expressive humanoid
    gestures in MuJoCo from human reference videos.

## Example prompts

*   *"Generate a pelican riding a bicycle simulation in mujoco and open it
    live using the mujoco studio sidecar."*
*   *"Create a mujoco asset in Blender from this product photo, run the
    10-scenario physics audit, and render a 360-degree turntable video."*
*   *"Build a mujoco grocery sorting scene with an SO-101 arm sorting items of
    different shapes into bins without crushing fragile objects, and
    stress-test the controller across randomized layouts."*
*   *"Train a GPU-accelerated RL locomotion policy for a Unitree G1 in mujoco
    Playground and check the training curves."*
*   *"Run a guarded system-identification excitation sweep on my YAM Pro arm
    and fit the mujoco dynamics parameters."*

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
