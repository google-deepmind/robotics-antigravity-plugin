# `human-robot-interaction`: Human-Robot Interaction

## Purpose

Human-robot interaction (HRI) workflows for expressive robot motion. Currently
ships video-guided robot gesture imitation and iterative refinement in MuJoCo:
generate a gesture checklist from a short human reference clip, plan and
kinematically render robot keyframes from multiple camera views with clearance
and joint-speed checks, and iterate against a calibrated Gemini video critic
until the robot matches the human demonstration.

## Included skills

*   `gesture-refinement`
    ([README](skills/gesture-refinement/README.md)): Turns a short video of a
    person gesturing into a matching MuJoCo robot gesture through an iterative
    plan, multi-view render, and Gemini video-critic loop
    (`scripts/gesture_sim.py`, `scripts/gesture_critic.py`,
    `scripts/gesture_video.py`).

## Examples

### Human video to simulation (Nao)

Four expressive gestures (`shrug`, `open_arms`, `wave_right`, `raise_both`)
planned from short human reference clips and refined in MuJoCo simulation using
the closed-loop Gemini video critic.

Human reference | Simulation (MuJoCo)
:-------------: | :-----------------:
<img src="assets/nao_human.gif" alt="Human reference clips for shrug, open arms, wave right, and raise both" width="380" /> | <img src="assets/nao_sim.gif" alt="Nao humanoid gestures refined in MuJoCo simulation" width="380" />

### Bridging large embodiment gaps with video-generated references (Tinybot)

When the embodiment gap between a human and the target robot is large (such as a
non-humanoid tabletop robot), you can first generate reference gesture videos of
the target robot using Omni instead of a human video, then iteratively refine
the motion in MuJoCo simulation and deploy to hardware.

Omni-generated reference | Simulation (MuJoCo) | Real Tinybot
:----------------------: | :-----------------: | :----------:
<img src="assets/tinybot_omni.gif" alt="20 Tinybot gesture reference videos generated with Omni" width="280" /> | <img src="assets/tinybot_sim.gif" alt="20 Tinybot gestures rendered and refined in MuJoCo simulation" width="280" /> | <img src="assets/tinybot_real.gif" alt="Real Tinybot executing the 20 refined gestures" width="280" />

The resulting gesture primitives can also be composed into a beat-synced
multi-robot musical performance on hardware:

<p align="center">
  <img src="assets/tinybot_jingle_bells.gif" alt="Four desktop Tinybots performing a synchronized Jingle Bells routine" width="420" />
</p>

## Example prompts

*   *"Make the Unitree G1 in MuJoCo wave hello like the person in `wave.mp4`."*
*   *"Build a gesture library for a hotel reception robot from the clips in
    `demos/`: greeting, pointing to the lift, and a polite bow. Show me the
    final video of each."*

## Requirements & safety notes

*   Python packages: `mujoco`, `opencv-python`, `numpy`, `google-genai`, plus
    `GEMINI_API_KEY` for the video critic and a MuJoCo robot model (for example
    from
    [MuJoCo Menagerie](https://github.com/google-deepmind/mujoco_menagerie)).
*   Playback is kinematic in simulation: balance, actuator torque limits, and
    non-hand self-collisions are not checked. Always validate on your robot's
    own control stack before running on hardware.
