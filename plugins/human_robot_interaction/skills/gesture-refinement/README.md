# gesture-refinement

Turns a short video of a person gesturing into a matching robot gesture. Give
the agent an instruction ("wave hello"), one short video of a person doing the
gesture, and a MuJoCo model of your robot. The agent writes a joint keyframe
plan, renders it, has a Gemini video critic compare it with the person, and
revises the plan until the robot matches.

## How it works

1.  A checklist of the two to four elements that define the gesture is written
    from the human videos.
2.  The agent writes a keyframe plan; `gesture_sim.py` plays it on the robot
    model, renders front, 45-degree and close-up views, and measures facts such
    as how close the hands come to the head.
3.  `gesture_critic.py` scores the robot clip against each human video from 0
    to 100, marks every checklist element as shown, weak or missing, and checks
    peak arm posture across four parts (`upper_arm`, `forearm`,
    `wrist_and_hand`, `hand_place`).
4.  The agent revises the plan from the reviews and the measured facts, and
    stops when the score reaches the threshold.

## Sample reference videos

Six short, silent H.264 (`yuv420p`, 360×480) sample clips are bundled under
`assets/` so you can try the skill without recording your own reference video.
These are AI-generated synthetic clips (created with Omni) with no third-party
dataset restrictions:

| File | Gesture | Duration |
| :--- | :------ | :------- |
| [`assets/salute.mp4`](assets/salute.mp4) | Salute | 5.0 s |
| [`assets/wave_right.mp4`](assets/wave_right.mp4) | Right-hand wave | 7.2 s |
| [`assets/point_forward.mp4`](assets/point_forward.mp4) | Point forward | 6.2 s |
| [`assets/raise_both.mp4`](assets/raise_both.mp4) | Raise both arms | 6.0 s |
| [`assets/bow.mp4`](assets/bow.mp4) | Bow | 5.0 s |
| [`assets/shrug.mp4`](assets/shrug.mp4) | Shrug | 5.2 s |

## Example prompts

*   *"Make the Unitree G1 in MuJoCo wave hello like the person in
    `wave.mp4`."*
*   *"Build a gesture library for a hotel reception robot from the clips in
    `demos/`: greeting, pointing to the lift, and a polite bow. Show me the
    final video of each."*

## When it triggers, and what to expect

*   **"Make my robot wave / bow / salute like this video"** (the intended
    use). Helps: the agent gets a checklist, pose checks and a video critic
    in place of judging its own still frames. Cost: about 10-30 minutes and
    several Gemini video calls per gesture.
*   **Building a gesture library from several clips.** Helps: each gesture
    gets its own checklist and threshold. Can hurt if clips of different
    people doing the same gesture are pooled: styles differ too much, so use
    one clip per gesture.
*   **"Make the robot wave" with no human video.** The skill needs a
    reference clip; without one the agent should ask for it or plan the
    gesture without this skill.
*   **Gestures for a real robot.** Can hurt if a pass is read as "safe to
    run": playback is kinematic, so a passing gesture may be too fast, off
    balance or beyond torque limits. Validate on the robot's own stack.
*   **Hand-shape gestures (thumbs up, finger counting) on robots without
    finger joints.** The checklist drops what the robot cannot do, so a pass
    can mean a looser match than the user expects; the agent should say what
    was dropped.
*   **Not for:** manipulation or pick-and-place, locomotion or RL training,
    recognising gestures in live video, or analysing videos without a robot.
    The skill description excludes these so it does not take over those
    workflows.

## Requirements

*   Python packages: `mujoco`, `opencv-python`, `numpy`, `google-genai`.
*   `GEMINI_API_KEY` for the video critic.
*   A MuJoCo model of the robot, for example from
    [MuJoCo Menagerie](https://github.com/google-deepmind/mujoco_menagerie).

## Limits

*   Gestures are played kinematically in simulation. Balance, torque limits and
    self-collision other than hand-to-head clearance are not checked; validate
    on your robot's own stack before running on hardware.
*   The critic is a model: scores vary by a few points between runs.
*   A plan whose joint speed exceeds `--max_joint_speed` (default 10 rad/s)
    is rejected. The default is a backstop, not a robot rating: pass your
    robot's own limit.
*   Nothing measures which way a palm faces; the agent judges that from still
    images.
*   Tested on humanoid models (Unitree G1, Apptronik Apollo, Booster T1) with
    wave, salute, point, raise-both-arms and bow gestures.
