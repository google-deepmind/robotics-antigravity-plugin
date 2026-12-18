---
name: gesture-refinement
description: >-
  Makes a MuJoCo robot imitate a person's gesture video, scored by a Gemini
  critic. Use only when given a human gesture video to imitate. Don't use for
  bring-up wave tests, manipulation, locomotion, RL or non-robot video.
metadata:
  publisher: google
---

# Gesture refinement from a human video

Bundled scripts (`pip install mujoco opencv-python numpy google-genai`):
[`gesture_sim.py`](scripts/gesture_sim.py) plays a keyframe plan and measures
facts; [`gesture_critic.py`](scripts/gesture_critic.py) is the video critic
(needs `GEMINI_API_KEY`).

You are the planner: you write and revise `plan.json`. The scripts are the
eyes. Do not accept or reject a gesture from frames you looked at yourself when
the critic is available: it sees motion and repetition that still frames hide.

## Loop

1.  **Inspect the robot once.** `python scripts/gesture_sim.py describe --model
    scene.xml > describe.json`, then pick from it:
    -   `hands`: the last body of each arm that has `geoms` (often a wrist or
        forearm link; many models have no body called "hand"). If the robot
        has finger bodies, pick the palm they attach to;
    -   `keep_out`: every body that carries head, neck or chest geoms. List
        each neck link as well as the head; the head may be part of the torso
        body, and bodies may have opaque names (find the head by its
        `start_pos` height). Bodies without geoms cannot be used;
    -   what the robot lacks: finger joints, a neck, a waist pitch joint. A
        hand with no finger joints is rigid even if its mesh shows fingers.
    Run it again with `--hands <body> <body>`: each arm joint then lists
    `moves_hand`, the x, y, z motion per radian of the hand's far end at the
    start pose, which is how you learn each joint's sign. It is only valid near
    the start pose, and joint names mislead (see Revising a plan). The far end
    is the point of the hand body and its children farthest from the wrist, so
    finger joints can appear here too. `range: null` means the joint has no
    limit. Positions in `describe` and `check` are body origins, not surfaces:
    a head body's origin can sit at the neck, so take targets near the head
    from a still, not from `start_pos`.
2.  **Write the robot's limits** in one or two sentences (for example "rigid
    hands with no fingers; the head cannot turn") and pass the same text as
    `--robot_limits` to every `gesture_critic.py` command below. Without it the
    checklist demands things the robot cannot do, such as a pointing finger.
    Only list what the hardware cannot do, not what is hard to plan, and only
    what you saw in `describe` or a still (to see the robot first, run `check
    --stills_dir` on a plan with one empty-`joints` keyframe). Joint ranges
    are not limits to list. A robot with fingers, a neck and a waist may have
    nothing to list beyond its hand shape, for example "three-finger gripper
    hands, not five-finger hands".
3.  **Write the checklist once per gesture** from the one human video the
    robot should imitate, trimmed to the gesture (a few seconds):
    `python scripts/gesture_critic.py checklist --prompt "<instruction>"
    --human demo.mp4 --robot_limits "<limits>" --out checklist.json`. It holds
    the 2-4 elements that define the gesture as that person performs it, a
    4-part peak `posture` (`upper_arm`, `forearm`, `wrist_and_hand`,
    `hand_place`) appended as the last element, and
    `human_cycles`, how many times the person repeats the defining motion
    (1 = once). Read it: it is the pass criterion, and a robot that makes one
    stroke where the person makes several cannot pass. Quick small repeats
    (pumping raised arms, shaking a hand) are easy to miss: if the count looks
    wrong against the video, rerun with `--slowdown 4` and use the same flag
    for `calibrate` and `rate`. A clip longer than about 6 s should be cut to
    the gesture first (`ffmpeg -ss <start> -t <seconds> -i in.mp4 demo.mp4`).
4.  **Set the threshold once:** `python scripts/gesture_critic.py calibrate
    --prompt "<instruction>" --reference demo.mp4 --checklist checklist.json
    --robot_limits "<limits>" --out threshold.json`; use its `threshold` field
    as `--threshold` in step 8. Rating the one video against itself (`mode:
    self`) is the normal case.
5.  **Write `plan.json`** (format below) from the instruction and the
    checklist, with as many cycles as `human_cycles`. Do not trust
    `moves_hand` for a raised arm: joints change role and sign once the arm
    leaves the start pose. When you do not know which joint values make a
    pose, first put candidate poses in a probe plan as separate keyframes and
    run step 6 on it; probe plans are not rounds. Clearance is one minimum
    over the whole plan, so to learn which candidate is too close, check it
    in a plan of its own.
6.  **Check it, in seconds:** `python scripts/gesture_sim.py check --model
    scene.xml --plan plan.json --stills_dir out/stills` prints, per keyframe,
    the solved joint values and the world positions of the hands' far ends
    (`hand_pos`) and of the keep-out bodies (`keep_out_pos`), plus the measured
    `facts`, and writes one three-view still image per keyframe. Look at the
    stills to confirm the pose is the one you meant (arm on the right side,
    hand at the right height, body leaning the right way). Fix the plan until
    `facts` is empty: a plan with `too_close` or `too_fast` is never accepted,
    whatever it scores. `too_fast` means a joint's peak speed exceeds
    `--max_joint_speed` (rad/s; default 10, a backstop): pass the robot's
    rated joint speed to `check` and `render`, for example `--max_joint_speed
    5`, when the user or the robot's documentation gives it. A joint that
    changes by D rad needs a stroke of at least 1.9 x D / limit seconds. The
    speed limit wins over the person's tempo: slow the strokes.
    `too_close` and the distances per keep-out body are under
    `clearance` (`per_body`); `clearance.min_clearance_m` is often just the
    resting distance to the torso, so quote the `per_body` value for the head
    when reporting. These fixes do not count as revisions or as edits.
7.  **Render:** `python scripts/gesture_sim.py render --model scene.xml --plan
    plan.json --out_dir out --name round0` writes `round0.mp4` (front and
    45-degree views), `round0_closeup.mp4` and `round0_report.json`. Software
    rendering of a detailed model can take 5-10 minutes per clip.
8.  **Rate:** `python scripts/gesture_critic.py rate --prompt "<instruction>"
    --human demo.mp4 --robot out/round0.mp4 --robot_closeup
    out/round0_closeup.mp4 --checklist checklist.json --robot_limits
    "<limits>" --threshold <threshold> --out out/round0_review.json`. Critic
    commands can take a few minutes. They wait and retry by themselves when
    the model is busy; if one still fails, or `rate` exits with "NOT rated"
    (`score` null), the clip has no rating: run the same command again. That
    is not a failed round.
9.  **Stop** when the review's `passes` is true and the render report's
    `too_close` and `too_fast` are false. `rate` already rates a clip a second
    time when its
    score lands within 2 points of the threshold, above or below (`rerated`,
    `run_scores`); `score` and `passes` then use all calls, so do not re-rate
    by hand. Once a round passes, stop: do not polish it. Otherwise revise
    the plan (rules below) and go to 6. Stop after 3 rated revisions and
    report the best round honestly, including that it did not pass; if rounds
    tie, report the one with the lowest `max_joint_speed`.

## Plan format

```json
{"duration_s": 4.0,
 "planted": "left_foot_link",
 "hands": ["left_wrist_link", "right_wrist_link"],
 "keep_out": ["head_link", "torso_link"],
 "keyframes": [
   {"time_s": 1.2, "joints": {"right_shoulder_pitch_joint": -1.4,
                              "right_elbow_joint": 0.6}},
   {"time_s": 2.6, "joints": {"right_shoulder_pitch_joint": -1.4,
                              "right_elbow_joint": 0.6},
    "reach": {"right_wrist_link": [0.25, -0.20, 1.35]}}]}
```

-   The names above are examples: use the body and joint names from
    `describe`. `planted` is optional (whole-body gestures, below).
-   Each keyframe is the start pose plus its `joints`; anything not listed
    returns to the start value, so repeat the held joints in every keyframe of
    a hold. Joint zero is not always a straight limb: read `start` and `range`.
-   `reach` moves the arm joints so the body gets to a world position; for a
    body listed in `hands` it is the hand's far end that gets there. Use it
    when you know where the hand should be and not the joint angles. It sets
    position only, not which way the palm faces or where the elbow goes, and
    it overrides the `joints` you gave for that arm (finger joints included).
    When the checklist names the palm direction or the upper arm (a salute),
    use `reach` only to find a starting pose, then set explicit `joints`. It
    leaves alone every joint that also moves a `keep_out` body, so the torso
    stays still. Give rough `joints` for the arm in the same keyframe: they
    seed the solver, which stalls when it starts from a straight arm. `check`
    prints the joint values it found, which you can copy into `joints` and
    edit. No tool reports which way the palm faces: judge it from the
    close-up panel of the stills, trying wrist joints in a probe plan.
-   Poses are blended smoothly and come to rest at every keyframe. Set
    `duration_s` and the keyframe times from the human clip's length and
    tempo.
-   The clip starts and ends in the start pose automatically; keyframe times
    must be inside `(0, duration_s)`.
-   A repeated motion (wave, nod, shake, fan) needs keyframes that alternate
    between two poses, at least 0.35 s apart. Find one good pose, then
    alternate one or two joints with explicit `joints`; a separate `reach` per
    stroke lets the solver flip the arm between strokes. Two keyframes make a
    single stroke, which the critic marks as partial. Match the checklist's
    `human_cycles`; more is not better. One cycle is out and back, so
    `human_cycles` of N needs 2N alternating keyframes after the first pose;
    plan for the checklist's number even if a rating call counts one fewer.
    Make each stroke large: the hand should travel about 20 cm or more
    (compare `hand_pos` between the two poses). Strokes near 10 cm are rated
    unreliably. A keyframe with empty `joints` is the start pose.
-   Whole-body gestures (bow, lean): the root body is fixed in space, so
    bending the hips swings the legs instead of leaning the torso. If
    `describe` reports `free_root: true`, add `"planted": "<a foot body>"` and
    that foot stays on the floor while the rest of the body moves. Move both
    legs the same way. If the base is welded (`free_root: false`), only joints
    above the base can lean the body. Which sign leans forward differs per
    robot: try both in a probe plan. The arms follow the torso rigidly: to
    keep them hanging down during a bow, counter-rotate the shoulder pitch
    joints by about the lean angle and confirm the direction in the stills.

## Revising a plan

-   Edit the previous plan; do not start over. Make at most 4 edits per round;
    a mirrored left/right pair, or one value repeated across a hold, is one
    edit.
-   Keep an issue only if every entry in `reviews` raises it, or it is a
    checklist element marked `partial` or `no`. Drop what the checklist's
    `ignore` list covers, and remarks about pauses at the ends of strokes.
-   If every element is `yes` and the score is still below the threshold, act
    on the one difference every review names (often palm direction or hand
    height). A miss of a point or two with every element `yes` is within
    rating noise: say so when reporting it.
-   Checklist elements come first: a `partial` element caps every score at 55
    and a `no` at 40, so nothing else matters until they are `yes`. Check
    `robot_posture` and `posture_match` (`upper_arm`, `forearm`,
    `wrist_and_hand`, `hand_place`) in each review to target which limb segment
    to adjust; at most one `partial` part is allowed for minor embodiment
    differences, while `>=1` `no` or `>=2` `partial` caps the posture element.
-   For a `no` element make a clearly visible change (0.3-0.6 rad, or
    10-20 cm), not a nudge. For small differences use small edits.
-   Match how the motion is made, not only that something moves: if the element
    says the hand hinges at the wrist, move a wrist joint, not the elbow.
-   A joint's name does not tell you which way it moves the hand once the arm
    is raised (with the upper arm out to the side, a "shoulder yaw" can swing
    the forearm forward and down; on some robots "elbow pitch" rotates the
    upper arm). To find the right joint, put candidate poses in one plan as
    separate keyframes and run `check --stills_dir`: `hand_pos` and the stills
    show what each one does, in seconds.
-   Ignore requests to keep holding the pose at the end: the robot clip always
    returns to rest and human clips often stop mid-hold.

## Reading the result

-   `score` is the mean of the critic calls. When the calls agree on every
    element it varies by a few points between runs; when they disagree on an
    element (see the `yes`/`partial`/`no` counts) it can swing by 20 points,
    and neither run is reliable.
-   The scale does not reach 100: a human video rated against itself scores
    about 70, and a robot that shows every element scores about 68-72. A score
    near 70 means "every element shown", not "70% as good as a person".
-   The score moves in steps: flipping one element from `partial` to `yes` can
    add 20-30 points for a small visible change.
-   One video means one style, and that is the goal: the robot imitates that
    person. People perform the same gesture very differently (a small hand
    wave and a wide forearm sweep score about 38 against each other), and the
    critic judges the robot relative to the video it is shown. If the user
    gives several videos, do not pool them: ask which one to imitate, or make
    one gesture per video.
-   If `calibrate` reports `floor_applied`, read `elements` in its output: a
    checklist element is too narrow for the video it was written from. Rewrite
    the checklist before rating the robot.
-   `failed_calls` above 0 means the score averages fewer reviews.
-   `cycles` lists how many repeats each critic call counted for the person
    and for the robot. A call that counts fewer than 2 for the robot when
    `human_cycles` is 2 or more is capped at 55 (`single_stroke_calls`).
-   A pass says the motion looks like the person's. It does not say the robot
    can do it: tell the user what was not checked (last gotcha).

## Gotchas

-   Left and right are the body's own. A front-facing person's right arm is on
    the left of the image; do not mirror directions.
-   Either hand is fine unless the instruction names one.
-   A hand that rests closer than 5 cm to the torso is only required not to
    come closer than it rests; `limit_m` in the report is the distance that
    applies to each keep-out body. Distances are measured up to 0.3 m, so
    0.3 means "0.3 m or more".
-   A passing score with `too_close` true is common for gestures near the head
    (wave, salute): shorten the stroke toward the head and run `check` again;
    the score usually survives. The closest approach is often on the way to a
    keyframe, not at it.
-   If the robot faces a direction other than +x, pass `--front_azimuth` to
    `check` and `render`; the first still should show the robot's front in the
    left panel. `gesture_critic.py sheet --video x.mp4 --out x.jpg` writes a
    contact sheet of a rendered or human clip. Stills and sheets are for seeing
    poses, not for deciding whether the gesture passes.
-   Without `GEMINI_API_KEY`, compare contact sheets of the human and robot
    clips yourself against a checklist you write; say that no video critic was
    used.
-   Playback is kinematic: balance, torque and speed limits, foot contact and
    self-collision other than hand clearance are not checked. Joint speed is
    limited only by `--max_joint_speed`, whose default is not a robot rating:
    human-tempo repeats often reach 4-9 rad/s here, so report
    `max_joint_speed` and compare it with the robot's own limits. Before
    running on hardware, follow the robot's bring-up and safety guidance.
-   Capability shim: the critic slows the clips and samples them densely
    (`--slowdown`, `--sample_fps`) and caps scores in code because today's
    video models miss fast repeats and sometimes score a clip high while
    marking an element partial. Remove both when models no longer need them.
