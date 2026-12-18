# Franka Research 3 Duo Simulation & MuJoCo Studio Guide

Use this reference for offline simulation, dynamic `<freejoint/>` scenes,
episode replay, or live **MuJoCo Studio** visualization before hardware runs.

## 1. Two Ways to Simulate FR3 Duo

| Mode | When to use | Entry point |
| :--- | :--- | :--- |
| **Control, Dynamic Physics & Dry-Run** | Offline collision/tabletop checks, `bringup.py ... --dry-run`, camera math, or dynamic `<freejoint/>` prop tasks | `Fr3DuoRobot(default_sim_config(), mode="sim", custom_spec=..., sim_physics=True)` in [fr3_duo_robot.py](../scripts/fr3_duo_robot.py) |
| **Interactive 3D Studio / Scene Builder** | Custom `<freejoint/>` props via `MjSpec`, live sliders, frame scrubbing | `build_fr3_duo_spec()` / `build_fr3_duo_mjcf()` in [fr3_model.py](../scripts/fr3_model.py) |

Both share the canonical model and camera specs in
[hardware_limits.md](hardware_limits.md).

## 2. Offline Simulation, Dynamic Props & JSONL Replay

1. **Menagerie cache & `MUJOCO_GL`:** `fr3_model.build_fr3_duo_mjcf(cfg)`
   auto-caches `mujoco_menagerie` (`franka_fr3_duo` + `robotiq_2f85`) in
   `$XDG_CACHE_HOME/mujoco_menagerie` (or `~/.cache/mujoco_menagerie`). Leave
   `MUJOCO_GL` unset on desktop Linux (`fr3_model` defaults to `egl`; set
   `osmesa` only if `libOSMesa` is installed). Pass `enable_depth=True` or
   `observe_scene(include_depth=True)` for aligned `float32` depth on
   `wrist_camera_{left,right}` only in both sim and live HW (matching real ZED
   Mini RGB-only head cameras and D405 RGB-D wrist cameras).
2. **Dynamic `<freejoint/>` physics (`custom_spec`, `sim_physics=True`,
   `step_sim`):** Build from
   `spec = build_fr3_duo_spec(cfg, include_arena=True, add_gravcomp=True)`, add
   `<freejoint/>` props to `spec.worldbody`, and pass
   `custom_spec=spec, sim_physics=True` to `Fr3DuoRobot(cfg, mode="sim", ...)`
   (or `fr3_repl_adapter.build_repl_config(...)` in
   [fr3_repl_adapter.py](../scripts/fr3_repl_adapter.py)). Both `custom_spec`
   and `sim_physics=True` raise `ValueError` outside `mode="sim"`.
   - `Fr3DuoRobot` compiles `custom_spec.compile()`, strips unnamed `<default>`
     wrappers on `mjcf_xml` (for `Fr3Session.planner()` compatibility), and
     masks non-robot/non-tabletop prop colliders on `Fr3DuoSafetyChecker`'s copy
     while keeping prop contacts active in `mj_model`.
   - With `sim_physics=True`, `Fr3DuoRobot` automatically enables
     `body_gravcomp = 1.0` on `left/` and `right/` robot bodies (matching real
     FR3 1 kHz gravity compensation while leaving user `<freejoint/>` props at
     `0.0`) and clears baked inter-arm `geom_gap`/`geom_margin` on `mj_model`
     (keeping full `30 mm` clearance margins on `Fr3DuoSafetyChecker`'s copy) so
     thin props (`< 30 mm`) grasp cleanly without a 15 mm dead-zone. It
     preserves initial `<freejoint/>` poses on init (`mj_forward`), drives arm
     splines via position actuators + chunked `mj_step`, detects physical
     Robotiq jaw stalls from driver joints (`obj_status=2`, realistic
     `current_ma`, actual `measured_pos_raw`), and populates base-frame
     `+w_env_on_robot` contact wrenches via `mujoco.mj_contactForce` so
     `move_cartesian_until_contact()` triggers on obstacle contact.
   - Call `robot.step_sim(duration_s=0.2)` (or REPL `step_sim(0.2)`) to advance
     physics in short `_camera_lock` chunks without starving background
     `EpisodeRecorder` threads, letting released/placed props settle under
     gravity (raises `RuntimeError` outside `mode="sim"`).

   ```python
   import mujoco
   from fr3_config import default_sim_config
   from fr3_duo_robot import Fr3DuoRobot
   from fr3_model import build_fr3_duo_spec

   cfg = default_sim_config()
   spec = build_fr3_duo_spec(cfg, include_arena=True, add_gravcomp=True)
   prop = spec.worldbody.add_body(
       name="cube", pos=[0.50, 0.0, cfg.z_table_m + 0.03]
   )
   prop.add_freejoint(name="cube_freejoint")
   prop.add_geom(
       name="cube_geom",
       type=mujoco.mjtGeom.mjGEOM_BOX,
       size=[0.025, 0.025, 0.025],
       mass=0.08,
       rgba=[0.9, 0.2, 0.2, 1.0],
   )

   with Fr3DuoRobot(
       cfg, mode="sim", enable_depth=True, custom_spec=spec, sim_physics=True
   ) as robot:
     robot.step_sim(0.2)  # settle props under gravity before observing
     obs = robot.observe_scene(include_depth=True)
   ```

3. **Per-thread GL renderers (`close_thread_renderer()`):** `Fr3DuoRobot`
   caches one offscreen `mujoco.Renderer` per thread under `_camera_lock`. Any
   worker thread calling `observe_scene()` should call
   `robot.close_thread_renderer()` on that same thread before exiting (as
   [fr3_repl_adapter.py](../scripts/fr3_repl_adapter.py) does on `obs_pool`) to
   release its EGL context cleanly. `Fr3DuoRobot.close()` closes only the
   calling thread's renderer and detaches `_mjr_context`/`_gl_context` on
   foreign-thread renderers so cross-thread GC avoids `EGL_BAD_ACCESS`.
4. **Sim-to-real parity:** `mode="sim"` matches real hardware sensing by
   default (`head_camera_{left,right}` are RGB-only with `has_depth=False`;
   `wrist_camera_{left,right}` stream aligned `float32` depth when enabled).
   Restrict perception/grasp logic to `obs.frames`, `obs.depths`, and Robotiq
   status (never privileged `mj_data.xpos`). Live HW applies D405 EEPROM
   intrinsics and ZED `SN<serial>.conf` rectification.
5. **Offline kinematic replay (`episode_frames.jsonl`):** Wrap runs in
   `with robot.record_episode(out_dir, fps=10.0) as rec:` (`R7`), then replay
   `state_16d` (`[0:7]` left, `[8:15]` right) in MuJoCo:

```python
import json, mujoco
from fr3_config import default_sim_config
from fr3_model import arm_joint_qpos_and_dof_addrs, build_fr3_duo_mjcf

model, _ = build_fr3_duo_mjcf(default_sim_config())
data = mujoco.MjData(model)
l_adr, _ = arm_joint_qpos_and_dof_addrs(model, "left")
r_adr, _ = arm_joint_qpos_and_dof_addrs(model, "right")
with mujoco.Renderer(model, height=360, width=640) as renderer:
  for line in open("logs/run_01/episode_frames.jsonl", encoding="utf-8"):
    s16 = json.loads(line)["state_16d"]
    data.qpos[l_adr], data.qpos[r_adr] = s16[0:7], s16[8:15]
    mujoco.mj_forward(model, data)
    renderer.update_scene(data, camera="head_camera_left")
    rgb = renderer.render()  # uint8 (360, 640, 3)
```

## 3. Canonical `MjSpec` Builder & Live MuJoCo Studio (`mujoco` Plugin)

When authoring interactive tabletop scenes or visual debugging workflows, load
**`mujoco-studio-sidecar`**, **`mujoco-studio`**, and **`mujoco-spec-editing`**
from the `mujoco` plugin.

* `fr3_model.build_fr3_duo_spec(config=None, *, menagerie_dir=None,
  include_arena=True, add_gravcomp=False)` builds a configurable `MjSpec` with
  `{left,right}/fr3_*`, tilted spine, 2F-85 grippers (`pinch_site`), arena, and
  calibrated cameras (keyframes are stripped; initialize joints from
  `fr3_model.DEFAULT_REST_POSE_RAD`). `build_fr3_duo_mjcf(...)` compiles
  `(MjModel, mjcf_xml)` and strips unnamed `<default>` wrappers for planners.

Publish `MjSpec` in `<workspace_dir>/sim_plugin.py` for Studio hot-reload:

```python
from fr3_model import build_fr3_duo_spec
from mujoco.studio import plugin as studio_plugin


class Fr3DuoSimPlugin(studio_plugin.SimPlugin):
  def on_load_model(self, event) -> bool:
    if event.path:
      return False
    spec = build_fr3_duo_spec(add_gravcomp=True)
    # Add tabletop props here with spec.worldbody.add_body(...)
    self.handle.set_model(spec)
    return True
```

Launch `<mujoco-studio-sidecar>/scripts/studiod.py --workspace_dir=<dir>` with
`skills/fr3-duo-control/scripts` on `PYTHONPATH`, then promote validated paths
to hardware via `Fr3DuoRobot(cfg, mode="hardware", dry_run=True)` under
`R1-R16` ([safety_rules.md](safety_rules.md)).
