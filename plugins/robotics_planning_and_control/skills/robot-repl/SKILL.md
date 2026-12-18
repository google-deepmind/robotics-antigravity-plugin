---
name: robot-repl
description: >-
  Persistent live Python REPL daemon for perceive-nudge robot control, live
  camera snaps, and safe park-before-close teardown. Use by default when
  driving physical or simulated robots (interactive or pre-script probing).
  Don't use for non-robotics REPLs, general servers, or pure offline code.
metadata:
  publisher: google
---

# Live Robot REPL ([`robot_repl.py`](scripts/robot_repl.py))

Keep robot buses, kinematics, and cameras live across turns (POSIX sockets with
peer-UID auth on Linux/macOS; authenticated loopback TCP on Windows) so you
perceive-nudge without reconnecting. Start arms at rest before launching `serve`.

## 1. Choose `robot-repl` vs. Staged `iteration`
- **Default (`robot-repl`)**: Interactive manipulation, recovery, and
  pre-script calibration/probing/pose-verification via live RGB (`read_file`);
  compose with `pick-and-place` (`grasp_helpers`) or `workspace-calibration`.
- **Staged ([`iteration`](../iteration/SKILL.md))**: Freeze verified scripts/audits after `stop`.

## 2. Lifecycle: Start Once, Stay Live, Stop Cleanly
1. Launch `serve` in background with the adapter, then `wait` until ready:
   ```bash
   python3 <skill_dir>/scripts/robot_repl.py serve --adapter <adapter.py> --socket .robot_repl.sock
   python3 <skill_dir>/scripts/robot_repl.py wait --socket .robot_repl.sock --timeout 15
   ```
2. Drive via `eval` (`--file`, `--code`, or stdin), `state`, and `snap` without `pkill`:
   ```bash
   python3 <skill_dir>/scripts/robot_repl.py snap --socket .robot_repl.sock --out view.jpg
   python3 <skill_dir>/scripts/robot_repl.py eval --socket .robot_repl.sock --code 'go("left", [0.32, -0.15, 0.14], speed=0.6)'
   python3 <skill_dir>/scripts/robot_repl.py eval --socket .robot_repl.sock --file step.py
   ```
3. Run `stop` when done (before other CLIs) to abort + run `park()`/`close()`:
   ```bash
   python3 <skill_dir>/scripts/robot_repl.py stop --socket .robot_repl.sock
   ```

## 3. Perceive-Nudge at Uncertainty Boundaries
- **Calibration scope**: Skip camera calibration and blind Z-probing when
  nudging visually (`snap` + `read_file`); measure `surface_z` visually in
  `robot-repl` (verify contact on camera) before freezing metric scripts.
- **Built-ins in `eval`**: `arms`, `home`, `ik_lock`, `sleep()`, `state()`,
  `move_q()`, `go(..., rot=None, q_seed=..., trim_iters=0)`, `grip()`,
  `nudge(arm, dx=0, dy=0, dz=0, *, rot=None, trim_iters=0)`, `both({...})`,
  `snap(..., tile=True, enhance=False)`, `crop()`, `park()`, `reset_ns()`.
  `go`/`nudge` need `fk`+`ik` (else `move_q`). `nudge` shifts `(dx,dy,dz)` m
  only; pass a `3x3` target `rot` matrix to `nudge()`/`go()` to rotate.
- **Grip & thermal**: `grip()` uses native units (`grip_open`/`grip_closed` in
  `state()`). Overheat blocks `move_q` & closing `grip`; open/`park()` allowed.
- **Done means measured**: Verify retention via `snap` after release/retreat.

## 4. Minimal Adapter Template (New or Custom Robots)
```python
from robot_repl import ArmAdapter, ReplConfig

def build_repl_config():
  return ReplConfig(
      arms={"arm": ArmAdapter(read_q=..., cmd_q=..., fk=..., ik=...,
                              read_grip=..., cmd_grip=..., close=...)},
      cameras={"top": lambda: grab_rgb()})
```
