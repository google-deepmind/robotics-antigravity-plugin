# Copyright 2026 Google LLC
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     https://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
"""Thin hardware drivers (lazy SDK imports) and coupled MuJoCo SimDriver.

Hardware drivers lazily import platform SDKs (`pylibfranka`, `trossen_arm`,
`i2rt`, `rclpy`) only when instantiated for live runs, so this module imports
cleanly with plain Python stdlib + numpy on any robot host.
"""

from __future__ import annotations

import abc
from collections.abc import Sequence
import contextlib
from dataclasses import dataclass
import math
import multiprocessing
import os
from pathlib import Path
import signal
import socket
import subprocess
import sys
import time
from typing import Any

import numpy as np
from specs import RobotSpec


@dataclass
class ArmState:
  """One instantaneous arm telemetry sample.

  Attributes:
    q: Measured joint positions in rad, shape (D,).
    dq: Measured joint velocities in rad/s, shape (D,).
    tau_j: Measured link/motor torque in Nm (or None if position-only).
    tau_j_d: Optional desired/residual/compensation torque in Nm.
    ft_wrench: Optional 6D wrist force/torque wrench [Fx,Fy,Fz,Tx,Ty,Tz].
  """

  q: np.ndarray
  dq: np.ndarray
  tau_j: np.ndarray | None = None
  tau_j_d: np.ndarray | None = None
  ft_wrench: np.ndarray | None = None


class RobotDriver(abc.ABC):
  """Minimal uniform interface for hardware and simulation drivers."""

  def __init__(self, spec: RobotSpec) -> None:
    self.spec = spec

  @abc.abstractmethod
  def probe(self) -> dict[str, Any]:
    """Zero-motion metadata probe of live controller/firmware state."""

  @abc.abstractmethod
  def activate(
      self, active_arms: Sequence[str], folded_arms: dict[str, np.ndarray]
  ) -> None:
    """Prepares arms for streaming control (zero jumps)."""

  @abc.abstractmethod
  def read_states(self, arms: Sequence[str]) -> dict[str, ArmState]:
    """Reads instantaneous state for requested arms."""

  @abc.abstractmethod
  def send_commands(
      self,
      cmds: dict[str, tuple[np.ndarray, np.ndarray, np.ndarray, bool]],
  ) -> None:
    """Sends per-arm (q_cmd, dq_cmd, ddq_cmd, ff_enabled) commands."""

  @abc.abstractmethod
  def idle(self) -> None:
    """Safely idles / disables active motion after smooth parking."""

  def close(self) -> None:
    """Releases hardware or simulator resources."""


# ---------------------------------------------------------------------------
# Thin Hardware Drivers (lazy SDK imports)
# ---------------------------------------------------------------------------


def _infer_fr3_mount_tilt(o_ddp_o: Sequence[float] | None) -> dict[str, Any]:
  """Infers mount orientation from base gravity vector O_ddP_O."""
  if o_ddp_o is None or len(o_ddp_o) < 3:
    return {"o_ddp_o": None, "tilt_deg": None}
  g = np.asarray(o_ddp_o[:3], dtype=np.float64)
  norm = float(np.linalg.norm(g))
  if norm < 1e-3:
    return {"o_ddp_o": g.tolist(), "tilt_deg": None}
  gn = g / norm
  tilt_deg = float(math.degrees(math.acos(np.clip(-gn[2], -1.0, 1.0))))
  return {
      "o_ddp_o": g.tolist(),
      "gravity_unit": gn.tolist(),
      "tilt_deg": round(tilt_deg, 3),
  }


def _infer_fr3_model_version(state: Any, model: Any) -> str:
  """Probes live firmware dynamics model ('fr3v2' vs 'fr3') without static XML."""
  for obj in (model, state):
    if obj is None:
      continue
    for attr in ("robot_model", "model_name", "firmware_version"):
      val = getattr(obj, attr, None)
      if val:
        s = str(val).lower()
        if "v2" in s or "duo" in s:
          return "fr3v2"
        if "fr3" in s:
          return "fr3"
  # Fallback: do not guess v1 vs v2 from non-zero gravity torques (both models
  # produce non-zero gravity vectors); report 'fr3_live_unknown' instead.
  return "fr3_live_unknown"


def _wait_for_elevated_release(
    driver_label: str, elevated: Sequence[str], close_hint: str
) -> None:
  """Guards teardown when a non-braked arm is elevated during a dry-run probe.

  On an interactive TTY, waits for Enter. On a non-interactive shell (e.g.
  agent subprocesses), holds in-process until SIGINT/SIGTERM so process exit
  does not silently drop holding torque mid-air.
  """
  print(
      f"\nWARNING: {driver_label} arm(s) {list(elevated)} were elevated during "
      f"dry-run probe; {close_hint} Support/park the arm before torque "
      "release.",
      file=sys.stderr,
      flush=True,
  )
  is_tty = (
      sys.stdin is not None
      and hasattr(sys.stdin, "isatty")
      and sys.stdin.isatty()
  )
  if is_tty:
    print(
        "Press Enter once the arm is supported/parked to release torque...",
        file=sys.stderr,
        flush=True,
    )
    try:
      sys.stdin.readline()
    except Exception:  # pylint: disable=broad-exception-caught
      pass
    return

  print(
      "Non-interactive shell detected: holding process open until "
      "SIGINT/SIGTERM so process exit does not drop the elevated arm. "
      "Support/park the arm, then send SIGINT/SIGTERM to release torque.",
      file=sys.stderr,
      flush=True,
  )
  released = {"flag": False}

  def _on_signal(_signum: int, _frame: Any) -> None:
    released["flag"] = True

  old_int = None
  old_term = None
  try:
    old_int = signal.getsignal(signal.SIGINT)
    old_term = signal.getsignal(signal.SIGTERM)
    signal.signal(signal.SIGINT, _on_signal)
    signal.signal(signal.SIGTERM, _on_signal)
    while not released["flag"]:
      time.sleep(0.05)
  except (ValueError, OSError):
    # Not in main thread; cannot install signal handlers.
    pass
  finally:
    if old_int is not None:
      try:
        signal.signal(signal.SIGINT, old_int)
      except (ValueError, OSError):
        pass
    if old_term is not None:
      try:
        signal.signal(signal.SIGTERM, old_term)
      except (ValueError, OSError):
        pass


def _fr3_rate_limit_step(
    q_cur: np.ndarray,
    dq_cur: np.ndarray,
    ddq_cur: np.ndarray,
    q_target: np.ndarray,
    dq_max: np.ndarray,
    ddq_max: np.ndarray,
    *,
    dq_ff: np.ndarray | None = None,
    dddq_max: float = 1000.0,
    dt: float = 0.001,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
  """Critically-damped 1 kHz FCI position rate limiter (matches fr3_safety.py)."""
  err = q_target - q_cur
  a_brake = 0.5 * ddq_max
  tau_settle = 0.025
  v_brake = np.sqrt(2.0 * a_brake * np.abs(err))
  v_fb = np.sign(err) * np.minimum(np.abs(err) / tau_settle, v_brake)
  dq_cmd = v_fb if dq_ff is None else (dq_ff + v_fb)

  jerk_raw = ((dq_cmd - dq_cur) / dt - ddq_cur) / dt
  jerk_lim = np.clip(jerk_raw, -dddq_max, dddq_max)
  acc_cmd = ddq_cur + jerk_lim * dt

  # libfranka-style velocity-ceiling safe acceleration scaling to prevent
  # jerk spikes when clamping against dq_max.
  ratio = dddq_max / np.maximum(ddq_max, 1e-6)
  safe_max_acc = np.minimum(ratio * (dq_max - dq_cur), ddq_max)
  safe_min_acc = np.maximum(ratio * (-dq_max - dq_cur), -ddq_max)
  acc_lim = np.clip(acc_cmd, safe_min_acc, safe_max_acc)
  dq_next = dq_cur + acc_lim * dt
  q_next = q_cur + dq_next * dt
  return q_next, dq_next, acc_lim


def _buf_lock(buf: Any) -> Any:
  return (
      buf.get_lock() if hasattr(buf, "get_lock") else contextlib.nullcontext()
  )


def _fr3_1khz_worker_loop(
    ctrl: Any,
    pf: Any,
    mode: str,
    kp: np.ndarray,
    dq_max: np.ndarray,
    ddq_max: np.ndarray,
    tau_max: np.ndarray,
    state_buf: Any,
    has_state: Any,
    target_buf: Any,
    has_target: Any,
    stop_ev: Any,
) -> None:
  """Runs the 1 kHz readOnce/writeOnce loop anchored to `q_d` with rate limits."""
  kd = 2.0 * np.sqrt(kp) * 0.7
  q_cmd_cur: np.ndarray | None = None
  dq_cmd_cur = np.zeros(7, dtype=np.float64)
  ddq_cmd_cur = np.zeros(7, dtype=np.float64)
  stop_ramp_ticks = 0
  while True:
    st_raw = ctrl.readOnce()[0]
    q_meas = np.asarray(getattr(st_raw, "q"), dtype=np.float64)
    dq_meas = np.asarray(getattr(st_raw, "dq", np.zeros(7)), dtype=np.float64)
    tau_j = np.asarray(getattr(st_raw, "tau_J", np.zeros(7)), dtype=np.float64)
    tau_j_d = np.asarray(
        getattr(st_raw, "tau_J_d", np.zeros(7)), dtype=np.float64
    )
    if q_cmd_cur is None:
      # Anchor initial command to FCI's desired pose q_d (not measured q) to
      # avoid a 1 ms step equal to compliant tracking lag.
      raw_qd = getattr(st_raw, "q_d", None)
      if raw_qd is not None:
        qd_arr = np.asarray(raw_qd, dtype=np.float64)
        q_cmd_cur = (
            qd_arr.copy() if np.all(np.isfinite(qd_arr)) else q_meas.copy()
        )
      else:
        q_cmd_cur = q_meas.copy()

    # Atomically publish latest 1 kHz state into shared buffer (28 doubles).
    with _buf_lock(state_buf):
      state_buf[0:7] = q_meas
      state_buf[7:14] = dq_meas
      state_buf[14:21] = tau_j
      state_buf[21:28] = tau_j_d
    has_state.value = 1

    if stop_ev.is_set():
      if (
          mode != "torque"
          and float(np.max(np.abs(dq_cmd_cur))) > 1e-3
          and stop_ramp_ticks < 2000
      ):
        stop_ramp_ticks += 1
        q_cmd_cur, dq_cmd_cur, ddq_cmd_cur = _fr3_rate_limit_step(
            q_cmd_cur,
            dq_cmd_cur,
            ddq_cmd_cur,
            q_cmd_cur,
            dq_max,
            ddq_max,
            dq_ff=np.zeros(7, dtype=np.float64),
        )
        ctrl.writeOnce(pf.JointPositions(q_cmd_cur.tolist()))
        continue
      if mode == "torque":
        cmd = pf.Torques([0.0] * 7)
      else:
        cmd = pf.JointPositions(q_cmd_cur.tolist())
      cmd.motion_finished = True
      ctrl.writeOnce(cmd)
      break

    if has_target.value:
      with _buf_lock(target_buf):
        q_goal = np.asarray(target_buf[0:7], dtype=np.float64)
        dq_goal = np.asarray(target_buf[7:14], dtype=np.float64)
      q_cmd_cur, dq_cmd_cur, ddq_cmd_cur = _fr3_rate_limit_step(
          q_cmd_cur,
          dq_cmd_cur,
          ddq_cmd_cur,
          q_goal,
          dq_max,
          ddq_max,
          dq_ff=dq_goal,
      )
    else:
      dq_goal = np.zeros(7, dtype=np.float64)

    if mode == "torque":
      tau = np.clip(
          kp * (q_cmd_cur - q_meas) + kd * (dq_goal - dq_meas),
          -tau_max,
          tau_max,
      )
      ctrl.writeOnce(pf.Torques(tau.tolist()))
    else:
      ctrl.writeOnce(pf.JointPositions(q_cmd_cur.tolist()))


def _fr3_1khz_process_worker(
    ip: str,
    mode: str,
    kp_list: list[float],
    dq_max_list: list[float],
    ddq_max_list: list[float],
    tau_max_list: list[float],
    state_buf: Any,
    has_state: Any,
    target_buf: Any,
    has_target: Any,
    stop_ev: Any,
    err_queue: Any,
) -> None:
  """Child-process entry point giving each FR3 arm its own Python GIL."""
  rob = None
  try:
    import pylibfranka  # pylint: disable=g-import-not-at-top

    rt = getattr(pylibfranka, "RealtimeConfig", None)
    rob = (
        pylibfranka.Robot(ip, rt.kIgnore)
        if rt is not None and hasattr(rt, "kIgnore")
        else pylibfranka.Robot(ip)
    )
    if hasattr(rob, "set_joint_impedance"):
      rob.set_joint_impedance(kp_list)
    if mode == "torque" and hasattr(rob, "start_torque_control"):
      ctrl = rob.start_torque_control()
    else:
      ctrl = rob.start_joint_position_control(
          pylibfranka.ControllerMode.JointImpedance
      )
      mode = "position"
    _fr3_1khz_worker_loop(
        ctrl,
        pylibfranka,
        mode,
        np.asarray(kp_list, dtype=np.float64),
        np.asarray(dq_max_list, dtype=np.float64),
        np.asarray(ddq_max_list, dtype=np.float64),
        np.asarray(tau_max_list, dtype=np.float64),
        state_buf,
        has_state,
        target_buf,
        has_target,
        stop_ev,
    )
  except Exception as exc:  # pylint: disable=broad-exception-caught
    try:
      err_queue.put_nowait(f"{exc.__class__.__name__}: {exc}")
    except Exception:  # pylint: disable=broad-exception-caught
      pass
  finally:
    if rob is not None and callable(getattr(rob, "stop", None)):
      try:
        rob.stop()
      except Exception:  # pylint: disable=broad-exception-caught
        pass


class Fr3DuoDriver(RobotDriver):
  """Thin pylibfranka driver for 7-DOF bimanual FR3 Duo.

  Probes live firmware dynamics model (fr3 v1 vs fr3v2), configured payload /
  CoM / inertia, and mount orientation directly from the robot before motion.
  """

  def __init__(
      self,
      spec: RobotSpec,
      *,
      arm_ips: dict[str, str] | None = None,
      active_arms: Sequence[str] | None = None,
      control_mode: str = "position",
      robot_factory: Any = None,
      sdk_module: Any = None,
  ) -> None:
    super().__init__(spec)
    defaults = {"left": "172.16.0.2", "right": "172.16.1.2"}
    self.arm_ips = {**defaults, **(arm_ips or {})}
    self._active_arms = (
        tuple(active_arms) if active_arms is not None else spec.arm_names()
    )
    self.control_mode = control_mode
    self._robot_factory = robot_factory
    self._pf_mod = sdk_module
    self._robots: dict[str, Any] = {}
    self._controls: dict[str, Any] = {}
    self._active_mode: dict[str, str] = {}
    self._last_state: dict[str, ArmState] = {}
    # Per-arm 1 kHz child processes on live pylibfranka sessions so each arm
    # owns its own Python GIL and never trips communication_constraints_violation.
    self._worker_procs: dict[str, Any] = {}
    self._worker_stops: dict[str, Any] = {}
    self._worker_state_bufs: dict[str, Any] = {}
    self._worker_has_state: dict[str, Any] = {}
    self._worker_target_bufs: dict[str, Any] = {}
    self._worker_has_target: dict[str, Any] = {}
    self._worker_err_queues: dict[str, Any] = {}

  def _sdk(self) -> Any:
    if self._pf_mod is None:
      import pylibfranka  # pylint: disable=g-import-not-at-top

      self._pf_mod = pylibfranka
    return self._pf_mod

  def _connect(self, arm: str) -> Any:
    if arm in self._robots:
      return self._robots[arm]
    ip = self.arm_ips[arm]
    if self._robot_factory is not None:
      rob = self._robot_factory(ip)
    else:
      pf = self._sdk()
      rt = getattr(pf, "RealtimeConfig", None)
      rob = (
          pf.Robot(ip, rt.kIgnore)
          if rt is not None and hasattr(rt, "kIgnore")
          else pf.Robot(ip)
      )
    self._robots[arm] = rob
    return rob

  def probe(self) -> dict[str, Any]:
    info: dict[str, Any] = {"driver": "fr3_duo", "arms": {}}
    for arm in self._active_arms:
      rob = self._connect(arm)
      st = rob.read_once()
      model = rob.load_model() if hasattr(rob, "load_model") else None
      fw_model = _infer_fr3_model_version(st, model)
      # libfranka's RobotState does not expose K_theta; activate() programs
      # self.spec.arms[arm].kp via set_joint_impedance().
      kp_vec = self.spec.arms[arm].kp.tolist()
      kd_vec = (
          2.0 * np.sqrt(np.asarray(kp_vec, dtype=np.float64)) * 0.7
      ).tolist()
      info["arms"][arm] = {
          "ip": self.arm_ips.get(arm, ""),
          "firmware_dynamics_model": fw_model,
          "use_gravity_comp": True,
          "gravity_comp_factor": 1.0,
          "kp": kp_vec,
          "kd": kd_vec,
          "kp_source": "commanded_spec_impedance",
          "q_init": [float(x) for x in getattr(st, "q", [0.0] * 7)],
          "robot_mode": str(getattr(st, "robot_mode", "")),
          "payload": {
              "m_ee": getattr(st, "m_ee", None),
              "m_load": getattr(st, "m_load", None),
              "m_total": getattr(st, "m_total", None),
              "F_x_Cee": _opt_list(getattr(st, "F_x_Cee", None)),
              "F_x_Cload": _opt_list(getattr(st, "F_x_Cload", None)),
              "I_ee": _opt_list(getattr(st, "I_ee", None)),
              "I_load": _opt_list(getattr(st, "I_load", None)),
              "F_T_EE": _opt_list(getattr(st, "F_T_EE", None)),
          },
          "mount": _infer_fr3_mount_tilt(getattr(st, "O_ddP_O", None)),
      }
    return info

  def _check_worker_error(self, arm: str) -> None:
    q = self._worker_err_queues.get(arm)
    if q is not None:
      try:
        msg = q.get_nowait()
      except Exception:  # pylint: disable=broad-exception-caught
        msg = None
      if msg:
        raise RuntimeError(f"FR3 {arm} 1 kHz FCI error: {msg}")

  def activate(
      self, active_arms: Sequence[str], folded_arms: dict[str, np.ndarray]
  ) -> None:
    del folded_arms
    if self._robot_factory is None:
      # Release any probe-only Robot handles so each child process can claim
      # its own exclusive FCI session without Python GIL contention.
      for rob in self._robots.values():
        for fn_name in ("stop", "close", "disconnect"):
          fn = getattr(rob, fn_name, None)
          if callable(fn):
            try:
              fn()
            except Exception:  # pylint: disable=broad-exception-caught
              pass
      self._robots.clear()
      ctx = multiprocessing.get_context("spawn")
      for arm in active_arms:
        arm_spec = self.spec.arms[arm]
        state_buf = ctx.Array("d", 28, lock=True)
        has_state = ctx.Value("i", 0, lock=True)
        target_buf = ctx.Array("d", 14, lock=True)
        has_target = ctx.Value("i", 0, lock=True)
        stop_ev = ctx.Event()
        err_q = ctx.Queue(maxsize=4)
        proc = ctx.Process(
            target=_fr3_1khz_process_worker,
            args=(
                self.arm_ips[arm],
                self.control_mode,
                arm_spec.kp.tolist(),
                arm_spec.dq_max.tolist(),
                arm_spec.ddq_max.tolist(),
                arm_spec.tau_max.tolist(),
                state_buf,
                has_state,
                target_buf,
                has_target,
                stop_ev,
                err_q,
            ),
            name=f"fr3_1khz_{arm}",
            daemon=True,
        )
        self._worker_procs[arm] = proc
        self._worker_stops[arm] = stop_ev
        self._worker_state_bufs[arm] = state_buf
        self._worker_has_state[arm] = has_state
        self._worker_target_bufs[arm] = target_buf
        self._worker_has_target[arm] = has_target
        self._worker_err_queues[arm] = err_q
        proc.start()
        t0 = time.perf_counter()
        while time.perf_counter() - t0 < 3.0:
          self._check_worker_error(arm)
          if has_state.value:
            break
          if not proc.is_alive():
            self._check_worker_error(arm)
            raise RuntimeError(f"FR3 {arm} 1 kHz worker exited during activate")
          time.sleep(0.005)
        self._check_worker_error(arm)
        if not has_state.value:
          raise RuntimeError(f"FR3 {arm}: timed out waiting for 1 kHz state")
      return

    pf = self._sdk()
    for arm in active_arms:
      rob = self._connect(arm)
      if hasattr(rob, "set_joint_impedance"):
        rob.set_joint_impedance(self.spec.arms[arm].kp.tolist())
      if self.control_mode == "torque" and hasattr(rob, "start_torque_control"):
        ctrl = rob.start_torque_control()
        mode = "torque"
      else:
        ctrl = rob.start_joint_position_control(
            pf.ControllerMode.JointImpedance
        )
        mode = "position"
      self._controls[arm] = ctrl
      self._active_mode[arm] = mode

  def read_states(self, arms: Sequence[str]) -> dict[str, ArmState]:
    out: dict[str, ArmState] = {}
    for arm in arms:
      if arm in self._worker_procs:
        self._check_worker_error(arm)
        if not self._worker_has_state[arm].value:
          raise RuntimeError(f"FR3 {arm}: no 1 kHz state available yet")
        buf = self._worker_state_bufs[arm]
        with buf.get_lock():
          arr = np.asarray(buf[:], dtype=np.float64)
        st_cached = ArmState(
            q=arr[0:7].copy(),
            dq=arr[7:14].copy(),
            tau_j=arr[14:21].copy(),
            tau_j_d=arr[21:28].copy(),
        )
        self._last_state[arm] = st_cached
        out[arm] = st_cached
        continue
      rob = self._connect(arm)
      ctrl = self._controls.get(arm)
      st = (
          ctrl.readOnce()[0]
          if ctrl is not None and hasattr(ctrl, "readOnce")
          else rob.read_once()
      )
      out[arm] = ArmState(
          q=np.asarray(getattr(st, "q"), dtype=np.float64),
          dq=np.asarray(getattr(st, "dq", np.zeros(7)), dtype=np.float64),
          tau_j=np.asarray(getattr(st, "tau_J", np.zeros(7)), dtype=np.float64),
          tau_j_d=np.asarray(
              getattr(st, "tau_J_d", np.zeros(7)), dtype=np.float64
          ),
      )
      self._last_state[arm] = out[arm]
    return out

  def send_commands(
      self,
      cmds: dict[str, tuple[np.ndarray, np.ndarray, np.ndarray, bool]],
  ) -> None:
    for arm, (q_cmd, dq_cmd, _, _) in cmds.items():
      if arm in self._worker_procs:
        self._check_worker_error(arm)
        tbuf = self._worker_target_bufs[arm]
        with tbuf.get_lock():
          tbuf[0:7] = np.asarray(q_cmd, dtype=np.float64).tolist()
          tbuf[7:14] = np.asarray(dq_cmd, dtype=np.float64).tolist()
        self._worker_has_target[arm].value = 1
        continue
      pf = self._sdk()
      ctrl = self._controls.get(arm)
      if ctrl is None or not hasattr(ctrl, "writeOnce"):
        continue
      mode = self._active_mode.get(arm, "position")
      st = self._last_state.get(arm)
      if mode == "torque" and st is not None:
        kp = self.spec.arms[arm].kp
        kd = 2.0 * np.sqrt(kp) * 0.7
        tau = np.clip(
            kp * (q_cmd - st.q) + kd * (dq_cmd - st.dq),
            -self.spec.arms[arm].tau_max,
            self.spec.arms[arm].tau_max,
        )
        ctrl.writeOnce(pf.Torques(tau.tolist()))
      else:
        ctrl.writeOnce(pf.JointPositions(q_cmd.tolist()))

  def idle(self) -> None:
    # Stop 1 kHz child processes cleanly so motion_finished=True is sent at
    # q_cmd_cur on a fresh readOnce() packet.
    for stop_ev in list(self._worker_stops.values()):
      stop_ev.set()
    for proc in list(self._worker_procs.values()):
      proc.join(timeout=2.0)
      if proc.is_alive():
        proc.terminate()
        proc.join(timeout=1.0)
    self._worker_procs.clear()
    self._worker_stops.clear()
    self._worker_state_bufs.clear()
    self._worker_has_state.clear()
    self._worker_target_bufs.clear()
    self._worker_has_target.clear()
    self._worker_err_queues.clear()

    for arm, ctrl in list(self._controls.items()):
      if self._robot_factory is not None:
        try:
          if hasattr(ctrl, "writeOnce") and self._pf_mod is not None:
            mode = self._active_mode.get(arm, "position")
            st = self._last_state.get(arm)
            if mode == "torque":
              cmd = self._pf_mod.Torques([0.0] * 7)
            else:
              q_hold = (
                  st.q.tolist()
                  if st is not None
                  else self.spec.arms[arm].park_q.tolist()
              )
              cmd = self._pf_mod.JointPositions(q_hold)
            cmd.motion_finished = True
            ctrl.writeOnce(cmd)
        except Exception:  # pylint: disable=broad-exception-caught
          pass
      rob = self._robots.get(arm)
      if rob is not None and callable(getattr(rob, "stop", None)):
        try:
          rob.stop()
        except Exception:  # pylint: disable=broad-exception-caught
          pass
    self._controls.clear()
    self._active_mode.clear()

  def close(self) -> None:
    self.idle()
    for rob in self._robots.values():
      for fn_name in ("stop", "close", "disconnect"):
        fn = getattr(rob, fn_name, None)
        if callable(fn):
          try:
            fn()
          except Exception:  # pylint: disable=broad-exception-caught
            pass
    self._robots.clear()


class TrossenWxaiDriver(RobotDriver):
  """Thin trossen_arm driver for 6-DOF facing bimanual WXAI.

  Enforces single-arm streaming with 4x sub-interpolated 400 Hz commands
  (`goal_time=0.0`, vel/acc feedforward toggleable for the `feedback_only`
  stage),
  while reading motor effort and residual `external_effort`.
  """

  def __init__(
      self,
      spec: RobotSpec,
      *,
      arm_ips: dict[str, str] | None = None,
      active_arms: Sequence[str] | None = None,
      effort_mode: str = "motor",
      driver_factory: Any = None,
  ) -> None:
    super().__init__(spec)
    defaults = {"left": "192.168.1.2", "right": "192.168.1.3"}
    self.arm_ips = {**defaults, **(arm_ips or {})}
    self._active_arms = (
        tuple(active_arms) if active_arms is not None else spec.arm_names()
    )
    self.effort_mode = effort_mode
    self._driver_factory = driver_factory
    self._drivers: dict[str, Any] = {}
    self._activated_arms: set[str] = set()
    self._probed_elevated: dict[str, bool] = {}
    self._prev_cmd: dict[str, tuple[np.ndarray, np.ndarray, np.ndarray]] = {}
    self._gripper_hold: dict[str, float] = {}
    self._ta_mod: Any = None

  def _preflight_tcp_check(self, arm: str, ip: str, port: int = 50001) -> None:
    """Fails fast (<0.5s) if a Trossen controller IP is unreachable."""
    try:
      with socket.create_connection((ip, port), timeout=0.4):
        return
    except OSError as exc:
      neighbors: list[str] = []
      try:
        out = subprocess.run(
            ["ip", "neigh"],
            capture_output=True,
            text=True,
            timeout=1.0,
            check=False,
        ).stdout
        for line in out.splitlines():
          parts = line.split()
          if (
              len(parts) >= 4
              and parts[0].startswith("192.168.")
              and "FAILED" not in parts
          ):
            neighbors.append(parts[0])
      except OSError:
        pass
      hint = (
          f" Reachable/known 192.168.x.x neighbors on this host: {neighbors}."
          if neighbors
          else ""
      )
      raise RuntimeError(
          f"Trossen {arm!r} arm controller not reachable at {ip}:{port} "
          f"({exc}). Pass --left_ip / --right_ip for your bench (do not rely "
          f"on factory defaults 192.168.1.2 / 192.168.1.3).{hint}"
      ) from exc

  def _connect(self, arm: str) -> Any:
    if arm in self._drivers:
      return self._drivers[arm]
    if self._driver_factory is not None:
      drv = self._driver_factory(arm, self.arm_ips[arm])
    else:
      ip = self.arm_ips[arm]
      self._preflight_tcp_check(arm, ip)
      import trossen_arm  # pylint: disable=g-import-not-at-top

      self._ta_mod = trossen_arm
      drv = trossen_arm.TrossenArmDriver()
      drv.configure(
          trossen_arm.Model.wxai_v0,
          trossen_arm.StandardEndEffector.wxai_v0_follower,
          ip,
          False,
      )
    self._drivers[arm] = drv
    return drv

  def probe(self) -> dict[str, Any]:
    info: dict[str, Any] = {
        "driver": "trossen_wxai",
        "effort_mode": self.effort_mode,
        "sub_interp": self.spec.sub_interp,
        "stream_hz": self.spec.cmd_hz * self.spec.sub_interp,
        "arms": {},
    }
    for arm in self._active_arms:
      drv = self._connect(arm)
      pos = list(drv.get_all_positions())
      q_init = np.asarray(pos[:6], dtype=np.float64)
      ref_q = (
          self.spec.arms[arm].folded_q
          if self.spec.arms[arm].folded_q is not None
          else self.spec.arms[arm].park_q
      )
      self._probed_elevated[arm] = float(np.max(np.abs(q_init - ref_q))) > 0.25
      info["arms"][arm] = {
          "ip": self.arm_ips.get(arm, ""),
          "q_init": [float(x) for x in pos[:6]],
          "gripper_init": float(pos[6]) if len(pos) > 6 else 0.0,
          "controller_version": (
              str(drv.get_controller_version())
              if hasattr(drv, "get_controller_version")
              else ""
          ),
          "driver_version": (
              str(drv.get_driver_version())
              if hasattr(drv, "get_driver_version")
              else ""
          ),
          "error_info": (
              str(drv.get_error_information())
              if hasattr(drv, "get_error_information")
              else ""
          ),
          "modes": (
              [str(m) for m in drv.get_modes()]
              if hasattr(drv, "get_modes")
              else []
          ),
          "effort_corrections": _opt_list(
              drv.get_effort_corrections()
              if hasattr(drv, "get_effort_corrections")
              else None
          ),
          "friction_viscous": _opt_list(
              drv.get_friction_viscous_coefs()
              if hasattr(drv, "get_friction_viscous_coefs")
              else None
          ),
          "friction_constant_terms": _opt_list(
              drv.get_friction_constant_terms()
              if hasattr(drv, "get_friction_constant_terms")
              else None
          ),
          "friction_coulomb": _opt_list(
              drv.get_friction_coulomb_coefs()
              if hasattr(drv, "get_friction_coulomb_coefs")
              else None
          ),
      }
    return info

  def activate(
      self, active_arms: Sequence[str], folded_arms: dict[str, np.ndarray]
  ) -> None:
    if len(active_arms) != 1:
      raise ValueError("trossen_wxai requires exactly one active arm.")
    # Verify every opposite arm is folded BEFORE enabling active-arm motion.
    for folded, target_q in folded_arms.items():
      f_drv = self._connect(folded)
      f_pos = np.asarray(f_drv.get_all_positions()[:6], dtype=np.float64)
      is_elevated = float(np.max(np.abs(f_pos - target_q))) > 0.25
      self._probed_elevated[folded] = is_elevated
      if is_elevated:
        raise RuntimeError(
            f"Opposite arm {folded!r} is not folded before single-arm run."
        )
    for arm in active_arms:
      drv = self._connect(arm)
      pos = list(drv.get_all_positions())
      self._gripper_hold[arm] = float(pos[6]) if len(pos) > 6 else 0.02
      self._prev_cmd[arm] = (
          np.asarray(pos[:6], dtype=np.float64),
          np.zeros(6, dtype=np.float64),
          np.zeros(6, dtype=np.float64),
      )
      mode_pos = (
          self._ta_mod.Mode.position if self._ta_mod is not None else "position"
      )
      drv.set_arm_modes(mode_pos)
      self._activated_arms.add(arm)

  def read_states(self, arms: Sequence[str]) -> dict[str, ArmState]:
    out: dict[str, ArmState] = {}
    for arm in arms:
      drv = self._connect(arm)
      q = np.asarray(drv.get_all_positions()[:6], dtype=np.float64)
      ref_q = (
          self.spec.arms[arm].folded_q
          if self.spec.arms[arm].folded_q is not None
          else self.spec.arms[arm].park_q
      )
      self._probed_elevated[arm] = float(np.max(np.abs(q - ref_q))) > 0.25
      dq = np.asarray(drv.get_all_velocities()[:6], dtype=np.float64)
      eff = np.asarray(drv.get_all_efforts()[:6], dtype=np.float64)
      ext = (
          np.asarray(drv.get_all_external_efforts()[:6], dtype=np.float64)
          if hasattr(drv, "get_all_external_efforts")
          else np.zeros(6, dtype=np.float64)
      )
      tau_primary = ext if self.effort_mode == "external" else eff
      tau_secondary = eff if self.effort_mode == "external" else ext
      out[arm] = ArmState(q=q, dq=dq, tau_j=tau_primary, tau_j_d=tau_secondary)
    return out

  def send_commands(
      self,
      cmds: dict[str, tuple[np.ndarray, np.ndarray, np.ndarray, bool]],
  ) -> None:
    sub = max(1, int(self.spec.sub_interp))
    sub_dt = (1.0 / self.spec.cmd_hz) / sub
    for arm, (q_cmd, dq_cmd, ddq_cmd, ff_enabled) in cmds.items():
      drv = self._connect(arm)
      q_prev, dq_prev, ddq_prev = self._prev_cmd.get(
          arm, (q_cmd, dq_cmd, ddq_cmd)
      )
      for s in range(1, sub + 1):
        alpha = s / sub
        qs = (1.0 - alpha) * q_prev + alpha * q_cmd
        dqs = (
            (1.0 - alpha) * dq_prev + alpha * dq_cmd
            if ff_enabled
            else np.zeros_like(dq_cmd)
        )
        ddqs = (
            (1.0 - alpha) * ddq_prev + alpha * ddq_cmd
            if ff_enabled
            else np.zeros_like(ddq_cmd)
        )
        drv.set_arm_positions(
            qs.tolist(),
            goal_time=0.0,
            blocking=False,
            goal_feedforward_velocities=dqs.tolist(),
            goal_feedforward_accelerations=ddqs.tolist(),
        )
        if s < sub and self._driver_factory is None:
          time.sleep(sub_dt * 0.85)
      self._prev_cmd[arm] = (q_cmd.copy(), dq_cmd.copy(), ddq_cmd.copy())

  def idle(self) -> None:
    mode_idle = self._ta_mod.Mode.idle if self._ta_mod is not None else "idle"
    for arm in list(self._activated_arms):
      drv = self._drivers.get(arm)
      if drv is not None and hasattr(drv, "set_all_modes"):
        try:
          drv.set_all_modes(mode_idle)
        except Exception:  # pylint: disable=broad-exception-caught
          pass
      # Arm has been explicitly idled (after park or operator-confirmed release),
      # so close() must not falsely treat it as an unparked dry-run probe.
      self._probed_elevated.pop(arm, None)
    self._activated_arms.clear()

  def close(self) -> None:
    # Only idle arms that were actively engaged (never drop holding torque on
    # probe-only dry-run connections without operator release).
    if self._activated_arms:
      self.idle()
    elevated = [
        a
        for a, v in self._probed_elevated.items()
        if v and a not in self._activated_arms
    ]
    if self._driver_factory is None and elevated:
      _wait_for_elevated_release(
          "Trossen WXAI",
          elevated,
          "TrossenArmDriver.cleanup() switches arms to Mode.idle.",
      )
    for drv in self._drivers.values():
      if hasattr(drv, "cleanup"):
        try:
          drv.cleanup()
        except Exception:  # pylint: disable=broad-exception-caught
          pass
    self._drivers.clear()
    self._probed_elevated.clear()


class YamDriver(RobotDriver):
  """Thin i2rt CAN driver for 6-DOF bimanual YAM (100 Hz position-only).

  Records active use_gravity_comp / gravity_comp_factor / kp / kd and guards
  the first command against large jumps.
  """

  def __init__(
      self,
      spec: RobotSpec,
      *,
      channels: dict[str, str] | None = None,
      active_arms: Sequence[str] | None = None,
      arm_type: str | None = None,
      gripper_type: str | None = None,
      robot_factory: Any = None,
  ) -> None:
    super().__init__(spec)
    self.channels = channels or {"left": "can_left", "right": "can_right"}
    self._active_arms = (
        tuple(active_arms) if active_arms is not None else spec.arm_names()
    )
    self.arm_type = arm_type or ("yam_pro" if spec.name == "yam_pro" else "yam")
    self.gripper_type = gripper_type or "linear_4310"
    self._robot_factory = robot_factory
    self._robots: dict[str, Any] = {}
    self._activated_arms: set[str] = set()
    self._probed_elevated: dict[str, bool] = {}
    self._first_cmd_sent: dict[str, bool] = {}
    self._gripper_pos: dict[str, float] = {}

  def _connect(self, arm: str) -> Any:
    if arm in self._robots:
      return self._robots[arm]
    ch = self.channels[arm]
    if self._robot_factory is not None:
      rob = self._robot_factory(ch)
    else:
      import inspect  # pylint: disable=g-import-not-at-top
      from i2rt.robots.get_robot import get_yam_robot  # pylint: disable=g-import-not-at-top

      yam_kwargs: dict[str, Any] = {
          "channel": ch,
          "zero_gravity_mode": False,
      }
      try:
        sig_params = inspect.signature(get_yam_robot).parameters
      except (TypeError, ValueError):
        sig_params = {}
      if "arm_type" in sig_params or "gripper_type" in sig_params:
        from i2rt.robots.utils import ArmType, GripperType  # pylint: disable=g-import-not-at-top

        if "arm_type" in sig_params:
          try:
            yam_kwargs["arm_type"] = ArmType(self.arm_type.strip().lower())
          except ValueError as exc:
            valid = [e.value for e in ArmType]
            raise ValueError(
                f"Invalid --arm_type {self.arm_type!r}; valid values: {valid}"
            ) from exc
        if "gripper_type" in sig_params:
          try:
            yam_kwargs["gripper_type"] = GripperType(
                self.gripper_type.strip().lower()
            )
          except ValueError as exc:
            valid = [e.value for e in GripperType]
            raise ValueError(
                f"Invalid --gripper_type {self.gripper_type!r}; valid values:"
                f" {valid}"
            ) from exc
      # Skip gripper auto-calibration so zero-motion probes never move hardware.
      if "gripper_limits_override" in sig_params:
        yam_kwargs["gripper_limits_override"] = np.array([0.0, 1.0])
      if "gripper_kp" in sig_params:
        yam_kwargs["gripper_kp"] = 0.5
      if "gripper_kd" in sig_params:
        yam_kwargs["gripper_kd"] = 0.1
      rob = get_yam_robot(**yam_kwargs)
    self._robots[arm] = rob
    self._first_cmd_sent[arm] = False
    return rob

  def probe(self) -> dict[str, Any]:
    info: dict[str, Any] = {"driver": self.spec.name, "arms": {}}
    for arm in self._active_arms:
      rob = self._connect(arm)
      rinfo = rob.get_robot_info() if hasattr(rob, "get_robot_info") else {}
      obs = rob.get_observations()
      q = np.asarray(obs["joint_pos"], dtype=np.float64)[:6]
      park_q = self.spec.arms[arm].park_q
      self._probed_elevated[arm] = float(np.max(np.abs(q - park_q))) > 0.25
      info["arms"][arm] = {
          "channel": self.channels.get(arm, ""),
          "q_init": q.tolist(),
          "use_gravity_comp": bool(
              rinfo.get(
                  "use_gravity_comp", getattr(rob, "use_gravity_comp", True)
              )
          ),
          "gravity_comp_factor": _opt_list(
              rinfo.get(
                  "gravity_comp_factor",
                  getattr(rob, "gravity_comp_factor", None),
              )
          ),
          "kp": _opt_list(rinfo.get("kp", getattr(rob, "kp", None))),
          "kd": _opt_list(rinfo.get("kd", getattr(rob, "kd", None))),
          "arm_type": str(rinfo.get("arm_type", "")),
          "gripper_type": str(rinfo.get("gripper_type", "")),
      }
    return info

  def activate(
      self, active_arms: Sequence[str], folded_arms: dict[str, np.ndarray]
  ) -> None:
    del folded_arms
    for arm in active_arms:
      rob = self._connect(arm)
      obs = rob.get_observations()
      raw_grip = float(obs["gripper_pos"][0]) if "gripper_pos" in obs else 0.5
      self._gripper_pos[arm] = float(np.clip(raw_grip, 0.0, 1.0))
      self._first_cmd_sent[arm] = False
      self._activated_arms.add(arm)

  def read_states(self, arms: Sequence[str]) -> dict[str, ArmState]:
    out: dict[str, ArmState] = {}
    for arm in arms:
      rob = self._connect(arm)
      obs = rob.get_observations()
      q = np.asarray(obs["joint_pos"], dtype=np.float64)[:6]
      park_q = self.spec.arms[arm].park_q
      self._probed_elevated[arm] = float(np.max(np.abs(q - park_q))) > 0.25
      dq = np.asarray(obs.get("joint_vel", np.zeros(6)), dtype=np.float64)[:6]
      eff = (
          np.asarray(obs["joint_eff"], dtype=np.float64)[:6]
          if "joint_eff" in obs
          else None
      )
      out[arm] = ArmState(q=q, dq=dq, tau_j=eff)
    return out

  def send_commands(
      self,
      cmds: dict[str, tuple[np.ndarray, np.ndarray, np.ndarray, bool]],
  ) -> None:
    for arm, (q_cmd, _dq, _ddq, _ff) in cmds.items():
      rob = self._connect(arm)
      if not self._first_cmd_sent.get(arm, False):
        q_now = np.asarray(
            rob.get_observations()["joint_pos"], dtype=np.float64
        )[:6]
        jump = float(np.max(np.abs(q_cmd - q_now)))
        if jump > self.spec.max_first_cmd_jump_rad:
          raise RuntimeError(
              f"YAM {arm}: first command jump {jump:.3f} rad > guard "
              f"{self.spec.max_first_cmd_jump_rad:.3f} rad"
          )
        self._first_cmd_sent[arm] = True
      if rob.num_dofs() > 6:
        full = np.concatenate([q_cmd, [self._gripper_pos.get(arm, 0.5)]])
      else:
        full = q_cmd
      rob.command_joint_pos(full.copy())

  def idle(self) -> None:
    # YAM holds its parked pose safely across close().
    pass

  def close(self) -> None:
    elevated = [
        a
        for a, v in self._probed_elevated.items()
        if v and a not in self._activated_arms
    ]
    if self._robot_factory is None and elevated:
      _wait_for_elevated_release(
          "YAM",
          elevated,
          "rob.close() zeroes Damiao motor torques immediately.",
      )
    for rob in self._robots.values():
      if hasattr(rob, "close"):
        try:
          rob.close()
        except Exception:  # pylint: disable=broad-exception-caught
          pass
    self._robots.clear()
    self._activated_arms.clear()
    self._probed_elevated.clear()


# ---------------------------------------------------------------------------
# Coupled MuJoCo SimDriver for offline closed-loop verification
# ---------------------------------------------------------------------------


@dataclass
class SimMetrics:
  """Closed-loop simulation verification metrics.

  Attributes:
    steps: Total physics steps simulated.
    contact_count: Number of steps with any moving-arm contact.
    first_contact_pair: Geom names of the first moving-arm contact, if any.
    reflex_count: Number of simulated FCI/limit reflex trips.
    min_arm_to_arm_m: Minimum clearance between left and right moving links.
    min_forearm_to_scene_m: Minimum clearance from forearm/wrist to scene.
    min_self_m: Minimum self-clearance between non-adjacent links on one arm.
    max_abs_dq_end: Peak joint speed (rad/s) at idle/park teardown.
    parked_at_idle: True once idle() completed after parking.
  """

  steps: int = 0
  contact_count: int = 0
  first_contact_pair: str = ""
  reflex_count: int = 0
  min_arm_to_arm_m: float = float("inf")
  min_forearm_to_scene_m: float = float("inf")
  min_self_m: float = float("inf")
  max_abs_dq_end: float = 0.0
  parked_at_idle: bool = False


def resolve_menagerie_path(rel_path: str) -> Path | None:
  """Locates a Menagerie XML across runfiles, workspace, or cwd."""
  if not rel_path:
    return None
  p = Path(rel_path)
  if p.is_file():
    return p
  candidates: list[Path] = []
  test_ws = os.environ.get("TEST_WORKSPACE", "")
  for env in ("TEST_SRCDIR", "RUNFILES_DIR", "BUILD_WORKSPACE_DIRECTORY"):
    base = os.environ.get(env)
    if base:
      base_path = Path(base)
      if test_ws:
        candidates.append(base_path / test_ws / rel_path)
      candidates.append(base_path / rel_path)
      if base_path.is_dir():
        for child in base_path.iterdir():
          if child.is_dir():
            candidates.append(child / rel_path)
  menagerie_dir = os.environ.get("MUJOCO_MENAGERIE_DIR")
  if menagerie_dir:
    candidates.append(Path(menagerie_dir) / rel_path)
  # Also search common mujoco_menagerie checkout layouts under runfiles/workspace roots.
  for env in ("TEST_SRCDIR", "RUNFILES_DIR", "BUILD_WORKSPACE_DIRECTORY"):
    base = os.environ.get(env)
    if not base:
      continue
    base_path = Path(base)
    ws_root = base_path / test_ws if test_ws else base_path
    candidates.append(ws_root / "mujoco_menagerie" / rel_path)
    if ws_root.is_dir():
      for child in ws_root.iterdir():
        if child.is_dir():
          candidates.append(child / "mujoco_menagerie" / rel_path)
  # Walk up from this script to locate the repository root.
  here = Path(__file__).resolve()
  for parent in here.parents:
    if (parent / rel_path).is_file():
      candidates.append(parent / rel_path)
      break
  candidates.append(Path.cwd() / rel_path)
  for cand in candidates:
    if cand.is_file():
      return cand
  return None


def _build_bimanual_yam_spec(yam_xml: Path) -> Any:
  """Builds a coupled bimanual tabletop YAM MjSpec from single-arm yam.xml."""
  import mujoco  # pylint: disable=g-import-not-at-top

  scene = mujoco.MjSpec()
  scene.option.integrator = mujoco.mjtIntegrator.mjINT_IMPLICITFAST
  scene.option.timestep = 0.002
  floor = scene.worldbody.add_geom()
  floor.name = "floor"
  floor.type = mujoco.mjtGeom.mjGEOM_PLANE
  floor.size = [2.0, 2.0, 0.05]
  floor.pos = [0.0, 0.0, -0.01]

  for side, y_pos in (("left", 0.35), ("right", -0.35)):
    arm_spec = mujoco.MjSpec.from_file(str(yam_xml))
    frame = scene.worldbody.add_frame(pos=[0.0, y_pos, 0.0])
    frame.attach_body(arm_spec.worldbody.first_body(), f"{side}/", "")
  return scene


def _build_bimanual_yam_model(yam_xml: Path) -> Any:
  """Composes a coupled bimanual tabletop YAM scene from single-arm yam.xml."""
  return _build_bimanual_yam_spec(yam_xml).compile()


class SimDriver(RobotDriver):
  """Coupled MuJoCo closed-loop driver for offline SysID verification.

  Supports built-in Menagerie scenes (`fr3_duo`, `trossen_wxai`, `yam`) and
  arbitrary MJCF paths, computing contacts, reflexes, and exact clearances
  (`arm_to_arm`, `forearm_to_scene`, `self`).
  """

  def __init__(
      self,
      spec: RobotSpec,
      *,
      mjcf_path: str | os.PathLike[str] | None = None,
      clearance_stride: int = 5,
  ) -> None:
    super().__init__(spec)
    import mujoco  # pylint: disable=g-import-not-at-top

    self._mj = mujoco
    self._clearance_stride = max(1, int(clearance_stride))
    self._tick_idx = 0
    self._metrics = SimMetrics()
    self._active_arms: list[str] = []
    self._folded_arms: dict[str, np.ndarray] = {}
    self._prev_cmd: dict[str, tuple[np.ndarray, np.ndarray, np.ndarray]] = {}

    xml_path = (
        Path(mjcf_path)
        if mjcf_path is not None
        else resolve_menagerie_path(spec.menagerie_rel_xml)
    )
    if xml_path is None or not xml_path.is_file():
      raise FileNotFoundError(
          f"Could not locate MJCF model for {spec.name!r} "
          f"(tried {mjcf_path or spec.menagerie_rel_xml!r})."
      )
    self.xml_path = xml_path
    if spec.name in ("yam", "yam_pro") and len(spec.arms) > 1:
      self.model = _build_bimanual_yam_model(xml_path)
    else:
      self.model = mujoco.MjModel.from_xml_path(str(xml_path))
    self.data = mujoco.MjData(self.model)

    # Resolve joint qpos/dof/actuator indices per arm.
    self._jids: dict[str, list[int]] = {}
    self._qadr: dict[str, np.ndarray] = {}
    self._dadr: dict[str, np.ndarray] = {}
    self._aids: dict[str, list[int]] = {}
    for arm_name, arm in spec.arms.items():
      jids: list[int] = []
      for jn in arm.joint_names:
        jid = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_JOINT, jn)
        if jid < 0:
          raise ValueError(f"Joint {jn!r} not found in {xml_path}")
        jids.append(int(jid))
      self._jids[arm_name] = jids
      self._qadr[arm_name] = np.array(
          [self.model.jnt_qposadr[j] for j in jids], dtype=np.int64
      )
      self._dadr[arm_name] = np.array(
          [self.model.jnt_dofadr[j] for j in jids], dtype=np.int64
      )
      aids = [-1] * len(jids)
      for aid in range(self.model.nu):
        if self.model.actuator_trntype[aid] == mujoco.mjtTrn.mjTRN_JOINT:
          j_tr = int(self.model.actuator_trnid[aid, 0])
          if j_tr in jids:
            aids[jids.index(j_tr)] = aid
      self._aids[arm_name] = aids

    # Configure compliant impedance gains on fr3_duo actuators (instead of rigid
    # 4500 Nm/rad Menagerie defaults) so simulation matches real impedance mode.
    if spec.name == "fr3_duo":
      kd_imp = np.array([50.0, 50.0, 50.0, 50.0, 25.0, 20.0, 10.0])
      for arm_name, arm in spec.arms.items():
        for j, aid in enumerate(self._aids[arm_name]):
          if aid >= 0:
            self.model.actuator_gainprm[aid, 0] = float(arm.kp[j])
            self.model.actuator_biasprm[aid, 1] = -float(arm.kp[j])
            self.model.actuator_biasprm[aid, 2] = -float(kd_imp[j])

    # Open gripper slide joints so idle finger pads do not pinch each other.
    for jid in range(self.model.njnt):
      jname = (
          mujoco.mj_id2name(self.model, mujoco.mjtObj.mjOBJ_JOINT, jid) or ""
      ).lower()
      if "finger" in jname or "carriage" in jname:
        lo, hi = float(self.model.jnt_range[jid, 0]), float(
            self.model.jnt_range[jid, 1]
        )
        # Move away from zero (closed) toward the open end of the stroke.
        open_pos = 0.7 * hi if abs(hi) >= abs(lo) else 0.7 * lo
        self.data.qpos[self.model.jnt_qposadr[jid]] = open_pos
        for aid in range(self.model.nu):
          if (
              self.model.actuator_trntype[aid] == mujoco.mjtTrn.mjTRN_JOINT
              and int(self.model.actuator_trnid[aid, 0]) == jid
          ):
            self.data.ctrl[aid] = open_pos

    # Initialize simulation at park/folded poses.
    for arm_name, arm in spec.arms.items():
      q0 = arm.folded_q if arm.folded_q is not None else arm.park_q
      self.data.qpos[self._qadr[arm_name]] = q0
      for aid, val in zip(self._aids[arm_name], q0):
        if aid >= 0:
          self.data.ctrl[aid] = float(val)
    mujoco.mj_forward(self.model, self.data)

    self._setup_clearance_groups()
    self._measure_clearances = False

  def _setup_clearance_groups(self) -> None:
    """Categorizes collision geoms for arm-to-arm, forearm-to-scene, & self."""
    m = self.model
    # Build body parent & ancestor depth maps.
    arm_bodies: dict[str, list[int]] = {}
    all_arm_bodies: set[int] = set()
    body_to_arm: dict[int, tuple[str, int]] = {}

    for arm_name, jids in self._jids.items():
      chain: list[int] = []
      for link_idx, jid in enumerate(jids):
        bid = int(m.jnt_bodyid[jid])
        chain.append(bid)
        body_to_arm[bid] = (arm_name, link_idx)
        all_arm_bodies.add(bid)
      # Include descendant bodies (wrist cameras, grippers, fingers) attached
      # to the distal link of this arm, keeping their parent's kinematic link
      # index so rigidly bolted wrist accessories share the wrist link index.
      for bid in range(1, m.nbody):
        if bid in body_to_arm:
          continue
        cur = int(m.body_parentid[bid])
        while cur > 0:
          if cur in body_to_arm and body_to_arm[cur][0] == arm_name:
            body_to_arm[bid] = (arm_name, body_to_arm[cur][1])
            all_arm_bodies.add(bid)
            break
          cur = int(m.body_parentid[cur])
      arm_bodies[arm_name] = chain

    # Identify active collision geoms (contype != 0 or conaffinity != 0).
    self._arm_geoms: dict[str, list[tuple[int, int]]] = {
        k: [] for k in self.spec.arms
    }
    self._moving_arm_geom_ids: set[int] = set()
    self._scene_geoms: list[int] = []
    for gid in range(m.ngeom):
      if m.geom_contype[gid] == 0 and m.geom_conaffinity[gid] == 0:
        continue
      bid = int(m.geom_bodyid[gid])
      if bid in body_to_arm:
        arm_name, link_idx = body_to_arm[bid]
        self._arm_geoms[arm_name].append((gid, link_idx))
        self._moving_arm_geom_ids.add(gid)
      else:
        # Exclude static arm base_link/link0 bolted right onto the mount/table.
        bname = (
            self._mj.mj_id2name(m, self._mj.mjtObj.mjOBJ_BODY, bid) or ""
        ).lower()
        if "link0" in bname or "base_link" in bname or bname == "arm":
          continue
        self._scene_geoms.append(gid)

    # Precompute excluded body pairs from MJCF <contact><exclude>.
    self._excluded_body_pairs: set[tuple[int, int]] = set()
    for i in range(m.nexclude):
      sig = int(m.exclude_signature[i])
      b1, b2 = sig >> 16, sig & 0xFFFF
      self._excluded_body_pairs.add((min(b1, b2), max(b1, b2)))

  def _update_clearances(self) -> None:
    """Computes exact mj_geomDistance for arm-to-arm, forearm-to-scene, self."""
    mj = self._mj
    m, d = self.model, self.data
    fromto = np.zeros(6, dtype=np.float64)
    distmax = 2.0

    # 1. Arm-to-arm clearance (between moving links of distinct arms).
    arm_names = list(self.spec.arms.keys())
    if len(arm_names) >= 2:
      for i in range(len(arm_names)):
        for j in range(i + 1, len(arm_names)):
          ga = self._arm_geoms[arm_names[i]]
          gb = self._arm_geoms[arm_names[j]]
          for g1, l1 in ga:
            if l1 < 1:
              continue
            for g2, l2 in gb:
              if l2 < 1:
                continue
              dist = float(mj.mj_geomDistance(m, d, g1, g2, distmax, fromto))
              if dist < self._metrics.min_arm_to_arm_m:
                self._metrics.min_arm_to_arm_m = dist

    # 2. Forearm/wrist/gripper-to-scene clearance (active arms only, link >= 2).
    for arm_name in self._active_arms:
      for g1, l1 in self._arm_geoms[arm_name]:
        if l1 < 2:
          continue
        for g2 in self._scene_geoms:
          dist = float(mj.mj_geomDistance(m, d, g1, g2, distmax, fromto))
          if dist < self._metrics.min_forearm_to_scene_m:
            self._metrics.min_forearm_to_scene_m = dist

    # 3. Self-clearance between non-adjacent arm segments (|l1 - l2| >= 4,
    # e.g. base/upper-arm vs wrist/gripper, excluding compact spherical-wrist
    # neighbors separated by < 10 cm of fixed link geometry).
    for arm_name in self._active_arms:
      geoms = self._arm_geoms[arm_name]
      for idx1 in range(len(geoms)):
        g1, l1 = geoms[idx1]
        b1 = int(m.geom_bodyid[g1])
        for idx2 in range(idx1 + 1, len(geoms)):
          g2, l2 = geoms[idx2]
          if abs(l1 - l2) < 4:
            continue
          b2 = int(m.geom_bodyid[g2])
          if (min(b1, b2), max(b1, b2)) in self._excluded_body_pairs:
            continue
          dist = float(mj.mj_geomDistance(m, d, g1, g2, distmax, fromto))
          if dist < self._metrics.min_self_m:
            self._metrics.min_self_m = dist

  def probe(self) -> dict[str, Any]:
    return {
        "driver": "mujoco_sim",
        "robot": self.spec.name,
        "xml_path": str(self.xml_path),
        "timestep": float(self.model.opt.timestep),
        "firmware_dynamics_model": (
            "fr3v2_sim"
            if self.spec.name == "fr3_duo"
            else f"{self.spec.name}_sim"
        ),
        "arms": {
            name: {
                "q_init": self.data.qpos[self._qadr[name]].tolist(),
                "kp": self.spec.arms[name].kp.tolist(),
                "kd": [
                    (
                        -float(self.model.actuator_biasprm[aid, 2])
                        if aid >= 0
                        else 0.0
                    )
                    for aid in self._aids[name]
                ],
                "use_gravity_comp": True,
                "gravity_comp_factor": [1.0] * self.spec.arms[name].dof,
            }
            for name in self.spec.arm_names()
        },
    }

  def set_clearance_monitoring(self, enabled: bool) -> None:
    """Enables or pauses min-clearance tracking (active during excitation)."""
    self._measure_clearances = bool(enabled)
    if enabled:
      self._update_clearances()

  def activate(
      self, active_arms: Sequence[str], folded_arms: dict[str, np.ndarray]
  ) -> None:
    self._active_arms = list(active_arms)
    self._folded_arms = {k: v.copy() for k, v in folded_arms.items()}
    for name, q_fold in self._folded_arms.items():
      self.data.qpos[self._qadr[name]] = q_fold
      self.data.qvel[self._dadr[name]] = 0.0
      for aid, val in zip(self._aids[name], q_fold):
        if aid >= 0:
          self.data.ctrl[aid] = float(val)
    for name in self._active_arms:
      q0 = self.data.qpos[self._qadr[name]].copy()
      self._prev_cmd[name] = (q0, np.zeros_like(q0), np.zeros_like(q0))
    self._mj.mj_forward(self.model, self.data)

  def read_states(self, arms: Sequence[str]) -> dict[str, ArmState]:
    out: dict[str, ArmState] = {}
    for arm in arms:
      q = self.data.qpos[self._qadr[arm]].copy()
      dq = self.data.qvel[self._dadr[arm]].copy()
      tau = (
          self.data.qfrc_actuator[self._dadr[arm]].copy()
          + self.data.qfrc_applied[self._dadr[arm]].copy()
      )
      if self.spec.name in ("yam", "yam_pro"):
        # YAM / YAM Pro XMLs apply gravity compensation via passive
        # qfrc_gravcomp rather than qfrc_applied; include it so tau_j matches
        # total motor torque (same convention as real hardware & torque_is_total).
        tau = tau + self.data.qfrc_gravcomp[self._dadr[arm]].copy()
      tau_d = self.data.qfrc_bias[self._dadr[arm]].copy()
      out[arm] = ArmState(q=q, dq=dq, tau_j=tau, tau_j_d=tau_d)
    return out

  def send_commands(
      self,
      cmds: dict[str, tuple[np.ndarray, np.ndarray, np.ndarray, bool]],
  ) -> None:
    dt_cmd = 1.0 / self.spec.cmd_hz
    sub = max(1, int(self.spec.sub_interp))
    dt_sub = dt_cmd / sub
    n_phys = max(1, int(round(dt_sub / float(self.model.opt.timestep))))

    for s in range(1, sub + 1):
      alpha = s / sub
      # Hold inactive folded arms fixed at their folded target.
      for name, q_fold in self._folded_arms.items():
        for aid, val in zip(self._aids[name], q_fold):
          if aid >= 0:
            self.data.ctrl[aid] = float(val)
        self.data.qpos[self._qadr[name]] = q_fold
        self.data.qvel[self._dadr[name]] = 0.0

      # Compute sub-interpolated command for each active arm.
      sub_cmds: dict[str, tuple[np.ndarray, np.ndarray, np.ndarray, bool]] = {}
      for arm, (q_c, dq_c, ddq_c, ff) in cmds.items():
        q_p, dq_p, ddq_p = self._prev_cmd.get(arm, (q_c, dq_c, ddq_c))
        qs = (1.0 - alpha) * q_p + alpha * q_c
        dqs = (1.0 - alpha) * dq_p + alpha * dq_c
        ddqs = (1.0 - alpha) * ddq_p + alpha * ddq_c
        sub_cmds[arm] = (qs, dqs, ddqs, ff)

      for _ in range(n_phys):
        self.data.qfrc_applied[:] = 0.0
        for arm, (qs, dqs, ddqs, ff) in sub_cmds.items():
          arm_spec = self.spec.arms[arm]
          dadr = self._dadr[arm]
          # Position actuators receive qs; add gravity compensation + optional
          # velocity/acceleration feed-forward cleanly.
          for aid, val in zip(self._aids[arm], qs):
            if aid >= 0:
              self.data.ctrl[aid] = float(val)
          if self.spec.name == "fr3_duo":
            # Simulate compliant gravity-compensated impedance torque limits.
            self.data.qfrc_applied[dadr] = self.data.qfrc_bias[dadr]
          elif self.spec.name == "trossen_wxai":
            # Add model gravity compensation + toggleable vel/acc feed-forward.
            ff_torque = self.data.qfrc_bias[dadr].copy()
            if ff:
              ff_torque += (
                  self.model.dof_damping[dadr] * dqs
                  + self.model.dof_armature[dadr] * ddqs
              )
            self.data.qfrc_applied[dadr] = np.clip(
                ff_torque, -0.5 * arm_spec.tau_max, 0.5 * arm_spec.tau_max
            )
          elif self.spec.name in ("yam", "yam_pro"):
            # YAM / YAM Pro XMLs already set gravcomp=1 on arm bodies.
            pass
          else:
            self.data.qfrc_applied[dadr] = self.data.qfrc_bias[dadr]

        self._mj.mj_step(self.model, self.data)
        self._metrics.steps += 1
        if self.data.ncon > 0:
          for ci in range(int(self.data.ncon)):
            con = self.data.contact[ci]
            g1, g2 = int(con.geom1), int(con.geom2)
            if (
                g1 in self._moving_arm_geom_ids
                or g2 in self._moving_arm_geom_ids
            ):
              self._metrics.contact_count += 1
              if not self._metrics.first_contact_pair:
                n1 = (
                    self._mj.mj_id2name(
                        self.model, self._mj.mjtObj.mjOBJ_GEOM, g1
                    )
                    or f"geom{g1}"
                )
                n2 = (
                    self._mj.mj_id2name(
                        self.model, self._mj.mjtObj.mjOBJ_GEOM, g2
                    )
                    or f"geom{g2}"
                )
                b1 = self._mj.mj_id2name(
                    self.model,
                    self._mj.mjtObj.mjOBJ_BODY,
                    int(self.model.geom_bodyid[g1]),
                )
                b2 = self._mj.mj_id2name(
                    self.model,
                    self._mj.mjtObj.mjOBJ_BODY,
                    int(self.model.geom_bodyid[g2]),
                )
                self._metrics.first_contact_pair = f"{b1}:{n1} <-> {b2}:{n2}"
              break
        # Check simulated FCI reflex thresholds (torque/velocity runaway).
        for arm in self._active_arms:
          arm_spec = self.spec.arms[arm]
          dq_now = self.data.qvel[self._dadr[arm]]
          tau_now = self.data.qfrc_actuator[self._dadr[arm]]
          if np.any(np.abs(dq_now) > 1.5 * arm_spec.dq_max) or np.any(
              np.abs(tau_now) > 1.05 * arm_spec.tau_max
          ):
            self._metrics.reflex_count += 1

    for arm, (q_c, dq_c, ddq_c, _ff) in cmds.items():
      self._prev_cmd[arm] = (q_c.copy(), dq_c.copy(), ddq_c.copy())

    self._tick_idx += 1
    if (
        self._measure_clearances
        and self._tick_idx % self._clearance_stride == 0
    ):
      self._update_clearances()

  def idle(self) -> None:
    self._measure_clearances = False
    max_dq = 0.0
    for arm in self._active_arms:
      max_dq = max(
          max_dq, float(np.max(np.abs(self.data.qvel[self._dadr[arm]])))
      )
    self._metrics.max_abs_dq_end = max_dq
    self._metrics.parked_at_idle = True

  def metrics(self) -> SimMetrics:
    return self._metrics


def _opt_list(val: Any) -> list[float] | None:
  if val is None:
    return None
  if isinstance(val, (int, float)):
    return [float(val)]
  return [float(x) for x in val]


def _write_rgb_png(path: Path, rgb: np.ndarray) -> None:
  """Writes an (H, W, 3) uint8 RGB image to PNG using Pillow or stdlib zlib."""
  try:
    from PIL import Image  # pylint: disable=g-import-not-at-top

    Image.fromarray(rgb).save(path)
    return
  except ImportError:
    pass

  import struct  # pylint: disable=g-import-not-at-top
  import zlib  # pylint: disable=g-import-not-at-top

  h, w, _ = rgb.shape
  raw = b"".join(b"\x00" + rgb[y].tobytes() for y in range(h))

  def _chunk(tag: bytes, payload: bytes) -> bytes:
    crc = zlib.crc32(tag + payload) & 0xFFFFFFFF
    return (
        struct.pack(">I", len(payload)) + tag + payload + struct.pack(">I", crc)
    )

  png = (
      b"\x89PNG\r\n\x1a\n"
      + _chunk(b"IHDR", struct.pack(">IIBBBBB", w, h, 8, 2, 0, 0, 0))
      + _chunk(b"IDAT", zlib.compress(raw, level=6))
      + _chunk(b"IEND", b"")
  )
  path.write_bytes(png)


def _select_preview_poses(
    spec: RobotSpec, plan: Any
) -> list[tuple[str, dict[str, np.ndarray]]]:
  """Selects up to 9 distinct key/extreme poses across the excitation plan."""
  active_arms = list(plan.trajectories.keys())
  if not active_arms:
    return []

  inactive_q: dict[str, np.ndarray] = {}
  for arm_name, arm_spec in spec.arms.items():
    if arm_name not in plan.trajectories:
      inactive_q[arm_name] = np.asarray(
          arm_spec.folded_q
          if arm_spec.folded_q is not None
          else arm_spec.park_q,
          dtype=np.float64,
      )

  def _full_pose(active_map: dict[str, np.ndarray]) -> dict[str, np.ndarray]:
    out = dict(inactive_q)
    for arm_name, q in active_map.items():
      out[arm_name] = np.asarray(q, dtype=np.float64)
    return out

  def _pose_at(idx: int) -> dict[str, np.ndarray]:
    return _full_pose({
        arm_name: (
            plan.trajectories[arm_name].q[
                min(idx, len(plan.trajectories[arm_name].q) - 1)
            ]
        )
        for arm_name in active_arms
    })

  def _is_distinct(
      cand: dict[str, np.ndarray],
      chosen: list[tuple[str, dict[str, np.ndarray]]],
      tol: float = 0.06,
  ) -> bool:
    for _, prev in chosen:
      diff = max(float(np.max(np.abs(cand[a] - prev[a]))) for a in active_arms)
      if diff < tol:
        return False
    return True

  selected: list[tuple[str, dict[str, np.ndarray]]] = []
  park_pose = _full_pose({
      a: (
          spec.arms[a].folded_q
          if spec.arms[a].folded_q is not None
          else spec.arms[a].park_q
      )
      for a in active_arms
  })
  selected.append(("Folded / Park", park_pose))

  home_pose = _full_pose({a: spec.arms[a].home_q for a in active_arms})
  if _is_distinct(home_pose, selected, tol=0.04):
    selected.append(("Home Pose", home_pose))

  primary = active_arms[0]
  ptraj = plan.trajectories[primary]
  q_arr = ptraj.q
  dq_arr = ptraj.dq
  t_arr = ptraj.t

  # Distinct static hold poses (deduplicated across +/- approaches).
  hold_idx = 0
  for seg in ptraj.segments:
    if seg.kind != "hold":
      continue
    mid = (seg.idx0 + seg.idx1) // 2
    cand = _pose_at(mid)
    if _is_distinct(cand, selected, tol=0.08):
      selected.append((f"Hold {hold_idx} (t={t_arr[mid]:.1f}s)", cand))
      hold_idx += 1
      if len(selected) >= 6:
        break

  # Trajectory extremes: base min/max, max excursion from park, peak dynamic vel.
  q_park = park_pose[primary]
  idx_j0_min = int(np.argmin(q_arr[:, 0]))
  idx_j0_max = int(np.argmax(q_arr[:, 0]))
  idx_reach = int(np.argmax(np.linalg.norm(q_arr - q_park[None, :], axis=1)))
  dyn_segs = [s for s in ptraj.segments if s.kind == "dynamic"]
  if dyn_segs:
    s0, s1 = dyn_segs[0].idx0, dyn_segs[0].idx1
    idx_dyn = s0 + int(np.argmax(np.linalg.norm(dq_arr[s0:s1], axis=1)))
  else:
    idx_dyn = int(np.argmax(np.linalg.norm(dq_arr, axis=1)))

  extremes = [
      (
          (
              f"Extreme J0 Min ({q_arr[idx_j0_min, 0]:+.2f} rad,"
              f" t={t_arr[idx_j0_min]:.1f}s)"
          ),
          _pose_at(idx_j0_min),
      ),
      (
          (
              f"Extreme J0 Max ({q_arr[idx_j0_max, 0]:+.2f} rad,"
              f" t={t_arr[idx_j0_max]:.1f}s)"
          ),
          _pose_at(idx_j0_max),
      ),
      (
          f"Max Reach (t={t_arr[idx_reach]:.1f}s)",
          _pose_at(idx_reach),
      ),
      (
          f"Peak Dynamic (t={t_arr[idx_dyn]:.1f}s)",
          _pose_at(idx_dyn),
      ),
  ]
  for label, cand in extremes:
    if len(selected) >= 9:
      break
    if _is_distinct(cand, selected, tol=0.06):
      selected.append((label, cand))

  return selected[:9]


def render_excitation_preview(
    spec: RobotSpec,
    plan: Any,
    output_path: str | os.PathLike[str],
    *,
    mjcf_path: str | os.PathLike[str] | None = None,
    tile_width: int = 480,
    tile_height: int = 360,
) -> Path:
  """Renders a studio-lit MuJoCo contact sheet of planned key/extreme poses."""
  import mujoco  # pylint: disable=g-import-not-at-top

  xml_path = (
      Path(mjcf_path)
      if mjcf_path is not None
      else resolve_menagerie_path(spec.menagerie_rel_xml)
  )
  if xml_path is None or not xml_path.is_file():
    raise FileNotFoundError(
        f"Could not locate MJCF model for {spec.name!r} "
        f"(tried {mjcf_path or spec.menagerie_rel_xml!r})."
    )

  if spec.name in ("yam", "yam_pro") and len(spec.arms) > 1:
    mj_spec = _build_bimanual_yam_spec(xml_path)
  else:
    mj_spec = mujoco.MjSpec.from_file(str(xml_path))

  # Ensure offscreen framebuffer and bright studio lighting for dark robots.
  mj_spec.visual.global_.offwidth = max(
      int(mj_spec.visual.global_.offwidth or 0), tile_width
  )
  mj_spec.visual.global_.offheight = max(
      int(mj_spec.visual.global_.offheight or 0), tile_height
  )
  mj_spec.visual.headlight.ambient = [0.48, 0.48, 0.48]
  mj_spec.visual.headlight.diffuse = [0.75, 0.75, 0.75]
  mj_spec.visual.headlight.specular = [0.25, 0.25, 0.25]

  has_skybox = any(
      tex.type == mujoco.mjtTexture.mjTEXTURE_SKYBOX for tex in mj_spec.textures
  )
  if not has_skybox:
    sky = mj_spec.add_texture()
    sky.name = "sysid_preview_skybox"
    sky.type = mujoco.mjtTexture.mjTEXTURE_SKYBOX
    sky.builtin = mujoco.mjtBuiltin.mjBUILTIN_GRADIENT
    sky.rgb1 = [0.91, 0.94, 0.98]
    sky.rgb2 = [0.76, 0.82, 0.90]
    sky.width = 128
    sky.height = 128

  has_plane = any(
      g.type == mujoco.mjtGeom.mjGEOM_PLANE for g in mj_spec.worldbody.geoms
  )
  if not has_plane:
    floor = mj_spec.worldbody.add_geom()
    floor.name = "sysid_preview_floor"
    floor.type = mujoco.mjtGeom.mjGEOM_PLANE
    floor.size = [3.0, 3.0, 0.05]
    floor.pos = [0.0, 0.0, -0.01]
    floor.rgba = [0.85, 0.88, 0.92, 1.0]
    floor.contype = 0
    floor.conaffinity = 0

  for lname, lpos in (
      ("sysid_key_light", [1.4, 1.2, 2.4]),
      ("sysid_fill_light", [-1.4, 1.2, 2.0]),
  ):
    light = mj_spec.worldbody.add_light()
    light.name = lname
    light.pos = lpos
    light.dir = [-lpos[0] * 0.4, -lpos[1] * 0.4, -1.0]
    light.diffuse = [0.65, 0.65, 0.65]
    light.specular = [0.2, 0.2, 0.2]
    light.castshadow = False

  model = mj_spec.compile()
  data = mujoco.MjData(model)

  qadr_map: dict[str, np.ndarray] = {}
  for arm_name, arm_spec in spec.arms.items():
    jids = []
    for jn in arm_spec.joint_names:
      jid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, jn)
      if jid < 0:
        raise ValueError(f"Joint {jn!r} not found in {xml_path}")
      jids.append(int(jid))
    qadr_map[arm_name] = np.array(
        [model.jnt_qposadr[j] for j in jids], dtype=np.int64
    )

  poses = _select_preview_poses(spec, plan)
  if not poses:
    raise ValueError("No poses available in excitation plan to preview.")

  # Auto-frame camera from robot link bounding box across all selected poses
  # (avoids table legs or large floors pulling lookat below the raised arms).
  arm_body_ids: set[int] = set()
  for arm_spec in spec.arms.values():
    for jn in arm_spec.joint_names:
      jid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, jn)
      if jid >= 0:
        bid = int(model.jnt_bodyid[jid])
        arm_body_ids.add(bid)
  # Include child bodies (e.g. end-effector/gripper) of any arm body.
  changed = True
  while changed:
    changed = False
    for bid in range(1, model.nbody):
      if (
          bid not in arm_body_ids
          and int(model.body_parentid[bid]) in arm_body_ids
      ):
        arm_body_ids.add(bid)
        changed = True

  pts: list[np.ndarray] = []
  for _, pose_map in poses:
    mujoco.mj_resetData(model, data)
    for arm_name, q in pose_map.items():
      data.qpos[qadr_map[arm_name]] = q
    mujoco.mj_forward(model, data)
    if arm_body_ids:
      pts.append(data.xpos[sorted(arm_body_ids)].copy())
  if pts:
    all_pts = np.concatenate(pts, axis=0)
    lo = np.min(all_pts, axis=0)
    hi = np.max(all_pts, axis=0)
    center = 0.5 * (lo + hi)
    span = float(np.linalg.norm(hi - lo))
  else:
    center = np.asarray(model.stat.center, dtype=np.float64)
    span = float(model.stat.extent)

  cam = mujoco.MjvCamera()
  cam.type = mujoco.mjtCamera.mjCAMERA_FREE
  cam.lookat[:] = center
  cam.distance = max(1.15, span * 1.45)
  cam.azimuth = 90.0 if len(spec.arms) > 1 else 130.0
  cam.elevation = -24.0

  renderer_cls = getattr(mujoco, "Renderer", None)
  if renderer_cls is None:
    from mujoco.rendering.classic import Renderer as renderer_cls  # pylint: disable=g-import-not-at-top

  rendered: list[tuple[str, np.ndarray]] = []
  with renderer_cls(model, height=tile_height, width=tile_width) as renderer:
    for label, pose_map in poses:
      mujoco.mj_resetData(model, data)
      for arm_name, q in pose_map.items():
        data.qpos[qadr_map[arm_name]] = q
      mujoco.mj_forward(model, data)
      renderer.update_scene(data, camera=cam)
      rendered.append((label, renderer.render().copy()))

  cols = min(3, len(rendered))
  rows = (len(rendered) + cols - 1) // cols
  pad = 8
  header_h = 32
  sheet_w = cols * tile_width + (cols + 1) * pad
  sheet_h = rows * (tile_height + header_h) + (rows + 1) * pad
  canvas = np.full((sheet_h, sheet_w, 3), (24, 27, 34), dtype=np.uint8)

  for idx, (_, rgb) in enumerate(rendered):
    r_idx, c_idx = divmod(idx, cols)
    x0 = pad + c_idx * (tile_width + pad)
    y0 = pad + r_idx * (tile_height + header_h + pad)
    canvas[y0 : y0 + header_h, x0 : x0 + tile_width] = (40, 46, 56)
    canvas[
        y0 + header_h : y0 + header_h + tile_height, x0 : x0 + tile_width
    ] = rgb

  out_path = Path(output_path)
  out_path.parent.mkdir(parents=True, exist_ok=True)
  try:
    from PIL import Image, ImageDraw  # pylint: disable=g-import-not-at-top

    img = Image.fromarray(canvas)
    draw = ImageDraw.Draw(img)
    for idx, (label, _) in enumerate(rendered):
      r_idx, c_idx = divmod(idx, cols)
      x0 = pad + c_idx * (tile_width + pad)
      y0 = pad + r_idx * (tile_height + header_h + pad)
      draw.text((x0 + 10, y0 + 9), label, fill=(240, 244, 250))
    img.save(out_path)
  except ImportError:
    _write_rgb_png(out_path, canvas)
  return out_path


def create_driver(
    spec: RobotSpec,
    *,
    use_sim: bool = False,
    mjcf_path: str | None = None,
    arm_ips: dict[str, str] | None = None,
    channels: dict[str, str] | None = None,
    active_arms: Sequence[str] | None = None,
    arm_type: str | None = None,
    gripper_type: str | None = None,
    effort_mode: str = "motor",
) -> RobotDriver:
  """Instantiates the requested simulation or hardware driver."""
  if use_sim:
    return SimDriver(spec, mjcf_path=mjcf_path)
  if spec.name == "fr3_duo":
    return Fr3DuoDriver(spec, arm_ips=arm_ips, active_arms=active_arms)
  if spec.name == "trossen_wxai":
    return TrossenWxaiDriver(
        spec,
        arm_ips=arm_ips,
        active_arms=active_arms,
        effort_mode=effort_mode,
    )
  if spec.name in ("yam", "yam_pro"):
    return YamDriver(
        spec,
        channels=channels,
        active_arms=active_arms,
        arm_type=arm_type,
        gripper_type=gripper_type,
    )
  raise ValueError(
      f"No live hardware driver registered for custom robot {spec.name!r}; "
      "run with --use_sim or subclass RobotDriver."
  )
