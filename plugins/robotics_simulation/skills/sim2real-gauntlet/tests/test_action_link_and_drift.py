"""Unit tests for ActionLinkWrapper and SensorWrapper AR(1) proprio drift.

Uses lightweight stubs when the full MuJoCo Playground / dm_env stack is not
installed so these tests can run anywhere with only ``numpy`` and ``pytest``.
"""

from __future__ import annotations

import dataclasses
import importlib.util
from pathlib import Path
import sys
import types
from typing import Any

import numpy as np
import pytest

_SRC = Path(__file__).resolve().parent.parent / "src"
_LOADED_WRAPPERS: Any = None


def _load_wrappers_module():
  global _LOADED_WRAPPERS
  if _LOADED_WRAPPERS is not None:
    return _LOADED_WRAPPERS
  if str(_SRC) not in sys.path:
    sys.path.insert(0, str(_SRC))
  try:
    from robosim_gauntlet import wrappers  # type: ignore

    _LOADED_WRAPPERS = wrappers
    return wrappers
  except ImportError:
    pass

  # Minimal stubs matching the module-level imports in wrappers.py.
  dm_env_mod = types.ModuleType("dm_env")
  dm_env_mod.TimeStep = Any
  specs_mod = types.ModuleType("dm_env.specs")
  specs_mod.Array = Any
  dm_env_mod.specs = specs_mod
  sys.modules.setdefault("dm_env", dm_env_mod)
  sys.modules.setdefault("dm_env.specs", specs_mod)

  mp_mod = types.ModuleType("mujoco_playground")
  mp_real_mod = types.ModuleType("mujoco_playground.real")
  mp_wrapper_mod = types.ModuleType("mujoco_playground.wrapper")

  class _DeviceLayerWrapper:

    def __init__(self, device_layer: Any):
      self._device_layer = device_layer

    def commands_spec(self):
      return self._device_layer.commands_spec()

    def measurements_spec(self):
      return self._device_layer.measurements_spec()

    def begin_stepping(self):
      return self._device_layer.begin_stepping()

    def step(self, commands):
      return self._device_layer.step(commands)

  mp_wrapper_mod.DeviceLayerWrapper = _DeviceLayerWrapper
  mp_mod.real = mp_real_mod
  mp_mod.wrapper = mp_wrapper_mod
  sys.modules.setdefault("mujoco_playground", mp_mod)
  sys.modules.setdefault("mujoco_playground.real", mp_real_mod)
  sys.modules.setdefault("mujoco_playground.wrapper", mp_wrapper_mod)

  # Stub perturb and proxy modules with the exact fields exercised by tests.
  perturb_stub = types.ModuleType("robosim_gauntlet.perturb")

  @dataclasses.dataclass(frozen=True)
  class PSpec:
    tier: str = "T0"
    idx: int = 0
    proprio_noise: float = 0.0
    proprio_bias: float = 0.0
    frame_delay: int = 0
    hue_shift: float = 0.0
    sat_scale: float = 1.0
    val_scale: float = 1.0
    action_delay: int = 0
    action_jitter_max: int = 0
    packet_drop_rate: float = 0.0
    proprio_drift_rho: float = 0.0
    proprio_drift_sigma: float = 0.0

  perturb_stub.PSpec = PSpec
  perturb_stub.PRIVILEGED_PREFIX = "privileged/"
  proxy_stub = types.ModuleType("robosim_gauntlet.proxy")
  proxy_stub.AllowlistLayer = object

  pkg = types.ModuleType("robosim_gauntlet")
  pkg.__path__ = [str(_SRC / "robosim_gauntlet")]
  pkg.perturb = perturb_stub
  pkg.proxy = proxy_stub
  sys.modules["robosim_gauntlet"] = pkg
  sys.modules["robosim_gauntlet.perturb"] = perturb_stub
  sys.modules["robosim_gauntlet.proxy"] = proxy_stub

  spec = importlib.util.spec_from_file_location(
      "robosim_gauntlet.wrappers",
      _SRC / "robosim_gauntlet" / "wrappers.py",
  )
  assert spec is not None and spec.loader is not None
  mod = importlib.util.module_from_spec(spec)
  sys.modules["robosim_gauntlet.wrappers"] = mod
  spec.loader.exec_module(mod)
  _LOADED_WRAPPERS = mod
  return mod


class _SpecItem:

  def __init__(self, shape: tuple[int, ...], dtype: Any = np.float64):
    self.shape = shape
    self.dtype = np.dtype(dtype)


class _FakeDeviceLayer:

  def __init__(self, init_pos: np.ndarray):
    self._init_pos = np.array(init_pos, dtype=np.float64)
    self.sent: list[np.ndarray] = []

  def commands_spec(self):
    return {"goal_position/arm": _SpecItem(self._init_pos.shape, np.float64)}

  def measurements_spec(self):
    return {"joint_position/arm": _SpecItem(self._init_pos.shape, np.float64)}

  def begin_stepping(self):
    self.sent = []
    return {"joint_position/arm": self._init_pos.copy()}

  def step(self, commands):
    arr = np.array(commands["goal_position/arm"], dtype=np.float64, copy=True)
    self.sent.append(arr)
    return {"joint_position/arm": arr.copy()}


def test_zero_default_action_link_is_noop_and_draws_no_rng():
  w = _load_wrappers_module()
  dl = _FakeDeviceLayer(np.array([0.0, 0.0]))
  rng = np.random.default_rng(42)
  before = rng.bit_generator.state
  wrap = w.ActionLinkWrapper(dl, w.perturb.PSpec(), rng)
  wrap.begin_stepping()
  for i in range(1, 5):
    wrap.step({"goal_position/arm": np.array([float(i), -float(i)])})
  after = rng.bit_generator.state
  assert before == after
  assert wrap.dropped_ticks == 0
  for i, sent in enumerate(dl.sent, start=1):
    np.testing.assert_array_equal(sent, np.array([float(i), -float(i)]))


def test_action_delay_holds_initial_position_and_delays_by_n_ticks():
  w = _load_wrappers_module()
  init = np.array([10.0, 20.0])
  dl = _FakeDeviceLayer(init)
  wrap = w.ActionLinkWrapper(
      dl, w.perturb.PSpec(action_delay=3), np.random.default_rng(0)
  )
  wrap.begin_stepping()
  for i in range(1, 7):
    wrap.step({"goal_position/arm": np.array([float(i), float(i)])})

  expected = [
      init,
      init,
      init,
      np.array([1.0, 1.0]),
      np.array([2.0, 2.0]),
      np.array([3.0, 3.0]),
  ]
  for got, exp in zip(dl.sent, expected):
    np.testing.assert_array_equal(got, exp)


def test_packet_drop_rate_one_holds_previous_command_zoh():
  w = _load_wrappers_module()
  init = np.array([5.0, 6.0])
  dl = _FakeDeviceLayer(init)
  wrap = w.ActionLinkWrapper(
      dl, w.perturb.PSpec(packet_drop_rate=1.0), np.random.default_rng(7)
  )
  wrap.begin_stepping()
  for i in range(1, 5):
    wrap.step({"goal_position/arm": np.array([float(i), float(i)])})

  assert wrap.dropped_ticks == 4
  for sent in dl.sent:
    np.testing.assert_array_equal(sent, init)


def test_action_delay_and_jitter_is_deterministic_for_same_seed():
  w = _load_wrappers_module()

  def run(seed: int) -> list[np.ndarray]:
    dl = _FakeDeviceLayer(np.array([0.0]))
    pspec = w.perturb.PSpec(
        action_delay=1, action_jitter_max=3, packet_drop_rate=0.25
    )
    wrap = w.ActionLinkWrapper(dl, pspec, np.random.default_rng(seed))
    wrap.begin_stepping()
    for i in range(1, 20):
      wrap.step({"goal_position/arm": np.array([float(i)])})
    return dl.sent

  run_a = run(12345)
  run_b = run(12345)
  for a, b in zip(run_a, run_b):
    np.testing.assert_array_equal(a, b)


def test_sensor_wrapper_zero_drift_draws_no_extra_rng():
  w = _load_wrappers_module()
  dl = _FakeDeviceLayer(np.array([1.0, 2.0]))
  pspec = w.perturb.PSpec(proprio_noise=0.0, proprio_bias=0.0)
  rng = np.random.default_rng(99)
  wrap = w.SensorWrapper(dl, pspec, rng)
  meas = wrap.begin_stepping()
  np.testing.assert_array_equal(meas["joint_position/arm"], np.array([1.0, 2.0]))
  state_after_begin = rng.bit_generator.state
  # Compare against a reference RNG performing the exact pre-existing draws.
  ref_rng = np.random.default_rng(99)
  _ = float(ref_rng.normal(0.0, 0.0))  # begin_stepping bias draw
  _ = ref_rng.normal(0.0, 0.0, (2,))  # begin_stepping noise draw
  assert state_after_begin == ref_rng.bit_generator.state


def test_sensor_wrapper_ar1_drift_accumulates_resets_and_replays():
  w = _load_wrappers_module()

  def run(seed: int) -> tuple[list[np.ndarray], np.ndarray]:
    dl = _FakeDeviceLayer(np.array([0.0, 0.0]))
    pspec = w.perturb.PSpec(
        proprio_noise=0.0,
        proprio_bias=0.0,
        proprio_drift_rho=0.9,
        proprio_drift_sigma=0.05,
    )
    wrap = w.SensorWrapper(dl, pspec, np.random.default_rng(seed))
    wrap.begin_stepping()
    ep1 = [
        wrap.step({"goal_position/arm": np.array([0.0, 0.0])})[
            "joint_position/arm"
        ]
        for _ in range(15)
    ]
    # Resetting episode must clear accumulated drift back to zero + fresh draw.
    reset_meas = wrap.begin_stepping()["joint_position/arm"]
    return ep1, reset_meas

  ep1_a, reset_a = run(2026)
  ep1_b, reset_b = run(2026)

  for a, b in zip(ep1_a, ep1_b):
    np.testing.assert_array_equal(a, b)
  np.testing.assert_array_equal(reset_a, reset_b)
  assert np.linalg.norm(ep1_a[-1]) > 0.0
  assert not np.allclose(ep1_a[0], ep1_a[-1])


def test_invalid_parameters_raise_value_error():
  w = _load_wrappers_module()
  dl = _FakeDeviceLayer(np.array([0.0]))
  rng = np.random.default_rng(0)

  for kwargs in [
      dict(action_delay=-1),
      dict(action_jitter_max=-1),
      dict(packet_drop_rate=-0.1),
      dict(packet_drop_rate=1.1),
  ]:
    with pytest.raises(ValueError):
      w.ActionLinkWrapper(dl, w.perturb.PSpec(**kwargs), rng)

  for kwargs in [
      dict(proprio_drift_rho=-0.1),
      dict(proprio_drift_rho=1.0),
      dict(proprio_drift_sigma=-0.01),
  ]:
    with pytest.raises(ValueError):
      w.SensorWrapper(dl, w.perturb.PSpec(**kwargs), rng)
