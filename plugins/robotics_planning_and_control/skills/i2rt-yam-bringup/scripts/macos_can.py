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
"""Portable macOS & Windows CAN bus bridge for i2rt (gs_usb, PCAN, SLCAN)."""

from __future__ import annotations

import atexit
import ctypes.util
import importlib
import os
import platform
import queue
import re
import sys
import threading
import time
from typing import Any

import can

_INSTALLED = False
_HEALTH_CHECKED_KEYS: set[tuple[int, int]] = set()
_RX_READ_TIMEOUT_MS = 20


def _platform_name() -> str:
  return platform.system().lower()


def _import_usb_libusb1() -> Any:
  return importlib.import_module("usb.backend.libusb1")


def _import_usb_core() -> Any:
  return importlib.import_module("usb.core")


def _import_usb_util() -> Any:
  return importlib.import_module("usb.util")


def _import_gs_usb_mod() -> Any:
  return importlib.import_module("gs_usb.gs_usb")


def _import_gs_usb_frame_mod() -> Any:
  return importlib.import_module("gs_usb.gs_usb_frame")


def _libusb_package_candidates() -> tuple[str, ...]:
  """Returns the bundled libusb shared library path from `libusb-package`."""
  try:
    pkg = importlib.import_module("libusb_package")
  except ImportError:
    return ()
  lib_path = pkg.get_library_path()
  if not lib_path:
    return ()
  return (str(lib_path),)


def _macos_libusb_candidates() -> tuple[str, ...]:
  return (
      "/opt/homebrew/lib/libusb-1.0.dylib",  # Apple Silicon Homebrew
      "/usr/local/lib/libusb-1.0.dylib",  # Intel Homebrew
      "/opt/local/lib/libusb-1.0.dylib",  # MacPorts
      *_libusb_package_candidates(),
  )


def _windows_libusb_candidates() -> tuple[str, ...]:
  cands = list(_libusb_package_candidates())
  if sys.executable:
    cands.append(
        os.path.join(os.path.dirname(sys.executable), "libusb-1.0.dll")
    )
  return tuple(cands)


def _ensure_libusb() -> Any:
  """Ensures pyusb locates libusb-1.0 on macOS and Windows."""
  libusb1 = _import_usb_libusb1()
  plat = _platform_name()

  def _find_libusb(name: str) -> str | None:
    if plat == "windows":
      for path in _windows_libusb_candidates():
        if os.path.exists(path):
          return path
      return ctypes.util.find_library(name)
    found = ctypes.util.find_library(name)
    if found:
      return found
    for path in _macos_libusb_candidates():
      if os.path.exists(path):
        return path
    return None

  backend = (
      libusb1.get_backend(find_library=_find_libusb)
      if plat == "windows"
      else libusb1.get_backend()
  )
  if backend is None:
    backend = (
        libusb1.get_backend()
        if plat == "windows"
        else libusb1.get_backend(find_library=_find_libusb)
    )
  if backend is None:
    if plat == "windows":
      raise RuntimeError(
          "libusb-1.0 not found on Windows. Run `pip install libusb-package "
          "gs-usb pyusb` and bind the adapter to WinUSB (e.g. via Zadig)."
      )
    raise RuntimeError(
        "libusb-1.0 not found on macOS. Install via Homebrew (`brew install "
        "libusb`) or `pip install libusb-package`."
    )
  # Patch libusb1.get_backend so libraries calling it with no args succeed.
  orig_get_backend = libusb1.get_backend
  if not getattr(orig_get_backend, "_usb_can_patched", False):

    def _patched_get_backend(find_library: Any = None) -> Any:
      return orig_get_backend(find_library=find_library or _find_libusb)

    _patched_get_backend._usb_can_patched = True  # pylint: disable=protected-access
    libusb1.get_backend = _patched_get_backend
  return backend


_ensure_macos_libusb = _ensure_libusb


def _leave_stm32_dfu_if_present(backend: Any) -> bool:
  """If an STM32 ROM DFU device (0483:df11) waits on USB, boots to flash."""
  usb_core = _import_usb_core()
  dfu_devs = list(
      usb_core.find(
          find_all=True, idVendor=0x0483, idProduct=0xDF11, backend=backend
      )
  )
  if not dfu_devs:
    return False
  for d_dfu in dfu_devs:
    try:
      st = d_dfu.ctrl_transfer(0xA1, 3, 0, 0, 6)
      if st[4] == 10:  # dfuERROR -> DFU_CLRSTATUS
        d_dfu.ctrl_transfer(0x21, 4, 0, 0, None)
        d_dfu.ctrl_transfer(0xA1, 3, 0, 0, 6)
      # Set Address Pointer to 0x08000000 and advance state dfuDNBUSY -> dfuDNLOAD-IDLE
      d_dfu.ctrl_transfer(0x21, 1, 0, 0, bytes([0x21, 0x00, 0x00, 0x00, 0x08]))
      d_dfu.ctrl_transfer(0xA1, 3, 0, 0, 6)
      d_dfu.ctrl_transfer(0xA1, 3, 0, 0, 6)
      # 0-byte DFU_DNLOAD + GETSTATUS triggers leave/manifest reset
      d_dfu.ctrl_transfer(0x21, 1, 0, 0, b"")
      try:
        d_dfu.ctrl_transfer(0xA1, 3, 0, 0, 6)
      except Exception:
        pass
    except Exception:
      pass
  time.sleep(2.0)
  return True


def _find_dfu_interface_number(usb_dev: Any) -> int | None:
  """Returns the bInterfaceNumber of a USB DFU runtime interface if exposed."""
  try:
    cfg = usb_dev.get_active_configuration()
    for intf in cfg:
      if intf.bInterfaceClass == 0xFE and intf.bInterfaceSubClass == 0x01:
        return int(intf.bInterfaceNumber)
  except Exception:
    pass
  return None


def _scan_sorted_gs_usb() -> list[Any]:
  """Scans gs_usb adapters sorted deterministically by (bus, address)."""
  gs_usb_mod = _import_gs_usb_mod()
  devs = list(gs_usb_mod.GsUsb.scan())
  devs.sort(
      key=lambda d: (int(d.gs_usb.bus or 0), int(d.gs_usb.address or 0))
  )
  return devs


def _parse_adapter_index(channel: Any) -> int:
  """Maps 'can0' -> 0, 'can1' -> 1, 0 -> 0, etc."""
  if isinstance(channel, int):
    return max(0, channel)
  m = re.search(r"(\d+)$", str(channel))
  return int(m.group(1)) if m else 0


def _ensure_gs_usb_healthy(idx: int, bitrate: int, backend: Any) -> None:
  """Motor-independent loopback check on EP 0x81; DFU-reboots only on macOS."""
  usb_util = _import_usb_util()
  gs_usb_mod = _import_gs_usb_mod()
  gs_usb_frame_mod = _import_gs_usb_frame_mod()
  DeviceMode = gs_usb_mod.DeviceMode  # pylint: disable=invalid-name
  GsUsbFrame = gs_usb_frame_mod.GsUsbFrame  # pylint: disable=invalid-name
  plat = _platform_name()

  if plat == "darwin":
    _leave_stm32_dfu_if_present(backend)
  devs = _scan_sorted_gs_usb()
  if idx >= len(devs):
    raise can.CanInitializationError(
        f"Requested CAN adapter index {idx}, but found {len(devs)} gs_usb"
        " device(s)."
    )
  g = devs[idx]
  key = (int(g.gs_usb.bus or 0), int(g.gs_usb.address or 0))
  if key in _HEALTH_CHECKED_KEYS:
    return

  # Silent internal loopback probe (never transmits onto physical CAN wires).
  if not (
      g.device_capability.feature & gs_usb_mod.GS_CAN_MODE_LOOP_BACK
  ):
    _HEALTH_CHECKED_KEYS.add(key)
    return

  usb_util.claim_interface(g.gs_usb, 0)
  ok_ep81 = False
  try:
    bt = can.BitTiming.from_sample_point(
        f_clock=g.device_capability.fclk_can,
        bitrate=bitrate,
        sample_point=87.5,
    )
    g.set_timing(
        prop_seg=1,
        phase_seg1=bt.tseg1 - 1,
        phase_seg2=bt.tseg2,
        sjw=bt.sjw,
        brp=bt.brp,
    )
    flags = (
        gs_usb_mod.GS_CAN_MODE_LOOP_BACK | gs_usb_mod.GS_CAN_MODE_HW_TIMESTAMP
    ) & g.device_capability.feature
    g.device_flags = flags
    g.gs_usb.ctrl_transfer(
        0x41,
        gs_usb_mod._GS_USB_BREQ_MODE,  # pylint: disable=protected-access
        0,
        0,
        DeviceMode(gs_usb_mod.GS_CAN_MODE_START, flags).pack(),
    )
    g.send(GsUsbFrame(can_id=0x7FF, data=[0] * 8))
    t0 = time.monotonic()
    while time.monotonic() - t0 < 0.03:
      try:
        if g.read(frame=GsUsbFrame(), timeout_ms=2):
          ok_ep81 = True
          break
      except Exception:  # pylint: disable=broad-exception-caught
        break
    g.stop()
    for _ in range(32):
      try:
        if not g.read(frame=GsUsbFrame(), timeout_ms=2):
          break
      except Exception:  # pylint: disable=broad-exception-caught
        break
  finally:
    try:
      usb_util.release_interface(g.gs_usb, 0)
    except Exception:  # pylint: disable=broad-exception-caught
      pass
    if plat == "windows" and hasattr(usb_util, "dispose_resources"):
      try:
        usb_util.dispose_resources(g.gs_usb)
      except Exception:  # pylint: disable=broad-exception-caught
        pass

  if ok_ep81:
    _HEALTH_CHECKED_KEYS.add(key)
    return

  if plat != "darwin":
    _HEALTH_CHECKED_KEYS.add(key)
    return

  # EP 0x81 is wedged from a prior unclosed reset; reboot via runtime DFU.
  dfu_intf = _find_dfu_interface_number(g.gs_usb)
  if dfu_intf is not None:
    try:
      g.gs_usb.ctrl_transfer(0x21, 0, 1000, dfu_intf, None)
    except Exception:  # pylint: disable=broad-exception-caught
      pass
    time.sleep(1.5)
    _leave_stm32_dfu_if_present(backend)
    refreshed = _scan_sorted_gs_usb()
    if idx < len(refreshed):
      new_key = (
          int(refreshed[idx].gs_usb.bus or 0),
          int(refreshed[idx].gs_usb.address or 0),
      )
      _HEALTH_CHECKED_KEYS.add(new_key)


class MacGsUsbBus(can.BusABC):
  """Thread-safe macOS/Windows gs_usb Bus draining TX echoes continuously."""

  def __init__(
      self, channel: Any = "can0", bitrate: int = 1000000, **kwargs: Any
  ) -> None:
    usb_util = _import_usb_util()
    gs_usb_mod = _import_gs_usb_mod()
    gs_usb_frame_mod = _import_gs_usb_frame_mod()
    DeviceMode = gs_usb_mod.DeviceMode  # pylint: disable=invalid-name
    GsUsbFrame = gs_usb_frame_mod.GsUsbFrame  # pylint: disable=invalid-name

    self._GsUsbFrame = GsUsbFrame
    self._NONE_ECHO_ID = gs_usb_frame_mod.GS_USB_NONE_ECHO_ID
    self._usb_util = usb_util
    self._platform = _platform_name()

    backend = _ensure_libusb()
    idx = _parse_adapter_index(channel)
    _ensure_gs_usb_healthy(idx, bitrate, backend)

    devs = _scan_sorted_gs_usb()
    if idx >= len(devs):
      raise can.CanInitializationError(
          f"Cannot open {channel!r}: found {len(devs)} gs_usb device(s)."
      )
    self.gs_usb = devs[idx]
    self.dev = self.gs_usb.gs_usb
    self.channel_info = str(channel)
    self._tx_lock = threading.Lock()
    self._lifecycle_lock = threading.Lock()
    self._rx_queue: queue.Queue[can.Message] = queue.Queue(maxsize=2048)
    self._stop_rx = threading.Event()
    self._closed = False

    usb_util.claim_interface(self.dev, 0)
    try:
      bt = can.BitTiming.from_sample_point(
          f_clock=self.gs_usb.device_capability.fclk_can,
          bitrate=bitrate,
          sample_point=87.5,
      )
      self.gs_usb.set_timing(
          prop_seg=1,
          phase_seg1=bt.tseg1 - 1,
          phase_seg2=bt.tseg2,
          sjw=bt.sjw,
          brp=bt.brp,
      )
      flags = (
          gs_usb_mod.GS_CAN_MODE_NORMAL | gs_usb_mod.GS_CAN_MODE_HW_TIMESTAMP
      ) & self.gs_usb.device_capability.feature
      self.gs_usb.device_flags = flags
      self.dev.ctrl_transfer(
          0x41,
          gs_usb_mod._GS_USB_BREQ_MODE,  # pylint: disable=protected-access
          0,
          0,
          DeviceMode(gs_usb_mod.GS_CAN_MODE_START, flags).pack(),
      )
      for _ in range(64):
        if not self.gs_usb.read(frame=GsUsbFrame(), timeout_ms=2):
          break
    except BaseException:
      self._closed = True
      try:
        usb_util.release_interface(self.dev, 0)
      except Exception:  # pylint: disable=broad-exception-caught
        pass
      if self._platform == "windows" and hasattr(usb_util, "dispose_resources"):
        try:
          usb_util.dispose_resources(self.dev)
        except Exception:  # pylint: disable=broad-exception-caught
          pass
      raise

    self._rx_thread = threading.Thread(
        target=self._rx_loop, name="gs-usb-rx", daemon=True
    )
    self._rx_thread.start()
    atexit.register(self.shutdown)
    super().__init__(channel=channel, **kwargs)

  def _rx_loop(self) -> None:
    while not self._stop_rx.is_set() and not self._closed:
      rf = self._GsUsbFrame()
      try:
        ok = self.gs_usb.read(frame=rf, timeout_ms=_RX_READ_TIMEOUT_MS)
      except Exception:  # pylint: disable=broad-exception-caught
        if self._stop_rx.is_set() or self._closed:
          break
        time.sleep(0.002)
        continue
      if not ok:
        continue
      if rf.echo_id != self._NONE_ECHO_ID:
        continue
      rx_msg = can.Message(
          timestamp=rf.timestamp_us / 1e6,
          arbitration_id=rf.can_id & 0x7FF,
          is_extended_id=False,
          dlc=rf.can_dlc,
          data=bytes(rf.data[: rf.can_dlc]),
      )
      try:
        self._rx_queue.put_nowait(rx_msg)
      except queue.Full:
        try:
          self._rx_queue.get_nowait()
        except queue.Empty:
          pass
        try:
          self._rx_queue.put_nowait(rx_msg)
        except queue.Full:
          pass

  def send(self, msg: can.Message, timeout: float | None = None) -> None:
    del timeout
    with self._tx_lock:
      if self._closed:
        return
      frame = self._GsUsbFrame(can_id=msg.arbitration_id, data=list(msg.data))
      self.gs_usb.send(frame)

  def _recv_internal(
      self, timeout: float | None
  ) -> tuple[can.Message | None, bool]:
    if self._closed and self._rx_queue.empty():
      return None, False
    if timeout is not None and float(timeout) <= 0.0:
      try:
        return self._rx_queue.get_nowait(), False
      except queue.Empty:
        return None, False
    wait_s = 0.010 if timeout is None else max(0.008, float(timeout))
    try:
      return self._rx_queue.get(timeout=wait_s), False
    except queue.Empty:
      return None, False

  def shutdown(self) -> None:
    with self._lifecycle_lock:
      if self._closed:
        return
      self._closed = True
      self._stop_rx.set()
    # Allow DMChainCanInterface control thread to observe running=False.
    time.sleep(0.04)
    if self._rx_thread.is_alive():
      self._rx_thread.join(timeout=0.5)
    with self._tx_lock:
      try:
        self.gs_usb.stop()
        for _ in range(32):
          if not self.gs_usb.read(frame=self._GsUsbFrame(), timeout_ms=2):
            break
      except Exception:  # pylint: disable=broad-exception-caught
        pass
      try:
        self._usb_util.release_interface(self.dev, 0)
      except Exception:  # pylint: disable=broad-exception-caught
        pass
      if self._platform == "windows" and hasattr(
          self._usb_util, "dispose_resources"
      ):
        try:
          self._usb_util.dispose_resources(self.dev)
        except Exception:  # pylint: disable=broad-exception-caught
          pass
    atexit.unregister(self.shutdown)
    super().shutdown()


UsbGsUsbBus = MacGsUsbBus


def _patch_i2rt_clean_error_drain() -> None:
  """Ensures DMSingleMotorCanInterface.clean_error drains all 3 0xFB replies."""
  try:
    dm_driver = importlib.import_module("i2rt.motor_drivers.dm_driver")
  except ImportError:
    return
  dm_cls = getattr(dm_driver, "DMSingleMotorCanInterface", None)
  if dm_cls is None or getattr(dm_cls, "_macos_clean_error_patched", False):
    return
  orig_clean_error = dm_cls.clean_error

  def _clean_error_and_drain(self: Any, motor_id: int) -> None:
    orig_clean_error(self, motor_id)
    self._drain_bus(timeout_s=0.02, idle_count=4)

  dm_cls.clean_error = _clean_error_and_drain
  dm_cls._macos_clean_error_patched = True


def install_mac_can(
    interface: str | None = None,
    backend_channel: str | int | None = None,
    bitrate: int = 1000000,
) -> None:
  """Bridges i2rt's socketcan ('can0', 'can1', ...) onto macOS/Windows USB CAN.

  Safe no-op on Linux. On macOS and Windows, auto-detects `gs_usb` adapters
  (candleLight / CANable / I2RT USB-CAN) or honors `interface` /
  `I2RT_USB_CAN_INTERFACE` / `I2RT_MAC_CAN_INTERFACE` (e.g. `'gs_usb'`,
  `'pcan'`, `'slcan'`, `'kvaser'`) and `backend_channel` /
  `I2RT_USB_CAN_CHANNEL` / `I2RT_MAC_CAN_CHANNEL`.
  """
  global _INSTALLED
  plat = _platform_name()
  if plat not in ("darwin", "windows") or _INSTALLED:
    return

  _patch_i2rt_clean_error_drain()
  chosen_if = (
      (
          interface
          or os.environ.get("I2RT_USB_CAN_INTERFACE")
          or os.environ.get("I2RT_MAC_CAN_INTERFACE")
          or ""
      )
      .strip()
      .lower()
  )
  chosen_ch = (
      backend_channel
      or os.environ.get("I2RT_USB_CAN_CHANNEL")
      or os.environ.get("I2RT_MAC_CAN_CHANNEL")
  )

  orig_bus = can.interface.Bus

  def _usb_bus_factory(
      channel: Any = None, *args: Any, **kwargs: Any
  ) -> can.BusABC:
    req_if = (kwargs.get("interface") or kwargs.get("bustype") or "").lower()
    is_socketcan = req_if == "socketcan" or (
        isinstance(channel, str) and channel.startswith("can")
    )
    if not is_socketcan:
      return orig_bus(channel, *args, **kwargs)

    kwargs.pop("bustype", None)
    kwargs.pop("interface", None)
    bus_bitrate = int(kwargs.pop("bitrate", bitrate))

    target_if = chosen_if
    if not target_if:
      try:
        backend = _ensure_libusb()
        if plat == "darwin":
          _leave_stm32_dfu_if_present(backend)
        if _scan_sorted_gs_usb():
          target_if = "gs_usb"
      except Exception:  # pylint: disable=broad-exception-caught
        pass
    if not target_if:
      target_if = "pcan"

    if target_if == "gs_usb":
      return MacGsUsbBus(
          channel=chosen_ch if chosen_ch is not None else (channel or "can0"),
          bitrate=bus_bitrate,
          **kwargs,
      )

    idx = _parse_adapter_index(channel)
    real_ch = chosen_ch
    if real_ch is None:
      real_ch = f"PCAN_USBBUS{idx + 1}" if target_if == "pcan" else channel
    return orig_bus(
        real_ch, interface=target_if, bitrate=bus_bitrate, **kwargs
    )

  can.interface.Bus = _usb_bus_factory
  if getattr(can, "Bus", None) is orig_bus:
    can.Bus = _usb_bus_factory
  _INSTALLED = True


install_usb_can = install_mac_can
