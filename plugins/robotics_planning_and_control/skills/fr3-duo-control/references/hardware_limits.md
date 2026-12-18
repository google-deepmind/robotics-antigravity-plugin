# Franka Research 3 Duo Hardware Limits, Mount Geometry & Sensor Specs

## 1. FR3 7-DOF Arm Joint & Dynamic Limits (Per Arm)

| Joint | Position Min (`rad`) | Position Max (`rad`) | IK Safety Margin (`rad`) | HW Max Vel (`rad/s`) | Bring-Up Vel Cap (`kIgnore` / `kEnforce`) | Max Torque (`Nm`) | Max Accel (`rad/s^2`) | Max Jerk (`rad/s^3`) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `fr3_joint1` | `-2.7437` | `+2.7437` | `0.025` | `2.62` | `0.262` (`15 deg/s`) / `0.524` (`30 deg/s`) | `87.0` | `7.5` | `3500` |
| `fr3_joint2` | `-1.7837` | `+1.7837` | `0.025` | `2.62` | `0.262` / `0.524` | `87.0` | `7.5` | `3500` |
| `fr3_joint3` | `-2.9007` | `+2.9007` | `0.025` | `2.62` | `0.262` / `0.524` | `87.0` | `9.5` | `4500` |
| `fr3_joint4` | `-3.0421` | `-0.1518` | **`0.100`** (`[-2.9421, -0.2518]`) | `2.62` | `0.262` / `0.524` | `87.0` | `9.5` | `4500` |
| `fr3_joint5` | `-2.8065` | `+2.8065` | `0.025` | `5.26` | `0.262` / `0.524` | `12.0` | `9.5` | `4500` |
| `fr3_joint6` | `+0.5445` | `+4.5169` | `0.025` | `4.18` | `0.262` / `0.524` | `12.0` | `9.5` | `4500` |
| `fr3_joint7` | `-3.0159` | `+3.0159` | `0.025` | `5.26` | `0.262` / `0.524` | `12.0` | `9.5` | `4500` |

* **Mandatory J4 `0.100 rad` padding & `-2.80 rad` self-collision guard:**
  Clamp `fr3_joint4` to `[-2.9421, -0.2518] rad` (`posture_cost >= 1e-2`,
  `posture_gain >= 0.5`; `20-35 mrad` gravity droop near `-3.0421 rad` trips
  the soft reflex). In addition, `Fr3DuoSafetyChecker` enforces
  `J4 >= -2.80 rad` during normal motion because Franka firmware's internal
  `self_collision_avoidance_violation` envelope activates around `J4 <= -2.90`
  rad (especially with high `J6`; calibration poses stay at `J4 >= -2.62 rad`
  and `home()` lifts/unfolds folded starts clear of `-2.80 rad`). Trajectories
  starting folded below `-2.80 rad` (e.g., front-edge cuff-touch) are only
  permitted if they monotonically unfold `J4` above `-2.80 rad`.
* **Accel/jerk & impedance:** `FR3_HW_MAX_ACC_RAD_S2` caps J1-J2 at
  `7.5 rad/s^2` (`3500 rad/s^3` jerk) and J3-J7 at `9.5` / `4500`. Nominal gains
  `Kp = (600, 600, 600, 600, 250, 150, 50) Nm/rad`,
  `Kd = (30, 30, 30, 30, 10, 10, 5) Nm*s/rad`.
* **Canonical rest poses (`DEFAULT_REST_POSE_RAD`, `rad`):**
  `left = (0.90, -0.30, -0.4330, -2.1180, 0.8727, 1.9509, -0.7647)`,
  `right = (-0.90, -0.30, 0.4330, -2.1180, -0.8727, 1.9509, 0.7647)`.

## 2. Coordinate Frame & Menagerie Mount Geometry

All Cartesian poses and wrenches use Duo **`base` (`franka_fr3_duo_world`)**:
`+X` forward (`[0.15, 0.95] m`), `+Y` robot-left / operator-right facing
pedestal (`[-0.55, +0.55] m`), `+Z` up (`z_table_m` ~ `[-0.03, +0.05] m`;
inter-arm clearance `>= 0.030 m`).

* **Pedestal bracket & tabletop refs:** See
  [fr3_duo_dimensions_reference.png](../assets/fr3_duo_dimensions_reference.png).
  `base` origin sits `0.163887 m` below center bracket underside, front lip at
  `x = +0.08437 m`. ALOHA tabletop defaults (`1.22 x 0.74 x 0.04 m`): `z_m = 0`,
  `x_front_m = 0.33437 m` (via `cfg.table_box_bounds`).
* **Canonical MJCF (`fr3_model.build_fr3_duo_mjcf()`):** Assembles
  `mujoco_menagerie` (`franka_fr3_duo/fr3_duo_with_spine.xml` +
  `robotiq_2f85/2f85.xml`), normalizes `{left,right}_fr3v2_*` ->
  `{left,right}/fr3_*`, mounts 2F-85 at `{side}_attachment_site` (`+90 deg Z`),
  and places cameras on `head_link` and `{side}/fr3_link7`.
* **Mounts (`wxyz`):** `left/fr3_link0` `pos=(0.037, 0.05018, 0.05)` m,
  `quat=(0.865807, -0.436878, 0.0222879, -0.242939)` (`right` mirrored);
  `head_camera_{left,right}` `pos=(0.069440, 0.0/-0.063, 0.230128)` m,
  `quat=(0.643441, 0.293230, -0.293230, -0.643441)` (`63 mm` baseline);
  `wrist_camera_{left,right}` `pos=(0.0639045, 0.0, 0.173407)` m,
  `quat=(0.122788, 0.696364, 0.696364, 0.122788)`.
* **Flange-to-pinch, 4-bar plunge & `O_T_EE`:**
  `FLANGE_TO_PINCH_POS_M = [0.0, 0.0, 0.1558]` m (`0.145 m` closed `pinch_site`
  from gripper base; `~11.4 mm` open-to-closed 4-bar stroke with closed tips
  extending `+17.7 mm`, `CLOSED_GRIPPER_TIP_OFFSET_Z_M`, past `pinch_site`). For
  top-down tabletop grasps, keep `pinch_site` at
  `z >= z_table_m + 0.025..0.030 m` so downward finger plunge clears the table
  instead of tripping `cartesian_reflex`; if tabletop contact trips it, open the
  gripper first before calling `robot.recover_errors()`, then lift clear.
  `pylibfranka` `O_T_EE` is column-major (`reshape((4, 4), order="F")`) in local
  `link0`; transform by `T_base_arm` before comparing with `base` FK.
* **`pinch_site` local axes & 2F-85 pad offsets:** `+Z` = approach (palm toward
  fingertips), `±Y` = jaw-closing axis, `+X` = pad width (`22 mm`). Distal
  contact box `pad_box1` (`18.75 mm` tall along `Z`) centers at `-5.0 mm` open /
  `+8.3 mm` closed along `+Z` from `pinch_site` (pad tips at `+4.4 mm` open /
  `~+17.7 mm` closed; account for closed tip reach above `z_table_m`).

## 3. Robotiq 2F-85 USB/RS-485 Modbus RTU Specifications

* **Transport:** `115200` baud, `8N1`, parity `None`, Modbus unit ID `9`; bind
  via `/dev/serial/by-id/...` or udev symlinks.
* **Registers:** Write (`0x10`, `0x03E8..0x03EA`): byte 0 `rACT | (rGTO << 3)`,
  byte 3 `rPR`, byte 4 `rSP`, byte 5 `rFR`. Read (`0x04`, `0x07D0..0x07D2`):
  byte 0 `gACT`/`gGTO`/`gSTA`/`gOBJ` (`0`=moving, `1`=outer, `2`=inner stall,
  `3`=target), byte 2 `gFLT`, byte 3 `gPR`, byte 4 `gPO`, byte 5 `gCU`
  (`10 * raw mA`).
* **Closure physics:** `0.0`=`85 mm` open (`0`), `1.0`=`0 mm` closed (`255`);
  `~160 ms` deadtime, `~950 ms` stroke. Empty pads touch at `raw=210..231`
  (`0.82-0.91`, `~26 N`). `bringup.py calibrate-grippers` saves `gripper_ratios`
  so `is_object_grasped` checks `obj_status == 2` and
  `position_ratio < calibrated_closed_ratio - 0.025` (`< 0.80` uncalibrated).

## 4. 4-Camera Perception Specs & Optical Frame Conversion

| Canonical Stream | Hardware Sensor | Resolution & FPS | Nominal Intrinsics (`HD720`) | Notes |
| :--- | :--- | :---: | :---: | :--- |
| `head_camera_left` | Stereolabs ZED Mini (left half of `2560x720` UVC) | `1280x720 @ 30 Hz` | `fx=fy=710.0, cx=640, cy=360` | `63.0 mm` baseline; `SN<serial>.conf` rectified |
| `head_camera_right` | Stereolabs ZED Mini (right half of `2560x720` UVC) | `1280x720 @ 30 Hz` | `fx=fy=710.0, cx=640, cy=360` | Right stereo view (`-0.063 m` baseline offset) |
| `wrist_camera_left` | Intel RealSense D405 (`pyrealsense2`) | `1280x720 @ 30 Hz` | `fx=fy=635.0, cx=640, cy=360` | `0.07-0.50 m` RGB-D; EEPROM intrinsics + aligned depth |
| `wrist_camera_right` | Intel RealSense D405 (`pyrealsense2`) | `1280x720 @ 30 Hz` | `fx=fy=635.0, cx=640, cy=360` | Opposing orientation via tilted FK (never rotate pixels) |

* **Frame transform:** MuJoCo looks along `-Z_cam` (`+Y` up); OpenCV looks along
  `+Z_cam` (`+Y` down). Convert via
  `R_world_cv = R_world_mj @ np.diag([1.0, -1.0, -1.0])`.

## 5. Linux USB / RS-485 / V4L2 Ops & Hardware Quirks

* **Permissions & busy ports:** Add user once (`re-login` needed) and check
  conflicting processes before `probe` or live motion. Over remote SSH when
  nobody is logged into the physical desktop console, `systemd-logind` assigns
  `/dev/video*` `uaccess` ACLs to `gdm-greeter` instead of `$USER`; either add
  `$USER` to `video` (or apply immediate `setfacl`) or sign in locally:
  ```bash
  sudo usermod -aG video,dialout "$USER"
  sudo setfacl -m u:"$USER":rw /dev/video*   # immediate (no re-login needed)
  fuser -v /dev/ttyUSB* /dev/video*
  ```
* **Robotiq FTDI & ZED Mini udev:** Robotiq uses FTDI `0403:6015` (FT231X);
  ignore `0403:6014` (FT232H / Dynamixel U2D2 teleop). Inspect stable paths
  with `ls -l /dev/serial/by-id`. Pin `/dev/robotiq_gripper_{left,right}` (and
  grant headless SSH R/W access to ZED Mini `2b03` V4L2 nodes) in
  `/etc/udev/rules.d/99-fr3-duo.rules` for deterministic `bind --auto`:
  ```text
  SUBSYSTEM=="tty", ATTRS{idVendor}=="0403", ATTRS{idProduct}=="6015", ATTRS{serial}=="<FTDI_SN>", SYMLINK+="robotiq_gripper_left", MODE="0666", ATTR{latency_timer}="1"
  SUBSYSTEM=="video4linux", ATTRS{idVendor}=="2b03", MODE="0666"
  ```
* **FTDI `latency_timer`:** Default `16 ms` adds Modbus jitter; lower to `1 ms`:
  ```bash
  echo 1 | sudo tee /sys/bus/usb-serial/devices/ttyUSB*/latency_timer
  ```
* **ZED Mini (`2b03`) & `.conf`:** `2560x720` SBS UVC (`CAP_V4L2`,
  `BUFFERSIZE=1`; `v4l2-ctl --list-devices`). Its OV580 video node omits
  `iSerialNumber`, while the companion `2b03` HID USB device exposes the serial
  under `/sys/bus/usb/devices/*/serial`. Calibration downloads from
  `https://calib.stereolabs.com/?SN=<digits>` to
  `~/.cache/zed/settings/SN<digits>.conf` (also `/usr/local/zed/settings`; set
  `cameras.zed_conf_path` offline). `V4L2Camera` handles 15-45 frame OV580 AE
  settling and stale-buffer flushing.
* **RealSense D405 (`8086`):** Open via `pyrealsense2` by serial
  (`rs.context().query_devices()`), never raw V4L2. Undistort RGB with
  `cv2.INTER_LINEAR` and aligned `float32` depth with `cv2.INTER_NEAREST`
  (`borderValue=0.0`) to prevent smeared depth edges.
