# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Overview

ROS 2 workspace for Tiangong 2 Pro dual-arm LQR control.

The workspace hosts **two independent systems** that share no build-time dependency and are coupled only at runtime, over two ROS topics:

| System | Location | Stack | Role |
|---|---|---|---|
| LQR control stack | `src/` | C++17, ROS 2 Jazzy, Pinocchio | arbitration → LQR → joint commands |
| Teleoperation / data-collection stack | `astrabot_data_collection-cn_data_collection_0303/` | Python 3.12 + Rust, [dora-rs](https://github.com/dora-rs/dora) | VR headset ingest, retargeting, LeRobot recording |

The coupling topics are `/reference/pose` (downstream commands, `std_msgs/String` holding JSON) and `/joint_states` (upstream state). The MPC sections of `docs/vr_teleop_architecture.md` are historical.

## Environment & Build

Run the following commands in `/home/ws` in the `tiangong2pro_jazzy` container.

```bash
./build.sh
```

`build.sh` loads Jazzy and builds the control packages with Pinocchio and Coal. Source `install/setup.bash` after building.

Single package (much faster for iteration):

```bash
colcon build --packages-select tiangong2pro_hardware   # add --base-paths src if run from the root
source install/setup.bash                              # required before any ros2 command
```

For the LQR self-test enable BUILD_TESTING in tiangong2pro_differential_ik and run CTest.

## Running the stack

Real robot — start in this order, each in its own terminal:

```bash
./start_livekit.sh          # livekit-server --dev --bind 0.0.0.0 --port 7882
./start_livekit_srv.sh      # token service (:5000) for the headset
./start_control.sh          # hardware only — real_robot.launch.py, flock-guarded
./start_differential_ik.sh  # LQR and arbitration
./start_data_collection.sh  # dora run tiangong2pro_data_collection.yaml
```

Use `start_tiangong2pro_rviz.sh` for RViz simulation or `start_tiangong2pro.sh --no-replay` for Gazebo. The vendor SDK (`body_control`, running on the motion-control x86 at `192.168.41.1`) must already be up — the hardware interface sends **nothing at all** when `/arm/status` is silent, not even zeros.

## Package Architecture

Custom packages (the actual development):

**Tiangong 2 Pro real-robot path — the current focus:**

- **`tiangong2pro_differential_ik`** — LQR controller and RViz simulation. The real robot launch is in `tiangong2pro_urdf`.
- **`tiangong2pro_hardware`** — the real-robot `hardware_interface::SystemInterface` plugin (`Tiangong2ProBodyHW` in `src/body_hw.cpp`), wrapping the vendor SDK topics. Subscribes `/arm/status` (`MotorStatusMsg`, position/velocity readback) and `/power/board/key_status` (soft e-stop latch); publishes `/arm/cmd_pos` (`CmdSetMotorPosition`) as its **only** downlink. `write()` is a **pure forwarding layer**: it reads the position command interface, fills `motor_id`/`spd`/`cur` from the URDF per-joint params, and publishes — every cycle (~200 Hz). It does **no** clamping, rate limiting, arming ramp, or command watchdog; those belong to LQR/arbitration above it and to the vendor driver below it. The only gate left is the e-stop latch: while latched `write()` sends nothing, and to clear the latch call the `~/clear_estop` service. Two consequences worth knowing: the per-joint `pos_min`/`pos_max` params were removed from the URDF, and because there is no arming, the **upstream LQR must be ready with its reference at the current pose before the hardware interface activates** — otherwise the first `write()` commands the controller's initial value and the arm jumps. **Never `ros2 topic pub /arm/cmd_pos` by hand** — it fights the plugin's ~200 Hz stream.
- **`tiangong2pro_urdf`** — URDF, meshes, and ros2_control xacros. `ros2_control/tiangong2pro_real_control.xacro` (real) vs `..._gazebo_control.xacro` (sim); `config/real_controllers.yaml` is identical to `gazebo_controllers.yaml` apart from a blank line — same controller names, joint order and interface names — which is what makes sim→real migration seamless. Only the 14 arm joints are registered — legs, waist and head are not.
- **`bodyctrl_msgs`** — the vendor upper-body SDK message package (no nodes). Only the `/arm/cmd_pos` path is actually implemented by the hardware plugin; `cmd_ctrl` / `cmd_vel` / `cmd_dis` message types are registered as reserved hooks.

- **`astrabot_arbitration`** — `Arbitration::apply()` in `include/astrabot_arbitration/arbitration.hpp` is a priority stack. Subscribes `/reference/pose` (JSON in `std_msgs/String`: `ctrl_name`, `ctrl_priority`, per-chain `position` + `orientation` **xyzw** quaternion), publishes `/reference/cmd` (same JSON shape). Priority is `ctrl_name` → `WBMPC_*` (1..30); an **unrecognised name silently maps to `WBMPC_OTHER_CTRL` (30)**, and the stack top has 2 s of idle-release. Note the control modes documented in `config/cmd_config.yaml` (MotionLess=0, PassiveMotion=1, QuickFollow=2, SlowFollow=3, FollowPoint=4) are **not implemented** — see the traps section of the architecture doc.

VR → `/reference/pose` → arbitration → `/reference/cmd` → LQR → `/tiangong2pro_arm_forward_position_controller/commands`.

Optional pose replay uses `src/replay_ee_pose.py`. Check the dataset path before use.

## Conventions

- Comments and docs are mixed Chinese/English; match the language of the surrounding code.
- The workspace root **is** a git repository (branch `tiangong2pro-data-collection`, no remote configured). Packages under `src/` are not separate repos. The dora monorepo at `astrabot_data_collection-cn_data_collection_0303/` is checked in as a tracked subtree, not a submodule.
- `.claude/worktrees/tiangong2pro-real-hw` is a leftover nested worktree containing a stale copy of old packages. It is tracked but is not part of the real-robot path — don't work inside it.
- `src.zip` (was a ~1.2 GB archive snapshot) is no longer present on disk, though `.gitignore` still lists it.
