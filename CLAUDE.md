# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Overview

ROS 2 colcon workspace for MPC-based whole-body control of the Tiangong 2 Pro (天工2.0 Pro) / Astrabot XR1 dual-arm humanoid, built on the OCS2 optimal control library (ROS 2 port).

The workspace hosts **two independent systems** that share no build-time dependency and are coupled only at runtime, over two ROS topics:

| System | Location | Stack | Role |
|---|---|---|---|
| MPC control stack | `src/` | C++17, ROS 2 Jazzy, OCS2 | arbitration → MPC → `ros2_control` hardware interface |
| Teleoperation / data-collection stack | `astrabot_data_collection-cn_data_collection_0303/` | Python 3.12 + Rust, [dora-rs](https://github.com/dora-rs/dora) | VR headset ingest, retargeting, LeRobot recording |

The coupling topics are `/reference/pose` (downstream commands, `std_msgs/String` holding JSON) and `/joint_states` (upstream state). Nothing in `src/` reads or writes VR data directly, and the dora monorepo does not link against OCS2. **Full chain, coordinate conventions, and a list of known traps: `docs/vr_teleop_architecture.md`.**

## Environment & Build

**ROS 2 Jazzy is installed natively at `/opt/ros/jazzy`** — builds and runs happen on the host, not in a container. (Earlier revisions of this file described a Docker workflow; this machine has no Docker, and only `jazzy` is present under `/opt/ros`.) Pinocchio and other non-ROS deps live under `/opt/openrobots`, also a host path.

```bash
./build.sh
```

`build.sh` sources `/opt/ros/jazzy/setup.bash` and prepends `/opt/openrobots` to `CMAKE_PREFIX_PATH` and `LD_LIBRARY_PATH` — any manual build or test run needs those two steps. It then runs:

```
colcon build --base-paths src --parallel-workers 2 \
  --cmake-args -DCMAKE_BUILD_TYPE=RelWithDebInfo \
  --packages-up-to tiangong2pro_controller_bringup astrabot_xr1_evt2_description \
                    tiangong2pro_urdf tiangong2pro_hardware bodyctrl_msgs
```

`tiangong2pro_urdf`, `tiangong2pro_hardware` and `bodyctrl_msgs` are listed because the real-robot path needs them and they are exactly the packages that are easy to forget when only the controller packages are named. `--base-paths src` is retained to keep colcon out of `.claude/` and the `build/`/`install/` trees. Low parallelism is deliberate — CppAd code generation is memory-hungry.

Single package (much faster for iteration):

```bash
colcon build --packages-select tiangong2pro_hardware   # add --base-paths src if run from the root
source install/setup.bash                              # required before any ros2 command
```

`build.sh` deliberately does **not** build every package; `astrabot_controller_bringup` (the previous-generation XR1 path) is not in the `--packages-up-to` list.

Tests: the astrabot packages have their gtest blocks commented out; OCS2 library packages use `ament_add_gtest` (`colcon test --packages-select <pkg>`). There is no lint/format gate wired into the build.

## Running the stack

Real robot — start in this order, each in its own terminal:

```bash
./start_livekit.sh          # livekit-server --dev --bind 0.0.0.0 --port 7882
./start_livekit_srv.sh      # token service (:5000) for the headset
./start_control.sh          # hardware only — real_robot.launch.py, flock-guarded
./start_mpc.sh              # MPC/MRT + arbitration — tiangong2pro_arm.launch.py
./start_data_collection.sh  # dora run tiangong2pro_data_collection.yaml
```

`start_tiangong2pro_real.sh` is the fuller one-shot alternative and the safer choice: it probes `/arm/status` before doing anything, waits for the controllers to become active and for `mobile_manipulator_mpc_policy` to appear, and deliberately never kills the vendor SDK process. `start_tiangong2pro.sh` is the Gazebo equivalent for Tiangong 2 Pro; `start_gz.sh` is the **legacy XR1 EVT2** simulator (`astrabot_xr1_evt2_description gz_sim.launch.py`), unrelated to the current robot. Note neither `start_mpc.sh` nor `tiangong2pro_arm.launch.py` starts RViz by default — `debug:=true` is required (it gates both RViz and `robot_state_publisher` in `launch/include/visualize.launch.py`). The vendor SDK (`body_control`, running on the motion-control x86 at `192.168.41.1`) must already be up — the hardware interface sends **nothing at all** when `/arm/status` is silent, not even zeros.

## Package Architecture

Custom packages (the actual development):

**Tiangong 2 Pro real-robot path — the current focus:**

- **`tiangong2pro_controller`** — the OCS2 problem definition for this robot, adapted from `ocs2_mobile_manipulator`. `MobileManipulatorInterface` (dynamics, constraints, costs, initializer), per-chain dynamics, end-effector kinematics, and constraints. Per-robot configuration in `config/tiangong2pro/task.info` (OCS2 `.info` format: model information, joint removal, eeFrames/chains, constraints, solver settings) and `motion.info` (predefined motion commands per chain).
- **`tiangong2pro_controller_bringup`** — launch files and runtime nodes. `launch/tiangong2pro_arm.launch.py` selects URDF + task.info + libFolder and includes `launch/include/robot.launch.py`, which starts `tiangong2pro_mpc_node`, `tiangong2pro_mrt_node` and the **arbitration node**. `launch/real_robot.launch.py` is hardware-only (no MPC, no arbitration) — it starts `ros2_control_node` via `controller_manager`.
- **`tiangong2pro_hardware`** — the real-robot `hardware_interface::SystemInterface` plugin (`Tiangong2ProBodyHW` in `src/body_hw.cpp`), wrapping the vendor SDK topics. Subscribes `/arm/status` (`MotorStatusMsg`, position/velocity readback) and `/power/board/key_status` (soft e-stop latch); publishes `/arm/cmd_pos` (`CmdSetMotorPosition`) as its **only** downlink. `write()` is a **pure forwarding layer**: it reads the position command interface, fills `motor_id`/`spd`/`cur` from the URDF per-joint params, and publishes — every cycle (~200 Hz). It does **no** clamping, rate limiting, arming ramp, or command watchdog; those belong to MPC/arbitration above it and to the vendor driver below it. The only gate left is the e-stop latch: while latched `write()` sends nothing, and to clear the latch call the `~/clear_estop` service. Two consequences worth knowing: the per-joint `pos_min`/`pos_max` params were removed from the URDF, and because there is no arming, the **upstream MPC/MRT must be ready with its reference at the current pose before the hardware interface activates** — otherwise the first `write()` commands the controller's initial value and the arm jumps. **Never `ros2 topic pub /arm/cmd_pos` by hand** — it fights the plugin's ~200 Hz stream.
- **`tiangong2pro_urdf`** — URDF, meshes, and ros2_control xacros. `ros2_control/tiangong2pro_real_control.xacro` (real) vs `..._gazebo_control.xacro` (sim); `config/real_controllers.yaml` is identical to `gazebo_controllers.yaml` apart from a blank line — same controller names, joint order and interface names — which is what makes sim→real migration seamless. Only the 14 arm joints are registered — legs, waist and head are not.
- **`bodyctrl_msgs`** — the vendor upper-body SDK message package (no nodes). Only the `/arm/cmd_pos` path is actually implemented by the hardware plugin; `cmd_ctrl` / `cmd_vel` / `cmd_dis` message types are registered as reserved hooks.

**Previous-generation Astrabot XR1 path (kept for reference, not built by `build.sh`):**

- **`astrabot_controller`** / **`astrabot_controller_bringup`** — the same OCS2 interface and bringup for the XR1 (`launch/astrabot_<variant>_{arm,trunk}.launch.py`). `tiangong2pro_*` are copies adapted from these.
- **`astrabot_xr1_evt2_description`** — URDF, meshes, ros2_control xacros and Gazebo sim setup (`gazebo.launch.py`, `gz_sim.launch.py`, `worlds/`) for XR1 EVT2.
- **`astrabot_controller_interface`** — generated interfaces: `TrajectoryCommand.srv` (used by arbitration), `GraspObject`, and the `MotionControl` / `MPCControlCommand` actions.

**Arbitration (used by both paths):**

- **`astrabot_arbitration`** — `Arbitration::apply()` in `include/astrabot_arbitration/arbitration.hpp` is a priority stack. Subscribes `/reference/pose` (JSON in `std_msgs/String`: `ctrl_name`, `ctrl_priority`, per-chain `position` + `orientation` **xyzw** quaternion), publishes `/reference/cmd` (same JSON shape), and exposes the `trajectory_command` service which forwards to `trajectory_command_mpc`. Priority is `ctrl_name` → `WBMPC_*` (1..30); an **unrecognised name silently maps to `WBMPC_OTHER_CTRL` (30)**, and the stack top has 2 s of idle-release. Note the control modes documented in `config/cmd_config.yaml` (MotionLess=0, PassiveMotion=1, QuickFollow=2, SlowFollow=3, FollowPoint=4) are **not implemented** — see the traps section of the architecture doc.

Third-party/vendored under `src/`: `ocs2_ros2/` (the OCS2 MPC port: `ocs2_core`, `ocs2_ddp`, `ocs2_mpc`, `ocs2_oc`, `ocs2_sqp`, `ocs2_slp`, `ocs2_pinocchio`, `ocs2_ros_interfaces`, robotic examples), `pinocchio`, `casadi`, `coal`.

Data flow: command sources (VR teleop over the dora stack, `src/replay_ee_pose.py`, RViz markers, move server, an upstream policy) → `/reference/pose` JSON → **arbitration** → MPC reference (ReferenceManager/TaskReceiver) → **`tiangong2pro_mpc_node`** solver → **`tiangong2pro_mrt_node`** → `/tiangong2pro_arm_forward_position_controller/commands` (the topic name is baked into task.info as `follow_topic_name`) → `Tiangong2ProBodyHW` → `/arm/cmd_pos` → vendor SDK.

`src/dataset/` holds recorded parquet teleoperation datasets (joint angles / EE poses), replayed into Gazebo by `src/replay_joints.py` / `src/replay_ee_pose.py`. It is gitignored (~1 GB) — the committed, smaller datasets live under `astrabot_data_collection-cn_data_collection_0303/projects/robot_data_collection/graph/data/`.

## Robot Variants

Each hardware revision has its own config directory (`config/astrabot_{evt1a,evt1b,evt1c,evt11,xr1_evt2}`) and launch file. **The current focus is `tiangong2pro`** (arm-only upper body), with the older `astrabot_xr1_evt2` kept as the reference implementation.

The tiangong2pro MPC model is a **fixed-base** `DefaultManipulator` (`task.info`: `manipulatorModelType 0`), with `removeJoints` fixing all 12 leg joints, `body_yaw_joint`, and the 3 head joints. This has a hard operational consequence: **the waist must be brought to zero before starting the stack**, and there is no neck controller at all.

## Conventions

- Comments and docs are mixed Chinese/English; match the language of the surrounding code.
- The workspace root **is** a git repository (branch `tiangong2pro-data-collection`, no remote configured). Packages under `src/` are not separate repos. The dora monorepo at `astrabot_data_collection-cn_data_collection_0303/` is checked in as a tracked subtree, not a submodule.
- `.claude/worktrees/tiangong2pro-real-hw` is a leftover nested worktree containing a stale copy of old packages. It is tracked but is not part of the real-robot path — don't work inside it.
- `src.zip` (was a ~1.2 GB archive snapshot) is no longer present on disk, though `.gitignore` still lists it.
