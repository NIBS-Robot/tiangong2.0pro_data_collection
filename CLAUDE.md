# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Overview

ROS 2 colcon workspace for MPC-based whole-body control of the Astrabot XR1 / Tiangong 2 Pro (天工2.0 Pro) dual-arm mobile humanoid, built on the OCS2 optimal control library (ROS 2 port). Builds and runs are done **inside Docker**, not on the host.

## Environment & Build

The host has ROS Humble, but this workspace targets **ROS 2 Jazzy inside the container** (`ros2-jazzy-dev:latest`, container name `ros2-ocs2-dev`, from `Dockerfile`/`compose.yml`). Pinocchio and other non-ROS deps live under `/opt/openrobots` which only exists in the container.

```bash
docker compose up -d                          # start container (mounts ./src -> /home/ws/src)
docker exec -it ros2-ocs2-dev bash            # enter it; workspace root is /home/ws
```

Inside the container at `/home/ws`:

```bash
./build.sh                                    # full build (colcon, RelWithDebInfo, low parallelism)
colcon build --packages-select astrabot_controller_bringup   # single package
source install/setup.bash                     # after build, before ros2 commands
```

`build.sh` sources `/opt/ros/jazzy/setup.bash` and prepends `/opt/openrobots` to `CMAKE_PREFIX_PATH` and `LD_LIBRARY_PATH` — any manual build or test run needs those two steps. It builds with `--base-paths src` (required: `ti_ws/` at the workspace root holds a legacy copy of the tiangong2pro packages, and colcon would otherwise hit duplicate package names) with `--packages-up-to tiangong2pro_controller_bringup astrabot_xr1_evt2_description` and deliberately uses low parallelism (`--parallel-workers 2`, `MAKEFLAGS=-j2`); CppAd code generation is memory-hungry.

The container keeps `build/`, `install/`, `log/` in a persistent Docker volume (`workspace`), while `src/` is bind-mounted from the host — edits on the host are immediately visible in the container.

Run the stack: `./start_mpc.sh` (launches `astrabot_xr1_evt2_arm.launch.py`) and `./start_gz.sh` (Gazebo sim). Helper scripts in `src/astrabot_controller_bringup/scripts/` and `src/replay_*.py` send reference commands to a running system.

Tests: the astrabot packages have their gtest blocks commented out; OCS2 library packages use `ament_add_gtest` (`colcon test --packages-select <pkg>`). There is no lint/format gate wired into the build.

## Package Architecture

Custom packages (the actual development):

- **`astrabot_controller`** — the OCS2 problem definition, adapted from `ocs2_mobile_manipulator`. Core class is `MobileManipulatorInterface` (dynamics, constraints, costs, initializer), with per-chain dynamics (`WheelBased...`, `FloatingArmManipulator...`), end-effector kinematics (`PinocchioWholeBodyKinematics`), and constraints (ZMP, upper-body, self-collision, chassis pose). Per-robot configuration lives in `config/astrabot_<variant>/task.info` (OCS2 `.info` format: model information, joint removal, eeFrames/chains, constraints) and `motion.info` (predefined motion commands per chain).
- **`astrabot_controller_bringup`** — launch files and runtime nodes. `launch/astrabot_<variant>_{arm,trunk}.launch.py` select URDF + task.info + libFolder, then include `launch/include/robot.launch.py`, which starts: `astrabot_mpc_node` (MPC optimization; wires `RosReferenceManager` + `TaskReceiver` into a `GaussNewtonDDP_MPC`/SQP/SLP solver), `astrabot_mrt_node` (MRT: tracks the MPC plan, reads real robot state via `AstrabotRobotState`, sends commands to the low-level controller named in task.info's `controller_name`/`follow_topic_name`), plus optional marker/move-server nodes and the arbitration node.
- **`astrabot_arbitration`** — arbitrates command sources. Subscribes `/reference/pose` (JSON in `std_msgs/String`: `ctrl_name`, `ctrl_priority`, per-chain `position` + `orientation` quaternion), publishes `/reference/cmd`, exposes the `trajectory_command` service and calls `trajectory_command_mpc`. Control modes per chain (left_arm/right_arm/trunk/chassis) configured in `config/cmd_config.yaml` (MotionLess=0, PassiveMotion=1, QuickFollow=2, SlowFollow=3, FollowPoint=4) for `human_interv` vs `remote_operation` scenarios.
- **`astrabot_controller_interface`** — generated interfaces: `TrajectoryCommand.srv` (ctrl_name/ctrl_priority/ctrl_chain/`nav_msgs/Path[]` ctrl_pose), actions (`MotionControl`, `GraspObject`, `MPCControlCommand`).
- **`astrabot_xr1_evt2_description`** — URDF, meshes, ros2_control xacros for the XR1 EVT2 robot; also Gazebo sim setup (`gazebo.launch.py`, `gz_sim.launch.py`, world in `worlds/`).
- **`tiangong2pro_urdf`** — URDF for the Tiangong 2 Pro robot.

Third-party/vendored under `src/`: `ocs2_ros2/` (the OCS2 MPC library port: `ocs2_core`, `ocs2_ddp`, `ocs2_mpc`, `ocs2_oc`, `ocs2_sqp`, `ocs2_slp`, `ocs2_pinocchio`, `ocs2_ros_interfaces`, robotic examples), `pinocchio` (rigid-body dynamics), `casadi`, `coal` (collision). `dataset/` holds recorded parquet teleoperation datasets (joint angles / EE poses) replayed into Gazebo by `replay_joints.py` / `replay_ee_pose.py`.

Data flow: command sources (replay scripts, RViz markers, move server, upstream SDK) → `/reference/pose` JSON → **arbitration** → MPC reference (ReferenceManager/TaskReceiver) → **astrabot_mpc_node** solver → **astrabot_mrt_node** → low-level joint trajectory/position controllers (topic names set in task.info).

## Robot Variants

Each hardware revision has its own config directory (`config/astrabot_{evt1a,evt1b,evt1c,evt11,xr1_evt2}`) and launch file. The current focus is `astrabot_xr1_evt2` (arm-only: trunk disabled via `enableTrunk false`, gripper/head joints removed in `removeJoints`, dual eeFrames `left_tcp_link`/`right_tcp_link`). Chains (`left_arm`, `right_arm`, `trunk`, `chassis`) each carry a `control_mode` in task.info.

## Conventions

- Comments and docs are mixed Chinese/English; match the language of the surrounding code.
- The workspace root is not a git repository; packages under `src/` may have their own repos.
- `src.zip` (~1.2 GB) at the workspace root is an archive snapshot — don't extract or modify it.
