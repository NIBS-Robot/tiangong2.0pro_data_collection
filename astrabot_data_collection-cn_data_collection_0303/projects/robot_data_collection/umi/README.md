# Quest-UMI Project

The Quest-UMI package is a comprehensive framework for robotic manipulation using Quest VR controllers and UMI grippers. It supports the complete workflow from data collection to deployment.

## Overview

1. **Data Collection** - Teleoperation with Quest controllers at 30Hz
2. **Data Processing** - Preprocessing and post-processing pipelines
3. **Training** - Ray cluster distributed training with DiffPO
4. **Deployment** - Real-time policy execution on xArm robots

## Code Structure

```text
├── hardware/           # Hardware abstractions (gripper, camera, ArUco tags, transforms)
├── dataset/           # Data processing pipelines
│   ├── data_pipeline.py
│   ├── data_preprocessor.py
│   └── data_postprocessor.py
├── common/            # Utilities (LakeFS, state conversion, CV tools)
└── utils/             # Gripper detection and visualization
```


## Hardware Configuration

The `QuestUmi` class provides registry-based configuration for all hardware components:

```python
from robot_data_collection.umi.hardware.quest_umi import QuestUmi

# Load configuration for right/left arm
robot = QuestUmi.setup("quest_umi_right")  # or "quest_umi_left"

# Access components
gripper_width = robot.get_gripper_width(0.5)  # Convert action [0,1] to mm
camera_info = robot.get_camera_info(640, 480)
tag_info = robot.get_tag_info()
```

**Hardware Components:**

- **Gripper**: Bidirectional conversion between action space [0,1] and physical width (mm)
- **Camera**: Calibration parameters for multiple resolutions (640x480, 1920x1080)
- **`ArUco` Tags**: Pose estimation markers with configurable dictionary and size
- **Transforms**: 4x4 homogeneous matrices for finger-to-tag and end-effector frames

## 1. Data Collection

Quest VR teleoperation with real-time gripper detection at 30Hz. Data is automatically uploaded to LakeFS.

### Single Arm Collection

```bash
cd projects/robot_data_collection/graph
dora run xarm_umi_data_collection_v4.yaml
```

### Dual Arm Collection

```bash
cd projects/robot_data_collection/graph
dora run xarm_dual_umi_data_collection_v4.yaml
```

### Configuration Example

```yaml
- id: recorder
  envs:
    # Resume from existing dataset (comment out for new dataset)
    RESUME_PATH: lakefs://cn-dataset/<dataset_path>
    ROBOT_TYPE: xarm_umi  # or xarm_umi_dual
    SKILL_CONFIG: ../config/xarm_umi/<task>.yaml
    TASK_ID: xarm_umi:<task_name>
    COLLECTOR_NAME: <your_name>
    FPS: 30
    LIVE_UPLOAD: 1  # Auto-upload to LakeFS
    VAULT_ADDR: https://vault.tail44e147.ts.net:8200/
```

### Quest Controller Mapping

- **Button A**: Start/stop recording episode
- **Button X**: Advance to next skill (breakpoint)
- **Button Y**: Reset to initial skill
- **Button B**: Terminate program
- **Left Joystick Push**: Mark episode status (smooth/fail/corrected/abort)

### Camera Setup

Check connected cameras:

```bash
v4l2-ctl --list-devices
ffplay /dev/video<id>  # Test camera feed
```

Update `CAMERA_ID` in the YAML for wrist cameras.

## 2. Data Processing

The data processing pipeline consists of two stages: **preprocessing** (offline data conversion) and **post-processing** (training-ready transformations).

### Pipeline Overview

```python
from robot_data_collection.umi.dataset.data_pipeline import DataPipelineCfg, main

cfg = DataPipelineCfg(
    mode="offline",  # or "online" to skip preprocessing
    relative_data_dir="<dataset_folder>",
    upload_ret_path="<processed_dataset_folder>",
    enable_postprocessor=True,
)
main(cfg)
```

### Preprocessing (`data_preprocessor.py`)

Converts raw Quest teleoperation data to LeRobot format:

1. **Raw Data Conversion**: Parse timestamps, convert actions from meters to mm, quaternion format
2. **Gripper Detection**: Detect gripper width from wrist camera videos using `ArUco` tags
3. **Frame Alignment**: Interpolate to consistent 30Hz using `TimeAlignedBuffer`
4. **Action Format**: Convert 7D [position, quaternion] → 10D [position, rotation_6d, gripper]
5. **Metadata Generation**: Create `info.json` and `episodes.jsonl` in LeRobot format

**Output**: LeRobot-compatible dataset with synchronized actions, observations, and gripper states

### Post-processing (`data_postprocessor.py`)

Applies training-specific transformations:

1. **Action Offset**: Apply spatial offset to align coordinate systems
2. **Absolute Processing**:
   - Save current state with actual gripper width [width_min, width_max]
   - Shift actions forward by N frames for temporal consistency
3. **Relative Processing**:
   - Compute relative transforms w.r.t. first frame (rotation_6d)
   - Create observation states for relative policies
4. **Gripper Normalization**: Normalize gripper values to [0, 1] or binary
5. **IK Reachability**: Validate all poses are IK-solvable, mark failed episodes

**Output**: Training-ready dataset with transformed actions and observation states

## 3. Training

Distributed training on Ray cluster using DiffPO policy with configuration-based job submission.

### Training Configuration

Edit `projects/ray_cluster/configs/umi_diffpo.yaml`:

```yaml
# Job resources
num_workers: 2
num_gpus_per_worker: 1
num_cpus_per_worker: 10
node_ip: <target_node_ip>

# Training parameters
steps: 100000
policy: diffpo_dit
use_relative_action: true
use_ema: true
long_horizon_training: true
robot_setup: xarm_umi_dual_visual_only  # or xarm_umi

# Dataset paths (relative to nfs_root)
dataset:
  - <dataset_path_in_lakefs>

# Hyperparameters
dataloader_batch_size: 50
dataloader_num_workers: 60
policy.n_obs_steps: 2
policy.n_action_steps: 8
policy.chunk_size: 16
```

### Submit Training Job

```bash
cd /path/to/rndcode

export RAY_ADDRESS=http://<ray_head_node>:8265
export VAULT_ADDR=https://vault.tail44e147.ts.net:8200
export VAULT_TOKEN=<your_vault_token>

uv run --project ray_cluster ray_cluster/scripts/job_launcher.py \
    --submission_id umi_diffpo \
    --project policy_learning \
    --config_dir ray_cluster/configs \
    script/train_accelerate_v2.py
```

**Key Features:**

- Vault integration for secrets (WandB API key, LakeFS credentials)
- `MLflow` tracking with MongoDB backend
- Automatic checkpoint saving to S3-compatible storage
- Multi-GPU training with FSDP/DeepSpeed

## 4. Deployment

Real-time policy execution on xArm robots with 200Hz control frequency.

### Single Arm

```bash
cd projects/robot_policy_deploy/graph
dora run xarm_umi_wsg-deploy-v3.yml
```

### Dual Arm

```bash
cd projects/robot_policy_deploy/graph
dora run xarm_umi_dual_deploy-v3.yaml
```

### Key Configuration (in YAML)

```yaml
# Policy node
- id: policy
  env:
    LOCAL_CKPT_PATH: /path/to/checkpoint/step_XXXXXX
    # Or load from MLflow:
    # MODEL_OR_RUN_ID: runs:/b555648a161e4e7aab015e20ef0398d7

    CONTROL_FPS: 200
    N_ACTION_STEPS: 8
    DEVICE: cuda
    TORCH_COMPILE: false  # Enable for faster inference
    LOAD_SETUP_FROM_POLICY: false

# Camera nodes - verify camera IDs
- id: right_wrist_camera
  env:
    CAMERA_ID: 4  # Update based on v4l2-ctl --list-devices
    IMAGE_WIDTH: 640
    IMAGE_HEIGHT: 480
    FPS: 30

# Control nodes - verify robot IPs
- id: control_right
  env:
    XARM_IP: 192.168.10.239
    TELEOP_MODE: 0
    IS_G2_GRIPPER: 1  # For WSG gripper

# Data buffer
- id: data_buffer
  env:
    MODE: policy_rollout
    OBS_STEP: 2  # Must match policy n_obs_steps
    SAMPLE_FPS: 15  # Control policy sampling frequency
```

### Keyboard Controls

- **Space**: Start/stop policy rollout
- **Shift+R**: Reset robot to initial position
- **Backspace**: Type language instruction (if VLM policy)
- **Esc**: Emergency stop

### Deployment Checklist

1. Verify camera IDs: `v4l2-ctl --list-devices` and test with `ffplay`
2. Check robot connectivity: ping robot IPs
3. Ensure checkpoint exists at `LOCAL_CKPT_PATH`
4. Match `OBS_STEP` and `SAMPLE_FPS` with training config
5. Test with `TORCH_COMPILE: false` first, then enable for production

### Performance Tips

- Enable `TORCH_COMPILE: true` for 2-3x faster inference
- Adjust `CONTROL_FPS` based on policy complexity (50-200Hz)
- Use `BUFFER_UPDATE_MODE: replace` for reactive policies
- Monitor `deploy_stats` for inference timing and buffer health
