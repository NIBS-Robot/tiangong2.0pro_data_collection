# Dataset Schemas Documentation

This document describes the Pydantic schemas for LeRobot dataset metadata files.

## Overview

The dataset metadata consists of several JSON/JSONL files stored in the `meta/` directory:

```
dataset_root/
├── meta/
│   ├── info.json                    # Dataset configuration and features
│   ├── episodes.jsonl               # Per-episode metadata (one line per episode)
│   ├── tasks.jsonl                  # Task definitions (one line per task)
│   ├── stats.json                   # Dataset statistics for normalization (optional)
│   ├── action_stats.json            # Action-specific statistics (optional)
│   ├── env_meta.jsonl              # Simulation environment metadata (optional)
│   ├── prompt_augmentations.json   # Prompt variations for training (optional)
│   └── skills/                      # Skill YAML files (optional)
│       ├── skill_1.yaml
│       ├── skill_2.yaml
│       └── ...
├── data/                            # Parquet data files
├── videos/                          # Video files
└── ...
```

## Schema Definitions

### 1. info.json - `DatasetInfo`

Main dataset configuration file containing metadata, features, paths, and statistics.

**Key Fields:**
- `codebase_version`: Version string (e.g., "v2.0")
- `robot_type`: Robot identifier (e.g., "xarm_dual", "ur5e_robotiq")
- `total_episodes`, `total_frames`, `total_tasks`: Dataset size metrics
- `fps`: Frames per second during collection
- `features`: Dictionary of feature definitions (observations, actions, etc.)
- `data_path`, `video_path`: Format strings for data files
- `splits`: Train/test splits (e.g., `{"train": "0:100"}`)
- `skills`: Optional skill statistics

**Example:**
```json
{
  "codebase_version": "v2.0",
  "robot_type": "xarm_dual",
  "total_episodes": 100,
  "total_frames": 21000,
  "total_tasks": 5,
  "fps": 30,
  "features": {
    "observation_images_left_wrist": {
      "dtype": "video",
      "shape": [480, 640, 3]
    },
    "action_left": {
      "dtype": "float32",
      "shape": [10],
      "rep": "rotation_6d"
    }
  }
}
```

### 2. episodes.jsonl - `EpisodeMetadata`

Per-episode metadata (one JSON object per line).

**Key Fields:**
- `episode_index`: Unique episode ID
- `tasks`: List of task descriptions (usually length 1)
- `length`: Number of frames in episode
- `robot_type`: Robot used for this episode
- `quality`: Quality label ("smooth", "corrected", "failed", "unlabelled")
- `collector_name`: Person who collected the data
- `collection_time`: Timestamp string
- `frame_labels`: Frame-level annotations (skills, etc.)
  - `skill.skill_sequence`: List of skill IDs
  - `skill.skill_quality`: Quality for each skill
  - `skill.breakpoints`: Frame indices where skills transition

**Example:**
```json
{
  "episode_index": 0,
  "tasks": ["xarm_dual:packing"],
  "length": 210,
  "robot_type": "xarm_dual",
  "quality": "smooth",
  "collector_name": "Alice",
  "collection_time": "2025-07-23 18:54:26",
  "frame_labels": {
    "skill": {
      "skill_sequence": ["xarm_dual.grasp_object", "xarm_dual.place_object"],
      "skill_quality": ["smooth", "smooth"],
      "breakpoints": [105]
    }
  }
}
```

### 3. tasks.jsonl - `TaskMetadata`

Task definitions (one JSON object per line).

**Fields:**
- `task_index`: Unique task ID
- `task`: Natural language task description

**Example:**
```json
{"task_index": 0, "task": "xarm_dual:packing"}
{"task_index": 1, "task": "xarm_dual:sorting"}
```

### 4. stats.json - `DatasetStats`

Dataset statistics for normalization (optional).

**Structure:**
```json
{
  "observation_states_joint_angle_left": {
    "mean": [0.1, 0.2, ...],
    "std": [0.5, 0.6, ...],
    "q01": [...],
    "q99": [...]
  },
  "action_left": {
    "mean": [...],
    "std": [...]
  }
}
```

### 5. env_meta.jsonl - `EnvironmentMetadata`

Simulation environment configurations (one per line, simulation datasets only).

**Fields:**
- `env_index`: Unique environment configuration ID
- `env_args`: Environment initialization arguments (structure depends on simulator)

### 6. skills/*.yaml - `SkillMetadata`

Skill definitions in YAML format.

**Key Fields:**
- `skill_id`: Format: `{robot_type}.{skill_name}` or `{robot_type}.{skill_name}_{hash}` for grounded
- `robot_type`: Robot this skill is for
- `instruction`: Natural language instruction (may contain `<variable>` placeholders)
- `initial_condition`: Preconditions
- `terminal_conditions_set`: Success conditions (OR-separated)
- `grounded`: Whether skill is grounded to specific objects
- `arguments`: Skill-specific args (includes `objects_grounding` for grounded skills)

**Example:**
```yaml
skill_id: xarm_dual.grasp_object_abc123
robot_type: xarm_dual
instruction: "Grasp the <red_cube>"
initial_condition: "<red_cube> is visible and reachable"
terminal_conditions_set: "<red_cube> is in gripper"
grounded: true
arguments:
  objects_grounding:
    red_cube: "The red cube on the left side of the table"
```

## Usage

### Validate a Complete Dataset

```python
from robot_common.dataset import validate_dataset_metadata
from pathlib import Path

dataset_path = Path("/path/to/dataset")
dataset_meta = validate_dataset_metadata(dataset_path)

# Access validated data
print(f"Robot: {dataset_meta.info.robot_type}")
print(f"Episodes: {len(dataset_meta.episodes)}")
print(f"Tasks: {dataset_meta.tasks}")
```

### Validate Individual Files

```python
from robot_common.dataset import (
    load_and_validate_info,
    load_and_validate_episodes,
    load_and_validate_tasks,
    load_and_validate_skill,
)

# Validate info.json
info = load_and_validate_info(dataset_path / "meta" / "info.json")
print(f"FPS: {info.fps}, Features: {len(info.features)}")

# Validate episodes.jsonl
episodes = load_and_validate_episodes(dataset_path / "meta" / "episodes.jsonl")
for ep in episodes:
    print(f"Episode {ep.episode_index}: {ep.length} frames, quality={ep.quality}")

# Validate a skill YAML
skill = load_and_validate_skill(dataset_path / "meta" / "skills" / "skill_id.yaml")
print(f"Skill: {skill.instruction}, grounded={skill.grounded}")
```

### Create Metadata from Scratch

```python
from robot_common.dataset import DatasetInfo, EpisodeMetadata, FeatureInfo

# Create info.json structure
info = DatasetInfo(
    codebase_version="v2.0",
    robot_type="xarm_dual",
    total_episodes=0,
    total_frames=0,
    total_tasks=0,
    total_videos=0,
    total_chunks=0,
    fps=30,
    splits={},
    data_path="data/chunk-{episode_chunk:03d}/episode_{episode_index:06d}.parquet",
    video_path="videos/chunk-{episode_chunk:03d}/{video_key}/episode_{episode_index:06d}.mp4",
    features={
        "action_left": FeatureInfo(
            dtype="float32",
            shape=[10],
            rep="rotation_6d"
        )
    }
)

# Validate
info.model_validate(info.model_dump())
```

### Error Handling

```python
from pydantic import ValidationError

try:
    dataset_meta = validate_dataset_metadata(dataset_path)
except ValidationError as e:
    print("Validation errors:")
    for error in e.errors():
        print(f"  {error['loc']}: {error['msg']}")
```

## Validation Features

The schemas provide automatic validation for:

1. **Type checking**: Ensures all fields have correct types
2. **Value constraints**: Validates ranges (e.g., `total_episodes >= 0`)
3. **Cross-field validation**: Checks consistency (e.g., episode count matches)
4. **Format validation**: Validates skill_id format, etc.
5. **Required fields**: Ensures mandatory fields are present

## Example Validation Script

See `examples/validate_dataset.py` for a complete validation script:

```bash
python projects/robot_common/dataset/examples/validate_dataset.py /path/to/dataset
```

## Schema Updates

When updating the dataset format:

1. Update the Pydantic models in `dataset_schemas.py`
2. Update this documentation
3. Run validation tests on existing datasets
4. Update the `CODEBASE_VERSION` if breaking changes are made

## References

- Main schemas: `robot_common/dataset/dataset_schemas.py`
- Dataset metadata class: `robot_common/dataset/lerobot_dataset_meta.py`
- Utility functions: `robot_common/dataset/dataset_utils/utils.py`
- Skill metadata: `robot_common/skills/skill_metadata.py`
