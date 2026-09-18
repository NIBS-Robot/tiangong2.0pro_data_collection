# Robot Setup Configuration System

## Overview

The robot setup configuration system is a sophisticated, registry-based architecture that enables dynamic instantiation of robot configurations from string identifiers. This system provides unified management of robot hardware definitions, data processing pipelines, and deployment configurations across the entire robotics development lifecycle.

**Key Capability**: A single environment variable `ROBOT_TYPE` automatically configures:
- Robot hardware specifications and sensor layouts
- Complete 4-stage data transformation pipelines  
- Training and deployment consistency guarantees
- Multi-modal observation and action spaces

## Core Design Principles

1. **Configuration as Code**: All robot capabilities, sensor configurations, and data processing pipelines are defined as typed dataclasses
2. **Registry-Based Discovery**: String identifiers automatically map to concrete implementations via decorator registration
3. **Layered Abstraction**: Multiple configuration layers enable composition and reuse
4. **Type Safety**: Strong typing ensures configuration consistency across the entire pipeline
5. **Environment-Driven**: Single environment variables control complex system behavior

### 2. **Registry-Based Discovery**
String identifiers automatically map to implementations via decorators:
```python
@RobotSetupConfig.register_subclass("xarm_dual")
class XarmDualSetupConfig(RobotSetupConfig):
    # Implementation automatically available via "xarm_dual" string
```

### 3. **Layered Abstraction**
Multiple configuration layers enable composition and reuse:
- **Hardware Layer**: Robot capabilities and built-in sensors
- **Processing Layer**: Data transformation pipelines
- **Integration Layer**: External sensors and deployment parameters

### 4. **End-to-End Consistency**
The same configuration definitions drive:
- **Data Collection**: Sensor buffering and recording  
- **Training**: Feature extraction and model input formatting
- **Deployment**: Real-time inference with identical preprocessing

## System Architecture

```mermaid
graph TD
    A[Environment Variable<br/>ROBOT_TYPE: xarm_dual] --> B[Registry Lookup<br/>@register_subclass]
    B --> C[RobotSetupConfig<br/>Instantiation]
    
    C --> D[RobotConfig<br/>Hardware Definition]
    C --> E[DataTransformConfig<br/>Processing Pipeline]
    C --> F[SensorFeaturesConfig<br/>External Sensors]
    
    D --> G[Observation Features<br/>Action Features<br/>Control Classes]
    E --> H[Sensor Preprocessing<br/>Dataset Postprocessing<br/>Model Preprocessing]
    F --> I[Camera Configurations<br/>Additional Sensors]
    
    G --> J[Feature Schema<br/>Generation]
    H --> J
    I --> J
    
    J --> K[Data Buffer<br/>Configuration]
    J --> L[Dataset Recorder<br/>Configuration]
    J --> M[Control Node<br/>Configuration]
    
    classDef env fill:#fff3e0
    classDef registry fill:#e3f2fd
    classDef config fill:#f3e5f5
    classDef features fill:#e8f5e9
    classDef usage fill:#fce4ec
    
    class A env
    class B,C registry
    class D,E,F config
    class G,H,I features
    class J usage
```

## Configuration Components

### Layer 1: Robot Hardware (`RobotConfig`)

Defines robot capabilities, sensors, and control interfaces:

```python
@dataclass(frozen=True)
class RobotConfig(draccus.ChoiceRegistry, SensorFeaturesConfig):
    # Robot hardware specifications
    name: str = field(default_factory=str)
    control_class: str | None = None
    
    # Observation and action definitions
    _obs_features: Dict[str, PolicyFeatureMeta] = field(default_factory=dict)
    _actions: Dict[str, PolicyFeatureMeta] = field(default_factory=dict)
    action_relative_to_pose: Dict[str, str] | None = None
```

### Layer 2: Data Processing (`DataTransformConfig`)

Defines 4-stage data transformation for consistent processing across the development lifecycle:

```python
@dataclass(frozen=True)
class DataTransformConfig(draccus.ChoiceRegistry):
    sensor_preprocessor: DataTransform      # Stage 1: Raw → standardized
    dataset_postprocessor: DataTransform    # Stage 2: Augmentation, called in dataset class.
    model_preprocessor: DataTransform       # Stage 3: Model-specific, can be data reorganization.
    output_processor: DataTransform         # Stage 4: Model → robot commands
```

**Pipeline Usage**:
| Stage | Purpose | Data Collection | Training | Deployment |
|-------|---------|----------------|----------|------------|
| **1. Sensor** | Raw → Standard | ✅ Applied | ✅ Applied | ✅ Applied |
| **2. Dataset** | Augmentation | ❌ Skipped | ✅ (train mode) | ✅ (eval mode) |
| **3. Model** | Model-specific | ❌ Skipped | ✅ Applied | ✅ Applied |
| **4. Output** | Model → Robot | ❌ Skipped | ❌ Skipped | ✅ Applied |

### Layer 3: Complete System (`RobotSetupConfig`)

Combines hardware, processing, and external sensors to form a complete `RobotSetup`:

```python
@dataclass
class RobotSetupConfig(draccus.ChoiceRegistry):
    robot: RobotConfig                      # Hardware configuration
    data_transform: DataTransformConfig     # Processing pipeline
    ext_sensor: SensorFeaturesConfig | None = None  # External sensors
    
    @classmethod
    def get_task_config(cls, robot_type: str) -> "RobotSetupConfig":
        return cls.get_choice_class(robot_type)()
```

### Feature Schema (`PolicyFeatureMeta`)

Defines data structure and properties for every sensor and action:

```python
@dataclass
class PolicyFeatureMeta:
    dtype: FeatureType                      # VISUAL, STATE, ACTION, etc.
    shape: tuple[int, ...]                  # Data dimensions
    fps: int                                # Sampling frequency
    rep: RotationRepr | PoseControlRepr | None = None         # Rotation representation
```

## Complete Example: XArm Dual Configuration

### Step 1: Robot Hardware Definition

```python
@RobotConfig.register_subclass("xarm_dual")
@dataclass(frozen=True)
class XarmDualConfig(RobotConfig):
    _obs_features: dict[str, PolicyFeatureMeta] = field(
        default_factory=lambda: {
            # Multi-camera visual system (5 cameras)
            "observation_images_left_wrist": PolicyFeatureMeta(
                dtype=FeatureType.VISUAL, shape=(480, 640, 3), fps=30
            ),
            "observation_images_right_wrist": PolicyFeatureMeta(
                dtype=FeatureType.VISUAL, shape=(480, 640, 3), fps=30
            ),
            "observation_images_right_eye": PolicyFeatureMeta(
                dtype=FeatureType.VISUAL, shape=(480, 640, 3), fps=30
            ),
            "observation_images_left_eye": PolicyFeatureMeta(
                dtype=FeatureType.VISUAL, shape=(480, 640, 3), fps=30
            ),
            "observation_images_chest": PolicyFeatureMeta(
                dtype=FeatureType.VISUAL, shape=(480, 640, 3), fps=30
            ),
            
            # Dual-arm joint states
            "observation_states_joint_angle_left": PolicyFeatureMeta(
                dtype=FeatureType.STATE, shape=(7,), fps=50
            ),
            "observation_states_joint_angle_right": PolicyFeatureMeta(
                dtype=FeatureType.STATE, shape=(7,), fps=50
            ),
            
            # End-effector poses  
            "observation_states_ee_pose_left": PolicyFeatureMeta(
                dtype=FeatureType.STATE, rep=RotationRepr.EULER, shape=(6,), fps=50
            ),
            "observation_states_ee_pose_right": PolicyFeatureMeta(
                dtype=FeatureType.STATE, rep=RotationRepr.EULER, shape=(6,), fps=50
            ),
            
            # Gripper states
            "observation_states_gripper_position_left": PolicyFeatureMeta(
                dtype=FeatureType.STATE, shape=(1,), fps=50
            ),
            "observation_states_gripper_position_right": PolicyFeatureMeta(
                dtype=FeatureType.STATE, shape=(1,), fps=50
            ),
        }
    )
    
    _actions: dict[str, PolicyFeatureMeta] = field(
        default_factory=lambda: {
            "action_left": PolicyFeatureMeta(
                dtype=ActionType.POSE_GRIPPER,
                rep=PoseControlRepr.EULER,
                shape=(7,),
                fps=75,
            ),
            "action_right": PolicyFeatureMeta(
                dtype=ActionType.POSE_GRIPPER,
                rep=PoseControlRepr.EULER,
                shape=(7,),
                fps=75,
            ),
        }
    )
    
    # Action-to-pose mapping for relative action conversion
    action_relative_to_pose: dict[str, str] = field(
        default_factory=lambda: {
            "action_left": "observation_states_ee_pose_left",
            "action_right": "observation_states_ee_pose_right",
        }
    )
```

### Step 2: Data Processing Pipeline

```python
@DataTransformConfig.register_subclass("xarm_dual")
@dataclass(frozen=True)
class XarmDualDataCfg(DataTransformConfig):
    # Stage 1: Sensor preprocessing (raw data → standardized format)
    sensor_preprocessor: DataTransform = field(
        default_factory=lambda: DictSharedTransform(
            transform_fn={
                # Convert Euler angles to 6D rotation representation
                ("observation_states_ee_pose_left", "observation_states_ee_pose_right"): [
                    PoseConversionTransform(
                        from_repr=RotationRepr.EULER,
                        to_repr=RotationRepr.ROTATION_6D,
                        kwargs={"seq": "ZYX", "degrees": False, "euler_in_rpy": True},
                    )
                ],
                ("action_left", "action_right"): [
                    ActionConversionTransform(
                        from_repr=PoseControlRepr.EULER,
                        to_repr=PoseControlRepr.ROTATION_6D,
                        kwargs={"seq": "ZYX", "degrees": False, "euler_in_rpy": True},
                    )
                ],
            }
        )
    )

    # Stage 2: Dataset postprocessing (data augmentation for ML)
    dataset_postprocessor: DataTransform = field(
        default_factory=lambda: DictSharedTransform(
            transform_fn={
                # Image augmentation for all camera views
                ("observation_images_left_wrist", "observation_images_right_wrist", 
                 "observation_images_right_eye", "observation_images_left_eye",
                 "observation_images_chest"): [
                    ImageRandomCrop(
                        output_shape=(224, 224), crop_ratio=0.9, crop_square=True
                    )
                ]
            }
        )
    )

    # Stage 3: Model preprocessing (data restructuring for specific models)
    model_preprocessor: DataTransform = field(
        default_factory=lambda: RepackDictTransform(
            pattern={
                "observation_state": (
                    "observation_states_ee_pose_left", "observation_states_joint_angle_left",
                    "observation_states_gripper_position_left", "observation_states_ee_pose_right",
                    "observation_states_joint_angle_right", "observation_states_gripper_position_right", -1
                ),
                "action": ("action_left", "action_right", -1),
            }
        )
    )

    # Stage 4: Output processing (action splitting for dual-arm control)
    output_processor: DataTransform = field(
        default_factory=lambda: SplitDictTransform(
            pattern={
                "action": {
                    "action_left": "0:10",
                    "action_right": "10:20",
                }
            }
        )
    )
```

### Step 3: Complete System Configuration

```python
@RobotSetupConfig.register_subclass("xarm_dual")
@dataclass
class XarmDualSetupConfig(RobotSetupConfig):
    robot: RobotConfig = field(default_factory=XarmDualConfig)
    data_transform: DataTransformConfig = field(default_factory=XarmDualDataCfg)
```

### Step 4: Automatic System Instantiation

```python
# Single environment variable triggers everything
os.environ["ROBOT_TYPE"] = "xarm_dual"

# Automatic configuration instantiation
task_setup_config = RobotSetupConfig.get_task_config("xarm_dual")

# Resulting system capabilities:
print(f"Observations: {len(task_setup_config.sensor_features)} features")
# → Observations: 11 features (5 cameras + 6 robot states)

print(f"Actions: {len(task_setup_config.robot.actions)} features") 
# → Actions: 2 features (left_arm + right_arm)
```

This single configuration drives data collection, training, and deployment with **guaranteed consistency**.

## System Integration

### Data Collection Integration

```python
# Buffer configuration driven by robot setup
task_setup_config = RobotSetupConfig.get_task_config(robot_type)
buffer_features = task_setup_config.sensor_features

# Data recording with preprocessing
self.sensor_preprocessor = task_setup_config.data_transform.sensor_preprocessor

def add_frame(self, obs_dict: Dict[str, np.ndarray]):
    # Reshape data according to configuration schema
    for key in obs_dict.keys():
        obs_dict[key] = obs_dict[key].reshape(self.raw_features[key].shape)
    
    # Apply configuration-defined preprocessing
    obs_dict = self.sensor_preprocessor(obs_dict)
    self.dataset.add_frame(obs_dict)
```

### Training Integration

Policy factory extracts feature meta after sensor + dataset + model data transform. This is used for policy initilization.

```python
input_features, output_features = task_cfg.policy_features
```

Training applies stages 2+3 to each batch:

1. In __getitem___ method from ```LeRobotSingleDataset``` class:

```python
def __getitem__(self, index):
    ...
    return self.dataset_postprocess(item)
```

2. In training loop:

```
for batch in dataloader:
    ...
    model_preprocessor = cfg.robot_setup.data_transform.model_preprocessor
    batch = model_preprocessor(batch)
    action = model(batch)
    ...
```

### Deployment Integration

```python
# Automatic configuration recovery from checkpoint
train_config_path = os.path.join(pretrained_policy_path, TRAIN_CONFIG_NAME)
train_cfg = draccus.parse(TrainPipelineConfig, train_config_path)
self.data_transform = train_cfg.task.data_transform

# Real-time inference applies stages 1+3+4
def predict_action(self, batch):
    batch = self.sensor_preprocessor(batch)           # Stage 1
    batch = self.dataset_postprocessor(batch, eval_mode=True)  # Stage 2  
    batch = self.model_preprocessor(batch)            # Stage 3
    action_pred = self.policy.predict_action(batch)
    return self.output_processor(action_pred)         # Stage 4
```

## Advanced Configuration Features

### External Sensor Integration

This design may be deprecated in the future. The original idea is that we may have different external camera setups, like using D455 or ZED, for the same robot platform.

```python
@RobotSetupConfig.register_subclass("xarm_dual_enhanced")
@dataclass
class XarmDualEnhancedSetupConfig(RobotSetupConfig):
    robot: RobotConfig = field(default_factory=XarmDualConfig)
    
    # External sensors beyond robot built-ins
    ext_sensor: SensorFeaturesConfig = field(
        default_factory=lambda: SensorFeaturesConfig(
            _obs_features={
                ...
            }
        )
    )
```

### Model-Specific Data Processing

```python
@DataTransformConfig.register_subclass("xarm_dual_pi0_jax")
@dataclass(frozen=True)
class XarmDualPI0JaxDataCfg(DataTransformConfig):
    # PI0-specific data formatting
    model_preprocessor: DataTransform = field(
        default_factory=lambda: MapDictTransform(
            pattern={
                "image": {
                    "left_wrist_0_rgb": "observation_images_left_wrist",
                    "right_wrist_0_rgb": "observation_images_right_wrist",
                    "base_0_rgb": "observation_images_right_eye",
                },
                "state": (
                    "observation_states_ee_pose_left",
                    "observation_states_gripper_position_left",
                    "observation_states_ee_pose_right", 
                    "observation_states_gripper_position_right",
                ),
                "actions": ("action_left", "action_right"),
            }
        )
    )
```

### Configuration Variants

```python
# Single-arm configuration
@RobotConfig.register_subclass("xarm_wsg")
@dataclass(frozen=True)
class XarmWsgConfig(RobotConfig):
    _obs_features: dict[str, PolicyFeatureMeta] = field(
        default_factory=lambda: {
            "observation_images_gopro": PolicyFeatureMeta(
                dtype=FeatureType.VISUAL, shape=(480, 640, 3), fps=30
            ),
            "observation_states_ee_pose": PolicyFeatureMeta(
                dtype=FeatureType.STATE, rep=RotationRepr.EULER, shape=(6,), fps=50
            ),
        }
    )
    
    _actions: dict[str, PolicyFeatureMeta] = field(
        default_factory=lambda: {
            "action": PolicyFeatureMeta(
                dtype=ActionType.POSE_GRIPPER, shape=(7,), fps=75
            )
        }
    )
```

## Best Practices & Extension

### Adding New Robot Types

1. **Define Robot Configuration**:
```python
@RobotConfig.register_subclass("my_robot")
@dataclass(frozen=True)
class MyRobotConfig(RobotConfig):
    # Define observation and action features
```

2. **Create Data Transform Pipeline**:
```python
@DataTransformConfig.register_subclass("my_robot")
@dataclass(frozen=True)
class MyRobotDataCfg(DataTransformConfig):
    # Define 4-stage transformation pipeline
```

3. **Register Complete Setup**:
```python
@RobotSetupConfig.register_subclass("my_robot")
@dataclass
class MyRobotSetupConfig(RobotSetupConfig):
    robot: RobotConfig = field(default_factory=MyRobotConfig)
    data_transform: DataTransformConfig = field(default_factory=MyRobotDataCfg)
```

### Configuration Guidelines

- **Naming**: Use descriptive patterns like `{robot}_{variant}_{feature}`
- **Features**: Include suffix patterns (`_left`/`_right`, `_head`/`_wrist`)
- **FPS**: Specify appropriate values based on sensor capabilities
- **Testing**: Validate feature schemas match actual data streams


## System Benefits

- **Zero Configuration Drift**: Training configurations automatically loaded during deployment
- **Rapid Prototyping**: New robot types require only configuration registration  
- **Cross-Pipeline Consistency**: Mathematical guarantees across data collection → training → deployment
- **Development Efficiency**: Single configuration change propagates system-wide
- **Production Readiness**: Real-time inference optimization with training-deployment consistency
- **Scalability**: Registry-based architecture supports unlimited robot types and configurations

This architecture enables rapid robotics development while maintaining production-grade reliability and performance across the complete development lifecycle. 