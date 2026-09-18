<!--
 * @Author: Si-Yuan Huang siyuan.huang@astrabot.com
 * @Date: 2025-07-25 10:07:56
 * @LastEditors: Si-Yuan Huang siyuan.huang@astrabot.com
 * @LastEditTime: 2025-07-25 12:20:53
 * @FilePath: /rndcode/projects/common/README.md
 * @Description: 
 * 
-->
# Robot Common Components

This package includes common components for robot runtime, including:

## Core Components

### Dora Nodes (`dora_nodes/`)
A comprehensive collection of shared nodes for the Dora framework:

- **Keyboard Node**: Collects keyboard input with safe termination on ESC key
- **Sensor Nodes**: Camera and sensor data collection nodes
- **Control Nodes**: Robot control and movement nodes
- **Visualization Nodes**: Data visualization and plotting nodes
- **VLM Nodes**: Pretrained Vision-Language Model nodes
- **Perception Nodes**: Computer vision and perception processing
- **Data Buffer Nodes**: Data buffering and management
- **Replay Nodes**: Data replay and playback functionality
- **Robot Move Nodes**: Robot movement and trajectory execution

### Robot Setups (`robot_setups/`)
Registry-based robot configuration system supporting multiple robot types:

- **XArm Configurations**: Support for various XArm robot setups
- **UMI Robot**: UMI robot configuration and control
- **EVT Robot**: EVT robot setup and configuration
- **Base Classes**: Abstract base classes for robot control and inference
- **Configuration System**: Dynamic robot configuration via environment variables

### Skills (`skills/`)
Skill metadata management system for robot task execution:

- **Skill Metadata**: Structured skill definitions with descriptions, conditions, and parameters
- **Multi-Skill Wrapper**: Container for managing multiple skills per robot type
- **Grounding System**: Variable substitution and skill instantiation
- **YAML Serialization**: Skill definition persistence and loading

### Data Structures (`data_structs.py`)
Core data structures for robot learning and control:

- **Policy Features**: Observation and action feature definitions
- **Data Transformations**: Multi-stage data processing pipelines
- **Sensor Configurations**: Camera and sensor setup definitions
- **Robot Configurations**: Hardware and capability specifications

### Data Types (`data_types.py`)
Type definitions and enums for the robot system:

- **Feature Types**: Visual, state, action, and prompt feature classifications
- **Action Representations**: Pose control and rotation representation options
- **Normalization Modes**: Data normalization strategies
- **Dataset Quality**: Episode quality assessment enums

### Constants (`constants.py`)
System-wide constants and naming conventions:

- **Feature Keys**: Standardized naming for observations and actions
- **Dimension Mappings**: Action and pose dimension specifications
- **Data Type Mappings**: NumPy dtype specifications
- **File Paths**: Standard directory and file naming conventions

### Data Transform Functions (`data_transform_fn.py`)
Comprehensive data transformation utilities:

- **Sensor Processing**: Camera, depth, and sensor data transformations
- **Feature Extraction**: Observation and action feature processing
- **Normalization**: Data normalization and standardization
- **Augmentation**: Data augmentation for training

### Utilities (`utils/`)
Extensive utility functions for robot development:

- **Camera Utilities**: Camera calibration, CV2 operations, and video recording
- **Tensor Operations**: PyTorch and tensor manipulation utilities
- **Transform Utilities**: Geometric transformations and coordinate systems
- **Logging & IO**: Logging, JSON handling, and file I/O utilities
- **Training Utilities**: Machine learning training support functions
- **Visualization**: Plotting and visualization tools
- **Dora Utilities**: Dora framework integration utilities

### Dataset (`dataset/`)
Dataset management and configuration:

- **Dataset Configurations**: Dataset setup and configuration management
- **Base Dataset**: Abstract dataset base classes
- **LeRobot Dataset**: LeRobot dataset metadata and utilities
- **Dataset Utilities**: Dataset processing and management tools

## Usage

The robot_common package provides a unified foundation for robot learning and control systems. Key features include:

1. **Modular Design**: Each component can be used independently or together
2. **Type Safety**: Strong typing throughout the codebase
3. **Configuration-Driven**: Environment-based configuration system
4. **Extensible**: Registry-based system for easy extension
5. **Multi-Robot Support**: Support for various robot platforms

## Installation

```bash
# Install dependencies
pip install -r requirements.txt

# Set robot type environment variable
export ROBOT_TYPE=xarm_dual  # or other supported robot types
```

## Examples

```python
from robot_common import constants, data_types
from robot_common.robot_setups import RobotSetupConfig
from robot_common.skills import SkillMetadata

# Load robot configuration
config = RobotSetupConfig.from_robot_type("xarm_dual")

# Create skill metadata
skill = SkillMetadata(
    skill_id="xarm_dual.reach_and_grasp",
    robot_type="xarm_dual",
    skill_description="Reach and grasp an object",
    instruction="Reach for <object> and grasp it",
    initial_condition="<object> is visible and reachable",
    terminal_conditions_set="<object> is in gripper"
)
```

## Contributing

When adding new components to robot_common:

1. Follow the existing naming conventions in `constants.py`
2. Use the type system defined in `data_types.py`
3. Add appropriate documentation and tests
4. Update this README with new component descriptions