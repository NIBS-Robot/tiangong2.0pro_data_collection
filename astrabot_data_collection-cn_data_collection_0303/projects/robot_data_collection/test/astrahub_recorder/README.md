<!--
 * @Author: junhao.tu junhao.tu@astrabot.com
 * @Date: 2025-11-17 13:58:09
 * @LastEditors: junhao.tu junhao.tu@astrabot.com
 * @LastEditTime: 2025-11-17 13:58:13
 * @FilePath: /rndcode/projects/robot_data_collection/test/astrahub_recorder/README.md
 * @Description: 这是默认设置,请设置`customMade`, 打开koroFileHeader查看配置 进行设置: https://github.com/OBKoro1/koro1FileHeader/wiki/%E9%85%8D%E7%BD%AE
-->
# AstraHub Recorder Test Suite

This directory contains test files for the AstraHub recorder implementation.

## Files

- **mock_camera_node.py** - Mock camera node that generates synthetic image data
- **mock_control_node.py** - Mock control node that generates synthetic robot state and action data
- **mock_teleop_node.py** - Mock teleop node that simulates button presses (optional, for manual control)
- **mock_planning_node.py** - Mock planning node that simulates skill updates
- **mock_keyboard_node.py** - Mock keyboard node that triggers recording workflow (start/stop/save)
- **xarm_dual_data_collection_astrahub_test.yaml** - Test graph configuration using mock nodes

## Usage

To run the test graph:

```bash
cd projects/robot_data_collection/test/astrahub_recorder
dora up xarm_dual_data_collection_astrahub_test.yaml
```

## Configuration

The test graph uses the same configuration file as production (`xarm_dual_coffee_serve.yaml`) to preserve complexity while using mock data generators instead of real hardware.

### Environment Variables

Set these in the graph YAML or as environment variables:

- `ASTRAHUB_BASE_URL` - AstraHub API base URL
- `ASTRAHUB_API_KEY` - API key for authentication
- `ASTRAHUB_ORG_SLUG` - Organization slug
- `ASTRAHUB_DATASET_SLUG` - Dataset slug (defaults to task_id if not set)

### Auto Testing

The mock keyboard node supports automated recording workflow:

- `AUTO_RECORDING_WORKFLOW=1` - Automatically runs recording workflow (start -> stop -> save)
- `RECORD_DURATION=5.0` - Duration to record before stopping
- `SAVE_QUALITY=smooth` - Quality to save with: smooth, corrected, fail, abort
- `AUTO_TERMINATE=1` - Automatically terminates after duration
- `TERMINATE_DURATION=60.0` - Seconds before auto-terminate

The mock teleop node can also be used for manual control:

- `AUTO_RECORD=1` - Automatically toggles recording on/off (disabled by default, use keyboard instead)
- `AUTO_ADVANCE_SKILL=1` - Automatically advances skills during recording

## Features

- **Mock Cameras**: Generate animated gradient images at 30Hz
- **Mock Control**: Generate sinusoidal joint angles, poses, and actions at 50Hz
- **Mock Teleop**: Simulate button presses for manual control (optional)
- **Mock Planning**: Load skills from config and simulate skill transitions
- **Mock Keyboard**: Automated recording workflow (start -> stop -> save) without real keyboard

All mock nodes generate realistic data matching the expected formats from real hardware.

## Recording Workflow

The mock keyboard node automatically orchestrates the recording workflow:

1. **Start Recording**: Sends `record_toggle` signal after 2 seconds
2. **Stop Recording**: Sends `record_toggle` signal after `RECORD_DURATION` seconds
3. **Save Episode**: Sends `status_{SAVE_QUALITY}` signal 1 second after stopping
4. **Repeat**: Can cycle through multiple recordings before terminating

This allows fully automated testing without any manual intervention.
