# Teleop Outputs Documentation

## Actions
Actions represent the pose, orientation, and gripper state of each controller.

### Action_R
- **Type**: Array[float]
- **Size**: 8 (3 position + 4 quaternion + 1 gripper)
- **Description**: Right controller's pose, orientation and gripper state
- **Format**: [x, y, z, qx, qy, qz, qw, gripper]

### Action_L
- **Type**: Array[float]
- **Size**: 8 (3 position + 4 quaternion + 1 gripper)
- **Description**: Left controller's pose, orientation and gripper state
- **Format**: [x, y, z, qx, qy, qz, qw, gripper]

### Action_Head
- **Type**: Array[float]
- **Size**: 8 (3 position + 4 quaternion + 1 gripper)
- **Description**: Head pose, orientation and state
- **Format**: [x, y, z, qx, qy, qz, qw, state]

## Buttons
Boolean states of controller buttons.

### Button_A
- **Type**: Boolean
- **Description**: Right controller A button state
- **Values**: true when pressed, false when released

### Button_B
- **Type**: Boolean
- **Description**: Right controller B button state
- **Values**: true when pressed, false when released

### Button_X
- **Type**: Boolean
- **Description**: Left controller X button state
- **Values**: true when pressed, false when released

### Button_Y
- **Type**: Boolean
- **Description**: Left controller Y button state
- **Values**: true when pressed, false when released

### Button_RJS
- **Type**: Boolean
- **Description**: Right controller joystick button state
- **Values**: true when pressed, false when released

### Button_LJS
- **Type**: Boolean
- **Description**: Left controller joystick button state
- **Values**: true when pressed, false when released

## Touch Buttons
Boolean states of controller touch sensors.

### Button_Touch_A
- **Type**: Boolean
- **Description**: Right controller A button touch state
- **Values**: true when touched, false when not touched

### Button_Touch_B
- **Type**: Boolean
- **Description**: Right controller B button touch state
- **Values**: true when touched, false when not touched

### Button_Touch_X
- **Type**: Boolean
- **Description**: Left controller X button touch state
- **Values**: true when touched, false when not touched

### Button_Touch_Y
- **Type**: Boolean
- **Description**: Left controller Y button touch state
- **Values**: true when touched, false when not touched

### Button_Touch_RJS
- **Type**: Boolean
- **Description**: Right controller joystick touch state
- **Values**: true when touched, false when not touched

### Button_Touch_LJS
- **Type**: Boolean
- **Description**: Left controller joystick touch state
- **Values**: true when touched, false when not touched

### Button_Touch_IndexTrigger_R
- **Type**: Boolean
- **Description**: Right controller index trigger touch state
- **Values**: true when touched, false when not touched

### Button_Touch_IndexTrigger_L
- **Type**: Boolean
- **Description**: Left controller index trigger touch state
- **Values**: true when touched, false when not touched

## Axes
Float values of controller analog inputs.

### Axis_IndexTrigger_R
- **Type**: Float
- **Range**: [0.0, 1.0]
- **Description**: Right controller index trigger analog value
- **Values**: 0.0 when released, 1.0 when fully pressed

### Axis_IndexTrigger_L
- **Type**: Float
- **Range**: [0.0, 1.0]
- **Description**: Left controller index trigger analog value
- **Values**: 0.0 when released, 1.0 when fully pressed

### Axis_HandTrigger_R
- **Type**: Float
- **Range**: [0.0, 1.0]
- **Description**: Right controller hand trigger analog value
- **Values**: 0.0 when released, 1.0 when fully pressed

### Axis_HandTrigger_L
- **Type**: Float
- **Range**: [0.0, 1.0]
- **Description**: Left controller hand trigger analog value
- **Values**: 0.0 when released, 1.0 when fully pressed

### Axis_RJS
- **Type**: Array[float]
- **Size**: 2
- **Range**: [-1.0, 1.0]
- **Description**: Right controller joystick position
- **Format**: [x, y]

### Axis_LJS
- **Type**: Array[float]
- **Size**: 2
- **Range**: [-1.0, 1.0]
- **Description**: Left controller joystick position
- **Format**: [x, y]

## Safety and Status
Boolean states indicating safety and status information.

### isSafe_R
- **Type**: Boolean
- **Description**: Right controller safety status
- **Values**: true when safe, false when unsafe

### isSafe_L
- **Type**: Boolean
- **Description**: Left controller safety status
- **Values**: true when safe, false when unsafe

### isActive_Head
- **Type**: Boolean
- **Description**: Head tracking active status
- **Values**: true when active, false when inactive

## Pose to Calibration Base
Pose information relative to the calibration base.

### Pose_to_CalibrationBase_R
- **Type**: Array[float]
- **Size**: 7 (3 position + 4 quaternion)
- **Description**: Right controller pose relative to calibration base
- **Format**: [x, y, z, qx, qy, qz, qw]

### Pose_to_CalibrationBase_L
- **Type**: Array[float]
- **Size**: 7 (3 position + 4 quaternion)
- **Description**: Left controller pose relative to calibration base
- **Format**: [x, y, z, qx, qy, qz, qw]

### Pose_to_CalibrationBase_Head
- **Type**: Array[float]
- **Size**: 7 (3 position + 4 quaternion)
- **Description**: Head pose relative to calibration base
- **Format**: [x, y, z, qx, qy, qz, qw]

## Function States
Boolean states indicating function status.

### Function_Calibrate
- **Type**: Boolean
- **Description**: Calibration function status
- **Values**: true when calibrating, false when not calibrating

### Function_CurrentMode
- **Type**: Integer
- **Description**: Current operation mode
- **Values**: 
  - 0: Normal mode
  - 1: Toggle mode
  - 2: Direct mode 