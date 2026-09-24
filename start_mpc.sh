#！/bin/bash

source ~/.bashrc
source /opt/ros/jazzy/setup.bash
source ./install/setup.bash
ros2 launch tiangong2pro_controller_bringup tiangong2pro_arm.launch.py \
    time_compensate:=true \
