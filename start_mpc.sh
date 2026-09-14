#！/bin/bash

source ~/.bashrc
source /opt/ros/jazzy/setup.bash
source ./install/setup.bash
ros2 launch astrabot_controller_bringup astrabot_xr1_evt2_arm.launch.py
