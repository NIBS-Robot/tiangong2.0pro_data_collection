#！/bin/bash

source ~/.bashrc
source /opt/ros/jazzy/setup.bash
source ./install/setup.bash
ros2 launch astrabot_xr1_evt2_description gz_sim.launch.py

