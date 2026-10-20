#！/bin/bash

source ~/.bashrc
source /opt/ros/jazzy/setup.bash
source ./install/setup.bash
# time_compensate:=true 开启时间补偿（launch 中默认 false）:
# 控制器下发指令时，会用当前 MPC 策略把观测向前推演 30ms（rollout），
# 以预测的未来状态代替实测状态，补偿采集/求解/通信到执行的端到端延迟；
# 设为 false 时则直接使用实测观测。
ros2 launch tiangong2pro_controller_bringup tiangong2pro_arm.launch.py \
    time_compensate:=true \
