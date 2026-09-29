# 在coal和pinocchio下手动git clone https://github.com/jrl-umi3218/jrl-cmakemodules.git
# 手动安装engienpy并设置环境变量 export CMAKE_PREFIX_PATH="/opt/openrobots:$CMAKE_PREFIX_PATH"
# 在src/ocs2_ros2/ocs2_sqp/blasfeo_catkin 手动 git clone https://github.com/giaf/blasfeo.git
# 在src/ocs2_ros2/ocs2_sqp/hpipm_catkin 手动 git clone https://github.com/giaf/hpipm.git
# 手动安装sudo apt-get install liboctomap-dev
# 手动安装 sudo apt install ros-jazzy-diagnostic-updater
# 运行rosdep install --from-paths src --ignore-src -r -y

# 手动安装双手腕相机设备别名 (需要 sudo 密码)
# 在仓库根目录执行 —— 通过 udev 规则把两颗 USB 相机固定为 /dev/right_camera (右, JR0002) /
# /dev/left_camera (左, JR0001); 规则文件 udev/99-camera-aliases.rules 按 VID/PID + serial 绑定, 换 USB 口/hub 不失效:
```bash
sudo install -m 0644 udev/99-camera-aliases.rules /etc/udev/rules.d/
sudo udevadm control --reload-rules
sudo udevadm trigger --action=add --subsystem-match=video4linux
ls -l /dev/right_camera /dev/left_camera    # 期望: right_camera -> video0, left_camera -> video2
```
# 注意: 这两颗相机的 serial 实际是型号字符串 (JR0002 / JR0001), 不是唯一序列号;
#       若以后换成两颗同型号相机, 需改用规则文件末尾注释里的 USB 端口绑定方案。
