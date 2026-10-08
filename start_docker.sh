# 允许本地图形访问
xhost +local:root

# 启动容器
# docker run -it --name ros2_jazzy \
#   --network=host \
#   -e DISPLAY=$DISPLAY \
#   -v /tmp/.X11-unix:/tmp/.X11-unix:rw \
#   -v /home/ubuntu/tiangong2.0pro_data_collection:/root/tiangong2.0pro_data_collection \
#   --shm-size=2g \
#   osrf/ros:jazzy-desktop \
#   /bin/bash -c "echo 'source /opt/ros/jazzy/setup.bash' >> ~/.bashrc && exec bash"

# docker run -it --name ros2_jazzy_cam \
#   --network=host \
#   -e DISPLAY=$DISPLAY \
#   -v /tmp/.X11-unix:/tmp/.X11-unix:rw \
#   -v /home/ubuntu/tiangong2.0pro_data_collection:/root/tiangong2.0pro_data_collection \
#   --shm-size=2g \
#   --device /dev/video0:/dev/right_camera \
#   --device /dev/video2:/dev/left_camera \
#   ros2_jazzy:cams-20260927 \
#   /bin/bash -c "echo 'source /opt/ros/jazzy/setup.bash' >> ~/.bashrc && exec bash"

docker run -it --name ros2_jazzy_privileged \
  --network=host \
  -e DISPLAY=$DISPLAY \
  -v /tmp/.X11-unix:/tmp/.X11-unix:rw \
  -v /home/ubuntu/tiangong2.0pro_data_collection:/root/tiangong2.0pro_data_collection \
  --ipc=host \
  --device /dev/video0:/dev/right_camera \
  --device /dev/video2:/dev/left_camera \
  --privileged \
  ros2_jazzy:cams-20260927 \
  /bin/bash -c "echo 'source /opt/ros/jazzy/setup.bash' >> ~/.bashrc && exec bash"