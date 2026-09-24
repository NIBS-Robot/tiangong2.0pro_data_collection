# 允许本地图形访问
xhost +local:root

# 启动容器
docker run -it --name ros2_jazzy \
  --network=host \
  -e DISPLAY=$DISPLAY \
  -v /tmp/.X11-unix:/tmp/.X11-unix:rw \
  -v /home/ubuntu/tiangong2.0pro_data_collection:/root/tiangong2.0pro_data_collection \
  --shm-size=2g \
  osrf/ros:jazzy-desktop \
  /bin/bash -c "echo 'source /opt/ros/jazzy/setup.bash' >> ~/.bashrc && exec bash"
