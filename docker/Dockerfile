FROM osrf/ros:jazzy-desktop

ARG DEBIAN_FRONTEND=noninteractive

RUN apt-get update && apt-get install -y --no-install-recommends \
    build-essential \
    clang \
    cmake \
    curl \
    git \
    iputils-ping \
    libassimp-dev \
    libboost-all-dev \
    libeigen3-dev \
    liboctomap-dev \
    libtinyxml2-dev \
    liburdfdom-dev \
    net-tools \
    pkg-config \
    python3-colcon-common-extensions \
    python3-pip \
    python3-rosdep \
    python3-vcstool \
    ros-jazzy-diagnostic-updater \
    ros-jazzy-gz-ros2-control \
    ros-jazzy-interactive-markers \
    ros-jazzy-robot-state-publisher \
    ros-jazzy-ros-gz \
    ros-jazzy-ros2-control \
    ros-jazzy-ros2-controllers \
    ros-jazzy-tf2-geometry-msgs \
    ros-jazzy-tf2-ros \
    ros-jazzy-xacro \
    usbutils \
    && rm -rf /var/lib/apt/lists/*

RUN if [ ! -f /etc/ros/rosdep/sources.list.d/20-default.list ]; then \
      rosdep init; \
    fi \
    && rosdep update

RUN curl -sSL https://get.livekit.io | bash

COPY entrypoint.sh /usr/local/bin/ros_entrypoint.sh
COPY install_dependencies.sh /usr/local/bin/install_dependencies
RUN chmod +x /usr/local/bin/ros_entrypoint.sh /usr/local/bin/install_dependencies

RUN echo 'source /opt/ros/jazzy/setup.bash' >> /root/.bashrc \
    && echo 'if [ -f /home/ws/install/setup.bash ]; then source /home/ws/install/setup.bash; fi' >> /root/.bashrc

WORKDIR /home/ws
ENTRYPOINT ["/usr/local/bin/ros_entrypoint.sh"]
CMD ["bash"]
