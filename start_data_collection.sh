cd astrabot_data_collection-cn_data_collection_0303
source .venv/bin/activate
source /opt/ros/jazzy/setup.bash
#export ROS_DOMAIN_ID=4
ulimit -n 65535
export TZ=Asia/Shanghai
cd ./projects/robot_data_collection/graph
dora run tiangong2pro_data_collection.yaml
