# cd /home/ws/astrabot_data_collection-cn_data_collection_0303
cd astrabot_data_collection-cn_data_collection_0303
source .venv/bin/activate
export LIVEKIT_API_KEY="devkey"
export LIVEKIT_API_SECRET="secret"
python ./projects/robot_data_collection/node/teleop/streaming/livekit_streaming/livekit_server.py
