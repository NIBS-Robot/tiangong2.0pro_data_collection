cd /root/tiangong2.0pro_data_collection/astrabot_data_collection-cn_data_collection_0303/projects/robot_data_collection
source ../../.venv/bin/activate

python run_policy_collection.py \
  --dataset-root /data/tiangong_policy/20261222 \
  --task "'Sort all test tubes by color: move all red test tubes from the dark-blue rack to the orange rack first, then move all purple test tubes to the light-blue rack. Continue until all test tubes are sorted.'" \
  --server-address 192.168.41.104:8080 \
  --pretrained-name-or-path /home/nibs/lerobot/checkpoints/1221_sarm2_final_lerobot/127500_deploy/pretrained_model \
  --policy-type smolvla \
  --actions-per-chunk 50 \
  --chunk-size-threshold 0.7 \
  --aggregate-fn-name weighted_average
