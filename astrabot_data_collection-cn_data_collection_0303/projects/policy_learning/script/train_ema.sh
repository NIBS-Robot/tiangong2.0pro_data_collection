# 设置GPU设备
CUDA_VISIBLE_DEVICES=1
# 主要训练命令
python train_ema.py \
    --steps 160000 \
    --dataset.type lerobot \
    --dataset.video_backend decord \
    --ema.use_ema true \
    --dataset.root /scratch/shared-data/us_nas_mount/datasets/serve_pasta0601 \
    --dataset.load_additional_info true \
    --policy.type diffpo_dit \
    --policy.use_relative_action true \
    --robot_setup.type xarm_mobile_dual \
    --wandb.project diffpo_dit \
    --job_name test \
    --dataloader.batch_size 64 \
    --dataloader.num_workers 16