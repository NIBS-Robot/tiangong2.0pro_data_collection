#!/bin/bash

# GPU and process configuration
CUDA_VISIBLE_DEVICES=1,2,7 accelerate launch --num_processes=3 train_accelerate.py \
    --steps=2000000 \
    --dataset.type=lerobot \
    --dataset.video_backend=decord \
    --ema.use_ema=true \
    --dataset.load_additional_info=true \
    --dataset.load_prompt_keys=true \
    --dataset.root=/scratch/shared-data/package_glasses_0702 \
    --policy.type=diffpo_dit \
    --policy.use_relative_action=true \
    --robot_setup.type=xarm_dual \
    --wandb.project=diffpo_dit \
    --job_name=glass_packing_accelerate \
    --dataloader.batch_size=4 \
    --dataloader.num_workers=16 \
    --dataloader.collate_fn=prompts_as_list \
    --dataloader.shuffle=false