# Training guides

## 1. Diffusion Policy

### Training on XArm WSG

Not needed for now.

<!-- ```bash
CUDA_VISIBLE_DEVICES=2 python bos_learning/script/train_ema.py \
    --dataset.root="/data/siyuan/pi0/code/policy_learning_pipline/data/xarm_coffee_800" \
    --dataset.cache_video_frames="all" \
    --dataset.cache_frame_size="[240,320]" \
    --policy.type="diffpo_unet" \
    --robot_setup.type="xarm_wsg"\
    --job_name="xarm_coffee_800"\
    --dataloader.batch_size=512\
    --dataloader.num_workers=16
``` -->

### Training on XArm Dual

```bash
CUDA_VISIBLE_DEVICES=0 python policy_learning_pipline/bos_learning/script/train_ema_debug.py\
    --steps=160000 \
    --ema.use_ema=true\
    --dataset.root="/scratch/hsy/code/policy_learning_pipline/data/xarm_dual/pour_1000"\
    --dataset.cache_video_frames="all" \
    --dataset.cache_frame_size="[240,320]" \
    --policy.type="diffpo_unet"\
    --policy.use_relative_action=true \
    --robot_setup.type="xarm_dual"\
    --wandb.project="diffpo_debug"\
    --job_name="pr1000_nogradscal"\
    --dataloader.batch_size=256\
    --dataloader.num_workers=16
```

## 2. PI0

### Training on XArm WSG

My modified pretrained model is saved under `data/outputs/2025.03.24/12.06_flowpo_unet_task2_evt1c_task1_0321/`. For the time being, you will need to modify the `config.json` file to change hyperparameters such as learning rate, scheduler decay steps, etc.

#### Full model finetuning

```bash
CUDA_VISIBLE_DEVICES=4 python policy_learning_pipline/bos_learning/script/train_ema.py --steps=160000\
    --ema.use_ema=true \
    --dataset.root="/scratch/hsy/code/policy_learning_pipline/data/xarm_wsg/coffee/feb_18"\
    --dataset.cache_video_frames="all" \
    --dataset.cache_frame_size="[240,320]" \
    --dataset.load_prompt_keys=true --dataset.load_additional_info=true\
    --policy.path="/scratch/hsy/data/pi0_ckpt_updated"\
    --policy.use_relative_action=true \
    --robot_setup.type="xarm_wsg"\
    --wandb.project="pi0_debug"\
    --job_name="cof800_fullfinetune"\
    --dataloader.batch_size=16\
    --dataloader.num_workers=16
```

#### Freeze Vision backbone and finetune the rest

#### Tune action expert only


### LoRA low-memory finetuning on XArm WSG

TODO: add lora finetuning script

```bash
CUDA_VISIBLE_DEVICES=0 python bos_learning/script/train_ema.py \
    --dataset.root="/data/siyuan/pi0/code/policy_learning_pipline/data/xarm_coffee_800" \
    --dataset.cache_video_frames="all" \
    --dataset.cache_frame_size="[240,320]" \
    --dataset.load_prompt_keys=true \
    --policy.path="/data/siyuan/data/pi0_ckpt_updated" \
    --policy.use_lora=true \
    --policy.use_relative_action=true \
    --policy.freq=15 \
    --robot_setup.type="xarm_wsg" \
    --job_name="xarm_coffee_800" \
    --dataloader.batch_size=16 \
    --dataloader.num_workers=8
```
