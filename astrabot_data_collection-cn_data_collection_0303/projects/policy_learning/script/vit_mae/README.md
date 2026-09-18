<!--
 * @Author: Si-Yuan Huang siyuan.huang@astrabot.com
 * @Date: 2025-08-28 17:26:56
 * @LastEditors: Si-Yuan Huang siyuan.huang@astrabot.com
 * @LastEditTime: 2025-08-28 17:34:16
 * @FilePath: /rndcode/projects/policy_learning/script/vit_mae/README.md
 * @Description: 
 * 
-->
# ViTMAE Pretraining

## Data Preparation with LeRobotDataset

The `run_mae.py` script expect a dataset with the following structure:

```
dataset/
├── train/
│   └── images/  (or any folder name)
│       ├── image1.png
│       ├── image2.png
│       └── ...
└── validation/
    └── images/
        ├── image1.png
        ├── image2.png
        └── ...
```

This section is for converting LeRobotDataset to this structure. If you have already had your dataset prepared you may go to the next section.

First find all the videos in LeRobotDataset and convert them to image frames. To prevent getting too much image frames you may set sampling rate.

```
python vit_mae/convert_video_to_image.py path/to/lerobotdataset output/path --sample-rate 10
```

Then, convert the frames to expected dataset architecture with a training dataset and a val set.

```
python setup_image_dataset.py <converted_frames> <output> --mae
```

## Start Training with Visualization and WandB Logging

```bash
python vit_mae/run_mae.py --overwrite_output_dir \
    --model_name_or_path=facebook/vit-mae-base \
    --wandb_project="vit_mae" \
    --log_predictions True \
    --no_cuda False \
    --dataloader_num_workers 10 \
    --dataset_name imagefolder \
    --train_dir data/packing_frames \
    --remove_unused_columns False \
    --label_names pixel_values \
    --output_dir ./mae_packing0805-0806 \
    --mask_ratio 0.75 \
    --norm_pix_loss \
    --do_train \
    --do_eval \
    --base_learning_rate 1.5e-4 \
    --lr_scheduler_type cosine \
    --weight_decay 0.05 \
    --num_train_epochs 800 \
    --warmup_ratio 0.05 \
    --per_device_train_batch_size 256 \
    --per_device_eval_batch_size 64 \
    --logging_strategy steps \
    --logging_steps 10 \
    --eval_strategy epoch \
    --save_strategy epoch \
    --load_best_model_at_end True \
    --save_total_limit 3 \
    --seed 1337
```