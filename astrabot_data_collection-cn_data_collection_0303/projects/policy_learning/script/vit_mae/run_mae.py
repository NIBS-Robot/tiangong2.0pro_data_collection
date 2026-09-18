"""
Author: Si-Yuan Huang siyuan.huang@astrabot.com
Date: 2025-08-20 17:26:56
LastEditors: Si-Yuan Huang siyuan.huang@astrabot.com
LastEditTime: 2025-08-28 17:31:00
FilePath: /rndcode/projects/policy_learning/script/vit_mae/run_mae.py
Description: 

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
"""

import logging
import os
import sys
from dataclasses import dataclass, field
from typing import Optional

import torch
import matplotlib.pyplot as plt
import numpy as np
from datasets import load_dataset
from torchvision.transforms import (
    Compose,
    Lambda,
    Normalize,
    RandomHorizontalFlip,
    RandomResizedCrop,
    ToTensor,
    ColorJitter,
    RandomRotation,
    RandomAdjustSharpness,
    RandomAutocontrast,
    RandomChoice,
    RandomErasing,
)
from torchvision.transforms.functional import InterpolationMode

import transformers
from transformers import (
    HfArgumentParser,
    Trainer,
    TrainingArguments,
    ViTImageProcessor,
    ViTMAEConfig,
    ViTMAEForPreTraining,
)
from transformers.trainer_callback import TrainerCallback
from transformers.trainer_utils import get_last_checkpoint
from transformers.utils import check_min_version, send_example_telemetry
from transformers.utils.versions import require_version


""" Pre-training a 🤗 ViT model as an MAE (masked autoencoder), as proposed in https://huggingface.co/papers/2111.06377."""

logger = logging.getLogger(__name__)

# Will error if the minimal version of Transformers is not installed. Remove at your own risks.
check_min_version("4.56.0.dev0")

require_version(
    "datasets>=1.8.0",
    "To fix: pip install -r examples/pytorch/image-pretraining/requirements.txt",
)


@dataclass
class DataTrainingArguments:
    """
    Arguments pertaining to what data we are going to input our model for training and eval.
    Using `HfArgumentParser` we can turn this class
    into argparse arguments to be able to specify them on
    the command line.
    """

    dataset_name: Optional[str] = field(
        default="imagefolder",
        metadata={"help": "Name of a dataset from the datasets package"},
    )
    dataset_config_name: Optional[str] = field(
        default=None,
        metadata={
            "help": "The configuration name of the dataset to use (via the datasets library)."
        },
    )
    trust_remote_code: bool = field(
        default=False,
        metadata={
            "help": (
                "Whether to trust the execution of code from datasets/models defined on the Hub."
                " This option should only be set to `True` for repositories you trust and in which you have read the"
                " code, as it will execute code present on the Hub on your local machine."
            )
        },
    )
    image_column_name: Optional[str] = field(
        default=None, metadata={"help": "The column name of the images in the files."}
    )
    train_dir: Optional[str] = field(
        default=None, metadata={"help": "A folder containing the training data."}
    )
    validation_dir: Optional[str] = field(
        default=None, metadata={"help": "A folder containing the validation data."}
    )
    train_val_split: Optional[float] = field(
        default=0.15, metadata={"help": "Percent to split off of train for validation."}
    )
    max_train_samples: Optional[int] = field(
        default=None,
        metadata={
            "help": (
                "For debugging purposes or quicker training, truncate the number of training examples to this "
                "value if set."
            )
        },
    )
    max_eval_samples: Optional[int] = field(
        default=None,
        metadata={
            "help": (
                "For debugging purposes or quicker training, truncate the number of evaluation examples to this "
                "value if set."
            )
        },
    )

    def __post_init__(self):
        data_files = {}
        if self.train_dir is not None:
            data_files = self.train_dir
        # if self.validation_dir is not None:
        #     data_files["val"] = self.validation_dir
        self.data_files = data_files if data_files else None


@dataclass
class ModelArguments:
    """
    Arguments pertaining to which model/config/image processor we are going to pre-train.
    """

    model_name_or_path: str = field(
        default=None,
        metadata={
            "help": (
                "The model checkpoint for weights initialization. Don't set if you want to train a model from scratch."
            )
        },
    )
    config_name: Optional[str] = field(
        default=None,
        metadata={
            "help": "Pretrained config name or path if not the same as model_name_or_path"
        },
    )
    config_overrides: Optional[str] = field(
        default=None,
        metadata={
            "help": (
                "Override some existing default config settings when a model is trained from scratch. Example: "
                "n_embd=10,resid_pdrop=0.2,scale_attn_weights=false,summary_type=cls_index"
            )
        },
    )
    cache_dir: Optional[str] = field(
        default=None,
        metadata={
            "help": "Where do you want to store the pretrained models downloaded from s3"
        },
    )
    model_revision: str = field(
        default="main",
        metadata={
            "help": "The specific model version to use (can be a branch name, tag name or commit id)."
        },
    )
    image_processor_name: str = field(
        default=None, metadata={"help": "Name or path of preprocessor config."}
    )
    token: str = field(
        default=None,
        metadata={
            "help": (
                "The token to use as HTTP bearer authorization for remote files. If not specified, will use the token "
                "generated when running `hf auth login` (stored in `~/.huggingface`)."
            )
        },
    )
    mask_ratio: float = field(
        default=0.75,
        metadata={
            "help": "The ratio of the number of masked tokens in the input sequence."
        },
    )
    norm_pix_loss: bool = field(
        default=True,
        metadata={
            "help": "Whether or not to train with normalized pixel values as target."
        },
    )


@dataclass
class CustomTrainingArguments(TrainingArguments):
    base_learning_rate: float = field(
        default=1e-3,
        metadata={
            "help": "Base learning rate: absolute_lr = base_lr * total_batch_size / 256."
        },
    )
    wandb_project: Optional[str] = field(
        default=None,
        metadata={
            "help": (
                "Weights & Biases project name. "
                "If set and reporting to wandb, overrides WANDB_PROJECT."
            )
        },
    )
    wandb_run_name: Optional[str] = field(
        default=None,
        metadata={
            "help": (
                "Weights & Biases run name. "
                "If set, mapped to TrainingArguments.run_name."
            )
        },
    )
    log_predictions: bool = field(
        default=False,
        metadata={
            "help": "If True, periodically logs a few input images to wandb during training."
        },
    )
    log_predictions_steps: int = field(
        default=500,
        metadata={
            "help": "How often (in training steps) to log prediction visuals to wandb."
        },
    )
    num_log_images: int = field(
        default=9,
        metadata={"help": "Number of images to include when logging visuals to wandb."},
    )


def visualize_3x3_grid(original_images, reconstructed_images, step):
    """
    Visualize 9 images in a 3x3 grid for both original and reconstructed images side by side.

    Args:
        original_images: numpy array of shape (9, 224, 224, 3) with values in [0, 255]
        reconstructed_images: numpy array of shape (9, 224, 224, 3) with values in [0, 255]
        step: current training step for filename
    """
    plt.close()
    if len(original_images) != 9 or len(reconstructed_images) != 9:
        print(
            f"Warning: Expected 9 images, got {len(original_images)} original and {len(reconstructed_images)} reconstructed"
        )
        return

    # Create figure with 2 subplots side by side (original and reconstructed)
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(16, 8))

    # Create 3x3 grid for original images
    original_grid = np.zeros((3 * 224, 3 * 224, 3), dtype=np.uint8)
    for i in range(3):
        for j in range(3):
            idx = i * 3 + j
            original_grid[i * 224 : (i + 1) * 224, j * 224 : (j + 1) * 224, :] = (
                original_images[idx]
            )

    # Create 3x3 grid for reconstructed images
    reconstructed_grid = np.zeros((3 * 224, 3 * 224, 3), dtype=np.uint8)
    for i in range(3):
        for j in range(3):
            idx = i * 3 + j
            reconstructed_grid[i * 224 : (i + 1) * 224, j * 224 : (j + 1) * 224, :] = (
                reconstructed_images[idx]
            )

    # Display original images grid
    ax1.imshow(original_grid)
    ax1.set_title("Original Images (3x3 Grid)", fontsize=16, fontweight="bold")
    ax1.axis("off")

    # Add grid lines for original
    for i in range(1, 3):
        ax1.axhline(y=i * 224, color="white", linewidth=2)
        ax1.axvline(x=i * 224, color="white", linewidth=2)

    # Display reconstructed images grid
    ax2.imshow(reconstructed_grid)
    ax2.set_title("Reconstructed Images (3x3 Grid)", fontsize=16, fontweight="bold")
    ax2.axis("off")

    # Add grid lines for reconstructed
    for i in range(1, 3):
        ax2.axhline(y=i * 224, color="white", linewidth=2)
        ax2.axvline(x=i * 224, color="white", linewidth=2)

    plt.tight_layout()

    # Save the figure
    filename = f"mae_comparison_step_{step}.png"
    plt.savefig(filename, dpi=150, bbox_inches="tight")
    print(f"Saved visualization to {filename}")

    # # Show the plot
    # plt.show()
    # Get the plot as a numpy array
    # plot_array = np.array(fig)
    # print(f"Plot array shape: {plot_array.shape}")
    # plt.close()
    return fig


def collate_fn(examples):
    pixel_values = torch.stack([example["pixel_values"] for example in examples])
    return {"pixel_values": pixel_values}


class WandbImageLoggerCallback(TrainerCallback):
    """Callback to log input images and MAE reconstructions to Weights & Biases."""

    def __init__(
        self,
        dataset,
        image_processor: ViTImageProcessor,
        log_steps: int,
        num_images: int,
    ):
        self.dataset = dataset
        self.image_processor = image_processor
        self.log_steps = max(1, int(log_steps))
        self.num_images = max(1, int(num_images))

    def on_log(self, args, state, control, **kwargs):
        # Only act every log_steps and skip step 0
        if state.global_step is None or state.global_step == 0:
            return
        if state.global_step % self.log_steps != 0:
            return
        try:
            import wandb  # noqa: F401
        except Exception:
            return

        model = kwargs.get("model")
        if model is None:
            return

        # Store original training mode
        original_mode = model.training

        with torch.no_grad():
            count = min(self.num_images, len(self.dataset))
            samples = [self.dataset[i] for i in range(count)]
            if not samples or "pixel_values" not in samples[0]:
                return

            pixel_values = torch.stack(
                [s["pixel_values"] for s in samples]
            )  # (N, C, H, W), normalized

            # Move to model's device
            device = next(model.parameters()).device
            pixel_values = pixel_values.to(device)

            # Get model predictions
            model.eval()
            outputs = model(pixel_values)
            # print(outputs)

            # Get reconstructed images from model output
            # MAE output contains 'logits' which are the reconstructed patches
            if hasattr(outputs, "logits"):
                reconstructed = outputs.logits
            elif hasattr(outputs, "reconstruction"):
                reconstructed = outputs.reconstruction
            else:
                # Fallback: try to find reconstruction in output dict
                reconstructed = getattr(outputs, "last_hidden_state", pixel_values)

            # Denormalize for visualization
            mean = (
                torch.tensor(self.image_processor.image_mean).view(-1, 1, 1).to(device)
            )
            std = torch.tensor(self.image_processor.image_std).view(-1, 1, 1).to(device)

            # Original images
            original_images = pixel_values * std + mean
            original_images = original_images.clamp(0, 1)
            original_uint8 = (
                (original_images * 255)
                .to(torch.uint8)
                .permute(0, 2, 3, 1)
                .cpu()
                .numpy()
            )

            # For MAE, we need to unpatchify the reconstruction
            # The reconstruction is in patch format, need to convert back to image
            if hasattr(model, "unpatchify") and reconstructed.dim() == 3:
                # reconstructed shape: (batch_size, num_patches, patch_size^2 * channels)
                reconstructed_images = model.unpatchify(reconstructed)
            else:
                # If already in image format or can't unpatchify
                reconstructed_images = reconstructed

            # Ensure reconstructed images are in the right format
            if reconstructed_images.shape != pixel_values.shape:
                # Try to reshape or interpolate to match
                print(f"Reconstructed images shape: {reconstructed_images.shape}")
                print(f"Pixel values shape: {pixel_values.shape}")
                reconstructed_images = torch.nn.functional.interpolate(
                    reconstructed_images,
                    size=pixel_values.shape[-2:],
                    mode="bilinear",
                    align_corners=False,
                )

            # Denormalize reconstructed images
            reconstructed_images = reconstructed_images * std + mean
            reconstructed_images = reconstructed_images.clamp(0, 1)
            reconstructed_uint8 = (
                (reconstructed_images * 255)
                .to(torch.uint8)
                .permute(0, 2, 3, 1)
                .cpu()
                .numpy()
            )

        # Create wandb images
        # original_wandb = [
        #     wandb.Image(img, caption=f"original_{i}")
        #     for i, img in enumerate(original_uint8)
        # ]
        # reconstructed_wandb = [
        #     wandb.Image(img, caption=f"reconstructed_{i}")
        #     for i, img in enumerate(reconstructed_uint8)
        # ]

        # Create 3x3 grid visualization
        fig = visualize_3x3_grid(original_uint8, reconstructed_uint8, state.global_step)
        # Log the plot as a wandb image
        wandb.log({"mae_comparison": wandb.Image(fig)}, step=int(state.global_step))

        # Restore original training mode
        model.train(original_mode)


def main():
    # See all possible arguments in src/transformers/training_args.py
    # or by passing the --help flag to this script.
    # We now keep distinct sets of args, for a cleaner separation of concerns.

    parser = HfArgumentParser(
        (ModelArguments, DataTrainingArguments, CustomTrainingArguments)
    )
    if len(sys.argv) == 2 and sys.argv[1].endswith(".json"):
        # If we pass only one argument to the script and it's the path to a json file,
        # let's parse it to get our arguments.
        model_args, data_args, training_args = parser.parse_json_file(
            json_file=os.path.abspath(sys.argv[1])
        )
    else:
        model_args, data_args, training_args = parser.parse_args_into_dataclasses()

    # Sending telemetry. Tracking the example usage helps us better allocate resources to maintain them. The
    # information sent is the one passed as arguments along with your Python/PyTorch versions.
    send_example_telemetry("run_mae", model_args, data_args)

    # Setup logging
    logging.basicConfig(
        format="%(asctime)s - %(levelname)s - %(name)s - %(message)s",
        datefmt="%m/%d/%Y %H:%M:%S",
        handlers=[logging.StreamHandler(sys.stdout)],
    )

    if training_args.should_log:
        # The default of training_args.log_level is passive, so we set log level at info here to have that default.
        transformers.utils.logging.set_verbosity_info()

    log_level = training_args.get_process_log_level()
    logger.setLevel(log_level)
    transformers.utils.logging.set_verbosity(log_level)
    transformers.utils.logging.enable_default_handler()
    transformers.utils.logging.enable_explicit_format()

    # Log on each process the small summary:
    logger.warning(
        f"Process rank: {training_args.local_rank}, device: {training_args.device}, n_gpu: {training_args.n_gpu}, "
        + f"distributed training: {training_args.parallel_mode.value == 'distributed'}, 16-bits training: {training_args.fp16}"
    )

    # Debug GPU availability
    import torch

    logger.warning(f"PyTorch CUDA available: {torch.cuda.is_available()}")
    logger.warning(f"PyTorch CUDA device count: {torch.cuda.device_count()}")
    if torch.cuda.is_available():
        logger.warning(
            f"GPU devices: {[torch.cuda.get_device_name(i) for i in range(torch.cuda.device_count())]}"
        )
    logger.warning(
        f"Training args use_cpu: {getattr(training_args, 'use_cpu', 'Not set')}"
    )
    logger.warning(
        f"Training args no_cuda: {getattr(training_args, 'no_cuda', 'Not set')}"
    )
    logger.info(f"Training/evaluation parameters {training_args}")

    # Detecting last checkpoint.
    last_checkpoint = None
    if (
        os.path.isdir(training_args.output_dir)
        and training_args.do_train
        and not training_args.overwrite_output_dir
    ):
        last_checkpoint = get_last_checkpoint(training_args.output_dir)
        if last_checkpoint is None and len(os.listdir(training_args.output_dir)) > 0:
            raise ValueError(
                f"Output directory ({training_args.output_dir}) already exists and is not empty. "
                "Use --overwrite_output_dir to overcome."
            )
        elif (
            last_checkpoint is not None and training_args.resume_from_checkpoint is None
        ):
            logger.info(
                f"Checkpoint detected, resuming training at {last_checkpoint}. To avoid this behavior, change "
                "the `--output_dir` or add `--overwrite_output_dir` to train from scratch."
            )

    # Map custom wandb args to Trainer/Env before any initialization that might rely on them
    if (
        isinstance(training_args.report_to, (list, tuple))
        and "wandb" in training_args.report_to
    ):
        # Set project and run name if provided
        if training_args.wandb_project:
            os.environ["WANDB_PROJECT"] = training_args.wandb_project
        if training_args.wandb_run_name and not training_args.run_name:
            training_args.run_name = training_args.wandb_run_name

    # Initialize our dataset.
    print(f"data_args.data_files: {data_args.data_files}")
    print(f"data_args.dataset_name: {data_args.dataset_name}")
    ds = load_dataset(
        data_args.dataset_name,
        data_args.dataset_config_name,
        data_dir=data_args.data_files,
        cache_dir=model_args.cache_dir,
        token=model_args.token,
        trust_remote_code=data_args.trust_remote_code,
    )

    # If we don't have a validation split, split off a percentage of train as validation.
    data_args.train_val_split = (
        None if "validation" in ds else data_args.train_val_split
    )
    if isinstance(data_args.train_val_split, float) and data_args.train_val_split > 0.0:
        split = ds["train"].train_test_split(data_args.train_val_split)
        ds["train"] = split["train"]
        ds["validation"] = split["test"]

    # Load pretrained model and image processor
    #
    # Distributed training:
    # The .from_pretrained methods guarantee that only one local process can concurrently
    # download model & vocab.
    config_kwargs = {
        "cache_dir": model_args.cache_dir,
        "revision": model_args.model_revision,
        "token": model_args.token,
    }
    if model_args.config_name:
        config = ViTMAEConfig.from_pretrained(model_args.config_name, **config_kwargs)
    elif model_args.model_name_or_path:
        config = ViTMAEConfig.from_pretrained(
            model_args.model_name_or_path, **config_kwargs
        )
    else:
        config = ViTMAEConfig()
        logger.warning("You are instantiating a new config instance from scratch.")
        if model_args.config_overrides is not None:
            logger.info(f"Overriding config: {model_args.config_overrides}")
            config.update_from_string(model_args.config_overrides)
            logger.info(f"New config: {config}")

    # adapt config
    config.update(
        {
            "mask_ratio": model_args.mask_ratio,
            "norm_pix_loss": model_args.norm_pix_loss,
        }
    )

    # create image processor
    if model_args.image_processor_name:
        image_processor = ViTImageProcessor.from_pretrained(
            model_args.image_processor_name, **config_kwargs
        )
    elif model_args.model_name_or_path:
        image_processor = ViTImageProcessor.from_pretrained(
            model_args.model_name_or_path, **config_kwargs
        )
    else:
        image_processor = ViTImageProcessor()

    # create model
    if model_args.model_name_or_path:
        model = ViTMAEForPreTraining.from_pretrained(
            model_args.model_name_or_path,
            from_tf=bool(".ckpt" in model_args.model_name_or_path),
            config=config,
            cache_dir=model_args.cache_dir,
            revision=model_args.model_revision,
            token=model_args.token,
        )
    else:
        logger.info("Training new model from scratch")
        model = ViTMAEForPreTraining(config)

    if training_args.do_train:
        column_names = ds["train"].column_names
    else:
        column_names = ds["validation"].column_names

    if data_args.image_column_name is not None:
        image_column_name = data_args.image_column_name
    elif "image" in column_names:
        image_column_name = "image"
    elif "img" in column_names:
        image_column_name = "img"
    else:
        image_column_name = column_names[0]

    # transformations as done in original MAE paper
    # source: https://github.com/facebookresearch/mae/blob/main/main_pretrain.py
    if "shortest_edge" in image_processor.size:
        size = image_processor.size["shortest_edge"]
    else:
        size = (image_processor.size["height"], image_processor.size["width"])
    transforms = Compose(
        [
            Lambda(lambda img: img.convert("RGB") if img.mode != "RGB" else img),
            RandomResizedCrop(
                size, scale=(0.2, 1.0), interpolation=InterpolationMode.BICUBIC
            ),
            RandomHorizontalFlip(),
            # Geometric augmentations
            RandomRotation(degrees=5, interpolation=InterpolationMode.BILINEAR),
            # Random 90-degree rotations (0, 90, 180, 270 degrees)
            RandomChoice(
                [
                    Lambda(lambda x: x),  # 0 degrees (no rotation)
                    Lambda(lambda x: x.rotate(90, expand=True)),  # 90 degrees
                    Lambda(lambda x: x.rotate(180, expand=True)),  # 180 degrees
                    Lambda(lambda x: x.rotate(270, expand=True)),  # 270 degrees
                ]
            ),
            # Color augmentations - apply with some probability
            ColorJitter(
                brightness=0.2,  # ±20% brightness variation
                contrast=0.2,  # ±20% contrast variation
                saturation=0.2,  # ±20% saturation variation
                hue=0.1,  # ±10% hue variation (±36 degrees)
            ),
            # Additional augmentations with probability
            RandomAdjustSharpness(sharpness_factor=2, p=0.3),
            RandomAutocontrast(p=0.2),
            # GaussianBlur(kernel_size=3, sigma=(0.1, 2.0)),
            ToTensor(),
            # Tensor-based augmentations (applied after ToTensor)
            RandomErasing(p=0.1, scale=(0.02, 0.20), ratio=(0.3, 3.3)),
            Normalize(mean=image_processor.image_mean, std=image_processor.image_std),
        ]
    )

    def preprocess_images(examples):
        """Preprocess a batch of images by applying transforms."""

        examples["pixel_values"] = [
            transforms(image) for image in examples[image_column_name]
        ]
        return examples

    if training_args.do_train:
        if "train" not in ds:
            raise ValueError("--do_train requires a train dataset")
        if data_args.max_train_samples is not None:
            ds["train"] = (
                ds["train"]
                .shuffle(seed=training_args.seed)
                .select(range(data_args.max_train_samples))
            )
        # Set the training transforms
        ds["train"].set_transform(preprocess_images)

    if training_args.do_eval:
        if "validation" not in ds:
            raise ValueError("--do_eval requires a validation dataset")
        if data_args.max_eval_samples is not None:
            ds["validation"] = (
                ds["validation"]
                .shuffle(seed=training_args.seed)
                .select(range(data_args.max_eval_samples))
            )
        # Set the validation transforms
        ds["validation"].set_transform(preprocess_images)

    # Compute absolute learning rate
    total_train_batch_size = (
        training_args.train_batch_size
        * training_args.gradient_accumulation_steps
        * training_args.world_size
    )
    if training_args.base_learning_rate is not None:
        training_args.learning_rate = (
            training_args.base_learning_rate * total_train_batch_size / 256
        )

    # Initialize our trainer
    callbacks = None
    enable_wandb = (
        isinstance(training_args.report_to, (list, tuple))
        and "wandb" in training_args.report_to
    )
    if enable_wandb and training_args.do_eval and training_args.log_predictions:
        callbacks = [
            WandbImageLoggerCallback(
                dataset=ds["validation"],
                image_processor=image_processor,
                log_steps=training_args.log_predictions_steps,
                num_images=training_args.num_log_images,
            )
        ]

    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=ds["train"] if training_args.do_train else None,
        eval_dataset=ds["validation"] if training_args.do_eval else None,
        processing_class=image_processor,
        data_collator=collate_fn,
        callbacks=callbacks,
    )

    # Training
    if training_args.do_train:
        checkpoint = None
        if training_args.resume_from_checkpoint is not None:
            checkpoint = training_args.resume_from_checkpoint
        elif last_checkpoint is not None:
            checkpoint = last_checkpoint
        train_result = trainer.train(resume_from_checkpoint=checkpoint)
        trainer.save_model()
        trainer.log_metrics("train", train_result.metrics)
        trainer.save_metrics("train", train_result.metrics)
        trainer.save_state()

    # Evaluation
    if training_args.do_eval:
        metrics = trainer.evaluate()
        trainer.log_metrics("eval", metrics)
        trainer.save_metrics("eval", metrics)

    # Write model card and (optionally) push to hub
    kwargs = {
        "tasks": "masked-auto-encoding",
        "dataset": data_args.dataset_name,
        "tags": ["masked-auto-encoding"],
    }
    if training_args.push_to_hub:
        trainer.push_to_hub(**kwargs)
    else:
        trainer.create_model_card(**kwargs)


def _mp_fn(index):
    # For xla_spawn (TPUs)
    main()


if __name__ == "__main__":
    main()
