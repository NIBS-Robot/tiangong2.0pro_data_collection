# Pi0 JAX Implementation

This document provides an overview of the **Pi0** policy implementation in JAX, as organized in the repository structure.

---

## environment setup

I recommend using uv to install the environment which will be much faster.
I already add the environment to the `pyproject.toml` file as project.optional-dependencies.pi0_jax.

[uv installation guide](https://docs.astral.sh/uv/getting-started/installation/)

```bash
uv sync
uv pip install -e .
uv pip install -e .[pi0_jax]
```
This should be able to work.

## 0. Overview of what I changed and What need to be done

- Allign cfg with `TrainPipelineConfig`
- Add a new `pi0_jax_config.py` file to configure the policy. 
- To avoid jax breaking other training environment, I put jax related code in 'pi0_base_policy.py'. 
    - This part probably need to be refactored in the future.
    - original code include a model config class which is used to create the model. I put parameters in `Pi0JaxConfig` and create the model in `pi0_base_policy.py`. Below is an example of how to create the model.
        ```python
        # Create policy configuration
        config = Pi0JaxConfig()

        # Initialize policy
        policy = Pi0JaxPolicy(
            model=None,  # Will be created internally
            config=config,
            rng=jax.random.key(0)
        )

        # Create the model
        model = policy.create()
        ```

- Add a new `jax_dataset_collate_fn.py` file which also Register as a subclass of `BaseCollator`
- Add `AddFieldsTransform` to data_transform_fn.py 
    - this is a custom transform that adds new fields to the data dictionary.
    - This is used to add `image_mask` to the data dictionary which is required by pi0 model.
- Add new dataset config `XArmMobileDualPi0JaxConfig` and `XArmDualPi0JaxConfig`
- Add new training script `train_ema_jax.py`
    - This script is used to train the pi0 model.
    - I did not change the init_train_state and train_step function.
    - I change the way of dataloader a little bit to be compatible with our pipeline.
        - This part need to be refactored in the future.
        - I define a class `DataLoaderImpl` to wrap the dataloader.
            - This class is used to process the data in the dataloader.
            - It will pad state and action to the length that is compatible with the pi0 model.
            - It handle normalization and prompt tokenization.
            - It also handle the image/state resizing.
            - The final output is observation and actions with appropriate sharding.

- Add new `pi0_transforms.py` file to define the transforms for the pi0 model.
    - This file is not used in the current implementation.

 **TODO:
    - Current implementation still using the original pi0-jax normalizer and tokenizer.
    - The infer function should be better refactored as well.
    - In deployment, instead of using make policy as other diffusion policy, I use the policy class directly. and use two functions to process the observation and action. That is the difference between this implementation and other diffusion policy implementation, pay attention to this part.**


## 1. Folder Structure & Roles

The code is organized under a folder named `pi0_jax`:

```
pi0_jax/
├── models/
│   ├── gemma.py
│   ├── lora.py
│   ├── model.py
│   ├── pi0.py
│   ├── pi0_jax.py
│   ├── pi0_transforms.py
│   ├── siglip.py
│   ├── tokenizer.py
│   └── vit.py
├── policies/
├── scripts/
├── shared/
│   ├── array_typing.py
│   ├── normalize.py
│   ├── nnx_utils.py
│   └── download.py
├── training/
│   ├── checkpoints.py
│   ├── optimizer.py
│   ├── sharding.py
│   ├── utils.py
│   └── weight_loaders.py
├── pi0_base_policy.py
├── pi0_jax_config.py
├── transforms.py
└── uv.lock
```

### Core Components:

**Models:**

1. **`models/model.py`**  
   - Contains `BaseModel` (an abstract class) and `Observation` (a dataclass)
   - Defines the core interfaces for models and observation structures
   - Implements helper functions for data processing

2. **`models/pi0_jax.py`**  
   - Implements the primary `Pi0` model class
   - Contains the flow matching algorithm implementation
   - Handles image, language, and state embedding

3. **`models/gemma.py`**  
   - Implementation of Gemma-based language model configurations
   - Defines the model variants (2B, 300M)

4. **`models/siglip.py`**  
   - Vision encoder implementation
   - Processes images into embeddings for the model

5. **`models/tokenizer.py`**  
   - Tokenizes text prompts for language inputs
   - Used during both training and inference

**Core Policy:**

1. **`pi0_base_policy.py`**  
   - Defines the `Pi0JaxPolicy` class
   - Handles inference and model management
   - Contains methods for creating and loading models

2. **`pi0_jax_config.py`**  
   - Contains `Pi0JaxConfig` for configuring the policy
   - Defines defaults for model parameters, dimensions, etc.
   - Provides methods for optimizer and scheduler configuration

**Training & Utils:**

1. **`training/checkpoints.py`**  
   - Manages model checkpointing and restoring
   - Handles saving and loading model weights

2. **`training/optimizer.py`**  
   - Defines optimizer configurations (AdamW)
   - Implements learning rate schedules (CosineDecay)

3. **`training/utils.py`**  
   - Contains `TrainState` class and utility functions
   - Maintains model state during training

4. **`shared/array_typing.py`**  
   - Provides type checking for JAX arrays
   - Ensures tensor shapes and dtypes are correct

5. **`transforms.py`**  
   - Contains data transformation functions
   - Implements normalization, data augmentation, etc.

---

## 2. Important Details for Understanding the Code

### Pi0 Architecture Overview

The Pi0 model is a Vision-Language-Action flow model for robot control that integrates:
- A vision encoder (SigLIP)
- A language model (Gemma)
- A flow matching action generation mechanism

```
π0: A Vision-Language-Action Flow Model for General Robot Control

   ┌──────────────────────────────┐
   │               actions        │
   │               ▲              │
   │              ┌┴─────┐        │
   │  kv cache    │Gemma │        │
   │  ┌──────────►│Expert│        │
   │  │           │      │        │
   │ ┌┴────────┐  │300M  │        │
   │ │SigLIP+  │  └▲──▲──┘        │
   │ │Gemma 2B │   │  │           │
   │ │         │   │  robot state │
   │ │         │   noise          │
   │ └▲──▲─────┘                  │
   │  │  │                        │
   │  │  image(s)                 │
   │  language tokens             │
   └──────────────────────────────┘
```

### Key Classes and Workflows

1. **`Pi0JaxPolicy` (in `pi0_base_policy.py`):**
   - The main policy class used for inference
   - Creates and manages the underlying `Pi0` model
   - Processes observations and returns actions
   - Handles model loading and saving

2. **`Pi0` (in `models/pi0_jax.py`):**
   - Integrates the vision encoder, language model, and action generation
   - Implements the core flow matching algorithm
   - Key methods:
     - `embed_prefix()`: Processes images and language tokens
     - `embed_suffix()`: Processes state and action tokens
     - `compute_loss()`: Calculates flow matching loss for training
     - `sample_actions()`: Generates actions through iterative denoising

3. **Flow Matching Process:**
   - Starts with a noise distribution
   - Iteratively denoises to arrive at the target action distribution
   - During training: Learns to predict the vector field for denoising
   - During inference: Uses the learned vector field to denoise actions
   - Examples of forward/backward and denoising:
     1. Generate a noisy action sequence
     2. Process images and language through `embed_prefix()`
     3. Build KV cache from vision-language model
     4. Iteratively denoise using `sample_actions()`
     5. Output a refined action sequence ready for execution

### Training (in `train_ema_jax.py`)

The training script (`train_ema_jax.py`) manages:
- Dataset loading and preprocessing
- Model initialization and training loop
- Checkpointing and evaluation
- Logging metrics to Weights & Biases

Training workflow:
1. Initialize model and optimizer
2. Load and preprocess data
3. Train using flow matching loss
4. Apply EMA to model parameters
5. Save checkpoints periodically
6. Evaluate and log metrics

Example training command:
```bash
CUDA_VISIBLE_DEVICES=3 XLA_PYTHON_CLIENT_MEM_FRACTION=0.95 uv run robot_learning/script/train_ema_jax.py \
    --steps 160000 \
    --dataset.video_backend decord \
    --dataset.root /path/to/dataset \
    --dataset.load_additional_info true \
    --dataset.load_prompt_keys true \
    --dataloader.collate_fn jax_prompt_collator \
    --policy.type=pi0_jax \
    --robot_setup.type xarm_mobile_dual_pi0jax \
    --wandb.project pi0_jax_project \
    --job_name experiment_name \
    --dataloader.batch_size 32 \
    --dataloader.num_workers 16 \
    --overwrite true \
    --save_freq 5000
```

---

## 3. Task Configurations for Pi0 JAX

The Pi0 JAX implementation integrates with the robot learning pipeline through specific task configurations that define robot hardware setups and data processing pipelines. This section covers the robot configurations and data transform configurations used with Pi0 JAX. (this part is same as other diffusion policy implementation)

### 3.1 Available Task Configurations

**Pi0 JAX task configurations are defined in `robot_learning/robot/xarm/xarm_task_configs.py`:**

Robot configurations and data transform configurations are most important part.

1. **`XarmDualPI0JaxTaskConfig`** (`xarm_dual_pi0jax`)
   - **Robot**: Dual Xarm setup with stock grippers
   - **External Sensors**: Head camera (480×640×3, 30fps)
   - **Use Case**: Dual-arm manipulation tasks with head camera view
   - **Data Config**: `XarmDualPI0DataCfg`

2. **`XarmMobileDualPI0JaxTaskConfig`** (`xarm_mobile_dual_pi0jax`)
   - **Robot**: Mobile dual Xarm setup with mobile base
   - **External Sensors**: 
   - **Use Case**: Mobile manipulation tasks with dual arms
   - **Data Config**: `XarmMobileDualPI0JaxDataCfg`

### 3.2 Robot Configurations

The robot configurations define the physical setup, sensors, and action spaces:

#### 3.2.1 XarmDualConfig
Used by: `XarmDualPI0JaxTaskConfig`

**Observation Features:**
- **Wrist Cameras**: `obs_image_left_wrist`, `obs_image_right_wrist` (480×640×3)
- **Joint States**: `obs_state_joint_left`, `obs_state_joint_right` (7 DOF each)
- **Pose States**: `obs_state_pose_left`, `obs_state_pose_right` (6D Euler)
- **Gripper States**: `obs_state_gripper_left`, `obs_state_gripper_right` (1DOF)

**Action Space:**
- **Left Arm**: 7D pose + gripper control
- **Right Arm**: 7D pose + gripper control
- **Control Type**: Relative pose control with Euler representation

#### 3.2.2 XarmMobileDualConfig  
Used by: `XarmMobileDualPI0JaxTaskConfig`

**Observation Features:**
- **Wrist Cameras**: `obs_image_left_wrist`, `obs_image_right_wrist` (480×640×3)
- **Eye Camera**: `obs_image_right_eye` (480×640×3)
- **Chest Camera**: `obs_image_chest` (480×640×3)
- **Joint States**: `obs_state_joint_left`, `obs_state_joint_right` (7 DOF each)
- **Pose States**: `obs_state_pose_left`, `obs_state_pose_right` (6D Euler)
- **Gripper States**: `obs_state_gripper_left`, `obs_state_gripper_right` (1D)

**Action Space:**
- **Left Arm**: 7D pose + gripper control
- **Right Arm**: 7D pose + gripper control
- **Control Type**: Relative pose control with Euler representation

### 3.3 Data Transform Configurations

Data transform configurations define how raw sensor data is processed for the Pi0 model. Each configuration consists of four main processing stages:

got to `robot_learning/robot/xarm/xarm_data_configs.py` to see the detail of data transform configurations.

#### 3.3.1 XarmDualPI0DataCfg
Used by: `XarmDualPI0JaxTaskConfig`

**1. Sensor Preprocessor:**
```python
# Converts rotation representations from raw sensor data
- Pose conversion: EULER → ROTATION_6D (ZYX sequence, RPY format)
- Action conversion: EULER → ROTATION_6D (ZYX sequence, RPY format)
```

**2. Dataset Postprocessor:**
```python
# Image processing and Pi0-specific data preparation
- Image random crop: (224, 224) with 90% crop ratio
- AddFieldsTransform: Adds Pi0-required fields:
  - image_mask: Boolean masks for each image stream
  - tokenized_prompt: Empty prompt tokens (48 tokens, int32)
  - tokenized_prompt_mask: Prompt attention mask (48 tokens, bool)
```

**3. Model Preprocessor:**
For state, pi0 model only support 32 dimensions. So I only use end-effector pose and gripper position and will pad the state to 32 dimensions in training.
```python
# Repack data into Pi0 model format
"image": {
    "left_wrist_0_rgb": obs_image_left_wrist,
    "right_wrist_0_rgb": obs_image_right_wrist,
    "base_0_rgb": obs_image_right_eye
},
"image_mask": image_mask,
"state": [left_pose, left_gripper, right_pose, right_gripper],
"tokenized_prompt": tokenized_prompt,
"tokenized_prompt_mask": tokenized_prompt_mask,
"actions": [action_left, action_right]
```

**4. Output Processor:**
```python
# Split composite actions back to individual arms
action_left: dimensions 0:10
action_right: dimensions 10:20
```

#### 3.3.2 XarmMobileDualPI0JaxDataCfg
Used by: `XarmMobileDualPI0JaxTaskConfig`

**1. Sensor Preprocessor:**
```python
# Same as XarmDualPI0DataCfg
- Pose conversion: EULER → ROTATION_6D
- Action conversion: EULER → ROTATION_6D
```

**2. Dataset Postprocessor:**
```python
# Extended image processing for mobile setup
- Image random crop: (224, 224) with 90% crop ratio for:
  - Left/right wrist cameras
  - Right eye camera  
  - Chest camera
- AddFieldsTransform: Adds Pi0-required fields:
  - image_mask: Includes chest_0_rgb in addition to base cameras
  - tokenized_prompt: Empty prompt tokens (48 tokens)
  - tokenized_prompt_mask: Prompt attention mask (48 tokens)
```

**3. Model Preprocessor:**
```python
# Extended image mapping for mobile setup
"image": {
    "base_0_rgb": obs_image_right_eye,
    "left_wrist_0_rgb": obs_image_left_wrist,
    "right_wrist_0_rgb": obs_image_right_wrist,
    "chest_0_rgb": obs_image_chest
},
"image_mask": image_mask,
"state": [left_pose, left_gripper, right_pose, right_gripper],
"tokenized_prompt": tokenized_prompt,
"tokenized_prompt_mask": tokenized_prompt_mask,
"actions": [action_left, action_right]
```

**4. Output Processor:**
```python
# Same action splitting as dual config
action_left: dimensions 0:10
action_right: dimensions 10:20
```

### 3.4 Key Pi0 JAX Data Requirements

The Pi0 JAX model has specific data format requirements that are handled by the data transform configurations:

1. **Image Mask**: Required boolean masks indicating which image streams are valid
2. **Tokenized Prompts**: Text prompts converted to token IDs (max 48 tokens)
3. **Prompt Masks**: Attention masks for variable-length prompts
4. **State Concatenation**: Robot states from both arms concatenated into single vector
5. **Action Concatenation**: Actions from both arms concatenated for training
6. **Image Standardization**: All images resized to 224×224 pixels

### 3.5 Usage in Training Commands

The task configurations are specified in training commands:

```bash
# Dual arm setup
python train_ema_jax.py --robot_setup.type=xarm_dual_pi0jax ...

# Mobile dual arm setup  
python train_ema_jax.py --robot_setup.type=xarm_mobile_dual_pi0jax ...
```

The task configuration automatically sets up:
- Robot hardware interface
- Sensor data collection
- Data preprocessing pipeline
- Model input/output format
- Action space definitions

---

## 4. Data Flow and Tensor Dimensions

Important tensor dimensions in the model:

1. **Observations:**
   - Images: `[batch, height, width, channels]` (224×224 RGB)
   - State: `[batch, state_dim]` (padded to 32 dimensions)
   - Tokenized prompt: `[batch, max_token_len]` (up to 48 tokens)

2. **Actions:**
   - Shape: `[batch, action_horizon, action_dim]` (50 timesteps, 32 dimensions)
   - First 20 dimensions typically used for robot control

3. **Embedding dimensions:**
   - Vision tokens: Determined by SigLIP model
   - Language embeddings: Determined by Gemma model width
   - Action embeddings: Projected to match model width

4. **Flow matching:**
   - Noise distribution: `[batch, action_horizon, action_dim]`
   - Time parameter: `[batch]` (from 1.0 to 0.0)
   - Vector field output: `[batch, action_horizon, action_dim]`

---

## 5. JAX-Specific Features

The implementation leverages JAX and Flax NNX features:
- JAX JIT compilation for optimized performance
- Flax NNX for module-based model definition
- Automatic differentiation for gradient computation
- FSDP (Fully Sharded Data Parallel) for distributed training
- EMA (Exponential Moving Average) of model parameters

---

## 6. Usage Example in deployment

```python
from policy_learning.policy.pi0_jax.pi0_base_policy import Pi0JaxPolicy
from policy_learning.policy.pi0_jax.pi0_jax_config import Pi0JaxConfig
import jax

# Initialize JAX
checkpoint_dir = pathlib.Path(ckpt_path)
policy = Pi0JaxPolicy(model=None, config=_pi0_jax_config.Pi0JaxConfig())
model_instance = policy.load(
   _model.restore_params(checkpoint_dir / "params", dtype=jnp.bfloat16)
)
norm_stats = _checkpoints.load_norm_stats(checkpoint_dir / "assets", "assets")

task_cfg = XarmMobileDualPI0JaxTaskConfig()

# Initialize policy
policy = Pi0JaxPolicy(
   model_instance,
   transforms=[
      transforms.Normalize(norm_stats, use_quantiles=False),
      transforms.InjectDefaultPrompt(default_prompt),
      transforms.ResizeImages(224, 224),
      transforms.TokenizePrompt(
            tokenizer.PaligemmaTokenizer(48),
      ),
   ],
   output_transforms=[
      transforms.Unnormalize(norm_stats, use_quantiles=False),
   ],
   config=_pi0_jax_config.Pi0JaxConfig(),
   task=task_cfg,  # Pass the instantiated task config object
)
```

---

For more details, refer to the training script (`train_ema_jax.py`) and the example configurations. 