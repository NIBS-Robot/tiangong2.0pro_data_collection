# Policy Learning

Generate by Cursor on Aug 1 2025.

A comprehensive framework for training and evaluating robot policy models using various state-of-the-art architectures including diffusion models, vision-language models, and flow matching approaches.

## Overview

The Policy Learning framework provides a unified infrastructure for training robot policies using multiple advanced architectures. It supports both single-policy and multi-policy training with extensive dataset handling, distributed training capabilities, and evaluation tools.

## Supported Policy Types

### 1. Diffusion Policies (DiffPo)

**DiffPoDiT**: Diffusion Policy with ActionDiT as the diffusion backbone
- Uses Vision Transformer (ViT) for observation encoding
- ActionDiT for action generation
- Supports both visual and state inputs
- Configurable noise scheduling and training parameters

**DiffPoDiT with Language**: Enhanced version with language model integration
- Integrates Llama language model for natural language understanding
- Supports language-conditioned policy learning
- Interleaved vision-language processing

**DiffPoDiT with Mask**: Target-aware diffusion policy
- Enhanced with target mask support for precise manipulation
- Multiple mask integration methods (cross-attention, enhanced visual, etc.)
- Soft mask processing with Gaussian smoothing

### 2. Pi0 (Policy Iteration Zero)

**Pi0 Flow**: Vision-Language-Action Flow Model
- Combines PaliGemma VLM with Gemma action expert
- Flow matching for action sequence generation
- Supports multiple camera inputs and robot states
- Real-time inference capabilities

**Pi0 JAX**: JAX implementation for accelerated training
- Optimized for large-scale training
- Support for TPU/GPU acceleration
- Compatible with JAX ecosystem

### 3. SmolVLA

**SmolVLA**: Small Vision-Language-Action model
- Lightweight VLA architecture for efficient training
- Modular design with customizable components
- Support for expert model integration

### 4. Transporter Network

**Transporter Net**: Spatial reasoning for manipulation
- Specialized for pick-and-place tasks
- Spatial attention mechanisms
- Point cloud processing capabilities

## Project Structure

```
policy_learning/
├── README.md                 # This file
├── __init__.py              # Package initialization
├── policy/                  # Policy implementations
│   ├── __init__.py          # Policy registry and imports
│   ├── factory.py           # Policy factory functions
│   ├── base_policy.py       # Base policy class
│   ├── common/              # Common policy components
│   ├── diffpo/              # Diffusion policy implementations
│   │   ├── diffpo_config.py
│   │   ├── dit_policy_config.py
│   │   ├── vit_dit_policy.py
│   │   ├── vit_lang_dit_policy.py
│   │   ├── vit_mask_dit_policy.py
│   │   └── diffpo_unet_policy.py
│   ├── pi0/                 # Pi0 policy implementations
│   │   ├── pi0_config.py
│   │   ├── pi0_flow_policy.py
│   │   ├── pi0_fast_policy.py
│   │   ├── model/           # Pi0 model components
│   │   └── utils/           # Pi0 utilities
│   ├── pi0_jax/             # JAX implementation of Pi0
│   ├── smolvla/             # SmolVLA implementation
│   ├── transporter_net/     # Transporter network
│   ├── vla_encdec/          # VLA encoder-decoder
│   ├── gr00t/               # GR00T policy
│   ├── gemma_dit/           # Gemma DiT policy
│   └── modules/             # Shared policy modules
├── training/                # Training framework
│   ├── train_configs.py     # Training configuration classes
│   ├── common/              # Common training utilities
│   ├── optim/               # Optimizers and schedulers
│   ├── collate/             # Data collation functions
│   └── sampler/             # Data sampling strategies
├── dataset/                 # Dataset handling
│   ├── factory.py           # Dataset factory
│   ├── lerobot_dataset_training.py
│   ├── lerobot_sim_dataset_manager.py
│   ├── transporter_net_dataset.py
│   ├── umi_dataset.py
│   └── robomimic_replay_image_dataset.py
├── vlm/                     # Vision-Language Model tools
│   ├── interface/           # VLM interfaces
│   ├── perception/          # Perception modules
│   ├── benchmark/           # Benchmarking tools
│   ├── examples/            # Usage examples
│   └── vlm_apps/            # VLM applications
├── script/                  # Training and evaluation scripts
│   ├── train.py             # Basic training script
│   ├── train_accelerate.py  # Accelerate-based training
│   ├── train_ema.py         # EMA training
│   ├── train_jax_sim.py     # JAX simulation training
│   ├── eval.py              # Evaluation script
│   └── README_TRAIN.md      # Training documentation
└── config/                  # Configuration files
```

## Quick Start

### Training a Diffusion Policy

```python
from policy_learning.script.train import main
from policy_learning.policy.diffpo.dit_policy_config import DiffPoDiTConfig

# Configure the policy
config = DiffPoDiTConfig(
    chunk_size=32,
    n_obs_steps=2,
    n_action_steps=16,
    freq=15.0,
    use_relative_action=True
)

# Start training
main(config)
```

### Training Pi0 Policy

```python
from policy_learning.policy.pi0.pi0_config import PI0FlowConfig

# Configure Pi0
config = PI0FlowConfig(
    chunk_size=32,
    n_obs_steps=2,
    n_action_steps=16,
    freq=15.0
)

# Train with accelerate
from policy_learning.script.train_accelerate import main
main(config)
```

### Using Pre-trained Policies

```python
from policy_learning.policy.factory import make_policy
from policy_learning.policy.common.policy_configs import PreTrainedConfig

# Load pre-trained policy
config = PreTrainedConfig.from_pretrained("/path/to/checkpoint")
policy = make_policy(config, device="cuda")

# Run inference
action = policy.predict_action(observation_batch)
```

## Training Framework

### Configuration System

The framework uses a comprehensive configuration system based on dataclasses:

- **TrainPipelineConfig**: Main training configuration
- **Policy-specific configs**: Each policy type has its own configuration class
- **Dataset configs**: Dataset-specific configurations
- **Optimizer/Scheduler configs**: Training optimization settings

### Distributed Training

Support for multiple training paradigms:

- **Accelerate**: Hugging Face Accelerate for distributed training
- **DeepSpeed**: Microsoft DeepSpeed integration
- **JAX**: JAX-based training for TPU/GPU acceleration
- **EMA**: Exponential Moving Average training

### Training Scripts

- `train.py`: Basic training script
- `train_accelerate.py`: Distributed training with Accelerate
- `train_ema.py`: EMA-based training
- `train_jax_sim.py`: JAX simulation training
- `train_lora.py`: LoRA fine-tuning

## Dataset Support

### LeRobot Dataset

- **lerobot_dataset_training.py**: Training dataset manager
- **lerobot_sim_dataset_manager.py**: Simulation dataset manager
- Support for various robot platforms and tasks

### UMI Dataset

- **umi_dataset.py**: UMI robot dataset integration
- Support for UMI-specific data formats and preprocessing

### Transporter Network Dataset

- **transporter_net_dataset.py**: Specialized dataset for spatial reasoning tasks
- Point cloud and spatial attention data handling

### Robomimic Dataset

- **robomimic_replay_image_dataset.py**: Robomimic replay buffer integration
- Support for image-based demonstration data

## Policy Architectures

### Diffusion Policies

**Key Features:**
- Multiple diffusion backbones (DiT, UNet)
- Configurable noise scheduling
- Support for visual and state inputs
- Language conditioning capabilities
- Target mask integration

**Configuration Options:**
- Observation encoding (ViT, ResNet)
- Action head architecture
- Noise scheduler parameters
- Training optimization settings

### Pi0 Policies

**Key Features:**
- Vision-Language-Action integration
- Flow matching for action generation
- Multiple expert model support
- Real-time inference optimization

**Components:**
- PaliGemma VLM for visual understanding
- Gemma expert for action generation
- Flow matching mechanism
- Flexible attention implementations

### SmolVLA

**Key Features:**
- Lightweight VLA architecture
- Modular design
- Efficient training and inference
- Expert model integration

## Evaluation and Testing

### Evaluation Scripts

- `eval.py`: Basic policy evaluation
- `eval_policy_plot_trajectory.py`: Trajectory visualization

### Testing Framework

Comprehensive test suites for:
- Policy loading and inference
- Training pipeline validation
- Dataset processing
- Configuration validation

## Performance Optimization

### Training Optimizations

- **Gradient Accumulation**: Support for large effective batch sizes
- **Mixed Precision**: Automatic mixed precision training
- **Model Compilation**: Torch.compile integration
- **Memory Optimization**: Efficient memory management

### Inference Optimizations

- **Model Compilation**: Optimized inference with torch.compile
- **Batch Processing**: Efficient batch inference
- **GPU Memory Management**: Automatic memory optimization

## Configuration Examples

### DiffPoDiT Configuration

```python
from policy_learning.policy.diffpo.dit_policy_config import DiffPoDiTConfig

config = DiffPoDiTConfig(
    chunk_size=32,
    n_obs_steps=2,
    n_action_steps=16,
    freq=15.0,
    use_relative_action=True,
    input_embedding_dim=768,
    hidden_size=1024,
    optimizer_lr=3.0e-4,
    scheduler_warmup_steps=500
)
```

### Pi0 Configuration

```python
from policy_learning.policy.pi0.pi0_config import PI0FlowConfig

config = PI0FlowConfig(
    chunk_size=32,
    n_obs_steps=2,
    n_action_steps=16,
    freq=15.0,
    use_relative_action=True,
    optimizer_lr=1.0e-4
)
```

## Advanced Features

### Long Horizon Training

Support for long-horizon task learning:
- Configurable chunk sizes
- Temporal consistency modeling
- Multi-step action prediction

### Language Conditioning

Natural language instruction following:
- Language model integration
- Multi-modal understanding
- Instruction-following capabilities

### Target Mask Support

Precise manipulation with target masks:
- Multiple mask integration methods
- Soft mask processing
- Hierarchical attention mechanisms

## Contributing

1. Follow the existing code structure and naming conventions
2. Add appropriate tests for new policies
3. Update configuration classes for new features
4. Document new policies and features

## License

[Add your license information here]

## Authors

- Si-Yuan Huang (siyuan.huang@quantgroup.com)

## Acknowledgments

This framework builds upon various open-source projects including:
- Hugging Face Transformers
- PyTorch
- JAX
- LeRobot
- Robomimic