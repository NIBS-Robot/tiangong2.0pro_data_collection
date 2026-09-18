# Pi0 PyTorch Implementation (Refactored)

This document provides an overview of the **Pi0** policy implementation in PyTorch, as organized in the **refactored** repository structure.

---

## 0. Training

Example command for training pi0 policy from the checkpoint in `pi0_ckpt_full` with the `cof_800_new` dataset collected from `xarm_wsg` task setup for `160000` training steps, with batch size 16, 20 workers, and cache all the videos frames to the memory for faster dataloading. It will use the EMA model and the relative action for training.

```shell
CUDA_VISIBLE_DEVICES=7 python policy_learning_pipline/bos_learning/script/train_ema.py\
--steps 160000\
--ema.use_ema true\
--policy.path /scratch/hsy/code/policy_learning_pipline/data/pi0_ckpt_full\
--policy.use_relative_action true\
--dataloader.batch_size 16\
--dataloader.num_workers 20\
--dataset.video_backend cache_all\
--dataset.load_additional_info true\
--dataset.load_prompt_keys true\
--dataset.root "/scratch/hsy/code/policy_learning_pipline/data/xarm_wsg/cof_800_new"\
--robot_setup.type "xarm_wsg"\
--wandb.project "pi0_debug"\
--job_name "coffee"
```

Here is the brief explanation of some of the key training args:

- `--steps`: The number of training steps.
- `--ema.use_ema`: Whether to use ema model.
- Policy initialization: There are three ways to load the policy, each corresponding to a different way to initialize the policy.
  - `--policy.path [path_to_pretrained_model_folder]`: The path to the pretrained policy folder that contains the safetensor file and the config file. This will load the policy from the given path and start training from the beginning with the current config.
  - `--policy.type [policy_type]`: Train a new policy from scratch. The name of the policy should be registered in `policy/__init__.py` and `policy/factory.py`. E.g., `diffpo_unet`, `diffpo_dit`, `pi0`, `pi0_fast`, etc.
  - `--config_path [TRAIN_CONFIG_PATH]` + `--resume true`: This will load the policy from the given checkpoint with the traning states, and continue training.
- `--policy.use_relative_action`: Whether to use relative action.
- `--dataset.root`: The root directory of the dataset.
- `--dataset.video_backend`: The backend to use for the dataset. Use `cache_all` for faster loading when training with large batch sizes. For small batch sizes like 16, you may use `decord`.
- `--dataset.load_additional_info`: Whether to load the additional info from the dataset during dataloading, e.g. `action_is_pad`. If set to `False`, the dataloader will only return the observations and the actions.
- `--dataset.load_prompt_keys`: Whether to load the task description from the dataset. For VLA training, this should be set to `True`.
- `--dataloader.batch_size`: The batch size.
- `--dataloader.num_workers`: The number of workers for the dataloader.
- `--robot_setup.type`: Task config that defines the input / output metadata of the task, the data transforms, etc. Each dataset has a corresponding task config which should be registered in `task/__init__.py`.
- `--wandb.project`: The project name for wandb logging.
- `--job_name`: The name of the job for wandb logging.

Some other useful commands for training / debugging:
- `--debug true`: This is a useful command for debugging. It will load a small amount of episodes (~2), train / eval the policy, and save the model checkpoint to verify the data pipeline and the model architecture. This will also disable wandb logging to avoid creating too many useless logs.
- `--dataset.episodes [list_of_episode_ids / episode_id_slice]`: It will only load the episodes with the given ids and train / eval the policy. Can be either a list of episode ids like `[1, 2, 3]` or a slice of episode ids like `1:10` or `-100:-1` following the python slice notation.
- `--gradient_accumulation_every`: The number of gradient accumulation steps.

Other model-specific parameters are not recommended to be set in the args. Instead, they should be set in the model condig files.

## 1. Folder Structure & Roles

The code is organized under a folder named `pi0`:


```
pi0/
├─ config/
├─ model/
│ ├─ paligemma
│ │  ├─ gemma_action_expert_model.py
│ │  ├─ gemma_vlm_model.py
│ │  ├─ paligemma_model.py
│ │  └─ paligemma_with_expert.py
| ├─ transformer
│ │  └─ transformer.py
│ ├─ pi0_fast_model.py
│ ├─ pi0_flow_model.py
│ └─ pi0_flow_model_lora.py
├─ utils/
│ ├─ init.py
│ ├─ flex_attention.py
│ └─ pi0_utils.py
├─ pi0_config.py
├─ pi0_fast_policy.py
└─ pi0_flow_policy.py
```

Model: 

1. **`model/pi0_flow_model.py`**  
   - The **`PI0FlowMatching`** class, the central policy “flow matching” mechanism:
        - The core policy architecture or pipeline. (VLM + Action Expert + Flow Matching)
        - Inputs: image, language, and state inputs. (The inputs are preprocessed in `PI0Policy`)
        - Function `forward()` is for training.
        - Function `predict_action` for flow matching action sequence generation.

            π0: A Vision-Language-Action Flow Model for General Robot Control

               ┌──────────────────────────────┐
               │               actions        │
               │               ▲              │
               │              ┌┴─────┐        │
               │  kv cache    │Gemma │        │
               │  ┌──────────►│Expert│        │
               │  │           │      │        │
               │ ┌┴────────┐  │x 10  │        │
               │ │         │  └▲──▲──┘        │
               │ │PaliGemma│   │  │           │
               │ │         │   │  robot state │
               │ │         │   noise          │
               │ └▲──▲─────┘                  │
               │  │  │                        │
               │  │  image(s)                 │
               │  language tokens             │
               └──────────────────────────────┘

Utils:

1. **`utils/flex_attention.py`**  
   - If `attention_implementation` is set to `"flex"`, then `PaliGemmaWithExpertModel` calls into this method for the multi-head attention step.
   - Add your customerized Attention mechanismhere.

2. **`utils/pi0_utils.py`**  
   - Contains additional utility methods for Pi0, e.g.:
     - `create_sinusoidal_pos_embedding`, `sample_beta`, `make_att_2d_masks`.
     - Image resizing with padding, vector padding, plus gripper transformation utilities 

Wrapper (Called by higher-level scripts):

1. **`pi0_config.py`**  
   - Defines the **`PI0FlowConfig`** dataclass, a top-level configuration for the entire Pi0 policy.  

2. **`pi0_flow_policy.py`**  
    - `PI0Policy` is the final wrapper class. It calls the PI0FlowMatching model (`model/pi0_flow_model.py`).
    - Inference (`predict_action()`) and training (`forward()`).
    - Manages Data Preprocessing (`prepare_images`, `prepare_state`, `prepare_language`, `prepare_action`)
---

## 2. Some Inmportant Details for Understanding the Code

1. **`PI0FlowMatching`** (in `model/pi0_flow_model.py`):
   - Takes images, tokens, states, etc. and constructs prefix embeddings (`embed_prefix`) and suffix embeddings (`embed_suffix`).
   - Calls the unified **`PaliGemmaWithExpertModel`** (in `model/paligemma_with_expert.py`) to do a forward pass:
     1. If “prefix” mode, it sets `inputs_embeds=[prefix_embs, None]`.
     2. If “suffix” mode, it sets `inputs_embeds=[None, suffix_embs]`.  
   - Uses a **flow matching** loop to progressively denoise an action sequence (`predict_action`).  
   - `forward()` returns an MSE loss comparing the predicted “flow” vs. the ground-truth noise.
   - Work flow:
        1. Generate a noisy action sequence.
        2. Tokenize the img and language through `embed_prefix()`. 
        3. Call `PaliGemmaWithExpertModel.forward()` to get the output kv cache from the VLM (the first part of the PaliGemmaWithExpertModel). The output is the input for expert model, which is step 4.
        4. Denoise the sequence iteratively using `denoise_step()`. Inside `denoise_step()`, call `PaliGemmaWithExpertModel.forward()` in a different way to get the output from the expert model (the second part of the PaliGemmaWithExpertModel). Watch carefully how the inputs are passed to the model!
        5. Output a refined action sequence ready for execution.
    - Function `denoise_step()` used in `predict_actions()` is the single step of the flow matching process (denoising).
    - Function `embed_prefix()` for getting Images and Language tokens and masks, `embed_suffix()` for state and action tokens and masks. The rule for masks is: Tokens can attend to any tokens that have a mask group ID less than or equal to their own. For example, all prefix tokens (group 0) attend to those with group 0 (i.e., each other). The state token (group 1) can attend to group 0 and 1 (so it sees image/text and itself). An action token (group 2) can attend to groups 0, 1, 2 (so it sees image, text, state, and other actions). But this is not symmetric – e.g., a group 0 token cannot attend to group 1 or 2 tokens. The outcome is that during the forward pass, the transformer can attend from action tokens backward to state and vision/language tokens (allowing the actions to be informed by all context), but not vice versa. 

2. Important tensor dimensionos and work flow:

   1. `PI0FlowMatching`:
      - `sample_noise`: Generates Gaussian noise for flow matching. 
        - Input: shape = (B, N_steps, action_dim)
        - Output: noise.shape = (B, N_steps, action_dim)
      - `embed_prefix`: Embeds images and language tokens.
        - Input: 
          - images: list[torch.Tensor] [Size: (B, C, H, W), ...]
          - img_masks: list[torch.Tensor] [Size: (B,), ...] 
          - lang_tokens: torch.Tensor [Size: (B, L)]
          - lang_masks: torch.Tensor [Size: (B, L)]
        - Output: 
          - embs.shape = (B, num_img_embs + num_lang_embs, dim)
          - pad_masks.shape = (B, num_img_embs + num_lang_embs)
          - att_masks.shape = (B, num_img_embs + num_lang_embs) Full attention.
      - `embed_suffix`: Embeds state and action tokens.
        - Input: 
          - state: (B, state_dim)
          - action: (B, N_steps, action_dim)
          - state_masks: (B,)
        - Output: 
          - embs.shape = (B, N_steps + 1, proj_width)
          - pad_masks.shape = (B, N_steps + 1)
          - att_masks.shape = (B, N_steps + 1)
      - `compute_loss`: Computes flow-matching loss for training.
        - Input: 
          - images: (B, C, H, W) (Maybe should also be a list? Adjust the code later with Siyuan)
          - img_masks: (B,)
          - lang_tokens: (B, L)
          - lang_masks: (B, L)
          - state: (B, state_dim)
          - actions: (B, N_steps, action_dim)
          - noise: (B, N_steps, action_dim)
          - time: (B,)
        - Output: 
          - Loss tensor (B, N_steps, action_dim)
      - `predict_action`: Generates predicted actions by iteratively denoising.
        - Input:
          - images, img_masks, lang_tokens, lang_masks
          - state: (B, state_dim)
          - noise: (B, N_steps, action_dim)
        - Output:
          - Final x_t (predicted action), shape (B, N_steps, action_dim)
      - `denoise_step`: Performs a single denoising step.
        - Input:
          - state: (B, state_dim)
          - x_t: (B, N_steps, action_dim)
          - timestep: (B,)
        - Output:
          - v_t (B, N_steps, action_dim)



## Denoise Transformer Doc


### 1. Overview

This document explains the architecture and data flow in the denoising Transformer of the PI0 project, focusing on two files:

- `paligemma_with_expert.py`
- `transformer/transformer.py`

We break down the attention behavior, tensor shapes, KV cache usage, and the forward logic in both training and inference.

### 2. Modules in `paligemma_with_expert.py`

#### 🔹 `forward_vlm(...)`

- **Purpose**: Process prefix inputs (images + language tokens).
- **Inputs**: `inputs_embeds=[B, L_prefix, D]`, `attention_mask=[B, L_prefix, L_prefix]`
- **Behavior**:
  - Runs through VLM transformer.
  - Fills KV cache.
- **KV Cache**: Stores `k`, `v` per layer: `[B, L_prefix, H, D_head]`
- **Returns**: `[B, L_prefix, D], kv_cache`

#### 🔹 `forward_expert(...)`

- **Purpose**: Process suffix inputs (state + noisy actions).
- **Inputs**: `inputs_embeds=[B, L_suffix, D]`, KV cache from `forward_vlm`
- **Behavior**:
  - Uses existing VLM KV cache for cross-attention.
  - Only suffix tokens processed.
- **Returns**: `[B, L_suffix, D]`

#### 🔹 `forward_both(...)`

- **Purpose**: Training-time forward pass with full [prefix + suffix].
- **Steps**:
  1. `forward_vlm` on prefix.
  2. `forward_expert` on suffix using VLM’s KV cache.
  3. Controlled by attention\_mask slicing.
- **Inputs**: `inputs_embeds = [prefix_embs, suffix_embs]`, `attention_mask = [B, L_total, L_total]`, `position_ids = [B, L_total]`
- **Returns**: `[prefix_output, suffix_output], kv_cache`

---

### 📀 3. Tensor Shapes Summary

| Name             | Shape               | Description                 |
| ---------------- | ------------------- | --------------------------- |
| `prefix_embs`    | `[B, 560, D]`       | Image + language embeddings |
| `suffix_embs`    | `[B, 51, D]`        | State + action embeddings   |
| `attention_mask` | `[B, L, L]`         | Full QK attention mask      |
| `q, k, v`        | `[B, L, H, D_head]` | QKV projections             |
| `position_ids`   | `[B, L]`            | For rotary embeddings       |

---

### 🔄 4. Attention Matrix Explanation

#### 🧩 How Attention Works in This Model

In a standard transformer, attention is computed as:

```
Attention(Q, K, V) = softmax(QK^T / sqrt(d)) @ V
```

Where:

- Q comes from the current layer’s inputs.
- K/V can optionally include past (cached) values in autoregressive mode.

In this setup:

- `prefix` is composed of image + language tokens.
- `suffix` is state + noisy action tokens.

#### 📊 Attention Masks

#### 4.1 `forward_both`: Full [prefix + suffix] training attention

```
              ← keys (K) →
         ┌───────────────────────────────────────────────────┐
         │         prefix (560)    │      suffix (51)        │
─────────────┬───────────────────────────────────────────────┤
Q: prefix    │ ✅ full attention   │ ❌ no suffix            │
Q: suffix    │ ✅ attend prefix    │ ✅ quasi causall        │
─────────────┴───────────────────────────────────────────────┘
```

#### 4.2 `forward_vlm` (VLM encoder-only attention):

```
              ← keys (K) →
           ┌──────────────────────────┐
           │      prefix              │
─────────────┬────────────────────────┤
Q: prefix    │  ✅full attention      │
─────────────┴────────────────────────┘
```

#### 4.3 `forward_expert` (Expert decoder-only attention):

```
              ← keys (K) →
           ┌────────────────────────────────────────────┐
           │    prefix (KV cache)     │     suffix      │
─────────────┬──────────────────────────────────────────┤
Q: suffix    │ ✅ attend prefix     │ ✅ causal attend  │
─────────────┴──────────────────────────────────────────┘
```

---

### 5. KV Cache Behavior (Autoregressive Inference)

During inference:

- `forward_vlm` stores KV cache for prefix tokens (images + language).
- `forward_expert` reuses this cache.
- Suffix queries only generate new K/V at current step (denoising step-by-step).

This allows:

- Reuse of visual-language context.
- Efficient step-wise rollout (like diffusion sampling).

KV Cache format:

```
Layer-wise:
{
  0: {"key_states": [B, L_cache, H, D_head], "value_states": [B, L_cache, H, D_head]},
  ...
  N: {...}
}
```

Where `L_cache = prefix_len` if used in expert mode.

---

###  6. Transformer Forward Process (From `transformer.py`)

```
      ┌───────────────────────────────┐
      │         Input (B, L, D)       │
      └───────────────────────────────┘
                    ↓
      ┌───────────────────────────────┐
      │   run_transformer_forward()   │ <─── from transformer.py
      └───────────────────────────────┘
                    ↓
┌───────────────────────────────────────────────────────────────┐
│ Q = q_proj(x) │ K = k_proj(x) │ V = v_proj(x) │  [B, L, H, D] │
└───────────────────────────────────────────────────────────────┘
                    ↓
      ┌────────────────────────────────────────────┐
      │ apply_rope(Q), apply_rope(K) [B, L, H, D]  │  ← RoPE 
      └────────────────────────────────────────────┘
                    ↓
┌────────────────────────────────────────────────────────────────────────────┐
│ attention = softmax(Q @ K^T / √D_head) @ V  [B, H, L_q, L_kv]               │
│          uses 2D attention_mask [B, L_q, L_kv]                              │
└────────────────────────────────────────────────────────────────────────────┘
                    ↓
      ┌──────────────────────────────┐
      │ o_proj(attn_out) [B, L, D]   │
      └──────────────────────────────┘
                    ↓
      ┌──────────────────────────────┐
      │ Residual Add + LayerNorm     │
      └──────────────────────────────┘
                    ↓
      ┌──────────────────────────────┐       |
      │ MLP → Residual Add           │       |
      │                              │-------|layer wise iteration
      └──────────────────────────────┘
                    ↓
      ┌──────────────────────────────┐
      │Final Norm → Output [B, L, D] │
      └──────────────────────────────┘
```

---
