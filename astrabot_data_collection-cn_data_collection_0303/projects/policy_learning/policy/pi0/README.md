# Pi0 PyTorch Implementation (Refactored)

This document provides an overview of the **Pi0** policy implementation in PyTorch, as organized in the **refactored** repository structure.

---

## 1. Folder Structure & Roles

The code is organized under a folder named `pi0`:


```
pi0/
├─ config/
├─ model/
│ ├─ paligemma
│ │  ├─ gemma_expert_model.py
│ │  ├─ paligemma_model.py
│ │  └─ paligemma_with_expert.py
│ ├─ pi0_fast_model.py
│ └─ pi0_flow_model.py
├─ utils/
│ ├─ init.py
│ ├─ flex_attention.py
│ └─ pi0_utils.py
├─ pi0_config.py
├─ pi0_fast_policy.py
└─ pi0_flow_policy.py
```

Model: 

1. **`model/paligemma/paligemma_model.py`**  
   - Contains `PaliGemmaModel`, a small wrapper around `PaliGemmaForConditionalGeneration`.  
   - Exposes convenience methods like `get_image_features(image)` and direct access to `.vision_tower` or `.language_model`.
   - Add your customerized **VLM** here.

2. **`model/paligemma/gemma_expert_model.py`**  
   - Contains `GemmaExpertModel`, a small wrapper around `GemmaForCausalLM`.  
   - Add your customerized Action Expert here.

3. **`model/paligemma/paligemma_with_expert.py`**  
   - Implements the top-level `PaliGemmaWithExpertModel` class, which unifies:
     - A *Vision-Language Model* (`PaliGemmaForConditionalGeneration`).
     - An *Expert LLM model* (`GemmaForCausalLM`). 

4. **`model/pi0_flow_model.py`**  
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

   2. `PaliGemmaWithExpertModel`:
        1. Define two models: VLM and Action Expert.
        2. Iterate Over Transformer Layers.
          - For each layer (`layer_idx` in `num_layers`):
              - Normalize inputs_embeds.
              - Compute query, key, and value projections for either prefix or suffix or both. So query_states, key_states, value_states are either [B, L*2, H, D] or [B, L, H, D]
              - Apply Rotary Positional Encoding (`apply_rope()`).
              
              - Handle Key-Value Cache (past_key_values):
              - First call (prefix processing) → Store keys & values.
              - Second call (action processing) → Retrieve & extend cache.
              
              - Compute self-attention mechanism to get attention output.
              
              - For each expert (`i` in `inputs_embeds`):
                  - Apply projection (`o_proj`) on attention output.
                  - Add residual connection (`out_emb += hidden_states`).
                  - Apply LayerNorm & MLP.
                  - Add second residual connection.
              - The output is the input for the next layer.
        3. Final Normalization.
        4. Return processed `outputs_embeds` and updated `past_key_values`.


