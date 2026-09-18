# """
# Author: Si-Yuan Huang
# Date: 2025-04-21 04:18:16
# LastEditors: Si-Yuan Huang
# LastEditTime: 2025-04-21 04:20:43
# FilePath: /code/projects/robot_learning/robot_learning/policy/vla_encdec/gemma_config.py
# Description:

# """

# from policy_learning.policy.vla_encdec.vla_encdec_configs import PaliGemmaDiTConfig, PaliGemmaBackboneConfig


# PaliGemmaDiTConfig(
#     chunk_size=32,
#     n_action_steps=32,
#     n_obs_steps=1,
#     freq=15,
#     use_relative_action=True,
#     normalization_mapping={
#         "visual": "min_max",
#         "state": "min_max",
#         "action_pose_gripper": "q99",
#     },
#     device="cuda",
#     use_amp=False,
#     input_features={},
#     output_features={},
#     encoders={
#         "visual_language": PaliGemmaBackboneConfig(
#             model_type="PaliGemma2B",
#             tune_vision_encoder=True,
#             tune_llm=False,
#             attention_implementation="eager",
#             output_projection_dim=1536,
#             dropout=0.0,
#             language_tokenizer="google/paligemma-3b-pt-224",
#             tokenizer_max_length=48,
#             paligemma_config={
#                 "transformers_version": "4.48.1",
#                 "_vocab_size": 257152,
#                 "bos_token_id": 2,
#                 "eos_token_id": 1,
#                 "hidden_size": 2048,
#                 "image_token_index": 257152,
#                 "model_type": "paligemma",
#                 "pad_token_id": 0,
#                 "projection_dim": 2048,
#                 "text_config": {
#                     "hidden_activation": "gelu_pytorch_tanh",
#                     "hidden_size": 2048,
#                     "intermediate_size": 16384,
#                     "model_type": "gemma",
#                     "num_attention_heads": 8,
#                     "num_hidden_layers": 18,
#                     "num_image_tokens": 256,
#                     "num_key_value_heads": 1,
#                     "torch_dtype": "float32",
#                     "vocab_size": 257152,
#                 },
#                 "vision_config": {
#                     "hidden_size": 1152,
#                     "intermediate_size": 4304,
#                     "model_type": "siglip_vision_model",
#                     "num_attention_heads": 16,
#                     "num_hidden_layers": 27,
#                     "num_image_tokens": 256,
#                     "patch_size": 14,
#                     "projection_dim": 2048,
#                     "projector_hidden_act": "gelu_fast",
#                     "torch_dtype": "float32",
#                     "vision_use_head": False,
#                 },
#             },
#         )
#     },
#     action_head=StateActionDiTConfig(
#         noise_scheduler=FlowMatchingBetaDistSchedulerConfig(
#             num_inference_steps=10,
#             alpha=1.5,
#             beta=1.0,
#             s=0.999,
#             input_perturb=0.0,
#             sampling_path="euler",
#             clip_sample=False,
#             clip_sample_range=None,
#             path_reversed=False,
#         ),
#         dit=ActionDiTConfig(
#             num_attention_heads=32,
#             attention_head_dim=48,
#             output_dim=1024,
#             num_layers=16,
#             dropout=0.2,
#             attention_bias=True,
#             activation_fn="gelu-approximate",
#             num_embeds_ada_norm=1000,
#             upcast_attention=False,
#             norm_type="ada_norm",
#             norm_elementwise_affine=False,
#             norm_eps=1e-05,
#             max_num_positional_embeddings=512,
#             final_dropout=True,
#             positional_embeddings=None,
#             interleave_self_attention=True,
#         ),
#         input_hidden_size=1536,
#         state_action_hidden_size=1024,
#         num_timestep_buckets=1000,
#         max_state_dim=34,
#         max_action_dim=20,
#         max_chunk_size=50,
#     ),
#     optimizer_lr=0.0001,
#     optimizer_betas=(0.9, 0.95),
#     optimizer_eps=1e-08,
#     optimizer_weight_decay=1e-10,
#     optimizer_vlm_lr=1e-05,
#     optimizer_vlm_weight_decay=1e-06,
#     scheduler_name="cosine",
#     scheduler_warmup_steps=1000,
# )
