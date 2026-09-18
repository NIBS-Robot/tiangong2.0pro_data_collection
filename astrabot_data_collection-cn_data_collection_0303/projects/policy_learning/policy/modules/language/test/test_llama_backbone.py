'''
Author: Si-Yuan Huang
Date: 2025-04-20
LastEditors: Si-Yuan Huang
LastEditTime: 2025-04-20
FilePath: /code/projects/robot_learning/robot_learning/policy/modules/language/test/test_llama_backbone.py
Description: Test of the LLAMA large language model.
'''

from policy_learning.policy.modules.language import LlamaEncoderConfig
from transformers import LlamaModel, AutoTokenizer
import torch


def test_llama_backbone():
    config = LlamaEncoderConfig(
        model_name="meta-llama/Llama-3.2-1B",
        output_projection_dim=768,
        model_dtype="bfloat16",
        tokenizer_max_length=128,
        tune_llm=False,
    )
    model = config.build()
    model.to("cuda:3")
    
    # Count the number of parameters in the model
    total_params = sum(p.numel() for p in model.parameters())
    print(f"Total number of parameters: {total_params}")
    # Count the trainable parameters
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"Total number of trainable parameters: {trainable_params}")

    # Test input and output
    batch = {
        "task": [
            "Pour the beans into the red cap and place the cap on the cup holder.",
            "Pick up the blue block.",  # Shorter sequence
            "Move the robot arm to the left and grasp the green object carefully."  # Longer sequence
        ]
    }
    output_embs, attention_mask = model(batch)
    print("Output embeddings shape:", output_embs.shape)
    print("Attention mask shape:", attention_mask.shape)


def test_automodel_loading(model_name: str):
    max_length = 128
    tokenizer = AutoTokenizer.from_pretrained(
        model_name,
        model_max_length=128)
    
    # Set up padding token for LLAMA tokenizer
    tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "right"  # This is important for LLAMA
    
    model = LlamaModel.from_pretrained(model_name)
    model.to("cuda:3")
    print("model.device:", model.device)
    print("model.dtype:", model.dtype)
    model.eval()
    
    # Multiple prompts with different lengths
    prompts = [
        "Pour the beans into the red cap and place the cap on the cup holder.",
        "Pick up the blue block.",  # Shorter sequence
        "Move the robot arm to the left and grasp the green object carefully."  # Longer sequence
    ]
    
    inputs = tokenizer(
        prompts,
        max_length=max_length,
        padding="longest",
        truncation=True,
        return_attention_mask=True,
        add_special_tokens=True,
        return_tensors="pt",
    )
    input_ids = inputs["input_ids"].to("cuda:3")
    attention_mask = inputs["attention_mask"].to("cuda:3")
    print("Input IDs shape:", input_ids.shape)
    print("Attention mask shape:", attention_mask.shape)
    print("\nInput IDs:")
    print(input_ids)
    print("\nAttention mask:")
    attention_mask = attention_mask.to(dtype=torch.bool)
    print(attention_mask)
    
    # Put model in evaluation mode and disable gradient computation
    model.eval()
    with torch.no_grad():
        # Forward pass through the model
        outputs = model(input_ids, attention_mask=attention_mask)
        # Get last hidden state
        last_hidden_state = outputs.last_hidden_state
    
    print(f"\nEmbedding shape: {last_hidden_state.shape}")  # [batch_size, sequence_length, hidden_size]
    return last_hidden_state


if __name__ == "__main__":
    test_llama_backbone()
    # test_automodel_loading("meta-llama/Llama-3.2-1B") 