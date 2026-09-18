import safetensors.torch


# Load a .safetensor file and print the model structure:

model_path = "/scratch/hsy/rndcode/outputs/train/2025-07-29/06-22-55_debug/checkpoints/029999/pretrained_model_ema/model.safetensors"
model = safetensors.torch.load_file(model_path)

key_to_fill_list = []

for key in list(model.keys()):
    if key.startswith("normalizer"):
        # We do not need the normalizer component.
        # This will be reinited in the training script.
        model.pop(key)
        continue
    key_to_fill_list.append(key)

lerobot_path = "/scratch/hsy/rndcode/data/models/pretrained_model/model.safetensors"

# Load the model
lerobot_model = safetensors.torch.load_file(lerobot_path)

# Print key and value of the model
for fill_key in key_to_fill_list:
    # Examine the key and value of the model
    if fill_key not in lerobot_model.keys():
        print(f"Key {fill_key} not found in lerobot_model")
        continue
    if lerobot_model[fill_key].shape != model[fill_key].shape:
        print(f"Shape mismatch for key {fill_key}: {lerobot_model[fill_key].shape} != {model[fill_key].shape}")
        continue
    value = lerobot_model.pop(fill_key)
    model[fill_key] = value


# Save the model
safetensors.torch.save_file(model, "/scratch/hsy/rndcode/data/pretrained_models/smolvla/model.safetensors")
print("Done!")
print("Parameters left in lerobot_model: ", lerobot_model.keys())