from transformers import (
    PaliGemmaProcessor,
    PaliGemmaForConditionalGeneration,
)
from transformers.image_utils import load_image
import torch
from policy_learning.policy.modules.vlm.paligemma.paligemma_backbone import PaliGemmaBackboneConfig
from robot_common.utils.utils_fn import init_logging


def test_hf_paligemma():
    model_id = "google/paligemma2-3b-pt-224"

    # Load multiple images
    cat_url = "https://huggingface.co/datasets/huggingface/documentation-images/resolve/main/transformers/tasks/cat.jpg"
    car_url = "https://huggingface.co/datasets/huggingface/documentation-images/resolve/main/transformers/tasks/car.jpg"
    images = [[load_image(cat_url), load_image(cat_url)], [load_image(car_url), load_image(car_url)]]

    # print(image.shape)
    # print(image.dtype)

    model = PaliGemmaForConditionalGeneration.from_pretrained(model_id, torch_dtype=torch.bfloat16, device_map="cuda:7").eval()
    processor = PaliGemmaProcessor.from_pretrained(model_id)

    # Create a batch of prompts
    prompts = [
        "<image><image>Please put the red bowl on the left.",
        "<image><image>Unstack the bowl and put the red bowl on the right.",
    ]

    # Process the batch
    model_inputs = processor(
        text=prompts,
        images=images,
        padding=True,
        padding_side="right",
        return_tensors="pt"
    ).to(torch.bfloat16).to(model.device)

    print(model_inputs["pixel_values"].shape)
    cat_images = model_inputs["pixel_values"][0:2]
    assert torch.allclose(cat_images[0], cat_images[1]), "cat images should be the same"
    car_images = model_inputs["pixel_values"][2:4]
    assert torch.allclose(car_images[0], car_images[1]), "car images should be the same"

    for k, v in model_inputs.items():
        print(k, v.shape)
    # print(model_inputs["attention_mask"])
    # print(model_inputs["pixel_values"].shape, model_inputs["pixel_values"].dtype, model_inputs["pixel_values"].min(), model_inputs["pixel_values"].max())

    # print(model_inputs["pixel_values"][0:2], model_inputs["pixel_values"][2:4])

    # input_len = model_inputs["input_ids"].shape[-1]

    with torch.inference_mode():
        generation = model.forward(
            input_ids=model_inputs["input_ids"],
            attention_mask=model_inputs["attention_mask"],
            pixel_values=model_inputs["pixel_values"],
            output_hidden_states=True
        )
        # print(len(generation.hidden_states))
        # print(generation.hidden_states[-1].shape)  # [2, ]
        last_hidden_state = generation.hidden_states[-1]
        print(last_hidden_state.shape)
        # # Process each item in the batch
        # for i in range(len(images)):
        #     item_generation = generation[i][input_len:]
        #     decoded = processor.decode(item_generation, skip_special_tokens=True)
        #     print(f"\nImage {i+1} description:")
        #     print(decoded)
        # # Pass thru the model and get then last hidden state
        # last_hidden_state = model.language_model.model.layers[-1].output_query_layer(model_inputs)
        # print(last_hidden_state.shape)
    return last_hidden_state


def test_hf_paligemma_backbone():
    device = "cuda:6"
    model_id = "google/paligemma2-3b-pt-224"
    model = PaliGemmaBackboneConfig(
        model_type=model_id,
        model_dtype=torch.bfloat16,
        output_projection_dim=1536,
    ).build()

    model.to(device)
    images = [torch.ones(2, 3, 224, 224, dtype=torch.float32, device=device) * i * 10 for i in range(4)]

    # Create a batch of prompts
    prompts = [
        "Please put the red bowl on the left.",
        "Unstack the bowl and put the red bowl on the right.",
    ]
    
    nbatch = {
        "pixel_values": images,
        "lang_list": prompts,
    }


    # with torch.autocast(device_type=device, dtype=torch.bfloat16):
    outputs, attention_mask = model(nbatch)
    print(outputs.shape)
    print(attention_mask)

if __name__ == "__main__":
    # self = torch.zeros(2, 5, 3)  # [B, num_all_tokens, dim]
    # mask = self.clone()
    # mask[:,:4, :] = 1
    # mask = mask.bool()
    # source = [torch.Tensor(
    #     [
    #         [1, 1, 1],
    #         [-1, -1, -1],
    #     ]   # (2, 1, 3)
    # ) * i for i in range(4)]
    # source = torch.stack(source, dim=1).flatten(start_dim=0, end_dim=1).contiguous()
    # print(source)
    # # print(self.shape, mask.shape, source.shape)
    # self = self.masked_scatter(mask, source)
    # print(self)
    init_logging()
    test_hf_paligemma_backbone()
