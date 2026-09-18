from robot_common.dataset.dataset_utils.utils import load_jsonlines


meta_file = "/home/zhexin/Data/packing_pink/meta/episodes.jsonl"


episodes = load_jsonlines(meta_file)


count = 0
for episode in episodes:
    count += episode["length"]

print(count)

