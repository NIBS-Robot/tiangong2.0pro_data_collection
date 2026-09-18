'''
Author: Si-Yuan siyuan.huang@quantgroup.com
Date: 2025-01-30 23:59:39
LastEditors: Si-Yuan Huang
LastEditTime: 2025-05-21 17:03:42
FilePath: /code/projects/robot_learning/robot_learning/dataset/script/calculate_total_length.py
Description: 
'''
import json

# Path to the JSONL file
jsonl_file = "/scratch/hsy/code/projects/robot_learning/data/pasta_subset/meta/episodes.jsonl"

total_length = 0
num_episodes = 0

# Read and process the JSONL file
with open(jsonl_file, 'r') as f:
    for line in f:
        data = json.loads(line)
        total_length += data['length']
        num_episodes += 1

print(f"Total number of episodes: {num_episodes}")
print(f"Total length: {total_length}")
print(f"Average length per episode: {total_length / num_episodes:.2f}") 