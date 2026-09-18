'''
Author: Zhexin Shen
Date: 2025-03-07 13:00:00
LastEditors: zhexin.shen jefferyshen1015@gmail.com
LastEditTime: 2025-03-19 17:51:47
FilePath: /code/policy_learning_pipline/robot_learning/deployment/node/deployment_recorder/deployment_recorder_node.py
Description: Simple deployment recorder that saves observation dictionaries and episode statuses
'''
from robot_common.dataset.dataset_utils.image_writer import safe_stop_image_writer
import numpy as np
import dora
import time 
import os
import yaml
import os.path  # Make sure this import is present
import matplotlib.pyplot as plt
import json

@safe_stop_image_writer
def plot_rate(episode_status_dict: dict, dataset_config: dict, episode_saved: int, ckpt_filename: str, robot_type: str, root_path: str):
    """Create a histogram showing deployment success/fail/recover rates."""
    # Calculate rates for each status
    task = dataset_config["task"]
    success_rate = episode_status_dict.get('success', 0) / episode_saved if episode_saved > 0 else 0
    fail_rate = episode_status_dict.get('fail', 0) / episode_saved if episode_saved > 0 else 0
    recover_rate = episode_status_dict.get('recovered', 0) / episode_saved if episode_saved > 0 else 0

    # Create figure and axis
    fig, ax = plt.subplots(figsize=(10, 6))

    # Set up bar positions
    x = np.arange(1)
    width = 0.25

    # Create bars
    bars = [
        ax.bar(x - width, [success_rate], width, label='Success', color='green'),
        ax.bar(x, [fail_rate], width, label='Fail', color='red'),
        ax.bar(x + width, [recover_rate], width, label='Recover', color='orange')
    ]

    # Customize plot
    ax.set_ylabel('Rate')
    ax.set_title(f'{robot_type} Deployment Diagram: {task}', pad=20)
    ax.set_xticks([])  # Remove x-axis ticks since we only have one group
    ax.legend(loc='upper center', bbox_to_anchor=(0.5, -0.05), ncol=3)

    # Add checkpoint name at the bottom
    plt.figtext(0.5, 0.02, f'Checkpoint: {ckpt_filename}', ha='center', va='bottom')

    # Add rate values directly above each bar
    for bar, rate in zip(bars, [success_rate, fail_rate, recover_rate]):
        height = bar[0].get_height()
        ax.text(bar[0].get_x() + bar[0].get_width() / 2., height,
                f'{rate:.1%}',
                ha='center', va='bottom')

    # Set y-axis to show percentages from 0 to 100%
    ax.set_ylim(0, 1.1)  # Increased to 1.1 to give space for percentage labels
    ax.yaxis.set_major_formatter(plt.FuncFormatter(lambda y, _: '{:.0%}'.format(y)))

    # Adjust layout to accommodate the legend and checkpoint text
    plt.subplots_adjust(bottom=0.2)

    # Save plot
    save_path = os.path.join(root_path, f'{robot_type}_Deployment_Diagram: {task}.png')
    if os.path.exists(save_path):
        os.remove(save_path)  # Remove existing file if it exists
    plt.savefig(save_path, bbox_inches='tight', dpi=300)
    plt.close()

    return save_path

def save_episode_data(root_path: str, features: dict, episode_num: int, obs_dict: dict):
    """Save observation dictionary for an episode, with images saved separately as PNGs.
    
    Args:
        root_path (str): Base directory for saving data
        episode_num (int): Episode number
        obs_dict (dict): Dictionary containing observation data
    """
    episode_dir = os.path.join(root_path, f"episode_{episode_num}")
    os.makedirs(episode_dir, exist_ok=True)
    
    # Create a copy of obs_dict to modify
    obs_dict_no_images = {}
    
    # Save images as PNGs and remove them from obs_dict
    for key, value in obs_dict.items():
        if 'image' in key:
            #print(obs_dict[key].shape)
            value = value.reshape([-1] + features[key]["shape"])
            value = value[0, :, :, :]
            image_path = os.path.join(episode_dir, f"{key}.png")
            plt.imsave(image_path, value)
        else:
            obs_dict_no_images[key] = value
    
    # Save the rest of observation dictionary without images
    np.savez(os.path.join(episode_dir, "obs_dict.npz"), **obs_dict_no_images)

def update_episodes_json(root_path: str, episode_num: int, status: str):
    """Update the episodes.json file with a new episode entry.
    
    Args:
        root_path (str): Base directory for saving data
        episode_num (int): Episode number
        status (str): Status of the episode (success, fail, etc.)
    """
    episodes_file = os.path.join(root_path, "episodes.json")
    episode_entry = {"episode_index": episode_num, "task_status": status}
    
    # Check if file exists and read existing content
    if os.path.exists(episodes_file):
        with open(episodes_file, 'r') as f:
            content = f.read().strip()
        
        # Prepare to append new entry
        if content:
            with open(episodes_file, 'a') as f:
                f.write('\n' + json.dumps(episode_entry))
        else:
            # File exists but is empty
            with open(episodes_file, 'w') as f:
                f.write(json.dumps(episode_entry))
    else:
        # Create new file
        with open(episodes_file, 'w') as f:
            f.write(json.dumps(episode_entry))

def load_episode_status_dict(status_file: str) -> dict:
    """Load episodes from JSON file and convert to status dictionary.
    
    Args:
        status_file (str): Path to the episodes.json file
    
    Returns:
        dict: Dictionary with counts of each status
    """
    episode_status_dict = {}
    if os.path.exists(status_file):
        with open(status_file, 'r') as f:
            # Read file line by line
            for line in f:
                if line.strip():  # Skip empty lines
                    episode_data = json.loads(line)
                    status = episode_data["task_status"]
                    if status in episode_status_dict:
                        episode_status_dict[status] += 1
                    else:
                        episode_status_dict[status] = 1
    return episode_status_dict

def main():
    # Load configuration
    #dataset_config = yaml.safe_load(open(os.getenv("DATASET_CONFIG"), 'r'))
    resume_path = os.getenv("RESUME_PATH", None)
    robot_type = os.getenv("ROBOT_NAME", "xarm_wsg")
    dataset_save_path = os.getenv("DATASET_SAVE_PATH", None)
    ckpt_filename = os.path.basename(os.getenv("CKPT_PATH", ""))
    dataset_config = yaml.safe_load(open(os.getenv("DATASET_CONFIG"), 'r'))
    features = dataset_config["features"]
    
    # Initialize or resume from existing data
    if resume_path:
        root = resume_path
        # Load existing episode status
        status_file = os.path.join(root, "episodes.json")
        episode_status_dict = load_episode_status_dict(status_file)
        # Count existing episodes
        episode_saved = len([d for d in os.listdir(root) if d.startswith("episode_")])
        episode_count = episode_saved
        print(f"[{robot_type}_recorder] Resuming from: {root} with {episode_saved} episodes saved.")
    else:
        # Create new root directory for saving data
        root = os.path.join(dataset_save_path, time.strftime("%Y-%m-%d_%H-%M-%S"))
        os.makedirs(root, exist_ok=True)
        episode_status_dict = {}
        episode_saved = 0
        episode_count = 0
    
    # Initialize Dora node
    node = dora.Node()
    episode_start = False
    obs_dict = None
    image_saved = False
    #print(f"[{robot_type}_recorder] Spinning...")
    
    # Main loop
    for event in node:
        if event["type"] == "INPUT":
            dora_id: str = event["id"]
            
            if dora_id == "obs_dict":
                if episode_start and not image_saved:
                    obs_dict = event["value"].to_numpy(zero_copy_only=False)[0]
                    #print(obs_dict)
                    #print(f"[{robot_type}_recorder] Episode {episode_count-1} Image saved.")
                    image_saved = not image_saved
            
            elif dora_id == "record_toggle":
                episode_start = not episode_start
                if episode_start:
                    if episode_count > episode_saved:
                        #print(f"[{robot_type}_recorder] Check episode count conflict: have you saved the previous episode?")
                        continue
                    episode_count += 1
                    #print(f"[{robot_type}_recorder] Episode {episode_count-1} started.")
                    #image_saved = False
                    #tart_new_episode_flag = True
                #else:
                    #print(f"[{robot_type}_recorder] Episode {episode_count-1} stopped, please label it.")

            
            elif dora_id.startswith("status_"):
                # save ep options.
                if not episode_start and episode_count - 1 == episode_saved:
                    episode_status = dora_id.split("_")[-1]
                    if episode_status == "abort":
                        obs_dict = None
                        episode_count -= 1
                        # print(f"[{robot_type}_recorder] Episode {episode_count} abort.")
                        # print(f"[{robot_type}_recorder] Episode not saved.")
                        episode_count -= 1
                        #log_say(f"Episode {episode_count} abort.", play_sounds=True)
                    else:
                        assert obs_dict is not None, f"[{robot_type}_recorder] Episode {episode_count-1} has no observation dictionary."
                        episode_saved += 1
                        assert episode_saved == episode_count
                        # print(f"[{robot_type}_recorder] Episode {episode_count-1} labeled as {episode_status}.")
                        if episode_status in episode_status_dict:
                            episode_status_dict[episode_status] += 1
                        else:
                            episode_status_dict[episode_status] = 1
                        #print(f"[{robot_type}_recorder] Episode {episode_saved-1} labeled as {episode_status}.")
                        save_episode_data(root, features, episode_saved - 1, obs_dict)
                        # Update episodes.json with the new episode
                        update_episodes_json(root, episode_saved - 1, episode_status)
                        #print(f"[{robot_type}_recorder] Episode {episode_saved-1} saved.")
                else:
                    #print(f"[{robot_type}_recorder] No episode to save.")
                    pass
            
            elif dora_id == "terminate":
                break
    
    #print(f"[{robot_type}_recorder] Total Episodes saved: {episode_saved}")
    plot_rate(episode_status_dict, dataset_config, episode_saved, ckpt_filename, robot_type, root)

if __name__ == "__main__":
    main()
