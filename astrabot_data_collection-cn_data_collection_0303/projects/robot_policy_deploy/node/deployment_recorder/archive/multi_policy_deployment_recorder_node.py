'''
Author: Zhexin Shen
Date: 2025-03-10 15:32:12
LastEditors: zhexin.shen jefferyshen1015@gmail.com
LastEditTime: 2025-03-19 17:53:02
FilePath: /code/policy_learning_pipline/robot_learning/deployment/node/deployment_recorder/multi_policy_deployment_recorder_node.py
Description: Simple deployment recorder that saves observation dictionaries and episode statuses
'''

from robot_common.dataset.dataset_utils.image_writer import safe_stop_image_writer
import numpy as np
import dora 
import os
import yaml
import os.path  # Make sure this import is present
import matplotlib.pyplot as plt
import json
import time

@safe_stop_image_writer
def plot_rate(episode_status_dict: dict, dataset_config: dict, episode_saved: int, robot_type: str, root_path: str):
    """Create a histogram showing deployment success/fail/recover rates."""
    task = dataset_config["task"]
    
    # Create figure and axis
    fig, ax = plt.subplots(figsize=(10, 6))
    
    # Set up bar positions
    width = 0.25
    
    # Sort policy names in a more organized way
    def policy_sort_key(policy_name):
        # Extract model type and epoch number
        if "Individual_encoder_epoch=" in policy_name:
            model_type = "Individual"
            epoch = int(policy_name.split("=")[-1])
        elif "shared_encoder_epoch=" in policy_name:
            model_type = "Shared"
            epoch = int(policy_name.split("=")[-1])
        else:
            model_type = policy_name
            epoch = 0
        # Return tuple for sorting (model_type first, then epoch)
        return (0 if model_type == "Individual" else 1, epoch)
    
    # Sort the policies
    sorted_policies = sorted(episode_status_dict.keys(), key=policy_sort_key)
    x = np.arange(len(sorted_policies))
    
    # Prepare data for plotting
    success_rates = []
    fail_rates = []
    recover_rates = []
    policy_names = []
    
    # Format policy names for display
    for policy_name in sorted_policies:
        if "Individual_encoder_epoch=" in policy_name:
            display_name = f"Individual\nEpoch {policy_name.split('=')[-1]}"
        elif "shared_encoder_epoch=" in policy_name:
            display_name = f"Shared\nEpoch {policy_name.split('=')[-1]}"
        else:
            display_name = policy_name
        
        policy_names.append(display_name)
        
        status_dict = episode_status_dict[policy_name]
        total_episodes = status_dict['episode_num']
        success_rates.append(status_dict.get('success', 0) / total_episodes if total_episodes > 0 else 0)
        fail_rates.append(status_dict.get('fail', 0) / total_episodes if total_episodes > 0 else 0)
        recover_rates.append(status_dict.get('recovered', 0) / total_episodes if total_episodes > 0 else 0)
    
    # Create bars
    bars = [
        ax.bar(x - width, success_rates, width, label='Success', color='green'),
        ax.bar(x, fail_rates, width, label='Fail', color='red'),
        ax.bar(x + width, recover_rates, width, label='Recover', color='orange')
    ]
    
    # Customize plot
    ax.set_ylabel('Rate')
    ax.set_title(f'{robot_type} Deployment Diagram: {task}', pad=20)
    ax.set_xticks(x)
    ax.set_xticklabels(policy_names, rotation=45, ha='right')
    ax.legend(loc='upper right')
    
    # Add rate values above each bar
    for bar_set in bars:
        for bar in bar_set:
            height = bar.get_height()
            ax.text(bar.get_x() + bar.get_width() / 2., height,
                   f'{height:.1%}',
                   ha='center', va='bottom')
    
    # Set y-axis to show percentages from 0 to 100%
    ax.set_ylim(0, 1.1)
    ax.yaxis.set_major_formatter(plt.FuncFormatter(lambda y, _: '{:.0%}'.format(y)))
    
    # Add total episode count for each policy
    # for i, policy_name in enumerate(sorted_policies):
    #     total = episode_status_dict[policy_name]['episode_num']
    #     ax.text(i, -0.05, f"n={total}", ha='center', va='top', transform=ax.get_xaxis_transform())
    
    # Adjust layout
    plt.subplots_adjust(bottom=0.2)
    
    # Save plot
    save_path = os.path.join(root_path, f'{robot_type}_Deployment_Diagram_{task}.png')
    if os.path.exists(save_path):
        os.remove(save_path)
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
            value = value.reshape([-1] + features[key]["shape"])
            value = value[0, :, :, :]
            image_path = os.path.join(episode_dir, f"{key}.png")
            plt.imsave(image_path, value)
        else:
            obs_dict_no_images[key] = value
    
    # Save the rest of observation dictionary without images
    np.savez(os.path.join(episode_dir, "obs_dict.npz"), **obs_dict_no_images)

def update_episodes_json(root_path: str, episode_num: int, status: str, policy_name: str):
    """Update the episodes.json file with a new episode entry.
    
    Args:
        root_path (str): Base directory for saving data
        episode_num (int): Episode number
        status (str): Status of the episode (success, fail, etc.)
    """
    episodes_file = os.path.join(root_path, "episodes.json")
    episode_entry = {"episode_index": episode_num, "task_status": status, "policy_name": policy_name}
    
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
    """Load episodes from JSON file and convert to status dictionary for multiple policies.
    
    Args:
        status_file (str): Path to the episodes.json file
    
    Returns:
        dict: Dictionary with counts of each status for each policy
    """
    episode_status_dict = {}
    if os.path.exists(status_file):
        with open(status_file, 'r') as f:
            for line in f:
                if line.strip():  # Skip empty lines
                    episode_data = json.loads(line)
                    status = episode_data["task_status"]
                    policy_name = episode_data["policy_name"]
                    
                    # Initialize policy dict if not exists
                    if policy_name not in episode_status_dict:
                        episode_status_dict[policy_name] = {'episode_num': 0}
                    
                    # Update counts
                    episode_status_dict[policy_name]['episode_num'] += 1
                    if status in episode_status_dict[policy_name]:
                        episode_status_dict[policy_name][status] += 1
                    else:
                        episode_status_dict[policy_name][status] = 1
                        
    return episode_status_dict

def main():
    # Load configuration
    #dataset_config = yaml.safe_load(open(os.getenv("DATASET_CONFIG"), 'r'))
    resume_path = os.getenv("RESUME_PATH", None)
    robot_type = os.getenv("ROBOT_NAME", "xarm_wsg")
    dataset_save_path = os.getenv("DATASET_SAVE_PATH", None)
    ckpt_folder = str(os.getenv("CKPT_PATH"))  # Input folder containing checkpoint files
    # Get all checkpoint files from the folder
    ckpt_list = []
    for file in os.listdir(ckpt_folder):
        if file.endswith('.ckpt'):  # Assuming checkpoint files end with .ckpt
            ckpt_list.append(os.path.join(ckpt_folder, file))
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
    policy_index = 0
    policy_name = ckpt_list[policy_index].split("/")[-1].split(".")[0]
    node = dora.Node()
    episode_start = False
    obs_dict = None
    image_saved = False
    # print(f"[{robot_type}_recorder] Spinning...")
    # print(f"Total policies: {len(ckpt_list)}")
    # print(ckpt_list)
    
    # Main loop
    for event in node:
        if event["type"] == "INPUT":
            dora_id: str = event["id"]

            if dora_id == "next_policy":
                policy_index += 1
                if policy_index >= len(ckpt_list):
                    # print(f"[{robot_type}_recorder] No more policies to test.")
                    break
                ckpt_filename = ckpt_list[policy_index]
                policy_name = ckpt_filename.split("/")[-1].split(".")[0]
                # print(f"[{robot_type}_recorder] Testing policy: {policy_name}")
            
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
                else:
                    #print(f"[{robot_type}_recorder] Episode {episode_count-1} stopped, please label it.")
                    pass

            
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
                        if policy_name not in episode_status_dict:
                            episode_status_dict[policy_name] = {}
                            episode_status_dict[policy_name]['episode_num'] = 1
                            if episode_status in episode_status_dict[policy_name]:
                                episode_status_dict[policy_name][episode_status] += 1
                            else:
                                episode_status_dict[policy_name][episode_status] = 1
                        else:
                            episode_status_dict[policy_name]['episode_num'] += 1
                            if episode_status in episode_status_dict[policy_name]:
                                episode_status_dict[policy_name][episode_status] += 1
                            else:
                                episode_status_dict[policy_name][episode_status] = 1
                        # print(f"[{robot_type}_recorder] Episode {episode_saved-1} labeled as {episode_status}.")
                        save_episode_data(root, features, episode_saved - 1, obs_dict)
                        # Update episodes.json with the new episode
                        update_episodes_json(root, episode_saved - 1, episode_status, policy_name)
                        # print(f"[{robot_type}_recorder] Episode {episode_saved-1} saved.")
                else:
                    # print(f"[{robot_type}_recorder] No episode to save.")
                    pass
            
            elif dora_id == "terminate":
                break
    
    # print(f"[{robot_type}_recorder] Total Episodes saved: {episode_saved}")
    plot_rate(episode_status_dict, dataset_config, episode_saved, robot_type, root)

if __name__ == "__main__":
    main()
