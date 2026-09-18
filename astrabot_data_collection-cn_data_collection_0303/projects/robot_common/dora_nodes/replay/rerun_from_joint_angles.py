from dora import Node
import os
import pandas as pd
import pyarrow as pa
import argparse
import numpy as np
from robot_learning.common.action_util import interpolate_joint_angles_with_gripper

class ReplayNodeForJointControl:
    def __init__(self, dataset_path: str, episode_id: int, interpolation_num: int = 30):
        # Load the parquet file
        chunk_id = int(episode_id) // 1000
        episode_num = str(episode_id).zfill(6)
        parquet_path = os.path.join(dataset_path, 'data', f'chunk-{str(chunk_id).zfill(3)}', f'episode_{episode_num}.parquet')
        
        print(f"Loading parquet file: {parquet_path}")
        if not os.path.exists(parquet_path):
            raise FileNotFoundError(f"Parquet file not found at {parquet_path}")
            
        self.df = pd.read_parquet(parquet_path)
        self.current_idx = 0
        self.max_idx = len(self.df)
        print(f"max_idx: {self.max_idx}")
        self.total_timesteps = interpolation_num * self.max_idx
        self.is_running = True
        
        # Extract all actions at initialization
        self.all_actions_left = np.stack(self.df['observation_states_joint_angle_left'].values)
        self.all_actions_gripper_left = np.stack(self.df['action_left'].values)[:, -1:]
        self.all_actions_left = np.concatenate(
                [self.all_actions_left, self.all_actions_gripper_left], axis=-1
        )
        self.all_actions_right = np.stack(self.df['observation_states_joint_angle_right'].values)
        self.all_actions_gripper_right = np.stack(self.df['action_right'].values)[:, -1:]
        self.all_actions_right = np.concatenate(
                [self.all_actions_right, self.all_actions_gripper_right], axis=-1
        )
        
        # Interpolate actions if needed
        print("all_actions_left.shape before interpolation: ", self.all_actions_left.shape)
        print("total_timesteps: ", self.total_timesteps)
        if interpolation_num > 1:
            self.all_actions_left = np.array(interpolate_joint_angles_with_gripper(
                self.all_actions_left, self.total_timesteps))
            self.all_actions_right = np.array(interpolate_joint_angles_with_gripper(
                self.all_actions_right, self.total_timesteps))
        #print("all_actions_left: ", self.all_actions_left)
        print("all_actions_left.shape after interpolation: ", self.all_actions_left.shape)
        print(f"Loaded {self.total_timesteps} timesteps")

    def get_next_action(self):
            
        #print(f"current_idx: {self.current_idx}, max_idx: {self.total_timesteps}")
        if self.current_idx >= self.total_timesteps:
            self.current_idx = 0  # Loop back to start
            
        action_left = self.all_actions_left[self.current_idx]
        action_right = self.all_actions_right[self.current_idx]
        
        self.current_idx += 1
        print(f"current_idx: {self.current_idx}, max_idx: {self.total_timesteps}")
        # print(f"action_left: {action_left}, action_right: {action_right}")
        return action_left, action_right

    def stop(self):
        print("Stopping replay")
        self.is_running = False

    def start(self):
        print("Starting replay")
        self.is_running = True

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset_path", type=str, default=os.getenv('DATASET_PATH'))
    parser.add_argument("--episode_id", type=int, default=int(os.getenv('EPISODE_ID')))
    parser.add_argument("--interpolation_num", type=int, default=int(os.getenv('INTERPOLATION_NUM')), 
                        help="Number of interpolation steps between actions")
    args = parser.parse_args()

    dataset_path = args.dataset_path or os.getenv('DATASET_PATH')
    episode_id = args.episode_id or int(os.getenv('EPISODE_ID'))
    interpolation_num = args.interpolation_num or int(os.getenv('INTERPOLATION_NUM'))
    print(f"Starting Replay Node with dataset: {dataset_path}, episode: {episode_id}, interpolation: {args.interpolation_num}")
    
    # Initialize node and replay class
    node = Node()
    replay = ReplayNodeForJointControl(dataset_path, episode_id, interpolation_num)

    print("Joint control replay node spinning...")
    
    for event in node:
        if event["type"] == "INPUT":
            if event["id"] == "tick":
                # Get next actions and send them
                # Send actions as pyarrow arrays
                action_left, action_right = replay.get_next_action()
                node.send_output("Action_L", pa.array(action_left), metadata={"is_valid": True})
                node.send_output("Action_R", pa.array(action_right), metadata={"is_valid": True})
                
            # elif event["id"] == "stop":
            #     # Get the stop signal value
            #     stop_signal = event["data"].to_numpy()[0]
            #     if stop_signal:
            #         replay.stop()
            #     else:
            #         replay.start()
                    
            elif event["id"] == "exit":
                print("Received exit signal")
                break

    print("Exit replay dora node.")

if __name__ == "__main__":
    main()

