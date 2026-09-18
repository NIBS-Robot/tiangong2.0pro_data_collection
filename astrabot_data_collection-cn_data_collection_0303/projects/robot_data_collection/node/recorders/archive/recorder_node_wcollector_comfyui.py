"""
Author: Zhexin Shen jefferyshen1015@gmail.com
Date: 2025-01-15 23:29:30
LastEditors: connor.jiang
LastEditTime: 2025-03-21 21:06:13
FilePath: /code/policy_learning_pipline/robot_learning/data_collection_dora/node/recorders/recorder_node_wcollector.py
Description:
"""

from robot_learning.dataset.lerobot_dataset_manager import LeRobotDatasetManager
from robot_common.dataset.dataset_utils.image_writer import safe_stop_image_writer
from robot_common.dora_nodes.node_struct.dora_node import DoraNode
from robot_common.constants import LIB_DIR

# from robot_common.dora_nodes.data_buffer.shared_memory.data_ring_buffer import MultiDataRingBuffer
# from robot_learning.common.transform import Transform
import pyarrow as pa
import dora
import time
import os
import yaml
import numpy as np
from robot_common.utils.utils_fn import log_say
# from robot_common.skills.skill_metadata import SkillMetadata, MultiSkillWrapper
# from robot_planning.task.task_metadata import TaskMetadata


class RecorderNodeWCollector(DoraNode):
    def __init__(self):
        super().__init__()

    @safe_stop_image_writer
    def run(self):
        # Get robot name from environment variable, default to "xarm_wsg"
        robot_name = os.getenv("ROBOT_NAME", "xarm_wsg")
        image_writer_threads = int(os.getenv("IMAGE_WRITER_THREADS", 16))
        video_encode_method = os.getenv("VIDEO_ENCODE_METHOD", "ffmpeg")
        # Edit the feature config file to match the sensor names and shapes.
        dataset_config = str(os.getenv("DATASET_CONFIG"))
        dataset_config = yaml.safe_load(open(dataset_config, "r"))
        resume_path = os.getenv("RESUME_PATH", None)
        collector_name = os.getenv("COLLECTOR_NAME", "N/A")
        # ========================== Load dataset config ==========================
        task = dataset_config["task"]
        task_index = 0

        fps = dataset_config["fps"]
        use_videos = dataset_config["use_videos"]
        robot_type = dataset_config["robot_type"]
        features: dict = dataset_config["features"]
        repo_id = dataset_config["repo_id"]

        # name after current time

        # ========================== Create the dataset ==========================
        if resume_path:
            root = resume_path
            dataset = LeRobotDatasetManager(
                repo_id,
                root,
                local_files_only=True,
                tolerance_s=1e-3,
                debug_sampling=True,
                video_encode_method=video_encode_method,  # "ffmpeg" or "cv2" for video encoding method
            )
            dataset.start_image_writer(
                num_threads=image_writer_threads
            )  # Important to use async process to avoid blocking.
            episode_saved = dataset.meta.info["total_episodes"]
            episode_count = episode_saved
            # initial_episode_saved = episode_saved
            print(
                f"[{robot_name}_recorder] Resuming from: {root} with {episode_saved} episodes saved."
            )
        else:
            root = dataset_config["root"].format(time.strftime("%Y-%m-%d_%H-%M-%S"))
            dataset = LeRobotDatasetManager.create(
                repo_id=repo_id,
                fps=fps,
                root=root,
                use_videos=use_videos,
                robot_type=robot_type,
                features=features,
                image_writer_threads=image_writer_threads,  # 4*camera_num as suggested by LeRobot.
                video_encode_method=video_encode_method,  # "ffmpeg" or "cv2" for video encoding method
            )
            episode_saved = 0  # num# of saved episodes
            episode_count = 0  # num# of current episode

        if "subtasks" in dataset_config:
            subtasks = dataset_config["subtasks"]
            subtask_index = 0
            # Load the detailed subtasks descriptions if available
            if "subtasks_descriptions" in dataset_config:
                subtasks_descriptions = {}
                for task_idx, task_details in dataset_config[
                    "subtasks_descriptions"
                ].items():
                    # Convert task_idx to int and ensure it's properly nested
                    task_idx = (
                        0,
                        int(task_idx),
                    )  # 0 is the total tasks index, int(task_idx) is the subtask index
                    print(f"Subtask {task_idx}:")
                    for property_name, property_value in task_details.items():
                        print(f"  - {property_name}: {property_value}")

                    # Create a new dictionary for each subtask
                    # subtasks_descriptions[task_idx] = {
                    #     "subtask_description": task_details["subtask_description"],
                    #     "operator": task_details["operator"],
                    #     "target_objects": task_details["target_objects"],
                    #     "goal_description": task_details["goal_description"],
                    # }

                # Save the descriptions to the dataset
                dataset.meta.save_subtasks_descriptions(subtasks_descriptions)
        else:
            subtasks = None
            subtask_index = 0
            subtasks_descriptions = {}

        # Initialize the shared observation buffer (includes action)
        episode_start = False
        terminate_episode = False
        feature_keys = list(features.keys())
        print(f"[{robot_name}_recorder] feature_keys: ", feature_keys)
        # episode_start_time = None

        start_new_episode_flag = False

        breakpoints_count = 0
        breakpoints_record = []
        # ========================== Initialize the Dora node ==========================
        node = dora.Node()
        print(f"[{robot_name}_recorder] Spinning...")
        # ========================== Main loop ==========================
        for event in node:
            if event["type"] == "INPUT":
                dora_id: str = event["id"]

                # ========================== images ==========================
                if dora_id == "obs_dict":
                    # print("observation get!")
                    if episode_start:
                        # print("observation get!")
                        # # An alternative way to add the actual timestamp to the frame.
                        # # This is not recommanded as it might cause lerobot timestamp check failure.
                        obs_dict = event["value"].to_numpy(zero_copy_only=False)[0]
                        for key in obs_dict.keys():
                            obs_dict[key] = obs_dict[key].reshape(
                                features[key]["shape"]
                            )
                            # print(f"[{robot_name}_recorder] {key}: {obs_dict[key].shape}")
                        if task_index is not None:
                            obs_dict["task_index"] = task_index
                        if subtask_index is not None:
                            obs_dict["subtask_index"] = np.array(
                                [subtask_index], dtype=np.int32
                            )
                        dataset.add_frame(obs_dict)
                        if start_new_episode_flag:
                            log_say(
                                f"Episode {episode_count - 1} started.",
                                play_sounds=True,
                            )
                            start_new_episode_flag = False
                            breakpoints_count = 0
                            breakpoints_record = []
                        breakpoints_count += 1
                        # print("===")
                        # print(f"[{robot_name}_recorder] Frame added to dataset.")
                # ========================== keyboard control ==========================
                elif dora_id == "record_toggle":
                    # start a new episode / end the current episode
                    dora_data = event["value"]
                    pressed = dora_data[
                        0
                    ].as_py()  # If True: On pressed / False: On released.
                    # print(f"[{robot_name}_recorder] record_toggle: {pressed}")
                    if pressed:
                        if not episode_start and not terminate_episode:
                            if episode_count > episode_saved:
                                print(
                                    f"[{robot_name}_recorder] Check episode count conflict: have you saved the previous episode?"
                                )
                                continue
                            episode_count += 1
                            # assert episode_count == episode_saved + 1, "[{robot_name}_recorder] Check episode count conflict."
                            print(
                                f"[{robot_name}_recorder] Episode {episode_count - 1} started."
                            )
                            start_new_episode_flag = True
                            subtask_index = 0
                        elif episode_start and not terminate_episode:
                            print(
                                f"[{robot_name}_recorder] Episode {episode_count - 1} stopped, please label the episode and save it."
                            )
                            log_say(
                                f"Episode {episode_count - 1} stopped, please label it.",
                                play_sounds=True,
                            )
                        episode_start = not episode_start  # toggle episode start state
                        node.send_output("episode_status", pa.array([episode_start]))
                elif dora_id == "breakpoints":
                    dora_data = event["value"]
                    pressed = dora_data[
                        0
                    ].as_py()  # If True: On pressed / False: On released.
                    if pressed:
                        breakpoints_record.append(breakpoints_count)
                        log_say(
                            f"breakpoints record {breakpoints_count}.", play_sounds=True
                        )
                        print(f"[{robot_name}_recorder] subtask_index: {subtask_index}")
                        subtask_index = subtask_index + 1
                        if subtask_index >= len(subtasks):
                            subtask_index = 0
                elif dora_id.startswith("status_"):
                    # Save ep options.
                    if not episode_start and episode_count - 1 == episode_saved:
                        # TODO: Add status input to the dora node.
                        episode_status = dora_id.split("_")[-1]
                        if episode_status == "abort":
                            dataset._wait_image_writer()
                            dataset.clear_episode_buffer()
                            episode_count -= 1
                            print(
                                f"[{robot_name}_recorder] Episode {episode_count} abort."
                            )
                            log_say(f"Episode {episode_count} abort.", play_sounds=True)
                            breakpoints_count = 0
                            breakpoints_record = []
                        else:
                            additional_metadata = {
                                "robot_name": robot_name,
                                "task_status": episode_status,
                                "collector_name": collector_name,
                                "breakpoints": breakpoints_record,
                            }
                            save_status = dataset.save_episode(
                                task,
                                subtasks,
                                encode_videos=False,
                                additional_metadata=additional_metadata,
                            )
                            if not save_status:
                                # Handles calling save_episode() when the dataset is empty error.
                                print(f"[{robot_name}_recorder] Episode not saved.")
                                dataset.clear_episode_buffer()
                                episode_count -= 1
                            else:
                                episode_saved += 1
                                assert episode_saved == episode_count
                                print(
                                    f"[{robot_name}_recorder] Episode {episode_count - 1} labeled as {episode_status}."
                                )
                                log_say(
                                    f"Episode {episode_saved - 1} labeled as {episode_status}.",
                                    play_sounds=True,
                                )
                                print(
                                    f"[{robot_name}_recorder] Episode {episode_saved - 1} saved."
                                )
                        # episode_start_time = None # reset the episode start time
                    else:
                        print(f"[{robot_name}_recorder] No episode to save.")
                elif dora_id == "terminate":
                    # terminate the episode
                    episode_start = False
                    terminate_episode = True
                    break
        # ========================== Terminate recorder ==========================
        if episode_saved < episode_count:
            # save the last episode if not saved before terminating
            assert episode_saved == episode_count - 1
            episode_saved += 1
            dataset.save_episode(
                task=str(task) if isinstance(task, list) else task,
                encode_videos=False,
                additional_metadata={
                    "robot_name": robot_name,
                    "task_status": "N/A",
                    "collector_name": collector_name,
                    "breakpoints": breakpoints_record,
                },
            )
            print(f"[{robot_name}_recorder] Episode saved: ", episode_saved)
        # if episode_saved - initial_episode_saved > 0:
        #     dataset.consolidate(run_compute_stats=True, keep_image_files=True)
        # time.sleep(5)
        print(f"[{robot_name}_recorder] Total Episodes saved: ", episode_saved)

    @classmethod
    def get_yaml(cls):
        return {
            "id": "recorder",
            "custom": {
                "source": f"{LIB_DIR}/data_collection_dora/node/recorders/recorder_node_wcollector.py",
                "inputs": {
                    # "tick": "dora/timer/millis/67",  # gather data at 30Hz. Must be aligned with the dataset frequency in the config.
                    "obs_dict": "obs_buffer/obs_dict",
                    # Keyboard control. TODO: use teleop instead.
                    "record_toggle": "teleop/Button_A",
                    # Save status control.
                    "status_abort": "keyboard/backspace",
                    "status_smooth": "keyboard/space",
                    "status_fail": "keyboard/shift_l",
                    "status_corrected": "keyboard/ctrl_l",
                    # Terminate the program.
                    "terminate": "keyboard/esc",
                    # "reset": "teleop/Button_B",
                    # Breakpoints regarding the tasks.
                    "breakpoints": "teleop/Button_X",
                },
                "outputs": ["episode_status"],
                "envs": {
                    "DATASET_CONFIG": f"{LIB_DIR}/data_collection_dora/config/xarm_dual/xarm_dual_pour_subtasks.yaml",
                    # TODO: change this to the name of the collector.
                    "COLLECTOR_NAME": "Zhexin",
                    "VIDEO_ENCODE_METHOD": "cv2",
                    "IMAGE_WRITER_THREADS": 16,
                    # "RESUME_PATH": "/home/zhexin/code/policy_learning_pipline/robot_learning/data_collection_dora/graph/data/sweep_0314",
                    "ROBOT_NAME": "xarm_dual",
                },
            },
        }


# @safe_stop_image_writer  # Wait for the image writer to finish before terminating.
# def main():
#     # Get robot name from environment variable, default to "xarm_wsg"
#     robot_name = os.getenv("ROBOT_NAME", "xarm_wsg")
#     image_writer_threads = int(os.getenv("IMAGE_WRITER_THREADS", 16))
#     video_encode_method = os.getenv("VIDEO_ENCODE_METHOD", "ffmpeg")
#     # Edit the feature config file to match the sensor names and shapes.
#     dataset_config = str(os.getenv("DATASET_CONFIG"))
#     dataset_config = yaml.safe_load(open(dataset_config, "r"))
#     resume_path = os.getenv("RESUME_PATH", None)
#     collector_name = os.getenv("COLLECTOR_NAME", "N/A")
#     # ========================== Load dataset config ==========================
#     task = dataset_config["task"]
#     task_index = 0

#     fps = dataset_config["fps"]
#     use_videos = dataset_config["use_videos"]
#     robot_type = dataset_config["robot_type"]
#     features: dict = dataset_config["features"]
#     repo_id = dataset_config["repo_id"]

#     # name after current time

#     # ========================== Create the dataset ==========================
#     if resume_path:
#         root = resume_path
#         dataset = LeRobotDatasetManager(
#             repo_id,
#             root,
#             local_files_only=True,
#             tolerance_s=1e-3,
#             debug_sampling=True,
#             video_encode_method=video_encode_method,  # "ffmpeg" or "cv2" for video encoding method
#         )
#         dataset.start_image_writer(
#             num_threads=image_writer_threads
#         )  # Important to use async process to avoid blocking.
#         episode_saved = dataset.meta.info["total_episodes"]
#         episode_count = episode_saved
#         # initial_episode_saved = episode_saved
#         print(
#             f"[{robot_name}_recorder] Resuming from: {root} with {episode_saved} episodes saved."
#         )
#     else:
#         root = dataset_config["root"].format(time.strftime("%Y-%m-%d_%H-%M-%S"))
#         dataset = LeRobotDatasetManager.create(
#             repo_id=repo_id,
#             fps=fps,
#             root=root,
#             use_videos=use_videos,
#             robot_type=robot_type,
#             features=features,
#             image_writer_threads=image_writer_threads,  # 4*camera_num as suggested by LeRobot.
#             video_encode_method=video_encode_method,  # "ffmpeg" or "cv2" for video encoding method
#         )
#         episode_saved = 0  # num# of saved episodes
#         episode_count = 0  # num# of current episode

#     if "subtasks" in dataset_config:
#         subtasks = dataset_config["subtasks"]
#         subtask_index = 0
#         # Load the detailed subtasks descriptions if available
#         if "subtasks_descriptions" in dataset_config:
#             subtasks_descriptions = {}
#             for task_idx, task_details in dataset_config["subtasks_descriptions"].items():
#                 # Convert task_idx to int and ensure it's properly nested
#                 task_idx = (0, int(task_idx))  # 0 is the total tasks index, int(task_idx) is the subtask index
#                 print(f"Subtask {task_idx}:")
#                 for property_name, property_value in task_details.items():
#                     print(f"  - {property_name}: {property_value}")

#                 # Create a new dictionary for each subtask
#                 # subtasks_descriptions[task_idx] = {
#                 #     "subtask_description": task_details["subtask_description"],
#                 #     "operator": task_details["operator"],
#                 #     "target_objects": task_details["target_objects"],
#                 #     "goal_description": task_details["goal_description"],
#                 # }

#             # Save the descriptions to the dataset
#             dataset.meta.save_subtasks_descriptions(subtasks_descriptions)
#     else:
#         subtasks = None
#         subtask_index = 0
#         subtasks_descriptions = {}

#     # Initialize the shared observation buffer (includes action)
#     episode_start = False
#     terminate_episode = False
#     feature_keys = list(features.keys())
#     print(f"[{robot_name}_recorder] feature_keys: ", feature_keys)
#     # episode_start_time = None

#     start_new_episode_flag = False

#     breakpoints_count = 0
#     breakpoints_record = []
#     # ========================== Initialize the Dora node ==========================
#     node = dora.Node()
#     print(f"[{robot_name}_recorder] Spinning...")
#     # ========================== Main loop ==========================
#     for event in node:
#         if event["type"] == "INPUT":
#             dora_id: str = event["id"]

#             # ========================== images ==========================
#             if dora_id == "obs_dict":
#                 #print("observation get!")
#                 if episode_start:
#                     #print("observation get!")
#                     # # An alternative way to add the actual timestamp to the frame.
#                     # # This is not recommanded as it might cause lerobot timestamp check failure.
#                     obs_dict = event["value"].to_numpy(zero_copy_only=False)[0]
#                     for key in obs_dict.keys():
#                         obs_dict[key] = obs_dict[key].reshape(features[key]["shape"])
#                         # print(f"[{robot_name}_recorder] {key}: {obs_dict[key].shape}")
#                     if task_index is not None:
#                         obs_dict["task_index"] = task_index
#                     if subtask_index is not None:
#                         obs_dict["subtask_index"] = np.array([subtask_index], dtype=np.int32)
#                     dataset.add_frame(obs_dict)
#                     if start_new_episode_flag:
#                         log_say(f"Episode {episode_count-1} started.", play_sounds=True)
#                         start_new_episode_flag = False
#                         breakpoints_count = 0
#                         breakpoints_record = []
#                     breakpoints_count += 1
#                     # print("===")
#                     # print(f"[{robot_name}_recorder] Frame added to dataset.")
#             # ========================== keyboard control ==========================
#             elif dora_id == "record_toggle":
#                 # start a new episode / end the current episode
#                 dora_data = event["value"]
#                 pressed = dora_data[
#                     0
#                 ].as_py()  # If True: On pressed / False: On released.
#                 # print(f"[{robot_name}_recorder] record_toggle: {pressed}")
#                 if pressed:
#                     if not episode_start and not terminate_episode:
#                         if episode_count > episode_saved:
#                             print(
#                                 f"[{robot_name}_recorder] Check episode count conflict: have you saved the previous episode?"
#                             )
#                             continue
#                         episode_count += 1
#                         # assert episode_count == episode_saved + 1, "[{robot_name}_recorder] Check episode count conflict."
#                         print(
#                             f"[{robot_name}_recorder] Episode {episode_count-1} started."
#                         )
#                         start_new_episode_flag = True
#                         subtask_index = 0
#                     elif episode_start and not terminate_episode:
#                         print(
#                             f"[{robot_name}_recorder] Episode {episode_count-1} stopped, please label the episode and save it."
#                         )
#                         log_say(
#                             f"Episode {episode_count-1} stopped, please label it.",
#                             play_sounds=True,
#                         )
#                     episode_start = not episode_start  # toggle episode start state
#                     node.send_output("episode_status", pa.array([episode_start]))
#             elif dora_id == "breakpoints":
#                 dora_data = event["value"]
#                 pressed = dora_data[
#                     0
#                 ].as_py()  # If True: On pressed / False: On released.
#                 if pressed:
#                     breakpoints_record.append(breakpoints_count)
#                     log_say(
#                         f"breakpoints record {breakpoints_count}.", play_sounds=True
#                     )
#                     print(f"[{robot_name}_recorder] subtask_index: {subtask_index}")
#                     subtask_index = subtask_index + 1
#                     if subtask_index >= len(subtasks):
#                         subtask_index = 0
#             elif dora_id.startswith("status_"):
#                 # Save ep options.
#                 if not episode_start and episode_count - 1 == episode_saved:
#                     # TODO: Add status input to the dora node.
#                     episode_status = dora_id.split("_")[-1]
#                     if episode_status == "abort":
#                         dataset._wait_image_writer()
#                         dataset.clear_episode_buffer()
#                         episode_count -= 1
#                         print(f"[{robot_name}_recorder] Episode {episode_count} abort.")
#                         log_say(f"Episode {episode_count} abort.", play_sounds=True)
#                         breakpoints_count = 0
#                         breakpoints_record = []
#                     else:
#                         additional_metadata = {
#                             "robot_name": robot_name,
#                             "task_status": episode_status,
#                             "collector_name": collector_name,
#                             "breakpoints": breakpoints_record,
#                         }
#                         save_status = dataset.save_episode(
#                             task,
#                             subtasks,
#                             encode_videos=False,
#                             additional_metadata=additional_metadata,
#                         )
#                         if not save_status:
#                             # Handles calling save_episode() when the dataset is empty error.
#                             print(f"[{robot_name}_recorder] Episode not saved.")
#                             dataset.clear_episode_buffer()
#                             episode_count -= 1
#                         else:
#                             episode_saved += 1
#                             assert episode_saved == episode_count
#                             print(
#                                 f"[{robot_name}_recorder] Episode {episode_count-1} labeled as {episode_status}."
#                             )
#                             log_say(
#                                 f"Episode {episode_saved-1} labeled as {episode_status}.",
#                                 play_sounds=True,
#                             )
#                             print(
#                                 f"[{robot_name}_recorder] Episode {episode_saved-1} saved."
#                             )
#                     # episode_start_time = None # reset the episode start time
#                 else:
#                     print(f"[{robot_name}_recorder] No episode to save.")
#             elif dora_id == "terminate":
#                 # terminate the episode
#                 episode_start = False
#                 terminate_episode = True
#                 break
#     # ========================== Terminate recorder ==========================
#     if episode_saved < episode_count:
#         # save the last episode if not saved before terminating
#         assert episode_saved == episode_count - 1
#         episode_saved += 1
#         dataset.save_episode(
#             task=str(task) if isinstance(task, list) else task,
#             encode_videos=False,
#             additional_metadata={
#                 "robot_name": robot_name,
#                 "task_status": "N/A",
#                 "collector_name": collector_name,
#                 "breakpoints": breakpoints_record,
#             },
#         )
#         print(f"[{robot_name}_recorder] Episode saved: ", episode_saved)
#     # if episode_saved - initial_episode_saved > 0:
#     #     dataset.consolidate(run_compute_stats=True, keep_image_files=True)
#     # time.sleep(5)
#     print(f"[{robot_name}_recorder] Total Episodes saved: ", episode_saved)


# if __name__ == "__main__":
#     main()
