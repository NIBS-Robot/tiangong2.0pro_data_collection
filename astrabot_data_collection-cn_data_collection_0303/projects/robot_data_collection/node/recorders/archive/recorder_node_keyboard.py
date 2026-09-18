"""
Author: Si-Yuan siyuan.huang@quantgroup.com
Date: 2025-01-15 23:29:30
LastEditors: zhexin shen jeffeyshen1015@gmail.com
LastEditTime: 2025-04-21 11:38:04
FilePath: /code/policy_learning_pipline/robot_learning/data_collection_dora/node/recorders/recorder_node_keyboard.py
Description:
recorder node for keyboard control
"""

from robot_learning.dataset.lerobot_dataset_manager import LeRobotDatasetManager
from robot_common.dataset.dataset_utils.image_writer import safe_stop_image_writer

# from robot_common.dora_nodes.data_buffer.shared_memory.data_ring_buffer import MultiDataRingBuffer
# from robot_learning.common.transform import Transform
import pyarrow as pa

# import numpy as np
import dora
import time
import os
import yaml
import shutil

from robot_common.utils.utils_fn import log_say


@safe_stop_image_writer  # Wait for the image writer to finish before terminating.
def main():
    # Get robot name from environment variable, default to "xarm_wsg"
    robot_name = os.getenv("robot_name", "xarm_wsg")
    image_writer_threads = os.getenv("IMAGE_WRITER_THREADS", 16)
    video_encode_method = os.getenv("VIDEO_ENCODE_METHOD", "ffmpeg")
    # Edit the feature config file to match the sensor names and shapes.
    dataset_config = str(os.getenv("DATASET_CONFIG"))
    dataset_config = yaml.safe_load(open(dataset_config, "r"))
    resume_path = os.getenv("RESUME_PATH", None)
    enable_recording_svo2 = os.getenv("ENABLE_SVO2", False)
    # ========================== Load dataset config ==========================
    task = dataset_config["task"]
    fps = dataset_config["fps"]
    use_videos = dataset_config["use_videos"]
    robot_type = dataset_config["robot_type"]
    features: dict = dataset_config["features"]
    repo_id = dataset_config["repo_id"]
    pressed = False

    # name after current time

    # ========================== Create the dataset ==========================
    # initial_episode_saved = 0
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

    # Initialize the shared observation buffer (includes action)
    episode_start = False
    terminate_episode = False
    feature_keys = list(features.keys())
    print(f"[{robot_name}_recorder] feature_keys: ", feature_keys)

    # Create depth folder
    if enable_recording_svo2:
        depth_folder = dataset.root / "depth"
        depth_folder.mkdir(exist_ok=True)

    current_episode = 0

    start_new_episode_flag = False
    # ========================== Initialize the Dora node ==========================
    node = dora.Node()
    print(f"[{robot_name}_recorder] Spinning...")
    # ========================== Main loop ==========================
    for event in node:
        if event["type"] == "INPUT":
            dora_id: str = event["id"]

            # ========================== images ==========================
            if dora_id == "obs_dict":
                if episode_start:
                    # print(f"[{robot_name}_recorder] obs_dict received")
                    obs_dict = event["value"].to_numpy(zero_copy_only=False)[0]
                    # print(f"[{robot_name}_recorder] obs_dict keys: {list(obs_dict.keys())}")
                    for key in obs_dict.keys():
                        # print(f"[{robot_name}_recorder] obs_dict[{key}] shape: {obs_dict[key].shape}")
                        obs_dict[key] = obs_dict[key].reshape(features[key]["shape"])

                    dataset.add_frame(obs_dict)
                    if start_new_episode_flag:
                        log_say(
                            f"Episode {episode_count - 1} started.", play_sounds=True
                        )
                        start_new_episode_flag = False
                    # print("===")
                    # print(f"[{robot_name}_recorder] Frame added to dataset.")
            # ========================== keyboard control ==========================
            elif dora_id == "record_toggle":
                # start a new episode / end the current episode
                # print(f"[{robot_name}_recorder] record_toggle: {event['value']}")
                dora_data = event["value"]
                pressed = dora_data[
                    0
                ].as_py()  # If True: On pressed / False: On released.
                pressed = not pressed
                print(f"[{robot_name}_recorder] record_toggle: {pressed}")
                if pressed:
                    if not episode_start and not terminate_episode:
                        if episode_count > episode_saved:
                            print(
                                f"[{robot_name}_recorder] Check episode count conflict: have you saved the previous episode?"
                            )
                            continue
                        episode_count += 1
                        current_episode = episode_count - 1
                        # Create episode folder for depth data
                        # episode_depth_folder = depth_folder / f"episode_{current_episode:03d}"
                        # episode_depth_folder.mkdir(exist_ok=True)
                        print(
                            f"[{robot_name}_recorder] Episode {current_episode} started."
                        )
                        start_new_episode_flag = True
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
            elif dora_id.startswith("status_"):
                # Save ep options.
                if not episode_start and episode_count - 1 == episode_saved:
                    # TODO: Add status input to the dora node.
                    episode_status = dora_id.split("_")[-1]
                    if episode_status == "abort":
                        dataset.clear_episode_buffer()
                        episode_count -= 1
                        print(f"[{robot_name}_recorder] Episode {episode_count} abort.")
                        log_say(f"Episode {episode_count} abort.", play_sounds=True)
                    else:
                        additional_metadata = {"task_status": episode_status}
                        save_status = dataset.save_episode(
                            task,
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
                            if enable_recording_svo2:
                                # Calculate chunk index (3 digits)
                                chunk_idx = (episode_count - 1) // 1000
                                chunk_str = f"{chunk_idx:03d}"

                                # Create chunk directory in depth folder if it doesn't exist
                                chunk_dir = depth_folder / f"chunk{chunk_str}"
                                chunk_dir.mkdir(exist_ok=True)

                                # Get the latest svo2 file from the source directory
                                svo2_dir = "svo2_data/"
                                print(
                                    f"[{robot_name}_recorder] svo2_dir Exist: {os.path.exists(svo2_dir)}"
                                )
                                if os.path.exists(svo2_dir):
                                    svo2_files = [
                                        f
                                        for f in os.listdir(svo2_dir)
                                        if f.endswith(".svo2")
                                    ]
                                    if svo2_files:
                                        latest_svo2 = max(
                                            svo2_files,
                                            key=lambda x: os.path.getctime(
                                                os.path.join(svo2_dir, x)
                                            ),
                                        )
                                        source_path = os.path.join(
                                            svo2_dir, latest_svo2
                                        )

                                        # Create destination path with 6-digit episode number in the chunk directory
                                        dest_path = (
                                            chunk_dir
                                            / f"episode_{episode_count - 1:06d}.svo2"
                                        )

                                        # Copy the file
                                        shutil.copy2(source_path, dest_path)
                                        print(
                                            f"[{robot_name}_recorder] Copied SVO2 file to {dest_path}"
                                        )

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
            task,
            encode_videos=False,
            additional_metadata={"task_status": "N/A"},  # TODO: How to handle this?
        )
        print(f"[{robot_name}_recorder] Episode saved: ", episode_saved)
    # if episode_saved - initial_episode_saved > 0:
    #     dataset.consolidate(run_compute_stats=True, keep_image_files=True)
    # time.sleep(5)
    print(f"[{robot_name}_recorder] Total Episodes saved: ", episode_saved)


if __name__ == "__main__":
    main()
