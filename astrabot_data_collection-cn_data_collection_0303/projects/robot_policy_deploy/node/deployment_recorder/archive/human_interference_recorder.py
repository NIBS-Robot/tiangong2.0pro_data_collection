"""
Author: zhexin.shen jefferyshen1015@gmail.com
Date: 2025-03-24 14:33:05
LastEditors: zhexin.shen jefferyshen1015@gmail.com
LastEditTime: 2025-03-24 16:45:26
FilePath: /code/policy_learning_pipline/robot_learning/deployment/node/deployment_recorder/human_interference_recorder.py
Description:

"""

from robot_learning.dataset.lerobot_dataset_manager import LeRobotDatasetManager
from robot_common.dataset.dataset_utils.image_writer import safe_stop_image_writer

# from robot_common.dora_nodes.data_buffer.shared_memory.data_ring_buffer import MultiDataRingBuffer
# from robot_learning.common.transform import Transform
import pyarrow as pa
import dora
import time
import os
import yaml


@safe_stop_image_writer  # Wait for the image writer to finish before terminating.
def main():
    # Get robot name from environment variable, default to "xarm_wsg"
    robot_name = os.getenv("robot_name", "xarm_wsg")
    image_writer_threads = int(os.getenv("IMAGE_WRITER_THREADS", 16))
    video_encode_method = os.getenv("VIDEO_ENCODE_METHOD", "ffmpeg")
    # Edit the feature config file to match the sensor names and shapes.
    dataset_config = str(os.getenv("DATASET_CONFIG"))
    dataset_config = yaml.safe_load(open(dataset_config, "r"))
    resume_path = os.getenv("RESUME_PATH", None)
    # ========================== Load dataset config ==========================
    task = dataset_config["task"]
    fps = dataset_config["fps"]
    use_videos = dataset_config["use_videos"]
    robot_type = dataset_config["robot_type"]
    features: dict = dataset_config["features"]
    repo_id = dataset_config["repo_id"]
    recording_left = False
    recording_right = False

    # ========================== Create the dataset ==========================
    if resume_path:
        root = resume_path
        dataset = LeRobotDatasetManager(
            repo_id,
            root,
            local_files_only=True,
            tolerance_s=1e-3,
            debug_sampling=True,
            video_encode_method=video_encode_method,
        )
        dataset.start_image_writer(num_threads=image_writer_threads)
        episode_saved = dataset.meta.info["total_episodes"]
        episode_count = episode_saved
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
            image_writer_threads=image_writer_threads,
            video_encode_method=video_encode_method,
        )
        episode_saved = 0
        episode_count = 0

    # Initialize the shared observation buffer (includes action)
    episode_start = False
    terminate_episode = False
    feature_keys = list(features.keys())
    print(f"[{robot_name}_recorder] feature_keys: ", feature_keys)

    start_new_episode_flag = False
    recording_action_buffer = False

    # ========================== Initialize the Dora node ==========================
    node = dora.Node()
    print(f"[{robot_name}_recorder] Spinning...")

    # ========================== Main loop ==========================
    for event in node:
        if event["type"] == "INPUT":
            dora_id: str = event["id"]

            if dora_id == "recording_left":
                recording_left = event["value"].to_numpy(zero_copy_only=False)[0]
            elif dora_id == "recording_right":
                recording_right = event["value"].to_numpy(zero_copy_only=False)[0]
            elif dora_id == "recording_action_buffer":
                recording_action_buffer = event["value"].to_numpy(zero_copy_only=False)[
                    0
                ]
            # ========================== images ==========================
            elif dora_id == "obs_dict":
                # print("obs_dict_recorder received")
                print(
                    "recording_left: ",
                    recording_left,
                    "recording_right: ",
                    recording_right,
                    "recording_action_buffer: ",
                    recording_action_buffer,
                )
                if episode_start and (
                    (recording_left or recording_right) or recording_action_buffer
                ):
                    obs_dict = event["value"].to_numpy(zero_copy_only=False)[0]
                    for key in obs_dict.keys():
                        obs_dict[key] = obs_dict[key].reshape(features[key]["shape"])
                    dataset.add_frame(obs_dict)
                    # print("obs_dict added")
                    if start_new_episode_flag:
                        start_new_episode_flag = False
                    #     breakpoints_count = 0
                    #     breakpoints_record = []
                    # breakpoints_count += 1
            # ========================== keyboard control ==========================
            elif dora_id == "record_toggle":
                dora_data = event["value"]
                pressed = dora_data[0].as_py()
                if pressed:
                    if not episode_start and not terminate_episode:
                        if episode_count > episode_saved:
                            print(
                                f"[{robot_name}_recorder] Check episode count conflict: have you saved the previous episode?"
                            )
                            continue
                        episode_count += 1
                        print(
                            f"[{robot_name}_recorder] Episode {episode_count - 1} started."
                        )
                        start_new_episode_flag = True
                    elif episode_start and not terminate_episode:
                        print(
                            f"[{robot_name}_recorder] Episode {episode_count - 1} stopped, please label the episode and save it."
                        )
                    episode_start = not episode_start
                    node.send_output("episode_status", pa.array([episode_start]))
            elif dora_id.startswith("status_"):
                # Save ep options.
                if not episode_start and episode_count - 1 == episode_saved:
                    episode_status = dora_id.split("_")[-1]
                    if episode_status == "abort":
                        dataset.clear_episode_buffer()
                        episode_count -= 1
                        print(f"[{robot_name}_recorder] Episode {episode_count} abort.")
                    else:
                        additional_metadata = {
                            "task_status": "success",
                            "teleop_interference": True,
                        }
                        save_status = dataset.save_episode(
                            task,
                            encode_videos=False,
                            additional_metadata=additional_metadata,
                        )
                        if not save_status:
                            print(f"[{robot_name}_recorder] Episode not saved.")
                            dataset.clear_episode_buffer()
                            episode_count -= 1
                        else:
                            episode_saved += 1
                            assert episode_saved == episode_count
                            print(
                                f"[{robot_name}_recorder] Episode {episode_count - 1} labeled as success."
                            )
                            # log_say(f"Episode {episode_saved-1} labeled as {episode_status}.", play_sounds=True)
                            print(
                                f"[{robot_name}_recorder] Episode {episode_saved - 1} saved."
                            )
                else:
                    print(f"[{robot_name}_recorder] No episode to save.")
            elif dora_id == "terminate":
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
            additional_metadata={"task_status": "N/A", "teleop_interference": True},
        )
        print(f"[{robot_name}_recorder] Episode saved: ", episode_saved)
    # if episode_saved - initial_episode_saved > 0:
    #     dataset.consolidate(run_compute_stats=True, keep_image_files=True)
    # time.sleep(5)
    print(f"[{robot_name}_recorder] Total Episodes saved: ", episode_saved)


if __name__ == "__main__":
    main()
