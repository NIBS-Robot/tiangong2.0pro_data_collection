"""
Author: JihaiZhao jihai518@gmail.com
Date: 2025-05-28 12:29:26
LastEditors: Si-Yuan Huang siyuanhuang@gmail.com
LastEditTime: 2025-07-11 08:42:00
FilePath: /robot_learning/robot_learning/deployment/node/deployment_recorder/new_human_interference_recorder.py
Description:
"""

import os
import dora
import pyarrow as pa
from robot_data_collection.common.dataset_recorders import LeRobotDatasetRecorder
from robot_common.dataset.dataset_utils.image_writer import safe_stop_image_writer


@safe_stop_image_writer  # Wait for the image writer to finish before terminating.
def main():
    # Initialize recorder with environment variables
    recorder = LeRobotDatasetRecorder(
        robot_name=os.getenv("ROBOT_NAME", "xarm_wsg"),
        image_writer_threads=int(os.getenv("IMAGE_WRITER_THREADS", 16)),
        video_encode_method=os.getenv("VIDEO_ENCODE_METHOD", "ffmpeg"),
        dataset_config=os.getenv("DATASET_CONFIG"),
        grounded_skill_path=os.getenv("GROUNDED_SKILL_PATH"),
        resume_path=os.getenv("RESUME_PATH"),
        collector_name=os.getenv("COLLECTOR_NAME", "N/A"),
        use_audio=os.getenv("USE_AUDIO", False),
        use_logging_say=os.getenv("USE_SAY", False),
        send_skill_conditions=os.getenv("SEND_SKILL_CONDITIONS", False),
    )

    # Initialize Dora node
    node = dora.Node()
    print(f"[{recorder.robot_name}_recorder] Spinning...")

    # Main event loop
    for event in node:
        if event["type"] == "INPUT":
            dora_id = event["id"]

            # Handle observation data
            if dora_id == "obs_dict":
                obs_dict = event["value"].to_numpy(zero_copy_only=False)[0]
                recorder.add_frame(obs_dict)

            # Handle recording toggle
            elif dora_id == "record_toggle":
                pressed = event["value"][0].as_py()
                if pressed:
                    episode_start = recorder.toggle_recording()
                    node.send_output("episode_status", pa.array([episode_start]))
                    if recorder.send_skill_conditions:
                        # print(f"Sending skill conditions: {recorder.skill_meta.initial_condition} and {recorder.skill_meta.terminal_conditions_set}")
                        node.send_output(
                            "initial_condition",
                            pa.array([recorder.skill_meta.initial_condition]),
                        )
                        node.send_output(
                            "terminal_condition",
                            pa.array([recorder.skill_meta.terminal_conditions_set]),
                        )

            # Handle breakpoints
            elif dora_id == "breakpoints":
                pressed = event["value"][0].as_py()
                if pressed:
                    recorder.add_breakpoint()
                    if recorder.send_skill_conditions:
                        # print(f"Sending skill conditions: {recorder.skill_meta.initial_condition} and {recorder.skill_meta.terminal_conditions_set}")
                        node.send_output(
                            "initial_condition",
                            pa.array([recorder.skill_meta.initial_condition]),
                        )
                        node.send_output(
                            "terminal_condition",
                            pa.array([recorder.skill_meta.terminal_conditions_set]),
                        )

            # Handle episode status
            elif dora_id.startswith("status_"):
                episode_status = dora_id.split("_")[-1]
                recorder.save_episode(episode_status)

            # Handle termination
            elif dora_id == "terminate":
                recorder.cleanup()
                break


if __name__ == "__main__":
    main()
