"""
Author: Si-Yuan siyuan.huang@quantgroup.com
Date: 2025-01-15 23:29:30
LastEditors: Zhexin Shen jefferyshen1015@gmail.com
LastEditTime: 2025-05-08 21:06:13
FilePath: /code/policy_learning_pipline/robot_learning/data_collection_dora/node/recorders/recorder_node.py
Description:
"""

import os
import dora
import pyarrow as pa
from robot_data_collection.common.dataset_recorders import LeRobotDatasetRecorder
from robot_common.dataset.dataset_utils.image_writer import safe_stop_image_writer


def send_skill_conditions(node, recorder):
    """
    Send skill conditions to the node.
    """
    node.send_output("skill/index", pa.array([recorder.skill_index]))
    node.send_output(
        "initial_condition", pa.array([recorder.skill_meta.initial_condition])
    )
    node.send_output(
        "terminal_condition", pa.array([recorder.skill_meta.terminal_conditions_set])
    )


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
        send_instruction=os.getenv("SEND_INSTRUCTION", False),
        # send_vla_instruction=os.getenv("SEND_VLA_INSTRUCTION", False),
    )

    # Initialize Dora node
    node = dora.Node()
    print(f"[{recorder.robot_name}_recorder] Spinning...")
    teleop_interference = False

    # Main event loop
    for event in node:
        if event["type"] == "INPUT":
            dora_id = event["id"]

            # Handle observation data
            if dora_id == "teleop_interference":
                teleop_interference = not teleop_interference
            if dora_id == "obs_dict":
                obs_dict = event["value"].to_numpy(zero_copy_only=False)[0]
                # # Add skill_id to obs_dict (similar to recorder.py add_frame method)
                # obs_dict["task_id"] = str(recorder.task_id)
                # obs_dict["skill_id"] = str(recorder.skill_ids[recorder.skill_index])
                # if teleop_interference:
                #     obs_dict["skill_ids"] = obs_dict["skill_ids"] + "_recovered"
                if teleop_interference:
                    original_skill_id = recorder.skill_ids[recorder.skill_index]
                    recorder.skill_ids[recorder.skill_index] = (
                        original_skill_id + "_recovered"
                    )
                recorder.add_frame(obs_dict)
                if teleop_interference:
                    recorder.skill_ids[recorder.skill_index] = original_skill_id

            # Handle recording toggle
            elif dora_id == "record_toggle":
                pressed = event["value"][0].as_py()
                if pressed:
                    episode_start = recorder.toggle_recording()
                    node.send_output("episode_status", pa.array([episode_start]))
                    if recorder.send_skill_conditions:
                        send_skill_conditions(node, recorder)
                    # if recorder.send_vla_instruction:
                    #     node.send_output(
                    #         "vla_instruction", pa.array([recorder.vla_instruction])
                    #     )
                    if recorder.send_instruction:
                        node.send_output(
                            "instruction", pa.array([recorder.instruction])
                        )

            # Handle breakpoints
            elif dora_id == "breakpoints":
                pressed = event["value"][0].as_py()
                if pressed:
                    recorder.add_breakpoint()
                    if recorder.send_skill_conditions:
                        send_skill_conditions(node, recorder)
                    # if recorder.send_vla_instruction:
                    #     node.send_output(
                    #         "vla_instruction", pa.array([recorder.vla_instruction])
                    #     )
                    if recorder.send_instruction:
                        node.send_output(
                            "instruction", pa.array([recorder.instruction])
                        )

            # Handle episode status
            elif dora_id.startswith("status_"):
                episode_status = dora_id.split("_")[-1]
                recorder.save_episode(episode_status)
                # if recorder.send_instruction:
                #     node.send_output("instruction", pa.array([recorder.instruction]))
            # Handle termination
            elif dora_id == "terminate":
                recorder.cleanup()
                # if recorder.send_instruction:
                #     node.send_output("instruction", pa.array([recorder.instruction]))
                break


if __name__ == "__main__":
    main()
