"""
Author: Si-Yuan siyuan.huang@quantgroup.com
Date: 2025-01-15 23:29:30
LastEditors: junhao.tu junhao.tu@astrabot.com
LastEditTime: 2025-08-11 16:40:56
FilePath: /rndcode/projects/robot_data_collection/node/recorders/dataset_recorder_node.py
Description:
- Lerobot dataset recorder node. Added support for draccus configs. v.07/14/2025
"""

import os
import dora
import pyarrow as pa
from datetime import datetime
from robot_data_collection.common.dataset_recorders import LeRobotDatasetRecorder
from robot_common.dataset.dataset_utils.image_writer import safe_stop_image_writer


@safe_stop_image_writer  # Wait for the image writer to finish before terminating.
def main():
    # Initialize recorder with environment variables
    robot_type = os.getenv("ROBOT_TYPE")
    if robot_type is None:
        raise ValueError("[dataset_recorder_node] `ROBOT_TYPE` is not set.")

    repo_id = os.getenv("REPO_ID")
    task_id = os.getenv("TASK_ID", "unamed_task")
    if repo_id is None:
        current_date = datetime.now().strftime("%Y%m%d")
        repo_id = f"dataset/{task_id.replace(':', '_')}_{current_date}"

    recorder = LeRobotDatasetRecorder(
        robot_type=robot_type,
        root=os.getenv("RESUME_PATH", None),
        use_videos=bool(int(os.getenv("USE_VIDEOS", 1))),
        image_writer_threads=int(os.getenv("IMAGE_WRITER_THREADS", 16)),
        video_encode_method=os.getenv("VIDEO_ENCODE_METHOD", "cv2"),
        skill_config_path=os.getenv("SKILL_CONFIG"),
        skill_library_path=os.getenv("SKILL_LIBRARY_PATH"),
        dora_graph_path=os.getenv("DORA_GRAPH_PATH"),
        collector_name=os.getenv("COLLECTOR_NAME", "N/A"),
        use_audio=bool(int(os.getenv("USE_AUDIO", 0))),
        use_depth=bool(int(os.getenv("USE_DEPTH", 0))),
        use_logging_say=bool(int(os.getenv("USE_SAY", 0))),
        send_instruction=bool(int(os.getenv("SEND_INSTRUCTION", 0))),
        task_id=task_id,
        fps=int(os.getenv("FPS", 30)),
        repo_id=repo_id,
        live_upload=bool(int(os.getenv("LIVE_UPLOAD", 1))),
        bucket_name=os.getenv("BUCKET_NAME", "bj-data"),
        dual_write=bool(int(os.getenv("DUAL_WRITE", 0))),
    )

    # Initialize Dora node
    node = dora.Node()
    print(f"[{recorder.robot_type}_recorder] Spinning...")

    # Main event loop
    for event in node:
        if event["type"] == "INPUT":
            dora_id = event["id"]
            # Handle observation data
            if dora_id == "obs_dict":
                # print(
                #     f"[{recorder.robot_type}_recorder] obs_dict: {recorder.episode_start}"
                # )
                if not recorder.episode_start:
                    continue
                obs_dict = event["value"].to_numpy(zero_copy_only=False)[0]
                recorder.add_frame(obs_dict)

            # Toggle recording state.
            elif dora_id == "record_toggle":
                pressed = event["value"][0].as_py()
                if pressed:
                    episode_start = recorder.toggle_recording()
                    node.send_output("episode_status", pa.array([episode_start]))
                    if recorder.send_instruction:
                        node.send_output(
                            "data_collection_instruction",
                            pa.array([recorder.data_collection_instruction]),
                        )

            # Set current skill.
            elif dora_id == "update_skill":
                skill_meta = event["value"][0].as_py()
                recorder.set_current_skill(
                    skill_id=skill_meta["skill_id"],
                    skill_instruction=skill_meta["skill_instruction"],
                )
                print(
                    f"[{recorder.robot_type}_recorder] skill_id: {recorder.current_skill_id}, skill_instruction: {recorder.current_skill_instruction}"
                )
                if recorder.send_instruction:
                    node.send_output(
                        "data_collection_instruction",
                        pa.array([recorder.data_collection_instruction]),
                    )
            # Remote control takeover.
            elif dora_id == "remote_control_takeover":
                try:
                    # 将 Arrow 数组转换为字节列表，再解码为字符串（与 send_instruction 一致）
                    byte_list = event["value"].to_pylist()
                    instruction = bytes(byte_list).decode("utf-8")
                    print(f"[test_node] skill_instruction: {instruction}")
                except Exception as e:
                    print(f"[test_node] 处理 skill_instruction 时出错: {e}")
                if recorder.send_instruction:
                    node.send_output(
                        "data_collection_instruction",
                        pa.array([instruction]),
                    )

            # Handle episode status
            elif dora_id.startswith("status_"):
                pressed = event["value"][0].as_py()
                if not pressed:
                    continue  # 忽略松键事件，仅处理按下
                episode_status = dora_id.split("_")[-1]
                print(
                    f"[{recorder.robot_type}_recorder] episode_status: {episode_status}"
                )
                recorder.save_episode(episode_status)
                if recorder.send_instruction:
                    node.send_output(
                        "data_collection_instruction",
                        pa.array([recorder.data_collection_instruction]),
                    )

            # Handle termination
            elif dora_id == "terminate":
                recorder.cleanup()
                if recorder.send_instruction:
                    node.send_output(
                        "data_collection_instruction",
                        pa.array([recorder.data_collection_instruction]),
                    )
                break

            # print the episode_frame_count at recorder.episode_frame_count
            # print(
            #     f"[{recorder.robot_type}_recorder] episode_frame_count: {recorder.episode_frame_count}"
            # )


if __name__ == "__main__":
    main()
