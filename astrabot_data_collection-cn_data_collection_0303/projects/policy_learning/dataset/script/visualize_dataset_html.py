"""
Author: Zhexin Shen jefferyshen1015@gmail.com
Date: 2025-06-13 14:49:35
LastEditors: junhao.tu junhao.tu@astrabot.com
LastEditTime: 2025-07-28 14:52:08
FilePath: /rndcode/projects/policy_learning/dataset/script/visualize_dataset_html.py
Description:

"""

import argparse
import csv
import json
import logging
import shutil
import tempfile
from io import StringIO
from pathlib import Path
import numpy as np
import pandas as pd
import requests
from flask import Flask, redirect, render_template, request, url_for
from robot_data_collection.dataset.lerobot_dataset_manager import LeRobotDatasetManager
from robot_common.dataset.dataset_utils.utils import IterableNamespace
from robot_common.dataset.dataset_utils.utils import init_logging

from flask import jsonify  # zhangzhen
#!/usr/bin/env python

# Copyright 2024 The HuggingFace Inc. team. All rights reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
""" Visualize data of **all** frames of any episode of a dataset of type LeRobotDataset.

Note: The last frame of the episode doesnt always correspond to a final state.
That's because our datasets are composed of transition from state to state up to
the antepenultimate state associated to the ultimate action to arrive in the final state.
However, there might not be a transition from a final state to another state.

Note: This script aims to visualize the data used to train the neural networks.
~What you see is what you get~. When visualizing image modality, it is often expected to observe
lossly compression artifacts since these images have been decoded from compressed mp4 videos to
save disk space. The compression factor applied has been tuned to not affect success rate.

Example of usage:

- Visualize data stored on a local machine:
```bash
local$ python lerobot/scripts/visualize_dataset_html.py \
    --repo-id lerobot/pusht

local$ open http://localhost:9090
```

- Visualide dataset and viewable by others:
```bash
python visualize_dataset_html.py --root $path_to_dataset --host 0.0.0.0
```

- Visualize data stored on a distant machine with a local viewer:
```bash
distant$ python lerobot/scripts/visualize_dataset_html.py \
    --repo-id lerobot/pusht

local$ ssh -L 9090:localhost:9090 distant  # create a ssh tunnel
local$ open http://localhost:9090
```

- Select episodes to visualize:
```bash
python lerobot/scripts/visualize_dataset_html.py \
    --repo-id lerobot/pusht \
    --episodes 7 3 5 1 4
```
"""


def run_server(
    dataset: LeRobotDatasetManager | IterableNamespace | None,
    episodes: list[int] | None,
    host: str,
    port: str,
    static_folder: Path,
    template_folder: Path,
):
    app = Flask(
        __name__,
        static_folder=static_folder.resolve(),
        template_folder=template_folder.resolve(),
    )
    app.config["SEND_FILE_MAX_AGE_DEFAULT"] = 0  # specifying not to cache

    @app.route("/api/update_task_status", methods=["POST"])
    def update_task_status():
        data = request.json
        episode_id = data.get("episode_id")
        new_status = data.get("task_status")
        if dataset is not None and hasattr(dataset, "root"):
            jsonl_path = Path(dataset.root) / "meta" / "episodes.jsonl"
            if jsonl_path.exists():
                with open(jsonl_path, "r", encoding="utf-8") as f:
                    lines = f.readlines()
                updated = False
                for i, line in enumerate(lines):
                    if not line.strip():
                        continue
                    obj = json.loads(line)
                    if obj.get("episode_index") == episode_id:
                        # Update the quality field instead of task_status
                        obj["quality"] = new_status

                        lines[i] = json.dumps(obj, ensure_ascii=False) + "\n"
                        updated = True
                        break
                if updated:
                    with open(jsonl_path, "w", encoding="utf-8") as f:
                        f.writelines(lines)
                    return jsonify({"success": True})
                else:
                    return jsonify(
                        {"success": False, "error": "Episode not found"}
                    ), 404
            else:
                return jsonify(
                    {"success": False, "error": "episodes.jsonl not found"}
                ), 404
        else:
            return jsonify({"success": False, "error": "Dataset not loaded"}), 400

    @app.route("/api/update_frame_boundaries", methods=["POST"])
    def update_frame_boundaries():
        data = request.json
        episode_id = data.get("episode_id")
        start_frame = data.get("start_frame")
        end_frame = data.get("end_frame")
        
        if dataset is not None and hasattr(dataset, "root"):
            jsonl_path = Path(dataset.root) / "meta" / "episodes.jsonl"
            if jsonl_path.exists():
                with open(jsonl_path, "r", encoding="utf-8") as f:
                    lines = f.readlines()
                updated = False
                for i, line in enumerate(lines):
                    if not line.strip():
                        continue
                    obj = json.loads(line)
                    if obj.get("episode_index") == episode_id:
                        # Update or add start_end key
                        if "start_end" not in obj:
                            obj["start_end"] = {}
                        obj["start_end"]["start_frame"] = start_frame
                        obj["start_end"]["end_frame"] = end_frame

                        lines[i] = json.dumps(obj, ensure_ascii=False) + "\n"
                        updated = True
                        break
                if updated:
                    with open(jsonl_path, "w", encoding="utf-8") as f:
                        f.writelines(lines)
                    return jsonify({"success": True})
                else:
                    return jsonify(
                        {"success": False, "error": "Episode not found"}
                    ), 404
            else:
                return jsonify(
                    {"success": False, "error": "episodes.jsonl not found"}
                ), 404
        else:
            return jsonify({"success": False, "error": "Dataset not loaded"}), 400

    @app.route("/")
    def hommepage(dataset=dataset):
        if dataset:
            dataset_namespace, dataset_name = dataset.repo_id.split("/")
            return redirect(
                url_for(
                    "show_episode",
                    dataset_namespace=dataset_namespace,
                    dataset_name=dataset_name,
                    episode_id=0,
                )
            )

        dataset_param, episode_param = None, None
        all_params = request.args
        if "dataset" in all_params:
            dataset_param = all_params["dataset"]
        if "episode" in all_params:
            episode_param = int(all_params["episode"])

        if dataset_param:
            dataset_namespace, dataset_name = dataset_param.split("/")
            return redirect(
                url_for(
                    "show_episode",
                    dataset_namespace=dataset_namespace,
                    dataset_name=dataset_name,
                    episode_id=episode_param if episode_param is not None else 0,
                )
            )

        featured_datasets = [
            "lerobot/aloha_static_cups_open",
            "lerobot/columbia_cairlab_pusht_real",
            "lerobot/taco_play",
        ]
        return render_template(
            "visualize_dataset_homepage.html",
            featured_datasets=featured_datasets,
            # lerobot_datasets=available_datasets,
        )

    @app.route("/<string:dataset_namespace>/<string:dataset_name>")
    def show_first_episode(dataset_namespace, dataset_name):
        first_episode_id = 0
        return redirect(
            url_for(
                "show_episode",
                dataset_namespace=dataset_namespace,
                dataset_name=dataset_name,
                episode_id=first_episode_id,
            )
        )

    @app.route(
        "/<string:dataset_namespace>/<string:dataset_name>/episode_<int:episode_id>"
    )
    def show_episode(
        dataset_namespace, dataset_name, episode_id, dataset=dataset, episodes=episodes
    ):
        repo_id = f"{dataset_namespace}/{dataset_name}"
        try:
            if dataset is None:
                dataset = get_dataset_info(repo_id)
        except FileNotFoundError:
            return (
                "Make sure to convert your LeRobotDataset to v2 & above. See how to convert your dataset at https://github.com/huggingface/lerobot/pull/461",
                400,
            )

        # Get filter parameters from request
        task_id_filter = request.args.get("task_id", None)
        skill_filter = request.args.get("skill_id", None)
        quality_filter = request.args.get("quality", None)

        # Read episodes.jsonl content
        episodes_jsonl = []
        current_quality = "unknown"
        episodes_quality_map = {}
        available_task_ids = set()
        available_skills = {}
        filtered_episodes = []

        if dataset is not None and hasattr(dataset, "root"):
            jsonl_path = Path(dataset.root) / "meta" / "episodes.jsonl"
            if jsonl_path.exists():
                with open(jsonl_path, "r", encoding="utf-8") as f:
                    episodes_jsonl = [json.loads(line) for line in f if line.strip()]

                # Process all episodes for filtering
                for ep in episodes_jsonl:
                    # Get quality from the quality field (replaces task_status)
                    ep_quality = ep.get("quality", "unknown")
                    
                    # Get skills from frame_labels.skill.skill_sequence
                    ep_skills = []
                    if "frame_labels" in ep and "skill" in ep["frame_labels"]:
                        ep_skills = ep["frame_labels"]["skill"].get("skill_sequence", [])
                    
                    ep_tasks = ep.get("tasks", [])
                    ep_index = ep.get("episode_index")

                    # Store task IDs and quality mapping
                    for task in ep_tasks:
                        available_task_ids.add(task)
                    episodes_quality_map[ep_index] = ep_quality

                    # Store unique skills and get their descriptions
                    for skill_id in ep_skills:
                        if skill_id not in available_skills and isinstance(
                            dataset, LeRobotDatasetManager
                        ):
                            try:
                                skill_desc = dataset.meta.get_skill_description(
                                    skill_id
                                )
                                available_skills[skill_id] = skill_desc
                            except (FileNotFoundError, KeyError, Exception) as e:
                                logging.warning(
                                    f"Could not get description for skill {skill_id}: {e}"
                                )
                                available_skills[skill_id] = skill_id

                    # Apply filters
                    matches_task = not task_id_filter or any(
                        task_id_filter in task for task in ep_tasks
                    )
                    matches_skill = not skill_filter or skill_filter in ep_skills
                    matches_quality = not quality_filter or ep_quality == quality_filter

                    if (
                        matches_task
                        and matches_skill
                        and matches_quality
                    ):
                        filtered_episodes.append(ep_index)

                    # Get current episode quality and frame boundaries
                    if ep_index == episode_id:
                        current_quality = ep_quality
                        current_episode_data = ep

        # If no episodes match the filters, use all episodes
        if not filtered_episodes:
            filtered_episodes = list(episodes_quality_map.keys())

        # Get unique qualities for filter options
        available_qualities = sorted(list(set(episodes_quality_map.values())))
        available_task_ids = sorted(list(available_task_ids))
        available_skills = dict(sorted(available_skills.items()))

        # Define quality colors
        quality_colors = {
            "smooth": "green",
            "fail": "red",
            "corrected": "yellow",
            "unknown": "gray",
        }

        episode_data_csv_str, columns, ignored_columns = get_episode_data(
            dataset, episode_id
        )

        # Calculate start and end frames for current episode
        if isinstance(dataset, LeRobotDatasetManager):
            # Get episode-specific frame boundaries from episode_data_index
            episode_start_frame = dataset.episode_data_index["from"][episode_id].item()
            episode_end_frame = dataset.episode_data_index["to"][episode_id].item()
            episode_length = episode_end_frame - episode_start_frame
            
            # Default to episode boundaries (relative to episode start)
            start_frame = 0
            end_frame = episode_length
            
            # Override with custom boundaries if they exist
            if current_episode_data and "start_end" in current_episode_data:
                custom_start = current_episode_data["start_end"].get("start_frame", 0)
                custom_end = current_episode_data["start_end"].get("end_frame", episode_length)
                
                # Ensure custom boundaries are within episode bounds
                start_frame = max(0, min(custom_start, episode_length))
                end_frame = max(start_frame, min(custom_end, episode_length))
            
            # Store the global episode boundaries for reference
            episode_global_start = episode_start_frame
            episode_global_end = episode_end_frame
        else:
            # For non-LeRobotDatasetManager, fall back to dataset total
            start_frame = 0
            end_frame = dataset.total_frames if hasattr(dataset, 'total_frames') else 1000
            
            if current_episode_data and "start_end" in current_episode_data:
                start_frame = current_episode_data["start_end"].get("start_frame", 0)
                end_frame = current_episode_data["start_end"].get("end_frame", end_frame)
            
            episode_global_start = 0
            episode_global_end = end_frame

        dataset_info = {
            "repo_id": f"{dataset_namespace}/{dataset_name}",
            "num_samples": dataset.num_frames
            if isinstance(dataset, LeRobotDatasetManager)
            else dataset.total_frames,
            "num_episodes": dataset.num_episodes
            if isinstance(dataset, LeRobotDatasetManager)
            else dataset.total_episodes,
            "fps": dataset.fps,
        }

        if isinstance(dataset, LeRobotDatasetManager):
            video_paths = [
                dataset.meta.get_video_file_path(episode_id, key)
                for key in dataset.meta.video_keys
            ]
            videos_info = [
                {
                    "url": url_for(
                        "static", filename=str(video_path).replace("\\", "/")
                    ),
                    "filename": video_path.parent.name,
                }
                for video_path in video_paths
            ]
            tasks = dataset.meta.episodes[episode_id]["tasks"]
        else:
            video_keys = [
                key for key, ft in dataset.features.items() if ft["dtype"] == "video"
            ]
            videos_info = [
                {
                    "url": f"https://huggingface.co/datasets/{repo_id}/resolve/main/"
                    + dataset.video_path.format(
                        episode_chunk=int(episode_id) // dataset.chunks_size,
                        video_key=video_key,
                        episode_index=episode_id,
                    ),
                    "filename": video_key,
                }
                for video_key in video_keys
            ]

            response = requests.get(
                f"https://huggingface.co/datasets/{repo_id}/resolve/main/meta/episodes.jsonl",
                timeout=5,
            )
            response.raise_for_status()
            tasks_jsonl = [
                json.loads(line) for line in response.text.splitlines() if line.strip()
            ]
            filtered_tasks_jsonl = [
                row for row in tasks_jsonl if row["episode_index"] == episode_id
            ]
            tasks = filtered_tasks_jsonl[0]["tasks"]

        videos_info[0]["language_instruction"] = tasks

        # Use filtered episodes instead of all episodes
        episodes = (
            filtered_episodes
            if episodes is None
            else [ep for ep in episodes if ep in filtered_episodes]
        )

        # Calculate episodes_status and task_status for the template
        episodes_status = {}
        for ep in episodes_jsonl:
            ep_index = ep.get("episode_index")
            if ep_index is not None:
                # Map quality to task_status for backward compatibility
                quality = ep.get("quality", "unknown")
                if quality == "smooth":
                    task_status = "success"
                elif quality == "fail":
                    task_status = "fail"
                elif quality == "corrected":
                    task_status = "recovered"
                else:
                    task_status = "unknown"
                episodes_status[str(ep_index)] = task_status

        # Get current episode's task_status
        current_task_status = episodes_status.get(str(episode_id), "unknown")

        return render_template(
            "visualize_dataset_template.html",
            episode_id=episode_id,
            episodes=episodes,
            dataset_info=dataset_info,
            videos_info=videos_info,
            episode_data_csv_str=episode_data_csv_str,
            columns=columns,
            ignored_columns=ignored_columns,
            episodes_quality=episodes_quality_map,
            quality_colors=quality_colors,
            current_quality=current_quality,
            available_qualities=available_qualities,
            available_task_ids=available_task_ids,
            available_skills=available_skills,
            current_task_id=task_id_filter,
            current_skill=skill_filter,
            episodes_status=episodes_status,
            task_status=current_task_status,
            start_frame=start_frame,
            end_frame=end_frame,
            episode_global_start=episode_global_start,
            episode_global_end=episode_global_end,
        )

    app.run(host=host, port=port, debug=False)


def get_ep_csv_fname(episode_id: int):
    ep_csv_fname = f"episode_{episode_id}.csv"
    return ep_csv_fname


def get_episode_data(dataset: LeRobotDatasetManager | IterableNamespace, episode_index):
    """Get a csv str containing frame-based data of an episode (e.g. state and action).
    This file will be loaded by Dygraph javascript to plot data in real time."""
    columns = []

    selected_columns = [
        col
        for col, ft in dataset.features.items()
        if ft["dtype"] in ["float32", "int32"]
    ]
    # Remove timestamp since we're using frame indices instead
    if "timestamp" in selected_columns:
        selected_columns.remove("timestamp")

    ignored_columns = []
    for column_name in selected_columns:
        shape = dataset.features[column_name]["shape"]
        shape_dim = len(shape)
        if shape_dim > 1:
            # Don't remove multi-dimensional columns - they're important for plotting!
            # Just add them to ignored_columns for reference
            ignored_columns.append(column_name)

    # init header of csv with frame index and state/action names
    header = ["frame_index"]

    for column_name in selected_columns:
        dim_state = (
            dataset.meta.shapes[column_name][0]
            if isinstance(dataset, LeRobotDatasetManager)
            else dataset.features[column_name].shape[0]
        )

        if (
            "names" in dataset.features[column_name]
            and dataset.features[column_name]["names"]
        ):
            column_names = dataset.features[column_name]["names"]
            while not isinstance(column_names, list):
                column_names = list(column_names.values())[0]
        else:
            column_names = [f"{column_name}_{i}" for i in range(dim_state)]
        columns.append({"key": column_name, "value": column_names})

        header += column_names

    if isinstance(dataset, LeRobotDatasetManager):
        # from_idx = dataset.episode_data_index["from"][episode_index]
        # to_idx = dataset.episode_data_index["to"][episode_index]

        # Read directly from local parquet file to avoid conversion issues
        episode_parquet_path = dataset.root / dataset.meta.get_data_file_path(
            episode_index
        )
        # print(episode_parquet_path)

        # Debug: Check if file exists and try different reading approaches
        if not episode_parquet_path.exists():
            raise FileNotFoundError(
                f"Episode parquet file not found: {episode_parquet_path}"
            )

        try:
            # Since pandas conversion fails, read raw pyarrow data directly
            import pyarrow.parquet as pq
            # print("Reading with pyarrow without pandas conversion...")

            # Read only the columns we need
            table = pq.read_table(episode_parquet_path, columns=selected_columns)
            # print(f"Successfully read pyarrow table. Shape: {table.shape}")
            # print(f"Columns: {table.column_names}")

            # Extract data manually from pyarrow table
            data_dict = {}
            for col_name in selected_columns:
                col_data = table[col_name].to_pylist()  # Convert to Python list
                # print(f"Column {col_name}: type={type(col_data[0])}, length={len(col_data)}")
                data_dict[col_name] = col_data

            # Create a simple data container that mimics pandas DataFrame interface
            class SimpleDataFrame:
                def __init__(self, data_dict):
                    self._data = data_dict

                def __getitem__(self, key):
                    return self._data[key]

                def __repr__(self):
                    return f"SimpleDataFrame(columns={list(self._data.keys())}, rows={len(next(iter(self._data.values())))})"

            data = SimpleDataFrame(data_dict)
            # print(f"Created simple data container: {data}")

        except Exception as e:
            # print(f"Error reading with pyarrow: {e}")
            raise e
    else:
        repo_id = dataset.repo_id

        url = (
            f"https://huggingface.co/datasets/{repo_id}/resolve/main/"
            + dataset.data_path.format(
                episode_chunk=int(episode_index) // dataset.chunks_size,
                episode_index=episode_index,
            )
        )
        df = pd.read_parquet(url)
        data = df[selected_columns]  # Select specific columns

    # Handle data processing based on the data type
    print("Processing data for CSV creation...")

    if hasattr(data, "_data"):  # Our SimpleDataFrame
        # Generate frame indices (0, 1, 2, ...)
        num_frames = len(next(iter(data._data.values())))
        frame_indices = np.arange(num_frames)
        
        # Process other columns
        other_cols = []
        for col in selected_columns:
            col_data = data[col]
            if isinstance(col_data[0], (list, np.ndarray)):
                # Convert list of arrays to 2D numpy array
                other_cols.append(np.vstack(col_data))
            else:
                # Convert 1D list to column vector
                other_cols.append(np.array(col_data).reshape(-1, 1))

        rows = np.hstack([frame_indices.reshape(-1, 1)] + other_cols).tolist()
    else:
        # Original logic for pandas DataFrame (fallback)
        num_frames = len(data)
        frame_indices = np.arange(num_frames)
        rows = np.hstack(
            (
                np.expand_dims(frame_indices, axis=1),
                *[np.vstack(data[col]) for col in selected_columns],
            )
        ).tolist()

    print(f"Created {len(rows)} rows with {len(rows[0])} columns each")

    # Convert data to CSV string
    csv_buffer = StringIO()
    csv_writer = csv.writer(csv_buffer)
    # Write header
    csv_writer.writerow(header)
    # Write data rows
    csv_writer.writerows(rows)
    csv_string = csv_buffer.getvalue()

    return csv_string, columns, ignored_columns


def get_episode_video_paths(dataset: LeRobotDatasetManager, ep_index: int) -> list[str]:
    # get first frame of episode (hack to get video_path of the episode)
    first_frame_idx = dataset.episode_data_index["from"][ep_index].item()
    return [
        dataset.hf_dataset.select_columns(key)[first_frame_idx][key]["path"]
        for key in dataset.meta.video_keys
    ]


def get_episode_language_instruction(
    dataset: LeRobotDatasetManager, ep_index: int
) -> list[str]:
    # check if the dataset has language instructions
    if "language_instruction" not in dataset.features:
        return None

    # get first frame index
    first_frame_idx = dataset.episode_data_index["from"][ep_index].item()

    language_instruction = dataset.hf_dataset[first_frame_idx]["language_instruction"]
    # TODO (michel-aractingi) hack to get the sentence, some strings in openx are badly stored
    # with the tf.tensor appearing in the string
    return language_instruction.removeprefix("tf.Tensor(b'").removesuffix(
        "', shape=(), dtype=string)"
    )


def get_dataset_info(repo_id: str) -> IterableNamespace:
    response = requests.get(
        f"https://huggingface.co/datasets/{repo_id}/resolve/main/meta/info.json",
        timeout=5,
    )
    response.raise_for_status()  # Raises an HTTPError for bad responses
    dataset_info = response.json()
    dataset_info["repo_id"] = repo_id
    return IterableNamespace(dataset_info)


def visualize_dataset_html(
    dataset: LeRobotDatasetManager | None,
    episodes: list[int] | None = None,
    output_dir: Path | None = None,
    serve: bool = True,
    host: str = "127.0.0.1",
    port: int = 9091,
    force_override: bool = False,
) -> Path | None:
    init_logging()
    logging.info("Starting visualization...")

    template_dir = Path(__file__).resolve().parent.parent / "template"
    logging.info(f"Template directory: {template_dir}")

    if output_dir is None:
        output_dir = tempfile.mkdtemp(prefix="lerobot_visualize_dataset_")

    output_dir = Path(output_dir)
    logging.info(f"Output directory: {output_dir}")

    if output_dir.exists():
        if force_override:
            shutil.rmtree(output_dir)
            logging.info("Removed existing output directory")
        else:
            logging.info(f"Using existing output directory: '{output_dir}'")

    output_dir.mkdir(parents=True, exist_ok=True)
    static_dir = output_dir / "static"
    static_dir.mkdir(parents=True, exist_ok=True)

    if dataset is None:
        logging.info("No dataset provided, starting server for dataset selection")
        if serve:
            run_server(
                dataset=None,
                episodes=None,
                host=host,
                port=port,
                static_folder=static_dir,
                template_folder=template_dir,
            )
    else:
        try:
            logging.info("Setting up dataset visualization...")
            # Create a simlink from the dataset video folder containing mp4 files to the output directory
            # so that the http server can get access to the mp4 files.
            if isinstance(dataset, LeRobotDatasetManager):
                ln_videos_dir = static_dir / "videos"
                if not ln_videos_dir.exists():
                    videos_path = (dataset.root / "videos").resolve().as_posix()
                    logging.info(f"Creating symlink to videos: {videos_path}")
                    ln_videos_dir.symlink_to(videos_path)

            if serve:
                logging.info("Starting server...")
                run_server(dataset, episodes, host, port, static_dir, template_dir)
        except Exception as e:
            logging.error(f"Error during visualization setup: {str(e)}")
            raise


def main():
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--repo-id",
        type=str,
        default=None,
        help="Name of hugging face repositery containing a LeRobotDataset dataset (e.g. `lerobot/pusht` for https://huggingface.co/datasets/lerobot/pusht).",
    )
    parser.add_argument(
        "--root",
        type=Path,
        default=None,
        help="Root directory for a dataset stored locally (e.g. `--root data`). By default, the dataset will be loaded from hugging face cache folder, or downloaded from the hub if available.",
    )
    parser.add_argument(
        "--load-from-hf-hub",
        type=int,
        default=0,
        help="Load videos and parquet files from HF Hub rather than local system.",
    )
    parser.add_argument(
        "--episodes",
        type=int,
        nargs="*",
        default=None,
        help="Episode indices to visualize (e.g. `0 1 5 6` to load episodes of index 0, 1, 5 and 6). By default loads all episodes.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=None,
        help="Directory path to write html files and kickoff a web server. By default write them to 'outputs/visualize_dataset/REPO_ID'.",
    )
    parser.add_argument(
        "--serve",
        type=int,
        default=1,
        help="Launch web server.",
    )
    parser.add_argument(
        "--host",
        type=str,
        default="127.0.0.1",
        help="Web host used by the http server.",
    )
    parser.add_argument(
        "--port",
        type=int,
        default=9091,
        help="Web port used by the http server.",
    )
    parser.add_argument(
        "--force-override",
        type=int,
        default=0,
        help="Delete the output directory if it exists already.",
    )

    parser.add_argument(
        "--tolerance-s",
        type=float,
        default=1e-4,
        help=(
            "Tolerance in seconds used to ensure data timestamps respect the dataset fps value"
            "This is argument passed to the constructor of LeRobotDataset and maps to its tolerance_s constructor argument"
            "If not given, defaults to 1e-4."
        ),
    )

    args = parser.parse_args()
    kwargs = vars(args)
    repo_id = kwargs.pop("repo_id")
    load_from_hf_hub = kwargs.pop("load_from_hf_hub")
    root = kwargs.pop("root")
    tolerance_s = kwargs.pop("tolerance_s")

    try:
        logging.info(f"Initializing with root: {root}")
        dataset = None
        if repo_id:
            logging.info(f"Loading dataset from repo_id: {repo_id}")
            dataset = (
                LeRobotDatasetManager(repo_id, root=root, tolerance_s=tolerance_s)
                if not load_from_hf_hub
                else get_dataset_info(repo_id)
            )
        elif root:
            logging.info(f"Loading local dataset from root: {root}")
            dataset = LeRobotDatasetManager(
                repo_id="xarm_mobile_dual/serve_pasta_depth",
                root=root,
                tolerance_s=tolerance_s,
                local_files_only=True,
            )
            logging.info("Dataset loaded successfully")
            logging.info(f"repo_id: {getattr(dataset, 'repo_id', None)}")
            logging.info(f"root: {getattr(dataset, 'root', None)}")
        else:
            dataset = None

        visualize_dataset_html(dataset, **vars(args))
    except Exception as e:
        logging.error(f"Error during initialization: {str(e)}", exc_info=True)
        raise


if __name__ == "__main__":
    main()
