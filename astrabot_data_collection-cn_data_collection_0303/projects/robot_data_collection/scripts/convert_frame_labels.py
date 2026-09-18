"""
python -m robot_data_collection.scripts.convert_frame_labels --dataset_root /scratch/hsy/datasets/package_glasses
"""
from typing import List
from pathlib import Path
from robot_common.dataset.dataset_utils.utils import load_jsonlines, write_jsonlines


TASK_STATUS_MAP = {
    "success": "smooth",
    "fail": "fail",
    "recovered": "corrected",
    "abort": "abort",
    "N/A": "N/A",
}


def is_dataset_root(dataset_path: str | Path) -> bool:
    if isinstance(dataset_path, str):
        dataset_path = Path(dataset_path)
    return (dataset_path / "meta").exists() and (dataset_path / "data").exists()


def get_episode_quality(skill_quality_list: List[str]) -> str:
    """
    Determine the overall episode quality from a list of skill qualities.
    1. If all are 'smooth', return 'smooth'.
    2. If 'smooth' or 'corrected' exists but not all, return 'corrected'.
    3. If 'N/A' exists, return 'N/A'.
    4. If 'fail' exists, return 'fail'.
    5. If only 'abort' exists, return 'abort'.
    """
    if not skill_quality_list:
        return "N/A"
    unique_qualities = set(skill_quality_list)

    # 5. If only 'abort' exists, return 'abort'.
    if unique_qualities == {"abort"}:
        return "abort"
    elif unique_qualities == {"smooth"}:
        return "smooth"
    # 4. If 'fail' exists, return 'fail'.
    elif "N/A" in unique_qualities:
        return "N/A"
    elif "smooth" in unique_qualities or "corrected" in unique_qualities:
        return "corrected"
    elif "fail" in unique_qualities:
        return "fail"
    else:
        raise ValueError(f"Invalid skill quality list: {skill_quality_list}")


def convert_dataset_frame_labels(dataset_path: str) -> bool:
    if not is_dataset_root(dataset_path):
        return False
    dataset_path = Path(dataset_path)
    episodes_path = dataset_path / "meta" / "episodes.jsonl"
    episodes_backup_path = dataset_path / "meta" / "episodes_bkp.jsonl"
    episodes = load_jsonlines(episodes_path)
    # Create a backup of the episodes
    write_jsonlines(episodes, episodes_backup_path)

    dataset_convention = None
    for episode_idx, episode in enumerate(episodes):
        if "frame_labels" in episode:
            continue
        if (
            "breakpoints" in episode
            and "skill_sequence" in episode
            and "task_status" in episode
        ):
            if dataset_convention is None:
                dataset_convention = "skill"
            assert dataset_convention == "skill"
            breakpoints = episode.pop("breakpoints")
            skill_sequence = episode.pop("skill_sequence")
            old_task_status = episode.pop("task_status")

            remapped_quality_list = [
                TASK_STATUS_MAP[status] for status in old_task_status
            ]
            episode["frame_labels"] = {
                "skill": {
                    "skill_sequence": skill_sequence,
                    "skill_quality": remapped_quality_list,
                    "breakpoints": breakpoints,
                }
            }
            # Determine the quality of the episode
            # If all episodes are smooth, the quality is smooth
            # If there is one N/A, the quality is N/A
            # Else, the quality is corrected.
            if (
                len(breakpoints) + 1 != len(skill_sequence)
                or len(breakpoints) + 1 != len(old_task_status)
                or len(skill_sequence) != len(old_task_status)
            ):
                # invalid episode, mark as abort.
                episode["quality"] = "abort"
            else:
                episode["quality"] = get_episode_quality(remapped_quality_list)
        elif "skill_sequence" not in episode:
            if dataset_convention is None:
                dataset_convention = "task"
            if dataset_convention != "task":
                episode["quality"] = "abort"
            else:
                quality = TASK_STATUS_MAP[episode.pop("task_status", "abort")]
                episode["quality"] = quality
            episode["frame_labels"] = {
                "skill": {
                    "skill_sequence": [],
                    "skill_quality": [episode["quality"]],
                    "breakpoints": [],
                }
            }
        else:
            print(f"Unsupport dataset format: {dataset_path}, skipping...")
            return False
    # print(f"Converted {dataset_path}: episodes {episodes}")
    write_jsonlines(episodes, episodes_path)
    return True


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset_root", type=str, default="/scratch/hsy/datasets/package_glasses")
    args = parser.parse_args()
    dataset_root = args.dataset_root
    # Use DFS to find all the dataset in the dataset root using is_dataset_root.
    # If a folder is a dataset, add to dataset_path_list and stop.
    # If not, continue to deeper folder.
    dataset_path_list = []

    def dfs(folder_path: Path):
        if is_dataset_root(folder_path):
            dataset_path_list.append(
                str(folder_path.absolute())
            )  # Append str instead of Path
            return
        for child in folder_path.iterdir():
            if child.is_dir():
                dfs(child)

    dfs(Path(dataset_root))
    print(f"Found {len(dataset_path_list)} datasets: {dataset_path_list}")
    for dataset_path in dataset_path_list:
        convert_dataset_frame_labels(dataset_path)
