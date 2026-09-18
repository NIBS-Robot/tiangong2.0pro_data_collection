"""
Test skill_index functionality in the recorder system.
This test verifies that:
1. skill_index is properly added to frames
2. skill_index is correctly saved in the dataset
3. skill_index changes are tracked correctly during data collection
"""

# import os
import numpy as np
from pathlib import Path
# import yaml
# import shutil

from robot_learning.dataset.lerobot_dataset_manager import LeRobotDatasetManager
from robot_common.dora_nodes.data_buffer.shared_memory.data_ring_buffer import (
    MultiDataRingBuffer,
)
from robot_common.dora_nodes.sensors.obs_buffer_node import parse_buffer_features
from robot_common.skills.skill_metadata import (
    SkillMetadata,
    MultiSkillWrapper,
)


def create_test_config():
    """Create a test dataset config"""
    return {
        "task": "test_task",
        "subtasks": ["pick", "place", "move"],
        "subtasks_descriptions": {
            "0": {
                "subtask_description": "Pick up the object",
                "operator": "pick",
                "target_objects": ["cube"],
                "goal_description": "Grasp the cube",
            },
            "1": {
                "subtask_description": "Place the object",
                "operator": "place",
                "target_objects": ["cube", "target_location"],
                "goal_description": "Place the cube at target location",
            },
            "2": {
                "subtask_description": "Move to position",
                "operator": "move",
                "target_objects": ["target_position"],
                "goal_description": "Move robot to target position",
            },
        },
        "skill_id": ["skill1.pick", "skill2.place", "skill3.move"],
        "skill_descriptions": ["Pick up object", "Place object", "Move to position"],
        "skill_initial_conditions": [
            "Object is visible",
            "Gripper is holding object",
            "Robot is in home position",
        ],
        "fps": 10,
        "use_videos": False,
        "robot_type": "test_robot",
        "repo_id": "test_repo",
        "features": {
            "observation_robot_state": {
                "dtype": "float32",
                "shape": [7],
                "names": None,
                "hz": 10,
            },
            "action": {"dtype": "float32", "shape": [7], "names": None, "hz": 10},
            "skill_id": {"dtype": "string", "shape": [1], "names": None, "hz": 10},
            "subtask_index": {"dtype": "int32", "shape": [1], "names": None, "hz": 10},
        },
    }


def create_initial_skill_yaml(skill_yaml_dir: Path):
    """Create initial skill metadata YAML file with basic skills"""
    # Create initial skills
    skills = {
        "skill1.pick": SkillMetadata(
            skill_id="skill1.pick",
            robot_type="test_robot",
            skill_description="Pick up object",
            initial_condition="Object is visible",
            metadata={"operator": "pick", "target_objects": ["cube"]},
        ),
        "skill2.place": SkillMetadata(
            skill_id="skill2.place",
            robot_type="test_robot",
            skill_description="Place object",
            initial_condition="Gripper is holding object",
            metadata={
                "operator": "place",
                "target_objects": ["cube", "target_location"],
            },
        ),
    }

    # Create initial multi-skill wrapper
    skill_wrapper = MultiSkillWrapper(
        robot_type="test_robot", skill_dict=skills, metadata={"task": "test_task"}
    )

    # Save to YAML
    yaml_path = skill_yaml_dir / "skills.yaml"
    skill_wrapper.to_yaml(yaml_path)
    return yaml_path


def add_new_skill_to_yaml(yaml_path: Path):
    """Load existing skills, add new ones, and save back to YAML"""
    # Load existing skills
    skill_wrapper = MultiSkillWrapper.create_from_yaml(yaml_path)

    # Add new skills
    new_skills = [
        SkillMetadata(
            skill_id="skill3.move",
            robot_type="test_robot",
            skill_description="Move to position",
            initial_condition="Robot is in home position",
            metadata={"operator": "move", "target_objects": ["target_position"]},
        ),
        SkillMetadata(
            skill_id="skill4.push",
            robot_type="test_robot",
            skill_description="Push object",
            initial_condition="Object is reachable",
            metadata={"operator": "push", "target_objects": ["cube", "direction"]},
        ),
    ]

    # Add each new skill to the wrapper
    for skill in new_skills:
        skill_wrapper.add_skill(skill)

    # Save updated skills back to YAML
    skill_wrapper.to_yaml(yaml_path)
    return skill_wrapper


def test_skill_index_recording():
    # Create a fixed directory for test data
    skill_yaml_dir = Path("test_skill_index_data")
    skill_yaml_dir.mkdir(exist_ok=True, parents=True)

    # Create initial skills YAML
    yaml_path = create_initial_skill_yaml(skill_yaml_dir)
    print("\nInitial skills created. Loading YAML to verify...")
    initial_skills = MultiSkillWrapper.create_from_yaml(yaml_path)
    print("Initial skills:")
    for skill_id, skill in initial_skills.skill_dict.items():
        print(f"\nSkill: {skill_id}")
        print(f"  Description: {skill.skill_description}")

    # Add new skills
    print("\nAdding new skills...")
    updated_skills = add_new_skill_to_yaml(yaml_path)
    print("\nUpdated skills:")
    for skill_id, skill in updated_skills.skill_dict.items():
        print(f"\nSkill: {skill_id}")
        print(f"  Description: {skill.skill_description}")
        print(f"  Initial condition: {skill.initial_condition}")
        print(f"  Metadata: {skill.metadata}")

    # Use the updated skills for the test
    test_dir = skill_yaml_dir / "test_skill_index_data"
    config = create_test_config()
    config["skill_id"] = list(updated_skills.skill_dict.keys())
    config["skill_descriptions"] = [
        skill.skill_description for skill in updated_skills.skill_dict.values()
    ]
    config["skill_initial_conditions"] = [
        skill.initial_condition for skill in updated_skills.skill_dict.values()
    ]

    # Create dataset
    dataset = LeRobotDatasetManager.create(
        repo_id=config["repo_id"],
        fps=config["fps"],
        root=str(test_dir),
        use_videos=config["use_videos"],
        robot_type=config["robot_type"],
        features=config["features"],
    )

    # Setup buffer like in obs_buffer_node
    buffer_features, keys_to_convert = parse_buffer_features(
        config["features"], buffer_action=True
    )

    shared_obs_buffer = MultiDataRingBuffer(
        feature=buffer_features,
        obs_step=1,
        sample_fps=config["fps"],
        redundency_step=2,
        buffer_action=True,
        data_retrival_latency=0.001,
        flatten_data=True,
    )
    # print(buffer_features)
    # Simulate data collection with different skills
    n_frames_per_skill = 5
    # skill_index = 0

    print("\nStarting test data collection...")

    # Add frames for each skill
    for skill_idx in range(len(config["skill_id"])):
        print(f"\nCollecting frames for skill: {config['skill_id'][skill_idx]}")

        for frame_idx in range(n_frames_per_skill):
            # Create dummy observation data
            # robot_state = np.random.randn(7).astype(np.float32)
            # action = np.random.randn(7).astype(np.float32)
            skill_id = str(config["skill_id"][skill_idx])

            # Add to buffer (simulating obs_buffer_node behavior)
            # shared_obs_buffer.put(key="observation_robot_state", value=robot_state)
            # shared_obs_buffer.put(key="action", value=action)
            # shared_obs_buffer.put(key="skill_id", value=skill_id)
            # shared_obs_buffer.put(key="subtask_index", value=np.array([skill_idx], dtype=np.int32))

            # Get frame from buffer
            frame = shared_obs_buffer.get_last()
            frame["skill_id"] = skill_id
            frame["subtask_index"] = np.array([skill_idx], dtype=np.int32)
            # print(frame)
            # Add frame to dataset
            dataset.add_frame(frame)

            print(
                f"  Frame {frame_idx + 1}/{n_frames_per_skill} added with skill {skill_id}"
            )

    # Save episode
    print("\nSaving episode...")
    dataset.save_episode(
        task=config["task"],
        subtasks=config["subtasks"],
        encode_videos=False,
        additional_metadata={
            "task_status": "success",
            "collector_name": "test",
            "robot_name": "test_robot",
            "breakpoints": [],
        },
    )

    # Save skill metadata
    # dataset.meta.info["skill_id"] = config["skill_id"]
    # dataset.meta.info["skill_descriptions"] = config["skill_descriptions"]
    # dataset.meta.info["skill_initial_conditions"] = config["skill_initial_conditions"]
    dataset.meta.save_info()
    print("Available features:", dataset.features.keys())
    print("HF features:", dataset.hf_features)

    # Verify saved data
    print("\nVerifying saved data...")
    dataset = LeRobotDatasetManager(
        config["repo_id"], str(test_dir), local_files_only=True
    )

    # Check if all frames are saved
    total_frames = len(config["skill_id"]) * n_frames_per_skill
    assert len(dataset) == total_frames, (
        f"Expected {total_frames} frames, got {len(dataset)}"
    )

    # Check if skill_index and subtask_index are saved correctly
    for skill_idx, skill_id in enumerate(config["skill_id"]):
        start_idx = skill_idx * n_frames_per_skill
        end_idx = start_idx + n_frames_per_skill

        for frame_idx in range(start_idx, end_idx):
            frame = dataset[frame_idx]
            print(frame)
            assert frame["skill_id"] == skill_id, (
                f"Frame {frame_idx} has skill_id {frame['skill_id']}, expected {skill_id}"
            )
            assert frame["subtask_index"][0] == skill_idx, (
                f"Frame {frame_idx} has subtask_index {frame['subtask_index']}, expected {skill_idx}"
            )

    print("\nAll tests passed successfully!")
    print(f"Total frames: {len(dataset)}")
    print("Skill distribution:")
    for skill_id in config["skill_id"]:
        count = sum(
            1 for i in range(len(dataset)) if dataset[i]["skill_id"] == skill_id
        )
        print(f"  {skill_id}: {count} frames")
    print("\nSubtask distribution:")
    for subtask_idx, subtask in enumerate(config["subtasks"]):
        count = sum(
            1
            for i in range(len(dataset))
            if dataset[i]["subtask_index"][0] == subtask_idx
        )
        print(f"  {subtask}: {count} frames")
    print(f"\nTest data saved in: {test_dir.absolute()}")

    # Check available features

    # At the end of test_skill_index_recording()
    print("\nVerifying skill metadata...")
    loaded_skills = MultiSkillWrapper.create_from_yaml(skill_yaml_dir / "skills.yaml")
    assert loaded_skills.robot_type == "test_robot"
    assert len(loaded_skills.skill_dict) == len(config["skill_id"])
    for skill_id, skill in loaded_skills.skill_dict.items():
        print(f"\nSkill: {skill_id}")
        print(f"  Description: {skill.skill_description}")
        print(f"  Initial condition: {skill.initial_condition}")
        print(f"  Metadata: {skill.metadata}")


if __name__ == "__main__":
    test_skill_index_recording()
