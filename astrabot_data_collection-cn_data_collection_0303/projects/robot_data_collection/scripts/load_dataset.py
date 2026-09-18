from robot_data_collection.dataset.lerobot_dataset_manager import LeRobotDatasetManager


if __name__ == "__main__":
    root = "/home/hsy/data"
    dataset = LeRobotDatasetManager(
        repo_id="dataset/unamed_dataset",
        root=root,
    )
    print(dataset)