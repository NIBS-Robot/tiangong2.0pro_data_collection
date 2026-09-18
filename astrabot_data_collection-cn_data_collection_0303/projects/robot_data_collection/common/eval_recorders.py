from robot_data_collection.common.dataset_recorders import LeRobotDatasetRecorder

class LeRobotEvalDatasetRecorder(LeRobotDatasetRecorder):
    def __init__(self, *args, **kwargs):
        # Extract eval-only kwargs before calling base class
        model_name = kwargs.pop("model_name", "N/A")
        super().__init__(*args, **kwargs)
        self.model_name = model_name

    def set_model_name(self, model_name: str):
        self.model_name = model_name
        self.data_collection_instruction = f"Model name updated to {model_name}"

    def save_episode(self, quality: str):
        # Call parent save_episode which will use the updated additional_metadata
        super().save_episode(quality,add_meta={"model_name": self.model_name})