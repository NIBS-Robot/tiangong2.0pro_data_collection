#!/usr/bin/env python
from dora import Node
import rerun as rr
import os
import numpy as np
# import cv2
# from robot_common.utils.utils_fn import force_getenv


class RerunCameraVisNode:
    """Camera visualization node using Rerun

    Usage:
        - include it in the graph.yaml file
        - give it all the image inputs you want
        - optionally add a stop input to exit the node
    """

    def __init__(
        self,
        dashboard_name: str,
        recording_id: str | None = None,
    ):
        """Initialize the RerunCameraVisNode.

        Args:
            dashboard_name (str): Name of the Rerun dashboard.
            recording_id (str, optional): Recording ID for the Rerun dashboard. Defaults to None.
        """
        # Initialize rerun
        rr.init(dashboard_name, recording_id=recording_id)

        # only spawn if recording_id is not provided
        if recording_id is None:
            rr.spawn(memory_limit="10%")
        else:
            rr.connect_grpc()
        self.node = Node()

    def process_image(self, image: np.ndarray, metadata: dict) -> np.ndarray:
        """Process and reshape image data based on metadata.

        Args:
            image: Raw image data as numpy array
            metadata: Image metadata containing shape information

        Returns:
            Processed image as numpy array
        """
        shape = np.array(metadata["shape"])
        # Handle different frame formats
        image = image.reshape(shape)
        if len(image.shape) == 2:  # Grayscale
            image = np.repeat(image[..., np.newaxis], 3, axis=-1)  # Convert to RGB
        elif len(image.shape) == 3:
            if image.shape[0] in [1, 3, 4]:  # Channels first
                image = np.transpose(image, (1, 2, 0))
            if image.shape[-1] == 1:  # Single channel
                image = np.repeat(image, 3, axis=-1)  # Convert to RGB
            elif image.shape[-1] > 4:  # Too many channels
                image = image[..., :3]  # Take first 3 channels
        else:
            raise ValueError(f"Invalid frame dimensions: {image.shape}")

        # Ensure proper data type
        if image.dtype != np.uint8:
            if image.max() <= 1.0:
                image = (image * 255).astype(np.uint8)
            else:
                image = image.astype(np.uint8)

        return image

    def log_image(self, image: np.ndarray, metadata: dict, camera_name: str) -> None:
        """Log processed image to Rerun.

        Args:
            image: Raw image data
            metadata: Image metadata
            camera_name: Name of the camera view
        """
        processed_image = self.process_image(image, metadata)
        rr.set_time("frame_nr", sequence=0)
        rr.log(f"camera/{camera_name}", rr.Image(processed_image))

    def run(self) -> None:
        for event in self.node:
            if event["type"] != "INPUT":
                continue

            # Handle any image input
            # TODO: this is a hack to handle the image input. Should we add data type to the event?
            if (
                event["id"].endswith("image")
                or event["metadata"].get("shape") is not None
            ):
                self.log_image(
                    event["value"].to_numpy(), event["metadata"], event["id"]
                )
            elif event["id"] == "stop":
                print("[Server] Exit server dora node.")
                break


if __name__ == "__main__":
    node = RerunCameraVisNode(
        dashboard_name=os.getenv("DASHBOARD_NAME", "camera_views"),
        recording_id=os.getenv("RECORDING_ID", None),
    )
    node.run()
