# from dora import Node
import pyarrow as pa
import rerun as rr
import numpy as np
import os
from rerun_base import RerunBaseNode


class RerunImgVisNode(RerunBaseNode):
    def __init__(self, dashboard_name: str, recording_id: str, data_name: str):
        super().__init__(dashboard_name, recording_id, data_name)

    def run(self):
        # rr.init("visualization", spawn=True)
        for event in self.node:
            if event["type"] == "INPUT":
                if event["id"] == "data":
                    image = event["value"]
                    metadata = event["metadata"]  # shape info
                    self.log_data(self.idx, image, metadata)
                    self.idx += 1
            elif event["id"] == "stop":
                print("[Server] Exit server dora node.")
                rr.shutdown()
                break

    def log_data(self, idx: int, data: pa.Array, metadata: pa.Array):
        """Log video frame to rerun visualization.

        Args:
            frame_idx: Index of the frame in sequence
            frame: Image data as numpy array
            video_name: Name of the video stream
            timestamps: Optional timestamp array (currently unused)

        Raises:
            ValueError: If frame is None or has invalid dimensions
        """
        rr.set_time_sequence("frame_idx", idx)
        data = data.to_numpy()
        shape = np.array(metadata["shape"])
        # Handle different frame formats
        data = data.reshape(shape)
        if len(data.shape) == 2:  # Grayscale
            data = np.repeat(data[..., np.newaxis], 3, axis=-1)  # Convert to RGB
        elif len(data.shape) == 3:
            if data.shape[0] in [1, 3, 4]:  # Channels first
                data = np.transpose(data, (1, 2, 0))
            if data.shape[-1] == 1:  # Single channel
                data = np.repeat(data, 3, axis=-1)  # Convert to RGB
            elif data.shape[-1] > 4:  # Too many channels
                data = data[..., :3]  # Take first 3 channels
        else:
            raise ValueError(f"Invalid frame dimensions: {data.shape}")

        # Ensure proper data type
        if data.dtype != np.uint8:
            if data.max() <= 1.0:
                data = (data * 255).astype(np.uint8)
            else:
                data = data.astype(np.uint8)
        rr.log(f"images/{self.name}", rr.Image(data))


if __name__ == "__main__":
    node = RerunImgVisNode(
        dashboard_name=os.getenv("DASHBOARD_NAME"),
        recording_id=os.getenv("RECORDING_ID"),
        data_name=os.getenv("IMG_NAME"),
    )
    node.run()
