# import numpy as np
import rerun as rr
import pyarrow as pa
from dora import Node

class RerunBaseNode:
    def __init__(self, dashboard_name: str, recording_id: str, data_name: str):
        rr.init(dashboard_name, recording_id=recording_id, spawn=True)
        self.idx = 0
        self.name = data_name
        self.node = Node()
        
    def run(self):
        """
        Abstract method to be implemented by child classes.
        This method should handle the dora data stream and visualize it.
        """
        raise NotImplementedError("Subclasses must implement run()")
    
    def log_data(self, idx: int, data: pa.Array, metadata: pa.Array):
        """
        Abstract method to be implemented by child classes.
        Logs data to Rerun visualization.

        Args:
            idx (int): Index or timestamp for the data point
            data (np.ndarray): Data to be visualized
            name (str): Name identifier for the data
        """
        raise NotImplementedError("Subclasses must implement log_data()")