# import numpy as np
import rerun as rr
import pyarrow as pa
from dora import Node

class RerunBaseNode:
    def __init__(self, name: str):
        rr.init(name, spawn=True)
        self.idx = 0
        self.name = name
        self.node = Node()
        
        
    def run(self):
        """
        Abstract method to be implemented by child classes.
        This method should handle the dora data stream and visualize it.
        """
        raise NotImplementedError("Subclasses must implement run()")
    
    def log_data(self, idx: int, data: pa.Array):
        """
        Abstract method to be implemented by child classes.
        Logs data to Rerun visualization.

        Args:
            idx (int): Index or timestamp for the data point
            data (np.ndarray): Data to be visualized
            name (str): Name identifier for the data
        """
        raise NotImplementedError("Subclasses must implement log_data()")