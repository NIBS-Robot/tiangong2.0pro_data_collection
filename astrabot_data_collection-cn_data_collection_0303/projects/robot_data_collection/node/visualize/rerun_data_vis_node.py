# from dora import Node
import pyarrow as pa
import rerun as rr
import numpy as np
import os
from rerun_base import RerunBaseNode

class RerunDataVisNode(RerunBaseNode):
    def __init__(self, name: str, type: str):
        super().__init__(name)
        self.type = type
        
    def run(self):
        # rr.init("visualization", spawn=True)
        for event in self.node:
            if event["type"] == "INPUT":
                if event["id"] == "data":
                    data = event["value"]
                    self.log_data(self.idx, data)
                    self.idx += 1
            elif event["id"] == "stop":   
                print("[Server] Exit server dora node.")
                break

    def log_data(self, idx: int, data: pa.Array):
        rr.set_time_sequence("frame_idx", idx)
        data = np.array(data[0].as_py())
        for i, d in enumerate(data):
            if self.type == "plot":
                rr.log(f"data/{self.name}/{i}", rr.Scalar(d))
            elif self.type == "scatter":
                rr.log(f"data/{self.name}/{i}", rr.Points2D(d))
            else:
                raise ValueError(f"Invalid data type: {self.type}")
        
if __name__ == "__main__":
    node = RerunDataVisNode(name=os.getenv("DATA_NAME"), type=os.getenv("DATA_TYPE"))
    node.run()