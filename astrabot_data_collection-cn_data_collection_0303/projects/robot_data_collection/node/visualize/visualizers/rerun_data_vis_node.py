# from dora import Node
import pyarrow as pa
import rerun as rr
import numpy as np
import os
from collections import deque
from rerun_base import RerunBaseNode

class RerunDataVisNode(RerunBaseNode):
    def __init__(self, dashboard_name: str, recording_id: str, data_name: str, type: str, window_size: int = 100):
        super().__init__(dashboard_name, recording_id, data_name)
        self.type = type 
        self.deque = deque(maxlen=int(window_size))       

    def run(self):
        # rr.init("visualization", spawn=True)
        for event in self.node:
            if event["type"] == "INPUT":
                if event["id"] == "data":
                    data = event["value"]
                    metadata = event["metadata"]
                    # self.deque.append((self.idx, data))
                    # for i in range(len(self.deque)):
                    #     self.log_data(i, self.deque[i], metadata)
                    self.log_data(self.idx, data, metadata)
                    self.idx += 1
            elif event["id"] == "stop":   
                print("[Server] Exit server dora node.")
                rr.shutdown()
                break

    def log_data(self, idx: int, data: pa.Array, metadata: pa.Array):
        rr.set_time_sequence("frame_idx", idx)
        data = np.array(data[0].as_py())
        data = data.reshape(metadata["shape"])
        # print(data.shape)
        for i, d in enumerate(data):
            if self.type == "plot":
                rr.log(f"data/{self.name}/{i}", rr.Scalar(d))
            # elif self.type == "scatter":
            #     # Create a 2D point with the index as the x-coordinate and the scalar value as the y-coordinate
            #     print(idx, type(d))
            #     d = np.array([[float(idx)], d]).reshape(-1, 2)
            #     rr.log(f"data/{self.name}/{i}", rr.Points2D(d))
            # else:
            #     raise ValueError(f"Invalid data type: {self.type}")
        
if __name__ == "__main__":
    node = RerunDataVisNode(dashboard_name=os.getenv("DASHBOARD_NAME"), 
                            recording_id=os.getenv("RECORDING_ID"), 
                            data_name=os.getenv("DATA_NAME"),
                            type=os.getenv("DATA_TYPE"),
                            window_size=os.getenv("WINDOW_SIZE"))
    node.run()