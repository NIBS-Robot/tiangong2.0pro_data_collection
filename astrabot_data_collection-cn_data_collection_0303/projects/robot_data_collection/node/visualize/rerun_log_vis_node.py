# from dora import Node
import pyarrow as pa
import rerun as rr
import numpy as np
import os
from rerun_base import RerunBaseNode

class RerunLogVisNode(RerunBaseNode):
    def __init__(self, name: str):
        super().__init__(name)
        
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
        rr.log(f"logs/{self.name}", rr.TextLog(data))

if __name__ == "__main__":
    node = RerunLogVisNode(name=os.getenv("LOG_NAME"))
    node.run()