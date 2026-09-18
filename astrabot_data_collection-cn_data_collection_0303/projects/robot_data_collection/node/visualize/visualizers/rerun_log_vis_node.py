# from dora import Node
import pyarrow as pa
import rerun as rr
# import numpy as np
import os
from rerun_base import RerunBaseNode

class RerunLogVisNode(RerunBaseNode):
    def __init__(self, dashboard_name: str, recording_id: str, data_name: str):
        super().__init__(dashboard_name, recording_id, data_name)
        
    def run(self):
        # rr.init("visualization", spawn=True)
        for event in self.node:
            if event["type"] == "INPUT":
                if event["id"] == "data":
                    data = event["value"]
                    metadata = event["metadata"]
                    self.log_data(self.idx, data, metadata)
                    self.idx += 1
            elif event["id"] == "stop":   
                print("[Server] Exit server dora node.")
                rr.shutdown()
                break

    def log_data(self, idx: int, data: pa.Array, metadata: pa.Array):
        rr.set_time_sequence("frame_idx", idx)
        data = data[0].as_py()
        rr.log(f"logs/{self.name}", rr.TextLog(data))

if __name__ == "__main__":
    node = RerunLogVisNode(
        dashboard_name=os.getenv("DASHBOARD_NAME"),
        recording_id=os.getenv("RECORDING_ID"),
        data_name=os.getenv("LOG_NAME")
    )
    node.run()