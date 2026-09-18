from dora import Node
# import numpy as np
# import pyarrow as pa
# import random
# import string
import os
import rerun as rr

class RerunFakeDataPublisher():
    def __init__(self, name: str, id: str):
        self.name = name
        self.id = id
        rr.init(self.name, recording_id=self.id, spawn=True)
        
    def run(self):
        self.node = Node()
        for event in self.node:
            if event["type"] == "INPUT":
                if event["id"] == "stop":
                    print("[Server] Exit server dora node.")
                    rr.shutdown()
                    break

        
if __name__ == "__main__":
    node = RerunFakeDataPublisher(
        name=os.getenv("DASHBOARD_NAME"), 
        id=os.getenv("RECORDING_ID")
    )
    node.run()