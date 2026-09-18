"""
Author: junhao.tu junhao.tu@astrabot.com
Date: 2025-08-07 11:08:42
LastEditors: junhao.tu junhao.tu@astrabot.com
LastEditTime: 2025-08-07 11:26:02
FilePath: /rndcode/projects/robot_data_collection/node/umi/umi_dataset_publisher_node.py
Description:

"""

import dora
import os
import pyarrow as pa
import pandas as pd
import numpy as np


def main():
    node = dora.Node()
    dataset_path = os.getenv("DATASET_PATH")
    if not os.path.exists(dataset_path):
        raise FileNotFoundError(f"Dataset path not found: {dataset_path}")

    df = pd.read_parquet(dataset_path, columns=["action_right"])
    np_array = np.stack(df["action_right"].values)

    i = 0
    for event in node:
        if event["type"] == "INPUT":
            dora_id = event["id"]
            if dora_id == "tick":
                node.send_output("umi_action", pa.array(np_array[i]))
                i += 1


if __name__ == "__main__":
    main()
