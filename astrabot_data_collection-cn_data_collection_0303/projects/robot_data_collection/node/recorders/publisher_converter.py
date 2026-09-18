"""
Convert data from recorder to publisher attributes.
"""

from dora import Node
import pyarrow as pa


def main():
    node = Node()
    for event in node:
        if event["type"] != "INPUT":
            continue

        dora_id = event["id"]
        if dora_id == "episode_status":
            episode_status: bool = event["value"][0].as_py()
            node.send_output(
                "publisher_attribute", pa.array([{"recording": episode_status}])
            )
