"""
Work as a placeholder in the dataflow graph.
"""
from robot_common.dora_nodes.base_node import DoraNode


class NullNode(DoraNode):
    def __init__(self):
        super().__init__()


def main():
    node = NullNode()
    node.run()


if __name__ == "__main__":
    main()