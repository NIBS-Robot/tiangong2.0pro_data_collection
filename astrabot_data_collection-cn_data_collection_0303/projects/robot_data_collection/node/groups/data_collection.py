#!/usr/bin/env python

from robot_runtime.dora import (
    NodeGroupChild,
    # GroupInput,
)
from robot_planning.nodes.simple_planning_node import SimplePlanningNodeConfig


class DataCollectionGroup(NodeGroupChild):
    """Data collection related nodes.

    Members:
        - planning
        - data_buffer
        - recorder
    """

    id: str = "data_collection"

    def _nodes(self):
        self.planning = SimplePlanningNodeConfig(
            id="planning",
            envs={
                "SKILL_CONFIG": "../config/xarm_dual/xarm_dual_final_packing.yaml",
                "SKILL_LIBRARY_PATH": "../../robot_common/skills/skill_library/xarm_dual",
            },
        )
        # self.
