'''
Author: zhexin.shen jefferyshen1015@gmail.com
Date: 2025-11-03 16:56:38
LastEditors: zhexin.shen jefferyshen1015@gmail.com
LastEditTime: 2025-11-04 15:50:17
FilePath: /rndcode/projects/robot_data_collection/umi/dataset/node/umi/ik_solver_node.py
Description: 

'''
"""
Author: junhao.tu junhao.tu@astrabot.com
Date: 2025-11-03 11:00:00
LastEditors: junhao.tu junhao.tu@astrabot.com
LastEditTime: 2025-11-03 11:08:49
FilePath: /rndcode/projects/robot_data_collection/umi/dataset/node/umi/ik_solver_node.py
Description: IK solver node for UMI
"""

from robot_data_collection.umi.utils.ik_solver import IKSolver, IKSolverCfg
import pyarrow as pa
import dora
from loguru import logger


def main():
    node = dora.Node()

    cfg = IKSolverCfg(
        urdf_path="/home/qtus-szx/workspace/jinhong/rndcode/projects/robot_common/robot_setups/xarm/assets/urdf/xarm7.urdf",
        end_effector_link="link7",
        from_rep="quat",
        unit="mm",
    )
    solver = IKSolver.from_config(cfg)

    target_pose = None

    for event in node:
        if event["type"] == "INPUT":
            dora_id = event["id"]

            if dora_id == "target_pose":
                target_pose = event["value"].to_numpy()[:7]
                

            elif dora_id == "tick":
                if target_pose is None:
                    logger.warning("Received tick before target_pose, skipping")
                    continue

                q, converged = solver.single_ik(target_pose, cfg)

                if not converged:
                    logger.warning("IK solver did not converge")
                print(f"Joint angles: {q}")
                node.send_output("joint_angle", pa.array(q))
                node.send_output("ik_available", pa.array([converged]))


if __name__ == "__main__":
    main()
