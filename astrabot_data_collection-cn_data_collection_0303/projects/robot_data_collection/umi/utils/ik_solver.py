"""
Author: junhao.tu junhao.tu@astrabot.com
Date: 2025-10-29 19:43:23
LastEditors: junhao.tu junhao.tu@astrabot.com
LastEditTime: 2025-11-03 10:51:23
FilePath: /rndcode/projects/robot_data_collection/umi/utils/ik_solver.py
Description: IK class for generic arm
"""

import numpy as np
import pinocchio as pin
from loguru import logger
from dataclasses import dataclass
from robot_common.utils.transform_util import Rotation, Transform


@dataclass
class IKSolverCfg:
    """Configuration for IK solver"""

    urdf_path: str = ""
    end_effector_link: str = "link7"
    from_rep: str = "rotation_6d"
    unit: str = "mm"
    max_iterations: int = 1000
    num_retries: int = 5
    lr: float = 0.1
    lambda2: float = 1e-3
    trans_tol: float = 0.001
    rot_tol: float = np.deg2rad(0.1)


class IKSolver:
    """IK solver for generic arm"""

    def __init__(self, model: pin.Model, data: pin.Data, ee_frame_id: int):
        self.model = model
        self.data = data
        self.ee_frame_id = ee_frame_id

    @classmethod
    def from_config(cls, cfg: IKSolverCfg) -> "IKSolver":
        try:
            model = pin.buildModelFromUrdf(cfg.urdf_path)
            data = pin.Data(model)
            ee_frame_id = model.getFrameId(cfg.end_effector_link)
            return cls(model, data, ee_frame_id)
        except Exception as e:
            logger.error(f"Failed to build model from URDF: {e}")
            raise e

    def single_ik(
        self, target_pose: np.ndarray, cfg: IKSolverCfg
    ) -> tuple[np.ndarray, bool]:
        """Solve IK from neutral pose to target pose

        Args:
            target_pose: [x, y, z, rotation_6d] (9-dim array) - pose in rotation_6d format
            cfg: IKSolverCfg with solver parameters

        Returns:
            q: Joint configuration
            converged: Whether IK converged within tolerance
        """

        # Convert rotation_6d to SE3
        tf = Transform.from_rep(target_pose, from_rep=cfg.from_rep)
        if cfg.unit == "mm":
            translation = tf.translation / 1000.0
        elif cfg.unit == "m":
            translation = tf.translation
        else:
            raise ValueError(f"Invalid unit: {cfg.unit}")
        rot_matrix = tf.rotation.as_matrix()
        oMdes = pin.SE3(rot_matrix, translation)

        # Try multiple times with different initial configurations
        for retry in range(cfg.num_retries):
            if retry == 0:
                q = pin.neutral(self.model)
            else:
                # Random initialization for retries
                q = pin.randomConfiguration(self.model)

            # Ensure initial configuration respects joint limits
            q = np.clip(q, self.model.lowerPositionLimit, self.model.upperPositionLimit)

            # Damped least squares IK
            for i in range(cfg.max_iterations):
                pin.forwardKinematics(self.model, self.data, q)
                pin.updateFramePlacements(self.model, self.data)
                iMd = self.data.oMf[self.ee_frame_id].actInv(oMdes)
                err = pin.log(iMd).vector

                # Check convergence
                trans_err = np.linalg.norm(err[:3])
                rot_err = np.linalg.norm(err[3:])
                if trans_err < cfg.trans_tol and rot_err < cfg.rot_tol:
                    # Check if solution is within joint limits
                    if np.all(q >= self.model.lowerPositionLimit) and np.all(
                        q <= self.model.upperPositionLimit
                    ):
                        return q, True
                    else:
                        # Converged but violates joint limits - not a valid solution
                        break

                # Compute Jacobian and update
                J = pin.computeFrameJacobian(
                    self.model, self.data, q, self.ee_frame_id, pin.LOCAL
                )
                J = -np.dot(pin.Jlog6(iMd.inverse()), J)
                v = -J.T.dot(np.linalg.solve(J.dot(J.T) + cfg.lambda2 * np.eye(6), err))
                q_new = pin.integrate(self.model, q, v * cfg.lr)
                # Enforce joint limits
                q = np.clip(
                    q_new, self.model.lowerPositionLimit, self.model.upperPositionLimit
                )

                # If clipping occurred, the solution is hitting joint limits
                # Continue iterating to see if we can find a valid solution
                if not np.allclose(q, q_new, atol=1e-6):
                    # Joint limit violation - mark as hitting limits
                    pass

        return q, False

    def batch_ik(
        self, target_pose_list: list[np.ndarray], cfg: IKSolverCfg
    ) -> tuple[list[np.ndarray], list[bool]]:
        """Solve IK for a sequence of target poses using warm start

        Args:
            target_pose_list: List of [x, y, z, rotation_6d] poses (9-dim arrays)
            cfg: IKSolverCfg with solver parameters

        Returns:
            q_list: List of joint configurations
            converged_list: List of convergence status for each pose
        """
        q_list: list[np.ndarray] = []
        converged_list: list[bool] = []

        if not target_pose_list:
            return q_list, converged_list

        # Solve first pose from neutral configuration
        q_prev, converged = self.single_ik(target_pose_list[0], cfg)
        q_list.append(q_prev.copy())
        converged_list.append(converged)

        # Solve remaining poses using previous solution as warm start
        for target_pose in target_pose_list[1:]:
            # Convert rotation_6d to SE3
            tf = Transform.from_rep(target_pose, from_rep=cfg.from_rep)
            if cfg.unit == "mm":
                translation = tf.translation / 1000.0
            elif cfg.unit == "m":
                translation = tf.translation
            else:
                raise ValueError(f"Invalid unit: {cfg.unit}")
            rot_matrix = tf.rotation.as_matrix()
            oMdes = pin.SE3(rot_matrix, translation)

            # Use previous solution as warm start (already within limits)
            q = q_prev.copy()
            converged = False

            # Damped least squares IK with warm start
            for i in range(cfg.max_iterations):
                pin.forwardKinematics(self.model, self.data, q)
                pin.updateFramePlacements(self.model, self.data)
                iMd = self.data.oMf[self.ee_frame_id].actInv(oMdes)
                err = pin.log(iMd).vector

                # Check convergence
                trans_err = np.linalg.norm(err[:3])
                rot_err = np.linalg.norm(err[3:])
                if trans_err < cfg.trans_tol and rot_err < cfg.rot_tol:
                    # Check if solution is within joint limits
                    if np.all(q >= self.model.lowerPositionLimit) and np.all(
                        q <= self.model.upperPositionLimit
                    ):
                        converged = True
                        break
                    else:
                        # Converged but violates joint limits - not a valid solution
                        converged = False
                        break

                # Compute Jacobian and update
                J = pin.computeFrameJacobian(
                    self.model, self.data, q, self.ee_frame_id, pin.LOCAL
                )
                J = -np.dot(pin.Jlog6(iMd.inverse()), J)
                v = -J.T.dot(np.linalg.solve(J.dot(J.T) + cfg.lambda2 * np.eye(6), err))
                q_new = pin.integrate(self.model, q, v * cfg.lr)
                q = np.clip(
                    q_new, self.model.lowerPositionLimit, self.model.upperPositionLimit
                )

            q_list.append(q.copy())
            converged_list.append(converged)
            q_prev = q

        return q_list, converged_list


if __name__ == "__main__":
    cfg = IKSolverCfg(
        urdf_path="projects/robot_common/robot_setups/xarm/assets/urdf/xarm7.urdf",
        end_effector_link="link7",
    )
    solver = IKSolver.from_config(cfg)

    test_tf1 = Transform(
        rotation=Rotation.identity(),
        translation=np.array(
            [418.7293395996094, -162.4345245361328, 824.34368896484375]
        ),
    )
    test_tf2 = Transform(
        rotation=Rotation.identity(),
        translation=np.array([817.340576171875, -137.3197784423828, 410.46728515625]),
    )

    pose1 = test_tf1.to_rep(to_rep="rotation_6d")
    pose2 = test_tf2.to_rep(to_rep="rotation_6d")

    # test single ik
    q, converged = solver.single_ik(pose1, cfg)
    print(f"Single IK: converged={converged}")
    print(f"Joint angles: {q}")

    # test batch ik
    q_list, converged_list = solver.batch_ik([pose1, pose2], cfg)
    print(f"\nBatch IK: converged={converged_list}")
    print(f"Joint angles: {[q.tolist() for q in q_list]}")
