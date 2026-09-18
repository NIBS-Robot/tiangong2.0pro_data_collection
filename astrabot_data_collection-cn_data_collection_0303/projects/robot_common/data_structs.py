"""
Author: Si-Yuan Huang siyuan.huang@quantgroup.com
Date: 2025-02-11 11:23:08
LastEditors: Si-Yuan Huang siyuan.huang@quantgroup.com
LastEditTime: 2025-03-11 17:43:30
FilePath: /code/policy_learning_pipline/robot_learning/common/data_structs.py
Description:
1. This file includes all the data structures for the policy, including:
    - Observation
    - Action, with multiple representations and action processing methods.
    - PolicyFeatureMeta
"""
import torch
import numpy as np

from robot_common.data_types import (
    FeatureType,
    PoseControlRepr,
    RotationRepr,
    ActionType,
    ActionRelativity,
)
from robot_common.utils.action_util import (
    get_linear_interp,
    get_rotation_slerp,
)
from dataclasses import dataclass, asdict, field
from typing import Union, Any, Dict, List, Tuple

from robot_common.utils.transform_util import Transform, rotation_to_rep


@dataclass
class DictStruct:
    """
    Enables key indexing to the dataclass.
    """
    def __getitem__(self, key: str) -> Any:
        return getattr(self, key)

    def __setitem__(self, key: str, value: Any) -> None:
        setattr(self, key, value)

    def get(self, key: str, default: Any = None) -> Any:
        return getattr(self, key, default)

    def as_dict(self) -> Dict[str, Any]:
        return asdict(self)

    def keys(self) -> List[str]:
        return list(self.__dict__.keys())

    def values(self) -> List[Any]:
        return list(self.__dict__.values())

    def items(self) -> List[Tuple[str, Any]]:
        return list(self.__dict__.items())



# ================================ Observation Representations =================================
@dataclass
class ObservationDict(DictStruct):
    """
    A batch of Observation as the input to the policy.
    TODO: Not in use but we should think of using this.
    """
    # image: Optional[Dict[str, np.ndarray] | Dict[str, torch.Tensor]] = None
    # state: Optional[Dict[str, np.ndarray] | Dict[str, torch.Tensor]] = None
    # action: Optional[Dict[str, np.ndarray] | Dict[str, torch.Tensor]] = None
    # prompt: Optional[Dict[str, np.ndarray] | Dict[str, torch.Tensor]] = None


# ================================ Model_output Structs =================================
@dataclass
class ActionPredictionOutput(DictStruct):
    """
    Model output struct for the policy.
    """
    action: torch.Tensor
    # NOTE: Experimental.
    # The ideal here is that the output repr of the action can be get here.
    rep: PoseControlRepr | None = None
    rep_kwargs: Dict[str, Any] = field(default_factory=dict)

# ================================ Feature Structs =================================
@dataclass
class PolicyFeatureMeta(DictStruct):
    """
    Feature meta struct for the policy.
    """
    shape: tuple[int, ...] = None
    dtype: FeatureType | ActionType | str = None
    fps: int | None = None
    rep: RotationRepr | PoseControlRepr | None = None  # TODO: Deprecate this.
    rep_kwargs: Dict[str, Any] | None = None
    # This means that the feature is a composite of other features, usually for action/state.
    # This is also used by normalizer to create a composite normalizer.
    compose: Dict[str, "PolicyFeatureMeta"] | None = None


# @dataclass
# class PolicyFeatureMetaDict(DictStruct):
#     """
#     A dictionary of policy feature meta.
#     """

#     def __init__(self, **kwargs):
#         for key, value in kwargs.items():
#             self[key] = value

#     @property
#     def action_repr(self) -> PoseControlRepr | None:
#         for key, value in self.items():
#             if isinstance(value., ):
#         return None

#     @property
#     def action_dim(self) -> int:
    

# ================================ Action Structs =================================
# Handles the conversion between different action representations.
@dataclass
class BaseAction:
    """
    Base class for all actions.
    """

    @classmethod
    def from_rep(cls, action: Union[np.ndarray, list], **kwargs) -> "BaseAction":
        """
        Call this method to convert action from array representation to Action class.
        Defaults to save the action as a numpy array.
        """
        raise NotImplementedError("Subclass must implement this method.")

    def to_rep(self, **kwargs) -> np.ndarray:
        """
        Call this method to convert Action class to array representation.
        defaults to return the aciton.value
        """
        raise NotImplementedError("Subclass must implement this method.")

    def interpolate(self, interpolation_num: int) -> List[np.ndarray]:
        raise NotImplementedError("Subclass must implement this method.")


@dataclass
class GripperAction(BaseAction):
    """
    Class for gripper action in [0, 1];
    Including gripper configs for 3_pts conversion.
    """
    position: np.ndarray  # (1,) or (Ta, 1)
    # For 3_pts / 4pts conversion.
    gripper_width: float = None
    tcp_offset: float = None
    gripper_width_offset_scale: float = None

    @classmethod
    def from_rep(cls, action: Union[np.ndarray, list], **kwargs) -> "GripperAction":
        return cls(position=np.array(action), **kwargs)

    def to_rep(self, **kwargs) -> np.ndarray:
        return self.position

    def interpolate(self, interpolation_num: int) -> List[np.ndarray]:
        """
        Interpolate the gripper position.
        TODO: This is not implemented yet.
        """
        raise NotImplementedError("Subclass must implement this method.")


@dataclass
class DexAction(BaseAction):
    """
    What if we use dex hand one day.
    """
    pass


@dataclass
class PoseGripperAction(BaseAction):
    pose: Transform
    eef: Union[GripperAction, DexAction]
    # For recovering the original action to the original representation.
    rep: PoseControlRepr | None = None
    rep_kwargs: Dict[str, Any] | None = None

    @classmethod
    def from_rep(
        cls, action: np.ndarray, *, from_rep: Union[str, PoseControlRepr], **kwargs
    ) -> "PoseGripperAction":
        """Assume gripper position is always the last element of the action.

        Args:
            from_rep (str): in [euler, rotation_6d, 3_pts, quat]
            kwargs: additional kwargs for the conversion.
                - kwargs specific to RotationRepr.EULER:
                    - seq (str, optional): convention for euler angles.
                        None for quat and matrix. Defaults to None.
                    - degrees (bool, optional): Whether euler angles are in degrees.
                        Defaults to None.
                    - euler_in_rpy (bool, optional): Whether euler angles in the arrary
                        are in rpy order. Defaults to True.
                        - If True, the transform should be in [x, y, z, X, Y, Z] order.
                        - If False, the rotation should match the seq order.
                        - E.g. for seq="ZYX", the transform should be in [x, y, z, Z, Y, X] order.
                - kwargs specific to RotationRepr.POINTS_3:
                    - gripper_scale: float
                    - tcp_offset: float
                    - gripper_offset_scale: float
        """
        # Do not support matrix representation for now.
        assert from_rep != "matrix", "Do not support matrix representation for now."
        # print("creating the action instance from rep: ", from_rep)
        match from_rep:
            # case PoseControlRepr.POINTS_3:
            #     # TODO: Experimental repr for xarm.
            #     assert (
            #         action.shape[-1] == 9
            #     ), "action must be (n_action_steps, 9) for 3_pts"
            #     # a transform determined by three points in Euclidean space.
            #     pt_1 = action[..., 0:3]  # ee_pos
            #     pt_2 = action[..., 3:6]  # gripper_right
            #     pt_3 = action[..., 6:9]  # gripper_left
            #     tfs = Transform.look_at_ee(
            #         ee_pos=pt_1,
            #         center=(pt_2 + pt_3) / 2, y=pt_2 - pt_3
            #     )  # Tranform class
            #     # Clip gripper position to [0, 1]
            #     eef_action = GripperAction(
            #         position=np.clip(
            #             1.0 + kwargs["gripper_width_offset_scale"] - np.linalg.norm(pt_2 - pt_3, axis=-1, keepdims=True) / kwargs["gripper_width"],
            #             0,
            #             1,
            #         ),
            #         gripper_width=kwargs["gripper_width"],
            #         tcp_offset=kwargs["tcp_offset"],
            #         gripper_width_offset_scale=kwargs["gripper_width_offset_scale"],
            #     )
            case PoseControlRepr.POINTS_4:
                assert action.shape[-1] == 12, "action must be (n_action_steps, 12) for 4_pts"
                pt_ee = action[..., :3]
                pt_r = action[..., 3:6]
                pt_l = action[..., 6:9]
                pt_gripper = action[..., 9:12]
                tfs = Transform.look_at_ee(
                    ee_pos=pt_ee,
                    center=(pt_r + pt_l) / 2, y=pt_r - pt_l
                )
                gripper_position = np.clip(
                    1.0 + kwargs["gripper_width_offset_scale"]
                    - np.linalg.norm(pt_gripper - pt_ee, axis=-1, keepdims=True) / kwargs["gripper_width"],
                    0,
                    1,
                )
                # print("gripper_position: ", gripper_position)
                eef_action = GripperAction(
                    position=gripper_position,
                    # TODO: Are these kwargs needed to be stored in the action itself?
                    # Maybe, as we may need to create an aciton instance for action and manipulate them before converting back.
                    gripper_width=kwargs["gripper_width"],
                    tcp_offset=kwargs["tcp_offset"],
                    gripper_width_offset_scale=kwargs["gripper_width_offset_scale"],
                )
            case PoseControlRepr.POINTS_5:
                pt_ree = action[..., :3]
                pt_lee = action[..., 3:6]
                pt_r = action[..., 6:9]
                pt_l = action[..., 9:12]
                pt_gripper = action[..., 12:15]

                pt_ee = (pt_lee + pt_ree) / 2
                r_center = (pt_ree + pt_r) / 2
                l_center = (pt_lee + pt_l) / 2
                center = (r_center + l_center) / 2

                tfs = Transform.look_at_ee(
                    ee_pos=pt_ee,  # middle point of ee left and right
                    center=center, y=r_center - l_center
                )
                gripper_position = np.clip(
                    1.0 + kwargs["gripper_width_offset_scale"]
                    - np.linalg.norm(pt_gripper - center, axis=-1, keepdims=True)
                    / kwargs["gripper_width"],
                    0,
                    1,
                )
                # print("gripper_position: ", gripper_position)
                eef_action = GripperAction(
                    position=gripper_position,
                    # TODO: Are these kwargs needed to be stored in the action itself?
                    # Maybe, as we may need to create an aciton instance for action and manipulate them before converting back.
                    gripper_width=kwargs["gripper_width"],
                    tcp_offset=kwargs["tcp_offset"],
                    gripper_width_offset_scale=kwargs["gripper_width_offset_scale"],
                )
            case _:
                tfs = Transform.from_rep(
                    action[..., :-1], from_rep=from_rep, **kwargs
                )  # Tranform class
                eef_action = GripperAction(
                    position=action[..., -1:],
                )
        # Set action attributes.
        return cls(
            pose=tfs,
            eef=eef_action,
            rep=from_rep,
            rep_kwargs=kwargs,
        )

    def to_rep(
        self,
        to_rep: Union[str, PoseControlRepr],
        # seq: str="ZYX",
        # degrees: bool=False,
        # euler_in_rpy: bool=True,
        **kwargs,
    ) -> np.ndarray:
        """
        Convert to the desired representation.

        Note: Gripper position 0 means the gripper is open; 1 means the gripper is closed.

        kwargs specific to RotationRepr.EULER:
                seq (str, optional): convention for euler angles.
                    None for quat and matrix. Defaults to None.
                degrees (bool, optional): Whether euler angles are in degrees. Defaults to None.
                euler_in_rpy (bool, optional): Whether euler angles in the arrary are in rpy order. Defaults to True.
                    If True, the transform should be in [x, y, z, X, Y, Z] order.
                    If False, the rotation should match the seq order.
                    E.g. for seq="ZYX", the transform should be in [x, y, z, Z, Y, X] order.
            kwargs specific to RotationRepr.POINTS_3:
                gripper_scale: float
                tcp_offset: float
                gripper_offset_scale: float
        """
        match to_rep:
            # case PoseControlRepr.POINTS_3:
            #     tcp_offset = kwargs["tcp_offset"]
            #     gripper_width = kwargs["gripper_width"]
            #     gripper_width_offset_scale = kwargs["gripper_width_offset_scale"]
            #     # TODO: Hardcoded for xarm.
            #     # assert self.gripper_scale is not None and self.tcp_offset is not None,\
            #     #   "Gripper scale and tcp offset must be set."
            #     pt_ee = self.pose.translation
            #     gripper_r_in_ee_frame = np.zeros_like(
            #         self.eef.position
            #     ).repeat(3, axis=-1)  # (Ta, 3)
            #     # gripper_offset_scale is to avoid the distance between the two grippers becomes zero,
            #     # leading to the gripper rotation being too sensitive.
            #     gripper_r_in_ee_frame[..., [1]] = (
            #         gripper_width / 2 * (
            #             1.0 - self.eef.position + gripper_width_offset_scale
            #         )
            #     )
            #     gripper_r_in_ee_frame[..., 2] = tcp_offset
            #     pt_gripper_r = self.pose.transform_point(
            #         gripper_r_in_ee_frame
            #     )  # Right gripper in world frame
            #     gripper_r_in_ee_frame[..., 1] *= -1
            #     pt_gripper_l = self.pose.transform_point(
            #         gripper_r_in_ee_frame
            #     )  # Left gripper in world frame
            #     return np.concatenate(
            #         [pt_ee, pt_gripper_r, pt_gripper_l],
            #         axis=-1,
            #         dtype=np.float32
            #     )
            case PoseControlRepr.POINTS_4:
                # assert self.gripper_scale is not None and self.tcp_offset is not None,\
                #   "Gripper scale and tcp offset must be set."
                # TODO: Test this implementation.
                tcp_offset = kwargs["tcp_offset"]
                gripper_width = kwargs["gripper_width"]
                gripper_width_offset_scale = kwargs["gripper_width_offset_scale"]
                # TODO: This way of getting kwargs is confusing.
                pt_ee = self.pose.translation
                pt_r_in_ee_frame = np.zeros_like(self.eef.position).repeat(3, axis=-1)
                # gripper_offset_scale is to avoid the distance between the two grippers becomes zero,
                # leading to the gripper rotation being too sensitive.
                pt_r_in_ee_frame[..., 1] = gripper_width / 2
                pt_r_in_ee_frame[..., 2] = tcp_offset
                pt_r = self.pose.transform_point(pt_r_in_ee_frame)  # Right gripper in world frame
                pt_r_in_ee_frame[..., 1] *= -1
                pt_l = self.pose.transform_point(pt_r_in_ee_frame)  # Left gripper in world frame
                # The fourth point is the antipodal point of the right gripper.
                pt_gripper_in_ee_frame = np.zeros_like(self.eef.position).repeat(3, axis=-1)
                pt_gripper_in_ee_frame[..., [0]] = (
                    (1.0 - self.eef.position + gripper_width_offset_scale)
                    * (gripper_width)
                )
                pt_gripper = self.pose.transform_point(pt_gripper_in_ee_frame)
                return np.concatenate(
                    [pt_ee, pt_r, pt_l, pt_gripper],
                    axis=-1,
                    dtype=np.float32
                )
            case PoseControlRepr.POINTS_5:
                # assert self.gripper_scale is not None and self.tcp_offset is not None,\
                #   "Gripper scale and tcp offset must be set."
                # TODO: Test this implementation.
                tcp_offset = kwargs["tcp_offset"]
                gripper_width = kwargs["gripper_width"]
                gripper_width_offset_scale = kwargs["gripper_width_offset_scale"]
                # TODO: This way of getting kwargs is confusing.
                # pt_ee = self.pose.translation

                pt_ree_in_ee_frame = np.zeros_like(self.eef.position).repeat(3, axis=-1)
                pt_ree_in_ee_frame[..., 1] = gripper_width / 2
                pt_ree = self.pose.transform_point(pt_ree_in_ee_frame)
                pt_ree_in_ee_frame[..., 1] *= -1
                pt_lee = self.pose.transform_point(pt_ree_in_ee_frame)
                pt_r_in_ee_frame = np.zeros_like(self.eef.position).repeat(3, axis=-1)
                # gripper_offset_scale is to avoid the distance between the two grippers becomes zero,
                # leading to the gripper rotation being too sensitive.
                pt_r_in_ee_frame[..., 1] = gripper_width / 2
                pt_r_in_ee_frame[..., 2] = tcp_offset
                pt_r = self.pose.transform_point(
                    pt_r_in_ee_frame
                )  # Right gripper in world frame
                pt_r_in_ee_frame[..., 1] *= -1
                pt_l = self.pose.transform_point(pt_r_in_ee_frame)  # Left gripper in world frame
                # The fourth point is the antipodal point of the right gripper.
                pt_gripper_in_ee_frame = np.zeros_like(self.eef.position).repeat(3, axis=-1)
                
                pt_gripper_in_ee_frame[..., [0]] = (
                    (1.0 - self.eef.position + gripper_width_offset_scale)
                    * (gripper_width)
                )
                pt_gripper_in_ee_frame[..., 2] = tcp_offset / 2
                pt_gripper = self.pose.transform_point(pt_gripper_in_ee_frame)
                return np.concatenate(
                    [pt_ree, pt_lee, pt_r, pt_l, pt_gripper],
                    axis=-1,
                    dtype=np.float32
                )
            case _:
                pose_rep = self.pose.to_rep(to_rep, **kwargs)
                eef_rep = self.eef.to_rep(**kwargs)
                # print(pose_rep.shape)
                return np.concatenate(
                    [pose_rep, eef_rep],
                    axis=-1,
                    dtype=np.float32
                )

    @classmethod
    def convert(
        cls,
        action: np.ndarray,
        *,
        from_rep: Union[str, PoseControlRepr],
        to_rep: Union[str, PoseControlRepr],
        from_kwargs: Dict = {},
        to_kwargs: Dict = {},
        **kwargs,  # TODO: deprecate this
    ) -> np.ndarray:
        """
        Conversion between action representations: [euler, rotation_6d, 3_pts, quaternion].
        For euler, rotation_6d, quaternion, assume the action is in the order of [translation, rotation, gripper_position].
        For 3_pts, assume the action is in the order of [pt1_xyz, pt2_xyz, pt3_xyz].

        - Get relative action during training: action.to_relative(parent_transform).to_rep(to_rep)
        - Get absolute action during deployment: action.to_absolute(parent_transform).to_rep(to_rep)
        - Recover abs action, interpolate and convert to numpy:
            action.to_absolute(parent_transform).interpolate(interpolation_num).to_rep(to_rep)

        Args:
            action (np.ndarray): _description_
            from_rep (str): _description_
            to_rep (str): _description_
            kwargs specific to RotationRepr.EULER:
                seq (str, optional): convention for euler angles.
                    None for quat and matrix. Defaults to None.
                degrees (bool, optional): Whether euler angles are in degrees. Defaults to None.
                euler_in_rpy (bool, optional): Whether euler angles in the arrary are in rpy order. Defaults to True.
                    If True, the transform should be in [x, y, z, X, Y, Z] order.
                    If False, the rotation should match the seq order.
                    E.g. for seq="ZYX", the transform should be in [x, y, z, Z, Y, X] order.
            kwargs specific to RotationRepr.POINTS_3:
                gripper_scale: float
                tcp_offset: float
                gripper_offset_scale: float
        """
        return cls.from_rep(
            action, from_rep=from_rep, **from_kwargs, **kwargs  # TODO: deprecate this
        ).to_rep(
            to_rep=to_rep, **to_kwargs, **kwargs  # TODO: deprecate this
        )

    def convert_relativity(
        self, *, relativity: ActionRelativity | str, parent_transform: Transform
    ):
        """
        Convert the action to the desired relativity.
        """
        match relativity:
            case ActionRelativity.RELATIVE:
                self.to_relative(parent_transform)
            case ActionRelativity.ABSOLUTE:
                self.to_absolute(parent_transform)
            case _:
                raise ValueError(f"Invalid relativity: {relativity}")

    def to_relative(self, parent_transform: Transform):
        """
        *In place* conversion from absolute to relative action.
        """
        self.pose = self.pose.to_relative(parent_transform)
        # print(self.pose)

    def to_absolute(self, parent_transform: Transform):
        """
        In place conversion from relative to absolute action.
        """
        self.pose = self.pose.to_absolute(parent_transform)

    def interpolate(
        self,
        interpolation_num: int,
        inplace: bool = False,
        to_rep: Union[str, PoseControlRepr] | None = None,
        **kwargs,
    ) -> np.ndarray | None:
        """
        TODO(Refactor): Interpolate the action.
        """
        if inplace:
            raise NotImplementedError("Inplace interpolation is not implemented yet.")
        else:
            if to_rep is None:
                to_rep = self.rep
                rep_kwargs = self.rep_kwargs
            else:
                rep_kwargs = kwargs

            if to_rep == PoseControlRepr.POINTS_3 or to_rep == PoseControlRepr.POINTS_4:
                # TODO: This implementation cannot support 3pts representation.
                raise NotImplementedError("3pts and 4pts interpolation is not implemented yet.")

            original_action_steps = self.pose.num_steps
            key_times = np.linspace(0, 1, original_action_steps)
            interp_times = np.linspace(0, 1, interpolation_num)
            rot_slerp = get_rotation_slerp(key_times, self.pose.rotation)
            linear_interp = get_linear_interp(key_times, self.pose.translation, kind="linear")
            gripper_interp = get_linear_interp(key_times, self.eef.position, kind="previous")

            translation_interpolated = linear_interp(interp_times)  # (interpolation_num, 3)
            rotation_interpolated = rotation_to_rep(
                rot_slerp(interp_times), to_rep=to_rep, **rep_kwargs
            )  # The rotation is transformed to the desired representation (interpolation_num, rot_dim)
            
            gripper_interpolated = gripper_interp(interp_times)  # (interpolation_num, 1)

            action_interpolated = np.concatenate(
                [translation_interpolated, rotation_interpolated, gripper_interpolated],
                axis=-1,
            )
            return action_interpolated


@dataclass
class JointAction(BaseAction):
    """
    TODO: Implement this - treat as linear interpolation.
    """

    def __init__(
        self,
        joint_angles: np.ndarray,
        limits: np.ndarray | None = None,
    ):
        self.joint_angles = joint_angles
        self.limits = limits

    @classmethod
    def from_rep(cls, action: np.ndarray, limits: np.ndarray | None = None, **kwargs):
        return cls(
            joint_angles=action,
            limits=limits,
        )

    def to_rep(self, **kwargs):
        return self.joint_angles

    def interpolate(self, interpolation_num: int, inplace: bool = False, **kwargs):
        """
        TODO: This is not implemented yet.
        """
        if inplace:
            raise NotImplementedError("Inplace interpolation is not implemented yet.")
        else:
            linear_interp = get_linear_interp(
                np.linspace(0, 1, self.joint_angles.shape[0]),
                self.joint_angles,
                kind="linear",
            )
            return linear_interp(np.linspace(0, 1, interpolation_num))


# ================================ Action class factory =================================
def get_action_cls(action_type: ActionType) -> type[BaseAction]:
    match action_type:
        case ActionType.POSE_GRIPPER:
            return PoseGripperAction
        case ActionType.JOINT:
            return JointAction
        case _:
            raise ValueError(f"Unsupported action type: {action_type}")

# TODO: Composite these actions.
# @dataclass
# class DualArmAction(BaseAction):
#     arm_left: SingleArmAction
#     arm_right: SingleArmAction

#     @classmethod
#     def from_rep(cls, action: np.ndarray, **kwargs):
#         return cls(
#             **kwargs)

#     def from_dict(cls, action_dict: Dict, action_compose):
#         return cls(
#             **action_dict
#         )

#     def to_rep(self, to_rep, action_compose, **kwargs):
#         return

# # ================================ Action composition =================================
# @dataclass
# class JointAction(BaseAction):
#     value: np.ndarray
#     # joint_dim: int
#     # joint_name: list[str]

#     @classmethod
#     def from_rep(cls, action: np.ndarray, **kwargs):
#         return cls(
#             joint_cmd=action, # (T, J)
#             # joint_dim=action.shape[-1],
#             # joint_name=kwargs.get("joint_name", "")
#         )

# @dataclass
# class HeadAction(BaseAction):
#     pass


# @dataclass
# class WholeBodyAction(BaseAction):
#     arms: DualArmAction
#     waist: JointAction
#     head: HeadAction
#     base: BaseAction


# Deployment data structs
@dataclass
class DeployLatencyStats(DictStruct):
    """
    Statistics for the inference delay.

    NOTE: Measured in interpolated steps, as this comes from action buffer.
    """
    _inference_interval_in_steps: int  # d in RTC literature.
    _inference_delay_in_steps: int  # s in RTC literature.

    @property
    def inference_interval_in_steps(self):
        return self._inference_interval_in_steps

    @property
    def inference_delay_in_steps(self):
        return self._inference_delay_in_steps