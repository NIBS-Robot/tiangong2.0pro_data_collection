"""Robot skill definitions"""

from pydantic import Field
from overrides import override
import pyarrow as pa

from robot_planning.skill.rpc.skill_rpc import (
    _SkillBase,
    DoraOutput,
    final_skill,
    SkillType,
)
from abc import abstractmethod


class _RobotSkillBase(_SkillBase):
    """Base class for robot skills"""

    skill_type: SkillType = "robot"

    class Request(_SkillBase.Request):
        """Request for the skill"""

        pass

    class Response(_SkillBase.Response):
        """Response for the skill"""

        success: bool = Field(description="Whether the execution was successful")

    @classmethod
    @abstractmethod
    async def execute(cls, request: Request) -> tuple[Response, list[DoraOutput]]:
        """Execute the skill"""
        raise NotImplementedError


class _VLASkillBase(_RobotSkillBase):
    """Base class for VLA skills"""

    @classmethod
    @abstractmethod
    def generate_prompt(cls, request: _RobotSkillBase.Request) -> str:
        """Generate a prompt for the skill"""
        raise NotImplementedError

    @classmethod
    @override(check_signature=False)
    async def execute(
        cls, request: _RobotSkillBase.Request
    ) -> tuple[_RobotSkillBase.Response, list[DoraOutput]]:
        """Execute the skill"""
        prompt = cls.generate_prompt(request)
        return cls.Response(success=True), [
            DoraOutput(output_name="vla_prompt", data=pa.array([prompt])),
            DoraOutput(output_name="rollout_ctrl", data=pa.array([True])),
        ]


@final_skill
class PickupChess(_VLASkillBase):
    """Pickup a chess piece from the board"""

    class Request(_VLASkillBase.Request):
        """Request for the skill

        Args:
            x: The x pixel coordinate of the chess piece to pickup
            y: The y pixel coordinate of the chess piece to pickup
        """

        x: float = Field(
            description="The x pixel coordinate of the chess piece to pickup"
        )
        y: float = Field(
            description="The y pixel coordinate of the chess piece to pickup"
        )

    class Response(_VLASkillBase.Response):
        """Response from the skill"""

    @override(check_signature=False)
    @classmethod
    def generate_prompt(cls, request: Request) -> str:
        """Generate a prompt for the skill"""
        return f"""
        {{
            "intersectionPoint": {{
                "x": {request.x},
                "y": {request.y}
            }},
            "action_type": "pick"
        }}
        """


@final_skill
class PlaceChess(_VLASkillBase):
    """Place a chess piece on the board"""

    class Request(_VLASkillBase.Request):
        """Request for the skill

        Args:
            x: The x pixel coordinate of the chess piece to place
            y: The y pixel coordinate of the chess piece to place
        """

        x: float = Field(
            description="The x pixel coordinate of the chess piece to place"
        )
        y: float = Field(
            description="The y pixel coordinate of the chess piece to place"
        )

    class Response(_VLASkillBase.Response):
        """Response from the skill"""

    @override(check_signature=False)
    @classmethod
    def generate_prompt(cls, request: Request) -> str:
        """Generate a prompt for the skill"""
        return f"""
        {{
            "intersectionPoint": {{
                "x": {request.x},
                "y": {request.y}
            }},
            "action_type": "place"
        }}
        """


@final_skill
class StopRollout(_RobotSkillBase):
    """Stop the rollout"""

    @override(check_signature=False)
    @classmethod
    async def execute(
        cls, request: _RobotSkillBase.Request
    ) -> tuple[_RobotSkillBase.Response, list[DoraOutput]]:  # noqa: ARG003
        """Execute the skill"""
        return cls.Response(success=True), [
            DoraOutput(output_name="rollout_ctrl", data=pa.array([False]))
        ]


# =======================================
# ROS Skill registration
# =======================================


class _ROSSkillBase(_RobotSkillBase):
    """Base class for ROS skills"""

    @classmethod
    @override(check_signature=False)
    async def execute(
        cls, request: _RobotSkillBase.Request
    ) -> tuple[_RobotSkillBase.Response, list[DoraOutput]]:
        """Execute the skill"""

        # Get the singleton ROSManager instance
        from robot_runtime.ros2 import ROSManager

        ros_manager = ROSManager()

        if not ros_manager.is_ready():
            raise RuntimeError("ROSManager not ready")

        # Call ROS service or action skills
        return await cls.execute_ros_skill(request, ros_manager)

    @classmethod
    @abstractmethod
    async def execute_ros_skill(
        cls, request: _RobotSkillBase.Request, ros_manager
    ) -> tuple[_RobotSkillBase.Response, list[DoraOutput]]:
        """Implement this method in your ROS skills"""
        raise NotImplementedError


@final_skill
class AddTwoInts(_ROSSkillBase):
    """Call add_two_ints ROS service"""

    class Request(_ROSSkillBase.Request):
        """Request for the skill"""

        a: int = Field(description="First integer to add")
        b: int = Field(description="Second integer to add")

    class Response(_ROSSkillBase.Response):
        """Response from the skill"""

        sum: int = Field(description="Sum of the two integers")

    @classmethod
    async def execute_ros_skill(
        cls, request: Request, ros_manager
    ) -> tuple[Response, list[DoraOutput]]:
        """Execute the add_two_ints service"""
        # Call ROS service
        result = await ros_manager.call_service("add_two_ints", request.model_dump())
        return cls.Response(success=True, **result), []


@final_skill
class MoveToGoal(_ROSSkillBase):
    """Call navigate_to_pose ROS action"""

    class Request(_RobotSkillBase.Request):
        """Request for the skill"""

        position_x: float = Field(description="Target coordinate x")
        position_y: float = Field(description="Target coordinate y")
        orientation_x: float = Field(description="Target quaternion x")
        orientation_y: float = Field(description="Target quaternion y")
        orientation_z: float = Field(description="Target quaternion z")
        orientation_w: float = Field(description="Target quaternion w")

    class Response(_RobotSkillBase.Response):
        """Response from the skill"""

    @classmethod
    async def execute_ros_skill(
        cls, request: Request, ros_manager
    ) -> tuple[Response, list[DoraOutput]]:
        """Execute the navigate_to_pose action"""
        # Prepare goal message
        goal_msg = {
            "pose": {
                "header": {"frame_id": "map"},
                "pose": {
                    "position": {
                        "x": request.position_x,
                        "y": request.position_y,
                    },
                    "orientation": {
                        "x": request.orientation_x,
                        "y": request.orientation_y,
                        "z": request.orientation_z,
                        "w": request.orientation_w,
                    },
                },
            }
        }

        # Call ROS action
        await ros_manager.call_action("move_to_goal", goal_msg)
        return cls.Response(success=True), []
