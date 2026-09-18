"""Dynamic skill proxy for type-safe skill method generation"""

import re
from typing import Any, Type, Optional, TYPE_CHECKING
from dataclasses import dataclass

from robot_planning.skill.rpc import SkillType, _SkillBase

if TYPE_CHECKING:
    from .cloud_intelligence_client import CloudIntelligenceClient


@dataclass
class SkillCallResult:
    """Result of a skill call"""

    success: bool
    response: Optional[Any] = None
    error: Optional[str] = None
    skill_name: str = ""


class SkillProxy:
    """Dynamic proxy that generates skill methods based on discovered RPC functions"""

    def __init__(
        self,
        client: "CloudIntelligenceClient",
        skill_classes: dict[str, Type[_SkillBase]],
    ):
        self._client = client
        self._skill_classes: dict[str, Type[_SkillBase]] = skill_classes

    @staticmethod
    def rpc_name_to_method_name(rpc_name: str) -> str:
        """Convert RPC name like 'robot.PickupChess' to method name like 'pickup_chess'"""
        # Remove skill type prefix (e.g., "robot.")
        if "." in rpc_name:
            _, class_name = rpc_name.split(".", 1)
        else:
            class_name = rpc_name

        # Convert CamelCase to snake_case
        s1 = re.sub("(.)([A-Z][a-z]+)", r"\1_\2", class_name)
        return re.sub("([a-z0-9])([A-Z])", r"\1_\2", s1).lower()

    def _method_name_to_rpc_name(self, method_name: str) -> Optional[str]:
        """Convert method name like 'pickup_chess' back to RPC name like 'robot.PickupChess'"""
        for rpc_name in self._skill_classes.keys():
            if SkillProxy.rpc_name_to_method_name(rpc_name) == method_name:
                return rpc_name
        return None

    def __getattr__(self, method_name: str):
        """Dynamically create skill method calls"""
        rpc_name = self._method_name_to_rpc_name(method_name)

        if not rpc_name:
            raise AttributeError(f"Skill method '{method_name}' not found")

        skill_class = self._skill_classes[rpc_name]

        async def skill_method(**kwargs) -> Any:
            """Generated skill method that validates parameters and calls RPC"""
            # Validate parameters against skill's Request model
            if hasattr(skill_class, "Request") and skill_class.Request.model_fields:
                try:
                    # Create request instance to validate parameters
                    request = skill_class.Request(**kwargs)
                    # Convert back to dict for RPC call
                    parameters = request.model_dump()
                except Exception as e:
                    raise ValueError(
                        f"Invalid parameters for {method_name}: {e}"
                    ) from e
            else:
                parameters = kwargs

            # Make RPC call
            result = await self._client._call_skill_rpc(rpc_name, parameters)

            # Parse response using skill's Response model
            if result.success and result.response and hasattr(skill_class, "Response"):
                try:
                    typed_response = skill_class.Response(**result.response)
                    result.response = typed_response
                except Exception:
                    # Keep original response if parsing fails
                    pass

            return result

        return skill_method

    def get_available_methods(
        self, skill_type: SkillType | None = None
    ) -> dict[str, str]:
        """Get available skill methods and their descriptions"""
        methods = {}
        for rpc_name, skill_class in self._skill_classes.items():
            if skill_type and skill_class.skill_type != skill_type:
                continue
            method_name = SkillProxy.rpc_name_to_method_name(rpc_name)
            doc = skill_class.__doc__ or "No description available"
            methods[method_name] = doc.strip()
        return methods
