"""Definition of RPC method req/res for skills"""

from pydantic import BaseModel
import pyarrow as pa
from dataclasses import dataclass
from typing import Type, Dict, Literal
from types import MappingProxyType
import logging

logger = logging.getLogger(__name__)


# Type of skill
SkillType = Literal["robot", "agent"]


class SkillMeta(type):
    """Metaclass for automatic skill registration"""

    _skill_registry: Dict[str, Type["_SkillBase"]] = {}

    def __new__(cls, name, bases, attrs):
        new_class = super().__new__(cls, name, bases, attrs)

        # Register after class is fully created - use __init_subclass__ approach
        return new_class

    def __init__(cls, name, bases, attrs):
        super().__init__(name, bases, attrs)

    @staticmethod
    def _get_skill_rpc_name(cls) -> str:
        """Get the RPC name for the skill"""
        return f"{cls.skill_type}.{cls.__name__}"

    @classmethod
    def get_skill_registry(cls) -> MappingProxyType[str, Type["_SkillBase"]]:
        """Get all registered skills"""
        return MappingProxyType(cls._skill_registry)

    @classmethod
    def get_skills_by_type(cls, skill_type: SkillType) -> Dict[str, Type["_SkillBase"]]:
        """Get all registered skills of a given type

        NOTE: this method might be slow
        """
        return {
            k: v for k, v in cls._skill_registry.items() if v.skill_type == skill_type
        }


def final_skill(cls: Type["_SkillBase"]) -> Type["_SkillBase"]:
    """Decorator to mark a skill as final and register it"""
    cls.is_final = True
    # Now trigger registration using the method in the base class
    cls._register_skill()
    return cls


@dataclass
class DoraOutput:
    """Output for the skill"""

    output_name: str
    data: pa.Array


class _SkillBase(metaclass=SkillMeta):
    """Base class for all skills"""

    skill_type: SkillType

    class Request(BaseModel):
        """Request for the skill"""

    class Response(BaseModel):
        """Response from the skill"""

    @classmethod
    def _register_skill(cls):
        """Register a skill in the registry - called by @final_skill decorator"""
        # Check for abstract methods
        for attr in dir(cls):
            method = getattr(cls, attr, None)
            if method and getattr(method, "__isabstractmethod__", False):
                print(f"Abstract method found: {attr}")
                raise ValueError(f"Class {cls.__name__} has abstract methods")

        if not hasattr(cls, "skill_type"):
            raise ValueError(f"Class {cls.__name__} has no skill type")

        if not hasattr(cls, "Request"):
            raise ValueError(f"Class {cls.__name__} has no Request class")

        if not hasattr(cls, "Response"):
            raise ValueError(f"Class {cls.__name__} has no Response class")

        cls.skill_rpc_name = SkillMeta._get_skill_rpc_name(cls)

        # register the skill
        if SkillMeta._skill_registry.get(cls.skill_rpc_name) is not None:
            error_msg = f"Skill {cls.skill_rpc_name} already registered by class id {id(SkillMeta._skill_registry[cls.skill_rpc_name])}"
            raise ValueError(error_msg)

        SkillMeta._skill_registry[cls.skill_rpc_name] = cls
        logger.debug(f"Registered skill: {cls.skill_rpc_name} -> {cls.__name__}")
