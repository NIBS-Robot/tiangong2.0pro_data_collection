"""
Author: Zhexin Shen jefferyshen1015@gmail.com
Date: 2025-04-29 12:38:44
LastEditors: Zhexin Shen jefferyshen1015@gmail.com
LastEditTime: 2025-04-30 16:11:17
FilePath: /code/projects/robot_learning/robot_learning/planning/skill/skill_predicate.py
Description: TODO: This is reserved for reference.

"""

from robot_planning.planning_utils.condition import (
    Condition,
    VarToObjSub,
    ConditionSet,
)

# from robot_planning.planning_utils.object import Object, Variable
from typing import List, Dict, Set, Union
from functools import cached_property
import re
from pathlib import Path
from robot_common.skills.skill_metadata import (
    SkillMetadata,
    MultiSkillWrapper,
)


class Skill:
    def __init__(
        self,
        skill_id: str,
        robot_type: str,
        initial_condition: Condition = Condition([], []),
        terminal_conditions: ConditionSet = ConditionSet([]),
        instruction: str = None,
    ):
        self.skill_id = skill_id
        self.robot_type = robot_type
        self.grounded = False
        self.initial_condition = initial_condition
        self.terminal_conditions = terminal_conditions
        self.instruction = instruction
        self.original_instruction = (
            instruction  # Store the original instruction for reference
        )

        # Extract variable and parameter references from instruction if present
        self.instruction_vars, self.instruction_params = (
            self._extract_instruction_references(instruction)
            if instruction
            else (set(), set())
        )

    def _extract_instruction_references(
        self, instruction: str
    ) -> tuple[Set[str], Set[str]]:
        """Extract variable and parameter references from instruction.

        Look for patterns like:
        - [?varname] for variable references
        - [?paramname] for parameter references

        Args:
            instruction: The instruction string

        Returns:
            Tuple of (variable references, parameter references)
        """
        if not instruction:
            return set(), set()

        # Find all matches of pattern [?something]
        var_pattern = r"\[\?([\w]+)\]"
        matches = re.findall(var_pattern, instruction)

        # Separate variable references from parameter references
        # We'll consider any reference that matches a variable name as a variable reference
        # and any other reference as a parameter reference
        variable_refs = set()
        param_refs = set()

        for match in matches:
            # For now, we'll just collect all references and distinguish them when grounding
            variable_refs.add(match)

        return variable_refs, param_refs

    @cached_property
    def variables(self):
        assert not self.grounded, "Skill has already been grounded"
        output = list()
        output.extend(self.initial_condition.variables)
        for condition in self.terminal_conditions.conditions:
            output.extend(condition.variables)
        output = list(dict.fromkeys(output))
        return output

    def ground(self, subs: List[VarToObjSub], subs_param: Dict[str, str] = None):
        """Ground the skill with given substitutions in-place.

        This grounds the initial and terminal conditions, and also any variable references
        in the instruction string if present.

        Args:
            subs: List of substitutions mapping Variables to Objects
            subs_param: Optional dictionary mapping parameter variable names to ground values
        """
        if self.grounded:
            return

        # Ground the conditions
        self.initial_condition.ground(subs, subs_param)
        self.terminal_conditions.ground(subs, subs_param)

        # Ground the instruction if it contains variable or parameter references
        if self.instruction and (any(sub for sub in subs) or subs_param):
            self._ground_instruction(
                subs[0] if any(sub for sub in subs) else {}, subs_param or {}
            )

        self.grounded = True

    def _ground_instruction(self, var_sub: VarToObjSub, param_sub: Dict[str, str]):
        """Ground the instruction by replacing variable and parameter references.

        Args:
            var_sub: Substitution mapping Variables to Objects
            param_sub: Dictionary mapping parameter variable names to ground values
        """
        if not self.instruction:
            return

        grounded_instruction = self.instruction

        # Replace object variable references
        for var, obj in var_sub.items():
            # Extract the variable name without the ? prefix
            var_name = var.name.lstrip("?")

            # If this variable appears in the instruction, replace it
            if var_name in self.instruction_vars:
                # Replace [?varname] with [object_name]
                grounded_instruction = grounded_instruction.replace(
                    f"[?{var_name}]", f"[{obj.name}]"
                )

        # Replace parameter references
        for param_name, param_value in param_sub.items():
            # Extract the parameter name without the ? prefix
            clean_name = param_name.lstrip("?")

            # Replace [?paramname] with [param_value]
            # Also replace standalone text occurrences of the parameter name
            grounded_instruction = grounded_instruction.replace(
                f"[?{clean_name}]", f"[{param_value}]"
            )

            # Replace "?paramname" (not in brackets) with "param_value"
            grounded_instruction = grounded_instruction.replace(
                f" {param_name} ", f" {param_value} "
            )

            # Replace "the ?paramname " with "the param_value "
            grounded_instruction = grounded_instruction.replace(
                f"the {param_name} ", f"the {param_value} "
            )

            # Replace " ?paramname" at the end of the string
            if grounded_instruction.endswith(f" {param_name}"):
                grounded_instruction = (
                    grounded_instruction[: -len(param_name)] + param_value
                )

        self.instruction = grounded_instruction

    def reset(self):
        """Reset the skill to its ungrounded state."""
        if not self.grounded:
            return

        # Restore the original instruction if it was grounded
        if self.original_instruction:
            self.instruction = self.original_instruction

        self.grounded = False

    def to_metadata(self) -> SkillMetadata:
        """Convert Skill to SkillMetadata for YAML serialization.

        Returns:
            SkillMetadata: A SkillMetadata representation of this skill
        """
        # Convert the initial and terminal conditions to string representation
        initial_condition_str = (
            str(self.initial_condition) if self.initial_condition else ""
        )

        # Extract terminal conditions as a set of strings
        terminal_conditions_set = set()
        if self.terminal_conditions and self.terminal_conditions.conditions:
            for condition in self.terminal_conditions.conditions:
                terminal_conditions_set.add(str(condition))

        # Create the SkillMetadata object
        skill_meta = SkillMetadata(
            skill_id=self.skill_id,
            robot_type=self.robot_type,
            skill_description=f"Skill: {self.skill_id}",
            initial_condition=initial_condition_str,
            terminal_conditions_set=terminal_conditions_set,
            parameters={
                "instruction": self.instruction,
                "original_instruction": self.original_instruction,
                "grounded": self.grounded,
                "instruction_vars": list(self.instruction_vars),
                "instruction_params": list(self.instruction_params),
            },
        )

        return skill_meta

    @classmethod
    def from_metadata(cls, metadata: SkillMetadata) -> "Skill":
        """Create a Skill from SkillMetadata.

        Args:
            metadata: SkillMetadata to convert

        Returns:
            Skill: A new Skill instance from the metadata
        """
        # Extract parameters that we stored
        params = metadata.parameters
        instruction = params.get("instruction")
        original_instruction = params.get("original_instruction")
        grounded = params.get("grounded", False)

        # Create a basic Skill instance
        skill = cls(
            skill_id=metadata.skill_id,
            robot_type=metadata.robot_type,
            instruction=instruction,
        )

        # Set additional properties
        skill.original_instruction = original_instruction
        skill.grounded = grounded
        if "instruction_vars" in params:
            skill.instruction_vars = set(params["instruction_vars"])
        if "instruction_params" in params:
            skill.instruction_params = set(params["instruction_params"])

        return skill

    def to_yaml(self, yaml_path: Union[str, Path]):
        """Save the skill to a YAML file using SkillMetadata.

        Args:
            yaml_path: Path to save the YAML file
        """
        # Convert to SkillMetadata
        skill_meta = self.to_metadata()

        # Create a MultiSkillWrapper to hold the skill
        wrapper = MultiSkillWrapper(
            robot_type=self.robot_type, skill_dict={self.skill_id: skill_meta}
        )

        # Save to YAML
        wrapper.to_yaml(yaml_path)

    @classmethod
    def from_yaml(cls, yaml_path: Union[str, Path]) -> "Skill":
        """Load a skill from a YAML file using SkillMetadata.

        Args:
            yaml_path: Path to the YAML file

        Returns:
            Skill: A new Skill instance loaded from the YAML file
        """
        # Load the MultiSkillWrapper from YAML
        wrapper = MultiSkillWrapper.create_from_yaml(yaml_path)

        # Extract the first skill if there's only one, otherwise raise an error
        if len(wrapper.skill_dict) != 1:
            raise ValueError(
                f"Expected exactly one skill in YAML, found {len(wrapper.skill_dict)}"
            )

        # Get the SkillMetadata from the wrapper
        skill_meta = next(iter(wrapper.skill_dict.values()))

        # Convert to Skill
        return cls.from_metadata(skill_meta)
