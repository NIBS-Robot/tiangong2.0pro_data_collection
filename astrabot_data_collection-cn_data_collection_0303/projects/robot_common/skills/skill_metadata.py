"""
Author: zhexin.shen jefferyshen1015@gmail.com
Date: 2025-04-16 15:29:26
LastEditors: Siyuan Huang
LastEditTime: 2025-07-11 03:29:20
FilePath: /robot_learning/robot_learning/planning/skill/skill_metadata.py
Description:

Skill Metadata Format Rules:
1. Skill ID Format: "{robot_type}.{skill_name}" or "{robot_type}:{skill_name}"
   - Example: "xarm_mobile_dual.reach_for_spoon" or "xarm_mobile_dual:reach_for_spoon"
   - Can use either dot '.' or colon ':' as separator
   - robot_type must match the robot type in config
   - skill_name should be descriptive and use underscores

2. Robot Type Format:
   - Should be lowercase with underscores
   - Must match exactly with robot configuration
   - Example: "xarm_mobile_dual", "ur5e_robotiq"

3. Skill Description Rules:
   - Should be clear and concise
   - Start with a verb in present tense
   - Example: "Reach and grasp the spoon"

4. Initial Condition Rules:
   - Should describe required state before skill execution
   - Focus on observable conditions
   - Example: "Spoon is visible and reachable"

5. Terminal Condition Rules:
   - Should describe expected state after skill execution
   - Focus on observable outcomes
   - Example: "Spoon is in gripper"
   - Can also be a set of multiple conditions for different outcomes
   - Example: {"Spoon is in gripper", "Spoon is on table"}

6. Parameters Format:
   - objects: dictionary of objects involved
   - instruction: natural language instruction for the skill
   - Additional skill-specific parameters as needed
"""

import yaml
import os
import re
import logging
import hashlib
from pathlib import Path
from dataclasses import dataclass, field
from typing import Dict, Any, Union, List
import random


def replace_variables_in_text(text: str, mapping: Dict[str, str]) -> str:
    """
    Replace variables in text with values from a mapping dictionary.

    Args:
        text: The input text containing variables in format <var_name>
        mapping: Dictionary mapping variable names to their values

    Returns:
        Text with variables replaced by their corresponding values

    Example:
        >>> text = "<var_a> is smart, <var_a> is shit, <var_b> is also shit"
        >>> mapping = {"var_a": "person A", "var_b": "person b"}
        >>> replace_variables_in_text(text, mapping)
        "person A is smart, person A is shit, person b is also shit"
    """

    def replace_var(match):
        var_name = match.group(1)
        if var_name in mapping:
            return mapping[var_name]
        else:
            # Keep the original if not found in mapping
            return match.group(0)

    return re.sub(r"<(.*?)>", replace_var, text)


def select_description(
    description_list: List[str] | str,
    random_choice: bool = False,
) -> str:
    """
    Randomly select a description from a list of descriptions.
    If description list is a str, return the str.
    """
    if isinstance(description_list, str):
        return description_list
    else:
        if random_choice:
            return random.choice(description_list)
        else:
            return description_list[0]


@dataclass
class SkillMetadata:
    """Metadata for a single skill.

    Format Rules:
    - skill_id can use format: "{robot_type}.{skill_name}"
    - robot_type must match the robot configuration
    - All fields should be descriptive and use consistent terminology
    """

    skill_id: str
    """Format: "{robot_type}.{skill_name}"""

    robot_type: str
    """Must match robot configuration"""

    skill_description: str
    """Start with action verb"""

    instruction: str
    """Default instruction for the skill

    example:
        Put <?object1> on <?object2> for ungrounded skill
        Put <green_bowl> on <green_plate> for grounded skill
    """

    initial_condition: str
    """Observable preconditions

    example:
        (<?object1> is on <?object2>) AND (<?object3> is on <?object2>) for ungrounded skill
        (<green_bowl> is on <green_plate>) AND (<green_plate> is on <table>) for grounded skill
    """

    terminal_conditions_set: str
    """
    Terminal conditions separated by OR operator
    The combination of different conditions split by OR operator

    example:
        (<?object1> is on <?object2>) OR (<?object3> is on <?object2>) for ungrounded skill
        (<green_bowl> is on <green_plate>) OR (<red_bowl> is on <red_plate>) for grounded skill
    """

    arguments: Dict[str, Any] = field(default_factory=dict)

    metadata: Dict[str, Any] = field(default_factory=dict)
    """Additional metadata"""

    prompt_augmentations: List[str] | None = None
    """Prompt augmentations for the skill used in training"""

    grounded: bool = False
    variable_names: List[str] = field(
        default_factory=list, repr=False
    )
    """Will store all variable names found in the skill, but not saved to YAML"""

    mapping: Dict[str, Any] = field(
        default_factory=dict, repr=False
    )
    """Will not be serialized to YAML"""

    instruction_choices: List[str] = field(
        default_factory=list, repr=False
    )
    """List of instruction choices for the skill used in training"""

    def __post_init__(self):
        # Validate skill_id format
        if "." in self.skill_id:
            separator = "."
        else:
            raise ValueError(
                f"skill_id must contain either ':' or '.' separator: {self.skill_id}"
            )

        parts = self.skill_id.split(separator)
        assert len(parts) == 2, (
            f"skill_id must contain exactly one '{separator}' separator: {self.skill_id}"
        )
        assert parts[0] == self.robot_type, (
            f"skill_id robot type '{parts[0]}' must match robot_type '{self.robot_type}'"
        )

        # Extract all variable names from instruction, initial_condition, and terminal_conditions_set
        variable_names = set()

        # Extract from instruction
        # Update: handle a list of instructions while keeping support for single instruction string.
        if isinstance(self.instruction, str):
            instruction_vars = re.findall(r"<(.*?)>", self.instruction)
            variable_names.update(instruction_vars)
        elif isinstance(self.instruction, list):
            for instruction in self.instruction:
                instruction_vars = re.findall(r"<(.*?)>", instruction)
                variable_names.update(instruction_vars)

        # Extract from initial_condition
        initial_condition_vars = re.findall(r"<(.*?)>", self.initial_condition)
        variable_names.update(initial_condition_vars)

        # Extract from terminal_conditions_set (a single string with OR-separated conditions)
        terminal_vars = re.findall(r"<(.*?)>", self.terminal_conditions_set)
        variable_names.update(terminal_vars)

        # Remove duplicates and keep only unique variable names
        self.variable_names = list(variable_names)

        self.instruction_choices.append(self.instruction)
        if self.prompt_augmentations is not None:
            self.instruction_choices.extend(self.prompt_augmentations)

        return True

    def ground(
        self, mapping: Dict[str, str], grouding_dict: Dict[str, str | List[str]]
    ):
        """Ground the skill metadata with given arguments.

        The mapping is a dictionary that maps variable names to their values.
        example:
        {
            "?object1": "green_bowl",
            "?object2": "green_plate",
            "?object3": "red_bowl",
            "?object4": "red_plate"
        }

        The grouding_dict is a dictionary that maps the values to specific objects.
        The grouding_dict should be access by the VLM to determine which specific object is being referred to.
        example:
        {
            "green_bowl": "The green bowl on the table",
            "green_plate": "The green plate on the table",
            "red_bowl": "The red bowl on the table",
            "red_plate": "The red plate on the table"
        }

        TODO(Siyuan): OR:
        {
            "green_bowl": ["The green bowl on the table", "The green bowl on the table", ...],
            "green_plate": ["The green plate on the table", "The green plate on the table"],
            "red_bowl": ["The red bowl on the table", "The red bowl on the table"],
            "red_plate": ["The red plate on the table", "The red plate on the table"]
        }
        """
        if self.grounded:
            raise ValueError("Skill is already grounded")

        for variable_name in self.variable_names:
            if variable_name not in mapping:
                raise ValueError(f"Variable {variable_name} not found in mapping")

        # Replace variables while preserving the <> brackets
        # Update: handle a list of instructions while keeping support for single instruction string.
        if isinstance(self.instruction, str):
            self.instruction = re.sub(
                r"<(.*?)>", lambda x: f"<{mapping[x.group(1)]}>", self.instruction
            )
        elif isinstance(self.instruction, list):
            self.instruction = [
                re.sub(r"<(.*?)>", lambda x: f"<{mapping[x.group(1)]}>", instruction)
                for instruction in self.instruction
            ]

        self.initial_condition = re.sub(
            r"<(.*?)>", lambda x: f"<{mapping[x.group(1)]}>", self.initial_condition
        )
        self.terminal_conditions_set = re.sub(
            r"<(.*?)>",
            lambda x: f"<{mapping[x.group(1)]}>",
            self.terminal_conditions_set,
        )

        # Extract robot_type and skill_name for new skill_id
        if "." in self.skill_id:
            robot_type, skill_name = self.skill_id.split(".")
            separator = "."
        elif ":" in self.skill_id:
            robot_type, skill_name = self.skill_id.split(":")
            separator = ":"
        else:
            raise ValueError(
                f"skill_id must contain either '.' or ':' separator: {self.skill_id}"
            )
        # Sort items to ensure consistent hash generation
        mapping_str = str(sorted(mapping.items()))
        unique_hash = hashlib.md5(mapping_str.encode()).hexdigest()[:8]

        # Store original skill_id in metadata for reference
        if "original_skill_id" not in self.metadata:
            self.metadata["original_skill_id"] = self.skill_id

        # Update the skill_id with the hash
        new_skill_id = f"{robot_type}{separator}{skill_name}_{unique_hash}"
        self.skill_id = new_skill_id

        self.mapping = mapping
        self.arguments["objects_grounding"] = grouding_dict

        # Remove the variable_names attribute before serialization
        if hasattr(self, "variable_names"):
            del self.variable_names

        self.grounded = True

    def to_dict(self) -> Dict:
        clean_dict = {
            "skill_id": self.skill_id,
            "robot_type": self.robot_type,
            "skill_description": self.skill_description,
            "instruction": self.instruction,
            "initial_condition": self.initial_condition,
            "terminal_conditions_set": self.terminal_conditions_set,
            "arguments": self.arguments,
            "metadata": self.metadata,
            "grounded": self.grounded,
        }
        return clean_dict

    def to_yaml(self, yaml_path: Union[str, Path]) -> Path | Dict:
        """Save the skill metadata to a YAML file.

        Args:
            yaml_path: Path to directory or file where to save the YAML.
                   If a directory, the filename will be based on the skill_id.

        Returns:
            Path to the saved YAML file if yaml_path is a directory or dict directly if yaml_path is None.
        """
        yaml_path = Path(yaml_path) if isinstance(yaml_path, str) else yaml_path
        assert self.grounded, "Skill must be grounded before saving to YAML"

        # Create a clean dictionary with only the fields we want to save
        clean_dict = self.to_dict()

        # if yaml_path is None:
        #     return clean_dict

        # If yaml_path is a directory, create filename based on skill_id
        if yaml_path.is_dir() or not yaml_path.suffix:
            # Replace any illegal filename characters with underscores
            safe_id = re.sub(r"[^\w\-\.]", "_", self.skill_id)
            yaml_path = yaml_path / f"{safe_id}.yaml"
        elif yaml_path.suffix != ".yaml":
            yaml_path = yaml_path.with_suffix(".yaml")

        # Create directory if it doesn't exist
        os.makedirs(
            os.path.dirname(yaml_path) if os.path.dirname(yaml_path) else ".",
            exist_ok=True,
        )

        # Save the clean dictionary to YAML
        with open(yaml_path, "w", encoding="utf-8") as f:
            # with draccus.config_type("yaml"):
            #     draccus.dump(
            #         clean_dict, f, indent=4, encoding="utf-8", allow_unicode=True
            #     )
            yaml.safe_dump(
                clean_dict, f, indent=4, encoding="utf-8", allow_unicode=True
            )

        return yaml_path  # Return the path for convenience

    @classmethod
    def from_yaml(cls, yaml_path: Union[str, Path]) -> "SkillMetadata":
        """Load a SkillMetadata instance from a YAML file.

        Args:
            yaml_path: Path to the YAML file

        Returns:
            SkillMetadata: A new SkillMetadata instance loaded from the YAML file
        """
        yaml_path = Path(yaml_path) if isinstance(yaml_path, str) else yaml_path

        # Check if file exists
        if not yaml_path.exists():
            raise FileNotFoundError(f"YAML file not found: {yaml_path}")

        # Load from YAML file
        with open(yaml_path, "r", encoding="utf-8") as f:
            # with draccus.config_type("yaml"):
            #     loaded_data = draccus.load(dict, f)
            loaded_data: Dict[str, Any] = yaml.safe_load(f)

        # Create a new SkillMetadata instance from the loaded data
        skill = cls(
            skill_id=loaded_data["skill_id"],
            robot_type=loaded_data["robot_type"],
            skill_description=loaded_data["skill_description"],
            instruction=loaded_data["instruction"],
            initial_condition=loaded_data["initial_condition"],
            terminal_conditions_set=loaded_data["terminal_conditions_set"],
            arguments=loaded_data.get("arguments", {}),
            metadata=loaded_data.get("metadata", {}),
            prompt_augmentations=loaded_data.get("prompt_augmentations", None),
        )

        # Set grounded status
        skill.grounded = loaded_data.get("grounded", False)

        return skill

    def get_initial_condition(self):
        """
        Get the initial condition of the skill.

        TODO(Siyuan): Naively replace the <> produces something like: pink_bowl, red_plate, etc,
            which are not in natural language.
        """
        return self.initial_condition.replace("<", "").replace(">", "")

    def get_terminal_conditions_set(self):
        """
        Get the terminal conditions set of the skill.

        TODO(Siyuan): Naively replace the <> produces something like: pink_bowl, red_plate, etc,
            which are not in natural language.
        """
        return self.terminal_conditions_set.replace("<", "").replace(">", "")

    def get_objects_grounding(self):
        """
        Get the objects grounding of the skill.
        """
        return self.arguments.get("objects_grounding", {})

    # def get_prompts_list(self):
    #     return

    def get_prompt(
        self,
        override_mapping: Dict[str, str] | None = None,
        random_choice: bool = False,
    ):
        """
        Get natural language instructions for the skill.
        """
        assert self.grounded, (
            "Skill must be grounded before getting an natural language instruction."
        )
        var_mapping: Dict[str, str] = self.arguments["objects_grounding"]
        if override_mapping is not None:
            var_mapping.update(override_mapping)
        instruction_template = select_description(self.instruction, random_choice)
        instruction = replace_variables_in_text(instruction_template, var_mapping)
        return instruction

    def get_minimal_prompt(self, random_choice: bool = False) -> str:
        """
        Get minimal natural language instructions for the skill.
        """
        # logging.info(f"@=> Selecting prompts from {self.instruction_choices}")
        instruction = select_description(self.instruction_choices, random_choice)
        instruction = instruction.replace("<", "").replace(">", "").replace("_", " ")
        return instruction

    def get_prompt_with_variable_names(self, random_choice: bool = False) -> str:
        """
        Get the prompt with variable names.
        TODO: determine interface with VLM condition checking.
        """
        return select_description(self.instruction, random_choice)


@dataclass
class MultiSkillWrapper:
    """Container for multiple skills for a specific robot.

    Format Rules:
    - All skills must be for the same robot_type
    - skill_dict keys must match skill_id format
    - metadata can contain task-level information
    """

    robot_type: str
    skill_dict: Dict[str, SkillMetadata] = field(default_factory=dict)
    metadata: Dict[str, Any] = field(default_factory=dict)

    def __post_init__(self):
        # Validate all skills are for this robot
        for skill in self.skill_dict.values():
            assert skill.robot_type == self.robot_type, (
                f"Skill {skill.skill_id} is not compatible with robot type {self.robot_type}"
            )
        return True

    def add_skill(self, skill: SkillMetadata):
        """Add a new skill to the wrapper.

        Args:
            skill: SkillMetadata object following the format rules
        """
        assert skill.robot_type == self.robot_type, (
            f"Skill {skill.skill_id} is not compatible with robot type {self.robot_type}"
        )
        assert not skill.grounded, "MultiSkillWrapper only supports ungrounded skills"
        self.skill_dict[skill.skill_id] = skill

    @classmethod
    def from_yaml(cls, yaml_path: Union[str, Path]):
        """Load MultiSkillWrapper from a YAML file.

        Args:
            yaml_path: Path to the YAML file

        Returns:
            MultiSkillWrapper: A new MultiSkillWrapper instance loaded from the YAML file
        """
        yaml_path = Path(yaml_path) if isinstance(yaml_path, str) else yaml_path

        # Check if file exists
        if not yaml_path.exists():
            raise FileNotFoundError(f"YAML file not found: {yaml_path}")

        with open(yaml_path, "r", encoding="utf-8") as f:
            data = yaml.safe_load(f)

        # Convert skill dictionaries to SkillMetadata objects
        skill_dict = {}
        for skill_id, skill_data in data.get('skill_dict', {}).items():
            skill_dict[skill_id] = SkillMetadata(**skill_data)

        # Create a new instance with the loaded data and converted skill_dict
        wrapper = cls(
            robot_type=data['robot_type'],
            skill_dict=skill_dict,
            metadata=data.get('metadata', {})
        )
        return wrapper

    def to_yaml(self, yaml_path: Union[str, Path]):
        """Save MultiSkillWrapper to a YAML file.

        Args:
            yaml_path: Path to save the YAML file
        """
        yaml_path = Path(yaml_path) if isinstance(yaml_path, str) else yaml_path

        # Create directory if it doesn't exist
        os.makedirs(
            os.path.dirname(yaml_path) if os.path.dirname(yaml_path) else ".",
            exist_ok=True,
        )

        with open(yaml_path, "w", encoding="utf-8") as f:
            # with draccus.config_type("yaml"):
            #     draccus.dump(self, f, indent=4, encoding="utf-8", allow_unicode=True)
            yaml.safe_dump(self, f, indent=4, encoding="utf-8", allow_unicode=True)

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "SkillMetadata":
        """Load a SkillMetadata instance from a dictionary.
        """
        return cls(**data)
