from pathlib import Path
import pytest
from robot_common.skills.skill_metadata import MultiSkillWrapper

def test_add_terminal_condition():
    # Load the existing skills from YAML
    current_dir = Path(__file__).parent
    yaml_path = current_dir / "xarm_mobile_dual_skill_metadata.yaml"
    
    # Load the MultiSkillWrapper from the YAML file
    skill_wrapper = MultiSkillWrapper.create_from_yaml(yaml_path)
    
    # Verify the wrapper was loaded correctly
    assert skill_wrapper.robot_type == "xarm_mobile_dual"
    assert len(skill_wrapper.skill_dict) > 0
    
    # Test add_terminal_condition on one of the loaded skills
    skill_id = "xarm_mobile_dual.place_bowl_on_plate"
    skill = skill_wrapper.skill_dict[skill_id]
    
    # Get original terminal conditions
    original_terminal_conditions = skill.terminal_conditions_set.copy()
    print(f"Original terminal conditions: {original_terminal_conditions}")
    
    # Add a new terminal condition that is clearly different from the existing one
    new_condition = "(The green bowl is placed on the table) AND (The green plate is on the table)"
    skill.add_terminal_condition(new_condition)
    
    # Verify the new condition was added
    assert new_condition in skill.terminal_conditions_set
    assert len(skill.terminal_conditions_set) == len(original_terminal_conditions) + 1
    
    # Test adding a condition with missing object reference
    try:
        invalid_condition = "(The green bowl is placed on the green plate) AND (The missing_object)"
        skill.add_terminal_condition(invalid_condition)
        pytest.fail("Should have raised ValueError for missing object reference")
    except ValueError:
        pass  # Expected behavior
    
    
    print("All tests passed!")

if __name__ == "__main__":
    test_add_terminal_condition() 