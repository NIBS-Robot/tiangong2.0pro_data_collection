'''
Author: Zhexin Shen jefferyshen1015@gmail.com
Date: 2025-04-30 19:00:00
LastEditors: Zhexin Shen jefferyshen1015@gmail.com
LastEditTime: 2025-05-01 12:57:02
FilePath: /code/projects/robot_learning/robot_learning/planning/skill/test/test_skill_metadata.py
Description: Test for the SkillMetadata class

'''
import unittest
from robot_common.skills.skill_metadata import SkillMetadata, MultiSkillWrapper
from pathlib import Path
#import os
import draccus

class TestSkillMetadata(unittest.TestCase):
    """Test the SkillMetadata class with lifting and grounding operations."""
    
    def setUp(self):
        # Define robot type
        self.robot_type = "xarm_mobile_dual"
        # Get the current directory for saving the YAML file
        self.current_dir = Path(__file__).parent
    
    def test_skill_metadata_with_place_bowl(self):
        """Test creating and grounding a place_bowl_on_plate skill using SkillMetadata."""
        test_skill_wrapper = MultiSkillWrapper(
            robot_type=self.robot_type,
            skill_dict={}
        )
        # Create ungrounded (lifted) skill metadata
        lifted_skill = SkillMetadata(
            skill_id=f"{self.robot_type}.place_bowl_on_plate",
            robot_type=self.robot_type,
            skill_description="Place a bowl on a plate while maintaining its contents",
            instruction="Put <?bowl> on <?plate>",
            initial_condition="(<?bowl> is on <?table>) AND (<?plate> is on <?table>) AND (<?bowl> contains <?food>)",
            terminal_conditions_set="(<?bowl> is on <?plate>) AND (<?plate> is on <?table>) AND (<?bowl> contains <?food>)",
            arguments={},
            metadata={
                "author": "Zhexin Shen",
                "tags": ["place", "manipulation", "kitchen"]
            }
        )


        lifted_skill2 = SkillMetadata(
            skill_id=f"{self.robot_type}.unstack_and_place",
            robot_type=self.robot_type,
            skill_description="unstack the bowl and place it on direcction of the bowl",
            instruction="unstack <?bowl1> and place it on <?direction> of <?bowl2>",
            initial_condition="(<?bowl1> is on <?table>) AND (<?bowl2> is on <?table>) AND (<?bowl1> is stack with <?bowl2>)",
            terminal_conditions_set="(<?bowl1> is on <?table>) AND (<?bowl2> is on <?table>) AND (<?bowl1> is on the <?direction> of <?bowl2>)",
            arguments={},
            metadata={
                "author": "Zhexin Shen",
                "tags": ["place", "manipulation", "kitchen"]
            }
        )
        test_skill_wrapper.add_skill(lifted_skill)
        test_skill_wrapper.to_yaml(self.current_dir / "xarm_mobile_dual_skills_single_skill.yaml")
        existing_skill_wrapper = MultiSkillWrapper.create_from_yaml(self.current_dir / "xarm_mobile_dual_skills_single_skill.yaml")
        existing_skill_wrapper.add_skill(lifted_skill2)
        existing_skill_wrapper.to_yaml(self.current_dir / "xarm_mobile_dual_skills_multiple_skill.yaml")
        # Display ungrounded skill metadata
        print("\n=== UNGROUNDED SKILL METADATA ===")
        print(f"Skill ID: {lifted_skill.skill_id}")
        print(f"Robot type: {lifted_skill.robot_type}")
        print(f"Skill description: {lifted_skill.skill_description}")
        print(f"Instruction: {lifted_skill.instruction}")
        print(f"Initial condition: {lifted_skill.initial_condition}")
        print(f"Terminal conditions: {lifted_skill.terminal_conditions_set}")
        print(f"Grounded status: {lifted_skill.grounded}")
        print(f"Extracted variable names: {lifted_skill.variable_names}")
        print(f"Arguments: {lifted_skill.arguments}")
        print(f"Metadata: {lifted_skill.metadata}")
        
        # Verify the variables were correctly extracted
        self.assertIn("?bowl", lifted_skill.variable_names)
        self.assertIn("?plate", lifted_skill.variable_names)
        self.assertIn("?table", lifted_skill.variable_names)
        self.assertIn("?food", lifted_skill.variable_names)
        
        # Create grounding mapping
        variable_mapping = {
            "?bowl": "green_bowl",
            "?plate": "green_plate", 
            "?table": "kitchen_table",
            "?food": "pasta"
        }
        variable_mapping2 = {
            "?bowl1": "green_bowl",
            "?bowl2": "red_bowl",
            "?direction": "right",
            "?table": "kitchen_table"
        }
        # Create grounding description dictionary
        grounding_dict = {
            "green_bowl": "The large green ceramic bowl on the kitchen counter",
            "green_plate": "The medium-sized green plate next to the sink",
            "kitchen_table": "The wooden kitchen table in the center of the room",
            "pasta": "The cooked pasta with marinara sauce"
        }
        grounding_dict2 = {
            "green_bowl": "The large green plastic bowl on the kitchen counter",
            "red_bowl": "The small red plastic bowl on the kitchen counter",
            "kitchen_table": "The kitchen table in front of the robot",
            "right": "to the right of the bowl in the head camera view"
        }
        
        # Display mapping information
        print("\n=== GROUNDING DETAILS ===")
        print("Variable to Object mapping:")
        for var, obj in variable_mapping.items():
            print(f"- {var} -> {obj}")
        
        print("\nGrounding descriptions:")
        for obj, desc in grounding_dict.items():
            print(f"- {obj}: {desc}")
        
        # Ground the skill
        print("\n=== GROUNDING THE SKILL ===")
        lifted_skill.ground(variable_mapping, grounding_dict)
        print(f"Skill grounded status after mapping: {lifted_skill.grounded}")
        print(f"New skill_id after grounding: {lifted_skill.skill_id}")
        print(f"Original skill_id (in metadata): {lifted_skill.metadata.get('original_skill_id', 'Not found')}")
        
        # Display grounded skill metadata
        print("\n=== GROUNDED SKILL METADATA ===")
        print(f"Skill ID: {lifted_skill.skill_id}")
        print(f"Robot type: {lifted_skill.robot_type}")
        print(f"Skill description: {lifted_skill.skill_description}")
        print(f"Instruction: {lifted_skill.instruction}")
        print(f"Initial condition: {lifted_skill.initial_condition}")
        print(f"Terminal conditions: {lifted_skill.terminal_conditions_set}")
        
        # Verify the skill was properly grounded
        self.assertTrue(lifted_skill.grounded)
        
        # Save the grounded skill to a YAML file
        yaml_dir = self.current_dir / "grounded_skills"
        yaml_dir.mkdir(exist_ok=True)
        print(f"\n=== SAVING GROUNDED SKILL TO YAML ===")
        print(f"YAML directory: {yaml_dir}")
        yaml_path = lifted_skill.to_yaml(yaml_dir)
        print(f"YAML saved as: {yaml_path}")
        
        # Verify the YAML file was created
        self.assertTrue(yaml_path.exists())
        print(f"YAML file created successfully at: {yaml_path}")
        
        # Ground the second skill
        print("\n=== GROUNDING THE SECOND SKILL ===")
        print(f"Second skill ID before grounding: {lifted_skill2.skill_id}")
        print(f"Robot type: {lifted_skill2.robot_type}")
        print(f"Skill description: {lifted_skill2.skill_description}")
        print(f"Instruction: {lifted_skill2.instruction}")
        print(f"Initial condition: {lifted_skill2.initial_condition}")
        print(f"Terminal conditions: {lifted_skill2.terminal_conditions_set}")
        print(f"Extracted variable names: {lifted_skill2.variable_names}")
        
        # Display mapping information for second skill
        print("\nVariable to Object mapping for second skill:")
        for var, obj in variable_mapping2.items():
            print(f"- {var} -> {obj}")
        
        print("\nGrounding descriptions for second skill:")
        for obj, desc in grounding_dict2.items():
            print(f"- {obj}: {desc}")
        
        # Ground the second skill
        lifted_skill2.ground(variable_mapping2, grounding_dict2)
        print(f"Second skill grounded status after mapping: {lifted_skill2.grounded}")
        print(f"New skill_id after grounding: {lifted_skill2.skill_id}")
        print(f"Original skill_id (in metadata): {lifted_skill2.metadata.get('original_skill_id', 'Not found')}")
        
        # Display grounded second skill metadata
        print("\n=== GROUNDED SECOND SKILL METADATA ===")
        print(f"Skill ID: {lifted_skill2.skill_id}")
        print(f"Instruction: {lifted_skill2.instruction}")
        print(f"Initial condition: {lifted_skill2.initial_condition}")
        print(f"Terminal conditions: {lifted_skill2.terminal_conditions_set}")
        
        # Verify the second skill was properly grounded
        self.assertTrue(lifted_skill2.grounded)
        
        # Save the grounded second skill to a YAML file
        print(f"\n=== SAVING GROUNDED SECOND SKILL TO YAML ===")
        yaml_path2 = lifted_skill2.to_yaml(yaml_dir)
        print(f"YAML saved as: {yaml_path2}")
        
        # Verify the YAML file was created
        self.assertTrue(yaml_path2.exists())
        print(f"YAML file created successfully at: {yaml_path2}")
        
        # Read the YAML file to verify it contains the correct data
        print("\n=== READING GROUNDED SKILL FROM YAML ===")
        with open(yaml_path, "r", encoding="utf-8") as f:
            with draccus.config_type("yaml"):
                loaded_data = draccus.load(dict, f)
                
        # Verify key fields in the loaded data
        print("Loaded data from YAML:")
        for key, value in loaded_data.items():
            print(f"{key}: {value}")
        
        # Create a new SkillMetadata from the loaded data
        loaded_skill = SkillMetadata(
            skill_id=loaded_data["skill_id"],
            robot_type=loaded_data["robot_type"],
            skill_description=loaded_data["skill_description"],
            instruction=loaded_data["instruction"],
            initial_condition=loaded_data["initial_condition"],
            terminal_conditions_set=loaded_data["terminal_conditions_set"],
            arguments=loaded_data["arguments"],
            metadata=loaded_data["metadata"]
        )
        loaded_skill.grounded = loaded_data["grounded"]
        
        # Verify the loaded skill matches the original grounded skill
        self.assertEqual(loaded_skill.skill_id, lifted_skill.skill_id)
        self.assertEqual(loaded_skill.robot_type, lifted_skill.robot_type)
        self.assertEqual(loaded_skill.instruction, lifted_skill.instruction)
        self.assertEqual(loaded_skill.initial_condition, lifted_skill.initial_condition)
        self.assertEqual(loaded_skill.terminal_conditions_set, lifted_skill.terminal_conditions_set)
        self.assertTrue(loaded_skill.grounded)
        
        print("Loaded skill matches the original grounded skill")
        print(f"Loaded skill instruction: {loaded_skill.instruction}")
        print(f"Loaded skill initial condition: {loaded_skill.initial_condition}")
        print(f"Loaded skill terminal conditions: {loaded_skill.terminal_conditions_set}")
        
        # Clean up - remove the YAML file
        # Uncomment this if you want to delete the file after testing
        # os.remove(yaml_path)

    def test_load_and_ground_skills_from_wrapper(self):
        """Test loading skills from a MultiSkillWrapper YAML file and grounding them."""
        # Path to the saved wrapper file
        wrapper_yaml_path = self.current_dir / "xarm_mobile_dual_skills_multiple_skill.yaml"
        
        # Verify the wrapper YAML file exists
        self.assertTrue(wrapper_yaml_path.exists(), f"Wrapper YAML file not found at: {wrapper_yaml_path}")
        
        # Load the MultiSkillWrapper
        print("\n=== LOADING SKILLS FROM WRAPPER YAML ===")
        loaded_wrapper = MultiSkillWrapper.from_yaml(wrapper_yaml_path)
        
        # Verify the wrapper was loaded with the correct robot type
        self.assertEqual(loaded_wrapper.robot_type, self.robot_type)
        print(f"Loaded wrapper for robot type: {loaded_wrapper.robot_type}")
        
        # Verify the skill_dict contains the expected skills
        self.assertTrue(len(loaded_wrapper.skill_dict) >= 2, f"Expected at least 2 skills, found {len(loaded_wrapper.skill_dict)}")
        print(f"Number of skills in wrapper: {len(loaded_wrapper.skill_dict)}")
        print("Skill IDs in wrapper:")
        for skill_id in loaded_wrapper.skill_dict.keys():
            print(f"- {skill_id}")
        
        # Create variable mappings for all skills
        place_bowl_mapping = {
            "?bowl": "green_bowl",
            "?plate": "green_plate", 
            "?table": "kitchen_table",
            "?food": "pasta"
        }
        
        unstack_mapping = {
            "?bowl1": "green_bowl",
            "?bowl2": "red_bowl",
            "?direction": "right",
            "?table": "kitchen_table"
        }
        
        # Create a combined grounding dict that includes all objects
        grounding_dict = {
            "green_bowl": "The large green ceramic bowl on the kitchen counter",
            "green_plate": "The medium-sized green plate next to the sink",
            "red_bowl": "The small red plastic bowl on the kitchen counter",
            "kitchen_table": "The wooden kitchen table in the center of the room",
            "pasta": "The cooked pasta with marinara sauce",
            "right": "to the right of the bowl in the head camera view"
        }
        
        # Create a map from skill names to their variable mappings
        skill_variable_mappings = {
            "place_bowl_on_plate": place_bowl_mapping,
            "unstack_and_place": unstack_mapping
        }
        
        # Directory to save grounded skills
        grounded_dir = self.current_dir / "grounded_skills_from_wrapper"
        grounded_dir.mkdir(exist_ok=True)
        
        # Ground each skill and save to a new file
        print("\n=== GROUNDING SKILLS FROM WRAPPER ===")
        for skill_id, skill in loaded_wrapper.skill_dict.items():
            # Extract skill name from skill_id (format: robot_type.skill_name)
            if '.' in skill_id:
                skill_name = skill_id.split('.')[1]
            else:
                skill_name = skill_id.split(':')[1]
            
            if skill_name in skill_variable_mappings:
                print(f"\nGrounding skill: {skill_id}")
                print(f"Before grounding - Instruction: {skill.instruction}")
                print(f"Before grounding - Initial condition: {skill.initial_condition}")
                print(f"Before grounding - Terminal conditions: {skill.terminal_conditions_set}")
                print(f"Variable names: {skill.variable_names}")
                
                # Get the mapping for this skill
                mapping = skill_variable_mappings[skill_name]
                
                # Ground the skill
                skill.ground(mapping, grounding_dict)
                
                print(f"After grounding - Instruction: {skill.instruction}")
                print(f"After grounding - Initial condition: {skill.initial_condition}")
                print(f"After grounding - Terminal conditions: {skill.terminal_conditions_set}")
                print(f"New skill_id after grounding: {skill.skill_id}")
                print(f"Original skill_id (in metadata): {skill.metadata.get('original_skill_id', 'Not found')}")
                
                # Save the grounded skill to a YAML file
                yaml_path = skill.to_yaml(grounded_dir)
                
                # Verify the YAML file was created
                self.assertTrue(yaml_path.exists())
                print(f"Grounded skill saved to: {yaml_path}")
            else:
                print(f"No mapping found for skill: {skill_id}, skipping")
        
        print("\n=== ALL SKILLS FROM WRAPPER GROUNDED AND SAVED ===")

    def test_skill_metadata_from_yaml(self):
        """Test the new from_yaml method to load a grounded skill directly."""
        # First, create and ground a skill to have a YAML file to load
        # Create ungrounded (lifted) skill metadata
        test_skill = SkillMetadata(
            skill_id=f"{self.robot_type}.test_load_skill",
            robot_type=self.robot_type,
            skill_description="Test skill for loading from YAML",
            instruction="Test <?object1> with <?object2>",
            initial_condition="(<?object1> is visible) AND (<?object2> is reachable)",
            terminal_conditions_set="(<?object1> is with <?object2>)",
            arguments={},
            metadata={
                "author": "Zhexin Shen",
                "tags": ["test", "loading"]
            }
        )
        
        # Create mapping and ground the skill
        test_mapping = {
            "?object1": "red_cube",
            "?object2": "blue_sphere"
        }
        
        test_grounding = {
            "red_cube": "The red cube on the table",
            "blue_sphere": "The blue sphere next to the red cube"
        }
        
        # Ground the skill
        test_skill.ground(test_mapping, test_grounding)
        
        # Save to a temporary file
        yaml_dir = self.current_dir / "temp_test_files"
        yaml_dir.mkdir(exist_ok=True)
        yaml_path = test_skill.to_yaml(yaml_dir)
        
        print(f"\n=== TESTING FROM_YAML METHOD ===")
        print(f"Original skill ID: {test_skill.skill_id}")
        print(f"Saved to: {yaml_path}")
        
        # Now load the skill using the from_yaml method
        loaded_skill = SkillMetadata.from_yaml(yaml_path)
        
        # Verify the loaded skill matches the original
        print(f"Loaded skill ID: {loaded_skill.skill_id}")
        print(f"Loaded instruction: {loaded_skill.instruction}")
        
        # Test equality of key fields
        self.assertEqual(loaded_skill.skill_id, test_skill.skill_id)
        self.assertEqual(loaded_skill.robot_type, test_skill.robot_type)
        self.assertEqual(loaded_skill.instruction, test_skill.instruction)
        self.assertEqual(loaded_skill.initial_condition, test_skill.initial_condition)
        self.assertEqual(loaded_skill.terminal_conditions_set, test_skill.terminal_conditions_set)
        self.assertEqual(loaded_skill.grounded, True)
        self.assertEqual(loaded_skill.metadata.get("original_skill_id"), 
                         test_skill.metadata.get("original_skill_id"))
        
        # Verify the arguments were loaded correctly
        self.assertIn("objects_grounding", loaded_skill.arguments)
        self.assertEqual(loaded_skill.arguments["objects_grounding"], test_grounding)
        
        # Also test loading from MultiSkillWrapper
        # First create a wrapper and add our test skill
        test_wrapper = MultiSkillWrapper(
            robot_type=self.robot_type,
            skill_dict={}
        )
        
        # Need to create a new ungrounded skill for the wrapper
        ungrounded_skill = SkillMetadata(
            skill_id=f"{self.robot_type}.test_wrapper_skill",
            robot_type=self.robot_type,
            skill_description="Test skill for loading from wrapper",
            instruction="Move <?item1> to <?location1>",
            initial_condition="(<?item1> is at <?location2>)",
            terminal_conditions_set="(<?item1> is at <?location1>)",
            arguments={},
            metadata={
                "author": "Zhexin Shen",
                "tags": ["test", "wrapper"]
            }
        )
        
        # Add to wrapper and save
        test_wrapper.add_skill(ungrounded_skill)
        wrapper_path = yaml_dir / "test_wrapper.yaml"
        test_wrapper.to_yaml(wrapper_path)
        
        # Load the wrapper
        loaded_wrapper = MultiSkillWrapper.from_yaml(wrapper_path)
        
        # Get the skill from the wrapper
        wrapper_skill_id = f"{self.robot_type}.test_wrapper_skill"
        loaded_wrapper_skill = loaded_wrapper.skill_dict.get(wrapper_skill_id)
        
        # Verify it loaded correctly
        self.assertIsNotNone(loaded_wrapper_skill)
        self.assertEqual(loaded_wrapper_skill.skill_id, wrapper_skill_id)
        self.assertEqual(loaded_wrapper_skill.instruction, "Move <?item1> to <?location1>")
        
        print(f"Successfully loaded skill from wrapper!")
        print(f"Loaded skill ID from wrapper: {loaded_wrapper_skill.skill_id}")

if __name__ == "__main__":
    unittest.main()
