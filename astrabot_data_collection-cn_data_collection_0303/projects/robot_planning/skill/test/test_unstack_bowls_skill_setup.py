'''
Author: Zhexin Shen jefferyshen1015@gmail.com
Date: 2025-04-29 18:05:12
LastEditors: Zhexin Shen jefferyshen1015@gmail.com
LastEditTime: 2025-04-30 15:42:00
FilePath: /code/projects/robot_learning/robot_learning/planning/skill/test/test_unstack_bowls_skill_setup.py
Description: Test for the unstack_bowls skill with parameterized predicates

'''
import unittest
from robot_planning.planning_utils.condition import Predicate, Condition, ConditionSet
from robot_planning.planning_utils.object import Object, Variable
from robot_planning.skill.skill_predicate import Skill
from pathlib import Path

class ObjectType:
    name = "Object"
    parent = None

class TestUnstackBowlsSkillSetup(unittest.TestCase):
    """Test setting up a Skill object for the xarm_mobile_dual.unstack_bowls skill."""
    
    def setUp(self):
        # Define object type
        self.ObjectType = ObjectType
        
        # Define predicates - including parameterized SIDEOF
        self.ON = Predicate("ON", [self.ObjectType, self.ObjectType])
        self.STACK = Predicate("STACK", [self.ObjectType, self.ObjectType])
        self.SIDEOF = Predicate("SIDEOF", [self.ObjectType, self.ObjectType], parameter_names=["direction"])
        
        # Define objects from the skill configuration
        self.green_bowl = Object("green_bowl", self.ObjectType)
        self.red_bowl = Object("red_bowl", self.ObjectType)
        self.table = Object("table", self.ObjectType)
        
        # Define variables
        self.o1 = Variable("?o1", self.ObjectType)  # for green bowl
        self.o2 = Variable("?o2", self.ObjectType)  # for red bowl
        self.o3 = Variable("?o3", self.ObjectType)  # for table
    
    def test_unstack_bowls_skill(self):
        """Test setting up and grounding the unstack_bowls skill with parameterized predicates."""
        
        # ===== INITIAL CONDITION =====
        # (The green bowl is on the table) AND 
        # (The red bowl is on the table) AND 
        # (The green bowl is stack on the red bowl)
        green_bowl_on_table = self.ON(entities=[self.o1, self.o3])
        red_bowl_on_table = self.ON(entities=[self.o2, self.o3])
        green_stacked_on_red = self.STACK(entities=[self.o1, self.o2])
        
        initial_condition = Condition([green_bowl_on_table, red_bowl_on_table, green_stacked_on_red], [])
        
        # ===== TERMINAL CONDITION =====
        # (The green bowl is on the table) AND 
        # (The red bowl is on the table) AND 
        # (The green bowl is on the right of the red bowl)
        green_bowl_on_table_terminal = self.ON(entities=[self.o1, self.o3])
        red_bowl_on_table_terminal = self.ON(entities=[self.o2, self.o3])
        
        # This predicate has a parameter: "direction" = "right"
        green_right_of_red = self.SIDEOF(
            entities=[self.o1, self.o2],
            parameters={"direction": "?direction"}  # Use parameter variable
        )
        
        terminal_condition = Condition(
            [green_bowl_on_table_terminal, red_bowl_on_table_terminal, green_right_of_red], 
            []
        )
        terminal_condition_set = ConditionSet([terminal_condition])
        
        # ===== TEMPLATED INSTRUCTION =====
        # Template with variable references AND parameter references
        # Use ?direction parameter in the instruction text to make it reconfigurable
        templated_instruction = "unstack [?o1] and [?o2] on [?o3], and put the [?o1] on the [?direction] of the [?o2]"
        
        # ===== CREATE SKILL =====
        skill = Skill(
            skill_id="xarm_mobile_dual.unstack_bowls",
            robot_type="xarm_mobile_dual",
            initial_condition=initial_condition,
            terminal_conditions=terminal_condition_set,
            instruction=templated_instruction
        )
        
        # Print skill details before grounding
        print("\n=== SKILL CREATED ===")
        print(f"Skill ID: {skill.skill_id}")
        print(f"Un-grounded instruction: {skill.original_instruction}")
        print(f"Instruction variables: {skill.instruction_vars}")
        print(f"Instruction parameters: {skill.instruction_params}")
        
        # Print initial and terminal conditions 
        print("\n=== INITIAL CONDITION (BEFORE GROUNDING) ===")
        print(f"Initial condition: {initial_condition}")
        print(f"Variables: {[str(v) for v in initial_condition.variables]}")
        
        print("\n=== TERMINAL CONDITION (BEFORE GROUNDING) ===")
        print(f"Terminal condition: {terminal_condition_set}")
        print(f"Variables: {[str(v) for v in terminal_condition.variables]}")
        print(f"Parameters to be grounded: direction = ?direction")
        
        # Check attributes before grounding
        self.assertEqual(skill.skill_id, "xarm_mobile_dual.unstack_bowls")
        self.assertEqual(skill.robot_type, "xarm_mobile_dual")
        self.assertEqual(skill.instruction, templated_instruction)
        self.assertFalse(skill.grounded)
        
        # Save the lifted (ungrounded) skill to YAML
        current_dir = Path(__file__).parent
        lifted_skill_path = current_dir / "lifted_unstack_bowls_skill.yaml"
        skill.to_yaml(lifted_skill_path)
        print(f"\n=== SAVED LIFTED SKILL ===")
        print(f"Saved lifted skill to: {lifted_skill_path}")
        
        # Print the YAML file contents
        print("\n=== LIFTED SKILL YAML CONTENT ===")
        with open(lifted_skill_path, 'r') as f:
            print(f.read())
        
        # Create variable substitution
        var_substitution = {
            self.o1: self.green_bowl,
            self.o2: self.red_bowl, 
            self.o3: self.table
        }
        
        # Create parameter substitution for direction
        param_substitution = {
            "?direction": "right"  # Ground the direction parameter
        }
        
        # Print substitution details
        print("\n=== SUBSTITUTION DETAILS ===")
        print("Variable to Object mapping:")
        for var, obj in var_substitution.items():
            print(f"- {str(var)} -> {str(obj)}")
        
        print("\nParameter substitutions:")
        for param, value in param_substitution.items():
            print(f"- {param} -> {value}")
        
        # GROUND THE SKILL
        print("\n=== GROUNDING THE SKILL ===")
        skill.ground([var_substitution], param_substitution)
        print(f"Skill grounded status: {skill.grounded}")
        
        # Save the grounded skill to YAML
        grounded_skill_path = current_dir / "grounded_unstack_bowls_skill.yaml"
        skill.to_yaml(grounded_skill_path)
        print(f"\n=== SAVED GROUNDED SKILL ===")
        print(f"Saved grounded skill to: {grounded_skill_path}")
        
        # Print the YAML file contents
        print("\n=== GROUNDED SKILL YAML CONTENT ===")
        with open(grounded_skill_path, 'r') as f:
            print(f.read())
        
        # VERIFY GROUNDING COMPLETED
        self.assertTrue(skill.grounded)
        
        # VERIFY INSTRUCTION GROUNDING
        print("\n=== GROUNDED INSTRUCTION ===")
        print(f"Grounded instruction: {skill.instruction}")
        
        # The instruction should now contain the concrete object names and the direction parameter
        # Note: Current implementation keeps brackets around the parameter value
        expected_instruction = "unstack [green_bowl] and [red_bowl] on [table], and put the [green_bowl] on the [right] of the [red_bowl]"
        self.assertEqual(skill.instruction, expected_instruction)
        
        # VERIFY CONDITIONS AFTER GROUNDING
        # Initial condition
        init_cond_str = str(initial_condition)
        print("\n=== INITIAL CONDITION (AFTER GROUNDING) ===")
        print(f"Ground initial condition: {init_cond_str}")
        
        self.assertIn("green_bowl", init_cond_str)
        self.assertIn("red_bowl", init_cond_str)
        self.assertIn("table", init_cond_str)
        self.assertIn("ON", init_cond_str)
        self.assertIn("STACK", init_cond_str)
        
        # Terminal condition - should include parameters
        term_cond_str = str(terminal_condition_set)
        print("\n=== TERMINAL CONDITION (AFTER GROUNDING) ===")
        print(f"Ground terminal condition: {term_cond_str}")
        
        self.assertIn("green_bowl", term_cond_str)
        self.assertIn("red_bowl", term_cond_str)
        self.assertIn("table", term_cond_str)
        self.assertIn("ON", term_cond_str)
        self.assertIn("SIDEOF", term_cond_str)
        self.assertIn("direction=right", term_cond_str)  # Parameter should be grounded
        
        # Test loading skill from YAML
        loaded_lifted_skill = Skill.from_yaml(lifted_skill_path)
        print(f"\n=== LOADED LIFTED SKILL ===")
        print(f"Loaded skill ID: {loaded_lifted_skill.skill_id}")
        print(f"Loaded instruction: {loaded_lifted_skill.instruction}")
        print(f"Grounded status: {loaded_lifted_skill.grounded}")
        
        loaded_grounded_skill = Skill.from_yaml(grounded_skill_path)
        print(f"\n=== LOADED GROUNDED SKILL ===")
        print(f"Loaded skill ID: {loaded_grounded_skill.skill_id}")
        print(f"Loaded instruction: {loaded_grounded_skill.instruction}")
        print(f"Grounded status: {loaded_grounded_skill.grounded}")
    
    def test_direction_reconfigurability(self):
        """Test that the direction parameter can be reconfigured easily."""
        # Create a simplified version of the skill with just the direction parameter
        #initial_condition = Condition([], [])
        #terminal_condition = Condition([], [])
        #terminal_condition_set = ConditionSet([terminal_condition])
        
        # Templated instruction with direction parameter
        templated_instruction = "place bowl on the [?direction] side"
        
        # Create the skill
        skill = Skill(
            skill_id="test.direction_param",
            robot_type="test",
            instruction=templated_instruction
        )
        
        # Test different direction values
        directions = ["right", "left", "front", "back"]
        
        for direction in directions:
            # Create a copy of the skill for each test
            test_skill = Skill(
                skill_id=skill.skill_id,
                robot_type=skill.robot_type,
                instruction=templated_instruction
            )
            
            # Ground with the current direction
            param_sub = {"?direction": direction}
            test_skill.ground([{}], param_sub)
            
            # Check the instruction is correctly grounded
            # Note: Current implementation keeps brackets around parameter values
            expected = f"place bowl on the [{direction}] side"
            self.assertEqual(test_skill.instruction, expected)
            print(f"Successfully grounded '{direction}' direction: {test_skill.instruction}")
        
        print("\nDirection parameter reconfigurability test passed!")

if __name__ == "__main__":
    unittest.main() 