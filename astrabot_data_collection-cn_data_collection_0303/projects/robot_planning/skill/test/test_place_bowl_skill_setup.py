'''
Author: Zhexin Shen jefferyshen1015@gmail.com
Date: 2025-04-29 17:14:37
LastEditors: Zhexin Shen jefferyshen1015@gmail.com
LastEditTime: 2025-04-29 18:00:09
FilePath: /code/projects/robot_learning/robot_learning/planning/skill/test/test_place_bowl_skill_setup.py
Description: Test for the place_bowl_on_plate skill setup

'''
import unittest
from robot_planning.planning_utils.condition import Predicate, Condition, ConditionSet
from robot_planning.planning_utils.object import Object, Variable
from robot_planning.skill.skill_predicate import Skill

class ObjectType:
    name = "Object"
    parent = None

class TestPlaceBowlSkillSetup(unittest.TestCase):
    """Test setting up a Skill object for the place_bowl_on_plate skill."""
    
    def setUp(self):
        # Define object type
        self.ObjectType = ObjectType
        
        # Define predicates
        self.ON = Predicate("ON", [self.ObjectType, self.ObjectType])
        self.CONTAINS = Predicate("CONTAINS", [self.ObjectType, self.ObjectType])
        
        # Define objects - create once and reuse
        self.green_bowl = Object("green_bowl", self.ObjectType)
        self.green_plate = Object("green_plate", self.ObjectType)
        self.table = Object("table", self.ObjectType)
        self.pasta = Object("pasta", self.ObjectType)
        
        # Define variables - use simple but unique names
        self.o1 = Variable("?o1", self.ObjectType)  # for bowl
        self.o2 = Variable("?o2", self.ObjectType)  # for plate
        self.o3 = Variable("?o3", self.ObjectType)  # for table
        self.o4 = Variable("?o4", self.ObjectType)  # for pasta
    
    def test_skill_with_place_bowl_conditions(self):
        """Test setting up and grounding the place_bowl_on_plate skill with proper conditions."""
        # INITIAL CONDITION:
        # (The green bowl contains pasta) AND (The green plate is on the table) AND (The green bowl is on the table)
        bowl_contains_pasta = self.CONTAINS(entities=[self.o1, self.o4])
        plate_on_table = self.ON(entities=[self.o2, self.o3])
        bowl_on_table = self.ON(entities=[self.o1, self.o3])
        
        initial_condition = Condition([bowl_contains_pasta, plate_on_table, bowl_on_table], [])

        bowl_on_plate = self.ON(entities=[self.o1, self.o2])
        plate_on_table_terminal = self.ON(entities=[self.o2, self.o3])
        bowl_contains_pasta_terminal = self.CONTAINS(entities=[self.o1, self.o4])
        
        terminal_condition = Condition([bowl_on_plate, plate_on_table_terminal, bowl_contains_pasta_terminal], [])
        terminal_condition_set = ConditionSet([terminal_condition])
        templated_instruction = "place [?o1] on [?o2]"
        skill = Skill(
            skill_id="xarm_mobile_dual.place_bowl_on_plate",
            robot_type="xarm_mobile_dual",
            initial_condition=initial_condition,
            terminal_conditions=terminal_condition_set,
            instruction=templated_instruction
        )
        
        print("\n=== SKILL CREATED ===")
        print(f"Skill ID: {skill.skill_id}")
        print(f"Robot type: {skill.robot_type}")
        #print(f"Templated instruction: {skill.instruction}")
        print(f"Un-grounded instruction: {skill.original_instruction}")
        print(f"Instruction variables: {skill.instruction_vars}")
        print(f"Grounded status before substitution: {skill.grounded}")

        
        # Print initial condition details
        print("\n=== INITIAL CONDITION (BEFORE GROUNDING) ===")
        print(f"Initial condition string: {str(initial_condition)}")
        #print(f"Initial condition atoms: {[str(atom) for atom in initial_condition.atoms]}")
        print(f"Initial condition variables: {[str(var) for var in initial_condition.variables]}")
        
        # TERMINAL CONDITION:
        # (The green bowl is on the green plate) AND (The green plate is on the table) AND (The green bowl contains pasta)
        
        
        # Print terminal condition details
        print("\n=== TERMINAL CONDITION (BEFORE GROUNDING) ===")
        print(f"Terminal condition string: {str(terminal_condition_set)}")
        #print(f"Terminal condition atoms: {[str(atom) for atom in terminal_condition.atoms]}")
        print(f"Terminal condition variables: {[str(var) for var in terminal_condition.variables]}")
        
        # Use templated instruction with variable references
        
        
        # CREATE THE SKILL
        
        
        # Check key attributes before grounding
        self.assertEqual(skill.skill_id, "xarm_mobile_dual.place_bowl_on_plate")
        self.assertEqual(skill.robot_type, "xarm_mobile_dual")
        self.assertEqual(skill.instruction, templated_instruction)
        self.assertFalse(skill.grounded)
        
        # VERIFY VARIABLES
        vars_list = skill.variables
        print("\n=== SKILL VARIABLES ===")
        print(f"Variable count: {len(vars_list)}")
        for var in vars_list:
            print(f"- {str(var)} (Type: {var.type.name})")
        
        # Create variable substitution - map variables to concrete objects
        var_substitution = {
            self.o1: self.green_bowl,
            self.o2: self.green_plate,
            self.o3: self.table,
            self.o4: self.pasta
        }
        
        # Print substitution details
        print("\n=== SUBSTITUTION DETAILS ===")
        print("Variable to Object mapping:")
        for var, obj in var_substitution.items():
            print(f"- {str(var)} -> {str(obj)}")
        
        # We don't have parameter substitutions in this example, but if we did:
        param_substitution = None  # e.g. {"?direction": "right"} if needed
        if param_substitution:
            print("Parameter substitutions:")
            for param, value in param_substitution.items():
                print(f"- {param} -> {value}")
        else:
            print("No parameter substitutions used in this example")
        
        # GROUND THE SKILL
        print("\n=== GROUNDING THE SKILL ===")
        print(f"Calling skill.ground() with substitution list of length: {len([var_substitution])}")
        skill.ground([var_substitution], param_substitution)
        print(f"Skill grounded status after substitution: {skill.grounded}")
        
        # VERIFY GROUNDING COMPLETED
        self.assertTrue(skill.grounded)
        
        # VERIFY INSTRUCTION GROUNDING
        print("\n=== GROUNDED INSTRUCTION ===")
        #print(f"Original templated instruction: {templated_instruction}")
        print(f"Grounded instruction: {skill.instruction}")
        
        # The instruction should now contain the concrete object names
        self.assertEqual(skill.instruction, "place [green_bowl] on [green_plate]")
        
        # VERIFY CONDITIONS AFTER GROUNDING
        # We can't directly access the conditions in the skill, so we verify 
        # the conditions we passed to it, which should have been grounded
        
        # Verify ground initial condition has expected terms
        init_cond_str = str(initial_condition)
        print("\n=== INITIAL CONDITION (AFTER GROUNDING) ===")
        print(f"Ground initial condition: {init_cond_str}")
        #print(f"Ground initial atoms: {[str(atom) for atom in initial_condition.atoms]}")
        
        self.assertIn("green_bowl", init_cond_str)
        self.assertIn("pasta", init_cond_str)
        self.assertIn("CONTAINS", init_cond_str)
        self.assertIn("green_plate", init_cond_str)
        self.assertIn("table", init_cond_str)
        self.assertIn("ON", init_cond_str)
        
        # Verify ground terminal condition has expected terms
        term_cond_str = str(terminal_condition_set)
        print("\n=== TERMINAL CONDITION (AFTER GROUNDING) ===")
        print(f"Ground terminal condition: {term_cond_str}")
        #print(f"Ground terminal atoms: {[str(atom) for atom in terminal_condition.atoms]}")
        
        self.assertIn("green_bowl", term_cond_str)
        self.assertIn("green_plate", term_cond_str)
        self.assertIn("table", term_cond_str)
        self.assertIn("ON", term_cond_str)
        self.assertIn("pasta", term_cond_str)
        self.assertIn("CONTAINS", term_cond_str)
        
    def test_reset_skill(self):
        """Test that a skill can be reset after grounding."""
        # Create a simple skill with a templated instruction
        initial_condition = Condition([], [])
        terminal_condition_set = ConditionSet([])
        templated_instruction = "move [?o1] to [?o2]"
        
        skill = Skill(
            skill_id="test_resettable_skill",
            robot_type="test_robot",
            initial_condition=initial_condition,
            terminal_conditions=terminal_condition_set,
            instruction=templated_instruction
        )
        
        # Create a simple substitution
        var_substitution = {
            Variable("?o1", self.ObjectType): Object("object_a", self.ObjectType),
            Variable("?o2", self.ObjectType): Object("location_b", self.ObjectType)
        }
        
        # Ground the skill
        skill.ground([var_substitution])
        
        # Verify it's grounded
        self.assertTrue(skill.grounded)
        self.assertEqual(skill.instruction, "move [object_a] to [location_b]")
        
        # Reset the skill
        skill.reset()
        
        # Verify it's back to ungrounded state
        self.assertFalse(skill.grounded)
        self.assertEqual(skill.instruction, templated_instruction)
        
        print("\n=== RESET TEST PASSED ===")
        print(f"Original instruction: {templated_instruction}")
        print(f"Grounded instruction: move [object_a] to [location_b]")
        print(f"After reset: {skill.instruction}")

if __name__ == "__main__":
    unittest.main() 