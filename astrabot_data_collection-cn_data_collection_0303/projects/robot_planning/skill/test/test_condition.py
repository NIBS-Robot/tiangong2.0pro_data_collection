import unittest
from robot_planning.planning_utils.condition import Predicate, Condition, GroundAtom, ConditionSet, LiftedAtom
from robot_planning.planning_utils.object import Object, Variable

# Create proper type classes
class ObjectType:
    name = "Object"
    parent = None

class TestCondition(unittest.TestCase):
    def setUp(self):
        # Use the class directly, don't try to instantiate Type
        self.ObjectType = ObjectType
        
        # Define predicates with simple types
        self.ON = Predicate("ON", [self.ObjectType, self.ObjectType])
        self.CONTAIN = Predicate("CONTAIN", [self.ObjectType, self.ObjectType])
        self.IN = Predicate("IN", [self.ObjectType, self.ObjectType])
        
        # Define a parameterized predicate for spatial relationships
        self.SIDE_OF = Predicate("SIDE_OF", [self.ObjectType, self.ObjectType], parameter_names=["direction"])
        
        # Define all objects directly from the condition
        self.green_bowl = Object("green_bowl", self.ObjectType)
        self.table = Object("table", self.ObjectType)
        self.pot = Object("pot", self.ObjectType)
        self.pasta = Object("pasta", self.ObjectType)
        self.spoon = Object("spoon", self.ObjectType)
        self.spoon_holder = Object("spoon_holder", self.ObjectType)
        
        # Additional objects for reconfiguration testing
        self.red_bowl = Object("red_bowl", self.ObjectType)
        self.countertop = Object("countertop", self.ObjectType)
        self.small_pot = Object("small_pot", self.ObjectType)
        self.ziti = Object("ziti", self.ObjectType)
        self.fork = Object("fork", self.ObjectType)
        self.drawer = Object("drawer", self.ObjectType)
    
    def test_direct_ground_condition(self):
        """Test the specific condition: 
        '(The green bowl is on the table) AND (The pot contains pasta) AND (The spoon is in the spoon holder)'
        """
        # Create ground atoms directly since we already know the objects
        on_atom = self.ON(entities=[self.green_bowl, self.table])
        contain_atom = self.CONTAIN(entities=[self.pot, self.pasta])
        in_atom = self.IN(entities=[self.spoon, self.spoon_holder])
        
        # Create condition with ground atoms
        condition = Condition([on_atom, contain_atom, in_atom], [])
        
        # Print the condition
        print(f"Condition: {condition}")
        
        # Check that all atoms are ground atoms
        self.assertTrue(all(isinstance(atom, GroundAtom) for atom in condition.atoms))
        
        # Test that the condition holds (if implemented)
        # self.assertTrue(condition.holds())
    
    def test_lifted_to_ground_condition(self):
        """Test creating the condition using variables first, then grounding it."""
        # Create variables
        x_bowl = Variable("?x_bowl", self.ObjectType)
        x_table = Variable("?x_table", self.ObjectType)
        x_pot = Variable("?x_pot", self.ObjectType)
        x_pasta = Variable("?x_pasta", self.ObjectType)
        x_spoon = Variable("?x_spoon", self.ObjectType)
        x_holder = Variable("?x_holder", self.ObjectType)
        
        # Create lifted atoms
        on_atom = self.ON(entities=[x_bowl, x_table])
        contain_atom = self.CONTAIN(entities=[x_pot, x_pasta])
        in_atom = self.IN(entities=[x_spoon, x_holder])
        
        # Create lifted condition
        lifted_condition = Condition([on_atom, contain_atom, in_atom], [])
        print(f"Lifted condition: {lifted_condition}")
        
        # Create substitution
        substitution = {
            x_bowl: self.green_bowl,
            x_table: self.table,
            x_pot: self.pot,
            x_pasta: self.pasta, 
            x_spoon: self.spoon,
            x_holder: self.spoon_holder
        }
        
        # Ground the condition
        lifted_condition.ground([substitution])
        
        # Print the grounded condition
        print(f"Grounded condition: {lifted_condition}")
        
        # Check that all atoms are ground atoms
        self.assertTrue(all(isinstance(atom, GroundAtom) for atom in lifted_condition.atoms))
    
    def test_reconfigurability(self):
        """Test that the same condition structure can be used with different objects."""
        # Create variables
        x_bowl = Variable("?x_bowl", self.ObjectType)
        x_surface = Variable("?x_surface", self.ObjectType)
        x_container = Variable("?x_container", self.ObjectType)
        x_food = Variable("?x_food", self.ObjectType)
        x_utensil = Variable("?x_utensil", self.ObjectType)
        x_storage = Variable("?x_storage", self.ObjectType)
        
        # Create lifted atoms
        on_atom = self.ON(entities=[x_bowl, x_surface])
        contain_atom = self.CONTAIN(entities=[x_container, x_food])
        in_atom = self.IN(entities=[x_utensil, x_storage])
        
        # Create lifted condition
        lifted_condition = Condition([on_atom, contain_atom, in_atom], [])
        print(f"Original lifted condition: {lifted_condition}")
        
        # Create multiple substitutions for different configurations
        original_substitution = {
            x_bowl: self.green_bowl,
            x_surface: self.table,
            x_container: self.pot,
            x_food: self.pasta, 
            x_utensil: self.spoon,
            x_storage: self.spoon_holder
        }
        
        alternate_substitution = {
            x_bowl: self.red_bowl,
            x_surface: self.countertop,
            x_container: self.small_pot,
            x_food: self.ziti, 
            x_utensil: self.fork,
            x_storage: self.drawer
        }
        
        # Test original configuration
        original_condition = Condition([on_atom, contain_atom, in_atom], [])
        original_condition.ground([original_substitution])
        print(f"Original configuration: {original_condition}")
        
        # Test alternate configuration
        alternate_condition = Condition([on_atom, contain_atom, in_atom], [])
        alternate_condition.ground([alternate_substitution])
        print(f"Alternate configuration: {alternate_condition}")
        
        # Verify both are grounded correctly
        self.assertTrue(all(isinstance(atom, GroundAtom) for atom in original_condition.atoms))
        self.assertTrue(all(isinstance(atom, GroundAtom) for atom in alternate_condition.atoms))
        
        # Verify they have different string representations
        self.assertNotEqual(str(original_condition), str(alternate_condition))
        
        # Check the expected content
        self.assertIn("green_bowl", str(original_condition))
        self.assertIn("red_bowl", str(alternate_condition))
        self.assertIn("ziti", str(alternate_condition))
        self.assertIn("drawer", str(alternate_condition))
    
    def test_parameterized_predicate_condition(self):
        """Test the natural language condition: {green bowl} is on the {right} side of the {red bowl}
        where the green bowl and red bowl are objects, and right is the direction parameter.
        """
        # Method 1: Direct ground condition with direction as a parameter
        # Creates a ground atom representing "green_bowl is on the right side of red_bowl"
        # Ground objects with ground parameters
        ground_atom = self.SIDE_OF(
            entities=[self.green_bowl, self.red_bowl],
            parameters={"direction": "right"}  # Ground parameter value
        )
        
        # Create condition with the ground atom
        ground_condition = Condition([ground_atom], [])
        
        print(f"Ground condition with parameters: {ground_condition}")
        
        # Check that all atoms are ground atoms
        self.assertTrue(all(isinstance(atom, GroundAtom) for atom in ground_condition.atoms))
        
        # Method 2: Using variables and parameter variables
        x_obj1 = Variable("?x_obj1", self.ObjectType)
        x_obj2 = Variable("?x_obj2", self.ObjectType)
        
        # Create atoms with variable entities and parameter variables
        right_direction_atom = self.SIDE_OF(
            entities=[x_obj1, x_obj2],
            parameters={"direction": "?x_direction"}  # Parameter variable
        )
        
        left_direction_atom = self.SIDE_OF(
            entities=[x_obj1, x_obj2],
            parameters={"direction": "?x_direction"}  # Same parameter variable
        )
        
        front_direction_atom = self.SIDE_OF(
            entities=[x_obj1, x_obj2],
            parameters={"direction": "?x_direction"}  # Same parameter variable
        )
        
        behind_direction_atom = self.SIDE_OF(
            entities=[x_obj1, x_obj2],
            parameters={"direction": "?x_direction"}  # Same parameter variable
        )
        
        # Create separate conditions with these atoms
        directions = ["right", "left", "front", "behind"]
        atoms = [right_direction_atom, left_direction_atom, front_direction_atom, behind_direction_atom]
        
        for direction, atom in zip(directions, atoms):
            # Create a lifted condition with this atom
            lifted_condition = Condition([atom], [])
            
            # Create entity and parameter substitutions
            entity_sub = {
                x_obj1: self.green_bowl,
                x_obj2: self.red_bowl
            }
            
            param_sub = {
                "?x_direction": direction  # Each gets a different direction
            }
            
            # Ground the condition
            lifted_condition.ground([entity_sub], param_sub)
            
            # Print the grounded condition
            print(f"{direction.capitalize()} direction condition: {lifted_condition}")
            
            # Verify the condition includes the direction parameter
            self.assertIn(f"direction={direction}", str(lifted_condition))
            self.assertIn("green_bowl", str(lifted_condition))
            self.assertIn("red_bowl", str(lifted_condition))
        
        # Method 3: Test complex condition with multiple parameters
        # Create variables and parameter variables
        complex_x_obj1 = Variable("?complex_obj1", self.ObjectType)
        complex_x_obj2 = Variable("?complex_obj2", self.ObjectType)
        complex_x_surface = Variable("?complex_surface", self.ObjectType)
        
        # Create a complex condition with multiple atoms and parameter variables
        complex_condition = Condition([
            self.SIDE_OF(
                entities=[complex_x_obj1, complex_x_obj2],
                parameters={"direction": "?complex_direction"}
            ),
            self.ON(entities=[complex_x_obj1, complex_x_surface])
        ], [])
        
        # Create entity and parameter substitutions
        complex_entity_sub = {
            complex_x_obj1: self.green_bowl,
            complex_x_obj2: self.red_bowl,
            complex_x_surface: self.table
        }
        
        complex_param_sub = {
            "?complex_direction": "right"
        }
        
        # Ground the complex condition
        complex_condition.ground([complex_entity_sub], complex_param_sub)
        
        print(f"Complex parameterized condition: {complex_condition}")
        
        # Verify the complex condition
        self.assertIn("green_bowl", str(complex_condition))
        self.assertIn("direction=right", str(complex_condition))
        self.assertIn("red_bowl", str(complex_condition))
        self.assertIn("ON", str(complex_condition))
        self.assertIn("table", str(complex_condition))
    
    def test_condition_set(self):
        """Test the ConditionSet class with the improved string representation that includes parentheses."""
        # Create first condition: green bowl is on the table
        condition1 = Condition([self.ON(entities=[self.green_bowl, self.table])], [])
        
        # Create second condition: green bowl is on countertop
        condition2 = Condition([self.ON(entities=[self.green_bowl, self.countertop])], [])
        
        # Create third condition with multiple atoms:
        # pot contains pasta AND spoon is in spoon holder
        condition3 = Condition([
            self.CONTAIN(entities=[self.pot, self.pasta]),
            self.IN(entities=[self.spoon, self.spoon_holder])
        ], [])
        
        # Create a condition set with a single condition
        single_condition_set = ConditionSet([condition1])
        print(f"Single condition set: {single_condition_set}")
        
        # Create a condition set with multiple conditions
        multi_condition_set = ConditionSet([condition1, condition2, condition3])
        print(f"Multiple condition set: {multi_condition_set}")
        
        # Verify that the string representation includes parentheses around each condition
        # and OR between conditions
        self.assertIn("(", str(multi_condition_set))
        self.assertIn(")", str(multi_condition_set))
        self.assertIn(" OR ", str(multi_condition_set))
        
        # Verify that the parentheses are properly placed around each condition
        condition_str = str(multi_condition_set)
        condition1_str = str(condition1)
        condition2_str = str(condition2)
        condition3_str = str(condition3)
        
        self.assertIn(f"({condition1_str})", condition_str)
        self.assertIn(f"({condition2_str})", condition_str)
        self.assertIn(f"({condition3_str})", condition_str)
        
        # Test with lifted variables
        x_obj = Variable("?x_obj", self.ObjectType)
        x_surface = Variable("?x_surface", self.ObjectType)
        x_other = Variable("?x_other", self.ObjectType)
        
        # Create fully lifted conditions
        lifted_condition1 = Condition([self.ON(entities=[x_obj, x_surface])], [])
        
        # All variables and all parameter variables (starting with ?)
        lifted_condition2 = Condition([
            self.SIDE_OF(entities=[x_obj, x_other], parameters={"direction": "?x_direction"})
        ], [])
        
        lifted_condition_set = ConditionSet([lifted_condition1, lifted_condition2])
        
        # Create substitutions
        entity_sub = {
            x_obj: self.green_bowl,
            x_surface: self.table,
            x_other: self.red_bowl
        }
        
        param_sub = {
            "?x_direction": "right"
        }
        
        # Ground the condition set
        lifted_condition_set.ground([entity_sub], param_sub)
        
        print(f"Grounded condition set: {lifted_condition_set}")
        
        # Verify the condition set is properly grounded and formatted with parentheses
        self.assertIn("green_bowl", str(lifted_condition_set))
        self.assertIn("table", str(lifted_condition_set))
        self.assertIn("red_bowl", str(lifted_condition_set))
        self.assertIn("direction=right", str(lifted_condition_set))
        self.assertIn(" OR ", str(lifted_condition_set))
        self.assertIn("(", str(lifted_condition_set))
        self.assertIn(")", str(lifted_condition_set))
    
    def test_variable_parameters(self):
        """Test using variables in parameters that get grounded during substitution."""
        # Create variables
        x_obj1 = Variable("?x_obj1", self.ObjectType)
        x_obj2 = Variable("?x_obj2", self.ObjectType)
        
        # 1. Test with variable as parameter (as a string)
        variable_param_atom = self.SIDE_OF(
            entities=[x_obj1, x_obj2],
            parameters={"direction": "?x_direction"}  # Use string starting with ? for variable parameter
        )
        
        # Create a condition with the variable parameter
        variable_param_condition = Condition([variable_param_atom], [])
        
        print(f"Condition with variable parameter: {variable_param_condition}")
        
        # Verify the variable appears in the string representation
        self.assertIn("?x_direction", str(variable_param_condition))
        
        # 2. Create separate entity and parameter substitutions
        entity_sub = {
            x_obj1: self.green_bowl,
            x_obj2: self.red_bowl
        }
        
        param_sub = {
            "?x_direction": "right"  # Direct string value for the parameter
        }
        
        # Ground the condition with both substitutions
        variable_param_condition.ground([entity_sub], param_sub)
        
        print(f"Grounded variable parameter condition: {variable_param_condition}")
        
        # Verify the condition has been properly grounded
        self.assertTrue(all(isinstance(atom, GroundAtom) for atom in variable_param_condition.atoms))
        self.assertIn("green_bowl", str(variable_param_condition))
        self.assertIn("red_bowl", str(variable_param_condition))
        self.assertIn("direction=right", str(variable_param_condition))
        self.assertNotIn("?x_direction", str(variable_param_condition))
        
        # 3. Test with multiple variable parameters
        multi_var_atom = self.SIDE_OF(
            entities=[x_obj1, x_obj2],
            parameters={"direction": "?x_direction", "distance": "?x_distance"}
        )
        
        multi_var_condition = Condition([multi_var_atom], [])
        
        print(f"Condition with multiple variable parameters: {multi_var_condition}")
        
        # Parameter substitution with multiple values
        multi_param_sub = {
            "?x_direction": "right",
            "?x_distance": "10cm"  # Can be any string value
        }
        
        # Ground the condition
        multi_var_condition.ground([entity_sub], multi_param_sub)
        
        print(f"Grounded multiple variable parameters: {multi_var_condition}")
        
        # Verify all parameters are properly grounded
        self.assertIn("direction=right", str(multi_var_condition))
        self.assertIn("distance=10cm", str(multi_var_condition))
        
        # 4. Test with conditions that are already ground in both entities and parameters
        ground_atom = self.SIDE_OF(
            entities=[self.green_bowl, self.red_bowl],
            parameters={"direction": "right", "visible": "true"}  # All parameters are ground values
        )
        
        ground_condition = Condition([ground_atom], [])
        
        print(f"Condition with ground parameters: {ground_condition}")
        
        # Verify all parameters are properly represented
        self.assertIn("direction=right", str(ground_condition))
        self.assertIn("visible=true", str(ground_condition))
        
        # 5. Test with multiple conditions and variable parameters in a ConditionSet
        condition1 = Condition([
            self.SIDE_OF(entities=[x_obj1, x_obj2], parameters={"direction": "?x_direction"})
        ], [])
        
        condition2 = Condition([
            self.SIDE_OF(entities=[x_obj2, x_obj1], parameters={"direction": "?opposite_direction"})
        ], [])
        
        # Create a ConditionSet
        condition_set = ConditionSet([condition1, condition2])
        
        print(f"Condition set with variable parameters: {condition_set}")
        
        # Parameter substitution for both directions
        direction_param_sub = {
            "?x_direction": "right",
            "?opposite_direction": "left"
        }
        
        # Ground the ConditionSet with entity and parameter substitutions
        condition_set.ground([entity_sub], direction_param_sub)
        
        print(f"Grounded condition set: {condition_set}")
        
        # Verify the parameters in all conditions are properly handled
        self.assertIn("direction=right", str(condition_set))
        self.assertIn("direction=left", str(condition_set))
    
    def test_parameter_reconfigurability(self):
        """Test that the same condition structure can be used with different parameter configurations."""
        # Create entity variables
        x_obj1 = Variable("?x_obj1", self.ObjectType)
        x_obj2 = Variable("?x_obj2", self.ObjectType)
        
        # Create a condition with parameter variables
        condition_template = Condition([
            self.SIDE_OF(
                entities=[x_obj1, x_obj2],
                parameters={"direction": "?direction", "distance": "?distance"}
            )
        ], [])
        
        print(f"Parameter condition template: {condition_template}")
        
        # Create entity substitution (same for all configurations)
        entity_sub = {
            x_obj1: self.green_bowl,
            x_obj2: self.red_bowl
        }
        
        # Create multiple parameter configurations
        config1_params = {
            "?direction": "right",
            "?distance": "near"
        }
        
        config2_params = {
            "?direction": "left",
            "?distance": "far"
        }
        
        config3_params = {
            "?direction": "front",
            "?distance": "adjacent"
        }
        
        # Create multiple copies of the same condition template
        condition1 = Condition(list(condition_template.atoms), [])
        condition2 = Condition(list(condition_template.atoms), [])
        condition3 = Condition(list(condition_template.atoms), [])
        
        # Ground each with different parameter configurations
        condition1.ground([entity_sub], config1_params)
        condition2.ground([entity_sub], config2_params)
        condition3.ground([entity_sub], config3_params)
        
        print(f"Configuration 1: {condition1}")
        print(f"Configuration 2: {condition2}")
        print(f"Configuration 3: {condition3}")
        
        # Verify they all have the same entities but different parameters
        self.assertIn("green_bowl", str(condition1))
        self.assertIn("green_bowl", str(condition2))
        self.assertIn("green_bowl", str(condition3))
        
        self.assertIn("red_bowl", str(condition1))
        self.assertIn("red_bowl", str(condition2))
        self.assertIn("red_bowl", str(condition3))
        
        # Verify each has different parameter values
        self.assertIn("direction=right", str(condition1))
        self.assertIn("distance=near", str(condition1))
        
        self.assertIn("direction=left", str(condition2))
        self.assertIn("distance=far", str(condition2))
        
        self.assertIn("direction=front", str(condition3))
        self.assertIn("distance=adjacent", str(condition3))
        
        # Test that all conditions are properly grounded
        self.assertTrue(all(isinstance(atom, GroundAtom) for atom in condition1.atoms))
        self.assertTrue(all(isinstance(atom, GroundAtom) for atom in condition2.atoms))
        self.assertTrue(all(isinstance(atom, GroundAtom) for atom in condition3.atoms))
        
        # Combine different configurations into a ConditionSet
        condition_set = ConditionSet([condition1, condition2, condition3])
        print(f"Combined parameter configurations: {condition_set}")
        
        # Verify that the ConditionSet properly represents all configurations
        self.assertIn("right", str(condition_set))
        self.assertIn("left", str(condition_set))
        self.assertIn("front", str(condition_set))
        self.assertIn("near", str(condition_set))
        self.assertIn("far", str(condition_set))
        self.assertIn("adjacent", str(condition_set))

    def test_parameter_enforcement(self):
        """Test that the parameter type enforcement is working correctly.
        
        Rules to enforce:
        1. LiftedAtom must have all parameters as variables (starting with "?")
        2. GroundAtom must have all parameters as ground values (not starting with "?")
        3. Cannot mix variable and ground parameters in the same atom
        """
        # Create variables and objects for testing
        x_obj1 = Variable("?x_obj1", self.ObjectType)
        x_obj2 = Variable("?x_obj2", self.ObjectType)
        
        # VALID CASES
        
        # 1. Valid: Lifted entities with lifted parameters
        try:
            valid_lifted_atom = self.SIDE_OF(
                entities=[x_obj1, x_obj2],
                parameters={"direction": "?x_direction", "distance": "?x_distance"}
            )
            print(f"Valid lifted atom: {valid_lifted_atom}")
            self.assertTrue(isinstance(valid_lifted_atom, LiftedAtom))
            self.assertIn("?x_direction", str(valid_lifted_atom))
            self.assertIn("?x_distance", str(valid_lifted_atom))
        except ValueError as e:
            self.fail(f"Unexpected error with valid lifted atom: {e}")
        
        # 2. Valid: Lifted entities with no parameters
        try:
            valid_lifted_no_params = self.ON(entities=[x_obj1, x_obj2])
            print(f"Valid lifted atom with no parameters: {valid_lifted_no_params}")
            self.assertTrue(isinstance(valid_lifted_no_params, LiftedAtom))
        except ValueError as e:
            self.fail(f"Unexpected error with valid lifted atom (no params): {e}")
        
        # 3. Valid: Ground entities with ground parameters
        try:
            valid_ground_atom = self.SIDE_OF(
                entities=[self.green_bowl, self.table],
                parameters={"direction": "right", "distance": "10cm"}
            )
            print(f"Valid ground atom: {valid_ground_atom}")
            self.assertTrue(isinstance(valid_ground_atom, GroundAtom))
            self.assertIn("direction=right", str(valid_ground_atom))
            self.assertIn("distance=10cm", str(valid_ground_atom))
        except ValueError as e:
            self.fail(f"Unexpected error with valid ground atom: {e}")
        
        # 4. Valid: Ground entities with no parameters
        try:
            valid_ground_no_params = self.ON(entities=[self.green_bowl, self.table])
            print(f"Valid ground atom with no parameters: {valid_ground_no_params}")
            self.assertTrue(isinstance(valid_ground_no_params, GroundAtom))
        except ValueError as e:
            self.fail(f"Unexpected error with valid ground atom (no params): {e}")
        
        # INVALID CASES
        
        # 1. Invalid: Lifted entities with mixed parameters
        try:
            self.SIDE_OF(
                entities=[x_obj1, x_obj2],
                parameters={"direction": "?x_direction", "distance": "10cm"}  # Mixed
            )
            self.fail("Should have raised ValueError for lifted entities with mixed parameters")
        except ValueError as e:
            print(f"Correctly caught error: {e}")
            self.assertIn("mix", str(e).lower())
        
        # 2. Invalid: Ground entities with lifted parameters
        try:
            self.SIDE_OF(
                entities=[self.green_bowl, self.table],
                parameters={"direction": "?x_direction"}  # Lifted param with ground entities
            )
            self.fail("Should have raised ValueError for ground entities with lifted parameters")
        except ValueError as e:
            print(f"Correctly caught error: {e}")
            self.assertIn("ground entities with lifted parameters", str(e).lower())
        
        # 3. Invalid: Mixed entities
        try:
            self.ON(entities=[self.green_bowl, x_obj2])  # Explicitly mix Object and Variable
            
            self.fail("Should have raised ValueError for mixed entities")
        except ValueError as e:
            print(f"Correctly caught error: {e}")
            self.assertIn("mix of variables and objects", str(e).lower())

    def test_parameter_substitution_errors(self):
        """Test that appropriate errors are raised when parameter substitutions are missing."""
        # Create variables for entities
        x_obj1 = Variable("?x_obj1", self.ObjectType)
        x_obj2 = Variable("?x_obj2", self.ObjectType)
        
        # Create an atom with parameter variables
        atom_with_params = self.SIDE_OF(
            entities=[x_obj1, x_obj2],
            parameters={"direction": "?x_direction", "distance": "?x_distance"}
        )
        
        # Create a condition with the atom
        condition = Condition([atom_with_params], [])
        
        # Create entity substitution (complete)
        entity_sub = {
            x_obj1: self.green_bowl,
            x_obj2: self.red_bowl
        }
        
        # 1. Test with missing parameter substitution
        try:
            # No param_sub provided
            condition.ground([entity_sub])
            self.fail("Should have raised ValueError for missing parameter substitution")
        except ValueError as e:
            print(f"Correctly caught error for missing param_sub: {e}")
            self.assertIn("no substitution provided", str(e).lower())
        
        # 2. Test with incomplete parameter substitution
        try:
            # Only one parameter provided, missing ?x_distance
            incomplete_param_sub = {
                "?x_direction": "right"
                # Missing ?x_distance
            }
            condition.ground([entity_sub], incomplete_param_sub)
            self.fail("Should have raised ValueError for incomplete parameter substitution")
        except ValueError as e:
            print(f"Correctly caught error for incomplete param_sub: {e}")
            self.assertIn("no substitution provided", str(e).lower())
            self.assertIn("?x_distance", str(e))
        
        # 3. Test with complete parameter substitution (should succeed)
        try:
            complete_param_sub = {
                "?x_direction": "right",
                "?x_distance": "near"
            }
            # Create a new condition (since the previous one might be in a bad state)
            new_condition = Condition([atom_with_params], [])
            new_condition.ground([entity_sub], complete_param_sub)
            print(f"Successfully grounded with complete substitutions: {new_condition}")
            self.assertTrue(all(isinstance(atom, GroundAtom) for atom in new_condition.atoms))
            self.assertIn("direction=right", str(new_condition))
            self.assertIn("distance=near", str(new_condition))
        except ValueError as e:
            self.fail(f"Unexpected error with complete substitutions: {e}")
        
        # 4. Test a more complex case with a ConditionSet
        try:
            # Create a second atom with different parameters
            another_atom = self.SIDE_OF(
                entities=[x_obj2, x_obj1],  # Reversed
                parameters={"direction": "?opposite_direction"}
            )
            
            # Create conditions and a condition set
            condition1 = Condition([atom_with_params], [])
            condition2 = Condition([another_atom], [])
            condition_set = ConditionSet([condition1, condition2])
            
            # Incomplete param_sub - missing a parameter for condition1
            partial_param_sub = {
                "?x_direction": "right",
                # Missing ?x_distance
                "?opposite_direction": "left"
            }
            
            condition_set.ground([entity_sub], partial_param_sub)
            self.fail("Should have raised ValueError for incomplete parameter substitution in ConditionSet")
        except ValueError as e:
            print(f"Correctly caught error in ConditionSet: {e}")
            self.assertIn("failed to ground", str(e).lower())
            self.assertIn("?x_distance", str(e))

if __name__ == "__main__":
    unittest.main() 