"""
Condition Parsing Module

This module provides utilities for parsing complex logical conditions with AND/OR operators
and nested parentheses. It's designed to handle robot skill conditions and other logical expressions.

Author: AI Assistant
Date: 2025-01-14
"""

import re
from typing import List, Tuple, Optional
from dataclasses import dataclass


@dataclass
class ParsedCondition:
    """Represents a parsed condition with its components."""
    original: str
    parts: List[str]
    operators: List[str]
    depth: int


class ConditionParser:
    """A robust parser for logical conditions with AND/OR operators and nested parentheses."""
    
    def __init__(self):
        self.and_pattern = r'\s+AND\s+'
        self.or_pattern = r'\s+OR\s+'
    
    def parse_condition_parts(self, condition: str) -> List[str]:
        """
        Parse a condition string and split it into individual parts using recursive descent parsing.
        
        This properly handles nested parentheses and splits at both AND and OR operators.
        
        Args:
            condition: The condition string to parse
            
        Returns:
            List of individual condition parts
            
        Examples:
            >>> parser = ConditionParser()
            >>> parser.parse_condition_parts("(A) AND (B)")
            ['A', 'B']
            >>> parser.parse_condition_parts("(A) OR (B)")
            ['A', 'B']
            >>> parser.parse_condition_parts("(A) AND ((B) OR (C))")
            ['A', 'B', 'C']
        """
        def tokenize(text: str) -> List[str]:
            """Tokenize the condition string into tokens."""
            tokens = []
            i = 0
            current_token = ""
            
            while i < len(text):
                char = text[i]
                
                if char in "()":
                    if current_token.strip():
                        tokens.append(current_token.strip())
                        current_token = ""
                    tokens.append(char)
                elif char == " ":
                    # Check for AND/OR operators
                    if i + 4 <= len(text) and text[i:i+4] == " AND":
                        if current_token.strip():
                            tokens.append(current_token.strip())
                            current_token = ""
                        tokens.append("AND")
                        i += 3  # Skip "AND"
                    elif i + 3 <= len(text) and text[i:i+3] == " OR":
                        if current_token.strip():
                            tokens.append(current_token.strip())
                            current_token = ""
                        tokens.append("OR")
                        i += 2  # Skip "OR"
                    else:
                        current_token += char
                else:
                    current_token += char
                
                i += 1
            
            if current_token.strip():
                tokens.append(current_token.strip())
            
            return tokens
        
        def parse_expression(tokens: List[str], pos: int) -> Tuple[List[str], int]:
            """Parse an expression and return list of atomic conditions and new position."""
            parts = []
            
            while pos < len(tokens):
                token = tokens[pos]
                
                if token == "(":
                    # Find matching closing parenthesis
                    paren_count = 1
                    start_pos = pos + 1
                    pos += 1
                    
                    while pos < len(tokens) and paren_count > 0:
                        if tokens[pos] == "(":
                            paren_count += 1
                        elif tokens[pos] == ")":
                            paren_count -= 1
                        pos += 1
                    
                    # Extract content inside parentheses
                    inner_tokens = tokens[start_pos:pos-1]
                    if inner_tokens:
                        inner_parts, _ = parse_expression(inner_tokens, 0)
                        parts.extend(inner_parts)
                
                elif token == ")":
                    # End of current expression
                    break
                
                elif token in ["AND", "OR"]:
                    # Skip operators - they just separate parts
                    pos += 1
                
                else:
                    # Atomic condition
                    parts.append(token)
                    pos += 1
            
            return parts, pos
        
        # Clean and tokenize the input
        condition = condition.strip()
        if not condition:
            return []
        
        tokens = tokenize(condition)
        if not tokens:
            return []
        
        # Parse the expression
        parts, _ = parse_expression(tokens, 0)
        
        # Clean up the parts
        cleaned_parts = []
        for part in parts:
            part = part.strip()
            if part and part not in ["AND", "OR", "(", ")"]:
                cleaned_parts.append(part)
        
        return cleaned_parts
    
    def parse_condition_with_metadata(self, condition: str) -> ParsedCondition:
        """
        Parse a condition and return detailed metadata about the parsing.
        
        Args:
            condition: The condition string to parse
            
        Returns:
            ParsedCondition object with original text, parts, operators, and depth
        """
        parts = self.parse_condition_parts(condition)
        
        # Count operators in original condition
        and_count = len(re.findall(self.and_pattern, condition))
        or_count = len(re.findall(self.or_pattern, condition))
        
        # Calculate nesting depth
        max_depth = 0
        current_depth = 0
        for char in condition:
            if char == '(':
                current_depth += 1
                max_depth = max(max_depth, current_depth)
            elif char == ')':
                current_depth -= 1
        
        return ParsedCondition(
            original=condition,
            parts=parts,
            operators=['AND'] * and_count + ['OR'] * or_count,
            depth=max_depth
        )
    
    def validate_condition(self, condition: str) -> Tuple[bool, Optional[str]]:
        """
        Validate that a condition string is properly formatted.
        
        Args:
            condition: The condition string to validate
            
        Returns:
            Tuple of (is_valid, error_message)
        """
        # Check for balanced parentheses
        paren_count = 0
        for char in condition:
            if char == '(':
                paren_count += 1
            elif char == ')':
                paren_count -= 1
                if paren_count < 0:
                    return False, "Unbalanced parentheses: closing ')' without opening '('"
        
        if paren_count != 0:
            return False, f"Unbalanced parentheses: {paren_count} unclosed opening parentheses"
        
        # Check for invalid lowercase operators
        invalid_ops = re.findall(r'\s+(?:and|or)\s+', condition, re.IGNORECASE)
        if invalid_ops:
            # Filter out valid uppercase operators
            actual_invalid = [op for op in invalid_ops if op.strip().upper() != op.strip()]
            if actual_invalid:
                return False, f"Invalid operators found (use AND/OR): {actual_invalid}"
        
        # Check for empty conditions
        if not condition.strip():
            return False, "Empty condition"
        
        return True, None


def test_condition_parsing():
    """Comprehensive test suite for condition parsing functionality."""
    
    parser = ConditionParser()
    
    # Test cases with expected results
    test_cases = [
        # Simple cases
        {
            "input": "(<glasses> is on <table>)",
            "expected": ["<glasses> is on <table>"],
            "description": "Simple single condition"
        },
        {
            "input": "(<glasses> is on <table>) AND (<pink_glasses_box> is on <table>)",
            "expected": ["<glasses> is on <table>", "<pink_glasses_box> is on <table>"],
            "description": "Simple AND condition"
        },
        {
            "input": "(<item1> is red) OR (<item2> is blue)",
            "expected": ["<item1> is red", "<item2> is blue"],
            "description": "Simple OR condition"
        },
        
        # Complex nested cases
        {
            "input": "(<glasses> is not visible) AND ((<pink_glasses_box> is on <table>) OR (<pink_glasses_box> is held by the robot arm))",
            "expected": ["<glasses> is not visible", "<pink_glasses_box> is on <table>", "<pink_glasses_box> is held by the robot arm"],
            "description": "Complex nested: AND with nested OR"
        },
        {
            "input": "(<pink_glass_box> is in <blue_travel_bag>) AND (<blue_travel_bag> is on <table>) AND (<pink_glass_box> is not on <table> directly)",
            "expected": ["<pink_glass_box> is in <blue_travel_bag>", "<blue_travel_bag> is on <table>", "<pink_glass_box> is not on <table> directly"],
            "description": "Triple AND condition"
        },
        {
            "input": "((<a> is true) AND (<b> is false)) OR (<c> is true)",
            "expected": ["<a> is true", "<b> is false", "<c> is true"],
            "description": "Complex nested: OR with nested AND"
        },
        
        # Deeply nested cases
        {
            "input": "(((<a> is true) AND (<b> is false)) AND (<c> is true)) AND (<d> is false)",
            "expected": ["<a> is true", "<b> is false", "<c> is true", "<d> is false"],
            "description": "Deeply nested AND conditions"
        },
        {
            "input": "((<a> is true) AND ((<b> is false) AND (<c> is true))) AND (<d> is false)",
            "expected": ["<a> is true", "<b> is false", "<c> is true", "<d> is false"],
            "description": "Complex nested AND with multiple levels"
        },
        
        # Edge cases
        {
            "input": "(((<a> is true) AND (<b> is false)) OR ((<c> is true) AND (<d> is false))) AND (<e> is true)",
            "expected": ["<a> is true", "<b> is false", "<c> is true", "<d> is false", "<e> is true"],
            "description": "Complex nested: AND with deeply nested OR conditions"
        },
        {
            "input": "(((<a> is true) AND (<b> is false)) AND ((<c> is true) OR (<d> is false))) AND (<e> is true)",
            "expected": ["<a> is true", "<b> is false", "<c> is true", "<d> is false", "<e> is true"],
            "description": "Very complex nested conditions"
        },
        
        # Real-world examples
        {
            "input": "(<glasses> is not visible) AND ((<pink_glasses_box> is on <table>) OR (<pink_glasses_box> is held by the robot arm))",
            "expected": ["<glasses> is not visible", "<pink_glasses_box> is on <table>", "<pink_glasses_box> is held by the robot arm"],
            "description": "Real-world skill condition example"
        },
        {
            "input": "(<object> is present) AND (<object> is visible) AND ((<object> is on <table>) OR (<object> is held by <robot>))",
            "expected": ["<object> is present", "<object> is visible", "<object> is on <table>", "<object> is held by <robot>"],
            "description": "Real-world multi-condition example"
        }
    ]
    
    print("=" * 80)
    print("COMPREHENSIVE CONDITION PARSING TEST SUITE")
    print("=" * 80)
    
    passed = 0
    failed = 0
    
    for i, test_case in enumerate(test_cases, 1):
        print(f"\nTest {i}: {test_case['description']}")
        print(f"Input: {test_case['input']}")
        
        try:
            result = parser.parse_condition_parts(test_case['input'])
            expected = test_case['expected']
            
            print(f"Expected: {expected}")
            print(f"Got:      {result}")
            
            if result == expected:
                print("✅ PASSED")
                passed += 1
            else:
                print("❌ FAILED")
                failed += 1
                
        except Exception as e:
            print(f"❌ ERROR: {e}")
            failed += 1
    
    print("\n" + "=" * 80)
    print(f"TEST RESULTS: {passed} passed, {failed} failed")
    print("=" * 80)
    
    # Test validation
    print("\n" + "=" * 40)
    print("VALIDATION TESTS")
    print("=" * 40)
    
    validation_tests = [
        ("(<glasses> is on <table>)", True, "Valid simple condition"),
        ("(<glasses> is on <table>) AND (<box> is on <table>)", True, "Valid AND condition"),
        ("((<glasses> is on <table>)", False, "Unbalanced parentheses"),
        ("(<glasses> is on <table>))", False, "Unbalanced parentheses"),
        ("(<glasses> is on <table>) and (<box> is on <table>)", False, "Invalid operator (lowercase)"),
        ("", False, "Empty condition"),
        ("(<glasses> is on <table>) OR (<box> is on <table>)", True, "Valid OR condition"),
    ]
    
    for condition, expected_valid, description in validation_tests:
        is_valid, error = parser.validate_condition(condition)
        status = "✅" if is_valid == expected_valid else "❌"
        print(f"{status} {description}: {condition}")
        if not is_valid and error:
            print(f"   Error: {error}")
    
    return passed, failed


if __name__ == "__main__":
    # Run the comprehensive test suite
    passed, failed = test_condition_parsing()
    
    if failed == 0:
        print("\n🎉 All tests passed! The condition parser is working correctly.")
    else:
        print(f"\n⚠️  {failed} tests failed. Please review the implementation.")
