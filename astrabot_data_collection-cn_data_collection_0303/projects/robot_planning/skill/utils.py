'''
Author: Si-Yuan Huang siyuan.huang@astrabot.com
Date: 2025-07-10 20:47:26
LastEditors: Si-Yuan Huang siyuan.huang@astrabot.com
LastEditTime: 2025-07-15 12:50:54
FilePath: /code/projects/robot_learning/robot_learning/planning/skill/utils.py
Description: 

'''
import re
from typing import Dict, List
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


def select_description(description_list: List[str] | str, random_choice: bool = False) -> str:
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


if __name__ == "__main__":
    text = "<var_a> is an idiot. <var_b> is also an idiot. How great!"
    mapping = {"var_a": "person A", "var_b": "person b"}
    result = replace_variables_in_text(text, mapping)
    print(result)
