"""
Author: C.C che.chen@quantgroup.com
Date: 2025-05-29 14:06:17
LastEditors: C.C che.chen@quantgroup.com
LastEditTime: 2025-05-29 14:21:07
FilePath: /code_cc/projects/robot_learning/robot_learning/dora_node/vlm/interface/utils.py
Description:
Utility functions for VLM interface implementations.
"""

import re


def clean_json_response(text: str) -> str:
    """
    Remove markdown code block wrapping (triple backticks) from a string.
    Preserves the content inside code blocks while removing the wrapper.

    Args:
        text (str): Input string that may contain code blocks

    Returns:
        str: String with code block wrapping removed
    """
    # First, try to match code blocks with language specifier (e.g., ```json)
    pattern_with_lang = r"```(?:json)?\s*([\s\S]*?)```"
    result = re.sub(pattern_with_lang, r"\1", text.strip())

    # If no match was found, try matching simple code blocks
    if result == text.strip():
        pattern_simple = r"```\s*([\s\S]*?)```"
        result = re.sub(pattern_simple, r"\1", text.strip())

    return result.strip()
