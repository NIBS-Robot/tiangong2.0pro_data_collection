#!/usr/bin/env python3
"""
Script to convert YAML files from livekit_bridge/publisher+subscriber to robot_daemon format
"""

import sys
import os
from pathlib import Path
from typing import Dict, List, Tuple, Optional
from ruamel.yaml import YAML
from ruamel.yaml.comments import CommentedMap, CommentedSeq


def load_yaml_with_comments(file_path: str):
    """Load YAML file preserving comments"""
    yaml_loader = YAML()
    yaml_loader.preserve_quotes = True
    yaml_loader.allow_duplicate_keys = True
    yaml_loader.width = 4096  # Prevent line wrapping
    yaml_loader.indent(mapping=2, sequence=4, offset=2)

    with open(file_path, "r") as file:
        data = yaml_loader.load(file)

    return data, yaml_loader


def find_livekit_nodes(nodes: List[Dict]) -> Dict[str, Tuple[Dict, int]]:
    """Find livekit-related nodes in the YAML and return with their indices"""
    livekit_nodes = {}

    for i, node in enumerate(nodes):
        node_id = node.get("id", "")
        source = node.get("custom", {}).get("source", "")

        # Check most specific patterns first
        if "livekit-bridge-publisher" in source or "livekit_publisher" in node_id:
            livekit_nodes["publisher"] = (node, i)
        elif "livekit-bridge-subscriber" in source or "livekit_subscriber" in node_id:
            livekit_nodes["subscriber"] = (node, i)
        elif "livekit-bridge" in source or "livekit_bridge" in node_id:
            if not any(key in livekit_nodes for key in ["publisher", "subscriber"]):
                livekit_nodes["bridge"] = (node, i)

    return livekit_nodes


def convert_livekit_bridge_to_robotd(node: Dict) -> Dict:
    """Convert livekit_bridge node to robot_daemon"""
    new_node = CommentedMap()
    new_node["id"] = "robot_daemon"

    custom = CommentedMap()
    custom["build"] = "cargo build -p robot-daemon -r"

    # Replace the last part of the source path with robot_daemon
    source_parts = node["custom"]["source"].split("/")
    source_parts[-1] = "robot_daemon"
    custom["source"] = "/".join(source_parts)

    # Preserve ALL inputs with comments exactly as they are
    custom["inputs"] = node["custom"].get("inputs", CommentedMap())
    custom["outputs"] = node["custom"].get("outputs", CommentedSeq())
    custom["envs"] = node["custom"].get("envs", CommentedMap())

    new_node["custom"] = custom

    return new_node


def convert_publisher_subscriber_to_robotd(
    publisher: Optional[tuple], subscriber: Optional[tuple]
) -> Dict:
    """Convert publisher+subscriber nodes to single robot_daemon"""

    pub_node = publisher[0] if publisher else None
    sub_node = subscriber[0] if subscriber else None

    new_node = CommentedMap()
    new_node["id"] = "robot_daemon"

    custom = CommentedMap()
    custom["build"] = "cargo build -p robot-daemon -r"

    # Replace the last part of the source path with robot_daemon
    avail_node = pub_node or sub_node
    source_parts = avail_node["custom"]["source"].split("/")
    source_parts[-1] = "robot_daemon"
    custom["source"] = "/".join(source_parts)

    # Use inputs from publisher only
    custom["inputs"] = (
        pub_node.get("custom", {}).get("inputs", CommentedMap())
        if pub_node
        else CommentedMap()
    )

    # Use outputs from subscriber only
    custom["outputs"] = (
        sub_node.get("custom", {}).get("outputs", CommentedSeq())
        if sub_node
        else CommentedSeq()
    )

    # Use envs from available node
    custom["envs"] = (
        avail_node.get("custom", {}).get("envs", CommentedMap())
        if pub_node
        else CommentedMap()
    )

    # Set identity to robot_daemon
    custom["envs"]["LIVEKIT_IDENTITY"] = "robot_daemon"

    new_node["custom"] = custom

    return new_node


def update_node_dependencies(nodes: List[Dict], livekit_node_ids: List[str]) -> None:
    """Update other nodes that reference livekit nodes to use robot_daemon"""

    for node in nodes:
        if node.get("id") == "robot_daemon":
            continue

        # Update inputs
        inputs = node.get("custom", {}).get("inputs", {})

        for input_key, input_value in inputs.items():
            if isinstance(input_value, str):
                for livekit_id in livekit_node_ids:
                    if input_value.startswith(f"{livekit_id}/"):
                        inputs[input_key] = input_value.replace(
                            f"{livekit_id}/", "robot_daemon/", 1
                        )
                        break


def post_process_with_sed(file_path: str):
    """Post-process the YAML file with sed to rename keys"""
    import subprocess

    # Use sed to rename data_ -> data. and file_ -> file. in KEYS only (not values)
    # Only modify keys at the beginning of lines within robot_daemon section

    # Pattern explanation:
    # /- id: robot_daemon/,/^  - id:/  = Range: from robot_daemon to next node
    # s/^(\s*#?\s*)data_/\1data./      = Replace data_ with data. only at line start
    # s/^(\s*#?\s*)file_/\1file./      = Replace file_ with file. only at line start
    # /^  - id:/i\\\\                  = Insert an empty line before next node

    cmd = [
        "sed", "-i",
        "-e", "/- id: robot_daemon/,/^  - id:/{",
        "-e", "s/^\\([[:space:]]*#\\?[[:space:]]*\\)data_/\\1data./",
        "-e", "s/^\\([[:space:]]*#\\?[[:space:]]*\\)file_/\\1file./", 
        "-e", "/^  - id:/i\\\\",
        "-e", "}",
        str(file_path)
    ]
    subprocess.run(cmd, check=True)


def convert_yaml_to_robotd(input_path: str) -> str:
    """Main conversion function"""

    # Load YAML with comment preservation
    data, yaml_loader = load_yaml_with_comments(input_path)

    if "nodes" not in data:
        raise ValueError("Invalid YAML: no 'nodes' section found")

    nodes = data["nodes"]

    # Find livekit nodes (checks pub/sub first, then bridge)
    livekit_nodes = find_livekit_nodes(nodes)

    if not livekit_nodes:
        print("No livekit nodes found in the YAML file")
        return input_path

    # Convert based on what we found
    new_robot_daemon_node = None
    livekit_node_ids = []
    indices_to_remove = []

    if "publisher" in livekit_nodes or "subscriber" in livekit_nodes:
        # Publisher+Subscriber case (checked first)
        publisher_tuple = livekit_nodes.get("publisher")
        subscriber_tuple = livekit_nodes.get("subscriber")

        for tuple_data in [publisher_tuple, subscriber_tuple]:
            if tuple_data:
                livekit_node_ids.append(tuple_data[0]["id"])
                indices_to_remove.append(tuple_data[1])

        new_robot_daemon_node = convert_publisher_subscriber_to_robotd(
            publisher_tuple, subscriber_tuple
        )

    elif "bridge" in livekit_nodes:
        # Single livekit_bridge case (fallback)
        bridge_node, bridge_idx = livekit_nodes["bridge"]
        livekit_node_ids.append(bridge_node["id"])
        indices_to_remove.append(bridge_idx)
        new_robot_daemon_node = convert_livekit_bridge_to_robotd(bridge_node)

    # Remove old nodes (in reverse order to maintain indices)
    for idx in sorted(indices_to_remove, reverse=True):
        nodes.pop(idx)

    # Add the new robot_daemon node at the beginning
    if new_robot_daemon_node:
        # Add required environment variables only if they don't exist
        envs = new_robot_daemon_node["custom"]["envs"]
        envs.setdefault("LIVEKIT_URL", "ws://192.168.10.18:7880")
        envs.setdefault("OTEL_EXPORTER_OTLP_ENDPOINT", "http://192.168.10.13:4317")
        nodes.insert(0, new_robot_daemon_node)

    # Update dependencies in other nodes
    update_node_dependencies(nodes, livekit_node_ids)

    # Generate output filename
    input_file = Path(input_path)
    output_path = input_file.parent / f"{input_file.stem}_robotd{input_file.suffix}"

    # Write output preserving comments
    with open(output_path, "w") as file:
        yaml_loader.dump(data, file)

    # Post-process with sed for renaming and env vars
    post_process_with_sed(output_path)

    print(f"Converted {input_path} -> {output_path}")
    print(f"Replaced livekit nodes: {', '.join(livekit_node_ids)} -> robot_daemon")

    return str(output_path)


def main():
    if len(sys.argv) != 2:
        print("Usage: python convert_to_robotd.py <yaml_file>")
        sys.exit(1)

    input_file = sys.argv[1]

    if not os.path.exists(input_file):
        print(f"Error: File {input_file} does not exist")
        sys.exit(1)

    try:
        output_file = convert_yaml_to_robotd(input_file)
        print(f"Success! Generated: {output_file}")
    except ImportError:
        print("NOTE: This script requires 'ruamel.yaml' for comment preservation")
        sys.exit(1)
    except Exception as e:
        print(f"Error: {e}")
        sys.exit(1)


if __name__ == "__main__":
    main()
