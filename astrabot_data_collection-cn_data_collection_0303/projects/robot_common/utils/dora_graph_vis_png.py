"""
Author: JihaiZhao jihai518@gmail.com
Date: 2025-06-25 18:21:23
LastEditors: JihaiZhao jihai518@gmail.com
LastEditTime: 2025-06-25 18:30:21
FilePath: /code/projects/robot_learning/robot_learning/utils/dora_graph_vis_png.py
Description:
python dora_graph_vis_png.py \
--yaml_path /home/qtus/code/projects/robot_learning/robot_learning/deployment/graph/xarmmobiledual_deploy_v2_prompt_async.yml
"""

import yaml
import graphviz
import argparse

# add command line arguments
parser = argparse.ArgumentParser(description="Visualize Dora graph using graphviz")
parser.add_argument(
    "--yaml_path", type=str, default="", help="Path to the dora YAML configuration file"
)
parser.add_argument(
    "--format",
    type=str,
    default="png",
    choices=["png", "pdf", "svg"],
    help="Output format (png, pdf, svg)",
)
args = parser.parse_args()

# Load the uploaded YAML config
with open(args.yaml_path, "r") as f:
    config = yaml.safe_load(f)

# Create a Graphviz directed graph
dot = graphviz.Digraph(comment="Dora Node Graph")
dot.attr(rankdir="LR", fontsize="12")

# Collect all node ids
node_ids = {node["id"] for node in config.get("nodes", [])}

# Add nodes
for node_id in node_ids:
    dot.node(node_id)

# Add edges from inputs
for node in config.get("nodes", []):
    to_node = node["id"]
    inputs = node.get("custom", {}).get("inputs", {})
    for input_name, source in inputs.items():
        if isinstance(source, str) and "/" in source:
            from_node, output_name = source.split("/", 1)
            if from_node in node_ids:
                label = output_name  # Display which output connects to this input
                dot.edge(from_node, to_node, label=label)

# Save and render the graph
dot.view(cleanup=True)
