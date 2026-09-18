"""
Author: JihaiZhao jihai518@gmail.com
Date: 2025-06-25 17:33:26
LastEditors: JihaiZhao jihai518@gmail.com
LastEditTime: 2025-06-25 19:14:30
FilePath: /code/projects/robot_learning/robot_learning/utils/dora_graph_vis.py
Description: 

python dora_graph_vis.py \
--yaml_path /home/qtus/code/projects/robot_learning/robot_learning/deployment/graph/xarmmobiledual_deploy_v2_prompt_async.yml
"""

from pyvis.network import Network
import networkx as nx
import yaml
import argparse

# add command line arguments
parser = argparse.ArgumentParser(description="Visualize Dora graph using pyvis")
parser.add_argument(
    "--yaml_path", type=str, default="", help="Path to the dora YAML configuration file"
)
parser.add_argument(
    "--output", type=str, default="dora_graph.html", help="Output HTML file name"
)
args = parser.parse_args()

# read dora.yaml
with open(args.yaml_path, "r") as f:
    config = yaml.safe_load(f)

G = nx.DiGraph()
node_ids = {node["id"] for node in config.get("nodes", [])}

# add nodes
for node_id in node_ids:
    G.add_node(node_id)

# add edges
for node in config.get("nodes", []):
    to_node = node["id"]
    inputs = node.get("custom", {}).get("inputs", {})
    for _, source in inputs.items():
        if isinstance(source, str) and "/" in source:
            from_node, output_name = source.split("/", 1)
            if from_node in node_ids:
                G.add_edge(from_node, to_node, label=output_name)

# create networkx graph
net = Network(height="1350px", width="100%", directed=True)

# use networkx layout algorithm to pre-calculate positions
pos = nx.spring_layout(G, k=3, iterations=50, seed=42)  # k controls node spacing
# scale position coordinates
for node in pos:
    pos[node] = (pos[node][0] * 1000, pos[node][1] * 1000)

net.from_nx(G)

# set node positions
for node in net.nodes:
    if node["id"] in pos:
        node["x"] = pos[node["id"]][0]
        node["y"] = pos[node["id"]][1]

# set node spacing
net.set_options("""
{
  "physics": {
    "enabled": false
  },
  "layout": {
    "improvedLayout": false,
    "randomSeed": 191
  },
  "interaction": {
    "dragNodes": true,
    "dragView": true,
    "zoomView": true
  },
  "edges": {
    "arrows": {
      "to": {
        "enabled": true,
        "scaleFactor": 1.0,
        "type": "arrow"
      }
    },
    "smooth": {
      "enabled": true,
      "type": "dynamic",
      "roundness": 0.5
    },
    "font": {
      "size": 32,
      "align": "middle",
      "background": "white",
      "strokeWidth": 0
    },
    "color": {
      "color": "#848484",
      "highlight": "#2B7CE9",
      "hover": "#2B7CE9"
    },
    "width": 3
  },
  "nodes": {
    "font": {
      "size": 20,
      "color": "black"
    },
    "borderWidth": 3,
    "color": {
      "border": "#2B7CE9",
      "background": "#D2E5FF",
      "highlight": {
        "border": "#2B7CE9",
        "background": "#FFC999"
      }
    }
  }
}
""")

for node in net.nodes:
    node["title"] = node["label"]
    node["shape"] = "ellipse"
    node["font"] = {"size": 36}
    # 设置节点大小
    node["size"] = 44

# save as HTML file
net.show(args.output, notebook=False)
