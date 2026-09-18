<!--
 * @Author: Si-Yuan Huang siyuan.huang@quantgroup.com
 * @Date: 2025-01-17 19:07:04
 * @LastEditors: Si-Yuan Huang siyuan.huang@quantgroup.com
 * @LastEditTime: 2025-01-17 19:10:06
 * @FilePath: /policy_learning_pipline/bos_learning/dora_node/README.md
 * @Description: 
 * 
-->
# Dora Node

This is a collection of shared nodes that are used in the Dora framework.


## Shared Nodes

### Keyboard Node

This node is used to collect keyboard input - all the nodes are designed to safely terminate when esc is pressed.

### Sensor Nodes

This node is used to collect sensor data - including cameras, etc.

### Control Nodes

This node is used to control the robot.

### Visualization Nodes

This node is used to visualize the data.

### VLM Nodes

This node is used to run pretrained VLMs.

## Nodes not in this folder

### In Data collection

- Recorder node: this is the node that create the dataset. TODO: create a node that only record the policy rollout data.

- Teleop node: this is the node that collect the data for the policy training.

### Deployment

- Policy node: this is the node that run the policy.

<!-- ## Recorder Nodes

This node is used to record the data.

## Policy Nodes

This node is used to run the policy. -->
