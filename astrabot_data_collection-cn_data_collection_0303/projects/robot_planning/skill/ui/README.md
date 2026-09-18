# Skill Grounding UI & Graph Builder

A comprehensive web interface for grounding robot skills from YAML files and building skill graphs.

## Features

- **Skill Grounding:**
  - Load ungrounded skills from YAML files
  - View skill details including instructions, initial conditions, and terminal conditions
  - Ground skills by providing concrete values for variables and object groundings
  - Generate and save grounded skills as new YAML files

- **Skill Graph Builder:**
  - Create visual graphs of grounded skills
  - Connect skills to represent execution flow
  - Drag and drop interface for easy graph building
  - Save and load graphs
  - Validate graphs for correctness

## Installation

The UI uses Flask, which is already included in the robot_learning project dependencies.

## Usage

1. Start the Flask server:

```bash
cd projects/robot_learning
python -m robot_learning.planning.skill.ui.run_ui
```

2. Open a web browser and go to: `http://localhost:5000`

3. **For Skill Grounding:**
   - Load skills from YAML files (defaults to the test directory)
   - Select a skill to ground
   - Fill in the variable values and their groundings
   - Ground the skill
   - View the generated YAML file

4. **For Skill Graph Building:**
   - Click on "Skill Graph Builder" button
   - Drag skills from the left panel to the canvas
   - Connect skills by clicking on one node then another (creates directed edges)
   - Right-click on nodes or edges to delete them
   - Save your graph with a name
   - Validate your graph to ensure it forms a valid execution plan

## Default Paths

- Input Skills: `robot_learning/planning/skill/test/*.yaml`
- Output Grounded Skills: `robot_learning/planning/skill/ui/grounded_skills/`
- Saved Skill Graphs: `robot_learning/planning/skill/ui/skill_graphs/`

## How It Works

### Skill Grounding Process

1. The UI loads ungrounded skills from YAML files using the `MultiSkillWrapper` class
2. It displays the available skills and their details
3. When you ground a skill:
   - You provide concrete values for each variable (e.g., "green_bowl" for "?bowl")
   - You provide groundings for each concrete value (e.g., "The large green ceramic bowl on the table")
   - These groundings are saved in the `arguments.objects_grounding` field of the YAML file
4. The grounded skill is saved with a unique ID to a new YAML file in the output directory

### Skill Graph Building Process

1. The UI loads all grounded skills from the output directory
2. You can drag skills to the canvas to create nodes
3. You can connect nodes to create a directed graph representing execution flow
4. The graph can be saved as a JSON file and loaded later
5. The graph validation ensures it forms a valid directed acyclic graph (DAG)

## What are Groundings?

Groundings are detailed descriptions of objects that help the robot identify them in the real world. They're critical for connecting the symbolic representation (like "green_bowl") to the actual physical object. The robot can use these groundings with visual language models to locate and interact with the objects.

## Example Workflow

1. **Ground Skills:**
   - Load the default `xarm_mobile_dual_skills_multiple_skill.yaml` file
   - Select the skills you want to use (e.g., `xarm_mobile_dual.place_bowl_on_plate`)
   - Ground each skill with appropriate variable values and groundings
   - For example:
     - `?bowl`: "green_bowl" 
       - Grounding: "The large green ceramic bowl on the kitchen counter"
     - `?plate`: "white_plate"
       - Grounding: "The medium-sized white plate next to the sink"

2. **Build Skill Graph:**
   - Go to the Skill Graph Builder
   - Drag your grounded skills to the canvas
   - Connect them in the order they should be executed
   - Save the graph as a task plan
   - Validate the graph to ensure it's executable

3. **Use the Graph:**
   - The saved graph can be used by other components of the system to execute the task
   - Each node represents a grounded skill with all the necessary object references
   - The edges define the order of execution

## Example

1. Load the default `xarm_mobile_dual_skills_multiple_skill.yaml` file
2. Select one of the available skills (e.g., `xarm_mobile_dual.place_bowl_on_plate`)
3. Fill in the variable values and groundings:
   - `?bowl`: "green_bowl" 
     - Grounding: "The large green ceramic bowl on the kitchen counter"
   - `?plate`: "white_plate"
     - Grounding: "The medium-sized white plate next to the sink"
   - `?food`: "pasta"
     - Grounding: "The cooked pasta with marinara sauce in the bowl"
   - `?table`: "kitchen_table"
     - Grounding: "The wooden kitchen table in the center of the room"
4. Click "Ground Skill"
5. View the generated grounded skill and its saved path

The grounded skill will include these detailed descriptions in the generated YAML file, which will help the robot understand exactly which objects to interact with when executing the skill. 