"""Flask application for the skill grounding UI."""

#import os
import sys
import json
import yaml
from pathlib import Path
from flask import Flask, render_template, request, jsonify, send_from_directory
from robot_common.skills.skill_metadata import SkillMetadata, MultiSkillWrapper
#import re

# Add the parent directory to the Python path
parent_dir = str(Path(__file__).resolve().parents[4])
if parent_dir not in sys.path:
    sys.path.append(parent_dir)



app = Flask(__name__)
app.secret_key = 'skill_grounding_secret_key'

# Set default paths
DEFAULT_SKILL_DIR = Path(__file__).parent.parent / 'skill_library' / 'ungrounded_skill_base'
DEFAULT_OUTPUT_DIR = Path(__file__).parent / 'grounded_skills'
GRAPHS_DIR = Path(__file__).parent / 'skill_graphs'
CONFIG_DIR = Path(__file__).parent.parent.parent / 'config'

# Ensure the output directories exist
DEFAULT_OUTPUT_DIR.mkdir(exist_ok=True)
GRAPHS_DIR.mkdir(exist_ok=True)
CONFIG_DIR.mkdir(exist_ok=True)

# Global storage for loaded skills
loaded_skills = {}
# Global storage for skill graphs
skill_graphs = {}

@app.route('/')
def index():
    """Render the main page."""
    return render_template('index.html')

@app.route('/graph')
def graph():
    return render_template('graph.html')

@app.route('/static/<path:path>')
def send_static(path):
    return send_from_directory('static', path)

@app.route('/load_skills', methods=['POST'])
def load_skills():
    try:
        skill_path = request.form.get('skill_path')
        
        # If no path is provided, use the default
        if not skill_path:
            skill_path = DEFAULT_SKILL_DIR / 'xarm_mobile_dual_skills_multiple_skill.yaml'
        else:
            skill_path = Path(skill_path)
        
        # Create directory if it doesn't exist
        DEFAULT_SKILL_DIR.mkdir(parents=True, exist_ok=True)
        
        # Load skills from YAML
        wrapper = MultiSkillWrapper.from_yaml(skill_path)
        
        # Store loaded skills in global dict for access in other routes
        global loaded_skills
        loaded_skills = {skill_id: skill for skill_id, skill in wrapper.skill_dict.items()}
        
        # Get available skill options
        skill_options = []
        for skill_id, skill in loaded_skills.items():
            skill_options.append({
                'id': skill_id,
                'description': skill.skill_description,
                'variables': skill.variable_names
            })
        
        return jsonify({
            'success': True, 
            'skills': skill_options,
            'robot_type': wrapper.robot_type
        })
    except Exception as e:
        return jsonify({'success': False, 'error': str(e)})

@app.route('/skill_details/<skill_id>')
def skill_details(skill_id):
    if skill_id not in loaded_skills:
        return jsonify({'success': False, 'error': 'Skill not found'})
    
    skill = loaded_skills[skill_id]
    
    return jsonify({
        'success': True,
        'skill': {
            'id': skill_id,
            'description': skill.skill_description,
            'instruction': skill.instruction,
            'initial_condition': skill.initial_condition,
            'terminal_conditions_set': skill.terminal_conditions_set,
            'variables': skill.variable_names
        }
    })

@app.route('/ground_skill', methods=['POST'])
def ground_skill():
    """Handle skill grounding requests."""
    try:
        skill_id = request.form.get('skill_id')
        if skill_id not in loaded_skills:
            return jsonify({'success': False, 'error': 'Skill not found'})
        
        skill = loaded_skills[skill_id]
        
        # Get variable mappings
        mapping = {}
        for var_name in skill.variable_names:
            if var_name not in request.form:
                return jsonify({
                    'success': False, 
                    'error': f'Missing value for variable: {var_name}'
                })
            mapping[var_name] = request.form.get(var_name)
        
        # Get grounding dictionary
        grounding_dict = {}
        for var_name in skill.variable_names:
            value = mapping[var_name]
            grounding_key = f'grounding_{var_name}'
            
            if grounding_key not in request.form or not request.form.get(grounding_key).strip():
                return jsonify({
                    'success': False, 
                    'error': f'Missing grounding for variable {var_name}'
                })
            
            grounding_dict[value] = request.form.get(grounding_key)
        
        # Create a copy of the skill to ground (so we keep the original)
        output_skill = SkillMetadata(
            skill_id=skill.skill_id,
            robot_type=skill.robot_type,
            skill_description=skill.skill_description,
            instruction=skill.instruction,
            initial_condition=skill.initial_condition,
            terminal_conditions_set=skill.terminal_conditions_set,
            arguments=skill.arguments.copy(),
            metadata=skill.metadata.copy()
        )
        output_skill.variable_names = skill.variable_names.copy()
        
        # Ground the skill
        output_skill.ground(mapping, grounding_dict)
        
        # Save the grounded skill in the corresponding robot-specific folder
        robot_type = output_skill.robot_type
        skill_library_dir = Path(__file__).parent.parent / 'skill_library'
        robot_dir = skill_library_dir / robot_type
        
        # Create robot-specific directory if it doesn't exist
        robot_dir.mkdir(parents=True, exist_ok=True)
        
        # Save the grounded skill
        output_path = robot_dir / f"{output_skill.skill_id}.yaml"
        saved_path = output_skill.to_yaml(output_path)
        
        return jsonify({
            'success': True,
            'message': f'Skill grounded and saved to {saved_path}',
            'grounded_skill': {
                'id': output_skill.skill_id,
                'instruction': output_skill.instruction,
                'initial_condition': output_skill.initial_condition,
                'terminal_conditions_set': output_skill.terminal_conditions_set,
                'grounded': output_skill.grounded,
                'saved_path': str(saved_path),
                'grounding_dict': grounding_dict
            }
        })
    except Exception as e:
        return jsonify({'success': False, 'error': str(e)})

@app.route('/list_skill_files')
def list_skill_files():
    try:
        skill_files = []
        for path in DEFAULT_SKILL_DIR.glob('*.yaml'):
            skill_files.append(str(path))
        return jsonify({'success': True, 'files': skill_files})
    except Exception as e:
        return jsonify({'success': False, 'error': str(e)})

@app.route('/list_grounded_skills')
def list_grounded_skills():
    """List all skills from the skill library directory."""
    try:
        skills = []
        base_dir = Path(__file__).parent.parent / 'skill_library'
        print(f"Looking for skills in: {base_dir}")

        # Check if directory exists
        if not base_dir.exists():
            print(f"Directory not found: {base_dir}")
            return jsonify({'success': True, 'skills': []})

        # Search in robot-specific subdirectories
        for robot_dir in base_dir.glob('*'):
            # Skip if it's not a directory or if it's the ungrounded_skill_base directory
            if not robot_dir.is_dir() or robot_dir.name == 'ungrounded_skill_base':
                continue
                
            print(f"Checking robot directory: {robot_dir}")
            robot_type = robot_dir.name
            
            # Look for YAML files in this robot's directory
            for path in robot_dir.glob('*.yaml'):
                try:
                    print(f"Loading skill from: {path}")
                    with open(path, 'r') as f:
                        skill_data = yaml.safe_load(f)
                    
                    if not skill_data:
                        continue
                        
                    skills.append({
                        'id': skill_data.get('skill_id', path.stem),
                        'instruction': skill_data.get('instruction', ''),
                        'description': skill_data.get('skill_description', ''),
                        'path': str(path),
                        'robot_type': robot_type
                    })
                    print(f"Added skill: {skill_data.get('skill_id', path.stem)}")
                except Exception as e:
                    print(f"Error loading skill from {path}: {e}")
                    continue

        print(f"Total skills found: {len(skills)}")
        return jsonify({'success': True, 'skills': skills})
    except Exception as e:
        print(f"Error listing skills: {e}")
        return jsonify({'success': False, 'error': str(e)})

@app.route('/save_skill_graph', methods=['POST'])
def save_skill_graph():
    try:
        data = request.json
        graph_name = data.get('name', 'untitled_graph')
        graph_data = data.get('graph', {})
        
        # Save the graph to a JSON file
        file_path = GRAPHS_DIR / f"{graph_name}.json"
        with open(file_path, 'w') as f:
            json.dump(graph_data, f, indent=2)
        
        # Store in memory too
        skill_graphs[graph_name] = graph_data
        
        return jsonify({
            'success': True,
            'message': f'Graph saved as {file_path}',
            'path': str(file_path)
        })
    except Exception as e:
        return jsonify({'success': False, 'error': str(e)})

@app.route('/load_skill_graph/<graph_name>')
def load_skill_graph(graph_name):
    try:
        file_path = GRAPHS_DIR / f"{graph_name}.json"
        if not file_path.exists():
            return jsonify({'success': False, 'error': f'Graph {graph_name} not found'})
        
        with open(file_path, 'r') as f:
            graph_data = json.load(f)
        
        # Store in memory
        skill_graphs[graph_name] = graph_data
        
        return jsonify({
            'success': True,
            'graph': graph_data,
            'name': graph_name
        })
    except Exception as e:
        return jsonify({'success': False, 'error': str(e)})

@app.route('/list_skill_graphs')
def list_skill_graphs():
    try:
        graphs = []
        for path in GRAPHS_DIR.glob('*.json'):
            graphs.append({
                'name': path.stem,
                'path': str(path)
            })
        return jsonify({'success': True, 'graphs': graphs})
    except Exception as e:
        return jsonify({'success': False, 'error': str(e)})

@app.route('/get_skill_details/<skill_id>')
def get_skill_details(skill_id):
    try:
        # First try to find the skill in grounded skills
        for path in DEFAULT_OUTPUT_DIR.glob('*.yaml'):
            try:
                skill = SkillMetadata.from_yaml(path)
                if skill.skill_id == skill_id:
                    # Convert terminal_conditions_set to a proper list if it's not already
                    terminal_conditions = []
                    if skill.terminal_conditions_set:
                        if isinstance(skill.terminal_conditions_set, str):
                            terminal_conditions = [skill.terminal_conditions_set]
                        elif isinstance(skill.terminal_conditions_set, (list, set)):
                            terminal_conditions = list(skill.terminal_conditions_set)
                    
                    return jsonify({
                        'success': True,
                        'skill': {
                            'id': skill.skill_id,
                            'description': skill.skill_description,
                            'instruction': skill.instruction,
                            'initial_condition': skill.initial_condition,
                            'terminal_conditions_set': terminal_conditions,
                            'grounded': skill.grounded,
                            'path': str(path)
                        }
                    })
            except Exception as e:
                print(f"Error loading skill from {path}: {e}")
                continue
        
        # If not found in grounded skills, check loaded skills
        if skill_id in loaded_skills:
            skill = loaded_skills[skill_id]
            
            # Convert terminal_conditions_set to a proper list if it's not already
            terminal_conditions = []
            if skill.terminal_conditions_set:
                if isinstance(skill.terminal_conditions_set, str):
                    terminal_conditions = [skill.terminal_conditions_set]
                elif isinstance(skill.terminal_conditions_set, (list, set)):
                    terminal_conditions = list(skill.terminal_conditions_set)
            
            return jsonify({
                'success': True,
                'skill': {
                    'id': skill_id,
                    'description': skill.skill_description,
                    'instruction': skill.instruction,
                    'initial_condition': skill.initial_condition,
                    'terminal_conditions_set': terminal_conditions,
                    'variables': skill.variable_names
                }
            })
        
        return jsonify({'success': False, 'error': 'Skill not found'})
    except Exception as e:
        return jsonify({'success': False, 'error': str(e)})

@app.route('/browse_server_files')
def browse_server_files():
    try:
        # Only access the ungrounded_skill_base directory
        skill_paths = []
        
        # Scan files in the ungrounded_skill_base directory
        for path in DEFAULT_SKILL_DIR.glob('*.yaml'):
            if path.is_file():
                skill_paths.append({
                    'path': str(path),
                    'name': path.name,
                    'directory': str(path.parent)
                })
        
        return jsonify({
            'success': True,
            'files': skill_paths
        })
    except Exception as e:
        return jsonify({'success': False, 'error': str(e)})

@app.route('/browse_base_configs')
def browse_base_configs():
    try:
        # Find config files in the data_collection_dora/config directory and its subdirectories
        config_paths = []
        
        # Check common locations for base config files
        base_dirs = [
            CONFIG_DIR,
            Path(__file__).parent.parent.parent.parent / 'data_collection_dora' / 'config',
            Path(__file__).parent.parent.parent / 'data_collection_dora' / 'config',
            Path('/home/zhexin/code/projects/robot_learning/robot_learning/data_collection_dora/config')
        ]
        
        for base_dir in base_dirs:
            if base_dir.exists():
                # Look for YAML files in the base directory and its immediate subdirectories
                for path in base_dir.glob('*.yaml'):
                    if path.is_file():
                        config_paths.append({
                            'path': str(path),
                            'name': path.name,
                            'directory': str(path.parent)
                        })
                
                # Check immediate subdirectories
                for subdir in base_dir.iterdir():
                    if subdir.is_dir():
                        for path in subdir.glob('*.yaml'):
                            if path.is_file():
                                config_paths.append({
                                    'path': str(path),
                                    'name': f"{subdir.name}/{path.name}",
                                    'directory': str(path.parent)
                                })
        
        return jsonify({
            'success': True,
            'configs': config_paths
        })
    except Exception as e:
        return jsonify({'success': False, 'error': str(e)})

@app.route('/preview_config', methods=['POST'])
def preview_config():
    try:
        data = request.json
        base_config_path = data.get('base_config_path')
        task_id = data.get('task_id')
        include_skills = data.get('include_skills', True)
        skill_ids = data.get('skill_ids', [])
        
        # If no base config provided, try to use xarm_mobile_dual_base.yaml as default
        if not base_config_path:
            default_paths = [
                Path(__file__).parent.parent.parent.parent / 'data_collection_dora' / 'config' / 'xarm_dual' / 'xarm_mobile_dual_base.yaml',
                Path('/home/zhexin/code/projects/robot_learning/robot_learning/data_collection_dora/config/xarm_dual/xarm_mobile_dual_base.yaml')
            ]
            
            for path in default_paths:
                if path.exists():
                    base_config_path = str(path)
                    break
            
            if not base_config_path:
                return jsonify({'success': False, 'error': 'No base configuration path provided and default not found'})
        
        # Load the base configuration
        try:
            with open(base_config_path, 'r') as f:
                config = yaml.safe_load(f)
        except Exception as e:
            return jsonify({'success': False, 'error': f'Error loading base configuration: {str(e)}'})
        
        # Update the configuration
        if task_id:
            config['task_id'] = task_id
        
        if include_skills and skill_ids:
            config['skill_ids'] = skill_ids
        
        # Convert to YAML string for preview
        config_yaml = yaml.dump(config, default_flow_style=False, sort_keys=False)
        
        return jsonify({
            'success': True,
            'config_preview': config_yaml,
            'base_config_path': base_config_path
        })
    except Exception as e:
        return jsonify({'success': False, 'error': str(e)})

@app.route('/generate_config', methods=['POST'])
def generate_config():
    try:
        data = request.json
        base_config_path = data.get('base_config_path')
        task_id = data.get('task_id')
        output_config_path = data.get('output_config_path')
        include_skills = data.get('include_skills', True)
        skill_ids = data.get('skill_ids', [])
        
        # If no base config provided, try to use xarm_mobile_dual_base.yaml as default
        if not base_config_path:
            default_paths = [
                Path(__file__).parent.parent.parent.parent / 'data_collection_dora' / 'config' / 'xarm_dual' / 'xarm_mobile_dual_base.yaml',
                Path('/home/zhexin/code/projects/robot_learning/robot_learning/data_collection_dora/config/xarm_dual/xarm_mobile_dual_base.yaml')
            ]
            
            for path in default_paths:
                if path.exists():
                    base_config_path = str(path)
                    break
            
            if not base_config_path:
                return jsonify({'success': False, 'error': 'No base configuration path provided and default not found'})
        
        if not output_config_path:
            return jsonify({'success': False, 'error': 'Output configuration path is required'})
        
        # Load the base configuration
        try:
            with open(base_config_path, 'r') as f:
                config = yaml.safe_load(f)
        except Exception as e:
            return jsonify({'success': False, 'error': f'Error loading base configuration: {str(e)}'})
        
        # Update the configuration
        if task_id:
            config['task_id'] = task_id
        
        if include_skills and skill_ids:
            config['skill_ids'] = skill_ids
        
        # Ensure the output directory exists
        output_path = Path(output_config_path)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        
        # Save the configuration
        with open(output_path, 'w') as f:
            yaml.dump(config, f, default_flow_style=False, sort_keys=False)
        
        return jsonify({
            'success': True,
            'output_path': str(output_path),
            'message': f'Configuration saved to {output_path}'
        })
    except Exception as e:
        return jsonify({'success': False, 'error': str(e)})

@app.route('/browse_output_dirs')
def browse_output_dirs():
    try:
        # Find potential output directories
        dir_paths = []
        
        # Common locations to save output files
        base_dirs = [
            CONFIG_DIR,
            Path(__file__).parent.parent.parent.parent / 'data_collection_dora' / 'config',
            Path(__file__).parent.parent.parent / 'data_collection_dora' / 'config',
            Path(__file__).parent.parent / 'output',
            Path('/home/zhexin/code/projects/robot_learning/robot_learning/data_collection_dora/config')
        ]
        
        # Create the output directory if it doesn't exist
        output_dir = Path(__file__).parent.parent / 'output'
        output_dir.mkdir(exist_ok=True)
        if output_dir not in base_dirs:
            base_dirs.append(output_dir)
        
        for base_dir in base_dirs:
            if base_dir.exists():
                dir_paths.append({
                    'path': str(base_dir) + '/',  # Add trailing slash to indicate it's a directory
                    'name': f"Directory: {base_dir.name}",
                    'directory': str(base_dir.parent)
                })
                
                # Add subdirectories
                for subdir in base_dir.iterdir():
                    if subdir.is_dir():
                        dir_paths.append({
                            'path': str(subdir) + '/',  # Add trailing slash to indicate it's a directory
                            'name': f"Directory: {subdir.name}",
                            'directory': str(subdir.parent)
                        })
        
        return jsonify({
            'success': True,
            'configs': dir_paths  # Use 'configs' to match what the frontend expects
        })
    except Exception as e:
        return jsonify({'success': False, 'error': str(e)})

@app.route('/load_graph_from_yaml', methods=['POST'])
def load_graph_from_yaml():
    try:
        data = request.json
        yaml_path = data.get('yaml_path')
        
        if not yaml_path:
            return jsonify({'success': False, 'error': 'YAML path is required'})
        
        # Load the YAML file
        try:
            with open(yaml_path, 'r') as f:
                config = yaml.safe_load(f)
        except Exception as e:
            return jsonify({'success': False, 'error': f'Error loading YAML file: {str(e)}'})
        
        # Extract skill_ids from the configuration
        skill_ids = config.get('skill_ids', [])
        
        return jsonify({
            'success': True,
            'skill_ids': skill_ids,
            'yaml_path': yaml_path
        })
    except Exception as e:
        return jsonify({'success': False, 'error': str(e)})

@app.route('/get_skill_metadata')
def get_skill_metadata():
    try:
        skill_path = request.args.get('skill_path')
        if not skill_path:
            return jsonify({'success': False, 'error': 'No skill path provided'})
        
        # Load the skill metadata using the SkillMetadata class
        skill = SkillMetadata.from_yaml(skill_path)
        
        # Return the metadata as JSON, using the raw conditions that preserve <>
        return jsonify({
            'success': True,
            'metadata': {
                'skill_id': skill.skill_id,
                'instruction': skill.instruction,
                'initial_condition': skill.initial_condition,  # Use raw condition
                'terminal_conditions_set': skill.terminal_conditions_set  # Use raw condition
            }
        })
    except Exception as e:
        return jsonify({'success': False, 'error': str(e)})

if __name__ == '__main__':
    app.run(debug=True, host='0.0.0.0', port=5000) 