'''

This script creates a directed graph where:
- Nodes are skills from SkillMetadata
- Edges connect skills whose terminal conditions match initial conditions of another skill
- Provides utilities to analyze and visualize the skill graph

Usage:
  - Create graph from MultiSkillWrapper or by loading skills from yaml
  - Find potential skill sequences
  - Visualize skill graphs
'''

import networkx as nx
import matplotlib.pyplot as plt
from typing import List, Tuple, Optional, Union
from pathlib import Path

from robot_common.skills.skill_metadata import SkillMetadata, MultiSkillWrapper

class SkillGraph:
    """A directed graph of skills where edges represent possible transitions.
    
    Attributes:
        graph (nx.DiGraph): Directed graph with skills as nodes
        skill_dict (Dict[str, SkillMetadata]): Dictionary of skills by skill_id
        robot_type (str): Type of robot these skills are for
    """
    
    def __init__(self, skill_wrapper: Optional[MultiSkillWrapper] = None):
        """Initialize a skill graph.
        
        Args:
            skill_wrapper: Optional MultiSkillWrapper containing skills to add to the graph
        """
        self.graph = nx.DiGraph()
        self.skill_dict = {}
        self.robot_type = None
        
        if skill_wrapper is not None:
            self.add_skills_from_wrapper(skill_wrapper)
    
    def add_skills_from_wrapper(self, skill_wrapper: MultiSkillWrapper) -> None:
        """Add all skills from a MultiSkillWrapper to the graph.
        
        Args:
            skill_wrapper: MultiSkillWrapper containing skills
        """
        self.robot_type = skill_wrapper.robot_type
        
        # Add nodes for each skill
        for skill_id, skill in skill_wrapper.skill_dict.items():
            self.add_skill(skill)
        
        # After adding all skills, create edges
        self._build_edges()
    
    def add_skill(self, skill: SkillMetadata) -> None:
        """Add a single skill to the graph.
        
        Args:
            skill: SkillMetadata object to add
        """
        if not self.robot_type:
            self.robot_type = skill.robot_type
        else:
            assert skill.robot_type == self.robot_type, f"Skill {skill.skill_id} is for robot type {skill.robot_type}, but graph is for {self.robot_type}"
        
        # Add the skill to the internal dictionary
        self.skill_dict[skill.skill_id] = skill
        
        # Add a node to the graph
        self.graph.add_node(skill.skill_id, 
                           description=skill.skill_description,
                           initial_condition=skill.initial_condition,
                           terminal_conditions=skill.terminal_conditions_set,
                           skill=skill)
    
    def _build_edges(self) -> None:
        """Build edges between skills based on matching conditions."""
        # Clear existing edges
        self.graph.remove_edges_from(list(self.graph.edges()))
        
        # For each skill pair, check if terminal conditions of one match initial conditions of another
        for source_id, source_skill in self.skill_dict.items():
            # Skip skills with no terminal conditions
            if not source_skill.terminal_conditions_set:
                continue
                
            # For each potential target skill
            for target_id, target_skill in self.skill_dict.items():
                # Skip self-loops
                if source_id == target_id:
                    continue
                    
                # Check for condition matches
                if self._conditions_match(source_skill, target_skill):
                    self.graph.add_edge(source_id, target_id, 
                                       source_terminal=list(source_skill.terminal_conditions_set),
                                       target_initial=target_skill.initial_condition)
    
    def _conditions_match(self, source_skill: SkillMetadata, target_skill: SkillMetadata) -> bool:
        """Check if any terminal condition of source skill matches initial condition of target skill.
        
        Args:
            source_skill: Source skill with terminal conditions
            target_skill: Target skill with initial condition
            
        Returns:
            bool: True if conditions match, False otherwise
        """
        ### TODO: How do we handle the conflict between the two conditions?
        ## No need to check right now, human specify the edge
                
        return True
    
    def check_condition_matching(self, source_condition: str, target_condition: str) -> bool:
        
        ### TODO: Implement this function
        return True
    
    def get_potential_sequences(self, start_skill_id: str, max_length: int = 5) -> List[List[str]]:
        """Find potential sequences of skills starting from a given skill.
        
        Args:
            start_skill_id: ID of the skill to start from
            max_length: Maximum length of sequences to find
            
        Returns:
            List of skill ID sequences that could be executed in order
        """
        if start_skill_id not in self.skill_dict:
            raise ValueError(f"Skill {start_skill_id} not found in the graph")
        
        sequences = []
        
        def dfs(current_id, path, depth):
            if depth >= max_length:
                sequences.append(path.copy())
                return
                
            # Get successor skills
            successors = list(self.graph.successors(current_id))
            
            if not successors:
                # End of sequence reached
                sequences.append(path.copy())
                return
                
            for next_id in successors:
                # Avoid cycles in the path
                if next_id not in path:
                    path.append(next_id)
                    dfs(next_id, path, depth + 1)
                    path.pop()  # Backtrack
        
        # Start DFS from the given skill
        dfs(start_skill_id, [start_skill_id], 1)
        return sequences
    
    def find_skill_by_description(self, description_query: str) -> List[str]:
        """Find skills by partial description match.
        
        Args:
            description_query: Text to search for in skill descriptions
            
        Returns:
            List of skill IDs that match the query
        """
        matches = []
        for skill_id, skill in self.skill_dict.items():
            if description_query.lower() in skill.skill_description.lower():
                matches.append(skill_id)
        return matches
    
    def visualize(self, output_file: Optional[Union[str, Path]] = None, 
                 show_plot: bool = True, figsize: Tuple[int, int] = (12, 10)) -> None:
        """Visualize the skill graph.
        
        Args:
            output_file: Optional file path to save the visualization
            show_plot: Whether to display the plot
            figsize: Figure size (width, height) in inches
        """
        plt.figure(figsize=figsize)
        
        # Use spring layout for graph visualization
        pos = nx.spring_layout(self.graph, seed=42)
        
        # Draw nodes and edges
        nx.draw_networkx_nodes(self.graph, pos, node_size=2000, node_color="lightblue", alpha=0.8)
        nx.draw_networkx_edges(self.graph, pos, edge_color="gray", arrows=True, arrowsize=20)
        
        # Draw skill IDs as node labels
        nx.draw_networkx_labels(self.graph, pos, font_size=10, font_family="sans-serif")
        
        # Draw shortened skill descriptions as edge labels
        edge_labels = {}
        for u, v, data in self.graph.edges(data=True):
            # Create a shortened description to avoid cluttering the graph
            source_skill = self.skill_dict[u]
            edge_labels[(u, v)] = f"{source_skill.skill_description[:20]}..."
        
        nx.draw_networkx_edge_labels(self.graph, pos, edge_labels=edge_labels, font_size=8)
        
        plt.title(f"Skill Graph for {self.robot_type}")
        plt.axis("off")
        
        if output_file:
            plt.savefig(output_file, bbox_inches="tight")
        
        if show_plot:
            plt.show()
    
    def save_dot(self, output_file: Union[str, Path]) -> None:
        """Save the graph in DOT format for use with Graphviz.
        
        Args:
            output_file: File path to save the DOT file
        """
        output_file = Path(output_file) if isinstance(output_file, str) else output_file
        nx.drawing.nx_pydot.write_dot(self.graph, str(output_file))
    
    @classmethod
    def from_yaml(cls, yaml_path: Union[str, Path]) -> 'SkillGraph':
        """Create a SkillGraph from a YAML file containing skills.
        
        Args:
            yaml_path: Path to the YAML file with MultiSkillWrapper data
            
        Returns:
            A new SkillGraph instance with skills from the YAML file
        """
        skill_wrapper = MultiSkillWrapper.create_from_yaml(yaml_path)
        return cls(skill_wrapper)


def main():
    """Example usage of SkillGraph."""
    import argparse
    #import os
    
    parser = argparse.ArgumentParser(description='Create and visualize a skill graph')
    parser.add_argument('--skill_yaml', type=str, required=True, 
                       help='Path to YAML file containing skill metadata')
    parser.add_argument('--output', type=str, default=None,
                       help='Path to save the visualization (optional)')
    parser.add_argument('--no_show', action='store_true',
                       help='Do not display the plot')
    args = parser.parse_args()
    
    # Create skill graph from YAML
    skill_graph = SkillGraph.from_yaml(args.skill_yaml)
    
    # Print stats
    print(f"Loaded skill graph for {skill_graph.robot_type}")
    print(f"Number of skills: {len(skill_graph.skill_dict)}")
    print(f"Number of possible transitions: {skill_graph.graph.number_of_edges()}")
    
    # Find skills that have no outgoing edges (terminal skills)
    terminal_skills = [node for node in skill_graph.graph.nodes() 
                      if skill_graph.graph.out_degree(node) == 0]
    print(f"Terminal skills (no outgoing edges): {terminal_skills}")
    
    # Find skills that have no incoming edges (initial skills)
    initial_skills = [node for node in skill_graph.graph.nodes() 
                     if skill_graph.graph.in_degree(node) == 0]
    print(f"Initial skills (no incoming edges): {initial_skills}")
    
    # Visualize
    skill_graph.visualize(output_file=args.output, show_plot=not args.no_show)
    
    # If there are any initial skills, show potential sequences
    if initial_skills:
        print("\nExample skill sequences from first initial skill:")
        sequences = skill_graph.get_potential_sequences(initial_skills[0])
        for i, seq in enumerate(sequences[:5]):  # Show max 5 sequences
            print(f"Sequence {i+1}: {' → '.join(seq)}")


if __name__ == "__main__":
    main() 