"""
Author: C.C che.chen@quantgroup.com
Date: 2025-06-04 11:08:55
LastEditors: C.C che.chen@quantgroup.com
LastEditTime: 2025-06-06 15:32:40
FilePath: /code_cc/projects/robot_learning/robot_learning/data_collection_dora/node/visualize/skill_vis/skill_visualizer_node.py
Description:

"""

from dora import Node as DoraNode
import sys
from nicegui import ui, app
import asyncio
from robot_planning.bt import (
    BehaviorTree,
    Node,
    SelectorNode,
    SequenceNode,
    ActionNode,
    SkillNode,
)
from PIL import Image
from robot_common.utils.utils_fn import force_getenv
from robot_common.utils.dora import DoraImageCodec
from typing import Optional
import threading
import atexit
from ruamel.yaml import YAML


class BehaviorTreeUI:
    def __init__(self, bt: BehaviorTree):
        self.bt = bt
        self.container = None  # Store reference to main container
        self.card_columns = []  # Track card columns for removal
        self.card_depths = []  # Track the depth of each card
        self.selected_node_element = None  # Track currently selected node element
        self.search_input = None  # Store reference to search input
        self.node_elements = {}  # Map node IDs to their UI elements
        self.search_highlighted_element = None  # Track search highlighted element
        self._current_node_id: int = 0
        self.current_node_info_container = None  # Track current node info container
        self.image_containers = {}  # Store image containers for each image source
        # Add tracking for skill initial conditions
        self.skill_initial_condition_satisfied = {}  # Map skill node ID to boolean
        self.skill_initial_condition_reason = {}  # Map skill node ID to reason string
        ui.add_head_html("""
        <style>
        .page-layout {
            display: flex;
            gap: 2rem;
            height: 100vh;
            padding: 1rem;
            overflow: hidden;  /* Prevent page-level scrolling */
        }
        .content-section {
            flex: 3;
            min-width: 0;
            overflow: hidden;  /* Contain scrolling within section */
            display: flex;
            flex-direction: column;
            gap: 1rem;
        }
        .control-panel-section {
            flex: 1;
            min-width: 300px;
            max-width: 400px;
        }
        .tree-container {
            flex: 2;
            min-height: 500px;
        }
        .image-monitor-section {
            background: #f8f9fa;
            border-radius: 8px;
            border: 1px solid #e9ecef;
            padding: 1rem;
            display: flex;
            flex-direction: column;
        }
        .image-grid {
            display: grid;
            grid-template-columns: repeat(auto-fill, minmax(200px, 1fr));
            gap: 16px;
        }
        .image-container {
            max-width: none;
            max-height: none;
            display: block;
        }
        .image-title {
            font-size: 0.9em;
            font-weight: 500;
            color: #2c3e50;
            margin-bottom: 0.5rem;
            text-align: center;
            width: 100%;
        }
        .image-display {
            width: 100%;
            height: auto;
            border-radius: 4px;
            object-fit: contain;
            max-height: none;
        }
        /* Custom scrollbar styling */
        .custom-scroll-container {
            width: 100%;
            height: 100%;
            overflow-x: scroll;
            overflow-y: hidden;
            position: relative;
            display: block; /* Ensure it's a block element */
            box-sizing: border-box;
        }
        .custom-scroll-container::-webkit-scrollbar {
            height: 12px;
            display: block !important; /* Force display */
        }
        .custom-scroll-container::-webkit-scrollbar-track {
            background: #f1f1f1;
            border-radius: 6px;
        }
        .custom-scroll-container::-webkit-scrollbar-thumb {
            background: #888;
            border-radius: 6px;
        }
        .custom-scroll-container::-webkit-scrollbar-thumb:hover {
            background: #555;
        }
        /* Firefox scrollbar */
        .custom-scroll-container {
            scrollbar-width: thin;
            scrollbar-color: #888 #f1f1f1;
        }
        .bt-cards-container { /* Container for the cards */
            display: flex;
            gap: 1rem;
            padding: 1rem;
            padding-bottom: 1.5rem; /* Extra padding for scrollbar */
            min-width: max-content; /* Ensure container is wide enough for all cards */
            height: 100%; /* Take full height */
        }
        .card-column {
            display: flex;
            flex-direction: column;
            gap: 1rem;
            min-width: fit-content;
            flex-shrink: 0;
        }
        .card {
            min-width: 400px;
            max-width: 400px;
            height: calc(100vh - 12rem);
            border-radius: 12px;
            box-shadow: 0 4px 12px rgba(0,0,0,0.1);
            display: flex;
            flex-direction: column;
            color: #333;
            overflow: hidden;  /* Contain scrolling within card */
        }
        .level-label {
            font-size: 0.9em;
            font-weight: 500;
            padding: 0.5rem 1rem;
            border-bottom: 1px solid rgba(0,0,0,0.1);
            background: rgba(255,255,255,0.8);
        }
        .level-0 { background: #E3F2FD; }  /* Light blue */
        .level-1 { background: #E8F5E9; }  /* Light green */
        .level-2 { background: #FFF3E0; }  /* Light orange */
        .level-3 { background: #F3E5F5; }  /* Light purple */
        .level-4 { background: #E0F7FA; }  /* Light cyan */
        .level-5 { background: #F1F8E9; }  /* Light lime */
        .card-content {
            flex: 1;
            overflow-y: auto;
            padding: 1rem;
        }
        .node-item {
            padding: 0.75rem;
            margin-bottom: 0.5rem;
            border-radius: 8px;
            background: white;
            box-shadow: 0 2px 4px rgba(0,0,0,0.05);
            transition: all 0.2s ease;
        }
        .node-item:hover {
            transform: translateY(-2px);
            box-shadow: 0 4px 8px rgba(0,0,0,0.1);
        }
        .node-item.clickable {
            cursor: pointer;
            border-left: 4px solid #2196F3;
        }
        .node-item.clickable:hover {
            background: #f8f9fa;
            border-left-color: #1976D2;
        }
        .node-item.selected {
            background: #e3f2fd !important;
            border-left: 4px solid #1976D2 !important;
            box-shadow: 0 4px 12px rgba(33, 150, 243, 0.3) !important;
        }
        .node-item.selected:hover {
            background: #e3f2fd !important;
        }
        .node-item.search-found {
            background: #fff3cd !important;
            border-left: 4px solid #ff9800 !important;
            box-shadow: 0 4px 16px rgba(255, 152, 0, 0.4) !important;
            animation: pulse-found 2s ease-in-out;
        }
        @keyframes pulse-found {
            0%, 100% { 
                box-shadow: 0 4px 16px rgba(255, 152, 0, 0.4);
            }
            50% { 
                box-shadow: 0 8px 24px rgba(255, 152, 0, 0.7);
                transform: translateY(-4px);
            }
        }
        /* Add styles for Skill nodes */
        .node-item[data-type="Skill"] {
            border-left: 4px solid #9C27B0;
        }
        .node-item[data-type="Skill"]:hover {
            background: #f8f9fa;
            border-left-color: #7B1FA2;
        }
        .node-item[data-type="Skill"].selected {
            background: #F3E5F5 !important;
            border-left: 4px solid #7B1FA2 !important;
            box-shadow: 0 4px 12px rgba(156, 39, 176, 0.3) !important;
        }
        .node-item[data-type="Skill"].selected:hover {
            background: #F3E5F5 !important;
        }
        .skill-info {
            margin-top: 0.5rem;
            padding: 0.5rem;
            background: #F3E5F5;
            border-radius: 4px;
        }
        .skill-info-label {
            font-weight: 500;
            color: #7B1FA2;
            margin-bottom: 0.25rem;
        }
        .skill-info-value {
            color: #4A148C;
            font-size: 0.9em;
        }
        .node-separator {
            height: 1px;
            background: #e0e0e0;
            margin: 0.5rem 0;
        }
        .node-header {
            display: flex;
            align-items: center;
            gap: 0.5rem;
            margin-bottom: 0.25rem;
        }
        .node-name {
            font-weight: 500;
            color: #2c3e50;
        }
        .node-type {
            font-size: 0.85em;
            color: #666;
        }
        .node-id {
            font-size: 0.8em;
            color: #888;
        }
        .node-icon {
            width: 24px;
            height: 24px;
            margin-right: 0.5rem;
        }
        .clickable-hint {
            font-size: 0.75em;
            color: #2196F3;
            font-style: italic;
        }
        .search-section {
            background: #f8f9fa;
            padding: 1rem;
            border-radius: 8px;
            border: 1px solid #e9ecef;
        }
        .initial-condition-status {
            display: inline-block;
            padding: 2px 8px;
            border-radius: 12px;
            font-size: 0.75em;
            font-weight: 500;
            margin-left: 8px;
        }
        .initial-condition-satisfied {
            background: #d4edda;
            color: #155724;
            border: 1px solid #c3e6cb;
        }
        .initial-condition-not-satisfied {
            background: #f8d7da;
            color: #721c24;
            border: 1px solid #f5c6cb;
        }
        .initial-condition-unknown {
            background: #e2e3e5;
            color: #383d41;
            border: 1px solid #d6d8db;
        }
        .initial-condition-reason {
            margin-top: 0.25rem;
            padding: 0.25rem;
            background: #f8f9fa;
            border-radius: 4px;
            font-size: 0.8em;
            color: #495057;
            font-style: italic;
        }
        </style>
        """)

        # Create main layout with two frames
        self._create_ui_layout()

    @property
    def current_node_id(self) -> int:
        """Get the current node ID"""
        return self._current_node_id

    @current_node_id.setter
    def current_node_id(self, value: int):
        """Set the current node ID and trigger update"""
        self._current_node_id = value
        self._update_current_node_info()

    def _reset_view(self):
        """Reset everything back to root level view"""
        # Remove highlighting from currently selected node
        if self.selected_node_element:
            self.selected_node_element.classes(remove="selected")
            self.selected_node_element = None

        # Remove search highlighting
        if self.search_highlighted_element:
            self.search_highlighted_element.classes(remove="search-found")
            self.search_highlighted_element = None

        # Remove all card columns except the root one (index 0)
        for i in range(len(self.card_columns) - 1, 0, -1):
            self.card_columns[i].delete()

        # Reset tracking arrays to only contain the root column
        self.card_columns = self.card_columns[:1]  # Keep only root column
        self.card_depths = self.card_depths[:1]  # Keep only root depth (0)

        # Clear node elements tracking for removed cards, but keep root level nodes
        root_node_ids = {node.id for node in self.bt.root.children}
        self.node_elements = {
            node_id: element
            for node_id, element in self.node_elements.items()
            if node_id in root_node_ids
        }

    def _find_node_by_id(self, node_id: str | int) -> Optional[Node]:
        """Find a node in the behavior tree by its ID"""
        return self.bt.nodes.get(int(node_id), None)

    def _find_path_to_node(self, target_node_id: str) -> list[Node] | None:
        """Find the path from root to the target node

        Returns:
            list[Node] | None: The path from root to the target node, or None if not found
        """

        def find_path(node, path):
            if node.id == target_node_id:
                return path + [node]
            if hasattr(node, "children"):
                for child in node.children:
                    result = find_path(child, path + [node])
                    if result:
                        return result
            return None

        return find_path(self.bt.root, [])

    async def navigate_to_node(self, node_id: str):
        """Navigate to and highlight a specific node by its ID"""
        if not node_id.strip():
            ui.notify("Please enter a node ID", type="warning")
            return

        # Find the target node
        target_node = self._find_node_by_id(node_id.strip())
        if not target_node:
            ui.notify(f'Node with ID "{node_id}" not found', type="negative")
            return

        # Find the path to the target node
        path = self._find_path_to_node(target_node.id)
        if not path:
            ui.notify("Could not find path to node", type="negative")
            return

        # Reset the view first
        self._reset_view()

        # Navigate through the path, expanding parent nodes
        current_depth = 0
        if len(path) > 2:
            for i, node in enumerate(path[:-1]):  # Exclude the target node itself
                # Find the next node in the path among current node's children
                next_node = path[i + 1] if i + 1 < len(path) else None
                if (
                    next_node
                    and hasattr(node, "children")
                    and next_node in node.children
                ):
                    # Expand this level to show the children
                    with self.container:
                        new_column = self._create_card_column(
                            node.children,
                            f"Children of: {node.name}",
                            current_depth + 1,
                        )
                        self.card_columns.append(new_column)
                        self.card_depths.append(current_depth + 1)
                    current_depth += 1

        # Small delay to ensure UI is rendered before highlighting
        self._highlight_target_node(target_node)
        self.current_node_id = target_node.id
        # ui.notify(f"Found and navigated to node: {target_node.name}", type="positive")

    def _highlight_target_node(self, target_node):
        """Find and highlight the target node element in the current UI"""
        # Clear previous search highlighting
        if self.search_highlighted_element:
            self.search_highlighted_element.classes(remove="search-found")

        # Find the element for this node
        if target_node.id in self.node_elements:
            element = self.node_elements[target_node.id]
            element.classes(add="search-found")
            self.search_highlighted_element = element

            # Scroll to the element (scroll its parent card into view)
            # This is a simplified approach - in a real implementation you might want
            # to use JavaScript to scroll to the specific element
            element.run_method(
                "scrollIntoView", {"behavior": "smooth", "block": "center"}
            )
        else:
            ui.notify("Target node is visible but element not found", type="warning")

    async def _on_search_click(self):
        """Handle search button click"""
        if self.search_input:
            node_id = self.search_input.value
            await self.navigate_to_node(node_id)

    def _create_ui_layout(self):
        """Create the main UI layout with Control Panel on left and Behavior Tree on right"""
        with ui.element("div").classes("page-layout"):
            # Control Panel Section (left side)
            with ui.element("div").classes("control-panel-section"):
                with ui.card().classes("h-full"):
                    ui.label("Control Panel").classes("text-2xl font-bold mb-4")

                    # Search Section
                    # with ui.element("div").classes("search-section mb-4"):
                    #     ui.label("Find Node by ID:").classes(
                    #         "font-semibold text-lg mb-2"
                    #     )
                    #     with ui.row().classes("gap-2 w-full"):
                    #         self.search_input = (
                    #             ui.input(
                    #                 placeholder="Enter node ID",
                    #                 on_change=lambda e: None,
                    #             )
                    #             .classes("flex-grow")
                    #             .on("keydown.enter", self._on_search_click)
                    #         )
                    #         ui.button("Search", icon="search").classes(
                    #             "bg-orange-500"
                    #         ).on("click", self._on_search_click)

                    #     with ui.row().classes("gap-2 w-full mt-2"):
                    #         ui.button("Clear Search", icon="clear").classes(
                    #             "bg-gray-500 w-full"
                    #         ).on(
                    #             "click",
                    #             lambda: (
                    #                 self.search_input.set_value(""),
                    #                 self._clear_search_highlighting(),
                    #             ),
                    #         )

                    #     # Add a sample node ID for reference
                    #     sample_node = self._get_sample_node_id()
                    #     if sample_node:
                    #         ui.label(f"Example ID: {sample_node}").classes(
                    #             "text-xs text-gray-600 mt-1 break-all"
                    #         )

                    # Current Node Information Section
                    with ui.column().classes("gap-2"):
                        ui.label("Current Node Information:").classes(
                            "font-semibold text-lg"
                        )
                        self.current_node_info_container = ui.column().classes(
                            "gap-1 ml-2"
                        )
                        self._update_current_node_info()

                    # Control buttons
                    with ui.column().classes("gap-3"):
                        ui.button("Reset View", icon="refresh").classes(
                            "w-full bg-blue-500"
                        ).on("click", self._reset_view)

                    ui.separator().classes("my-4")

                    # Tree Statistics
                    with ui.column().classes("gap-2"):
                        ui.label("Tree Statistics:").classes("font-semibold text-lg")
                        with ui.column().classes("gap-1 ml-2"):
                            ui.label(
                                f"Total Nodes: {self._count_total_nodes()}"
                            ).classes("text-sm")
                            ui.label(
                                f"Max Depth: {self._calculate_max_depth()}"
                            ).classes("text-sm")
                            ui.label(
                                f"Action Nodes: {self._count_action_nodes()}"
                            ).classes("text-sm")

                    ui.separator().classes("my-4")

                    # Navigation info
                    with ui.column().classes("gap-2"):
                        ui.label("Navigation:").classes("font-semibold text-lg")
                        with ui.column().classes("gap-1 ml-2"):
                            ui.label("• Click on blue/orange nodes to expand").classes(
                                "text-sm"
                            )
                            ui.label(
                                "• Green nodes are actions (non-clickable)"
                            ).classes("text-sm")
                            ui.label(
                                "• Selected nodes are highlighted in blue"
                            ).classes("text-sm")
                            ui.label("• Found nodes are highlighted in orange").classes(
                                "text-sm"
                            )

            # Behavior Tree Section (right side)
            with ui.element("div").classes("content-section"):
                # Tree Container
                with ui.element("div").classes("tree-container"):
                    with ui.card().classes("w-full h-full flex flex-col"):
                        ui.label("Behavior Tree").classes("text-2xl font-bold mb-4")

                        # Custom scroll container instead of ui.scroll_area
                        scroll_container = (
                            ui.element("div")
                            .classes("custom-scroll-container")
                            .style("flex: 1;")
                        )

                        # Add JavaScript to ensure scrollbar is always visible
                        ui.add_head_html("""
                        <script>
                        function ensureScrollbarVisible() {
                            const containers = document.querySelectorAll('.custom-scroll-container');
                            containers.forEach(container => {
                                // Force scrollbar to be visible
                                container.style.overflowX = 'scroll';
                                
                                // Ensure content is wide enough to trigger scrollbar
                                const content = container.querySelector('.bt-cards-container');
                                if (content) {
                                    content.style.minWidth = 'max-content';
                                }
                            });
                        }
                        
                        // Run on page load
                        document.addEventListener('DOMContentLoaded', ensureScrollbarVisible);
                        
                        // Run after any dynamic content changes
                        const observer = new MutationObserver(ensureScrollbarVisible);
                        observer.observe(document.body, { childList: true, subtree: true });
                        </script>
                        """)

                        with scroll_container:
                            # This inner div is the flex container for the card columns
                            self.container = ui.element("div").classes(
                                "bt-cards-container"
                            )
                            with self.container:
                                root_column = self._create_card_column(
                                    self.bt.root.children, "Root Level", 0
                                )
                                self.card_columns = [root_column]
                                self.card_depths = [0]

                # Image Monitor Section
                with ui.element("div").classes("image-monitor-section"):
                    ui.label("Image Monitor").classes("font-semibold text-lg mb-2")
                    self.image_monitor_container = ui.element("div").classes(
                        "image-grid"
                    )

        asyncio.run(self.navigate_to_node(str(self.bt.root.children[0].id)))

    def _count_total_nodes(self):
        """Count total number of nodes in the behavior tree"""

        def count_nodes(node):
            count = 1
            if hasattr(node, "children"):
                for child in node.children:
                    count += count_nodes(child)
            return count

        return count_nodes(self.bt.root)

    def _calculate_max_depth(self):
        """Calculate the maximum depth of the behavior tree"""

        def get_depth(node, current_depth=0):
            if not hasattr(node, "children") or not node.children:
                return current_depth
            return max(get_depth(child, current_depth + 1) for child in node.children)

        return get_depth(self.bt.root)

    def _count_action_nodes(self):
        """Count the number of action nodes in the behavior tree"""

        def count_actions(node):
            count = 1 if type(node) is ActionNode else 0
            if hasattr(node, "children"):
                for child in node.children:
                    count += count_actions(child)
            return count

        return count_actions(self.bt.root)

    def _clear_search_highlighting(self):
        """Clear any search highlighting from nodes"""
        if self.search_highlighted_element:
            self.search_highlighted_element.classes(remove="search-found")
            self.search_highlighted_element = None
        ui.notify("Search highlighting cleared", type="info")

    def _create_card_column(self, nodes, title="", depth=0):
        """Create a new card column with the given nodes"""
        card_column = ui.element("div").classes("card-column")
        with card_column:
            with ui.element("div").classes(
                f"card level-{depth % 6}"
            ):  # Cycle through 6 colors
                if title:
                    with ui.element("div").classes("level-label"):
                        ui.label(f"Level {depth}: {title}").classes("text-lg font-bold")
                with ui.element("div").classes("card-content"):
                    for i, node in enumerate(nodes):
                        if i > 0:  # Add separator between nodes
                            ui.element("div").classes("node-separator")
                        self._create_node(node, depth)
        return card_column

    def _create_node(self, node: Node, depth: int):
        """Create a node UI element with enhanced styling"""
        is_clickable = (
            type(node) is not ActionNode and hasattr(node, "children") and node.children
        )

        node_classes = "node-item"
        if is_clickable:
            node_classes += " clickable"

        with ui.element("div").classes(node_classes) as node_element:
            # Store node reference and element in our tracking dictionaries
            node_element.node_ref = node
            self.node_elements[node.id] = node_element

            with ui.element("div").classes("node-header"):
                if type(node) is SelectorNode:
                    icon = ui.icon("timeline", color="#2196F3")  # Material Blue
                elif type(node) is SequenceNode:
                    icon = ui.icon("call_split", color="#FF9800")  # Material Orange
                elif type(node) is ActionNode:
                    icon = ui.icon("arrow_forward", color="#4CAF50")  # Material Green
                elif type(node) is SkillNode:
                    icon = ui.icon("build", color="#9C27B0")  # Material Purple
                else:
                    raise ValueError(f"Unsupported node type: {type(node)}")

                # Add the icon to the header
                icon.classes("node-icon")
                ui.label(node.name).classes("node-name")

            ui.label(node.__class__.__name__.upper()).classes("node-type")
            ui.label(f"ID: {node.id}").classes("node-id")

            # Add skill-specific information for SkillNode
            if type(node) is SkillNode:
                with ui.element("div").classes("mt-2"):
                    ui.label("Skill Description:").classes("text-sm font-semibold")
                    ui.label(node.meta.skill_description).classes("text-sm")

                    # Initial condition with status
                    if node.meta.initial_condition:
                        ui.label("Initial Condition:").classes(
                            "text-sm font-semibold mt-1"
                        )

                        # Create a container for the initial condition and status
                        with ui.row().classes("items-center gap-1"):
                            ui.label(node.meta.initial_condition).classes(
                                "text-sm flex-grow"
                            )

                        # Add reason if available
                        if node.id in self.skill_initial_condition_reason:
                            reason = self.skill_initial_condition_reason[node.id]
                            if reason:
                                ui.label(f"Reason: {reason}").classes(
                                    "initial-condition-reason"
                                )

                    # Terminal conditions
                    if node.meta.terminal_conditions_set:
                        ui.label("Terminal Conditions:").classes(
                            "text-sm font-semibold mt-1"
                        )
                        ui.label(node.meta.terminal_conditions_set).classes("text-sm")

            # Add click hint for clickable nodes
            if is_clickable:
                ui.label(f"Click to view {len(node.children)} children").classes(
                    "clickable-hint"
                )

                # Add click handler with depth information
                node_element.on(
                    "click",
                    lambda e, n=node, elem=node_element, d=depth: self._on_node_click(
                        n, elem, d
                    ),
                )

    def _on_node_click(self, node: Node, node_element, current_depth: int):
        """Handle node click - remove cards deeper than current level and create new one"""
        if hasattr(node, "children") and node.children:
            # Remove highlighting from previously selected node
            if self.selected_node_element:
                self.selected_node_element.classes(remove="selected")

            # Clear search highlighting when manually navigating
            if self.search_highlighted_element:
                self.search_highlighted_element.classes(remove="search-found")
                self.search_highlighted_element = None

            # Highlight the clicked node
            node_element.classes(add="selected")
            self.selected_node_element = node_element

            # Remove all cards deeper than the current depth
            target_depth = current_depth + 1
            cards_to_remove = []
            depths_to_remove = []

            for i, card_depth in enumerate(self.card_depths):
                if card_depth >= target_depth:
                    cards_to_remove.append(i)
                    depths_to_remove.append(card_depth)

            # Remove cards from the end to avoid index issues
            for i in reversed(cards_to_remove):
                self.card_columns[i].delete()

            # Keep only the cards with depth less than target_depth
            self.card_columns = [
                col
                for i, col in enumerate(self.card_columns)
                if i not in cards_to_remove
            ]
            self.card_depths = [
                depth
                for i, depth in enumerate(self.card_depths)
                if i not in cards_to_remove
            ]

            # Create new card column with children at the next depth level
            with self.container:
                new_column = self._create_card_column(
                    node.children, f"Children of: {node.name}", target_depth
                )
                self.card_columns.append(new_column)
                self.card_depths.append(target_depth)

            # Update current node info
            self.current_node_id = node.id

    def _get_sample_node_id(self):
        """Get a sample node ID from the tree for user reference"""
        if (
            self.bt
            and self.bt.root
            and hasattr(self.bt.root, "children")
            and self.bt.root.children
        ):
            # Try to find an action node first as they are most likely to be searched
            def find_action_node(node):
                if type(node) is ActionNode:
                    return node.id
                if hasattr(node, "children"):
                    for child in node.children:
                        result = find_action_node(child)
                        if result:
                            return result
                return None

            action_id = find_action_node(self.bt.root)
            if action_id:
                return action_id

            # If no action node found, return the first available child node
            return (
                self.bt.root.children[0].id
                if self.bt.root.children
                else self.bt.root.id
            )
        return None

    def _update_current_node_info(self):
        """Update the current node information in the UI"""
        if not self.current_node_info_container:
            return

        self.current_node_info_container.clear()

        node = self._find_node_by_id(self.current_node_id)
        if node:
            with self.current_node_info_container:
                ui.label(f"Node ID: {node.id}").classes("text-sm font-medium")
                ui.label(f"Name: {node.name}").classes("text-sm")
                ui.label(f"Type: {node.__class__.__name__}").classes("text-sm")

                # Add children count if applicable
                if hasattr(node, "children") and node.children:
                    ui.label(f"Children: {len(node.children)}").classes("text-sm")

                # Special handling for SkillNode
                if isinstance(node, SkillNode):
                    ui.separator().classes("my-2")
                    ui.label("Skill Information:").classes(
                        "text-sm font-semibold text-purple-700"
                    )

                    # Skill description
                    if node.meta.skill_description:
                        ui.label("Description:").classes("text-xs font-medium mt-1")
                        ui.label(node.meta.skill_description).classes(
                            "text-xs text-gray-700 break-words"
                        )

                    # Initial condition with status
                    if node.meta.initial_condition:
                        ui.label("Initial Condition:").classes(
                            "text-xs font-medium mt-2"
                        )

                        # Create a container for the initial condition and status
                        with ui.row().classes("items-center gap-1"):
                            ui.label(node.meta.initial_condition).classes(
                                "text-xs text-gray-700 break-words bg-blue-50 p-2 rounded flex-grow"
                            )

                            # Add status indicator
                            if node.id in self.skill_initial_condition_satisfied:
                                satisfied = self.skill_initial_condition_satisfied[
                                    node.id
                                ]
                                if satisfied:
                                    ui.label("✓").classes(
                                        "initial-condition-status initial-condition-satisfied"
                                    )
                                else:
                                    ui.label("✗").classes(
                                        "initial-condition-status initial-condition-not-satisfied"
                                    )
                            else:
                                ui.label("?").classes(
                                    "initial-condition-status initial-condition-unknown"
                                )

                        # Add reason if available
                        if node.id in self.skill_initial_condition_reason.keys():
                            reason = self.skill_initial_condition_reason[node.id]
                            if reason:
                                ui.label(f"Reason: {reason}").classes(
                                    "initial-condition-reason"
                                )

                    # Terminal conditions
                    if node.meta.terminal_conditions_set:
                        ui.label("Terminal Conditions:").classes(
                            "text-xs font-medium mt-2"
                        )
                        ui.label(node.meta.terminal_conditions_set).classes(
                            "text-xs text-gray-700 break-words bg-blue-50 p-2 rounded"
                        )
        else:
            with self.current_node_info_container:
                ui.label("No node selected").classes("text-sm text-gray-500")

    async def update_image(self, image_source: str, image: Image.Image):
        """Update or create an image display in the monitor panel"""
        if image_source not in self.image_containers:
            # Create new container for this image source
            with self.image_monitor_container:
                with ui.element("div").classes("image-container"):
                    ui.label(image_source.replace("image/", "")).classes("image-title")
                    image_display = ui.image().props("no-transition no-spinner")
                    self.image_containers[image_source] = image_display

        # Update the image
        self.image_containers[image_source].set_source(image)

    async def update_skill_initial_condition_satisfied(
        self, node_id: int, satisfied: bool
    ):
        """Update the initial condition satisfaction status for a skill node"""
        self.skill_initial_condition_satisfied[node_id] = satisfied
        await self._refresh_skill_node_display(node_id)

    async def update_skill_initial_condition_reason(self, node_id: int, reason: str):
        """Update the initial condition reason for a skill node"""
        self.skill_initial_condition_reason[node_id] = reason
        await self._refresh_skill_node_display(node_id)

    async def _refresh_skill_node_display(self, node_id: int):
        """Refresh the display of a specific skill node and current node info if applicable"""
        # Update current node info if this is the currently selected node
        self._update_current_node_info()

        # Note: For the node cards in the tree view, we would need to rebuild them
        # or implement a more sophisticated update mechanism. For now, the main
        # display update happens in the current node info panel.
        # A full implementation might involve storing references to specific UI elements
        # within each node card and updating them directly.


def dora_thread(bt_ui: BehaviorTreeUI):
    """Run the Dora node in a separate thread"""
    node = DoraNode()
    print("dora_thread started")

    for event in node:
        asyncio.run(dora_iter(event, bt_ui))


async def dora_iter(event, bt_ui: BehaviorTreeUI):
    match event["type"]:
        case "STOP":
            print("[Dora Thread] Exit skill visualizer node.")
            app.shutdown()
            sys.exit(0)
        case "INPUT":
            pass
        case _:
            return

    match event["id"]:
        case "skill/index":
            print(f"navigating to {str(event['value'].to_numpy().item())}")
            asyncio.create_task(
                bt_ui.navigate_to_node(str(event["value"].to_numpy().item()))
            )
        case "skill/initial_condition_satisfied":
            satisfied = False
            try:
                # The value is a boolean
                satisfied = event["value"][0].as_py()
            except Exception as e:
                print(f"Error processing initial condition satisfied: {e}")

            node_id = bt_ui.current_node_id
            print(
                f"Setting initial condition satisfied for current node {node_id}: {satisfied}"
            )
            asyncio.create_task(
                bt_ui.update_skill_initial_condition_satisfied(node_id, satisfied)
            )
        case "skill/initial_condition_reason":
            # The value is a string.
            reason = ""
            try:
                reason_val = event["value"][0].as_py()
                if isinstance(reason_val, bytes):
                    reason = reason_val.decode("utf-8")
                else:
                    reason = str(reason_val)
            except Exception as e:
                print(f"Error processing initial condition reason: {e}")

            node_id = bt_ui.current_node_id
            print(
                f"Setting initial condition reason for current node {node_id}: {reason}"
            )
            asyncio.create_task(
                bt_ui.update_skill_initial_condition_reason(node_id, reason)
            )
        case "stop":
            print("[Dora Thread] Exit skill visualizer node.")
            app.shutdown()
            sys.exit(0)
        case img_id if img_id.startswith("image/"):
            image: Image.Image = DoraImageCodec.decode(event)
            asyncio.create_task(bt_ui.update_image(img_id, image))
        case _:
            pass


def main():
    # Reading env variables
    dataset_config = force_getenv("DATASET_CONFIG")
    grounded_skill_path = force_getenv("GROUNDED_SKILL_PATH")
    yaml = YAML(typ="safe")
    with open(dataset_config, "r") as f:
        dataset = yaml.load(f)
    skill_ids: list[str] = dataset["skill_ids"]
    bt_yaml = f"""
    root:
      name: {dataset["task_id"]}
      type: Sequence
      children:
    """
    for skill_id in skill_ids:
        bt_yaml += f"""
        - type: Skill
          name: {"_".join(skill_id.split(".")[-1].split("_")[:-1])}_{skill_id.split("_")[-1]}
          meta: {grounded_skill_path}/{skill_id}.yaml
        """
    bt = BehaviorTree(bt_description=bt_yaml)
    bt_ui = BehaviorTreeUI(bt)

    # Register cleanup function
    def cleanup():
        print("[Main Thread] Cleaning up...")
        app.shutdown()

    atexit.register(cleanup)

    # Start the Dora thread
    app.on_startup(lambda: threading.Thread(target=dora_thread, args=(bt_ui,)).start())

    try:
        ui.run()
    except Exception as e:
        print(f"[Main Thread] Error: {e}")
        cleanup()
        sys.exit(1)


if __name__ in {"__main__", "__mp_main__"}:
    main()
