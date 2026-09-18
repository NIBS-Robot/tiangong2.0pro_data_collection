#!/usr/bin/env python3
"""
Run the Skill Grounding UI.
"""

from pathlib import Path
import sys
from robot_planning.skill.ui.app import app

# Add the parent directory to the Python path
parent_dir = str(Path(__file__).resolve().parents[4])
if parent_dir not in sys.path:
    sys.path.append(parent_dir)


# Ensure the required directories exist
def ensure_directories():
    ui_dir = Path(__file__).parent

    # Create static directory
    static_dir = ui_dir / "static"
    static_dir.mkdir(exist_ok=True)

    # Create templates directory
    templates_dir = ui_dir / "templates"
    templates_dir.mkdir(exist_ok=True)

    # Create grounded_skills directory
    grounded_skills_dir = ui_dir / "grounded_skills"
    grounded_skills_dir.mkdir(exist_ok=True)

    # Create skill_graphs directory
    skill_graphs_dir = ui_dir / "skill_graphs"
    skill_graphs_dir.mkdir(exist_ok=True)

    print(f"Created or verified directories:")
    print(f"- Static: {static_dir}")
    print(f"- Templates: {templates_dir}")
    print(f"- Grounded Skills: {grounded_skills_dir}")
    print(f"- Skill Graphs: {skill_graphs_dir}")


if __name__ == "__main__":
    # Ensure directories exist
    ensure_directories()

    print("Starting Skill Grounding UI on http://localhost:5001")
    print("Press Ctrl+C to stop the server")
    app.run(debug=True, host="0.0.0.0", port=5001)
