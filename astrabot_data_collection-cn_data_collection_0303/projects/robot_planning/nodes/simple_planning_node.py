import os
import dora
import yaml
import time
import pyarrow as pa
from robot_planning.bt import BehaviorTree, SkillNode
# from robot_common.constants import SKILL_LIBRARY_DIR


class SimplePlanningNode:
    def __init__(self):
        """Initialize the simple planning node."""
        # Load dataset config
        skill_config_path = os.getenv("SKILL_CONFIG")
        assert skill_config_path is not None, (
            "SKILL_CONFIG environment variable must be set"
        )

        with open(skill_config_path, "r", encoding="utf-8") as f:
            self.skill_config = yaml.safe_load(f)

        # Get skill sequence from config
        self.skill_ids = self.skill_config["skill_ids"]
        if not self.skill_ids:
            raise ValueError("No skill_ids found in dataset config")

        # Get grounded skill library path
        self.skill_library_path = os.getenv("SKILL_LIBRARY_PATH")
        if self.skill_library_path is None:
            raise ValueError("SKILL_LIBRARY_PATH environment variable must be set")

        # Initialize behavior tree
        self.skills = BehaviorTree.from_skill_ids(  # LOCATE THE SKILLS IN THE LIBRARY, get info from the library.
            self.skill_ids, self.skill_library_path
        )
        self.skills.tick()  # step to start the first skill
        self.episode_start = False

        # Initialize Dora node
        self.node = dora.Node()
        print(
            f"[simple_planning] Initialized with {len(self.skill_ids)} skills from config"
        )
        print(f"[simple_planning] Skill sequence: {self.skill_ids}")

        # Send initial skill description
        # self.node.send_output(
        #     "skill_info",
        #     pa.array([
        #         {"skill_metadata": self.skills.to_dict()}
        #     ]),
        # )
        # Send initial skill instruction.
        time.sleep(1)
        self.send_skill_instruction()

    @property
    def current_skill(self) -> SkillNode:
        """Get the current skill node."""
        return self.skills.current_node

    def send_skill_conditions(self):
        """Send the current skill's conditions."""
        # TODO: Make this a dictionary.
        self.node.send_output(
            "skill_info",
            pa.array([{"skill_id": str(self.current_skill.meta.skill_id)}]),
        )
        self.node.send_output(
            "initial_condition", pa.array([self.current_skill.meta.initial_condition])
        )
        self.node.send_output(
            "terminal_condition",
            pa.array([self.current_skill.meta.terminal_conditions_set]),
        )

    def send_skill_id(self):
        """Send the current skill's id."""
        self.node.send_output("skill_id", pa.array([self.current_skill.meta.skill_id]))

    def send_skill_instruction(self):
        """Send the current skill's instruction."""
        skill_instruction_dict = {
            "skill_id": self.current_skill.meta.skill_id,
            "skill_instruction": self.current_skill.meta.get_minimal_prompt(),
        }
        print(f"[simple_planning] Sending skill instruction: {self.current_skill.meta.skill_id}")
        self.node.send_output("skill_instruction", pa.array([skill_instruction_dict]))

    def reset_skill_graph(self):
        """Reset the skill graph to the first skill."""
        self.skills.reset()
        self.skills.tick()

    def advance_skill(self):
        """Advance to the next skill in the behavior tree."""
        if not self.skills.running:
            self.skills.reset()
        self.skills.tick()

        # Send updated skill info
        # self.send_skill_conditions()
        self.send_skill_instruction()
        self.send_skill_id()
        print(
            f"[simple_planning] Advanced to skill: {self.current_skill.meta.skill_id}"
        )

    def run(self):
        """Run the planning node."""
        print("[simple_planning] Starting...")

        # Send initial conditions and instruction
        # self.send_skill_conditions()
        self.send_skill_instruction()
        self.send_skill_id()

        # Main event loop
        for event in self.node:
            if event["type"] == "INPUT":
                dora_id = event["id"]

                if dora_id == "next_skill":
                    # Advance to next skill, only when the episode is started.
                    if self.episode_start:
                        pressed = event["value"][0].as_py()
                        if pressed:
                            print("[simple_planning] Advancing to next skill")
                            self.advance_skill()

                elif dora_id == "reset":
                    if not self.episode_start:
                        # Trigger reset only when the episode is not started.
                        value = event["value"][0].as_py()
                        if value:
                            # reset is mapped to button press.
                            print(f"[simple_planning] Resetting skill graph to {self.current_skill.meta.skill_id}")
                            self.reset_skill_graph()
                            self.send_skill_instruction()

                elif dora_id == "episode_status":
                    value = event["value"][0].as_py()
                    self.episode_start = value

                elif dora_id == "terminate":
                    # Handle termination
                    print("[simple_planning] Terminating...")
                    break


def main():
    """Main entry point."""
    node = SimplePlanningNode()
    node.run()


if __name__ == "__main__":
    main()
