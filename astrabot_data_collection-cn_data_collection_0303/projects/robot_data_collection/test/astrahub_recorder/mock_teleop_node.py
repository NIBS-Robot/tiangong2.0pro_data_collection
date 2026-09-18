"""
Mock teleop node for testing - simulates button presses for testing.

Author: Auto-generated
Date: 2025-01-XX
Description: Generates mock teleop button signals for testing recorder controls.
"""

import os
import dora
import pyarrow as pa
import time


def main():
    """Main entry point for mock teleop node."""
    node = dora.Node()
    print("[mock_teleop] Mock teleop node started")

    # Configuration
    auto_record = bool(int(os.getenv("AUTO_RECORD", "0")))  # Auto toggle recording
    auto_advance_skill = bool(int(os.getenv("AUTO_ADVANCE_SKILL", "0")))  # Auto advance skills
    record_duration = float(os.getenv("RECORD_DURATION", "5.0"))  # Seconds to record

    start_time = time.time()
    last_record_toggle = 0
    recording = False
    skill_index = 0

    for event in node:
        if event["type"] == "INPUT":
            dora_id = event["id"]

            if dora_id == "tick":
                current_time = time.time() - start_time

                # Auto record toggle for testing
                if auto_record:
                    if not recording and current_time - last_record_toggle > 2.0:
                        # Start recording
                        node.send_output("Button_A", pa.array([True]))
                        recording = True
                        last_record_toggle = current_time
                        print("[mock_teleop] Auto: Started recording")
                    elif recording and current_time - last_record_toggle > record_duration:
                        # Stop recording
                        node.send_output("Button_A", pa.array([True]))
                        recording = False
                        last_record_toggle = current_time
                        print("[mock_teleop] Auto: Stopped recording")

                # Auto advance skill
                if auto_advance_skill and recording and int(current_time) % 3 == 0:
                    node.send_output("Button_X", pa.array([True]))
                    print(f"[mock_teleop] Auto: Advanced skill")

            elif dora_id == "stop":
                print("[mock_teleop] Stopping...")
                break

    print("[mock_teleop] Exited")


if __name__ == "__main__":
    main()

