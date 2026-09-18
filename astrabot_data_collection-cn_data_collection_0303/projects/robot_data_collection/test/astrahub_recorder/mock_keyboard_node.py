"""
Mock keyboard node for testing - simulates keyboard events and recording workflow.

Author: Auto-generated
Date: 2025-01-XX
Description: Generates mock keyboard events and can trigger recording workflow
(start_record, stop_record, save) for automated testing.
"""

import os
import dora
import pyarrow as pa
import time


def main():
    """Main entry point for mock keyboard node."""
    node = dora.Node()
    print("[mock_keyboard] Mock keyboard node started")

    # Configuration
    auto_terminate = bool(int(os.getenv("AUTO_TERMINATE", "0")))  # Auto terminate after duration
    terminate_duration = float(os.getenv("TERMINATE_DURATION", "60.0"))  # Seconds before auto-terminate
    send_esc_on_start = bool(int(os.getenv("SEND_ESC_ON_START", "0")))  # Send ESC immediately (for testing)
    
    # Recording workflow automation
    auto_recording_workflow = bool(int(os.getenv("AUTO_RECORDING_WORKFLOW", "1")))  # Auto run recording workflow
    record_duration = float(os.getenv("RECORD_DURATION", "5.0"))  # Duration to record before stopping
    save_quality = os.getenv("SAVE_QUALITY", "smooth")  # Quality to save with: smooth, corrected, fail, abort

    start_time = time.time()
    esc_sent = False
    workflow_state = "idle"  # idle, recording, stopped, saved
    last_action_time = 0

    # Send ESC immediately if configured (useful for quick tests)
    if send_esc_on_start:
        node.send_output("esc", pa.array([True]))
        print("[mock_keyboard] Sent ESC on start")
        esc_sent = True
        return

    print(f"[mock_keyboard] Auto workflow: {auto_recording_workflow}, Record duration: {record_duration}s, Save quality: {save_quality}")

    for event in node:
        if event["type"] == "INPUT":
            dora_id = event["id"]

            if dora_id == "tick":
                current_time = time.time() - start_time
                time_since_last_action = current_time - last_action_time

                # Auto recording workflow
                if auto_recording_workflow and not esc_sent:
                    if workflow_state == "idle" and time_since_last_action > 2.0:
                        # Start recording (send record_toggle signal)
                        node.send_output("record_toggle", pa.array([True]))
                        workflow_state = "recording"
                        last_action_time = current_time
                        print(f"[mock_keyboard] Auto: Started recording at {current_time:.1f}s")

                    elif workflow_state == "recording" and time_since_last_action >= record_duration:
                        # Stop recording (send record_toggle signal again)
                        node.send_output("record_toggle", pa.array([True]))
                        workflow_state = "stopped"
                        last_action_time = current_time
                        print(f"[mock_keyboard] Auto: Stopped recording at {current_time:.1f}s")

                    elif workflow_state == "stopped" and time_since_last_action > 1.0:
                        # Save episode with quality (send status_* signal)
                        status_signal = f"status_{save_quality}"
                        node.send_output(status_signal, pa.array([True]))
                        workflow_state = "saved"
                        last_action_time = current_time
                        print(f"[mock_keyboard] Auto: Saved episode as '{save_quality}' at {current_time:.1f}s")

                    elif workflow_state == "saved" and time_since_last_action > 2.0:
                        # Reset for next cycle or terminate
                        if current_time < terminate_duration - 5.0:
                            # Start next recording cycle
                            workflow_state = "idle"
                            last_action_time = current_time
                            print(f"[mock_keyboard] Auto: Ready for next recording cycle")
                        else:
                            # Terminate before duration expires
                            pass

                # Auto terminate after duration
                if auto_terminate and not esc_sent and current_time >= terminate_duration:
                    node.send_output("esc", pa.array([True]))
                    print(f"[mock_keyboard] Auto: Sent ESC after {terminate_duration}s")
                    esc_sent = True
                    break

            elif dora_id == "stop":
                print("[mock_keyboard] Stopping...")
                break

    print("[mock_keyboard] Exited")


if __name__ == "__main__":
    main()

