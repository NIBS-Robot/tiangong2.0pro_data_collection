"""
Author: jinhong.yu
Date: 2025-01-09 16:42:51
LastEditors: jinhong.yu yjh849625800@gmail.com
LastEditTime: 2025-09-04 13:52:31
FilePath: /rndcode/projects/robot_data_collection/node/teleop/teleop_livekit_node.py
Description:

"""

from dora import Node
from robot_data_collection.node.teleop.streaming.livekit_streaming.livekit_teleop_handler import (
    TeleopFrame,
)
import pyarrow as pa
from collections import deque
from pathlib import Path
import os
import time
from statistics import mean, stdev
import matplotlib.pyplot as plt
import matplotlib.dates as mdates
from datetime import datetime
# from robot_runtime.dora import (
#     DoraNodeChild,
#     TimerOutput,
#     NodeOutput,
#     NodeInput,
#     PythonSource,
# )

GRIPPER_MODE = int(os.getenv("GRIPPER_MODE", "0"))



class TeleopAllInOneNode:
    def __init__(self) -> None:
        self.node = Node()
        self.frame_queue = deque(maxlen=1)
        self.output_list = None
        self.parse_output_list()
        # from pprint import pprint
        # pprint(self.output_list)
        # self.last_frame_data = TeleopFrame.default_data().data
        self.previous_status = {
            "Button_RJS": False,
            "Button_LJS": False,
            "right_gripper_pause_state": False,
            "left_gripper_pause_state": False,
            "Axis_IndexTrigger_R": 0.0,
            "Axis_IndexTrigger_L": 0.0,
            "Button_Touch_IndexTrigger_R": False,
            "Button_Touch_IndexTrigger_L": False,
            "trigger_toggle_state_R": False,
            "trigger_toggle_state_L": False,
        }
        self.data_name_list = {
            "Action_R",
            "Action_L",
            "Action_Head",
            "Button_A",
            "Button_B",
            "Button_X",
            "Button_Y",
            "Button_RJS",
            "Button_LJS",
            "Button_Touch_A",
            "Button_Touch_B",
            "Button_Touch_X",
            "Button_Touch_Y",
            "Button_Touch_RJS",
            "Button_Touch_LJS",
            "Button_Touch_IndexTrigger_R",
            "Button_Touch_IndexTrigger_L",
            "Axis_IndexTrigger_R",
            "Axis_IndexTrigger_L",
            "Axis_HandTrigger_R",
            "Axis_HandTrigger_L",
            "Axis_RJS",
            "Axis_LJS",
            "isSafe_R",
            "isSafe_L",
            "isActive_Head",  # send from VR, when safe and data["isActive_Head"] is true
            "Pose_to_CalibrationBase_R",
            "Pose_to_CalibrationBase_L",
            "Pose_to_CalibrationBase_Head",
            "Function_JS_DPad_left",
            "Function_JS_DPad_right",
            "Signal_Mode",
        }

        self.prev_button_state = {}

        self.prev_key_state = {
            "Function_JS_DPad_right": "0",
            "Function_JS_DPad_left": "0",
            # "Function_Exit": False,
        }

        self.is_valid = {
            "Action_R": False,
            "Action_L": False,
            "Action_Head": False,
        }

        self.signal_mode = 0

        # Statistics for teleop_raw_data stability
        # Window size ~2 seconds (aligned with tick_debug 2000 ms)
        self.teleop_stats_window_sec = 2.0
        self.teleop_total_calls = 0
        # Track packet sequence numbers and timestamps for loss detection
        self.teleop_last_sequence = None
        self.teleop_last_timestamp = None
        # Store packet loss counts and time intervals in the window
        self.teleop_window_packet_losses = deque()  # list of lost packet counts per frame
        self.teleop_window_time_intervals = deque()  # list of time intervals in ms
        # Store timestamps for accurate window-based frequency calculation
        self.teleop_window_timestamps = deque()  # list of timestamps (ms) for packets in window
        # Store out-of-order detection: (is_out_of_order, offset) per frame
        self.teleop_window_out_of_order = deque()  # list of (is_out_of_order: bool, offset: int)
        # Threshold for sequence wrap-around detection (if seq drops by more than this, assume wrap)
        self.sequence_wrap_threshold = 1_000_000
        # Track overall statistics across the entire session
        self.teleop_total_packet_loss = 0  # Total lost packets across entire session
        self.teleop_total_out_of_order = 0  # Total out-of-order packets across entire session
        self.teleop_first_sequence = None  # First sequence number received
        self.teleop_first_timestamp = None  # First timestamp received
        self.teleop_stats_history = []  # List to store each window's statistics
        # Track received sequence numbers for more accurate loss calculation
        self.teleop_received_sequences = set()  # Set of all received sequence numbers
        # Path for saving statistics plots
        base_dir = Path(__file__).resolve().parent
        self.teleop_stats_plot_path = base_dir / "teleop_packet_loss_stats.png"
        self.teleop_pose_plot_path = base_dir / "teleop_pose_plot.png"
        
        # Store pose data for plotting (x, y, z for each of 3 poses)
        self.pose_0_x = []  # First pose x coordinates
        self.pose_0_y = []  # First pose y coordinates
        self.pose_0_z = []  # First pose z coordinates
        self.pose_1_x = []  # Second pose x coordinates
        self.pose_1_y = []  # Second pose y coordinates
        self.pose_1_z = []  # Second pose z coordinates
        self.pose_2_x = []  # Third pose x coordinates
        self.pose_2_y = []  # Third pose y coordinates
        self.pose_2_z = []  # Third pose z coordinates
        self.pose_timestamps = []  # Timestamps for each pose sample
        self.pose_first_timestamp = None  # First timestamp for relative time calculation

    def run(self):
        print("[Teleop] Teleop node spinning.")
        for event in self.node:
            if event["type"] == "INPUT":
                if event["id"] == "tick":
                    data = self.read_data()
                    if data is None:
                        continue
                    for data_name in self.data_name_list:
                        if data_name in data and data[data_name] is not None:
                            if data_name.startswith("Signal_Mode"):
                                self.signal_mode = data[data_name]
                            elif data_name.startswith("Button"):
                                parsed_topic = self.parse_topic(data_name)
                                if self.signal_mode == 0:
                                    if data[
                                        data_name
                                    ] is not self.prev_button_state.get(
                                        parsed_topic, False
                                    ):
                                        # print(
                                        #     f"[Teleop] {parsed_topic} changed to {data[data_name]}"
                                        # )
                                        self.send_output(
                                            data_name, pa.array([data[data_name]])
                                        )
                                        self.prev_button_state[parsed_topic] = data[
                                            data_name
                                        ]
                                elif self.signal_mode == 1:
                                    if data[data_name] and (
                                        data[data_name]
                                        is not self.prev_button_state.get(
                                            parsed_topic, False
                                        )
                                    ):
                                        # print(
                                        #     f"[Teleop] {parsed_topic} changed to {data[data_name]}"
                                        # )
                                        self.send_output(
                                            data_name, pa.array([data[data_name]])
                                        )
                                    self.prev_button_state[parsed_topic] = data[
                                        data_name
                                    ]
                            elif data_name.startswith("Action_R"):
                                new_is_valid = data.get(
                                    "Axis_HandTrigger_R", 0.0
                                ) >= 0.5 and data.get("isSafe_R", False)
                                # print(f"[Teleop] Action_R: {data[data_name]}")
                                self.is_valid["Action_R"] = new_is_valid
                                self.send_output(
                                    data_name,
                                    data[data_name],
                                    metadata={
                                        "is_valid": self.is_valid["Action_R"],
                                        "is_relative": True,
                                        "is_valid_action": True,
                                    },
                                )
                            elif data_name.startswith("Action_L"):
                                self.is_valid["Action_L"] = data.get(
                                    "Axis_HandTrigger_L", 0.0
                                ) >= 0.5 and data.get("isSafe_L", False)
                                self.send_output(
                                    data_name,
                                    data[data_name],
                                    metadata={
                                        "is_valid": self.is_valid["Action_L"],
                                        "is_relative": True,
                                        "is_valid_action": True,
                                    },
                                )
                            elif data_name.startswith("isActive_Head"):
                                self.is_valid["Action_Head"] = data.get(
                                    "isActive_Head", False
                                )
                            elif data_name.startswith("Action_Head"):
                                self.send_output(
                                    data_name,
                                    data[data_name],
                                    metadata={
                                        "is_valid": self.is_valid["Action_Head"],
                                        "is_relative": True,
                                        "is_valid_action": True,
                                    },
                                )
                            elif data_name.startswith("Pose_to_CalibrationBase"):
                                self.send_output(data_name, [data[data_name]])
                            elif data_name.startswith("Function_JS_DPad"):
                                self.send_js_dpad(data, data_name)
                            else:
                                self.send_output(data_name, [data[data_name]])
                elif event["id"] == "tick_debug":
                    # tick_debug is configured to be called every 2000 ms,
                    # so we use it as the clock to report statistics.
                    self.send_output("tick_debug", [0])
                    self.log_teleop_raw_data_stats()
                elif event["id"] == "teleop_raw_data":
                    raw_data = str(event["value"][0].as_py())
                    # print(f"[Teleop] raw_data: {raw_data}")
                    
                    current_timestamp = None
                    # Parse sequence number and timestamp from raw_data
                    # Format: VRDATA|...|sequence|timestamp|...|END
                    # Example: VRDATA|462|...|6384|1767897868323|22832|END
                    try:
                        parts = raw_data.split("|")
                        if len(parts) >= 4 and parts[-1] == "END":
                            # Sequence number is at parts[-4], timestamp is at parts[-3]
                            sequence_str = parts[-4]
                            timestamp_str = parts[-3]
                            
                            current_sequence = int(sequence_str)
                            current_timestamp = int(timestamp_str)  # milliseconds
                            
                            # Record received sequence number for accurate loss calculation
                            self.teleop_received_sequences.add(current_sequence)
                            
                            # Record first sequence number and timestamp
                            if self.teleop_first_sequence is None:
                                self.teleop_first_sequence = current_sequence
                                self.teleop_first_timestamp = current_timestamp
                            
                            # Calculate packet loss, time interval, and out-of-order detection
                            if self.teleop_last_sequence is not None:
                                # Detect out-of-order: current sequence < last sequence
                                # But exclude sequence wrap-around (if drop is too large)
                                seq_diff = current_sequence - self.teleop_last_sequence
                                is_out_of_order = False
                                out_of_order_offset = 0
                                
                                if seq_diff < 0:
                                    # Sequence decreased - could be out-of-order or wrap-around
                                    drop_magnitude = abs(seq_diff)
                                    if drop_magnitude < self.sequence_wrap_threshold:
                                        # Likely out-of-order (not wrap-around)
                                        is_out_of_order = True
                                        out_of_order_offset = drop_magnitude
                                        # Update overall out-of-order count
                                        self.teleop_total_out_of_order += 1
                                
                                self.teleop_window_out_of_order.append((is_out_of_order, out_of_order_offset))
                                
                                # Calculate lost packets (current - last - 1)
                                # Only count if sequence increased (not out-of-order)
                                if seq_diff > 0:
                                    lost_packets = max(0, current_sequence - self.teleop_last_sequence - 1)
                                    self.teleop_window_packet_losses.append(lost_packets)
                                    # Update overall packet loss count
                                    self.teleop_total_packet_loss += lost_packets
                                else:
                                    # Out-of-order or same sequence, no packet loss detected
                                    self.teleop_window_packet_losses.append(0)
                                
                                # Calculate time interval (current - last) in ms
                                if self.teleop_last_timestamp is not None:
                                    time_interval_ms = current_timestamp - self.teleop_last_timestamp
                                    if time_interval_ms > 0:  # Only record positive intervals
                                        self.teleop_window_time_intervals.append(time_interval_ms)
                            
                            self.teleop_last_sequence = current_sequence
                            self.teleop_last_timestamp = current_timestamp
                            self.teleop_total_calls += 1
                            
                            # Add timestamp to window for accurate frequency calculation
                            self.teleop_window_timestamps.append(current_timestamp)
                            
                            # Keep only data in the last N seconds (based on actual time window)
                            window_start_ms = current_timestamp - (self.teleop_stats_window_sec * 1000)
                            while (
                                len(self.teleop_window_timestamps) > 0
                                and self.teleop_window_timestamps[0] < window_start_ms
                            ):
                                self.teleop_window_timestamps.popleft()
                                if len(self.teleop_window_packet_losses) > 0:
                                    self.teleop_window_packet_losses.popleft()
                                if len(self.teleop_window_time_intervals) > 0:
                                    self.teleop_window_time_intervals.popleft()
                                if len(self.teleop_window_out_of_order) > 0:
                                    self.teleop_window_out_of_order.popleft()
                            
                            # Fallback: limit queue size to prevent memory issues
                            # Assuming max ~100 packets/sec, keep ~200 entries for 2 seconds
                            max_window_size = 200
                            if len(self.teleop_window_packet_losses) > max_window_size:
                                self.teleop_window_packet_losses.popleft()
                            if len(self.teleop_window_time_intervals) > max_window_size:
                                self.teleop_window_time_intervals.popleft()
                            if len(self.teleop_window_out_of_order) > max_window_size:
                                self.teleop_window_out_of_order.popleft()
                            if len(self.teleop_window_timestamps) > max_window_size:
                                self.teleop_window_timestamps.popleft()
                    except (ValueError, IndexError) as e:
                        # Failed to parse, skip statistics for this packet
                        print(f"[Teleop] Failed to parse sequence/timestamp from raw_data: {e}")
                    
                    # Parse and store pose data for plotting
                    self.parse_and_store_poses(raw_data, current_timestamp)
                    
                    self.process_raw_data(raw_data)

                elif event["id"] == "keyboard_event":
                    keyboard_event = event["value"][0].as_py()
                    self.send_output(f"kb_{keyboard_event}", [0])
                    # print(f"[Teleop] Trigger: kb_{keyboard_event}")

                if event["id"] == "stop":
                    self.stop()
                    break

    def parse_topic(self, topic: str):
        if self.signal_mode == 0:
            return topic
        else:
            return f"Fun_{topic}"

    def stop(self):
        print("[Teleop] Teleop node stopped.")
        self.generate_pose_plot()
        self.print_session_summary()
    
    def print_session_summary(self):
        """
        Print overall session statistics including total packet loss.
        """
        if self.teleop_first_sequence is None or self.teleop_last_sequence is None:
            print("[Teleop][Session Summary] No data received during this session.")
            return
        
        # Calculate total expected packets based on sequence numbers
        # Method 1: Simple range-based (assumes continuous sequence)
        total_expected_packets_range = self.teleop_last_sequence - self.teleop_first_sequence + 1
        total_received_packets = self.teleop_total_calls
        
        # Method 2: More accurate - count actual missing sequences in the range
        if self.teleop_received_sequences:
            min_seq = min(self.teleop_received_sequences)
            max_seq = max(self.teleop_received_sequences)
            expected_in_range = max_seq - min_seq + 1
            actual_received = len(self.teleop_received_sequences)
            actual_missing = expected_in_range - actual_received
        else:
            min_seq = self.teleop_first_sequence
            max_seq = self.teleop_last_sequence
            expected_in_range = total_expected_packets_range
            actual_missing = self.teleop_total_packet_loss
        
        # Use the more accurate method for loss rate calculation
        total_expected_packets = expected_in_range
        overall_packet_loss_rate = (actual_missing / total_expected_packets) if total_expected_packets > 0 else 0.0
        
        # Also show the incremental loss count (may differ from actual_missing due to out-of-order)
        incremental_loss = self.teleop_total_packet_loss
        
        # Calculate overall out-of-order rate
        overall_out_of_order_rate = (self.teleop_total_out_of_order / total_received_packets) if total_received_packets > 0 else 0.0
        
        # Calculate average frequency across all windows and max packet loss per window
        if self.teleop_stats_history:
            avg_frequency = mean([stats["call_frequency"] for stats in self.teleop_stats_history])
            avg_stability_score = mean([stats["stability_score"] for stats in self.teleop_stats_history])
            max_packet_loss_per_window = max([stats["packet_loss_window"] for stats in self.teleop_stats_history])
        else:
            avg_frequency = 0.0
            avg_stability_score = 0.0
            max_packet_loss_per_window = 0
        
        # Calculate session duration (if we have timestamps)
        session_duration_sec = 0.0
        if self.teleop_last_timestamp is not None and self.teleop_first_timestamp is not None:
            session_duration_sec = (self.teleop_last_timestamp - self.teleop_first_timestamp) / 1000.0
        
        print(
            "\n" + "=" * 60 + "\n"
            "[Teleop][Session Summary] Overall Connection Statistics:\n"
            f"  Session Duration: {session_duration_sec:.2f} seconds\n"
            f"  Sequence Range: {min_seq} -> {max_seq}\n"
            f"  Total Expected Packets (in range): {total_expected_packets}\n"
            f"  Total Received Packets: {total_received_packets}\n"
            f"  Unique Sequences Received: {len(self.teleop_received_sequences)}\n"
            f"  Actual Missing Packets (in range): {actual_missing}\n"
            f"  Incremental Loss Count: {incremental_loss}\n"
            f"  Overall Packet Loss Rate: {overall_packet_loss_rate:.4f} ({overall_packet_loss_rate * 100:.2f}%)\n"
            f"  Max Packet Loss per 2s Window: {max_packet_loss_per_window}\n"
            f"  Total Out-of-Order Packets: {self.teleop_total_out_of_order}\n"
            f"  Overall Out-of-Order Rate: {overall_out_of_order_rate:.4f} ({overall_out_of_order_rate * 100:.2f}%)\n"
            f"  Average Call Frequency: {avg_frequency:.2f} calls/sec\n"
            f"  Average Stability Score: {avg_stability_score:.3f}\n"
            f"  Statistics Windows Recorded: {len(self.teleop_stats_history)}\n"
            + "=" * 60
        )
        
        # Generate packet loss statistics plots
        self.generate_packet_loss_plots()
        
        # Generate pose plot
        self.generate_pose_plot()

    def generate_packet_loss_plots(self):
        """
        Generate comprehensive packet loss statistics plots including:
        - Line chart: Packet loss per 2s window over time
        - Line chart: Packet loss rate over time
        - Histogram: Distribution of packet loss counts
        - Line chart: Cumulative packet loss
        - Line chart: Call frequency over time
        """
        if len(self.teleop_stats_history) == 0:
            print("[Teleop][Stats] No statistics data to plot.")
            return
        
        try:
            # Extract data from statistics history
            timestamps = [stats["timestamp"] for stats in self.teleop_stats_history]
            packet_losses = [stats["packet_loss_window"] for stats in self.teleop_stats_history]
            packet_loss_rates = [stats["packet_loss_rate"] for stats in self.teleop_stats_history]
            call_frequencies = [stats["call_frequency"] for stats in self.teleop_stats_history]
            stability_scores = [stats["stability_score"] for stats in self.teleop_stats_history]
            
            # Convert timestamps to relative time (seconds from start)
            if timestamps:
                start_time = timestamps[0]
                relative_times = [(t - start_time) for t in timestamps]
            else:
                relative_times = []
            
            # Calculate cumulative packet loss
            cumulative_loss = []
            cumsum = 0
            for loss in packet_losses:
                cumsum += loss
                cumulative_loss.append(cumsum)
            
            # Create figure with multiple subplots
            fig = plt.figure(figsize=(16, 10))
            fig.suptitle('Teleop Packet Loss Statistics', fontsize=16, fontweight='bold')
            
            # 1. Packet Loss per Window (Line Chart)
            ax1 = plt.subplot(3, 2, 1)
            ax1.plot(relative_times, packet_losses, 'r-', linewidth=1.5, marker='o', markersize=3)
            ax1.set_xlabel('Time (seconds)', fontsize=10)
            ax1.set_ylabel('Packet Loss per 2s Window', fontsize=10)
            ax1.set_title('Packet Loss Over Time', fontsize=12, fontweight='bold')
            ax1.grid(True, alpha=0.3)
            if packet_losses:
                mean_loss = mean(packet_losses)
                ax1.axhline(y=mean_loss, color='b', linestyle='--', linewidth=1, label=f'Mean: {mean_loss:.1f}')
                ax1.legend()
            
            # 2. Packet Loss Rate (Line Chart)
            ax2 = plt.subplot(3, 2, 2)
            ax2.plot(relative_times, [r * 100 for r in packet_loss_rates], 'orange', linewidth=1.5, marker='s', markersize=3)
            ax2.set_xlabel('Time (seconds)', fontsize=10)
            ax2.set_ylabel('Packet Loss Rate (%)', fontsize=10)
            ax2.set_title('Packet Loss Rate Over Time', fontsize=12, fontweight='bold')
            ax2.grid(True, alpha=0.3)
            if packet_loss_rates:
                ax2.axhline(y=mean(packet_loss_rates) * 100, color='b', linestyle='--', linewidth=1, 
                           label=f'Mean: {mean(packet_loss_rates) * 100:.2f}%')
                ax2.legend()
            
            # 3. Packet Loss Distribution (Histogram)
            ax3 = plt.subplot(3, 2, 3)
            if packet_losses:
                # Create bins for histogram
                max_loss = max(packet_losses)
                bins = range(0, max_loss + 2) if max_loss < 50 else 30
                ax3.hist(packet_losses, bins=bins, color='skyblue', edgecolor='black', alpha=0.7)
                ax3.set_xlabel('Packet Loss per 2s Window', fontsize=10)
                ax3.set_ylabel('Frequency (Number of Windows)', fontsize=10)
                ax3.set_title('Distribution of Packet Loss', fontsize=12, fontweight='bold')
                ax3.grid(True, alpha=0.3, axis='y')
                # Add statistics text
                std_val = stdev(packet_losses) if len(packet_losses) > 1 else 0.0
                stats_text = f'Mean: {mean(packet_losses):.2f}\nStd: {std_val:.2f}'
                ax3.text(0.7, 0.95, stats_text, transform=ax3.transAxes, 
                        verticalalignment='top', bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.5))
            
            # 4. Cumulative Packet Loss (Line Chart)
            ax4 = plt.subplot(3, 2, 4)
            ax4.plot(relative_times, cumulative_loss, 'g-', linewidth=2)
            ax4.set_xlabel('Time (seconds)', fontsize=10)
            ax4.set_ylabel('Cumulative Packet Loss', fontsize=10)
            ax4.set_title('Cumulative Packet Loss', fontsize=12, fontweight='bold')
            ax4.grid(True, alpha=0.3)
            if cumulative_loss:
                ax4.text(0.05, 0.95, f'Total: {cumulative_loss[-1]}', transform=ax4.transAxes,
                        verticalalignment='top', bbox=dict(boxstyle='round', facecolor='lightgreen', alpha=0.5))
            
            # 5. Call Frequency Over Time (Line Chart)
            ax5 = plt.subplot(3, 2, 5)
            ax5.plot(relative_times, call_frequencies, 'purple', linewidth=1.5, marker='^', markersize=3)
            ax5.set_xlabel('Time (seconds)', fontsize=10)
            ax5.set_ylabel('Call Frequency (calls/sec)', fontsize=10)
            ax5.set_title('Call Frequency Over Time', fontsize=12, fontweight='bold')
            ax5.grid(True, alpha=0.3)
            if call_frequencies:
                ax5.axhline(y=mean(call_frequencies), color='b', linestyle='--', linewidth=1,
                           label=f'Mean: {mean(call_frequencies):.2f} calls/sec')
                ax5.legend()
            
            # 6. Stability Score Over Time (Line Chart)
            ax6 = plt.subplot(3, 2, 6)
            ax6.plot(relative_times, stability_scores, 'teal', linewidth=1.5, marker='d', markersize=3)
            ax6.set_xlabel('Time (seconds)', fontsize=10)
            ax6.set_ylabel('Stability Score', fontsize=10)
            ax6.set_title('Stability Score Over Time', fontsize=12, fontweight='bold')
            ax6.set_ylim([0, 1])
            ax6.grid(True, alpha=0.3)
            if stability_scores:
                ax6.axhline(y=mean(stability_scores), color='b', linestyle='--', linewidth=1,
                           label=f'Mean: {mean(stability_scores):.3f}')
                # Add quality zones
                ax6.axhspan(0.85, 1.0, alpha=0.1, color='green', label='Excellent')
                ax6.axhspan(0.70, 0.85, alpha=0.1, color='yellow', label='Good')
                ax6.axhspan(0.50, 0.70, alpha=0.1, color='orange', label='Fair')
                ax6.axhspan(0.0, 0.50, alpha=0.1, color='red', label='Poor')
                ax6.legend(loc='lower right', fontsize=8)
            
            plt.tight_layout()
            # Add timestamp to filename
            timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
            base_dir = Path(__file__).resolve().parent
            timestamped_path = base_dir / f"teleop_packet_loss_stats_{timestamp}.png"
            fig.savefig(timestamped_path, dpi=150, bbox_inches='tight')
            plt.close(fig)
            print(f"[Teleop][Stats] Packet loss statistics plot saved to: {timestamped_path}")
            print(f"[Teleop][Stats] Full path: {timestamped_path.resolve()}")
        except Exception as e:
            print(f"[Teleop][Stats] Failed to generate packet loss plots: {e}")
            print(f"[Teleop][Stats] Target path: {self.teleop_stats_plot_path}")
            import traceback
            traceback.print_exc()

    def read_data(self):
        if len(self.frame_queue) > 0:
            frame_data = self.frame_queue.popleft()
            # print(f"[Teleop] frame_data: {frame_data}")
            # self.last_frame_data = frame_data
            return frame_data
        else:
            return None

    def send_js_dpad(self, data, data_name):
        current_data = data.get(data_name, 0)
        side = data_name.split("_")[-1]
        if self.prev_key_state.get(data_name, "0") != current_data:
            if current_data == 1:  # RJS push left
                self.send_output(f"JS_{side}_push_left", [0])
                print(self.parse_topic(f"JS_{side}_push_left"))
            elif current_data == 2:  # RJS push up
                self.send_output(f"JS_{side}_push_up", [0])
                print(self.parse_topic(f"JS_{side}_push_up"))
            elif current_data == 3:  # RJS push right
                self.send_output(f"JS_{side}_push_right", [0])
                print(self.parse_topic(f"JS_{side}_push_right"))
            elif current_data == 4:  # RJS push down
                self.send_output(f"JS_{side}_push_down", [0])
                print(self.parse_topic(f"JS_{side}_push_down"))
        self.prev_key_state[data_name] = current_data

    def send_output(self, topic: str, data: list, metadata: dict = None):
        parsed_topic = self.parse_topic(topic)
        if self.output_list is not None:
            if parsed_topic in self.output_list or topic in self.output_list:
                if topic.startswith("kb_"):
                    self.node.send_output(topic, pa.array(data), metadata=metadata)
                    # print(f"[Teleop] Trigger: {topic}")
                else:
                    self.node.send_output(
                        parsed_topic, pa.array(data), metadata=metadata
                    )
        else:
            self.node.send_output(parsed_topic, pa.array(data), metadata=metadata)

    def log_teleop_raw_data_stats(self):
        """
        Compute stability statistics for teleop_raw_data over the recent window.
        Reports packet loss, time interval, and out-of-order statistics.
        """
        # Clean up expired data in the window based on current time
        # This ensures the window is updated even when no new packets arrive
        if len(self.teleop_window_timestamps) > 0:
            # Use the most recent timestamp as current time reference
            # If data stream has stopped, the window will gradually empty as old data expires
            current_reference_ms = self.teleop_window_timestamps[-1]
            window_start_ms = current_reference_ms - (self.teleop_stats_window_sec * 1000)
            
            # Clean expired data from the window
            while (
                len(self.teleop_window_timestamps) > 0
                and self.teleop_window_timestamps[0] < window_start_ms
            ):
                self.teleop_window_timestamps.popleft()
                if len(self.teleop_window_packet_losses) > 0:
                    self.teleop_window_packet_losses.popleft()
                if len(self.teleop_window_time_intervals) > 0:
                    self.teleop_window_time_intervals.popleft()
                if len(self.teleop_window_out_of_order) > 0:
                    self.teleop_window_out_of_order.popleft()
        
        # If window is empty after cleanup, skip logging
        if len(self.teleop_window_timestamps) == 0:
            return
        
        packet_losses = list(self.teleop_window_packet_losses)
        time_intervals = list(self.teleop_window_time_intervals)
        out_of_order_records = list(self.teleop_window_out_of_order)
        
        # Calculate total packet loss in window
        total_packet_loss = sum(packet_losses) if packet_losses else 0
        
        # Calculate packets received in window: actual number of packets in the window
        packets_received = len(packet_losses) if packet_losses else (1 if self.teleop_last_sequence is not None else 0)
        total_packets = packets_received + total_packet_loss
        packet_loss_rate = (total_packet_loss / total_packets) if total_packets > 0 else 0.0
        
        # Calculate frequency (packets per second) based on actual time window
        if len(self.teleop_window_timestamps) > 1:
            # Use actual time span of the window
            window_timestamps = list(self.teleop_window_timestamps)
            actual_window_sec = (window_timestamps[-1] - window_timestamps[0]) / 1000.0
            if actual_window_sec > 0:
                call_frequency = packets_received / actual_window_sec
            else:
                # Fallback to nominal window size if time span is too small
                call_frequency = packets_received / self.teleop_stats_window_sec if self.teleop_stats_window_sec > 0 else 0.0
        elif len(self.teleop_window_timestamps) == 1:
            # Only one packet, can't calculate frequency accurately
            call_frequency = 0.0
        else:
            # No data in window
            call_frequency = 0.0
        
        # Calculate out-of-order statistics
        out_of_order_count = sum(1 for is_oo, _ in out_of_order_records if is_oo)
        out_of_order_offsets = [offset for is_oo, offset in out_of_order_records if is_oo]
        out_of_order_rate = (out_of_order_count / len(out_of_order_records)) if out_of_order_records else 0.0
        max_out_of_order_offset = max(out_of_order_offsets) if out_of_order_offsets else 0
        avg_out_of_order_offset = mean(out_of_order_offsets) if out_of_order_offsets else 0.0

        # Calculate time interval statistics
        if len(time_intervals) == 0:
            # Store this window's statistics (even with insufficient data)
            window_stats = {
                "timestamp": time.time(),  # Unix timestamp for plotting
                "total_calls": self.teleop_total_calls,
                "call_frequency": call_frequency,
                "packet_loss_window": total_packet_loss,
                "packet_loss_rate": packet_loss_rate,
                "out_of_order_count": out_of_order_count,
                "out_of_order_rate": out_of_order_rate,
                "max_out_of_order_offset": max_out_of_order_offset,
                "avg_out_of_order_offset": avg_out_of_order_offset,
                "avg_interval_ms": 0.0,
                "std_interval_ms": 0.0,
                "stability_score": 0.0,
                "coefficient_of_variation": 0.0,
            }
            self.teleop_stats_history.append(window_stats)
            
            print(
                "[Teleop][Stats] teleop_raw_data Statistics:\n"
                f"  Total Calls: {self.teleop_total_calls}\n"
                f"  Call Frequency: {call_frequency:.2f} calls/sec\n"
                f"  Total Packet Loss (window): {total_packet_loss}\n"
                f"  Packet Loss Rate: {packet_loss_rate:.4f}\n"
                f"  Out-of-Order Count (window): {out_of_order_count}\n"
                f"  Out-of-Order Rate: {out_of_order_rate:.4f}\n"
                f"  Max Out-of-Order Offset: {max_out_of_order_offset}\n"
                f"  Avg Out-of-Order Offset: {avg_out_of_order_offset:.2f}\n"
                f"  Average Time Interval: 0.00 ms\n"
                f"  Time Interval Std Dev: 0.00 ms\n"
                f"  Stability Score: 0.000 (Insufficient data)\n"
                f"  Coefficient of Variation: 0.000"
            )
            return
        
        # Time interval statistics
        avg_interval_ms = mean(time_intervals)
        if len(time_intervals) > 1:
            std_interval_ms = stdev(time_intervals)
        else:
            std_interval_ms = 0.0
        
        # Calculate coefficient of variation for time intervals
        if avg_interval_ms > 0:
            coefficient_of_variation = std_interval_ms / avg_interval_ms
        else:
            coefficient_of_variation = 0.0
        
        # Map CV to stability score [0, 1], smaller CV => higher score
        stability_score = max(0.0, 1.0 - min(coefficient_of_variation, 1.0))
        
        if coefficient_of_variation < 0.05:
            stability_description = "Excellent"
        elif coefficient_of_variation < 0.15:
            stability_description = "Good"
        elif coefficient_of_variation < 0.30:
            stability_description = "Fair"
        else:
            stability_description = "Poor"
        
        # Store this window's statistics
        window_stats = {
            "timestamp": time.time(),  # Unix timestamp for plotting
            "total_calls": self.teleop_total_calls,
            "call_frequency": call_frequency,
            "packet_loss_window": total_packet_loss,
            "packet_loss_rate": packet_loss_rate,
            "out_of_order_count": out_of_order_count,
            "out_of_order_rate": out_of_order_rate,
            "max_out_of_order_offset": max_out_of_order_offset,
            "avg_out_of_order_offset": avg_out_of_order_offset,
            "avg_interval_ms": avg_interval_ms,
            "std_interval_ms": std_interval_ms,
            "stability_score": stability_score,
            "coefficient_of_variation": coefficient_of_variation,
        }
        self.teleop_stats_history.append(window_stats)
        
        print(
            "[Teleop][Stats] teleop_raw_data Statistics:\n"
            f"  Total Calls: {self.teleop_total_calls}\n"
            f"  Call Frequency: {call_frequency:.2f} calls/sec\n"
            f"  Total Packet Loss (window): {total_packet_loss}\n"
            f"  Packet Loss Rate: {packet_loss_rate:.4f}\n"
            f"  Out-of-Order Count (window): {out_of_order_count}\n"
            f"  Out-of-Order Rate: {out_of_order_rate:.4f}\n"
            f"  Max Out-of-Order Offset: {max_out_of_order_offset}\n"
            f"  Avg Out-of-Order Offset: {avg_out_of_order_offset:.2f}\n"
            f"  Average Time Interval: {avg_interval_ms:.2f} ms\n"
            f"  Time Interval Std Dev: {std_interval_ms:.2f} ms\n"
            f"  Stability Score: {stability_score:.3f} ({stability_description})\n"
            f"  Coefficient of Variation: {coefficient_of_variation:.3f}"
        )

    def parse_and_store_poses(self, raw_data: str, timestamp: int | None = None):
        """
        Parse three poses from raw_data and store x, y, z coordinates.
        Format: VRDATA|sequence|pose1;pose2;pose3|...|END
        Each pose is 7 values: x,y,z,qx,qy,qz,qw
        """
        try:
            parts = raw_data.split("|")
            if len(parts) < 3 or not raw_data.startswith("VRDATA"):
                return
            
            # The poses are in parts[2] (after VRDATA|sequence|)
            pose_data_str = parts[2]
            
            # Split by semicolon to get individual poses
            pose_strings = pose_data_str.split(";")
            
            # We need the first 3 poses (there might be more data after)
            poses = []
            for pose_str in pose_strings[:3]:
                if pose_str.strip():
                    # Split by comma to get individual values
                    values = pose_str.split(",")
                    if len(values) >= 3:
                        try:
                            x = float(values[0])
                            y = float(values[1])
                            z = float(values[2])
                            poses.append((x, y, z))
                        except ValueError:
                            continue
            
            # Store the poses if we got 3 valid ones
            if len(poses) >= 3:
                self.pose_0_x.append(poses[0][0])
                self.pose_0_y.append(poses[0][1])
                self.pose_0_z.append(poses[0][2])
                
                self.pose_1_x.append(poses[1][0])
                self.pose_1_y.append(poses[1][1])
                self.pose_1_z.append(poses[1][2])
                
                self.pose_2_x.append(poses[2][0])
                self.pose_2_y.append(poses[2][1])
                self.pose_2_z.append(poses[2][2])
                
                # Output pose coordinates for rerun visualization
                self.send_output("pose_0_x", [poses[0][0]])
                self.send_output("pose_0_y", [poses[0][1]])
                self.send_output("pose_0_z", [poses[0][2]])
                self.send_output("pose_1_x", [poses[1][0]])
                self.send_output("pose_1_y", [poses[1][1]])
                self.send_output("pose_1_z", [poses[1][2]])
                
                # Store timestamp (relative to first timestamp if available)
                if timestamp is not None:
                    if not self.pose_timestamps:
                        self.pose_first_timestamp = timestamp
                    self.pose_timestamps.append(timestamp)
                else:
                    # Use index as fallback if no timestamp
                    self.pose_timestamps.append(len(self.pose_timestamps))
        except Exception as e:
            # Silently fail - don't spam errors for every packet
            pass

    def generate_pose_plot(self):
        """
        Generate a plot showing x, y, z coordinates for each of the first two poses over time.
        """
        if len(self.pose_0_x) == 0:
            print("[Teleop][Pose Plot] No pose data collected to plot.")
            return
        
        try:
            # Calculate relative time (seconds from start)
            if self.pose_first_timestamp is not None and len(self.pose_timestamps) > 0:
                relative_times = [(ts - self.pose_first_timestamp) / 1000.0 for ts in self.pose_timestamps]
            else:
                # Use sample index as time if no timestamps
                relative_times = list(range(len(self.pose_0_x)))
            
            # Create figure with 6x1 subplots (2 poses, 3 coordinates each, all in one column)
            fig = plt.figure(figsize=(20, 14))
            fig.suptitle('Teleop Pose Coordinates Over Time', fontsize=16, fontweight='bold')
            
            # Pose 0: x, y, z
            ax1 = plt.subplot(6, 1, 1)
            ax1.plot(relative_times, self.pose_0_x, 'r-', linewidth=1.5, label='X')
            ax1.set_xlabel('Time (seconds)', fontsize=10)
            ax1.set_ylabel('Position', fontsize=10)
            ax1.set_title('Pose 0 - X Coordinate', fontsize=12, fontweight='bold')
            ax1.grid(True, alpha=0.3)
            ax1.legend()
            
            ax2 = plt.subplot(6, 1, 2)
            ax2.plot(relative_times, self.pose_0_y, 'g-', linewidth=1.5, label='Y')
            ax2.set_xlabel('Time (seconds)', fontsize=10)
            ax2.set_ylabel('Position', fontsize=10)
            ax2.set_title('Pose 0 - Y Coordinate', fontsize=12, fontweight='bold')
            ax2.grid(True, alpha=0.3)
            ax2.legend()
            
            ax3 = plt.subplot(6, 1, 3)
            ax3.plot(relative_times, self.pose_0_z, 'b-', linewidth=1.5, label='Z')
            ax3.set_xlabel('Time (seconds)', fontsize=10)
            ax3.set_ylabel('Position', fontsize=10)
            ax3.set_title('Pose 0 - Z Coordinate', fontsize=12, fontweight='bold')
            ax3.grid(True, alpha=0.3)
            ax3.legend()
            
            # Pose 1: x, y, z
            ax4 = plt.subplot(6, 1, 4)
            ax4.plot(relative_times, self.pose_1_x, 'r-', linewidth=1.5, label='X')
            ax4.set_xlabel('Time (seconds)', fontsize=10)
            ax4.set_ylabel('Position', fontsize=10)
            ax4.set_title('Pose 1 - X Coordinate', fontsize=12, fontweight='bold')
            ax4.grid(True, alpha=0.3)
            ax4.legend()
            
            ax5 = plt.subplot(6, 1, 5)
            ax5.plot(relative_times, self.pose_1_y, 'g-', linewidth=1.5, label='Y')
            ax5.set_xlabel('Time (seconds)', fontsize=10)
            ax5.set_ylabel('Position', fontsize=10)
            ax5.set_title('Pose 1 - Y Coordinate', fontsize=12, fontweight='bold')
            ax5.grid(True, alpha=0.3)
            ax5.legend()
            
            ax6 = plt.subplot(6, 1, 6)
            ax6.plot(relative_times, self.pose_1_z, 'b-', linewidth=1.5, label='Z')
            ax6.set_xlabel('Time (seconds)', fontsize=10)
            ax6.set_ylabel('Position', fontsize=10)
            ax6.set_title('Pose 1 - Z Coordinate', fontsize=12, fontweight='bold')
            ax6.grid(True, alpha=0.3)
            ax6.legend()
            
            plt.tight_layout()
            # Add timestamp to filename
            timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
            base_dir = Path(__file__).resolve().parent
            timestamped_path = base_dir / f"teleop_pose_plot_{timestamp}.png"
            fig.savefig(timestamped_path, dpi=150, bbox_inches='tight')
            plt.close(fig)
            print(f"[Teleop][Pose Plot] Pose plot saved to: {timestamped_path}")
            print(f"[Teleop][Pose Plot] Full path: {timestamped_path.resolve()}")
        except Exception as e:
            print(f"[Teleop][Pose Plot] Failed to generate pose plot: {e}")
            print(f"[Teleop][Pose Plot] Target path: {self.teleop_pose_plot_path}")
            import traceback
            traceback.print_exc()

    def process_raw_data(self, raw_data: str):
        frame = TeleopFrame.from_vr_data(raw_data, GRIPPER_MODE, self.previous_status)
        if frame is not None:
            self.frame_queue.append(frame.data.copy())
        # else:
        #     print(f"[Teleop] Parsed string error, return None frame.")

    def parse_output_list(self):
        try:
            for node in self.node.dataflow_descriptor().get("nodes", []):
                if node.get("id") == "teleop":
                    self.output_list = node.get("custom", {}).get("outputs")
                    return
        except Exception as e:
            print(f"[Teleop] Error parsing output list: {e}")

        print(
            f"[Teleop] Please set the teleop node id to 'teleop' to avoid unexpected warnings"
        )


if __name__ == "__main__":
    node = TeleopAllInOneNode()
    node.run()
    node.print_session_summary()
