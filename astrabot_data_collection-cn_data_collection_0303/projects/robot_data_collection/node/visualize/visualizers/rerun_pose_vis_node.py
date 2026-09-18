#!/usr/bin/env python3
"""A live plot of pose coordinates using a scrolling fixed window size."""

import pyarrow as pa
import rerun as rr
import rerun.blueprint as rrb
import os
from dora import Node

# Define the 6 pose coordinate names
POSE_NAMES = [
    "pose_0_x",
    "pose_0_y", 
    "pose_0_z",
    "pose_1_x",
    "pose_1_y",
    "pose_1_z"
]

def setup_time_series_views(window_size: int):
    """
    Set up time series views with fixed window size for each pose coordinate plot.
    Reference: https://rerun.io/docs/howto/visualization/fixed-window-plot
    Based on: https://github.com/rerun-io/rerun/tree/latest/examples/python/live_scrolling_plot
    
    Uses a Grid layout to organize all 6 plots, each with its own fixed window
    that shows only the last window_size frames.
    """
    # Build list of plot paths
    plot_paths = []
    for pose_name in POSE_NAMES:
        parts = pose_name.split("_")
        pose_num = f"{parts[0]}_{parts[1]}"  # "pose_0" or "pose_1"
        coord = parts[2]  # "x", "y", or "z"
        plot_path = f"{pose_num}_{coord}"
        full_path = f"pose_coordinates/{plot_path}"
        plot_paths.append(full_path)
    
    # Create time range with window_size frames
    # For sequence-based timelines (using set_time_sequence), use 'seq' parameter
    # Use a Grid to organize all plots, matching the example pattern
    # Set fixed Y-axis range from -1 to 1
    rr.send_blueprint(
        rrb.Grid(
            contents=[
                rrb.TimeSeriesView(
                    origin=plot_path,
                    time_ranges=[
                        rrb.VisibleTimeRange(
                            "frame_idx",
                            start=rrb.TimeRangeBoundary.cursor_relative(seq=-window_size),
                            end=rrb.TimeRangeBoundary.cursor_relative(),
                        ),
                    ],
                    plot_legend=rrb.PlotLegend(visible=False),
                    # value_range=rrb.ValueRange(min=-1.0, max=1.0),
                )
                for plot_path in plot_paths
            ],
        ),
    )

def main():
    # Get configuration from environment variables
    dashboard_name = os.getenv("DASHBOARD_NAME", "dora_vis")
    recording_id = os.getenv("RECORDING_ID", "dora_vis_id")
    window_size = int(os.getenv("WINDOW_SIZE", "100"))
    
    # Initialize Rerun
    rr.init(dashboard_name, recording_id=recording_id, spawn=True)
    
    # Set up time series views with fixed window
    # This must be done after init but before logging data
    print(f"[RerunPoseVis] Setting up {len(POSE_NAMES)} time series views with window size {window_size}")
    setup_time_series_views(window_size)
    print("[RerunPoseVis] Time series views configured. Starting data logging...")
    
    # Initialize Dora node
    node = Node()
    
    # State tracking
    frame_idx = 0
    current_frame_data = {}
    received_poses = set()
    
    # Main loop
    for event in node:
        if event["type"] == "INPUT":
            if event["id"] in POSE_NAMES:
                data = event["value"]
                # Store the pose value for current frame
                current_frame_data[event["id"]] = data
                received_poses.add(event["id"])
                
                # When all 6 poses are received, log them
                if len(received_poses) == 6:
                    # Set time sequence for current frame
                    rr.set_time_sequence("frame_idx", frame_idx)
                    
                    # Log each coordinate to a separate plot
                    for pose_name in POSE_NAMES:
                        if pose_name in current_frame_data:
                            try:
                                data = current_frame_data[pose_name]
                                if len(data) > 0:
                                    value = data[0].as_py()
                                    # Parse pose_name to extract pose number and coordinate
                                    parts = pose_name.split("_")
                                    pose_num = f"{parts[0]}_{parts[1]}"  # "pose_0" or "pose_1"
                                    coord = parts[2]  # "x", "y", or "z"
                                    plot_path = f"{pose_num}_{coord}"
                                    
                                    # Log scalar value
                                    # Using Scalars (plural) to match the example pattern
                                    rr.log(f"pose_coordinates/{plot_path}", rr.Scalars(value))
                            except Exception as e:
                                print(f"[RerunPoseVis] Error logging {pose_name}: {e}")
                    
                    # Reset for next frame
                    current_frame_data = {}
                    received_poses = set()
                    frame_idx += 1
                    
            elif event["id"] == "stop":
                # Log any remaining poses before stopping
                if len(current_frame_data) > 0:
                    rr.set_time_sequence("frame_idx", frame_idx)
                    for pose_name in POSE_NAMES:
                        if pose_name in current_frame_data:
                            try:
                                data = current_frame_data[pose_name]
                                if len(data) > 0:
                                    value = data[0].as_py()
                                    parts = pose_name.split("_")
                                    pose_num = f"{parts[0]}_{parts[1]}"
                                    coord = parts[2]
                                    plot_path = f"{pose_num}_{coord}"
                                    rr.log(f"pose_coordinates/{plot_path}", rr.Scalars(value))
                            except Exception as e:
                                print(f"[RerunPoseVis] Error logging {pose_name}: {e}")
                
                print("[RerunPoseVis] Exit rerun pose visualization node.")
                rr.shutdown()
                break

if __name__ == "__main__":
    main()
