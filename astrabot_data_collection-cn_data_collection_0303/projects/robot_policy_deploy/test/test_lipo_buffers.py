#!/usr/bin/env python3
"""
Test script for LiPo buffer classes with visualization
"""

import numpy as np
import time
import matplotlib.pyplot as plt
import matplotlib as mpl
from robot_policy_deploy.common.action.action_stamped_buffer import (
    SingleActionLiPoBuffer,
    DualActionLiPoBuffer,
)
from robot_policy_deploy.common.action.lipo import ActionLiPo

# Set up matplotlib for better plots
mpl.rcParams.update(
    {
        "font.family": "serif",
        "font.serif": ["Times New Roman"],
        "font.size": 12,
        "axes.labelsize": 14,
        "axes.titlesize": 14,
        "legend.fontsize": 12,
        "xtick.labelsize": 12,
        "ytick.labelsize": 12,
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
    }
)


def test_single_action_lipo_buffer():
    """Test SingleActionLiPoBuffer"""
    print("=== Testing SingleActionLiPoBuffer ===")

    # Initialize buffer
    buffer = SingleActionLiPoBuffer(
        sample_fps=15.0,
        control_fps=200.0,
        replan_threshold=10,
        action_exec_offset=0,
        interpolate_safe_redundancy=5,
        chunk_size=50,
        blending_horizon=10,
        action_dim=7,
        len_time_delay=3,
        dt=0.0333,
        epsilon_blending=0.02,
        epsilon_path=0.003,
        solver="CLARABEL",
    )

    # Generate test actions
    action_length = 20
    action_dim = 7

    # Create smooth test actions
    t = np.linspace(0, 2 * np.pi, action_length)
    actions = np.zeros((action_length, action_dim))
    for i in range(action_dim):
        actions[:, i] = np.sin(t + i * 0.5) * 0.5 + np.random.normal(
            0, 0.01, action_length
        )

    print(f"Generated test actions shape: {actions.shape}")
    print(f"Action range: [{actions.min():.3f}, {actions.max():.3f}]")

    # Test update_action
    print("\nTesting update_action...")
    buffer.update_action(actions)

    # Wait for processing
    time.sleep(0.1)

    # Test pop
    print("Testing pop...")
    popped_actions = []
    while True:
        action = buffer.pop()
        if action is None:
            break
        popped_actions.append(action)

    if popped_actions:
        popped_actions = np.array(popped_actions)
        print(f"Popped {len(popped_actions)} actions, shape: {popped_actions.shape}")
        print(
            f"Popped action range: [{popped_actions.min():.3f}, {popped_actions.max():.3f}]"
        )
    else:
        print("No actions popped")

    # Test replanning_needed
    print(f"Replanning needed: {buffer.replanning_needed}")

    # Test LiPo logs
    print("\nLiPo optimization statistics:")
    buffer.print_lipo_times()

    # Test reset
    print("\nTesting reset...")
    buffer.reset()
    print(f"After reset - Replanning needed: {buffer.replanning_needed}")

    print("SingleActionLiPoBuffer test completed!\n")


def test_dual_action_lipo_buffer():
    """Test DualActionLiPoBuffer"""
    print("=== Testing DualActionLiPoBuffer ===")

    # Initialize buffer
    buffer = DualActionLiPoBuffer(
        sample_fps=15.0,
        control_fps=200.0,
        replan_threshold=10,
        action_exec_offset=0,
        interpolate_safe_redundancy=5,
        chunk_size=50,
        blending_horizon=10,
        action_dim=7,  # Per arm
        len_time_delay=3,
        dt=0.0333,
        epsilon_blending=0.02,
        epsilon_path=0.003,
        solver="CLARABEL",
    )

    # Generate test actions for dual arms
    action_length = 20
    action_dim_total = 14  # 7 for left arm + 7 for right arm

    # Create smooth test actions
    t = np.linspace(0, 2 * np.pi, action_length)
    actions = np.zeros((action_length, action_dim_total))
    for i in range(action_dim_total):
        actions[:, i] = np.sin(t + i * 0.5) * 0.5 + np.random.normal(
            0, 0.01, action_length
        )

    print(f"Generated test actions shape: {actions.shape}")
    print(f"Action range: [{actions.min():.3f}, {actions.max():.3f}]")

    # Test update_action
    print("\nTesting update_action...")
    buffer.update_action(actions)

    # Wait for processing
    time.sleep(0.1)

    # Test pop
    print("Testing pop...")
    popped_actions = []
    while True:
        action = buffer.pop()
        if action is None:
            break
        popped_actions.append(action)

    if popped_actions:
        popped_actions = np.array(popped_actions)
        print(f"Popped {len(popped_actions)} actions, shape: {popped_actions.shape}")
        print(
            f"Popped action range: [{popped_actions.min():.3f}, {popped_actions.max():.3f}]"
        )
    else:
        print("No actions popped")

    # Test replanning_needed
    print(f"Replanning needed: {buffer.replanning_needed}")

    # Test LiPo logs
    print("\nLiPo optimization statistics:")
    buffer.print_lipo_times()

    # Test reset
    print("\nTesting reset...")
    buffer.reset()
    print(f"After reset - Replanning needed: {buffer.replanning_needed}")

    print("DualActionLiPoBuffer test completed!\n")


def test_continuous_updates():
    """Test continuous updates to simulate real usage"""
    print("=== Testing Continuous Updates ===")

    buffer = SingleActionLiPoBuffer(
        sample_fps=15.0,
        control_fps=200.0,
        replan_threshold=5,
        chunk_size=30,
        blending_horizon=8,
        action_dim=7,
        len_time_delay=2,
        dt=0.0333,
        epsilon_blending=0.02,
        epsilon_path=0.003,
        solver="CLARABEL",
    )

    # Simulate continuous action updates
    for i in range(5):
        print(f"\n--- Update {i + 1} ---")

        # Generate new actions
        action_length = 15
        action_dim = 7
        t = np.linspace(0, 2 * np.pi, action_length)
        actions = np.zeros((action_length, action_dim))
        for j in range(action_dim):
            actions[:, j] = np.sin(t + j * 0.5 + i * 0.3) * 0.5 + np.random.normal(
                0, 0.01, action_length
            )

        print(f"Generated actions shape: {actions.shape}")

        # Update buffer
        buffer.update_action(actions)

        # Wait for processing
        time.sleep(0.05)

        # Pop some actions
        popped_count = 0
        while popped_count < 10:
            action = buffer.pop()
            if action is None:
                break
            popped_count += 1

        print(f"Popped {popped_count} actions")
        print(f"Replanning needed: {buffer.replanning_needed}")

    # Final statistics
    print("\nFinal LiPo statistics:")
    buffer.print_lipo_times()

    print("Continuous updates test completed!")


def test_lipo_visualization():
    """Test LiPo with visualization similar to original LiPo code"""
    print("=== Testing LiPo Visualization ===")

    # Generate action chunks similar to original LiPo demo
    chunk_size = 50
    num_chunks = 10
    action_dim = 7

    # Create action chunks with some variation
    action_chunks = []
    for k in range(num_chunks):
        t = np.linspace(0, 2 * np.pi, chunk_size)
        chunk = np.zeros((chunk_size, action_dim))
        for i in range(action_dim):
            # Add some variation between chunks
            chunk[:, i] = np.sin(t + i * 0.5 + k * 0.2) * 0.5 + np.random.normal(
                0, 0.02, chunk_size
            )
        action_chunks.append(chunk)

    # Initialize LiPo
    chunk = 50
    blend = 10
    time_delay = 3
    lipo = ActionLiPo(
        chunk_size=chunk, blending_horizon=blend, len_time_delay=time_delay
    )

    # Create visualization similar to original
    # fig = plt.figure(figsize=(12, 6))
    cmap = plt.get_cmap("tab10")
    dt = 0.0333
    prev_chunk = None
    epsilon_blend = lipo.epsilon_blending
    epsilon_path = lipo.epsilon_path
    joint_index = 0
    start_index = 0
    bias_time = 0
    solved_stack = []
    t_stack = []

    # Main loop
    for k in range(start_index, len(action_chunks)):
        c_idx = k - start_index
        start_time = k * (chunk - blend) * dt - bias_time
        delay_time = time_delay * dt
        blending_time = blend * dt

        # end_time = start_time + (chunk - blend) * dt - bias_time
        action_chunk = action_chunks[k]
        x = np.arange(len(action_chunk)) * dt + start_time
        plt.plot(
            x,
            action_chunk[:, joint_index],
            label=f"Chunk {k + 1}",
            linestyle=":",
            linewidth=2,
            color=cmap(c_idx),
        )

        solved, blended = lipo.solve(
            action_chunk,
            prev_chunk,
            len_past_actions=blend if prev_chunk is not None else 0,
        )
        if solved is not None:
            solved_stack.append(solved[: chunk - blend, :])
            t_stack.append(np.arange(len(solved[: chunk - blend, :])) * dt + start_time)

            plt.plot(
                x,
                blended[:, joint_index],
                label=f"Blended {k + 1}",
                linestyle="--",
                linewidth=2,
                color=cmap(c_idx),
            )
            plt.plot(
                x,
                solved[:, joint_index],
                label=f"Solved {k + 1}",
                linestyle="-",
                linewidth=4,
                color=cmap(c_idx),
                alpha=0.8,
            )

            epsilons = np.concatenate(
                [
                    np.full(time_delay + 1, 0),
                    np.full(blend - time_delay - 1, epsilon_blend),
                    np.full(len(blended) - blend, epsilon_path),
                ]
            )

            time_vals = np.arange(len(blended)) * dt + start_time
            y_vals = blended[:, joint_index]

            plt.fill_between(
                time_vals,
                y_vals - epsilons,
                y_vals + epsilons,
                color=cmap(c_idx),
                alpha=0.3,
            )

            plt.axvspan(start_time, start_time + delay_time, color="gray", alpha=0.2)
            plt.axvspan(
                start_time + delay_time,
                start_time + blending_time,
                color="yellow",
                alpha=0.2,
            )

            plt.axvline(x=start_time, color="gray", linestyle="--", linewidth=0.5)
            prev_chunk = solved.copy()

    if solved_stack:
        solved_stack = np.concatenate(solved_stack, axis=0)
        t_stack = np.concatenate(t_stack, axis=0)
        plt.plot(
            t_stack,
            solved_stack[:, joint_index],
            label="Optimized Action",
            linestyle="-",
            linewidth=2,
            color="red",
            alpha=0.9,
        )

    plt.xlim(0, 7)
    plt.xlabel("Time (s)")
    plt.ylabel("Action - Joint Angle (rad)")
    plt.title("LiPo Optimization Visualization")

    # Create custom legend
    from matplotlib.lines import Line2D

    legend_elements = [
        Line2D(
            [0], [0], color="gray", linestyle=":", linewidth=2, label="Raw Action Chunk"
        ),
        Line2D(
            [0],
            [0],
            color="gray",
            linestyle="--",
            linewidth=2,
            label="Linearly Blended Action",
        ),
        Line2D(
            [0], [0], color="gray", linestyle="-", linewidth=4, label="Optimized Action"
        ),
        Line2D(
            [0],
            [0],
            color="red",
            linestyle="-",
            linewidth=2,
            label="Final Optimized Trajectory",
        ),
    ]
    plt.legend(handles=legend_elements, loc="upper left")

    plt.tight_layout()
    plt.savefig("lipo_optimization_visualization.png", dpi=300, bbox_inches="tight")
    print("LiPo visualization saved to: lipo_optimization_visualization.png")
    plt.show()

    lipo.print_solved_times()
    print("LiPo visualization test completed!")


def test_blending_effect():
    """Test the blending effect of LiPo optimization"""
    print("=== Testing Blending Effect ===")

    buffer = SingleActionLiPoBuffer(
        sample_fps=15.0,
        control_fps=200.0,
        replan_threshold=5,
        chunk_size=40,
        blending_horizon=10,
        action_dim=7,
        len_time_delay=2,
        dt=0.0333,
        epsilon_blending=0.02,
        epsilon_path=0.003,
        solver="CLARABEL",
    )

    # Generate different action patterns to test blending
    action_length = 25
    action_dim = 7

    for i in range(3):
        print(f"\n--- Blending Test {i + 1} ---")

        # Create different action patterns
        if i == 0:
            # Sine wave pattern
            t = np.linspace(0, 2 * np.pi, action_length)
            actions = np.zeros((action_length, action_dim))
            for j in range(action_dim):
                actions[:, j] = np.sin(t + j * 0.5) * 0.5
        elif i == 1:
            # Linear pattern
            actions = np.zeros((action_length, action_dim))
            for j in range(action_dim):
                actions[:, j] = np.linspace(0, 1, action_length) + j * 0.1
        else:
            # Random pattern
            actions = np.random.normal(0, 0.3, (action_length, action_dim))

        print(f"Generated actions shape: {actions.shape}")
        print(f"Action range: [{actions.min():.3f}, {actions.max():.3f}]")

        # Update buffer
        buffer.update_action(actions)

        # Wait for processing
        time.sleep(0.05)

        # Pop some actions
        popped_count = 0
        while popped_count < 15:
            action = buffer.pop()
            if action is None:
                break
            popped_count += 1

        print(f"Popped {popped_count} actions")
        print(f"Replanning needed: {buffer.replanning_needed}")

    # Final statistics
    print("\nFinal LiPo statistics:")
    buffer.print_lipo_times()

    print("Blending effect test completed!")


if __name__ == "__main__":
    print("Starting LiPo Buffer Tests...\n")

    try:
        test_single_action_lipo_buffer()
        test_dual_action_lipo_buffer()
        test_continuous_updates()
        test_lipo_visualization()  # Only this test has visualization
        test_blending_effect()

        print("\nAll tests completed successfully!")
        print("Visualization file saved:")
        print("- lipo_optimization_visualization.png")

    except Exception as e:
        print(f"Test failed with error: {e}")
        import traceback

        traceback.print_exc()
