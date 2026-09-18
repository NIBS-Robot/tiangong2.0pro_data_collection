"""
计算 parquet 数据集中每一帧 action_right 之间的距离及平均距离。

action_right 为 shape=(10,) 的 float32 数组:
    [0:3]   — 平移 (x, y, z) 单位: 米
    [3:9]   — rotation_6d 表示 (6 维)
    [9]     — 夹爪位置 范围: 0.0–1.0

用法:
    python compute_action_distance.py /path/to/episode_000000.parquet
    python compute_action_distance.py /path/to/episode_000000.parquet --column action_left
    python compute_action_distance.py /path/to/episode_000000.parquet --distance-type all
    python compute_action_distance.py /path/to/episode_000000.parquet --distance-type rotation --no-details
"""

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd


def compute_distances(action_array: np.ndarray) -> dict:
    """
    计算连续帧之间 action 的逐帧距离。

    Args:
        action_array: shape (N, D) 的 action 数组，N 为帧数，D 为 action 维度。

    Returns:
        包含各维度距离信息的字典。
    """
    n_frames = action_array.shape[0]
    dim = action_array.shape[1]

    if n_frames < 2:
        print("警告: 数据少于 2 帧，无法计算帧间距离。")
        return {
            "total_distance": np.array([]),
            "translation_distance": np.array([]),
            "rotation_distance": np.array([]),
            "gripper_distance": np.array([]),
            "n_frames": n_frames,
        }

    # 连续帧差值: shape (N-1, D)
    diffs = np.diff(action_array, axis=0)

    # 整体欧氏距离 (所有维度)
    total_distance = np.linalg.norm(diffs, axis=1)  # shape (N-1,)

    result = {
        "total_distance": total_distance,
        "n_frames": n_frames,
    }

    # 如果维度 >= 10 (标准 action_right/action_left)，拆分计算
    if dim >= 10:
        # 平移距离 (前 3 维)
        trans_diffs = diffs[:, :3]
        translation_distance = np.linalg.norm(trans_diffs, axis=1)
        result["translation_distance"] = translation_distance

        # 旋转距离 (6 维 rotation_6d)
        rot_diffs = diffs[:, 3:9]
        rotation_distance = np.linalg.norm(rot_diffs, axis=1)
        result["rotation_distance"] = rotation_distance

        # 夹爪距离 (最后 1 维)
        grip_diffs = diffs[:, 9:10]
        gripper_distance = np.abs(grip_diffs).flatten()
        result["gripper_distance"] = gripper_distance
    else:
        result["translation_distance"] = np.array([])
        result["rotation_distance"] = np.array([])
        result["gripper_distance"] = np.array([])

    return result


def print_results(results: dict, column_name: str, distance_type: str = "translation", show_details: bool = True):
    """格式化打印距离统计结果。

    Args:
        results: compute_distances 返回的结果字典。
        column_name: action 列名。
        distance_type: 要显示的距离类型 — "translation", "rotation", "gripper", "total", "all"。
        show_details: 是否打印逐帧明细。
    """
    total_dist = results["total_distance"]
    trans_dist = results["translation_distance"]
    rot_dist = results["rotation_distance"]
    grip_dist = results["gripper_distance"]
    n_frames = results["n_frames"]

    # 距离类型 → (标签, 数据, 单位)
    type_map = {
        "total": ("整体欧氏距离", total_dist, "(10 维混合)"),
        "translation": ("平移距离", trans_dist, "(米)"),
        "rotation": ("旋转距离", rot_dist, "(rotation_6d)"),
        "gripper": ("夹爪距离", grip_dist, "(绝对值差)"),
    }

    # 确定要显示哪些类型
    if distance_type == "all":
        show_types = ["total", "translation", "rotation", "gripper"]
    else:
        show_types = [distance_type]

    print(f"\n{'='*60}")
    print(f"  Action 距离统计 — 列: {column_name}")
    print(f"  总帧数: {n_frames}")
    print(f"  帧间跳数: {len(total_dist)}")
    print(f"{'='*60}")

    if len(total_dist) == 0:
        return

    for dtype in show_types:
        label, data, unit = type_map[dtype]
        if len(data) == 0:
            print(f"\n  [{label}] — 无数据")
            continue
        print(f"\n  [{label}] {unit}")
        print(f"    均值:    {np.mean(data):.6f}")
        print(f"    标准差:  {np.std(data):.6f}")
        print(f"    最小值:  {np.min(data):.6f}")
        print(f"    最大值:  {np.max(data):.6f}")
        print(f"    中位数:  {np.median(data):.6f}")

    # 打印逐帧距离表（可选）
    if show_details:
        # 选择明细表中要显示的列
        detail_types = show_types if distance_type == "all" else [distance_type]
        # 平移默认也显示（最常用），除非用户指定了其他单一类型
        if distance_type == "translation":
            detail_types = ["translation"]

        print(f"\n  [逐帧距离明细] (前 30 行 & 后 10 行)")
        # 表头
        header = f"  {'帧对':>8s}"
        for dtype in detail_types:
            label, _, _ = type_map[dtype]
            header += f"  {label:>12s}"
        print(header)

        n_show = len(total_dist)
        head_n = min(30, n_show)

        for i in range(head_n):
            line = f"  {i:>4d}→{i+1:<4d}"
            for dtype in detail_types:
                _, data, _ = type_map[dtype]
                line += f"  {data[i]:>12.6f}" if len(data) > 0 else f"  {'N/A':>12s}"
            print(line)

        if n_show > head_n + 10:
            print(f"  {'...':>8s}")

        tail_start = max(head_n, n_show - 10)
        for i in range(tail_start, n_show):
            line = f"  {i:>4d}→{i+1:<4d}"
            for dtype in detail_types:
                _, data, _ = type_map[dtype]
                line += f"  {data[i]:>12.6f}" if len(data) > 0 else f"  {'N/A':>12s}"
            print(line)

    print()


def main():
    parser = argparse.ArgumentParser(
        description="统计 parquet 中每帧 action 之间的距离和平均距离",
    )
    parser.add_argument(
        "parquet_path",
        type=str,
        help="parquet 文件路径",
    )
    parser.add_argument(
        "--column",
        "-c",
        type=str,
        default="action_right",
        help="要统计的列名 (默认: action_right)",
    )
    parser.add_argument(
        "--distance-type",
        "-d",
        type=str,
        default="translation",
        choices=["translation", "rotation", "gripper", "total", "all"],
        help="要显示的距离类型 (默认: translation)",
    )
    parser.add_argument(
        "--no-details",
        action="store_true",
        help="不打印逐帧距离明细",
    )
    parser.add_argument(
        "--output",
        "-o",
        type=str,
        default=None,
        help="将逐帧距离保存为 CSV 文件",
    )

    args = parser.parse_args()

    parquet_path = Path(args.parquet_path)
    if not parquet_path.exists():
        print(f"错误: 文件不存在 — {parquet_path}")
        sys.exit(1)

    print(f"读取 parquet 文件: {parquet_path}")
    df = pd.read_parquet(parquet_path)

    # 检查列是否存在
    column = args.column
    if column not in df.columns:
        print(f"错误: 列 '{column}' 不存在。可用列: {list(df.columns)}")
        sys.exit(1)

    # 提取 action 数组: stack 将每行的 array 堆叠为 (N, D)
    action_series = df[column].values
    action_array = np.stack(action_series)  # shape (N, D)

    print(f"数据形状: {action_array.shape}")
    print(f"数据类型: {action_array.dtype}")

    # 计算距离
    results = compute_distances(action_array)

    # 打印结果
    print_results(results, column, distance_type=args.distance_type, show_details=not args.no_details)

    # 可选: 保存为 CSV
    if args.output:
        total_dist = results["total_distance"]
        if len(total_dist) == 0:
            print("无距离数据可保存。")
            return

        out_data = {
            "frame_from": np.arange(len(total_dist)),
            "frame_to": np.arange(1, len(total_dist) + 1),
            "total_distance": total_dist,
        }
        if len(results["translation_distance"]) > 0:
            out_data["translation_distance"] = results["translation_distance"]
            out_data["rotation_distance"] = results["rotation_distance"]
            out_data["gripper_distance"] = results["gripper_distance"]

        out_df = pd.DataFrame(out_data)
        out_df.to_csv(args.output, index=False)
        print(f"逐帧距离已保存至: {args.output}")


if __name__ == "__main__":
    main()
