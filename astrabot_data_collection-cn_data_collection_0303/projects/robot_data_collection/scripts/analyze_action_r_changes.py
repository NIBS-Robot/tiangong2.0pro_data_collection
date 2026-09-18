"""
分析 parquet 数据文件中每一帧 action_r（即 action_right）的变化。

action_right 为 shape=(10,) 的 float32 数组:
    [0:3]   — 平移 xyz, 单位: 米
    [3:9]   — rotation_6d 旋转表示 (6 维)
    [9]     — 夹爪位置, 范围: 0.0–1.0

脚本输出:
    1. 每帧变化明细: 位置位移、旋转变化、夹爪变化、总变化
    2. 统计摘要: 均值/中位数/最大值(含所在帧)/静止帧占比
    3. 绘图: 默认通过 --show-plot 在窗口显示, 或 --plot 保存图片;
       --z-only 仅显示每一帧 z 轴值的折线图

用法:
    python analyze_action_r_changes.py /path/to/episode_000000.parquet
    python analyze_action_r_changes.py /path/to/dataset_dir --column action_left
    python analyze_action_r_changes.py episode.parquet --show 30 --still-threshold 0.02
    python analyze_action_r_changes.py episode.parquet --show-plot --z-only
    python analyze_action_r_changes.py episode.parquet --csv out.csv --plot out.png
"""

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

# 维度标签: xyz(3) + rotation_6d(6) + gripper(1)
DIM_LABELS = ["x", "y", "z"] + [f"r6d_{i}" for i in range(6)] + ["gripper"]


def find_parquet_files(path: Path) -> list[Path]:
    """支持传入单个 parquet 文件或数据集目录，返回文件列表。"""
    if path.is_file():
        return [path]
    if path.is_dir():
        files = sorted(path.rglob("episode_*.parquet"))
        if not files:
            files = sorted(path.rglob("*.parquet"))
        return files
    raise FileNotFoundError(f"路径不存在: {path}")


def load_actions(file: Path, column: str) -> tuple[np.ndarray, pd.DataFrame]:
    """读取 parquet 并返回 action 数组 (N, D) 与原始 DataFrame。"""
    df = pd.read_parquet(file)
    if column not in df.columns:
        avail = [c for c in df.columns if "action" in c]
        raise KeyError(
            f"列 '{column}' 不存在于 {file.name}。可用的 action 列: {avail}"
        )
    actions = np.stack(df[column].to_numpy())
    if actions.ndim == 1:
        actions = actions[:, None]
    return actions, df


def analyze(actions: np.ndarray, still_threshold: float) -> dict:
    """计算逐帧变化量及各组统计量。"""
    n, dim = actions.shape
    if dim >= 10:
        groups = {"position(米)": slice(0, 3), "rotation_6d": slice(3, 9), "gripper": slice(9, 10)}
    else:
        groups = {"all": slice(0, dim)}

    diffs = np.diff(actions, axis=0)  # (N-1, D), diffs[i] = action[i+1] - action[i]
    group_norms = {name: np.linalg.norm(diffs[:, sl], axis=1) for name, sl in groups.items()}
    total_norm = np.linalg.norm(diffs, axis=1)

    # 每帧统计
    still_mask = total_norm < still_threshold
    return {
        "n": n,
        "dim": dim,
        "actions": actions,
        "diffs": diffs,
        "group_norms": group_norms,
        "total_norm": total_norm,
        "still_mask": still_mask,
    }


def print_summary(res: dict, file_name: str, still_threshold: float) -> None:
    n, total = res["n"], res["total_norm"]
    print(f"\n=== 文件: {file_name} ===")
    print(f"帧数: {n}, action 维度: {res['dim']}")

    if n < 2:
        print("帧数不足 2, 无法计算帧间变化。")
        return

    print(f"\n--- 逐帧变化统计 (N-1={len(total)} 个帧间间隔) ---")
    header = f"{'分量':<14}{'均值':>10}{'中位数':>10}{'最大值':>10}{'最大帧':>8}{'标准差':>10}"
    print(header)
    print("-" * len(header))
    for name, norms in res["group_norms"].items():
        i_max = int(np.argmax(norms))
        print(
            f"{name:<14}{np.mean(norms):>10.4f}{np.median(norms):>10.4f}"
            f"{np.max(norms):>10.4f}{i_max:>8d}{np.std(norms):>10.4f}"
        )
    i_max_total = int(np.argmax(total))
    print(
        f"{'总变化':<14}{np.mean(total):>10.4f}{np.median(total):>10.4f}"
        f"{np.max(total):>10.4f}{i_max_total:>8d}{np.std(total):>10.4f}"
    )

    n_still = int(res["still_mask"].sum())
    print(f"\n静止帧间隔 (总变化 < {still_threshold}): {n_still}/{len(total)} "
          f"({100.0 * n_still / len(total):.1f}%)")

    # 最活跃区间 (连续 5 帧窗口累计变化最大)
    if len(total) >= 5:
        win = 5
        cum = np.convolve(total, np.ones(win), mode="valid")
        start = int(np.argmax(cum))
        print(f"最活跃区间: 帧 {start}–{start + win} (累计变化 {cum[start]:.4f})")


def print_details(res: dict, show: int | None) -> None:
    n, diffs = res["n"], res["diffs"]
    if n < 2:
        return
    m = len(diffs)
    if show is not None:
        rows = list(range(min(show, m)))
    else:
        rows = list(range(m))

    print(f"\n--- 每帧变化明细 (帧 i 表示 action[i] -> action[i+1]) ---")
    print(f"{'帧':>5} {'位置位移':>10} {'旋转变化':>10} {'夹爪变化':>10} {'总变化':>10}  "
          f"{'各维变化 (Δx, Δy, Δz, Δr6d..., Δgripper)'}")
    for i in rows:
        d = diffs[i]
        gn = res["group_norms"]
        pos = gn.get("position(米)", np.array([np.nan]))[i]
        rot = gn.get("rotation_6d", np.array([np.nan]))[i]
        grp = gn.get("gripper", np.array([np.nan]))[i]
        total = res["total_norm"][i]
        dim_str = " ".join(f"{v:+.4f}" for v in d[:10])
        print(f"{i:>5} {pos:>10.4f} {rot:>10.4f} {grp:>10.4f} {total:>10.4f}  {dim_str}")
    if show is not None and m > show:
        print(f"... (省略剩余 {m - show} 帧, 使用 --show {m} 查看全部)")


def export_csv(res: dict, out: Path) -> None:
    diffs, n = res["diffs"], res["n"]
    if n < 2:
        print("帧数不足, 未导出 CSV。")
        return
    dim = res["dim"]
    rows = []
    for i, d in enumerate(diffs):
        row = {"frame_from": i, "frame_to": i + 1}
        for j in range(min(dim, len(DIM_LABELS))):
            row[f"delta_{DIM_LABELS[j]}"] = float(d[j])
        row["position_dist"] = float(res["group_norms"].get("position(米)", [np.nan])[i])
        row["rotation_dist"] = float(res["group_norms"].get("rotation_6d", [np.nan])[i])
        row["gripper_dist"] = float(res["group_norms"].get("gripper", [np.nan])[i])
        row["total_dist"] = float(res["total_norm"][i])
        rows.append(row)
    pd.DataFrame(rows).to_csv(out, index=False)
    print(f"\nCSV 已导出: {out}")


# 候选中文字体路径 (按优先级)
CHINESE_FONT_CANDIDATES = [
    "/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc",
    "/usr/share/fonts/opentype/noto/NotoSansCJK-Bold.ttc",
    "/usr/share/fonts/truetype/droid/DroidSansFallbackFull.ttf",
]


def setup_chinese_font() -> None:
    """注册系统中文字体, 使图表中的中文标签正常显示。"""
    from matplotlib import font_manager, rcParams

    for path in CHINESE_FONT_CANDIDATES:
        if not Path(path).exists():
            continue
        try:
            font_manager.fontManager.addfont(path)
            name = font_manager.FontProperties(fname=path).get_name()
            rcParams["font.family"] = [name, "DejaVu Sans"]
            rcParams["axes.unicode_minus"] = False
            return
        except Exception:
            continue
    # 兜底: 尝试系统已注册的中文字体名
    for name in ("Noto Sans CJK JP", "Noto Sans CJK SC", "Droid Sans Fallback"):
        if any(f.name == name for f in font_manager.fontManager.ttflist):
            rcParams["font.family"] = [name, "DejaVu Sans"]
            rcParams["axes.unicode_minus"] = False
            return


def plot_changes(res: dict, file_name: str, out: Path | None, z_only: bool = False) -> None:
    try:
        import matplotlib
        if out is not None:
            matplotlib.use("Agg")  # 保存文件时使用无界面后端
        import matplotlib.pyplot as plt
    except ImportError:
        print("未安装 matplotlib, 跳过绘图。")
        return

    setup_chinese_font()

    if res["n"] < 2:
        print("帧数不足, 跳过绘图。")
        return

    n = res["n"]
    if z_only:
        if res["dim"] < 3:
            print("action 维度 < 3, 无法绘制 z 轴。")
            return
        fig, ax = plt.subplots(1, 1, figsize=(12, 5))
        axes = [ax]
    else:
        fig, axes = plt.subplots(5, 1, figsize=(12, 13), sharex=True)

    if z_only:
        # 仅一张图: 右手 z 轴位置逐帧值
        axes[0].plot(res["actions"][:, 2], color="tab:purple", lw=0.8, marker="o", ms=3)
        axes[0].set_ylabel("z 轴位置 (米)")
        axes[0].set_title("右手 z 轴位置逐帧值", fontsize=10)
        axes[0].grid(alpha=0.3)
    else:
        # 子图 1: 右手 z 轴位置轨迹
        if res["dim"] >= 3:
            z = res["actions"][:, 2]
            axes[0].plot(z, color="tab:purple", lw=0.8)
            axes[0].set_ylabel("z 轴位置 (米)")
            axes[0].set_title("右手 z 轴位置逐帧轨迹", fontsize=10)
        else:
            axes[0].set_visible(False)
        axes[0].grid(alpha=0.3)

        # 子图 2: 右手 z 轴帧间变化 Δz
        if res["dim"] >= 3:
            dz = res["diffs"][:, 2]
            axes[1].plot(dz, color="tab:brown", lw=0.8)
            axes[1].set_ylabel("Δz (米/帧)")
            axes[1].set_title("右手 z 轴帧间变化", fontsize=10)
        else:
            axes[1].set_visible(False)
        axes[1].grid(alpha=0.3)

        # 子图 3–5: 各分量帧间范数
        names = list(res["group_norms"].keys())
        colors = ["tab:blue", "tab:orange", "tab:green", "tab:red"]
        for name, ax, c in zip(names, axes[2:], colors):
            ax.plot(res["group_norms"][name], color=c, lw=0.8)
            ax.set_ylabel(name)
            ax.grid(alpha=0.3)

    for ax in axes:
        ax.set_xlim(0, n - 1)
    axes[-1].set_xlabel("帧索引")
    fig.suptitle(f"action_r 逐帧变化 — {file_name}", fontsize=12)
    fig.tight_layout(rect=[0, 0, 1, 0.97])
    if out is not None:
        fig.savefig(out, dpi=120)
        print(f"图表已保存: {out}")
    else:
        if matplotlib.get_backend().lower() == "agg":
            print("警告: 当前环境无图形显示, 窗口无法弹出。建议使用 --plot xxx.png 保存图片。")
        plt.show()


def main() -> None:
    parser = argparse.ArgumentParser(description="分析 parquet 中每一帧 action_r 的变化")
    parser.add_argument("path", type=Path, help="parquet 文件路径或数据集目录")
    parser.add_argument("--column", default="action_right", help="action 列名 (默认: action_right)")
    parser.add_argument("--show", type=int, default=20, help="打印明细的最大帧数 (0 表示全部, 默认 20)")
    parser.add_argument("--no-details", action="store_true", help="不打印逐帧明细")
    parser.add_argument("--show-plot", action="store_true",
                        help="分析后在窗口直接显示图表 (无界面环境请改用 --plot)")
    parser.add_argument("--still-threshold", type=float, default=0.01,
                        help="判定静止的帧间总变化阈值 (默认 0.01)")
    parser.add_argument("--csv", type=Path, default=None, help="导出逐帧变化明细到 CSV 文件")
    parser.add_argument("--plot", type=Path, default=None,
                        help="将图表保存到文件 (如 plot.png); 不指定则在窗口直接显示")
    parser.add_argument("--z-only", action="store_true",
                        help="仅绘制每一帧 z 轴值的折线图")

    args = parser.parse_args()

    files = find_parquet_files(args.path)
    print(f"共找到 {len(files)} 个 parquet 文件")
    if len(files) > 1:
        print("(多个文件时仅输出各自的摘要统计, 不打印逐帧明细)")

    for file in files:
        try:
            actions, _ = load_actions(file, args.column)
        except (KeyError, ValueError) as e:
            print(f"跳过 {file.name}: {e}", file=sys.stderr)
            continue
        res = analyze(actions, args.still_threshold)

        if len(files) == 1:
            print_summary(res, file.name, args.still_threshold)
            if not args.no_details:
                print_details(res, show=None if args.show == 0 else args.show)
            if args.csv:
                export_csv(res, args.csv)
            if args.plot is not None or args.show_plot:
                plot_changes(res, file.name, args.plot, z_only=args.z_only)
        else:
            # 多文件模式: 只输出摘要, 便于横向对比
            print_summary(res, file.name, args.still_threshold)


if __name__ == "__main__":
    main()
