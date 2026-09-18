"""
合并/重命名 episode 数据集。

模式一（重命名）：将单个数据集的 episode 编号整体偏移
    python rename_episode_offset.py --root /path/to/dataset --offset 18

模式二（合并）：将 source 数据集合并到 target 数据集，自动计算偏移量
    python rename_episode_offset.py --root /path/to/target_dataset --merge-from /path/to/source_dataset

两种模式均支持 --dry_run 预览变更。
"""

import argparse
import json
import os
import re
import shutil
from pathlib import Path
from glob import glob
from collections import defaultdict


EPISODE_FILE_PATTERN = re.compile(r"^episode_(\d{6})\.parquet$")
EPISODE_DIR_PATTERN = re.compile(r"^episode_(\d{6})$")


def parse_args():
    parser = argparse.ArgumentParser(
        description="合并或重命名 LeRobot 数据集 episode"
    )
    parser.add_argument(
        "--root", type=str, required=True,
        help="数据集根目录路径（包含 data/ 和 meta/ 子目录）。合并模式下作为目标数据集"
    )
    parser.add_argument(
        "--offset", type=int, default=None,
        help="Episode 编号偏移量（正数增大）。与 --merge-from 互斥"
    )
    parser.add_argument(
        "--merge-from", type=str, default=None,
        help="要合并的源数据集路径。与 --offset 互斥，偏移量自动计算"
    )
    parser.add_argument(
        "--dry_run", action="store_true",
        help="仅预览变更，不实际执行"
    )
    args = parser.parse_args()

    if args.offset is not None and args.merge_from is not None:
        parser.error("--offset 与 --merge-from 不能同时使用")
    if args.offset is None and args.merge_from is None:
        parser.error("必须指定 --offset 或 --merge-from")

    return args


# ═══════════════════════════════════════════════════════════════════════════════
# 工具函数
# ═══════════════════════════════════════════════════════════════════════════════

def find_episode_files(root: Path) -> list[Path]:
    """查找所有 chunk 目录下的 episode_*.parquet 文件。"""
    chunk_dirs = sorted(glob(str(root / "data" / "chunk-*")))
    files = []
    for chunk_dir in chunk_dirs:
        for f in sorted(glob(os.path.join(chunk_dir, "episode_*.parquet"))):
            files.append(Path(f))
    return files


def find_episode_dirs(root: Path) -> list[Path]:
    """查找 images/ 下所有摄像机子目录中的 episode_XXXXXX 目录。"""
    images_root = root / "images"
    if not images_root.exists():
        return []
    episode_dirs = []
    for camera_dir in sorted(images_root.iterdir()):
        if not camera_dir.is_dir():
            continue
        for ep_dir in sorted(camera_dir.iterdir()):
            if ep_dir.is_dir() and EPISODE_DIR_PATTERN.match(ep_dir.name):
                episode_dirs.append(ep_dir)
    return episode_dirs


def _sort_by_episode(items: list[Path], pattern: re.Pattern, reverse: bool = True) -> list[Path]:
    """按 episode 编号排序，默认降序。"""
    return sorted(
        items,
        key=lambda p: int(pattern.match(p.name).group(1)),
        reverse=reverse,
    )


def get_max_episode_index(root: Path) -> int:
    """获取数据集中最大的 episode 编号，没有则返回 -1。"""
    files = find_episode_files(root)
    if not files:
        return -1
    return max(int(EPISODE_FILE_PATTERN.match(f.name).group(1)) for f in files)


def load_json(path: Path) -> dict:
    with open(path, "r") as f:
        return json.load(f)


def save_json(path: Path, data: dict):
    with open(path, "w") as f:
        json.dump(data, f, indent=4, ensure_ascii=False)


def load_jsonl(path: Path) -> list[dict]:
    records = []
    with open(path, "r") as f:
        for line in f:
            line = line.strip()
            if line:
                records.append(json.loads(line))
    return records


def save_jsonl(path: Path, records: list[dict]):
    with open(path, "w") as f:
        for r in records:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")


# ═══════════════════════════════════════════════════════════════════════════════
# 模式一：原地重命名（offset）
# ═══════════════════════════════════════════════════════════════════════════════

def rename_episode_files(files: list[Path], offset: int, dry_run: bool) -> dict:
    """重命名 episode parquet 文件，从高编号到低编号处理以避免名称冲突。"""
    rename_map = {}
    for old_path in _sort_by_episode(files, EPISODE_FILE_PATTERN, reverse=True):
        match = EPISODE_FILE_PATTERN.match(old_path.name)
        if not match:
            print(f"⚠ 跳过无法解析的文件: {old_path}")
            continue
        old_index = int(match.group(1))
        new_index = old_index + offset
        if old_index == new_index:
            continue
        new_name = f"episode_{new_index:06d}.parquet"
        new_path = old_path.with_name(new_name)
        if new_path.exists():
            print(f"⚠ 目标文件已存在，跳过: {old_path.name} → {new_name}")
            continue
        rename_map[old_path.stem] = new_path.stem
        if dry_run:
            print(f"[DRY RUN] {old_path.name} → {new_name}")
        else:
            os.rename(old_path, new_path)
            print(f"✓ {old_path.name} → {new_name}")
    return rename_map


def rename_episode_dirs(dirs: list[Path], offset: int, dry_run: bool):
    """重命名 images/ 下的 episode 目录，从高编号到低编号处理以避免名称冲突。"""
    for old_path in _sort_by_episode(dirs, EPISODE_DIR_PATTERN, reverse=True):
        match = EPISODE_DIR_PATTERN.match(old_path.name)
        if not match:
            print(f"⚠ 跳过无法解析的目录: {old_path}")
            continue
        old_index = int(match.group(1))
        new_index = old_index + offset
        if old_index == new_index:
            continue
        new_name = f"episode_{new_index:06d}"
        new_path = old_path.with_name(new_name)
        if new_path.exists():
            print(f"⚠ 目标目录已存在，跳过: {old_path.name} → {new_name}")
            continue
        if dry_run:
            print(f"[DRY RUN] {old_path.relative_to(old_path.parents[2])} → {new_name}")
        else:
            os.rename(old_path, new_path)
            print(f"✓ {old_path.relative_to(old_path.parents[2])} → {new_name}")


def update_episodes_jsonl(root: Path, offset: int, dry_run: bool):
    """更新 meta/episodes.jsonl 中的 episode_index 字段。"""
    jsonl_path = root / "meta" / "episodes.jsonl"
    if not jsonl_path.exists():
        print("⚠ meta/episodes.jsonl 不存在，跳过元数据更新")
        return
    backup_path = jsonl_path.with_suffix(".jsonl.bkp")
    records = load_jsonl(jsonl_path)
    for r in records:
        if "episode_index" in r:
            r["episode_index"] = r["episode_index"] + offset
    if dry_run:
        print(f"[DRY RUN] 将更新 {jsonl_path} 中的 episode_index（+{offset}）")
    else:
        shutil.copy2(jsonl_path, backup_path)
        save_jsonl(jsonl_path, records)
        print(f"✓ 已更新 {jsonl_path}（备份: {backup_path.name}）")


# ═══════════════════════════════════════════════════════════════════════════════
# 模式二：合并两个数据集（merge-from）
# ═══════════════════════════════════════════════════════════════════════════════

def _ensure_chunk_dir(root: Path, chunk_index: int) -> Path:
    chunk_dir = root / "data" / f"chunk-{chunk_index:03d}"
    chunk_dir.mkdir(parents=True, exist_ok=True)
    return chunk_dir


def copy_episode_parquet(source_root: Path, target_root: Path, offset: int,
                         chunks_size: int, dry_run: bool) -> int:
    """将源数据集的 parquet 文件复制到目标数据集，编号加 offset。
    返回复制的文件数。
    """
    source_files = find_episode_files(source_root)
    if not source_files:
        return 0

    # 确定目标 chunk
    max_target_ep = get_max_episode_index(target_root)
    start_ep = max_target_ep + 1 + offset - offset  # 源文件偏移后的起始编号
    # 其实直接用 offset 偏移：new_index = old_index + offset
    # chunk = new_index // chunks_size

    count = 0
    for old_path in _sort_by_episode(source_files, EPISODE_FILE_PATTERN, reverse=False):
        match = EPISODE_FILE_PATTERN.match(old_path.name)
        if not match:
            continue
        new_index = int(match.group(1)) + offset
        new_name = f"episode_{new_index:06d}.parquet"
        chunk_idx = new_index // chunks_size
        target_chunk = _ensure_chunk_dir(target_root, chunk_idx)
        new_path = target_chunk / new_name

        if new_path.exists():
            print(f"⚠ 目标已存在，跳过: {new_name}")
            continue

        if dry_run:
            print(f"[DRY RUN] 复制 {old_path.name} → data/chunk-{chunk_idx:03d}/{new_name}")
        else:
            shutil.copy2(old_path, new_path)
            print(f"✓ 复制 {old_path.name} → data/chunk-{chunk_idx:03d}/{new_name}")
        count += 1

    return count


def copy_episode_image_dirs(source_root: Path, target_root: Path, offset: int,
                            dry_run: bool) -> int:
    """将源数据集的 images/ 下 episode 目录复制到目标数据集，编号加 offset。
    返回复制的目录数。
    """
    source_dirs = find_episode_dirs(source_root)
    if not source_dirs:
        return 0

    # 建立摄像机名称 → 源 episode 目录的映射
    # 源目录结构: images/{camera}/episode_XXXXXX
    camera_episodes: dict[str, list[Path]] = defaultdict(list)
    for ep_dir in source_dirs:
        camera_name = ep_dir.parent.name  # e.g. observation_images_head
        camera_episodes[camera_name].append(ep_dir)

    count = 0
    for camera_name, ep_dirs in camera_episodes.items():
        target_camera_dir = target_root / "images" / camera_name
        target_camera_dir.mkdir(parents=True, exist_ok=True)

        for old_path in _sort_by_episode(ep_dirs, EPISODE_DIR_PATTERN, reverse=False):
            match = EPISODE_DIR_PATTERN.match(old_path.name)
            if not match:
                continue
            new_index = int(match.group(1)) + offset
            new_name = f"episode_{new_index:06d}"
            new_path = target_camera_dir / new_name

            if new_path.exists():
                print(f"⚠ 目标目录已存在，跳过: {camera_name}/{new_name}")
                continue

            if dry_run:
                print(f"[DRY RUN] 复制 {camera_name}/{old_path.name} → {camera_name}/{new_name}")
            else:
                shutil.copytree(old_path, new_path, symlinks=True)
                print(f"✓ 复制 {camera_name}/{old_path.name} → {camera_name}/{new_name}")
            count += 1

    return count


def merge_episodes_jsonl(source_root: Path, target_root: Path, offset: int,
                         dry_run: bool):
    """将源数据集的 episodes.jsonl 追加到目标数据集，更新 episode_index。"""
    source_jsonl = source_root / "meta" / "episodes.jsonl"
    target_jsonl = target_root / "meta" / "episodes.jsonl"

    if not source_jsonl.exists():
        print("⚠ 源 episodes.jsonl 不存在，跳过")
        return

    source_records = load_jsonl(source_jsonl)
    target_records = load_jsonl(target_jsonl) if target_jsonl.exists() else []

    for r in source_records:
        if "episode_index" in r:
            r["episode_index"] = r["episode_index"] + offset
        target_records.append(r)

    if dry_run:
        print(f"[DRY RUN] 将追加 {len(source_records)} 条记录到 {target_jsonl}")
    else:
        backup_path = target_jsonl.with_suffix(".jsonl.bkp")
        if target_jsonl.exists():
            shutil.copy2(target_jsonl, backup_path)
        save_jsonl(target_jsonl, target_records)
        print(f"✓ 已追加 {len(source_records)} 条记录到 {target_jsonl}")


def update_info_json_after_merge(source_root: Path, target_root: Path,
                                  offset: int, dry_run: bool):
    """合并后更新 target 的 info.json（total_episodes, total_frames 等）。"""
    source_info_path = source_root / "meta" / "info.json"
    target_info_path = target_root / "meta" / "info.json"

    if not source_info_path.exists() or not target_info_path.exists():
        print("⚠ info.json 缺失，跳过统计更新")
        return

    source_info = load_json(source_info_path)
    target_info = load_json(target_info_path)

    # 累加统计
    for key in ("total_episodes", "total_frames", "total_videos", "total_tasks"):
        if key in source_info and key in target_info:
            old_val = target_info[key]
            target_info[key] = target_info[key] + source_info[key]
            print(f"  {key}: {old_val} → {target_info[key]}")

    # 更新 splits
    if "splits" in target_info:
        new_total = target_info["total_episodes"]
        target_info["splits"]["train"] = f"0:{new_total}"

    # 更新 total_chunks
    chunks_size = target_info.get("chunks_size", 1000)
    target_info["total_chunks"] = max(1, (target_info["total_episodes"] + chunks_size - 1) // chunks_size)

    if dry_run:
        print(f"[DRY RUN] 将更新 {target_info_path}")
    else:
        backup_path = target_info_path.with_suffix(".json.bkp")
        shutil.copy2(target_info_path, backup_path)
        save_json(target_info_path, target_info)
        print(f"✓ 已更新 {target_info_path}")


def merge_datasets(source_root: Path, target_root: Path, dry_run: bool):
    """将 source 数据集合并到 target 数据集。"""
    # 1. 计算偏移量
    max_target = get_max_episode_index(target_root)
    offset = max_target + 1
    print(f"目标数据集最大 episode: {max_target}, 偏移量自动设为 +{offset}")
    print()

    # 2. 复制 parquet 文件
    chunks_size = 1000
    target_info_path = target_root / "meta" / "info.json"
    if target_info_path.exists():
        try:
            chunks_size = load_json(target_info_path).get("chunks_size", 1000)
        except Exception:
            pass

    print("▸ 复制 parquet 文件...")
    n_files = copy_episode_parquet(source_root, target_root, offset, chunks_size, dry_run)
    print(f"  共 {n_files} 个文件\n")

    # 3. 复制 images/episode 目录
    print("▸ 复制 episode 图像目录...")
    n_dirs = copy_episode_image_dirs(source_root, target_root, offset, dry_run)
    print(f"  共 {n_dirs} 个目录\n")

    # 4. 合并 episodes.jsonl
    print("▸ 合并 episodes.jsonl...")
    merge_episodes_jsonl(source_root, target_root, offset, dry_run)
    print()

    # 5. 更新 info.json
    print("▸ 更新 info.json 统计...")
    update_info_json_after_merge(source_root, target_root, offset, dry_run)


# ═══════════════════════════════════════════════════════════════════════════════
# 主入口
# ═══════════════════════════════════════════════════════════════════════════════

def main():
    args = parse_args()
    root = Path(args.root).resolve()

    if not root.exists():
        print(f"❌ 目录不存在: {root}")
        return

    # ── 合并模式 ──
    if args.merge_from:
        source_root = Path(args.merge_from).resolve()
        if not source_root.exists():
            print(f"❌ 源数据集不存在: {source_root}")
            return
        if not (root / "data").exists():
            print(f"❌ 目标数据集缺少 data/ 子目录: {root}")
            return
        if not (source_root / "data").exists():
            print(f"❌ 源数据集缺少 data/ 子目录: {source_root}")
            return

        merge_datasets(source_root, root, args.dry_run)

        if args.dry_run:
            print("\n💡 以上为预览模式，使用不带 --dry_run 参数运行以实际执行")
        else:
            print("\n✅ 合并完成")
        return

    # ── 偏移重命名模式 ──
    offset = args.offset
    if not (root / "data").exists():
        print(f"❌ 未找到 data/ 子目录，请确认 --root 指向数据集根目录")
        return

    files = find_episode_files(root)
    dirs = find_episode_dirs(root)

    if not files and not dirs:
        print("❌ 未找到任何 episode_*.parquet 文件或 episode 目录")
        return

    if files:
        first = int(EPISODE_FILE_PATTERN.match(files[0].name).group(1))
        last = int(EPISODE_FILE_PATTERN.match(files[-1].name).group(1))
        print(f"📄 Parquet 文件: {len(files)} 个")
        print(f"   编号范围: episode_{first:06d}.parquet → episode_{last + offset:06d}.parquet")

    if dirs:
        print(f"📁 Episode 目录: {len(dirs)} 个（images/ 下）")

    print(f"🔢 偏移量: +{offset}")
    print()

    if files:
        rename_episode_files(files, offset, args.dry_run)
    if dirs:
        rename_episode_dirs(dirs, offset, args.dry_run)

    update_episodes_jsonl(root, offset, args.dry_run)

    if args.dry_run:
        print("\n💡 以上为预览模式，使用不带 --dry_run 参数运行以实际执行")
    else:
        print("\n✅ 完成")


if __name__ == "__main__":
    main()
