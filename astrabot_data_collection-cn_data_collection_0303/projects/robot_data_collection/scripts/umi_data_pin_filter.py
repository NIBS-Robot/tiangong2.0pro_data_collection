import json
import logging
from pathlib import Path
from typing import Optional, Tuple, List
import numpy as np
import pandas as pd
import multiprocessing as mp
import pinocchio as pin
from robot_common.data_types import DatasetEpisodeQuality
from tqdm import tqdm
from typing import Dict


class XarmUmiDataKinematicFilter:
    def __init__(
        self,
        urdf_path: str,
        end_effector_link: str,
        max_iterations: int = 50,
        num_retries: int = 5,
        lr: float = 0.2,
        lambda2: float = 1e-2,
        trans_tol: float = 0.0005,
        rot_tol: float = np.deg2rad(1),
        num_processes: int = 1,
    ):
        # 参数初始化
        self.urdf_path = urdf_path
        self.end_effector_link = end_effector_link
        self.max_iterations = max_iterations
        self.num_retries = num_retries
        self.lr = lr
        self.lambda2 = lambda2
        self.trans_tol = trans_tol
        self.rot_tol = rot_tol
        self.num_processes = num_processes

        # 数据结构
        self.episodes_pose_list: List[List[pin.SE3]] = []
        self.episodes_metadata: Dict[int, dict] = {}
        self.valid_episodes_indices: List[int] = []
        self.episode_qualities: Dict[int, str] = {}
        self.debug_info_list: List[Dict] = []

        self._build_model()

    def _build_model(self):
        self.model = pin.buildModelFromUrdf(self.urdf_path)
        self.data = pin.Data(self.model)
        self.ee_frame_id = self.model.getFrameId(self.end_effector_link)
        self.lower_limits = self.model.lowerPositionLimit.copy()
        self.upper_limits = self.model.upperPositionLimit.copy()
        logging.info(
            f"Loaded URDF model '{self.urdf_path}', EE frame '{self.end_effector_link}' (id={self.ee_frame_id})"
        )

    def _preprocess_episode_actions(
        self, episode: pd.DataFrame
    ) -> Optional[List[pin.SE3]]:
        action_cols = [c for c in episode.columns if c.startswith("action_")]
        if not action_cols:
            return None
        arr = np.stack(episode[action_cols[0]].to_numpy())
        arr[:, :3] /= 1000.0
        arr[:, 2] += 0.11  # z 轴偏移修正
        poses6d = arr[:, :9]
        se3_list: List[pin.SE3] = []
        for x in poses6d:
            t = x[:3]
            a1, a2 = x[3:6], x[6:9]
            u1 = a1 / np.linalg.norm(a1)
            u2 = a2 - u1 * (u1 @ a2)
            u2 /= np.linalg.norm(u2)
            u3 = np.cross(u1, u2)
            R = np.column_stack((u1, u2, u3))
            se3_list.append(pin.SE3(R, t))
        return se3_list

    def _inverse_kinematics_single(
        self, target: pin.SE3, debug: bool = False, ep_idx: int = 0
    ) -> bool:
        # 多起点重试 + 阻尼最小二乘 + 平移/旋转阈值分离
        for attempt in range(self.num_retries):
            q = (
                np.zeros(self.model.nq)
                if attempt == 0
                else np.random.uniform(self.lower_limits, self.upper_limits)
            )
            for _ in range(self.max_iterations):
                pin.forwardKinematics(self.model, self.data, q)
                pin.updateFramePlacements(self.model, self.data)
                current = self.data.oMf[self.ee_frame_id]
                err6 = pin.log6(current.inverse() * target)
                trans_err = np.linalg.norm(err6.vector[:3])
                rot_err = np.linalg.norm(err6.vector[3:])
                if trans_err < self.trans_tol and rot_err < self.rot_tol:
                    return True
                J = pin.computeFrameJacobian(
                    self.model,
                    self.data,
                    q,
                    self.ee_frame_id,
                    pin.ReferenceFrame.LOCAL,
                )
                JJt = J @ J.T + self.lambda2 * np.eye(6)
                dq = J.T @ np.linalg.solve(JJt, err6.vector) * self.lr
                q = np.clip(q + dq, self.lower_limits, self.upper_limits)
        return False

    def _check_episode_kinematic(
        self, se3_list: List[pin.SE3], debug: bool = False
    ) -> str:
        converged = [
            self._inverse_kinematics_single(T, debug=debug, ep_idx=i)
            for i, T in enumerate(se3_list)
        ]
        ratio = sum(converged) / len(converged)
        if ratio == 1.0:
            return DatasetEpisodeQuality.SMOOTH
        if ratio >= 0.9:
            return DatasetEpisodeQuality.CORRECTED
        return DatasetEpisodeQuality.FAILED

    def _check_worker(self, args: Tuple[int, List[pin.SE3]]):
        idx, se3_list = args
        quality = self._check_episode_kinematic(se3_list)
        return idx, quality

    def load_data(self, data_path: str):
        path = Path(data_path)
        for fp in path.rglob("*.parquet"):
            df = pd.read_parquet(fp)
            se3 = self._preprocess_episode_actions(df)
            if se3:
                self.episodes_pose_list.append(se3)
        meta = path / "meta" / "episodes.jsonl"
        if meta.exists():
            with open(meta) as f:
                for line in f:
                    d = json.loads(line)
                    idx = d.get("episode_index")
                    if idx is not None:
                        self.episodes_metadata[idx] = d
        logging.info(f"Loaded {len(self.episodes_pose_list)} episodes")

    def filter(
        self, use_multiprocessing: bool = True, debug: bool = False
    ) -> Tuple[List[int], float]:
        total = len(self.episodes_pose_list)
        if use_multiprocessing and self.num_processes > 1:
            mp.set_start_method("spawn", force=True)
            with mp.Pool(self.num_processes) as pool:
                it = pool.imap(
                    self._check_worker,
                    enumerate(self.episodes_pose_list),
                    chunksize=1,
                )
                results = list(
                    tqdm(it, total=total, desc="Checking episodes (multiprocessing)")
                )
        else:
            results = [
                self._check_worker((i, ep))
                for i, ep in enumerate(self.episodes_pose_list)
            ]
        valid = [
            i
            for i, q in results
            if q in (DatasetEpisodeQuality.SMOOTH, DatasetEpisodeQuality.CORRECTED)
        ]
        for i, q in results:
            self.episode_qualities[i] = q
        rate = len(valid) / total if total else 0
        self.valid_episodes_indices = valid
        logging.info(
            f"Filtering complete: {len(valid)}/{total} episodes passed ({rate:.2%})"
        )
        return valid, rate

    def update_skill_quality(self, out_path: Optional[str] = None) -> Dict[int, dict]:
        for idx, meta in self.episodes_metadata.items():
            qual = self.episode_qualities.get(idx, DatasetEpisodeQuality.FAILED)
            meta.setdefault("frame_labels", {}).setdefault("skill", {}).setdefault(
                "skill_quality", [qual]
            )
            meta["quality"] = [qual]
        if out_path:
            with open(out_path, "w") as f:
                for m in self.episodes_metadata.values():
                    f.write(json.dumps(m) + "\n")
        return self.episodes_metadata

    def get_statistics(self) -> dict:
        total = len(self.episodes_pose_list)
        passed = len(self.valid_episodes_indices)
        return {
            "total_episodes": total,
            "filtered_episodes": passed,
            "success_rate": passed / total if total else 0,
            "rejection_rate": (total - passed) / total if total else 0,
        }


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    filt = XarmUmiDataKinematicFilter(
        urdf_path="/home/house3/junhao/rndcode/projects/robot_common/asset/urdf/xarm7.urdf",
        end_effector_link="link7",
        num_processes=8,
    )
    filt.load_data("/home/house3/do-spaces/datasets/xarm_umi/UMI_100_2025-08-07")
    valid, rate = filt.filter(use_multiprocessing=True, debug=False)
    filt.update_skill_quality("episodes.jsonl")
    stats = filt.get_statistics()
    print(f"Filtering results: {stats}")
