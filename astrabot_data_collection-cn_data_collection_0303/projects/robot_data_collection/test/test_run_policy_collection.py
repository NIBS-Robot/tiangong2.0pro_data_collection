import json
import sys
import tempfile
import unittest
from pathlib import Path

PROJECTS_DIR = Path(__file__).resolve().parents[2]
if str(PROJECTS_DIR) not in sys.path:
    sys.path.insert(0, str(PROJECTS_DIR))

from robot_data_collection.run_policy_collection import (
    POLICY_DATASET_FEATURES,
    validate_dataset_root,
)


def _features() -> dict:
    features = {
        name: {
            "dtype": "uint8" if name == "action_source" else "float32",
            "shape": list(shape),
        }
        for name, shape in POLICY_DATASET_FEATURES.items()
    }
    for name in (
        "observation_images_head",
        "observation_images_left_wrist",
        "observation_images_right_wrist",
    ):
        features[name]["dtype"] = "video"
    return features


def _write_dataset(root: Path) -> None:
    meta_dir = root / "meta"
    meta_dir.mkdir(parents=True)
    info = {
        "codebase_version": "v2.0",
        "robot_type": "tiangong2pro",
        "fps": 15,
        "chunks_size": 1000,
        "data_path": (
            "data/chunk-{episode_chunk:03d}/episode_{episode_index:06d}.parquet"
        ),
        "features": _features(),
    }
    (meta_dir / "info.json").write_text(json.dumps(info), encoding="utf-8")
    (meta_dir / "episodes.jsonl").write_text(
        json.dumps({"episode_index": 0, "tasks": ["task"], "length": 1}) + "\n",
        encoding="utf-8",
    )
    parquet = root / "data/chunk-000/episode_000000.parquet"
    parquet.parent.mkdir(parents=True)
    parquet.write_bytes(b"parquet")


class PolicyDatasetRootValidationTests(unittest.TestCase):
    def test_missing_root_will_be_created(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir) / "new-dataset"

            self.assertFalse(validate_dataset_root(root, fps=15))

    def test_valid_existing_dataset_is_resumed(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir) / "dataset"
            _write_dataset(root)

            self.assertTrue(validate_dataset_root(root, fps=15))

    def test_existing_plain_directory_is_rejected(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir) / "not-a-dataset"
            root.mkdir()

            with self.assertRaisesRegex(ValueError, "missing.*info.json"):
                validate_dataset_root(root, fps=15)

    def test_incompatible_metadata_is_rejected(self):
        cases = {
            "version": ("codebase_version", "v1.0", "Unsupported dataset version"),
            "robot": ("robot_type", "xarm", "robot_type"),
            "fps": ("fps", 30, "Dataset fps"),
            "missing_feature": ("features", None, "missing required feature"),
        }
        for case, (field, value, message) in cases.items():
            with self.subTest(case=case), tempfile.TemporaryDirectory() as temp_dir:
                root = Path(temp_dir) / "dataset"
                _write_dataset(root)
                info_path = root / "meta/info.json"
                info = json.loads(info_path.read_text(encoding="utf-8"))
                if field == "features":
                    del info["features"]["action_left"]
                else:
                    info[field] = value
                info_path.write_text(json.dumps(info), encoding="utf-8")

                with self.assertRaisesRegex(ValueError, message):
                    validate_dataset_root(root, fps=15)

    def test_missing_episode_data_is_rejected(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir) / "dataset"
            _write_dataset(root)
            (root / "data/chunk-000/episode_000000.parquet").unlink()

            with self.assertRaisesRegex(ValueError, "missing episode data file"):
                validate_dataset_root(root, fps=15)

    def test_empty_or_invalid_episode_metadata_is_rejected(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir) / "dataset"
            _write_dataset(root)
            episodes = root / "meta/episodes.jsonl"

            episodes.write_text("", encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "contains no episodes"):
                validate_dataset_root(root, fps=15)

            episodes.write_text("{invalid\n", encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "Invalid JSON"):
                validate_dataset_root(root, fps=15)


if __name__ == "__main__":
    unittest.main()
