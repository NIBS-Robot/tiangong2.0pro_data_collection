import unittest
from typing import Dict, Any


class MockDataset:
    def __init__(self, features: Dict[str, Dict[str, Any]]):
        self.features = features


class DatasetManager:
    def __init__(self, datasets):
        self._datasets = datasets
        self.missing_keys = {}

    def _check_dataset_feature_alignment(self):
        from collections import defaultdict

        all_keys = set()
        for dataset in self._datasets:
            all_keys.update(dataset.features.keys())

        # Collect shapes and dtypes
        feature_shapes = defaultdict(dict)
        feature_dtypes = defaultdict(dict)
        for dataset_index, dataset in enumerate(self._datasets):
            for feat, meta in dataset.features.items():
                feature_shapes[feat][dataset_index] = meta.get("shape")
                feature_dtypes[feat][dataset_index] = meta.get("dtype")

        # Check for shape mismatches
        shape_mismatches = {}
        for feat, dataset_shapes in feature_shapes.items():
            shapes = set(dataset_shapes.values())
            if len(shapes) > 1:
                shape_mismatches[feat] = dataset_shapes

        assert len(shape_mismatches) == 0, f"Shape mismatch found in datasets: {shape_mismatches}."

        # Missing key report
        self.missing_keys = {}
        for dataset_index, dataset in enumerate(self._datasets):
            present_keys = set(dataset.features.keys())
            missing = all_keys - present_keys
            missing_info = {}

            for key in missing:
                ref_shape = next(iter(feature_shapes[key].values()))
                ref_dtype = next(iter(feature_dtypes[key].values()))
                missing_info[key] = {
                    "shape": ref_shape,
                    "dtype": ref_dtype
                }

            self.missing_keys[f"dataset_{dataset_index}"] = missing_info


class TestDatasetFeatureAlignment(unittest.TestCase):

    def test_all_aligned(self):
        ds1 = MockDataset({
            "feat_a": {"shape": (1, 2), "dtype": "float32"},
            "feat_b": {"shape": (3,), "dtype": "int"}
        })
        ds2 = MockDataset({
            "feat_a": {"shape": (1, 2), "dtype": "float32"},
            "feat_b": {"shape": (3,), "dtype": "int"}
        })
        manager = DatasetManager([ds1, ds2])
        manager._check_dataset_feature_alignment()
        self.assertEqual(manager.missing_keys, {
            "dataset_0": {},
            "dataset_1": {}
        })

    def test_shape_mismatch_raises(self):
        ds1 = MockDataset({
            "feat_a": {"shape": (1, 2), "dtype": "float32"}
        })
        ds2 = MockDataset({
            "feat_a": {"shape": (2, 2), "dtype": "float32"}  # mismatch
        })
        manager = DatasetManager([ds1, ds2])
        with self.assertRaises(AssertionError) as cm:
            manager._check_dataset_feature_alignment()
        self.assertIn("Shape mismatch", str(cm.exception))

    def test_missing_key_report(self):
        ds1 = MockDataset({
            "feat_a": {"shape": (1, 2), "dtype": "float32"},
            "feat_b": {"shape": (3,), "dtype": "int"}
        })
        ds2 = MockDataset({
            "feat_a": {"shape": (1, 2), "dtype": "float32"}
        })
        manager = DatasetManager([ds1, ds2])
        manager._check_dataset_feature_alignment()
        self.assertEqual(manager.missing_keys, {
            "dataset_0": {},
            "dataset_1": {
                "feat_b": {"shape": (3,), "dtype": "int"}
            }
        })

if __name__ == "__main__":
    unittest.main()