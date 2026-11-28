"""Unsupported research designs must fail before computation or artifact writes."""
from copy import deepcopy
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase

import pandas as pd

from src.configuration import FIXED_ANALYSIS_SETTINGS, validate_analysis_plan
from src.data_analysis import load_data
from src.evaluation import evaluate_ranking
from src.modeling import fit_tlearner, tune_on_validation
from src.project import run_project


ROOT = Path(__file__).resolve().parents[1]


class ConfigurationTests(TestCase):
    def setUp(self):
        self.plan = json.loads((ROOT / "config/analysis_plan.json").read_text(encoding="utf-8"))

    def test_current_plan_is_supported(self):
        validate_analysis_plan(self.plan)

    def test_all_fixed_method_fields_reject_unsupported_values(self):
        for key in FIXED_ANALYSIS_SETTINGS:
            with self.subTest(key=key):
                changed = deepcopy(self.plan)
                changed[key] = None
                with self.assertRaisesRegex(ValueError, key):
                    validate_analysis_plan(changed)

    def test_public_operations_reject_changed_method_selectors(self):
        empty = pd.DataFrame()
        for key, value in [("confidence_level", 0.8), ("qini_negative_effect", False), ("outcome", "conversion")]:
            changed = deepcopy(self.plan)
            changed[key] = value
            operations = [
                lambda: load_data(ROOT, changed),
                lambda: fit_tlearner(empty, changed, {"max_depth": 6, "min_samples_leaf": 50}),
                lambda: tune_on_validation(empty, empty, changed),
                lambda: evaluate_ranking(empty, changed),
            ]
            for index, operation in enumerate(operations):
                with self.subTest(key=key, operation=index):
                    with self.assertRaisesRegex(ValueError, key):
                        operation()

    def test_invalid_plan_does_not_overwrite_completed_manifest(self):
        with TemporaryDirectory(prefix="hillstrom_config_test_") as directory:
            root = Path(directory)
            (root / "config").mkdir()
            (root / "results/metadata").mkdir(parents=True)
            changed = deepcopy(self.plan)
            changed["confidence_level"] = 0.8
            (root / "config/analysis_plan.json").write_text(json.dumps(changed), encoding="utf-8")
            manifest_path = root / "results/metadata/run_manifest.json"
            original = '{"complete": true, "input_fingerprint": "previous"}'
            manifest_path.write_text(original, encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "confidence_level"):
                run_project(root)
            self.assertEqual(manifest_path.read_text(encoding="utf-8"), original)
