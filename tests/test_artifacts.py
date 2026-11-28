"""Saved analyses must reject changed inputs or missing result artifacts."""
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase
from unittest.mock import patch
import json

from src.project import read_results


class ArtifactTests(TestCase):
    def test_changed_analysis_code_invalidates_saved_results(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            (root / "results/metadata").mkdir(parents=True)
            manifest = {"complete": True, "input_fingerprint": "original", "output_hashes": {}}
            (root / "results/metadata/run_manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
            with patch("src.project.input_fingerprint", return_value=("changed", {})):
                with self.assertRaisesRegex(ValueError, "Inputs or analysis code changed"):
                    read_results(root)

    def test_missing_prediction_file_invalidates_saved_results(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            (root / "results/metadata").mkdir(parents=True)
            manifest = {"complete": True, "input_fingerprint": "same",
                        "output_hashes": {"results/predictions/test_predictions.csv": "expected"}}
            (root / "results/metadata/run_manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
            with patch("src.project.input_fingerprint", return_value=("same", {})):
                with self.assertRaisesRegex(ValueError, "Missing or changed artifact"):
                    read_results(root)
