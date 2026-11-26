import json
import tempfile
import unittest
from contextlib import ExitStack
from pathlib import Path
from unittest.mock import patch

from src import clustering


class ClusteringArtifactFreshnessTests(unittest.TestCase):
    def test_artifacts_match_source_data_signature(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            data_files = [root / f"data_{index}.csv" for index in range(4)]
            for path in data_files:
                path.write_text("source", encoding="utf-8")

            model_dir = root / "models"
            model_dir.mkdir()
            artifact_paths = [root / "clustered.csv", root / "profiles.json"]
            artifact_paths.extend(
                model_dir / name for name in clustering._CLUSTERING_MODEL_FILES
            )
            for path in artifact_paths:
                path.write_text("artifact", encoding="utf-8")
            metadata_path = root / "metadata.json"

            replacements = {
                "COURSES_FILE": data_files[0],
                "USERS_FILE": data_files[1],
                "TRANSACTIONS_FILE": data_files[2],
                "TEACHERS_FILE": data_files[3],
                "MODELS_DIR": model_dir,
                "CLUSTERED_USERS_FILE": artifact_paths[0],
                "CLUSTER_SUMMARY_FILE": artifact_paths[1],
                "CLUSTERING_METADATA_FILE": metadata_path,
            }
            with ExitStack() as stack:
                for name, value in replacements.items():
                    stack.enter_context(patch.object(clustering, name, value))

                metadata_path.write_text(
                    json.dumps({"source_data": clustering._source_data_signature()}),
                    encoding="utf-8",
                )
                self.assertTrue(clustering.clustering_artifacts_are_current())

                data_files[0].write_text("changed source", encoding="utf-8")

                self.assertFalse(clustering.clustering_artifacts_are_current())


if __name__ == "__main__":
    unittest.main()
