import importlib
from importlib.machinery import PathFinder
from pathlib import Path

import pytest


@pytest.mark.parametrize(("package", "name"), [
    ("data_preparation", "prepare_piatlas"),
    ("data_preparation", "finalize_piatlas_split"),
    ("data_preparation", "cross_dataset_overlap"),
    ("interpretability", "integrated_gradients"),
    ("interpretability", "validate_integrated_gradients"),
    ("interpretability", "binary_ig_evaluation"),
    ("evaluation", "evidence_alignment"),
    ("evaluation", "faithfulness"),
    ("evaluation", "end_to_end_evaluation"),
    ("reporting", "verify_experiments"),
    ("reporting", "representative_heatmaps"),
])
def test_legacy_path_aliases_canonical_module(package, name):
    canonical = importlib.import_module(f"src.{package}.{name}")
    assert importlib.import_module(f"src.{name}") is canonical
    if name != "integrated_gradients":
        assert callable(canonical.main)


def test_direct_scripts_do_not_shadow_hugging_face_datasets():
    src = Path(__file__).resolve().parents[1] / "src"
    local = PathFinder.find_spec("datasets", [str(src)])
    assert local is None or local.loader is None
