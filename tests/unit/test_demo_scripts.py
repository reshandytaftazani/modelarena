"""Fast unit tests for offline example dataset preparation and demo configs/guards."""

from __future__ import annotations

from pathlib import Path
from unittest.mock import patch

import pytest

from ml.contracts import FeatureType, ResourceLimits, TaskType
from ml.data.csv_io import validate_csv
from ml.evaluation.metrics import metric_direction
from ml.models.classical import model_families
from scripts import demo, fetch_examples


@pytest.mark.parametrize(
    ("dataset_key", "expected_task", "expected_target", "expected_metric", "expected_feature_count"),
    [
        ("breast-cancer", TaskType.BINARY_CLASSIFICATION, "target", "f1", 30),
        ("california-housing", TaskType.REGRESSION, "MedHouseVal", "rmse", 8),
    ],
)
def test_frozen_demo_configs_match_repo_contracts(
    dataset_key: str,
    expected_task: TaskType,
    expected_target: str,
    expected_metric: str,
    expected_feature_count: int,
) -> None:
    config_path = demo.DEFAULT_CONFIGS[dataset_key]
    assert config_path.is_file()

    cfg, dataset_cfg = demo.load_demo_config(config_path)

    assert cfg["dataset_key"] == dataset_key
    assert dataset_cfg.task == expected_task
    assert dataset_cfg.target == expected_target
    assert len(dataset_cfg.features.columns) == expected_feature_count
    assert all(col.dtype == FeatureType.NUMERIC for col in dataset_cfg.features.columns)

    assert cfg["primary_metric"] == expected_metric
    assert cfg["metric_direction"] == metric_direction(expected_task, expected_metric)
    assert tuple(cfg["model_families"]) == model_families(expected_task)
    assert len(cfg["model_families"]) == 5

    assert cfg["holdout_fraction"] == 0.2
    assert cfg["cv_folds"] == 5
    assert cfg["split_seed"] == 42
    assert cfg["model_seed"] == 42

    mlp = cfg["mlp_baseline"]
    assert mlp["hidden_dims"] == [64, 32]
    assert mlp["activation"] == "ReLU"
    assert mlp["optimizer"] == "Adam"
    assert mlp["learning_rate"] == 0.001
    assert mlp["batch_size"] == 32
    assert mlp["early_stopping_patience"] == 10
    assert mlp["max_epochs"] == 100

    policy = cfg["resource_policy"]
    assert policy["compute_threads"] == 4
    assert policy["memory_limit_gib"] == 4
    assert policy["child_rss_bytes"] == 4 * 1024**3
    assert policy["resource_policy_status"] == "provisional"
    # Confirm config values are accepted by production ResourceLimits contract.
    limits = ResourceLimits(
        compute_threads=policy["compute_threads"],
        child_rss_bytes=policy["child_rss_bytes"],
        max_epochs=mlp["max_epochs"],
    )
    assert limits.compute_threads == 4


def test_fetch_examples_refuses_california_housing_without_accept_download(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    cache_dir = tmp_path / "examples"
    sklearn_home = tmp_path / "empty_sklearn_data"
    calls: list[bool] = []

    def fake_fetch(*, data_home=None, download_if_missing=True, as_frame=False):
        calls.append(bool(download_if_missing))
        if not download_if_missing:
            raise OSError("Data not found and `download_if_missing` is False")
        raise AssertionError("Network download must never be attempted without --accept-download")

    with patch("sklearn.datasets.fetch_california_housing", side_effect=fake_fetch):
        with pytest.raises(fetch_examples.DownloadConsentRequiredError, match="--accept-download"):
            fetch_examples.prepare_example_dataset(
                "california-housing",
                cache_dir=cache_dir,
                accept_download=False,
                sklearn_data_home=sklearn_home,
            )

        exit_code = fetch_examples.main([
            "--dataset", "california-housing",
            "--cache-dir", str(cache_dir),
            "--sklearn-data-home", str(sklearn_home),
        ])

    assert exit_code == 2
    assert calls == [False, False]
    stderr = capsys.readouterr().err
    assert "--accept-download" in stderr
    assert not (cache_dir / "california_housing.csv").exists()


def test_fetch_examples_exports_offline_breast_cancer_csv_and_manifest(tmp_path: Path) -> None:
    cache_dir = tmp_path / "examples"

    first = fetch_examples.prepare_example_dataset("breast-cancer", cache_dir=cache_dir)
    assert first["status"] == "prepared"
    assert first["downloaded"] is False

    csv_path = Path(first["csv_path"])
    manifest_path = Path(first["manifest_path"])
    assert csv_path == (cache_dir / "breast_cancer.csv").resolve()
    assert manifest_path == (cache_dir / "breast_cancer.manifest.json").resolve()
    assert csv_path.is_file()
    assert manifest_path.is_file()

    verified_csv, manifest = fetch_examples.verify_cached_example("breast-cancer", cache_dir)
    assert verified_csv == csv_path
    assert manifest["dataset_key"] == "breast-cancer"
    assert manifest["row_count"] == 569
    assert manifest["column_count"] == 31

    parsed = validate_csv(csv_path, ResourceLimits(), expected_root=cache_dir.resolve())
    assert parsed.raw_sha256 == manifest["raw_sha256"]
    assert parsed.canonical_sha256 == manifest["canonical_sha256"]

    cfg, dataset_cfg = demo.load_demo_config(demo.DEFAULT_CONFIGS["breast-cancer"])
    expected_columns = [col.name for col in dataset_cfg.features.columns] + [cfg["target_column"]]
    assert list(parsed.columns) == expected_columns

    # Re-running without --force reuses the verified cache cleanly.
    second = fetch_examples.prepare_example_dataset("breast-cancer", cache_dir=cache_dir)
    assert second["status"] == "cached"
    assert second["manifest"]["raw_sha256"] == manifest["raw_sha256"]

    # Tampering with cached CSV is detected by SHA-256 verification.
    csv_path.write_text(csv_path.read_text(encoding="utf-8") + "\n", encoding="utf-8")
    with pytest.raises(ValueError, match="SHA-256 mismatch"):
        fetch_examples.verify_cached_example("breast-cancer", cache_dir)


def test_demo_refuses_missing_california_housing_cache_without_download_or_training(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    cache_dir = tmp_path / "empty_cache"
    app_home = tmp_path / "demo_home"

    with patch(
        "sklearn.datasets.fetch_california_housing",
        side_effect=AssertionError("demo.py must never call fetch_california_housing"),
    ):
        with pytest.raises(demo.OfflineDatasetMissingError, match="scripts.fetch_examples"):
            demo.run_demo(
                "california-housing",
                cache_dir=cache_dir,
                app_home=app_home,
            )

        exit_code = demo.main([
            "--dataset", "california-housing",
            "--cache-dir", str(cache_dir),
            "--app-home", str(app_home),
        ])

    assert exit_code == 2
    stderr = capsys.readouterr().err
    assert "scripts.fetch_examples" in stderr
    assert "--accept-download" in stderr
    assert not app_home.exists()
