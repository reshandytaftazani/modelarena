"""Fast unit tests for offline example dataset preparation and demo configs/guards."""

from __future__ import annotations

import io
import json
from pathlib import Path
from unittest.mock import patch
import zipfile

import pytest

from ml.contracts import FeatureType, ResourceLimits, TaskType
from ml.data.csv_io import validate_csv
from ml.evaluation.metrics import metric_direction
from ml.models.classical import model_families
from scripts import demo, fetch_examples


@pytest.mark.parametrize(
    (
        "dataset_key",
        "expected_task",
        "expected_target",
        "expected_metric",
        "expected_numeric_count",
        "expected_categorical_count",
        "expected_excluded",
    ),
    [
        ("breast-cancer", TaskType.BINARY_CLASSIFICATION, "target", "f1", 30, 0, ()),
        ("california-housing", TaskType.REGRESSION, "MedHouseVal", "rmse", 8, 0, ()),
        (
            "bank-marketing",
            TaskType.BINARY_CLASSIFICATION,
            "y",
            "average_precision",
            6,
            9,
            ("duration",),
        ),
    ],
)
def test_frozen_demo_configs_match_repo_contracts(
    dataset_key: str,
    expected_task: TaskType,
    expected_target: str,
    expected_metric: str,
    expected_numeric_count: int,
    expected_categorical_count: int,
    expected_excluded: tuple[str, ...],
) -> None:
    config_path = demo.DEFAULT_CONFIGS[dataset_key]
    assert config_path.is_file()

    cfg, dataset_cfg = demo.load_demo_config(config_path)

    assert cfg["dataset_key"] == dataset_key
    assert dataset_cfg.task == expected_task
    assert dataset_cfg.target == expected_target
    numeric_cols = [c for c in dataset_cfg.features.columns if c.dtype == FeatureType.NUMERIC]
    categorical_cols = [c for c in dataset_cfg.features.columns if c.dtype == FeatureType.CATEGORICAL]
    assert len(numeric_cols) == expected_numeric_count
    assert len(categorical_cols) == expected_categorical_count
    assert len(dataset_cfg.features.columns) == expected_numeric_count + expected_categorical_count
    assert tuple(cfg.get("excluded_columns", ())) == expected_excluded
    selected_names = {c.name for c in dataset_cfg.features.columns}
    for excluded in expected_excluded:
        assert excluded not in selected_names
        assert excluded != dataset_cfg.target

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


def _make_nested_bank_zip(csv_text: str) -> bytes:
    inner_buf = io.BytesIO()
    with zipfile.ZipFile(inner_buf, "w", compression=zipfile.ZIP_DEFLATED) as inner:
        inner.writestr("bank-full.csv", csv_text.encode("utf-8"))
    outer_buf = io.BytesIO()
    with zipfile.ZipFile(outer_buf, "w", compression=zipfile.ZIP_DEFLATED) as outer:
        outer.writestr("bank.zip", inner_buf.getvalue())
    return outer_buf.getvalue()


class _FakeHttpResponse:
    def __init__(self, payload: bytes) -> None:
        self._stream = io.BytesIO(payload)

    def read(self, size: int = -1) -> bytes:
        return self._stream.read(size)

    def __enter__(self) -> "_FakeHttpResponse":
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        return None


def test_load_demo_config_rejects_excluded_column_overlap(tmp_path: Path) -> None:
    base_cfg = json.loads(demo.DEFAULT_CONFIGS["bank-marketing"].read_text(encoding="utf-8"))

    # Including an excluded column in features must fail closed.
    bad_feature_cfg = {
        **base_cfg,
        "features": [*base_cfg["features"], {"name": "duration", "dtype": "numeric"}],
    }
    bad_feature_path = tmp_path / "bad_feature.json"
    bad_feature_path.write_text(json.dumps(bad_feature_cfg), encoding="utf-8")
    with pytest.raises(ValueError, match="excluded_columns"):
        demo.load_demo_config(bad_feature_path)

    # Listing target_column inside excluded_columns must fail closed.
    bad_target_cfg = {**base_cfg, "excluded_columns": ["duration", "y"]}
    bad_target_path = tmp_path / "bad_target.json"
    bad_target_path.write_text(json.dumps(bad_target_cfg), encoding="utf-8")
    with pytest.raises(ValueError, match="excluded_columns"):
        demo.load_demo_config(bad_target_path)


def test_fetch_examples_refuses_bank_marketing_without_accept_download(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    cache_dir = tmp_path / "examples"

    with patch(
        "urllib.request.urlopen",
        side_effect=AssertionError("Network download must never be attempted without --accept-download"),
    ):
        with pytest.raises(fetch_examples.DownloadConsentRequiredError, match="--accept-download"):
            fetch_examples.prepare_example_dataset(
                "bank-marketing",
                cache_dir=cache_dir,
                accept_download=False,
            )

        exit_code = fetch_examples.main([
            "--dataset", "bank-marketing",
            "--cache-dir", str(cache_dir),
        ])

    assert exit_code == 2
    stderr = capsys.readouterr().err
    assert "--accept-download" in stderr
    assert not (cache_dir / "bank_marketing.csv").exists()


def test_fetch_examples_extracts_nested_uci_bank_marketing_zip_and_verifies_cache(
    tmp_path: Path,
) -> None:
    cache_dir = tmp_path / "examples"
    sample_semicolon_csv = (
        '"age";"job";"marital";"education";"default";"balance";"housing";"loan";'
        '"contact";"day";"month";"duration";"campaign";"pdays";"previous";"poutcome";"y"\n'
        '58;"management";"married";"tertiary";"no";2143;"yes";"no";"unknown";5;"may";261;1;-1;0;"unknown";"no"\n'
        '44;"technician";"single";"secondary";"no";29;"yes";"no";"cellular";15;"jun";340;2;120;1;"success";"yes"\n'
    )
    archive_bytes = _make_nested_bank_zip(sample_semicolon_csv)
    seen_urls: list[str] = []

    def fake_urlopen(request, timeout=None):
        url = request.full_url if hasattr(request, "full_url") else str(request)
        seen_urls.append(url)
        return _FakeHttpResponse(archive_bytes)

    with patch("urllib.request.urlopen", side_effect=fake_urlopen):
        first = fetch_examples.prepare_example_dataset(
            "bank-marketing",
            cache_dir=cache_dir,
            accept_download=True,
        )

    assert len(seen_urls) == 1
    assert seen_urls[0].startswith("https://archive.ics.uci.edu/")
    assert first["status"] == "prepared"
    assert first["downloaded"] is True

    csv_path = Path(first["csv_path"])
    manifest_path = Path(first["manifest_path"])
    assert csv_path == (cache_dir / "bank_marketing.csv").resolve()
    assert manifest_path == (cache_dir / "bank_marketing.manifest.json").resolve()

    verified_csv, manifest = fetch_examples.verify_cached_example("bank-marketing", cache_dir)
    assert verified_csv == csv_path
    assert manifest["dataset_key"] == "bank-marketing"
    assert manifest["row_count"] == 2
    assert manifest["column_count"] == 17
    assert "duration" in manifest["columns"]
    assert manifest["sklearn_data_home"] is None

    parsed = validate_csv(csv_path, ResourceLimits(), expected_root=cache_dir.resolve())
    assert parsed.raw_sha256 == manifest["raw_sha256"]
    assert parsed.canonical_sha256 == manifest["canonical_sha256"]
    assert parsed.rows[0][1] == "management"
    assert parsed.rows[0][11] == "261"
    assert parsed.rows[1][16] == "yes"

    # Re-running without --force uses the verified offline cache without hitting the network.
    with patch(
        "urllib.request.urlopen",
        side_effect=AssertionError("Cached bank-marketing must not download again"),
    ):
        second = fetch_examples.prepare_example_dataset(
            "bank-marketing",
            cache_dir=cache_dir,
            accept_download=False,
        )
    assert second["status"] == "cached"
    assert second["downloaded"] is False
    assert second["manifest"]["raw_sha256"] == manifest["raw_sha256"]

    # Unexpected header in remote archive is rejected before writing cache.
    bad_dir = tmp_path / "bad_header"
    bad_archive = _make_nested_bank_zip("col_a;col_b\n1;2\n")
    with patch("urllib.request.urlopen", return_value=_FakeHttpResponse(bad_archive)):
        with pytest.raises(ValueError, match="header"):
            fetch_examples.prepare_example_dataset(
                "bank-marketing",
                cache_dir=bad_dir,
                accept_download=True,
            )
    assert not (bad_dir / "bank_marketing.csv").exists()


def test_demo_refuses_missing_bank_marketing_cache_without_download_or_training(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    cache_dir = tmp_path / "empty_cache"
    app_home = tmp_path / "demo_home"

    with patch(
        "urllib.request.urlopen",
        side_effect=AssertionError("demo.py must never initiate network downloads"),
    ):
        with pytest.raises(demo.OfflineDatasetMissingError, match="scripts.fetch_examples"):
            demo.run_demo(
                "bank-marketing",
                cache_dir=cache_dir,
                app_home=app_home,
            )

        exit_code = demo.main([
            "--dataset", "bank-marketing",
            "--cache-dir", str(cache_dir),
            "--app-home", str(app_home),
        ])

    assert exit_code == 2
    stderr = capsys.readouterr().err
    assert "scripts.fetch_examples" in stderr
    assert "--accept-download" in stderr
    assert not app_home.exists()


def test_demo_rejects_bank_marketing_csv_missing_declared_excluded_column(tmp_path: Path) -> None:
    cache_dir = tmp_path / "cache"
    cache_dir.mkdir(parents=True, exist_ok=True)
    # Valid CSV with the 15 features + target 'y', but missing 'duration'.
    csv_without_duration = cache_dir / "bank_marketing.csv"
    header = "age,job,marital,education,default,balance,housing,loan,contact,day,month,campaign,pdays,previous,poutcome,y\n"
    row_no = "35,admin.,married,secondary,no,500,yes,no,cellular,10,may,1,-1,0,unknown,no\n"
    row_yes = "42,technician,single,tertiary,no,1200,no,no,cellular,12,jun,2,90,1,success,yes\n"
    csv_without_duration.write_text(header + row_no * 10 + row_yes * 10, encoding="utf-8")

    with pytest.raises(ValueError, match="duration"):
        demo.run_demo(
            "bank-marketing",
            cache_dir=cache_dir,
            app_home=tmp_path / "app_home",
        )
