"""Explicit opt-in preparation of offline example datasets for ModelArena.

This script prepares deterministic local CSV exports and SHA-256 manifests under
gitignored ``data/examples/`` (or a custom ``--cache-dir``). For California
Housing, it also populates scikit-learn's default ``data_home`` cache so both
``scripts/demo.py`` and ``scripts/benchmark.py`` can run completely offline
without a second download.

Network downloads are NEVER performed automatically: remote example datasets
(``california-housing`` and ``bank-marketing``) require explicit
``--accept-download`` consent when not already cached.
"""

from __future__ import annotations

import argparse
import csv
from datetime import datetime, timezone
import io
import json
import os
from pathlib import Path
import sys
from typing import Any
import urllib.request
import zipfile

from ml.contracts import ResourceLimits
from ml.data.csv_io import validate_csv
from ml.tracking.manifest import file_digest

REPO_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_CACHE_DIR = REPO_ROOT / "data" / "examples"

BANK_MARKETING_URL = "https://archive.ics.uci.edu/static/public/222/bank+marketing.zip"
BANK_MARKETING_COLUMNS: tuple[str, ...] = (
    "age",
    "job",
    "marital",
    "education",
    "default",
    "balance",
    "housing",
    "loan",
    "contact",
    "day",
    "month",
    "duration",
    "campaign",
    "pdays",
    "previous",
    "poutcome",
    "y",
)
_MAX_REMOTE_BYTES = 20_000_000

DATASET_SPECS: dict[str, dict[str, Any]] = {
    "breast-cancer": {
        "csv_filename": "breast_cancer.csv",
        "manifest_filename": "breast_cancer.manifest.json",
        "source": "sklearn.datasets.load_breast_cancer",
        "requires_download": False,
    },
    "california-housing": {
        "csv_filename": "california_housing.csv",
        "manifest_filename": "california_housing.manifest.json",
        "source": "sklearn.datasets.fetch_california_housing",
        "requires_download": True,
    },
    "bank-marketing": {
        "csv_filename": "bank_marketing.csv",
        "manifest_filename": "bank_marketing.manifest.json",
        "source": f"{BANK_MARKETING_URL}#bank.zip/bank-full.csv",
        "requires_download": True,
    },
}


class DownloadConsentRequiredError(RuntimeError):
    """Raised when an uncached remote dataset is requested without opt-in consent."""


def _atomic_write_text(path: Path, text: str) -> None:
    tmp_path = path.parent / f".tmp-{path.name}.{os.getpid()}"
    try:
        with tmp_path.open("w", encoding="utf-8", newline="\n") as handle:
            handle.write(text)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(tmp_path, path)
    finally:
        tmp_path.unlink(missing_ok=True)


def verify_cached_example(dataset: str, cache_dir: Path = DEFAULT_CACHE_DIR) -> tuple[Path, dict[str, Any]]:
    """Verify that a cached example CSV and its SHA-256 manifest exist and match."""
    if dataset not in DATASET_SPECS:
        raise ValueError(f"Unsupported example dataset: {dataset}")
    spec = DATASET_SPECS[dataset]
    resolved_dir = Path(cache_dir).resolve()
    csv_path = resolved_dir / spec["csv_filename"]
    manifest_path = resolved_dir / spec["manifest_filename"]
    if not csv_path.is_file() or csv_path.is_symlink():
        raise FileNotFoundError(f"Cached CSV not found: {csv_path}")
    if not manifest_path.is_file() or manifest_path.is_symlink():
        raise FileNotFoundError(f"Cached manifest not found: {manifest_path}")
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    if manifest.get("schema_version") != 1 or manifest.get("dataset_key") != dataset:
        raise ValueError(f"Invalid manifest metadata for {dataset}")
    expected_sha = manifest.get("raw_sha256")
    actual_sha = file_digest(csv_path)
    if not expected_sha or actual_sha != expected_sha:
        raise ValueError(f"Cached CSV SHA-256 mismatch for {dataset}")
    return csv_path, manifest


def _load_california_housing_frame(
    *,
    accept_download: bool,
    sklearn_data_home: Path | None,
) -> tuple[Any, str, bool]:
    from sklearn.datasets import fetch_california_housing, get_data_home

    data_home_arg = None if sklearn_data_home is None else str(Path(sklearn_data_home).resolve())
    resolved_home = str(Path(get_data_home(data_home=data_home_arg)).resolve())
    try:
        bunch = fetch_california_housing(
            data_home=data_home_arg,
            download_if_missing=False,
            as_frame=True,
        )
        return bunch.frame.copy(), resolved_home, False
    except OSError:
        if not accept_download:
            raise DownloadConsentRequiredError(
                "California Housing is not cached locally and automatic downloads are disabled. "
                "Re-run with explicit opt-in consent:\n"
                "  uv run --locked python -m scripts.fetch_examples --dataset california-housing --accept-download"
            ) from None
        bunch = fetch_california_housing(
            data_home=data_home_arg,
            download_if_missing=True,
            as_frame=True,
        )
        return bunch.frame.copy(), resolved_home, True


def _read_bounded(stream: Any, limit: int, label: str) -> bytes:
    chunks: list[bytes] = []
    total = 0
    while True:
        chunk = stream.read(min(65536, limit - total + 1))
        if not chunk:
            break
        total += len(chunk)
        if total > limit:
            raise ValueError(f"{label} exceeds the {limit}-byte limit")
        chunks.append(chunk)
    return b"".join(chunks)


def _load_bank_marketing_csv_text(*, accept_download: bool) -> tuple[str, bool]:
    if not accept_download:
        raise DownloadConsentRequiredError(
            "UCI Bank Marketing is not cached locally and automatic downloads are disabled. "
            "Re-run with explicit opt-in consent:\n"
            "  uv run --locked python -m scripts.fetch_examples --dataset bank-marketing --accept-download"
        )
    if not BANK_MARKETING_URL.startswith("https://"):
        raise ValueError("Remote dataset URL must use HTTPS")

    request = urllib.request.Request(
        BANK_MARKETING_URL,
        headers={"User-Agent": "ModelArena/0.2 (+local-offline-cache)"},
    )
    with urllib.request.urlopen(request, timeout=60) as response:
        outer_bytes = _read_bounded(response, _MAX_REMOTE_BYTES, "UCI Bank Marketing archive")

    with zipfile.ZipFile(io.BytesIO(outer_bytes)) as outer_zip:
        if "bank.zip" not in outer_zip.namelist():
            raise ValueError("UCI Bank Marketing archive is missing bank.zip")
        with outer_zip.open("bank.zip") as inner_entry:
            inner_bytes = _read_bounded(inner_entry, _MAX_REMOTE_BYTES, "bank.zip")

    with zipfile.ZipFile(io.BytesIO(inner_bytes)) as inner_zip:
        if "bank-full.csv" not in inner_zip.namelist():
            raise ValueError("UCI Bank Marketing bank.zip is missing bank-full.csv")
        with inner_zip.open("bank-full.csv") as csv_entry:
            raw_csv_bytes = _read_bounded(csv_entry, _MAX_REMOTE_BYTES, "bank-full.csv")

    raw_text = raw_csv_bytes.decode("utf-8")
    reader = csv.reader(io.StringIO(raw_text), delimiter=";", strict=True)
    header = next(reader, None)
    if header != list(BANK_MARKETING_COLUMNS):
        raise ValueError("Unexpected UCI Bank Marketing CSV header")

    out_buf = io.StringIO()
    writer = csv.writer(out_buf, delimiter=",", lineterminator="\n")
    writer.writerow(BANK_MARKETING_COLUMNS)
    row_count = 0
    for row in reader:
        if len(row) != len(BANK_MARKETING_COLUMNS):
            raise ValueError(f"Unexpected column count in UCI Bank Marketing row {row_count + 1}")
        writer.writerow(row)
        row_count += 1
    if row_count == 0:
        raise ValueError("UCI Bank Marketing CSV contains no data rows")
    return out_buf.getvalue(), True


def prepare_example_dataset(
    dataset: str,
    *,
    cache_dir: Path = DEFAULT_CACHE_DIR,
    accept_download: bool = False,
    force: bool = False,
    sklearn_data_home: Path | None = None,
) -> dict[str, Any]:
    """Export an example dataset as a deterministic CSV + SHA-256 manifest."""
    if dataset not in DATASET_SPECS:
        raise ValueError(f"Unsupported example dataset: {dataset}")
    spec = DATASET_SPECS[dataset]
    resolved_dir = Path(cache_dir).resolve()
    resolved_dir.mkdir(parents=True, exist_ok=True)
    csv_path = resolved_dir / spec["csv_filename"]
    manifest_path = resolved_dir / spec["manifest_filename"]

    if not force and csv_path.is_file() and manifest_path.is_file():
        verified_csv, manifest = verify_cached_example(dataset, resolved_dir)
        downloaded = False
        if dataset == "california-housing" and accept_download:
            # Also ensure sklearn's data_home cache is populated for scripts/benchmark.py.
            _, resolved_home, downloaded = _load_california_housing_frame(
                accept_download=True,
                sklearn_data_home=sklearn_data_home,
            )
            if manifest.get("sklearn_data_home") != resolved_home:
                manifest = {**manifest, "sklearn_data_home": resolved_home}
                _atomic_write_text(
                    manifest_path,
                    json.dumps(manifest, indent=2, sort_keys=True, allow_nan=False) + "\n",
                )
        return {
            "status": "cached",
            "downloaded": downloaded,
            "csv_path": str(verified_csv),
            "manifest_path": str(manifest_path),
            "manifest": manifest,
        }

    if dataset == "breast-cancer":
        from sklearn.datasets import load_breast_cancer

        bunch = load_breast_cancer(as_frame=True)
        frame = bunch.frame.copy()
        frame["target"] = frame["target"].astype(int)
        csv_text = frame.to_csv(index=False, lineterminator="\n")
        resolved_sklearn_home: str | None = None
        downloaded = False
    elif dataset == "california-housing":
        frame, resolved_sklearn_home, downloaded = _load_california_housing_frame(
            accept_download=accept_download,
            sklearn_data_home=sklearn_data_home,
        )
        csv_text = frame.to_csv(index=False, lineterminator="\n")
    else:
        csv_text, downloaded = _load_bank_marketing_csv_text(accept_download=accept_download)
        resolved_sklearn_home = None

    _atomic_write_text(csv_path, csv_text)

    parsed = validate_csv(csv_path, ResourceLimits(), expected_root=resolved_dir)
    manifest: dict[str, Any] = {
        "schema_version": 1,
        "dataset_key": dataset,
        "source": spec["source"],
        "csv_filename": spec["csv_filename"],
        "raw_sha256": parsed.raw_sha256,
        "canonical_sha256": parsed.canonical_sha256,
        "parse_policy_version": parsed.parse_policy_version,
        "row_count": parsed.row_count,
        "column_count": len(parsed.columns),
        "columns": list(parsed.columns),
        "byte_count": parsed.byte_count,
        "sklearn_data_home": resolved_sklearn_home,
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
    }
    _atomic_write_text(
        manifest_path,
        json.dumps(manifest, indent=2, sort_keys=True, allow_nan=False) + "\n",
    )

    return {
        "status": "prepared",
        "downloaded": downloaded,
        "csv_path": str(csv_path),
        "manifest_path": str(manifest_path),
        "manifest": manifest,
    }


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--dataset",
        required=True,
        choices=sorted(DATASET_SPECS.keys()),
        help="Named example dataset to prepare offline.",
    )
    parser.add_argument(
        "--accept-download",
        action="store_true",
        default=False,
        help="Explicit opt-in consent to download a remote example dataset once if not cached.",
    )
    parser.add_argument(
        "--cache-dir",
        type=Path,
        default=DEFAULT_CACHE_DIR,
        help="Local directory for exported CSVs and SHA-256 manifests (default: data/examples).",
    )
    parser.add_argument(
        "--sklearn-data-home",
        type=Path,
        default=None,
        help="Optional scikit-learn data_home override (default: sklearn.datasets.get_data_home()).",
    )
    parser.add_argument(
        "--force",
        action="store_true",
        default=False,
        help="Re-export CSV and manifest even when already cached.",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    try:
        result = prepare_example_dataset(
            args.dataset,
            cache_dir=args.cache_dir,
            accept_download=args.accept_download,
            force=args.force,
            sklearn_data_home=args.sklearn_data_home,
        )
    except DownloadConsentRequiredError as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 2
    except Exception as exc:
        print(f"ERROR: Failed to prepare dataset '{args.dataset}': {exc}", file=sys.stderr)
        return 1
    print(json.dumps(result, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
