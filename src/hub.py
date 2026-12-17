"""Single-file Hugging Face Hub wrapper for datasets and models (Issue #23).

All Hugging Face upload/download operations in this project must go through
this module. Authentication is handled by ``huggingface_hub`` via
``hf auth login`` or the ``HF_TOKEN`` environment variable.

CLI usage:
    python -m src.hub pull-data
    python -m src.hub push-data -m "update cleaned dataset"
    python -m src.hub pull-model lstm
    python -m src.hub push-model lstm -m "best lstm checkpoint"
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from huggingface_hub import snapshot_download, upload_folder

DATASET_REPO = "pollutepredictiontw/pm25-dataset"
MODEL_REPO = "pollutepredictiontw/pm25-models"
VALID_MODELS = ("mlp", "lstm", "gru")
DEFAULT_PUSH_ALLOW_PATTERNS = [
    "README.md",
    "processed/*.parquet",
    "processed/scaler.pkl",
]


def _validate_repo_id(repo_id: str) -> None:
    if not repo_id or "<org>" in repo_id:
        raise ValueError(
            f"Invalid Hugging Face repo_id {repo_id!r}. "
            "Please replace '<org>' in src/hub.py with your HF organization name."
        )


def _validate_model_name(name: str) -> None:
    if name not in VALID_MODELS:
        raise ValueError(
            f"Unsupported model name {name!r}. Expected one of {VALID_MODELS}."
        )


def _has_local_files(directory: Path) -> bool:
    if not directory.is_dir():
        return False
    return any(p.is_file() and not p.name.startswith(".") for p in directory.rglob("*"))


def _deparquet_processed(processed_dir: Path, *, overwrite: bool = False) -> list[Path]:
    """Convert local ``processed/*.parquet`` files into parsed ``*.csv`` files."""
    if not processed_dir.is_dir():
        return []
    parquet_files = sorted(processed_dir.glob("*.parquet"))
    if not parquet_files:
        return []

    import pandas as pd

    written: list[Path] = []
    for pq_path in parquet_files:
        csv_path = pq_path.with_suffix(".csv")
        if csv_path.exists() and not overwrite:
            continue
        df = pd.read_parquet(pq_path)
        df.to_csv(csv_path, index=False, date_format="%Y-%m-%d %H:%M:%S")
        written.append(csv_path)
    return written


def _ensure_parquet_from_csv(processed_dir: Path) -> list[Path]:
    """Convert any local ``processed/*_clean.csv`` missing a ``.parquet`` pair."""
    if not processed_dir.is_dir():
        return []
    csv_files = sorted(processed_dir.glob("*_clean.csv"))
    missing_pairs = [p for p in csv_files if not p.with_suffix(".parquet").exists()]
    if not missing_pairs:
        return []

    import pandas as pd

    written: list[Path] = []
    for csv_path in missing_pairs:
        pq_path = csv_path.with_suffix(".parquet")
        df = pd.read_csv(csv_path, parse_dates=["time"])
        df.to_parquet(pq_path, index=False)
        written.append(pq_path)
    return written


def pull_data(
    local_dir: str = "data",
    *,
    force: bool = False,
    deparquet: bool = True,
) -> str:
    """Download Parquet dataset files from HF Hub to ``local_dir`` and de-parquet to CSV.

    If ``<local_dir>/processed`` already contains local files and ``force`` is
    False, skips re-downloading (still materializing CSVs from Parquet if needed).
    """
    target = Path(local_dir)
    if not force and _has_local_files(target / "processed"):
        if deparquet:
            _deparquet_processed(target / "processed", overwrite=False)
        return str(target)

    _validate_repo_id(DATASET_REPO)
    target.mkdir(parents=True, exist_ok=True)
    result = snapshot_download(
        repo_id=DATASET_REPO,
        repo_type="dataset",
        local_dir=str(target),
    )
    if deparquet:
        _deparquet_processed(target / "processed", overwrite=force)
    return result


def push_data(
    local_dir: str = "data",
    message: str = "",
    *,
    allow_patterns: list[str] | str | None = None,
    delete_patterns: list[str] | str | None = None,
) -> None:
    """Ensure local Parquet files exist and upload only Parquet + scaler + README to HF."""
    _validate_repo_id(DATASET_REPO)
    source = Path(local_dir)
    if not source.is_dir():
        raise FileNotFoundError(f"Data directory not found: {source}")

    _ensure_parquet_from_csv(source / "processed")

    kwargs: dict[str, object] = {
        "folder_path": str(source),
        "repo_id": DATASET_REPO,
        "repo_type": "dataset",
        "commit_message": message or "Update dataset",
        "allow_patterns": (
            allow_patterns if allow_patterns is not None else DEFAULT_PUSH_ALLOW_PATTERNS
        ),
    }
    if delete_patterns is not None:
        kwargs["delete_patterns"] = delete_patterns

    upload_folder(**kwargs)


def pull_model(name: str, local_dir: str = "models") -> str:
    """Download model weights and config for ``name`` (mlp/lstm/gru).

    If ``<local_dir>/<name>`` already contains local files, returns that path
    without re-downloading.
    """
    _validate_model_name(name)
    root = Path(local_dir)
    target = root / name
    if _has_local_files(target):
        return str(target)

    _validate_repo_id(MODEL_REPO)
    root.mkdir(parents=True, exist_ok=True)
    snapshot_download(
        repo_id=MODEL_REPO,
        repo_type="model",
        local_dir=str(root),
        allow_patterns=f"{name}/*",
    )
    return str(target)


def push_model(name: str, local_dir: str = "models", message: str = "") -> None:
    """Upload ``<local_dir>/<name>`` to the HF model repository."""
    _validate_model_name(name)
    _validate_repo_id(MODEL_REPO)
    source = Path(local_dir) / name
    if not source.is_dir():
        raise FileNotFoundError(f"Model directory not found: {source}")

    upload_folder(
        folder_path=str(source),
        path_in_repo=name,
        repo_id=MODEL_REPO,
        repo_type="model",
        commit_message=message or f"Update {name} model",
    )


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="python -m src.hub",
        description="Sync datasets and trained models with Hugging Face Hub.",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    p_pull_data = sub.add_parser("pull-data", help="Download dataset from HF Hub")
    p_pull_data.add_argument("--local-dir", default="data", help="Local data directory")
    p_pull_data.add_argument(
        "--force", action="store_true", help="Re-sync missing/updated files from HF Hub"
    )

    p_push_data = sub.add_parser("push-data", help="Upload dataset to HF Hub")
    p_push_data.add_argument("--local-dir", default="data", help="Local data directory")
    p_push_data.add_argument("-m", "--message", default="", help="HF commit message")
    p_push_data.add_argument(
        "--allow",
        nargs="+",
        default=None,
        help="Optional glob pattern(s) of files to upload",
    )
    p_push_data.add_argument(
        "--delete",
        nargs="+",
        default=None,
        help="Optional glob pattern(s) of remote files to delete",
    )

    p_pull_model = sub.add_parser("pull-model", help="Download a model from HF Hub")
    p_pull_model.add_argument("name", choices=VALID_MODELS, help="Model name")
    p_pull_model.add_argument(
        "--local-dir", default="models", help="Local models root directory"
    )

    p_push_model = sub.add_parser("push-model", help="Upload a model to HF Hub")
    p_push_model.add_argument("name", choices=VALID_MODELS, help="Model name")
    p_push_model.add_argument(
        "--local-dir", default="models", help="Local models root directory"
    )
    p_push_model.add_argument("-m", "--message", default="", help="HF commit message")

    return parser


def main(argv: list[str] | None = None) -> int:
    args = _build_parser().parse_args(argv)
    if args.command == "pull-data":
        path = pull_data(local_dir=args.local_dir, force=args.force)
        print(path)
    elif args.command == "push-data":
        push_data(
            local_dir=args.local_dir,
            message=args.message,
            allow_patterns=args.allow,
            delete_patterns=args.delete,
        )
    elif args.command == "pull-model":
        path = pull_model(name=args.name, local_dir=args.local_dir)
        print(path)
    elif args.command == "push-model":
        push_model(name=args.name, local_dir=args.local_dir, message=args.message)
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
