"""Unit tests for src/hub.py (offline, mocking huggingface_hub calls)."""

from __future__ import annotations

from pathlib import Path
from unittest.mock import MagicMock

import pytest

from src import hub


def test_pull_data_skips_download_when_local_files_exist(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    data_dir = tmp_path / "data"
    (data_dir / "processed").mkdir(parents=True)
    (data_dir / "processed" / "clean.csv").write_text("a,b\n1,2\n", encoding="utf-8")

    mock_dl = MagicMock()
    monkeypatch.setattr(hub, "snapshot_download", mock_dl)

    result = hub.pull_data(local_dir=str(data_dir))
    assert result == str(data_dir)
    mock_dl.assert_not_called()


def test_pull_data_downloads_when_only_raw_exists(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    data_dir = tmp_path / "data"
    (data_dir / "raw").mkdir(parents=True)
    (data_dir / "raw" / "AQX_P_15_2024_01.csv").write_text("a,b\n1,2\n", encoding="utf-8")

    monkeypatch.setattr(hub, "DATASET_REPO", "my-org/pm25-dataset")
    mock_dl = MagicMock(return_value=str(data_dir))
    monkeypatch.setattr(hub, "snapshot_download", mock_dl)

    result = hub.pull_data(local_dir=str(data_dir))
    assert result == str(data_dir)
    mock_dl.assert_called_once_with(
        repo_id="my-org/pm25-dataset",
        repo_type="dataset",
        local_dir=str(data_dir),
    )


def test_pull_data_downloads_when_empty(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    data_dir = tmp_path / "data"
    monkeypatch.setattr(hub, "DATASET_REPO", "my-org/pm25-dataset")
    mock_dl = MagicMock(return_value=str(data_dir))
    monkeypatch.setattr(hub, "snapshot_download", mock_dl)

    result = hub.pull_data(local_dir=str(data_dir))
    assert result == str(data_dir)
    mock_dl.assert_called_once_with(
        repo_id="my-org/pm25-dataset",
        repo_type="dataset",
        local_dir=str(data_dir),
    )


def test_pull_model_downloads_only_named_subdir(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    models_dir = tmp_path / "models"
    monkeypatch.setattr(hub, "MODEL_REPO", "my-org/pm25-models")
    mock_dl = MagicMock()
    monkeypatch.setattr(hub, "snapshot_download", mock_dl)

    result = hub.pull_model("lstm", local_dir=str(models_dir))
    assert result == str(models_dir / "lstm")
    mock_dl.assert_called_once_with(
        repo_id="my-org/pm25-models",
        repo_type="model",
        local_dir=str(models_dir),
        allow_patterns="lstm/*",
    )


def test_push_model_uploads_subdir(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    models_dir = tmp_path / "models"
    (models_dir / "gru").mkdir(parents=True)
    (models_dir / "gru" / "config.json").write_text("{}", encoding="utf-8")

    monkeypatch.setattr(hub, "MODEL_REPO", "my-org/pm25-models")
    mock_up = MagicMock()
    monkeypatch.setattr(hub, "upload_folder", mock_up)

    hub.push_model("gru", local_dir=str(models_dir), message="add gru")
    mock_up.assert_called_once_with(
        folder_path=str(models_dir / "gru"),
        path_in_repo="gru",
        repo_id="my-org/pm25-models",
        repo_type="model",
        commit_message="add gru",
    )


def test_rejects_invalid_model_name_and_placeholder_repo(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    with pytest.raises(ValueError, match="Unsupported model name"):
        hub.pull_model("transformer", local_dir=str(tmp_path))

    monkeypatch.setattr(hub, "DATASET_REPO", "<org>/pm25-dataset")
    with pytest.raises(ValueError, match="<org>"):
        hub.pull_data(local_dir=str(tmp_path / "empty"))
