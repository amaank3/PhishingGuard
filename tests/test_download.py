from pathlib import Path

import pytest

from phishguard import download as download_module
from phishguard.download import DATASETS, download, main


def fake_kagglehub(monkeypatch):
    calls = []

    def dataset_download(handle, path, output_dir, force_download):
        calls.append((handle, path, output_dir, force_download))
        # Like the real library, keep a file's subfolder under output_dir.
        target = Path(output_dir) / path
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text("downloaded")
        return str(target)

    monkeypatch.setattr(download_module.kagglehub, "dataset_download", dataset_download)
    return calls


def test_download_skips_files_already_present(tmp_path, monkeypatch):
    folder = tmp_path / "naser"
    folder.mkdir()
    (folder / "Ling.csv").write_text("existing")
    calls = fake_kagglehub(monkeypatch)

    saved = download("naser", tmp_path, files=("Ling.csv", "Nazario.csv"))

    assert calls == [(DATASETS["naser"]["handle"], "Nazario.csv", str(folder), True)]
    assert (folder / "Ling.csv").read_text() == "existing"
    assert saved == [folder / "Ling.csv", folder / "Nazario.csv"]


def test_download_force_replaces_existing_file(tmp_path, monkeypatch):
    folder = tmp_path / "naser"
    folder.mkdir()
    (folder / "Ling.csv").write_text("existing")
    calls = fake_kagglehub(monkeypatch)

    download("naser", tmp_path, files=("Ling.csv",), force=True)

    assert [call[1] for call in calls] == ["Ling.csv"]
    assert (folder / "Ling.csv").read_text() == "downloaded"


def test_each_dataset_gets_its_own_folder(tmp_path, monkeypatch):
    fake_kagglehub(monkeypatch)

    corpus = download("naser", tmp_path, files=("phishing_email.csv",))
    subhajournal = download("subhajournal", tmp_path)

    # These two names differ only by capital letters, which macOS and Windows
    # treat as one file, so they must never share a folder.
    assert corpus == [tmp_path / "naser" / "phishing_email.csv"]
    assert subhajournal == [tmp_path / "subhajournal" / "Phishing_Email.csv"]
    assert corpus[0].read_text() == subhajournal[0].read_text() == "downloaded"


def test_files_in_subfolders_keep_their_subfolder(tmp_path, monkeypatch):
    fake_kagglehub(monkeypatch)

    saved = download("llm", tmp_path)

    assert tmp_path / "llm" / "llm-generated" / "phishing.csv" in saved
    assert all(path.is_file() for path in saved)


def test_command_downloads_every_dataset_by_default(tmp_path, monkeypatch):
    calls = fake_kagglehub(monkeypatch)

    main(["--data-dir", str(tmp_path)])

    assert {call[0] for call in calls} == {dataset["handle"] for dataset in DATASETS.values()}
    assert len(calls) == sum(len(dataset["files"]) for dataset in DATASETS.values())


def test_command_finds_the_dataset_that_holds_a_file(tmp_path, monkeypatch):
    calls = fake_kagglehub(monkeypatch)

    main(["--file", "CEAS_08.csv", "--data-dir", str(tmp_path)])

    assert calls == [(DATASETS["naser"]["handle"], "CEAS_08.csv", str(tmp_path / "naser"), True)]


def test_command_rejects_a_file_no_dataset_has(tmp_path, monkeypatch):
    fake_kagglehub(monkeypatch)

    with pytest.raises(SystemExit):
        main(["--file", "missing.csv", "--data-dir", str(tmp_path)])
