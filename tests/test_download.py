from phishguard import download as download_module
from phishguard.download import DATASET, download


def fake_kagglehub(monkeypatch, directory):
    calls = []

    def dataset_download(handle, path, output_dir, force_download):
        calls.append((handle, path, output_dir, force_download))
        (directory / path).write_text("downloaded")
        return str(directory / path)

    monkeypatch.setattr(download_module.kagglehub, "dataset_download", dataset_download)
    return calls


def test_download_skips_files_already_present(tmp_path, monkeypatch):
    (tmp_path / "Ling.csv").write_text("existing")
    calls = fake_kagglehub(monkeypatch, tmp_path)

    saved = download(tmp_path, files=("Ling.csv", "Nazario.csv"))

    assert calls == [(DATASET, "Nazario.csv", str(tmp_path), True)]
    assert (tmp_path / "Ling.csv").read_text() == "existing"
    assert saved == [tmp_path / "Ling.csv", tmp_path / "Nazario.csv"]


def test_download_force_replaces_existing_file(tmp_path, monkeypatch):
    (tmp_path / "Ling.csv").write_text("existing")
    calls = fake_kagglehub(monkeypatch, tmp_path)

    download(tmp_path, files=("Ling.csv",), force=True)

    assert [call[1] for call in calls] == ["Ling.csv"]
    assert (tmp_path / "Ling.csv").read_text() == "downloaded"
