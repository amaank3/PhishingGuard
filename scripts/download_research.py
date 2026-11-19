"""Fetch version-pinned public evaluation data; never execute downloaded code."""
import argparse
import hashlib
import json
from pathlib import Path
from urllib.request import urlopen
from urllib.error import URLError


def fetch(url):
    with urlopen(url, timeout=90) as response:
        return response.read()


def download_zenodo(root):
    folder = Path(root) / "zenodo_v3"
    folder.mkdir(parents=True, exist_ok=True)
    record = json.loads(fetch("https://zenodo.org/api/records/23954793"))
    if record["metadata"]["license"]["id"] != "cc-by-4.0":
        raise ValueError("Zenodo license changed; review before use.")
    (folder / "record.json").write_text(json.dumps(record, indent=2))
    for item in record["files"]:
        if item["key"] not in {"Phishing_validation_emails_v3.csv", "phishing_v3_metadata.csv", "README.md", "data_dictionary.md"}:
            continue
        content = fetch(item["links"]["self"])
        if "md5:" + hashlib.md5(content).hexdigest() != item["checksum"]:
            raise ValueError("Dataset checksum mismatch.")
        (folder / item["key"]).write_bytes(content)


def download_spaphish(root):
    folder = Path(root) / "spaphish"
    folder.mkdir(parents=True, exist_ok=True)
    record = json.loads(fetch("https://data.mendeley.com/public-api/datasets/hz2d6gz7pc/snapshot/5"))
    (folder / "record.json").write_text(json.dumps(record, indent=2))
    license_text = json.dumps(record.get("licence", record.get("license", {}))).lower()
    if not ("by/4.0" in license_text or "cc by 4.0" in license_text):
        raise ValueError("Review SpaPhish license metadata before downloading.")
    for item in record["files"]:
        name = item.get("filename", item.get("name", ""))
        if not (name.endswith(".csv") or name in {"README.txt", "dataset_schema.json"}):
            continue
        url = f"https://api.data.mendeley.com/datasets/hz2d6gz7pc/files/{item['id']}/file_downloaded?version=5"
        content = fetch(url)
        (folder / Path(name).name).write_bytes(content)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", default="data")
    parser.add_argument("--dataset", choices=["zenodo", "spaphish", "all"], default="zenodo")
    args = parser.parse_args()
    try:
        if args.dataset in {"zenodo", "all"}:
            download_zenodo(args.data_dir)
        if args.dataset in {"spaphish", "all"}:
            download_spaphish(args.data_dir)
    except URLError as error:
        parser.exit(1, f"Publisher download unavailable: {error}. See docs/DATASETS.md for manual setup; no evaluation was performed by this command.\n")


if __name__ == "__main__":
    main()
