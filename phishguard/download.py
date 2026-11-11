import argparse
from pathlib import Path

import kagglehub


DATASET = "naserabdullahalam/phishing-email-dataset"
DATASET_URL = f"https://www.kaggle.com/datasets/{DATASET}"
FILES = (
    "phishing_email.csv", "CEAS_08.csv", "Enron.csv", "Ling.csv",
    "Nazario.csv", "Nigerian_Fraud.csv", "SpamAssasin.csv",
)


def download(data_dir="data", files=FILES, force=False):
    data_dir = Path(data_dir)
    saved = []
    for name in files:
        target = data_dir / name
        if force or not target.is_file():
            # Fetch one file at a time: a whole-dataset download into a folder
            # that already has files in it would replace the folder's contents.
            kagglehub.dataset_download(
                DATASET, path=name, output_dir=str(data_dir), force_download=True
            )
        saved.append(target)
    return saved


def main():
    parser = argparse.ArgumentParser(description="Download the Phishing Email Dataset from Kaggle")
    parser.add_argument("--file", choices=FILES, help="download only this file (default: all files)")
    parser.add_argument("--data-dir", default="data")
    parser.add_argument("--force", action="store_true", help="download again even if the file exists")
    args = parser.parse_args()

    files = (args.file,) if args.file else FILES
    for path in download(args.data_dir, files, args.force):
        print(f"{path}  ({path.stat().st_size / 1e6:.1f} MB)")
    print(f"\nSource: {DATASET_URL}")
    print("License: CC BY-SA 4.0. The README lists the citation the dataset authors request.")


if __name__ == "__main__":
    main()
