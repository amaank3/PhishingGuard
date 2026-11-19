import argparse
from pathlib import Path

import kagglehub


# Each dataset is saved in its own folder under data/. Two of them ship a file
# whose name differs only by capital letters (phishing_email.csv and
# Phishing_Email.csv), which macOS and Windows treat as the same file.
DATASETS = {
    "naser": {
        "handle": "naserabdullahalam/phishing-email-dataset",
        "use": "the training corpus and the six sources it was built from",
        "license": "CC BY-SA 4.0",
        "files": (
            "phishing_email.csv", "CEAS_08.csv", "Enron.csv", "Ling.csv",
            "Nazario.csv", "Nigerian_Fraud.csv", "SpamAssasin.csv",
        ),
    },
    "subhajournal": {
        "handle": "subhajournal/phishingemails",
        "use": "overlap diagnostic only; mostly repackaged existing sources",
        "license": "LGPL 3.0",
        "files": ("Phishing_Email.csv",),
    },
    "llm": {
        "handle": "francescogreco97/human-llm-generated-phishing-legitimate-emails",
        "use": "a test set of LLM-written email, also used as extra training data",
        "license": "CC BY-NC-SA 4.0",
        "files": (
            "llm-generated/phishing.csv", "llm-generated/legit.csv",
            "human-generated/phishing.csv", "human-generated/legit.csv",
        ),
    },
}


def download(name, data_dir="data", files=None, force=False):
    dataset = DATASETS[name]
    folder = Path(data_dir) / name
    saved = []
    for file in files or dataset["files"]:
        target = folder / file
        if force or not target.is_file():
            # Fetch one file at a time: a whole-dataset download into a folder
            # that already has files in it would replace the folder's contents.
            kagglehub.dataset_download(
                dataset["handle"], path=file, output_dir=str(folder), force_download=True
            )
        saved.append(target)
    return saved


def main(argv=None):
    parser = argparse.ArgumentParser(
        description="Download the PhishingGuard datasets from Kaggle, each into its own folder under data/"
    )
    parser.add_argument("--dataset", action="append", choices=sorted(DATASETS),
                        help="download only this dataset; repeat the option for several (default: all three)")
    parser.add_argument("--file", help="download only this file, for example CEAS_08.csv")
    parser.add_argument("--data-dir", default="data")
    parser.add_argument("--force", action="store_true", help="download again even if the file exists")
    args = parser.parse_args(argv)

    names = args.dataset or list(DATASETS)
    if args.file:
        names = [name for name in names if args.file in DATASETS[name]["files"]]
        if not names:
            parser.error(f"no dataset has a file named {args.file}")

    for name in names:
        dataset = DATASETS[name]
        print(f"{name}: {dataset['use']}")
        for path in download(name, args.data_dir, (args.file,) if args.file else None, args.force):
            print(f"  {path}  ({path.stat().st_size / 1e6:.1f} MB)")
        print(f"  Source: https://www.kaggle.com/datasets/{dataset['handle']}")
        print(f"  License: {dataset['license']}\n")
    print("The README lists the credit each dataset's authors ask for.")
    if "llm" in names:
        print("Next, prepare the LLM emails: uv run python -m scripts.prep_llm_dataset")


if __name__ == "__main__":
    main()
