"""Report how much a dataset overlaps the training data by exact text.

Before trusting a dataset as a separate test set, it helps to know whether its
emails already appear in the training data. Shared emails would leak and make
the test score look better than it should. This prints the exact-text overlap
between a dataset and the training corpus, and against each source file if a
data directory is given.

Exact matching won't catch reworded near-duplicates, so a low number means the
strings differ, not that the emails are guaranteed to come from other sources.

    python -m scripts.check_overlap --data data/Phishing_Email.csv
"""

import argparse
from pathlib import Path

from phishguard.data import load_emails

SOURCES = ["CEAS_08", "Enron", "Ling", "Nazario", "Nigerian_Fraud", "SpamAssasin"]


def main():
    parser = argparse.ArgumentParser(description="Exact-text overlap against the training data")
    parser.add_argument("--data", required=True, help="Dataset to check.")
    parser.add_argument("--corpus", default="data/phishing_email.csv")
    parser.add_argument("--data-dir", default="data", help="Where the per-source files live.")
    args = parser.parse_args()

    target = set(load_emails(args.data)["text"])
    corpus = set(load_emails(args.corpus)["text"])
    overlap = len(target & corpus)
    print(f"{args.data}: {len(target)} unique emails")
    print(f"overlap with {args.corpus}: {overlap} ({100 * overlap / len(target):.1f}%)")

    data_dir = Path(args.data_dir)
    print("\nby source:")
    for name in SOURCES:
        path = data_dir / f"{name}.csv"
        if not path.is_file():
            continue
        source = set(load_emails(path, require_both_classes=False)["text"])
        ov = len(target & source)
        print(f"  {name:16s}: {ov:6d} ({100 * ov / len(target):.1f}%)")


if __name__ == "__main__":
    main()
