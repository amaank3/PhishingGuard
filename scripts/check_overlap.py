"""Report how much a dataset overlaps the training data by exact text.

Before trusting a dataset as a separate test set, it helps to know whether its
emails already appear in the training data. Shared emails would leak and make
the test score look better than it should. This prints the exact-text overlap
between a dataset and the training corpus, and against each source file if a
data directory is given.

Exact matching won't catch reworded near-duplicates, so a low number means the
strings differ, not that the emails are guaranteed to come from other sources.
The same email can also sit in two datasets with different spacing, capitals or
punctuation, so the source files are compared a second time on letters and
digits only.

    python -m scripts.check_overlap --data data/subhajournal/Phishing_Email.csv
"""

import argparse
import re
from pathlib import Path

from phishguard.data import load_emails

SOURCES = ["CEAS_08", "Enron", "Ling", "Nazario", "Nigerian_Fraud", "SpamAssasin"]
FINGERPRINT_LENGTH = 120


def fingerprint(text, length=FINGERPRINT_LENGTH):
    """The first `length` letters and digits of an email, lower-cased.

    Two copies of one email with different spacing, capitals or punctuation get
    the same fingerprint. An email too short to fill it gets None.
    """
    squeezed = re.sub(r"[^a-z0-9]", "", str(text).lower())
    return squeezed[:length] if len(squeezed) >= length else None


def fingerprints(texts):
    """Fingerprints of each text, and of each text without its first line (the subject)."""
    found = set()
    for text in texts:
        for candidate in (text, re.sub(r"^Subject:\s*", "", text, flags=re.IGNORECASE), text.partition("\n")[2]):
            mark = fingerprint(candidate)
            if mark:
                found.add(mark)
    return found


def main():
    parser = argparse.ArgumentParser(description="Exact-text overlap against the training data")
    parser.add_argument("--data", required=True, help="Dataset to check.")
    parser.add_argument("--corpus", default="data/naser/phishing_email.csv")
    parser.add_argument("--data-dir", default="data/naser", help="Where the per-source files live.")
    args = parser.parse_args()

    target = set(load_emails(args.data)["text"])
    corpus = set(load_emails(args.corpus)["text"])
    overlap = len(target & corpus)
    print(f"{args.data}: {len(target)} unique emails")
    print(f"overlap with {args.corpus}: {overlap} ({100 * overlap / len(target):.1f}%)")

    data_dir = Path(args.data_dir)
    sources = {}
    print("\nby source:")
    for name in SOURCES:
        path = data_dir / f"{name}.csv"
        if not path.is_file():
            continue
        sources[name] = set(load_emails(path, require_both_classes=False)["text"])
        ov = len(target & sources[name])
        print(f"  {name:16s}: {ov:6d} ({100 * ov / len(target):.1f}%)")

    marks = {text: fingerprint(text) for text in target}
    shared = set()
    print(f"\nby source, ignoring layout (same first {FINGERPRINT_LENGTH} letters and digits):")
    for name, texts in sources.items():
        source_marks = fingerprints(texts)
        matched = {text for text, mark in marks.items() if mark in source_marks}
        shared |= matched
        print(f"  {name:16s}: {len(matched):6d} ({100 * len(matched) / len(target):.1f}%)")
    print(f"  {'any source':16s}: {len(shared):6d} ({100 * len(shared) / len(target):.1f}%)")


if __name__ == "__main__":
    main()
