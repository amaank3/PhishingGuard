"""Turn the Human-LLM phishing dataset into a clean CSV for evaluation.

Source: kaggle francescogreco97/human-llm-generated-phishing-legitimate-emails

The source files have two problems. The internal label column marks the source
(human or LLM), not phishing or legitimate, so llm-generated/legit.csv has
label=1 on every row. The real label comes from the file name instead
(phishing.csv is 1, legit.csv is 0). On top of that, llm-generated/phishing.csv
has unquoted commas inside the email text, so a plain pd.read_csv throws away
about 40% of the rows. Reading it by hand and dropping the trailing label token
recovers all of them.

Output is a two-column text,label CSV that phishguard.data.load_emails can read.
"""

import argparse
import csv
from pathlib import Path

import pandas as pd


VALID_LABEL_TOKENS = {"0", "1", "0.0", "1.0"}


def _read_text_column(path):
    """Return the email texts, working around the unquoted commas.

    The label column is ignored on purpose (see the module docstring); the
    caller sets the real label from the file name.
    """
    rows = []
    with open(path, encoding="utf-8", errors="replace", newline="") as handle:
        reader = csv.reader(handle)
        next(reader, None)  # skip header
        for fields in reader:
            if not fields:
                continue
            # Well-formed quoted row: ["text", "label"].
            if len(fields) == 2 and fields[1].strip() in VALID_LABEL_TOKENS:
                rows.append(fields[0])
                continue
            # Corrupted row: unquoted commas split the text across fields and a
            # trailing label token. Rejoin everything except that final token.
            line = ",".join(fields)
            head, _, tail = line.rpartition(",")
            rows.append(head if tail.strip() in VALID_LABEL_TOKENS else line)
    return rows


def build(source_dir, output_path, include_human=False):
    source_dir = Path(source_dir)
    groups = ["llm-generated"]
    if include_human:
        groups.append("human-generated")

    frames = []
    for group in groups:
        for name, label in (("phishing.csv", 1), ("legit.csv", 0)):
            path = source_dir / group / name
            if not path.is_file():
                raise FileNotFoundError(f"Expected dataset file not found: {path}")
            texts = _read_text_column(path)
            frames.append(pd.DataFrame({"text": texts, "label": label, "source": group}))
            print(f"  {path}: {len(texts)} rows -> label={label}")

    combined = pd.concat(frames, ignore_index=True)
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    combined[["text", "label", "source"]].to_csv(output_path, index=False)
    print(f"Wrote {len(combined)} rows to {output_path}")
    return combined


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--source-dir", default="data/llm")
    parser.add_argument("--output", default="data/llm/llm_external.csv")
    parser.add_argument("--include-human", action="store_true",
                        help="Also include the human-generated folder (overlaps with training data).")
    args = parser.parse_args()
    build(args.source_dir, args.output, args.include_human)


if __name__ == "__main__":
    main()
