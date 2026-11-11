"""Train and test on the same source, 80/20, one source at a time.

This is the in-distribution counterpart to the leave-one-out run. For each
source the data is split 80/20 (stratified), the model trains on the 80% and is
scored on its own 20%. Comparing these numbers to the leave-one-out numbers
shows how much of the leave-one-out drop is distribution shift rather than a
source being hard on its own terms.

Only the four sources that have both classes are included. Nazario and
Nigerian_Fraud are phishing only, so a classifier can't be trained on them.
External datasets can be added with --external NAME=PATH, which is how
subhajournal gets its own in-distribution number alongside the bundle sources.

    python -m scripts.experiment_within_dataset \
        --external subhajournal=data/subhajournal/Phishing_Email.csv
"""

import argparse
import json
from pathlib import Path

from sklearn.metrics import (
    accuracy_score, f1_score, precision_score, recall_score, roc_auc_score,
)
from sklearn.model_selection import train_test_split

from phishguard.data import load_emails
from phishguard.model import make_model

# Sources with both legitimate and phishing emails; the phishing-only sources
# (Nazario, Nigerian_Fraud) can't train a two-class model and are left out.
SOURCES = ["CEAS_08", "Enron", "Ling", "SpamAssasin"]


def _score_80_20(path, seed):
    emails = load_emails(path)
    train, test = train_test_split(
        emails, test_size=0.2, stratify=emails["label"], random_state=seed)
    model = make_model().fit(train["text"], train["label"])
    pred = model.predict(test["text"])
    prob = model.predict_proba(test["text"])[:, 1]
    return {
        "train_rows": int(len(train)),
        "test_rows": int(len(test)),
        "accuracy": round(float(accuracy_score(test["label"], pred)), 4),
        "precision_phishing": round(float(precision_score(test["label"], pred, zero_division=0)), 4),
        "recall_phishing": round(float(recall_score(test["label"], pred, zero_division=0)), 4),
        "f1_phishing": round(float(f1_score(test["label"], pred, zero_division=0)), 4),
        "roc_auc": round(float(roc_auc_score(test["label"], prob)), 4),
    }


def run(data_dir, sources, external=None, seed=42):
    data_dir = Path(data_dir)
    # label -> path: the named in-bundle sources, plus any external datasets.
    datasets = {name: data_dir / f"{name}.csv" for name in sources}
    datasets.update(external or {})
    return {name: _score_80_20(path, seed) for name, path in datasets.items()}


def _print_table(results):
    cols = ["accuracy", "precision_phishing", "recall_phishing", "f1_phishing", "roc_auc"]
    header = f"{'source':<14}" + "".join(f"{c:>20}" for c in cols)
    print(header)
    print("-" * len(header))
    for name, row in results.items():
        print(f"{name:<14}" + "".join(f"{row[c]:>20.4f}" for c in cols))


def main():
    parser = argparse.ArgumentParser(description="In-distribution 80/20 test per source")
    parser.add_argument("--data-dir", default="data/naser")
    parser.add_argument("--sources", nargs="+", default=SOURCES)
    parser.add_argument("--external", nargs="*", default=[], metavar="NAME=PATH",
                        help="Extra datasets outside data-dir, e.g. subhajournal=data/subhajournal/Phishing_Email.csv")
    parser.add_argument("--output", default="reports/experiments/within_dataset.json")
    args = parser.parse_args()

    external = dict(item.split("=", 1) for item in args.external)
    results = run(args.data_dir, args.sources, external=external)
    _print_table(results)

    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(results, indent=2) + "\n", encoding="utf-8")
    print(f"\nSaved within-dataset report to {output}")


if __name__ == "__main__":
    main()
