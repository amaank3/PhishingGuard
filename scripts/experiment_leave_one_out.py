"""Train on five of the six source datasets and test on the sixth.

The training corpus is built from six separate sources. For each one the model
trains on the other five and is tested on the one left out, rotating through
all six, to show how well it carries over to a source it has not seen.

Nazario and Nigerian_Fraud are phishing only, so precision and ROC-AUC do not
apply to them and the script reports phishing recall instead. Any training
email that also appears in the held-out set is removed first.

    python -m scripts.experiment_leave_one_out
"""

import argparse
import json
from pathlib import Path

import pandas as pd
from sklearn.metrics import (
    accuracy_score, f1_score, precision_score, recall_score, roc_auc_score,
)

from phishguard.data import load_emails, clean_emails
from phishguard.audit import overlap_mask
from phishguard.model import make_model

SOURCES = ["CEAS_08", "Enron", "Ling", "Nazario", "Nigerian_Fraud", "SpamAssasin"]


def _metrics(model, test):
    texts, labels = test["text"], test["label"]
    predictions = model.predict(texts)
    both_classes = labels.nunique() == 2
    row = {
        "test_rows": int(len(test)),
        "test_legit": int((labels == 0).sum()),
        "test_phishing": int((labels == 1).sum()),
        "accuracy": round(float(accuracy_score(labels, predictions)), 4),
        "recall_phishing": round(float(recall_score(labels, predictions, pos_label=1, zero_division=0)), 4),
    }
    if both_classes:
        probabilities = model.predict_proba(texts)[:, 1]
        row["precision_phishing"] = round(float(precision_score(labels, predictions, zero_division=0)), 4)
        row["f1_phishing"] = round(float(f1_score(labels, predictions, zero_division=0)), 4)
        row["roc_auc"] = round(float(roc_auc_score(labels, probabilities)), 4)
    return row


def run(data_dir, sources):
    data_dir = Path(data_dir)
    loaded = {
        name: load_emails(data_dir / f"{name}.csv", require_both_classes=False)
        for name in sources
    }

    results = {}
    for held_out in sources:
        test = loaded[held_out]
        train = pd.concat([loaded[n] for n in sources if n != held_out], ignore_index=True)
        train = clean_emails(train)
        train = train[~overlap_mask(train["text"], test["text"])].reset_index(drop=True)

        model = make_model().fit(train["text"], train["label"])
        row = _metrics(model, test)
        row["train_rows"] = int(len(train))
        results[held_out] = row
    return results


def _print_table(results):
    cols = ["test_rows", "accuracy", "recall_phishing", "precision_phishing", "f1_phishing", "roc_auc"]
    header = f"{'held-out corpus':<18}" + "".join(f"{c:>18}" for c in cols)
    print(header)
    print("-" * len(header))
    for name, row in results.items():
        cells = "".join(f"{row.get(c, '-'):>18}" if not isinstance(row.get(c), float)
                         else f"{row[c]:>18.4f}" for c in cols)
        print(f"{name:<18}{cells}")


def main():
    parser = argparse.ArgumentParser(description="Leave-one-corpus-out generalization study")
    parser.add_argument("--data-dir", default="data/naser")
    parser.add_argument("--sources", nargs="+", default=SOURCES)
    parser.add_argument("--output", default="reports/experiments/leave_one_out.json")
    args = parser.parse_args()

    results = run(args.data_dir, args.sources)
    _print_table(results)

    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(results, indent=2) + "\n", encoding="utf-8")
    print(f"\nSaved leave-one-out report to {output}")


if __name__ == "__main__":
    main()
