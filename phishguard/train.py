import argparse
import json
from pathlib import Path

import joblib
import pandas as pd

from phishguard.data import load_emails, split_emails
from phishguard.evaluation import evaluate_model, save_report
from phishguard.model import make_model


def load_combined(data_paths, text_column=None, label_column=None):
    """Load and merge one or more labeled CSVs into a single clean frame.

    Takes a single path or a list. With more than one source, the rows are
    combined, any text with conflicting labels across sources is dropped, and
    duplicate texts are removed, the same cleaning load_emails does per file.
    """
    if isinstance(data_paths, (str, Path)):
        data_paths = [data_paths]
    frames = [load_emails(p, text_column=text_column, label_column=label_column) for p in data_paths]
    emails = pd.concat(frames, ignore_index=True)
    if len(frames) > 1:
        conflicts = emails.groupby("text")["label"].nunique()
        emails = emails[~emails["text"].isin(set(conflicts[conflicts > 1].index))]
        emails = emails.drop_duplicates(subset="text").reset_index(drop=True)
    return emails


def train(data_path, output_dir="models", reports_dir="reports", text_column=None, label_column=None):
    emails = load_combined(data_path, text_column=text_column, label_column=label_column)
    train_emails, test_emails = split_emails(emails)
    model = make_model()
    model.fit(train_emails["text"], train_emails["label"])

    source = data_path if isinstance(data_path, (str, Path)) else ", ".join(str(p) for p in data_path)
    results, matrix = evaluate_model(
        model, test_emails["text"], test_emails["label"], emails, len(train_emails), source
    )
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    joblib.dump(model, output_dir / "baseline.joblib")
    # Records which files the model learned from, so the dataset explorer can
    # tell training emails apart from held-out test emails.
    data_paths = [data_path] if isinstance(data_path, (str, Path)) else data_path
    training_info = {
        "source_files": [str(Path(p).resolve()) for p in data_paths],
        "text_column": text_column,
        "label_column": label_column,
        "unique_emails": len(emails),
    }
    (output_dir / "baseline.json").write_text(json.dumps(training_info, indent=2) + "\n", encoding="utf-8")
    save_report(results, matrix, reports_dir)
    return results


def main():
    parser = argparse.ArgumentParser(description="Train PhishingGuard on labeled email data")
    parser.add_argument("--data", required=True, nargs="+",
                        help="One or more labeled CSVs; multiple are merged before training.")
    parser.add_argument("--text-column")
    parser.add_argument("--label-column")
    parser.add_argument("--models-dir", default="models")
    parser.add_argument("--reports-dir", default="reports")
    args = parser.parse_args()

    results = train(args.data, args.models_dir, args.reports_dir, args.text_column, args.label_column)
    print(json.dumps(results, indent=2))
    print("\nSaved model and evaluation reports.")


if __name__ == "__main__":
    main()
