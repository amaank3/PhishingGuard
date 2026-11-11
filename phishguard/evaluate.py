"""Score a saved model on a dataset it was not trained on.

Loads a trained pipeline and runs it over a labeled CSV, using the same metrics
as training. Any email whose text also shows up in the training data is dropped
first, so the score only counts messages the model has not seen.
"""

import argparse
import json
from pathlib import Path

import joblib

from phishguard.data import load_emails
from phishguard.evaluation import evaluate_model, save_report


def evaluate(model_path, data_path, train_data_path=None, reports_dir="reports/external",
             text_column=None, label_column=None):
    model_path = Path(model_path)
    if not model_path.is_file():
        raise FileNotFoundError(f"Model not found: {model_path}. Train the classifier first.")
    model = joblib.load(model_path)

    emails = load_emails(data_path, text_column=text_column, label_column=label_column)

    overlap_removed = 0
    if train_data_path:
        train_emails = load_emails(train_data_path)
        train_texts = set(train_emails["text"])
        before = len(emails)
        emails = emails[~emails["text"].isin(train_texts)].reset_index(drop=True)
        overlap_removed = before - len(emails)
        if emails.empty:
            raise ValueError("Every external email overlaps the training set; nothing left to evaluate.")

    results, matrix = evaluate_model(
        model, emails["text"], emails["label"], emails, 0, data_path
    )
    results["note"] = "Cross-dataset generalization: model trained on a different corpus."
    results["overlap_with_training_removed"] = int(overlap_removed)
    results.pop("train_rows", None)

    save_report(results, matrix, reports_dir)
    return results


def main():
    parser = argparse.ArgumentParser(description="Evaluate a saved model on an external dataset")
    parser.add_argument("--data", required=True, help="External labeled CSV to score.")
    parser.add_argument("--model", default="models/baseline.joblib")
    parser.add_argument("--train-data", help="Training CSV; its texts are removed from the external set first.")
    parser.add_argument("--reports-dir", default="reports/external")
    parser.add_argument("--text-column")
    parser.add_argument("--label-column")
    args = parser.parse_args()

    results = evaluate(
        args.model, args.data, args.train_data, args.reports_dir,
        args.text_column, args.label_column,
    )
    print(json.dumps(results, indent=2))
    print(f"\nSaved external evaluation reports to {args.reports_dir}.")


if __name__ == "__main__":
    main()
