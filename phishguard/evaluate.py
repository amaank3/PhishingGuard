"""Score a saved model on a dataset it was not trained on.

Loads a trained pipeline and runs it over a labeled CSV, using the same metrics
as training. Any email whose text also shows up in the training data is dropped
first, so the score only counts messages the model has not seen.
"""

import argparse
import json
from pathlib import Path


from phishguard.artifacts import load_local_model
from phishguard.data import load_emails
from phishguard.audit import overlap_mask
from phishguard.explore import training_info, training_files
from phishguard.train import load_combined
from phishguard.text import file_digest
from phishguard.evaluation import evaluate_model, save_report


def evaluate(model_path, data_path, train_data_path=None, reports_dir="reports/external",
             text_column=None, label_column=None):
    model_path = Path(model_path)
    if not model_path.is_file():
        raise FileNotFoundError(f"Model not found: {model_path}. Train the classifier first.")
    model = load_local_model(model_path)

    emails = load_emails(data_path, text_column=text_column, label_column=label_column, require_both_classes=False)

    overlap_removed = 0
    paths = [train_data_path] if isinstance(train_data_path, (str, Path)) else train_data_path
    if not paths:
        info = training_info(model_path)
        paths = training_files(info)
        if info and info.get("source_sha256"):
            for path in paths:
                if not path.is_file() or file_digest(path) != info["source_sha256"].get(str(path)):
                    raise ValueError("Training reference files changed; restore the recorded data before claiming overlap removal.")
    verified_overlap = bool(paths)
    if paths:
        train_emails = load_combined(paths)
        before = len(emails)
        emails = emails[~overlap_mask(emails["text"], train_emails["text"])].reset_index(drop=True)
        overlap_removed = before - len(emails)
        if emails.empty:
            raise ValueError("Every external email overlaps the training set; nothing left to evaluate.")

    results, matrix = evaluate_model(
        model, emails["text"], emails["label"], emails, 0, data_path
    )
    results["note"] = ("External candidate evaluation; normalized overlap removed, independence beyond content matches is not established."
                       if verified_overlap else "Overlap unverified: no training provenance available. Not established independent performance.")
    results["overlap_with_training_removed"] = int(overlap_removed)
    results.pop("train_rows", None)

    save_report(results, matrix, reports_dir)
    return results


def main():
    parser = argparse.ArgumentParser(description="Evaluate a saved model on an external dataset")
    parser.add_argument("--data", required=True, help="External labeled CSV to score.")
    parser.add_argument("--model", default="models/baseline.joblib")
    parser.add_argument("--train-data", nargs="+", help="Training CSV; its texts are removed from the external set first.")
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
