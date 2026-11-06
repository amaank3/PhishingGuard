import argparse
import json
from pathlib import Path

import joblib
from sklearn.model_selection import train_test_split

from phishguard.data import load_emails
from phishguard.evaluation import evaluate_model, save_report
from phishguard.model import make_model


def train(data_path, output_dir="models", reports_dir="reports", text_column=None, label_column=None):
    emails = load_emails(data_path, text_column=text_column, label_column=label_column)
    train_texts, test_texts, train_labels, test_labels = train_test_split(
        emails["text"],
        emails["label"],
        test_size=0.2,
        stratify=emails["label"],
        random_state=42,
    )
    model = make_model()
    model.fit(train_texts, train_labels)

    results, matrix = evaluate_model(
        model, test_texts, test_labels, emails, len(train_texts), data_path
    )
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    joblib.dump(model, output_dir / "baseline.joblib")
    save_report(results, matrix, reports_dir)
    return results


def main():
    parser = argparse.ArgumentParser(description="Train PhishingGuard on labeled email data")
    parser.add_argument("--data", required=True)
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
