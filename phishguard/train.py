import argparse
import json
from pathlib import Path

import joblib
import pandas as pd

from phishguard.data import load_combined, split_emails
from phishguard.evaluation import evaluate_model, save_report
from phishguard.model import make_model
from phishguard.text import file_digest, fingerprint


# What the model is trained on unless --data says otherwise: the six source
# files of the naser corpus, read as subject and body, plus the LLM-written
# emails. The combined file phishing_email.csv is left out on purpose. Its text
# was cleaned before it was published (common words and punctuation removed)
# and has the sender, recipient and date merged in, so it does not look like
# the email a person pastes into the app.
RECOMMENDED_DATA = (
    "data/naser/CEAS_08.csv",
    "data/naser/Enron.csv",
    "data/naser/Ling.csv",
    "data/naser/Nazario.csv",
    "data/naser/Nigerian_Fraud.csv",
    "data/naser/SpamAssasin.csv",
    "data/llm/llm_external.csv",
)

def train(data_path, output_dir="models", reports_dir="reports/current", text_column=None, label_column=None):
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
        "schema_version": 2,
        "model_sha256": file_digest(output_dir / "baseline.joblib"),
        "seed": 42,
        "split_method": "normalized-content groups, stratified 80/20",
        "source_sha256": {str(Path(p).resolve()): file_digest(p) for p in data_paths},
        "train_fingerprints": train_emails["text"].map(fingerprint).tolist(),
        "test_fingerprints": test_emails["text"].map(fingerprint).tolist(),
        "audit": emails.attrs.get("audit"),
        "source_audits": emails.attrs.get("source_audits"),
        "calibrated": False,
        "label_policy": "1 = source-annotated phishing, fraud, or spam; not confirmed phishing in every source",

    }
    (output_dir / "baseline.json").write_text(json.dumps(training_info, indent=2) + "\n", encoding="utf-8")
    save_report(results, matrix, reports_dir)
    return results


def main():
    parser = argparse.ArgumentParser(description="Train PhishingGuard on labeled email data")
    parser.add_argument("--data", nargs="+", default=list(RECOMMENDED_DATA),
                        help="One or more labeled CSVs; multiple are merged before training. "
                             "Default: the six naser source files plus the LLM emails.")
    parser.add_argument("--text-column")
    parser.add_argument("--label-column")
    parser.add_argument("--models-dir", default="models")
    parser.add_argument("--reports-dir", default="reports/current")
    args = parser.parse_args()

    results = train(args.data, args.models_dir, args.reports_dir, args.text_column, args.label_column)
    print(json.dumps(results, indent=2))
    print("\nSaved model and evaluation reports.")


if __name__ == "__main__":
    main()
