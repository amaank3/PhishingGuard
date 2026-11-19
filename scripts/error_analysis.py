"""Show why a model gets an outside dataset wrong.

The problem on LLM mail is legitimate emails being marked as phishing. For each
of those the script pulls the TF-IDF terms that pushed the score toward
phishing and counts them up, so the words doing the damage are easy to see.

    python -m scripts.error_analysis --data data/llm/llm_external.csv \
        --train-data data/naser/phishing_email.csv
"""

import argparse
import json
from collections import Counter
from pathlib import Path

import joblib
import pandas as pd

from phishguard.data import load_emails
from phishguard.audit import overlap_mask
from phishguard.signals import top_phishing_terms


def analyze(model_path, data_path, train_data_path=None, limit_examples=5, top_terms=20):
    model = joblib.load(model_path)
    emails = load_emails(data_path)

    if train_data_path:
        train_texts = set(load_emails(train_data_path)["text"])
        emails = emails[~overlap_mask(emails["text"], pd.Series(list(train_texts)))].reset_index(drop=True)

    probabilities = model.predict_proba(emails["text"])[:, 1]
    predictions = (probabilities >= 0.5).astype(int)
    labels = emails["label"].to_numpy()

    false_positives = emails[(labels == 0) & (predictions == 1)]
    false_negatives = emails[(labels == 1) & (predictions == 0)]

    fp_term_counts = Counter()
    fp_examples = []
    for text in false_positives["text"]:
        terms = top_phishing_terms(model, text, limit=8)
        fp_term_counts.update(terms)
        if len(fp_examples) < limit_examples:
            fp_examples.append({"snippet": text[:200], "driving_terms": terms})

    summary = {
        "evaluated": int(len(emails)),
        "false_positives": int(len(false_positives)),
        "false_negatives": int(len(false_negatives)),
        "false_positive_rate_on_legit": round(
            float(len(false_positives) / max((labels == 0).sum(), 1)), 4
        ),
        "top_terms_driving_false_positives": fp_term_counts.most_common(top_terms),
        "false_positive_examples": fp_examples,
    }
    return summary


def main():
    parser = argparse.ArgumentParser(description="Error analysis of external-dataset misclassifications")
    parser.add_argument("--data", required=True)
    parser.add_argument("--model", default="models/baseline.joblib")
    parser.add_argument("--train-data")
    parser.add_argument("--output", default="reports/external/error_analysis.json")
    args = parser.parse_args()

    summary = analyze(args.model, args.data, args.train_data)
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")

    print(f"Evaluated {summary['evaluated']} emails | "
          f"{summary['false_positives']} false positives "
          f"({summary['false_positive_rate_on_legit']:.1%} of legit) | "
          f"{summary['false_negatives']} false negatives")
    print("\nTop terms driving false positives (legit -> phishing):")
    for term, count in summary["top_terms_driving_false_positives"]:
        print(f"  {count:4d}  {term}")
    print(f"\nFull report written to {output}")


if __name__ == "__main__":
    main()
