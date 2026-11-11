"""Check whether adding LLM emails to training helps the model generalize.

For each model it trains two versions and scores both on the same unseen data.
One version trains on the original corpus only. The other adds a training split
of the LLM emails. Both are scored on a held-out slice of LLM emails and a
held-out slice of the corpus, which shows whether the LLM data helps on new
mail without hurting the original results.

    python -m scripts.experiment_generalization \
        --corpus data/phishing_email.csv --llm data/llm_external.csv
"""

import argparse
import json
from pathlib import Path

import pandas as pd
from sklearn.model_selection import train_test_split

from phishguard.data import load_emails
from phishguard.evaluation import evaluate_model
from phishguard.features import make_robust_model
from phishguard.model import make_model

METRIC_KEYS = ("accuracy", "precision_phishing", "recall_phishing", "f1_phishing", "roc_auc")

# name -> builder
MODEL_BUILDERS = {"baseline": make_model, "robust": make_robust_model}


def _metrics(model, frame, name):
    results, _ = evaluate_model(model, frame["text"], frame["label"], frame, 0, name)
    return {key: results[key] for key in METRIC_KEYS}


def run(corpus_path, llm_path, model_names, seed=42, llm_test_size=0.5):
    corpus = load_emails(corpus_path)
    llm = load_emails(llm_path)
    # Drop any LLM text that also appears in the corpus so the test set is unseen.
    llm = llm[~llm["text"].isin(set(corpus["text"]))].reset_index(drop=True)

    corpus_train, corpus_test = train_test_split(
        corpus, test_size=0.2, stratify=corpus["label"], random_state=seed)
    llm_train, llm_holdout = train_test_split(
        llm, test_size=llm_test_size, stratify=llm["label"], random_state=seed)
    mixed_train = pd.concat([corpus_train, llm_train], ignore_index=True)

    report = {
        "seed": seed,
        "sizes": {
            "corpus_train": len(corpus_train), "corpus_test": len(corpus_test),
            "llm_train": len(llm_train), "llm_holdout": len(llm_holdout),
        },
        "results": {},
    }
    for name in model_names:
        builder = MODEL_BUILDERS[name]
        corpus_only = builder().fit(corpus_train["text"], corpus_train["label"])
        mixed = builder().fit(mixed_train["text"], mixed_train["label"])
        report["results"][name] = {
            "corpus_only": {
                "llm_holdout": _metrics(corpus_only, llm_holdout, "llm_holdout"),
                "corpus_test": _metrics(corpus_only, corpus_test, "corpus_test"),
            },
            "mixed": {
                "llm_holdout": _metrics(mixed, llm_holdout, "llm_holdout"),
                "corpus_test": _metrics(mixed, corpus_test, "corpus_test"),
            },
        }
    return report


def _print_table(report):
    print(f"sizes: {report['sizes']}\n")
    header = f"{'model':<12}{'training':<12}{'eval set':<14}" + "".join(f"{k:>12}" for k in METRIC_KEYS)
    print(header)
    print("-" * len(header))
    for name, variants in report["results"].items():
        for training in ("corpus_only", "mixed"):
            for eval_set in ("llm_holdout", "corpus_test"):
                m = variants[training][eval_set]
                row = f"{name:<12}{training:<12}{eval_set:<14}" + "".join(f"{m[k]:>12.4f}" for k in METRIC_KEYS)
                print(row)
        print()


def main():
    parser = argparse.ArgumentParser(description="Generalization experiment: corpus-only vs mixed training")
    parser.add_argument("--corpus", default="data/phishing_email.csv")
    parser.add_argument("--llm", default="data/llm_external.csv")
    parser.add_argument("--models", nargs="+", default=["baseline"], choices=sorted(MODEL_BUILDERS))
    parser.add_argument("--output", default="reports/experiments/generalization.json")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    report = run(args.corpus, args.llm, args.models, seed=args.seed)
    _print_table(report)

    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(f"Saved experiment report to {output}")


if __name__ == "__main__":
    main()
