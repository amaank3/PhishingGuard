"""Check whether adding LLM emails to training helps the model generalize.

For each model it trains two versions and scores both on the same unseen data.
One version trains on the original corpus only. The other adds a training split
of the LLM emails. Both are scored on a held-out slice of LLM emails and a
held-out slice of the corpus, which shows whether the LLM data helps on new
mail without hurting the original results.

Extra external test sets can be passed with --external NAME=PATH and are scored
by both models too (with any overlap against the training data removed). We use
this to score the subhajournal set, a conventional human-email dataset, as a
point of comparison to the LLM set.

    python -m scripts.experiment_generalization \
        --corpus data/naser/phishing_email.csv --llm data/llm/llm_external.csv \
        --external subhajournal=data/subhajournal/Phishing_Email.csv
"""

import argparse
import json
from pathlib import Path

import pandas as pd
from sklearn.model_selection import train_test_split

from phishguard.data import load_emails, split_emails
from phishguard.audit import overlap_mask
from phishguard.evaluation import evaluate_model
from phishguard.features import make_robust_model
from phishguard.model import make_model

METRIC_KEYS = ("accuracy", "precision_phishing", "recall_phishing", "f1_phishing", "roc_auc")

# name -> builder
MODEL_BUILDERS = {"baseline": make_model, "robust": make_robust_model}


def _metrics(model, frame, name):
    results, _ = evaluate_model(model, frame["text"], frame["label"], frame, 0, name)
    return {key: results[key] for key in METRIC_KEYS}


def run(corpus_path, llm_path, model_names, seed=42, llm_test_size=0.5, external=None):
    corpus = load_emails(corpus_path)
    llm = load_emails(llm_path)
    # Drop any LLM text that also appears in the corpus so the test set is unseen.
    llm = llm[~overlap_mask(llm["text"], corpus["text"])].reset_index(drop=True)

    corpus_train, corpus_test = split_emails(corpus, test_size=0.2, seed=seed)
    llm_train, llm_holdout = split_emails(llm, test_size=llm_test_size, seed=seed)
    mixed_train = pd.concat([corpus_train, llm_train], ignore_index=True)

    # Extra external test sets, with any overlap against the training data removed.
    seen = set(corpus["text"]) | set(llm["text"])
    external_sets = {}
    for name, path in (external or {}).items():
        frame = load_emails(path)
        external_sets[name] = frame[~overlap_mask(frame["text"], pd.Series(list(seen)))].reset_index(drop=True)

    report = {
        "seed": seed,
        "sizes": {
            "corpus_train": len(corpus_train), "corpus_test": len(corpus_test),
            "llm_train": len(llm_train), "llm_holdout": len(llm_holdout),
            **{name: len(frame) for name, frame in external_sets.items()},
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
                **{n: _metrics(corpus_only, f, n) for n, f in external_sets.items()},
            },
            "mixed": {
                "llm_holdout": _metrics(mixed, llm_holdout, "llm_holdout"),
                "corpus_test": _metrics(mixed, corpus_test, "corpus_test"),
                **{n: _metrics(mixed, f, n) for n, f in external_sets.items()},
            },
        }
    return report


def _print_table(report):
    print(f"sizes: {report['sizes']}\n")
    header = f"{'model':<12}{'training':<12}{'eval set':<16}" + "".join(f"{k:>12}" for k in METRIC_KEYS)
    print(header)
    print("-" * len(header))
    for name, variants in report["results"].items():
        for training in ("corpus_only", "mixed"):
            for eval_set, m in variants[training].items():
                row = f"{name:<12}{training:<12}{eval_set:<16}" + "".join(f"{m[k]:>12.4f}" if m[k] is not None else f"{'n/a':>12}" for k in METRIC_KEYS)
                print(row)
        print()


def main():
    parser = argparse.ArgumentParser(description="Generalization experiment: corpus-only vs mixed training")
    parser.add_argument("--corpus", default="data/naser/phishing_email.csv")
    parser.add_argument("--llm", default="data/llm/llm_external.csv")
    parser.add_argument("--models", nargs="+", default=["baseline"], choices=sorted(MODEL_BUILDERS))
    parser.add_argument("--external", nargs="*", default=[], metavar="NAME=PATH",
                        help="Extra external test sets, scored by both models.")
    parser.add_argument("--output", default="reports/experiments/generalization.json")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    external = dict(item.split("=", 1) for item in args.external)
    report = run(args.corpus, args.llm, args.models, seed=args.seed, external=external)
    _print_table(report)

    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(f"Saved experiment report to {output}")


if __name__ == "__main__":
    main()
