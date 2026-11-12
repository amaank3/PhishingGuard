"""Compare a few classifiers on the same features and the same split.

The proposal said we would train and compare several classification approaches.
This trains logistic regression, multinomial naive Bayes and a linear SVM on the
identical TF-IDF features and the identical 80/20 split, so the only thing
changing is the classifier. The point is to back the choice of logistic
regression with numbers, not to replace it.

    python -m scripts.experiment_models
"""

import argparse
import json
from pathlib import Path

from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score, f1_score, precision_score, recall_score, roc_auc_score,
)
from sklearn.naive_bayes import MultinomialNB
from sklearn.pipeline import Pipeline
from sklearn.svm import LinearSVC

from phishguard.tfidf import make_vectorizer
from phishguard.train import RECOMMENDED_DATA, load_combined
from phishguard.data import split_emails


def _pipeline(classifier):
    return Pipeline([("tfidf", make_vectorizer()), ("classifier", classifier)])


# Same TF-IDF features for every model; only the classifier changes. Logistic
# regression and the SVM balance the classes; naive Bayes has no such option.
MODELS = {
    "logistic_regression": lambda: _pipeline(
        LogisticRegression(max_iter=1000, class_weight="balanced", random_state=42)),
    "naive_bayes": lambda: _pipeline(MultinomialNB()),
    "linear_svm": lambda: _pipeline(
        LinearSVC(class_weight="balanced", random_state=42)),
}


def _scores_for_auc(model, texts):
    """Probability of phishing if the model has it, otherwise the decision score.

    LinearSVC has no predict_proba, but roc_auc_score accepts the signed
    distance from decision_function just as well.
    """
    if hasattr(model, "predict_proba"):
        return model.predict_proba(texts)[:, 1]
    return model.decision_function(texts)


def _metrics(model, test):
    pred = model.predict(test["text"])
    return {
        "accuracy": round(float(accuracy_score(test["label"], pred)), 4),
        "precision_phishing": round(float(precision_score(test["label"], pred, zero_division=0)), 4),
        "recall_phishing": round(float(recall_score(test["label"], pred, zero_division=0)), 4),
        "f1_phishing": round(float(f1_score(test["label"], pred, zero_division=0)), 4),
        "roc_auc": round(float(roc_auc_score(test["label"], _scores_for_auc(model, test["text"]))), 4),
    }


def run(data_paths, model_names):
    emails = load_combined(list(data_paths))
    train, test = split_emails(emails)
    report = {
        "train_rows": int(len(train)),
        "test_rows": int(len(test)),
        "results": {},
    }
    for name in model_names:
        model = MODELS[name]().fit(train["text"], train["label"])
        report["results"][name] = _metrics(model, test)
    return report


def _print_table(report):
    cols = ["accuracy", "precision_phishing", "recall_phishing", "f1_phishing", "roc_auc"]
    header = f"{'model':<22}" + "".join(f"{c:>20}" for c in cols)
    print(header)
    print("-" * len(header))
    for name, row in report["results"].items():
        print(f"{name:<22}" + "".join(f"{row[c]:>20.4f}" for c in cols))


def main():
    parser = argparse.ArgumentParser(description="Compare classifiers on the same TF-IDF features")
    parser.add_argument("--data", nargs="+", default=list(RECOMMENDED_DATA))
    parser.add_argument("--models", nargs="+", default=list(MODELS), choices=list(MODELS))
    parser.add_argument("--output", default="reports/experiments/models.json")
    args = parser.parse_args()

    report = run(args.data, args.models)
    _print_table(report)

    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(f"\nSaved model comparison to {output}")


if __name__ == "__main__":
    main()
