import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.metrics import (
    ConfusionMatrixDisplay,
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)


def evaluate_model(model, test_texts, test_labels, dataset, train_count, source_file):
    from time import perf_counter
    import numpy as np
    from sklearn.metrics import average_precision_score, brier_score_loss

    if len(test_texts) == 0:
        raise ValueError("No emails remain to evaluate.")
    labels = np.asarray(test_labels, dtype=int)
    if not set(labels) <= {0, 1}:
        raise ValueError("Evaluation labels must be 0 or 1.")
    started = perf_counter()
    predictions = model.predict(test_texts)
    probabilities = model.predict_proba(test_texts)[:, list(model.classes_).index(1)] if hasattr(model, "predict_proba") else None
    scores = probabilities if probabilities is not None else model.decision_function(test_texts)
    elapsed = perf_counter() - started
    matrix = confusion_matrix(labels, predictions, labels=[0, 1])
    tn, fp, fn, tp = map(int, matrix.ravel())
    both = len(set(labels)) == 2

    def rounded(value):
        return round(float(value), 6) if value is not None else None

    bins = []
    if probabilities is not None:
        assignments = np.minimum((probabilities * 10).astype(int), 9)
        for i in range(10):
            selected = assignments == i
            if selected.any():
                bins.append({"lower": i / 10, "upper": (i + 1) / 10,
                             "count": int(selected.sum()),
                             "mean_score": float(probabilities[selected].mean()),
                             "positive_fraction": float(labels[selected].mean())})
    results = {
        "source_file": str(source_file),
        "note": "Metrics describe this dataset split only; positive labels can include spam and fraud.",
        "unique_emails_after_cleaning": int(len(dataset)),
        "train_rows": int(train_count), "test_rows": len(labels),
        "class_counts": {"legitimate": int((dataset["label"] == 0).sum()),
                         "phishing_or_spam": int((dataset["label"] == 1).sum())},
        "test_support": {"legitimate": tn + fp, "phishing_or_spam": tp + fn},
        "accuracy": rounded(accuracy_score(labels, predictions)),
        "precision_phishing": rounded(tp / (tp + fp) if tp + fp else None),
        "recall_phishing": rounded(tp / (tp + fn) if tp + fn else None),
        "f1_phishing": rounded(2 * tp / (2 * tp + fp + fn) if tp + fn else None),
        "macro_f1": rounded(f1_score(labels, predictions, labels=[0, 1], average="macro", zero_division=0)) if both else None,
        "false_positive_rate": rounded(fp / (tn + fp) if tn + fp else None),
        "false_negative_rate": rounded(fn / (tp + fn) if tp + fn else None),
        "roc_auc": rounded(roc_auc_score(labels, scores)) if both else None,
        "pr_auc_average_precision": rounded(average_precision_score(labels, scores)) if both else None,
        "brier_score": rounded(brier_score_loss(labels, probabilities)) if probabilities is not None else None,
        "ece_10_bins": rounded(sum(b["count"] * abs(b["mean_score"] - b["positive_fraction"]) for b in bins) / len(labels)) if bins else None,
        "calibration_bins": bins,
        "inference_seconds": rounded(elapsed),
        "inference_ms_per_email": rounded(elapsed * 1000 / len(labels)),
        "confusion_matrix": {"true_legit_pred_legit": tn, "true_legit_pred_phish": fp,
                             "true_phish_pred_legit": fn, "true_phish_pred_phish": tp},
    }
    return results, matrix


def save_report(metrics, matrix, directory):
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    (directory / "metrics.json").write_text(json.dumps(metrics, indent=2) + "\n", encoding="utf-8")

    display = ConfusionMatrixDisplay(matrix, display_labels=["Legitimate", "Phishing / Spam"])
    display.plot(cmap="Blues", values_format="d", colorbar=False)
    plt.title("PhishingGuard • Test set")
    plt.tight_layout()
    plt.savefig(directory / "confusion_matrix.png", dpi=160)
    plt.close()
