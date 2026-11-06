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
    predictions = model.predict(test_texts)
    probabilities = model.predict_proba(test_texts)[:, 1]
    matrix = confusion_matrix(test_labels, predictions, labels=[0, 1])
    results = {
        "source_file": str(source_file),
        "note": "Metrics describe this dataset split only.",
        "unique_emails_after_cleaning": int(len(dataset)),
        "train_rows": int(train_count),
        "test_rows": int(len(test_texts)),
        "class_counts": {
            "legitimate": int((dataset["label"] == 0).sum()),
            "phishing_or_spam": int((dataset["label"] == 1).sum()),
        },
        "accuracy": round(float(accuracy_score(test_labels, predictions)), 4),
        "precision_phishing": round(float(precision_score(test_labels, predictions, zero_division=0)), 4),
        "recall_phishing": round(float(recall_score(test_labels, predictions, zero_division=0)), 4),
        "f1_phishing": round(float(f1_score(test_labels, predictions, zero_division=0)), 4),
        "roc_auc": round(float(roc_auc_score(test_labels, probabilities)), 4),
        "confusion_matrix": {
            "true_legit_pred_legit": int(matrix[0, 0]),
            "true_legit_pred_phish": int(matrix[0, 1]),
            "true_phish_pred_legit": int(matrix[1, 0]),
            "true_phish_pred_phish": int(matrix[1, 1]),
        },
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
