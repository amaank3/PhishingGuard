import json
from pathlib import Path

import pandas as pd

from phishguard.data import load_emails, split_emails
from phishguard.risk import classification_label, risk_label


OUTCOMES = {
    "TP": "Spam caught",
    "FN": "Spam missed",
    "FP": "False alarm",
    "TN": "Legitimate passed",
}
RISK_BANDS = ("Low", "Medium", "High")


def training_info(model_path):
    path = Path(model_path).with_suffix(".json")
    if not path.is_file():
        return None
    return json.loads(path.read_text(encoding="utf-8"))


def score_emails(model, emails, split=None):
    scored = emails.copy()
    scored["probability"] = model.predict_proba(scored["text"])[:, 1]
    scored["classification"] = scored["probability"].map(classification_label)
    scored["risk"] = scored["probability"].map(risk_label)

    flagged = scored["classification"] == "Phishing"
    spam = scored["label"] == 1
    scored["outcome"] = "TN"
    scored.loc[flagged & spam, "outcome"] = "TP"
    scored.loc[flagged & ~spam, "outcome"] = "FP"
    scored.loc[~flagged & spam, "outcome"] = "FN"
    scored["split"] = "Unknown" if split is None else split
    return scored


def score_dataset(model, data_path, info=None):
    data_path = Path(data_path).resolve()
    trained_here = bool(info) and Path(info["source_file"]) == data_path
    if trained_here:
        emails = load_emails(data_path, info.get("text_column"), info.get("label_column"))
    else:
        emails = load_emails(data_path, require_both_classes=False)

    split = None
    # The split is only reproducible if the file still holds the emails it held at training time.
    if trained_here and len(emails) == info.get("unique_emails"):
        _, test_emails = split_emails(emails)
        split = pd.Series("Train", index=emails.index)
        split[test_emails.index] = "Test"
    return score_emails(model, emails, split)


def outcome_summary(scored):
    counts = {code: int((scored["outcome"] == code).sum()) for code in OUTCOMES}
    spam = counts["TP"] + counts["FN"]
    legitimate = counts["TN"] + counts["FP"]
    flagged = counts["TP"] + counts["FP"]

    def rate(part, whole):
        return part / whole if whole else None

    return {
        "counts": counts,
        "rates": {
            "TP": rate(counts["TP"], spam),
            "FN": rate(counts["FN"], spam),
            "FP": rate(counts["FP"], legitimate),
            "TN": rate(counts["TN"], legitimate),
        },
        "accuracy": rate(counts["TP"] + counts["TN"], spam + legitimate),
        "precision": rate(counts["TP"], flagged),
        "recall": rate(counts["TP"], spam),
        "f1": rate(2 * counts["TP"], 2 * counts["TP"] + counts["FP"] + counts["FN"]),
    }


def risk_summary(scored):
    rows = []
    for band in RISK_BANDS:
        labels = scored.loc[scored["risk"] == band, "label"]
        spam = int((labels == 1).sum())
        rows.append({
            "Risk band": band,
            "Emails": len(labels),
            "Actually spam": spam,
            "Actually legitimate": len(labels) - spam,
            "Spam share": 100 * spam / len(labels) if len(labels) else None,
        })
    return pd.DataFrame(rows)
