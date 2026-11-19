import json
from functools import lru_cache
from pathlib import Path

import numpy as np
import pandas as pd

from phishguard.data import load_emails, split_emails
from phishguard.risk import classification_label, risk_label
from phishguard.train import load_combined
from phishguard.text import fingerprint, file_digest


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


def training_files(info):
    """The CSV files the model was trained on, according to its training record."""
    if not info:
        return []
    # Records written before training accepted several files hold one "source_file".
    files = info.get("source_files") or [info.get("source_file")]
    return [Path(file) for file in files if file]


def text_hashes(texts):
    return pd.util.hash_pandas_object(texts, index=False).to_numpy()


@lru_cache(maxsize=1)
def _split_hashes(files, modified, text_column, label_column, unique_emails):
    try:
        emails = load_combined(list(files), text_column, label_column)
    except ValueError:
        return None
    # The split is only reproducible if the files still hold the emails they held at training time.
    if len(emails) != unique_emails:
        return None
    train_emails, test_emails = split_emails(emails)
    return text_hashes(train_emails["text"]), text_hashes(test_emails["text"])


def training_split(info):
    """Redo the training split and return hashes of the training texts and the held-out texts.

    Returns None when the split cannot be redone: there is no training record,
    a training file is missing, or the files have changed since training.
    """
    files = training_files(info)
    if not files or not all(file.is_file() for file in files):
        return None
    if info.get("source_sha256"):
        if any(file_digest(p) != info["source_sha256"].get(str(p)) for p in files):
            return None
    if info.get("train_fingerprints") is not None:
        return info["train_fingerprints"], info["test_fingerprints"]
    return _split_hashes(
        tuple(str(file) for file in files),
        tuple(file.stat().st_mtime_ns for file in files),
        info.get("text_column"),
        info.get("label_column"),
        info.get("unique_emails"),
    )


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
    """Score every email in a CSV and mark the ones the model saw in training.

    An email is matched to the training data by its exact text. It stays
    "Unknown" when it was not in the training data, or was there in another form.
    """
    data_path = Path(data_path).resolve()
    if data_path in training_files(info):
        # Read a training file the way training read it, so its emails match.
        emails = load_emails(data_path, info.get("text_column"), info.get("label_column"), require_both_classes=False)
    else:
        emails = load_emails(data_path, require_both_classes=False)

    split = None
    hashes = training_split(info)
    if hashes is not None:
        train_hashes, test_hashes = hashes
        email_hashes = (emails["text"].map(fingerprint).to_numpy()
                        if info.get("train_fingerprints") is not None else text_hashes(emails["text"]))
        split = pd.Series("Unknown", index=emails.index)
        split[np.isin(email_hashes, train_hashes)] = "Train"
        split[np.isin(email_hashes, test_hashes)] = "Test"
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
