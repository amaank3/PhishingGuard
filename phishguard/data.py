from pathlib import Path

import pandas as pd
from sklearn.model_selection import train_test_split


TEXT_COLUMNS = (
    "text_combined", "Email Text", "email_text", "text", "email",
    "message", "content",
)
LABEL_COLUMNS = (
    "label", "Email Type", "email_type", "type", "class",
    "is_phishing", "target",
)
SUBJECT_COLUMNS = ("subject", "email_subject")
BODY_COLUMNS = ("body", "email_body")


def find_column(frame, candidates):
    names = {}
    for column in frame.columns:
        key = "".join(character.lower() for character in str(column) if character.isalnum())
        names[key] = column

    for candidate in candidates:
        key = "".join(character.lower() for character in candidate if character.isalnum())
        if key in names:
            return names[key]
    return None


def binary_label(value):
    if pd.isna(value):
        return None
    if isinstance(value, bool):
        return int(value)

    label = str(value).strip().lower().replace("_", " ").replace("-", " ")
    legitimate = {
        "0", "0.0", "legitimate", "legit", "safe", "safe email",
        "legitimate email", "ham", "benign", "non phishing",
        "not phishing", "normal",
    }
    suspicious = {
        "1", "1.0", "phishing", "phish", "spam", "malicious",
        "fraud", "phishing email", "spam email",
    }

    if label in legitimate:
        return 0
    if label in suspicious:
        return 1
    return None


def load_emails(path, text_column=None, label_column=None, require_both_classes=True):
    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(f"CSV not found: {path}")

    frame = pd.read_csv(path, low_memory=False)
    if frame.empty:
        raise ValueError("CSV contains no rows.")

    label_name = label_column or find_column(frame, LABEL_COLUMNS)
    if label_name not in frame.columns:
        raise ValueError(f"Label column not found. Available columns: {list(frame.columns)}")

    text_name = text_column or find_column(frame, TEXT_COLUMNS)
    if text_name in frame.columns:
        texts = frame[text_name].fillna("").astype(str)
    else:
        subject_name = find_column(frame, SUBJECT_COLUMNS)
        body_name = find_column(frame, BODY_COLUMNS)
        if subject_name is None and body_name is None:
            raise ValueError(f"Email text not found. Available columns: {list(frame.columns)}")
        subjects = frame[subject_name].fillna("").astype(str) if subject_name else pd.Series("", index=frame.index)
        bodies = frame[body_name].fillna("").astype(str) if body_name else pd.Series("", index=frame.index)
        texts = subjects + "\n" + bodies

    emails = pd.DataFrame({
        "text": texts.str.strip(),
        "label": frame[label_name].map(binary_label),
    })
    emails = emails[(emails["text"].str.len() > 0) & emails["label"].notna()].copy()
    if emails.empty:
        raise ValueError("No usable labeled emails found.")

    conflicts = emails.groupby("text")["label"].nunique()
    conflicting_texts = set(conflicts[conflicts > 1].index)
    if conflicting_texts:
        emails = emails[~emails["text"].isin(conflicting_texts)]

    emails = emails.drop_duplicates(subset="text").reset_index(drop=True)
    emails["label"] = emails["label"].astype(int)
    if require_both_classes:
        check_both_classes(emails)
    return emails


def check_both_classes(emails):
    if emails["label"].nunique() != 2 or emails["label"].value_counts().min() < 3:
        raise ValueError("At least three distinct emails per class are required.")


def split_emails(emails):
    return train_test_split(
        emails,
        test_size=0.2,
        stratify=emails["label"],
        random_state=42,
    )
