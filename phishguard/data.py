from pathlib import Path

import pandas as pd
from sklearn.model_selection import train_test_split

from phishguard.text import combine_email, fingerprint, normalized_text


TEXT_COLUMNS = (
    "text_combined", "Email Text", "email_text", "text", "email",
    "message", "content",
)
LABEL_COLUMNS = (
    "label", "Email Type", "email_type", "type", "class",
    "is_phishing", "target",
)
SUBJECT_COLUMNS = ("subject", "email_subject")
BODY_COLUMNS = ("body", "email_body", "body_text")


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

    with path.open(encoding="utf-8-sig") as handle:
        header = handle.readline()
    delimiter = ";" if header.count(";") > header.count(",") else ","
    frame = pd.read_csv(path, low_memory=False, sep=delimiter)
    if frame.empty:
        raise ValueError("CSV contains no rows.")

    label_name = label_column or find_column(frame, LABEL_COLUMNS)
    if label_name not in frame.columns:
        raise ValueError(f"Label column not found. Available columns: {list(frame.columns)}")

    if text_column is not None and text_column not in frame.columns:
        raise ValueError(f"Text column not found: {text_column}")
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
        texts = pd.Series([combine_email(s, b) for s, b in zip(subjects, bodies)], index=frame.index)

    emails = pd.DataFrame({
        "text": texts.str.strip(),
        "label": frame[label_name].map(binary_label),
        "original_label": frame[label_name].astype(str),
        "source": path.stem,
        "source_record_id": frame.index.astype(str),
        "language": frame["language"] if "language" in frame else ("es" if path.parent.name == "spaphish" else "unknown"),
        "subject": frame[subject_name].fillna("").astype(str) if (subject_name := find_column(frame, SUBJECT_COLUMNS)) else "",
        "body": frame[body_name].fillna("").astype(str) if (body_name := find_column(frame, BODY_COLUMNS)) else texts,

    })
    unusable = (emails["text"].str.len() == 0) | emails["label"].isna()
    invalid_rows = int(unusable.sum())
    unknown_labels = emails.loc[emails["label"].isna(), "original_label"].value_counts().to_dict()
    emails = emails[~unusable].copy()
    if emails.empty:
        raise ValueError("No usable labeled emails found.")

    emails = clean_emails(emails)
    emails.attrs["audit"].update({"raw_rows": len(frame), "unusable_rows": invalid_rows,
                                  "unrecognized_labels": unknown_labels})
    if require_both_classes:
        check_both_classes(emails)
    return emails


def check_both_classes(emails):
    if emails["label"].nunique() != 2 or emails["label"].value_counts().min() < 3:
        raise ValueError("At least three distinct emails per class are required.")


def clean_emails(emails):
    """Drop conflicting normalized groups before deduplicating; retain source audit."""
    emails = emails.copy()
    emails["fingerprint"] = emails["text"].map(fingerprint)
    before = len(emails)
    empty = emails["text"].map(normalized_text).eq("")
    emails = emails[~empty].copy()
    conflicts = emails.groupby("fingerprint")["label"].nunique()
    bad = set(conflicts[conflicts > 1].index)
    conflict_rows = int(emails["fingerprint"].isin(bad).sum())
    emails = emails[~emails["fingerprint"].isin(bad)].copy()
    if "source" in emails:
        origins = emails.groupby("fingerprint")["source"].agg(lambda x: "|".join(sorted(set(x))))
        emails["sources"] = emails["fingerprint"].map(origins)
    duplicates = int(emails.duplicated("fingerprint").sum())
    emails = emails.drop_duplicates("fingerprint").reset_index(drop=True)
    emails["label"] = emails["label"].astype(int)
    emails.attrs["audit"] = {"input_rows": before, "empty_normalized_rows": int(empty.sum()),
                            "conflicting_groups": len(bad), "conflicting_rows": conflict_rows,
                            "normalized_duplicate_rows": duplicates, "output_rows": len(emails)}
    return emails


def split_emails(emails, test_size=0.2, seed=42):
    groups = emails["text"].map(fingerprint)
    representatives = emails.assign(_group=groups).drop_duplicates("_group")
    conflicts = emails.assign(_group=groups).groupby("_group")["label"].nunique()
    if (conflicts > 1).any():
        raise ValueError("Conflicting labels within a normalized duplicate group.")
    train, test = train_test_split(representatives, test_size=test_size,
                                  stratify=representatives["label"], random_state=seed)
    return (emails[groups.isin(set(train["_group"]))].copy(),
            emails[groups.isin(set(test["_group"]))].copy())
