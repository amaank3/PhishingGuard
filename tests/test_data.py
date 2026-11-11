import pandas as pd
import pytest

from phishguard.data import binary_label, load_emails


def test_label_mapping():
    assert binary_label("Safe Email") == 0
    assert binary_label("Phishing Email") == 1
    assert binary_label("0") == 0
    assert binary_label("1") == 1
    assert binary_label("unknown") is None


def test_deduplication(tmp_path):
    path = tmp_path / "messages.csv"
    frame = pd.DataFrame({
        "Email Text": [
            "safe a", "safe b", "safe c", "safe c",
            "phish a", "phish b", "phish c", "conflict", "conflict",
        ],
        "Email Type": [
            "Safe", "Safe", "Safe", "Safe",
            "Phishing Email", "Phishing Email", "Phishing Email", "Safe", "Phishing Email",
        ],
    })
    frame.to_csv(path, index=False)
    cleaned = load_emails(path)
    assert len(cleaned) == 6
    assert set(cleaned["label"]) == {0, 1}
    assert "conflict" not in set(cleaned["text"])


def test_missing_data(tmp_path):
    with pytest.raises(FileNotFoundError):
        load_emails(tmp_path / "missing.csv")


def test_single_class_requires_opt_in(tmp_path):
    path = tmp_path / "phish_only.csv"
    pd.DataFrame({
        "Email Text": ["phish a", "phish b", "phish c"],
        "Email Type": ["Phishing Email"] * 3,
    }).to_csv(path, index=False)

    # Default rejects a single-class file...
    with pytest.raises(ValueError):
        load_emails(path)
    # ...but a test corpus can opt in.
    loaded = load_emails(path, require_both_classes=False)
    assert len(loaded) == 3
    assert set(loaded["label"]) == {1}
