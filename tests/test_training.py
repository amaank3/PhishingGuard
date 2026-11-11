import json

import pandas as pd

from phishguard.train import load_combined, train


def test_training_outputs(tmp_path):
    path = tmp_path / "emails.csv"
    inputs = [
        "class meeting tomorrow", "project meeting notes", "here is the course schedule",
        "weekly team planning", "discussion recap", "lecture materials enclosed",
        "verify your password now", "urgent transfer money", "suspended account verify now",
        "immediately provide password", "claim gift card", "wire funds immediately",
    ]
    pd.DataFrame({
        "Email Text": inputs,
        "Email Type": ["Safe Email"] * 6 + ["Phishing Email"] * 6,
    }).to_csv(path, index=False)

    results = train(path, tmp_path / "models", tmp_path / "reports")
    assert results["unique_emails_after_cleaning"] == 12
    assert (tmp_path / "models" / "baseline.joblib").is_file()
    assert (tmp_path / "reports" / "confusion_matrix.png").is_file()
    loaded = json.loads((tmp_path / "reports" / "metrics.json").read_text())
    assert "f1_phishing" in loaded


def test_load_combined_merges_and_dedups(tmp_path):
    def write(name, texts, types):
        path = tmp_path / name
        pd.DataFrame({"Email Text": texts, "Email Type": types}).to_csv(path, index=False)
        return path

    first = write("a.csv",
                  ["safe a", "safe b", "safe c", "phish a", "phish b", "phish c"],
                  ["Safe"] * 3 + ["Phishing Email"] * 3)
    # "safe a" is a duplicate across files; the rest are new.
    second = write("b.csv",
                   ["safe a", "safe d", "safe e", "phish d", "phish e", "phish f"],
                   ["Safe"] * 3 + ["Phishing Email"] * 3)

    combined = load_combined([first, second])
    assert len(combined) == 11  # 12 rows minus the one duplicate text
    assert combined["text"].is_unique
