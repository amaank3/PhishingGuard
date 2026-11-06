import json

import pandas as pd

from phishguard.train import train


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
