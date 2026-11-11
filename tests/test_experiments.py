import pandas as pd

from scripts.experiment_within_dataset import run


def test_within_dataset_runs(tmp_path):
    rows = {
        "Email Text": [
            "class meeting tomorrow", "project notes attached", "course schedule here",
            "weekly planning call", "office hours today", "lecture slides enclosed",
            "verify your password now", "urgent wire transfer", "account suspended verify",
            "claim your gift card", "confirm your identity now", "reset password immediately",
        ],
        "Email Type": ["Safe Email"] * 6 + ["Phishing Email"] * 6,
    }
    pd.DataFrame(rows).to_csv(tmp_path / "Mini.csv", index=False)

    results = run(tmp_path, ["Mini"], seed=0)
    assert set(results) == {"Mini"}
    assert "roc_auc" in results["Mini"]
    assert 0.0 <= results["Mini"]["accuracy"] <= 1.0
