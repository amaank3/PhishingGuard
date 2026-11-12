import pandas as pd

from scripts.experiment_models import MODELS, run


def test_model_comparison_runs(tmp_path):
    rows = {
        "Email Text": [
            "class meeting tomorrow", "project notes attached", "course schedule here",
            "weekly planning call", "office hours today", "lecture slides enclosed",
            "verify your password now", "urgent wire transfer", "account suspended verify",
            "claim your gift card", "confirm your identity now", "reset password immediately",
        ],
        "Email Type": ["Safe Email"] * 6 + ["Phishing Email"] * 6,
    }
    path = tmp_path / "emails.csv"
    pd.DataFrame(rows).to_csv(path, index=False)

    report = run([path], list(MODELS))
    assert set(report["results"]) == set(MODELS)
    for scores in report["results"].values():
        assert 0.0 <= scores["accuracy"] <= 1.0
        assert "roc_auc" in scores  # also exercises the SVM decision_function path
