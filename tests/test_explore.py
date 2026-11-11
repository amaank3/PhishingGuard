import joblib
import numpy as np
import pandas as pd
import pytest

from phishguard.explore import outcome_summary, risk_summary, score_dataset, score_emails, training_info
from phishguard.train import train


class FixedModel:
    def __init__(self, probabilities):
        self.probabilities = np.array(probabilities)

    def predict_proba(self, texts):
        return np.column_stack([1 - self.probabilities, self.probabilities])


def test_outcomes_and_rates():
    emails = pd.DataFrame({"text": list("abcdef"), "label": [1, 1, 1, 0, 0, 0]})
    scored = score_emails(FixedModel([0.9, 0.6, 0.2, 0.8, 0.4, 0.1]), emails)

    assert list(scored["outcome"]) == ["TP", "TP", "FN", "FP", "TN", "TN"]
    assert list(scored["classification"]) == ["Phishing", "Phishing", "Legitimate", "Phishing", "Legitimate", "Legitimate"]
    assert list(scored["risk"]) == ["High", "Medium", "Low", "High", "Medium", "Low"]
    assert set(scored["split"]) == {"Unknown"}

    summary = outcome_summary(scored)
    assert summary["counts"] == {"TP": 2, "FN": 1, "FP": 1, "TN": 2}
    assert summary["rates"]["TP"] == pytest.approx(2 / 3)
    assert summary["rates"]["FN"] == pytest.approx(1 / 3)
    assert summary["rates"]["FP"] == pytest.approx(1 / 3)
    assert summary["rates"]["TN"] == pytest.approx(2 / 3)
    assert summary["precision"] == pytest.approx(2 / 3)
    assert summary["f1"] == pytest.approx(2 / 3)

    bands = risk_summary(scored).set_index("Risk band")
    assert list(bands["Emails"]) == [2, 2, 2]
    assert list(bands["Actually spam"]) == [1, 1, 1]


def test_rates_without_legitimate_emails():
    emails = pd.DataFrame({"text": ["a", "b"], "label": [1, 1]})
    summary = outcome_summary(score_emails(FixedModel([0.9, 0.1]), emails))

    assert summary["rates"]["TP"] == 0.5
    assert summary["rates"]["FP"] is None
    assert summary["rates"]["TN"] is None


def write_emails(path, legitimate, spam, start=0):
    texts = [f"meeting notes for class number {n}" for n in range(start, start + legitimate)]
    texts += [f"verify your password now account {n}" for n in range(start, start + spam)]
    pd.DataFrame({"text": texts, "label": [0] * legitimate + [1] * spam}).to_csv(path, index=False)


def train_on(tmp_path):
    data = tmp_path / "emails.csv"
    write_emails(data, 20, 20)
    results = train(data, tmp_path / "models", tmp_path / "reports")
    model_path = tmp_path / "models" / "baseline.joblib"
    # Safe to unpickle: this test trained and saved the model itself a moment ago.
    return joblib.load(model_path), training_info(model_path), data, results


def test_held_out_emails_match_the_training_report(tmp_path):
    model, info, data, results = train_on(tmp_path)

    scored = score_dataset(model, data, info)
    held_out = scored[scored["split"] == "Test"]

    assert len(held_out) == results["test_rows"]
    assert (scored["split"] == "Train").sum() == results["train_rows"]
    counts = outcome_summary(held_out)["counts"]
    assert counts["TN"] == results["confusion_matrix"]["true_legit_pred_legit"]
    assert counts["FP"] == results["confusion_matrix"]["true_legit_pred_phish"]
    assert counts["FN"] == results["confusion_matrix"]["true_phish_pred_legit"]
    assert counts["TP"] == results["confusion_matrix"]["true_phish_pred_phish"]


def test_emails_the_model_never_saw_have_no_known_split(tmp_path):
    model, info, _, _ = train_on(tmp_path)

    spam_only = tmp_path / "spam_only.csv"
    write_emails(spam_only, 0, 5, start=100)
    scored = score_dataset(model, spam_only, info)

    assert len(scored) == 5
    assert set(scored["split"]) == {"Unknown"}
    assert set(scored["outcome"]) <= {"TP", "FN"}


def test_training_emails_are_recognised_in_another_file(tmp_path):
    model, info, _, _ = train_on(tmp_path)

    # Three emails copied from the training file, two the model has never seen.
    other = tmp_path / "other.csv"
    write_emails(other, 0, 5, start=17)
    scored = score_dataset(model, other, info)

    assert (scored["split"] == "Unknown").sum() == 2
    assert (scored["split"] != "Unknown").sum() == 3


def test_training_on_two_files_marks_the_emails_of_both(tmp_path):
    first, second = tmp_path / "first.csv", tmp_path / "second.csv"
    write_emails(first, 12, 12)
    write_emails(second, 8, 8, start=50)
    results = train([first, second], tmp_path / "models", tmp_path / "reports")
    model_path = tmp_path / "models" / "baseline.joblib"
    # Safe to unpickle: this test trained and saved the model itself a moment ago.
    model, info = joblib.load(model_path), training_info(model_path)

    scored = pd.concat([score_dataset(model, first, info), score_dataset(model, second, info)])

    assert (scored["split"] == "Test").sum() == results["test_rows"]
    assert (scored["split"] == "Train").sum() == results["train_rows"]
    counts = outcome_summary(scored[scored["split"] == "Test"])["counts"]
    assert counts["TP"] == results["confusion_matrix"]["true_phish_pred_phish"]
    assert counts["TN"] == results["confusion_matrix"]["true_legit_pred_legit"]


def test_training_record_with_a_single_source_file_still_works(tmp_path):
    model, info, data, results = train_on(tmp_path)
    # Models trained before several files were accepted recorded one "source_file".
    old_record = {key: value for key, value in info.items() if key != "source_files"}
    old_record["source_file"] = info["source_files"][0]

    scored = score_dataset(model, data, old_record)

    assert (scored["split"] == "Test").sum() == results["test_rows"]


def test_changed_training_file_has_no_known_split(tmp_path):
    model, info, data, _ = train_on(tmp_path)

    write_emails(data, 25, 25)
    scored = score_dataset(model, data, info)

    assert set(scored["split"]) == {"Unknown"}
