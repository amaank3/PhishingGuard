import json

import pandas as pd
import pytest

from phishguard.train import RECOMMENDED_DATA, load_combined, train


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


def write_source_file(path, subjects, label):
    """A file laid out like the six source files of the naser corpus."""
    pd.DataFrame({
        "sender": [f"Sender Name <sender{n}@example.test>" for n in range(len(subjects))],
        "receiver": "reader@example.test",
        "date": "Tue, 05 Aug 2008 16:31:02 -0700",
        "subject": subjects,
        "body": [f"body of {subject} with a link http://example.test/{n}" for n, subject in enumerate(subjects)],
        "label": label,
        "urls": 1,
    }).to_csv(path, index=False)
    return path


def test_load_combined_accepts_a_phishing_only_file_beside_a_mixed_one(tmp_path):
    # Nazario and Nigerian_Fraud hold phishing only; they are usable once merged with the rest.
    phishing_only = write_source_file(tmp_path / "phishing_only.csv", ["verify a", "verify b", "verify c"], 1)
    legitimate = write_source_file(tmp_path / "legitimate.csv", ["notes a", "notes b", "notes c"], 0)

    combined = load_combined([phishing_only, legitimate])

    assert sorted(combined["label"].value_counts().to_dict().items()) == [(0, 3), (1, 3)]


def test_load_combined_still_needs_both_kinds_of_email_overall(tmp_path):
    first = write_source_file(tmp_path / "first.csv", ["verify a", "verify b", "verify c"], 1)
    second = write_source_file(tmp_path / "second.csv", ["verify d", "verify e", "verify f"], 1)

    with pytest.raises(ValueError):
        load_combined([first, second])
    with pytest.raises(ValueError):
        load_combined(first)


def test_source_files_are_read_as_subject_and_body_only(tmp_path):
    path = write_source_file(tmp_path / "source.csv", ["verify a", "verify b", "verify c"], 1)

    text = load_combined([path, write_source_file(tmp_path / "other.csv", ["notes a", "notes b", "notes c"], 0)])["text"]

    assert text.str.contains("http://example.test/", regex=False).all()  # links are kept
    assert not text.str.contains("sender|reader@example.test|Aug 2008").any()


def test_recommended_training_data_is_the_source_files_plus_the_llm_emails():
    names = [path.rsplit("/", 1)[-1] for path in RECOMMENDED_DATA]

    assert "phishing_email.csv" not in names  # the combined file is pre-cleaned and carries sender and date
    assert {"CEAS_08.csv", "Enron.csv", "Ling.csv", "Nazario.csv", "Nigerian_Fraud.csv", "SpamAssasin.csv"} <= set(names)
    assert "llm_external.csv" in names

def test_conflicting_email_stays_excluded_across_files(tmp_path):
    first = tmp_path / "first.csv"
    second = tmp_path / "second.csv"
    pd.DataFrame({
        "text": ["Budget update", "BUDGET UPDATE!", "!!!", "unlabeled"],
        "label": ["safe", "phishing", "safe", "unknown"],
    }).to_csv(first, index=False)
    controls = ["safe a", "safe b", "safe c", "phish a", "phish b", "phish c"]
    pd.DataFrame({
        "text": ["budget update", *controls, "SAFE A!"],
        "label": [0, 0, 0, 0, 1, 1, 1, 0],
    }).to_csv(second, index=False)

    for paths in ([first, second], [second, first]):
        merged = load_combined(paths)
        assert set(merged["text"]) == set(controls)
        assert merged.attrs["audit"]["conflicting_groups"] == 1
        assert merged.attrs["audit"]["conflicting_rows"] == 3
        assert merged.attrs["audit"]["normalized_duplicate_rows"] == 1

        audits = {entry["source"]: entry for entry in merged.attrs["source_audits"]}
        assert audits[str(first)]["conflicting_rows"] == 2
        assert audits[str(first)]["empty_normalized_rows"] == 1
        assert audits[str(first)]["unrecognized_labels"] == {"unknown": 1}
        assert audits[str(second)]["normalized_duplicate_rows"] == 1