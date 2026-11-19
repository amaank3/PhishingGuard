import json
import subprocess
import sys

import joblib
import numpy as np
import pandas as pd
import pytest
from sklearn.svm import LinearSVC
from sklearn.pipeline import Pipeline

from phishguard.audit import overlap_mask, template_report
from phishguard.data import load_emails, split_emails
from phishguard.evaluation import evaluate_model
from phishguard.explore import score_dataset, training_info
from phishguard.inference import assess_email, combine_email
from phishguard.model import make_model
from phishguard.text import fingerprint
from phishguard.tfidf import make_vectorizer
from phishguard.train import load_combined, train


def fixture_file(path, count=30):
    pd.DataFrame({"subject": [f"Agenda {n}" for n in range(count)] + [f"Alert {n}" for n in range(count)],
                  "body": [f"Team meeting discussion report {n}" for n in range(count)] + [f"Urgent verify your password account {n}" for n in range(count)],
                  "label": [0] * count + [1] * count}).to_csv(path, index=False)
    return path


def test_shared_formatting_and_provenance(tmp_path):
    path = fixture_file(tmp_path / "source.csv")
    frame = load_emails(path)
    assert frame.iloc[0].text == combine_email("Agenda 0", "Team meeting discussion report 0")
    assert frame.iloc[0].source == "source"
    assert frame.iloc[0].original_label == "0"
    assert frame.fingerprint.is_unique
    with pytest.raises(ValueError, match="Text column"):
        load_emails(path, text_column="typo")


def test_normalized_conflicts_and_duplicates_across_sources(tmp_path):
    first = fixture_file(tmp_path / "first.csv")
    frame = pd.read_csv(first)
    frame["body"] = frame.body.str.upper() + "!!!"
    frame.loc[0, "label"] = 1
    second = tmp_path / "second.csv"
    frame.to_csv(second, index=False)
    merged = load_combined([first, second])
    assert len(merged) == 59
    assert merged.fingerprint.is_unique
    assert "first|second" in set(merged.sources)
    assert merged.attrs["audit"]["conflicting_groups"] == 1


def test_group_split_cannot_leak_formatting_variants():
    frame = pd.DataFrame({"text": [f"mail {n}" for n in range(40)] + ["MAIL 0!!!"], "label": [0] * 20 + [1] * 20 + [0]})
    a, b = split_emails(frame)
    assert not set(a.text.map(fingerprint)) & set(b.text.map(fingerprint))
    again, _ = split_emails(frame)
    assert list(a.index) == list(again.index)


def test_overlap_uses_body_and_normalization():
    body = "Please review the attached research meeting notes about the upcoming presentation. " * 3
    candidate = pd.Series([body.upper() + "!!!", "Entirely different email"])
    assert overlap_mask(candidate, pd.Series(["Subject: schedule\n\n" + body])).tolist() == [True, False]
    assert template_report(["Visit https://one.test/1", "Visit https://two.test/2"])["rows_in_template_like_groups"] == 2


def test_same_row_count_mutation_invalidates_manifest(tmp_path):
    path = fixture_file(tmp_path / "emails.csv")
    train(path, tmp_path / "models", tmp_path / "reports")
    model_path = tmp_path / "models/baseline.joblib"
    model = joblib.load(model_path)
    info = training_info(model_path)
    frame = pd.read_csv(path)
    frame.loc[0, "body"] = "Completely changed content"
    frame.to_csv(path, index=False)
    scored = score_dataset(model, path, info)
    assert set(scored.split) == {"Unknown"}


def test_single_class_and_svm_metrics():
    texts = ["meeting notes", "class schedule", "verify account", "urgent password"]
    labels = [0, 0, 1, 1]
    model = Pipeline([("tfidf", make_vectorizer()), ("classifier", LinearSVC())]).fit(texts, labels)
    frame = pd.DataFrame({"text": ["urgent account"], "label": [1]})
    report, matrix = evaluate_model(model, frame.text, frame.label, frame, 0, "single")
    assert report["roc_auc"] is None
    assert report["false_positive_rate"] is None
    assert report["brier_score"] is None
    assert matrix.shape == (2, 2)
    json.dumps(report, allow_nan=False)


def test_empty_and_oversized_prediction():
    with pytest.raises(ValueError, match="Enter"):
        assess_email(None, "  ")
    with pytest.raises(ValueError, match="limit"):
        assess_email(None, "x" * 200001)


def test_cli_round_trip(tmp_path):
    path = fixture_file(tmp_path / "emails.csv")
    train(path, tmp_path / "models", tmp_path / "reports")
    result = subprocess.run([sys.executable, "-m", "phishguard.predict", "--model", str(tmp_path / "models/baseline.joblib"),
                             "--text", "Urgent verify your password"], capture_output=True, text=True, check=True)
    assert 0 <= json.loads(result.stdout)["probability"] <= 1


def test_reliable_workflow_and_disjoint_calibration(tmp_path):
    from scripts.experiment_reliable import run
    path = fixture_file(tmp_path / "emails.csv", 50)
    report = run([path], tmp_path / "run", ["logistic_regression"], development_source="absent")
    assert report["final_test"]["test_rows"] == 20
    info = json.loads((tmp_path / "run/selected.json").read_text())
    assert not set(info["train_fingerprints"]) & set(info["test_fingerprints"])
    assert report["selected_model"] == "logistic_regression"
    assert (tmp_path / "run/test/confusion_matrix.png").is_file()
    from scripts.report_reliable import generate
    assert generate(tmp_path / "run").is_file()
    assert json.loads((tmp_path / "run/template_novel_test.json").read_text())["selected"] is None


def test_streamlit_missing_model_smoke(tmp_path, monkeypatch):
    from streamlit.testing.v1 import AppTest
    from pathlib import Path
    original = Path.is_file
    monkeypatch.setattr(Path, "is_file", lambda self: False if self.name in {"baseline.joblib", "selected.joblib"} else original(self))
    app = AppTest.from_file(str(Path("phishguard/app.py").resolve())).run(timeout=30)
    assert not app.exception
    assert len(app.error) == 1


def test_plain_eml_skips_html_and_attachments(tmp_path):
    from email.message import EmailMessage
    from phishguard.text import read_email_file
    message = EmailMessage()
    message["Subject"] = "Meeting"
    message.set_content("Agenda attached")
    message.add_alternative('<script>do_not_execute()</script>', subtype="html")
    message.add_attachment(b"do_not_execute", maintype="application", subtype="octet-stream", filename="test.bin")
    path = tmp_path / "message.eml"
    path.write_bytes(message.as_bytes())
    text = read_email_file(path)
    assert "Subject: Meeting" in text and "Agenda attached" in text
    assert "do_not_execute" not in text


def test_risk_boundaries_reject_nonfinite():
    from phishguard.risk import risk_label, classification_label
    assert risk_label(0.35) == "Medium"
    assert risk_label(0.75) == "High"
    assert classification_label(0.5) == "Phishing"
    for score in [float("nan"), float("inf"), -0.01, 1.01]:
        with pytest.raises(ValueError):
            risk_label(score)


def test_semicolon_spanish_input(tmp_path):
    path = tmp_path / "spanish.csv"
    pd.DataFrame({"subject": ["Reunión", "Urgente"], "body_text": ["Agenda de mañana", "Verifique su cuenta"], "Label": [0, 1]}).to_csv(path, sep=";", index=False)
    frame = load_emails(path, require_both_classes=False)
    assert len(frame) == 2 and "Reunión" in frame.iloc[0].text


def test_streamlit_analysis_smoke(tmp_path):
    from pathlib import Path
    from streamlit.testing.v1 import AppTest
    (tmp_path / "assets").mkdir()
    (tmp_path / "assets/styles.css").write_text(Path("assets/styles.css").read_text())
    (tmp_path / "models").mkdir()
    model = make_model().fit(["meeting notes", "course agenda", "urgent password", "wire transfer"], [0, 0, 1, 1])
    joblib.dump(model, tmp_path / "models/baseline.joblib")
    source = Path("phishguard/app.py").read_text().replace('ROOT = Path(__file__).resolve().parents[1]', f'ROOT = Path({str(tmp_path)!r})')
    app = AppTest.from_string(source).run(timeout=30)
    assert not app.exception
    app.text_input[0].set_value("Account notice")
    app.text_area[0].set_value("Urgent verify your password")
    app.button[0].click().run()
    assert not app.exception
    assert any("Analysis result" in element.value for element in app.markdown)


def test_model_identity_mismatch_rejected(tmp_path):
    from phishguard.artifacts import load_local_model
    path = tmp_path / "model.joblib"
    path.write_bytes(b"not-a-real-model")
    path.with_suffix(".json").write_text(json.dumps({"model_sha256": "incorrect"}))
    with pytest.raises(ValueError, match="differs"):
        load_local_model(path)
