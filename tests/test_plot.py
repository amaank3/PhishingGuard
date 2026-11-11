import json

from scripts.plot_performance import draw


def result(accuracy):
    return {"accuracy": accuracy, "precision_phishing": 0.9, "recall_phishing": 0.9, "f1_phishing": 0.9, "roc_auc": 0.9}


def test_summary_image_is_drawn_from_the_reports(tmp_path):
    experiments = tmp_path / "experiments"
    experiments.mkdir()
    (tmp_path / "metrics.json").write_text(json.dumps({
        "source_file": "data/naser/phishing_email.csv", "train_rows": 80, "test_rows": 20,
        "accuracy": 0.95, "precision_phishing": 0.9, "recall_phishing": 1.0, "f1_phishing": 0.947,
        "confusion_matrix": {
            "true_legit_pred_legit": 10, "true_legit_pred_phish": 1,
            "true_phish_pred_legit": 0, "true_phish_pred_phish": 9,
        },
    }))
    (experiments / "generalization.json").write_text(json.dumps({"results": {"baseline": {
        "corpus_only": {"llm_holdout": result(0.54), "corpus_test": result(0.99)},
        "mixed": {"llm_holdout": result(0.96), "corpus_test": result(0.99)},
    }}}))
    # Nazario is phishing only, so it has a leave-one-out result but no result of its own.
    (experiments / "leave_one_out.json").write_text(json.dumps({"Enron": result(0.84), "Nazario": result(0.62)}))
    (experiments / "within_dataset.json").write_text(json.dumps({"Enron": result(0.99)}))

    image = draw(tmp_path, tmp_path / "summary.png")

    assert image.is_file()
    assert image.read_bytes().startswith(b"\x89PNG")
