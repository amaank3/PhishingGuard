"""Leakage-audited model selection, calibration, and final local evaluation.

Selection uses internal validation and a held-out development source only.
External datasets are read only after selection and calibration decisions.
"""
import argparse
import json
from datetime import datetime, timezone
from pathlib import Path
from time import perf_counter

import joblib
import pandas as pd
import sklearn
from sklearn.calibration import CalibratedClassifierCV
from sklearn.frozen import FrozenEstimator

from phishguard.audit import overlap_mask, overlap_report, template_report
from phishguard.data import clean_emails, load_emails, split_emails
from phishguard.evaluation import evaluate_model, save_report
from phishguard.features import make_robust_model
from phishguard.text import file_digest, fingerprint
from phishguard.train import RECOMMENDED_DATA, load_combined
from scripts.experiment_models import MODELS

BUILDERS = {
    **MODELS,
    "word_char": lambda: make_robust_model(include_signals=False),
    "word_signals": lambda: make_robust_model(include_char=False),
    "robust": make_robust_model,
}


def measure(model, frame, name):
    return evaluate_model(model, frame["text"], frame["label"], frame, 0, name)[0]


def partition(emails, seed):
    train, test = split_emails(emails, seed=seed)
    fit, reserve = split_emails(train, test_size=0.25, seed=seed)
    validation, calibration = split_emails(reserve, test_size=0.5, seed=seed)
    sets = [set(f["text"].map(fingerprint)) for f in [fit, validation, calibration, test]]
    if any(a & b for i, a in enumerate(sets) for b in sets[i + 1:]):
        raise ValueError("Split leakage detected.")
    return fit, validation, calibration, test


def run(data_paths, output, model_names=None, seed=42, external=None, development_source="Enron", resume=False):
    output = Path(output)
    output.mkdir(parents=True, exist_ok=resume)
    emails = load_combined(data_paths)
    fit, validation, calibration, test = partition(emails, seed)
    development = fit[fit["sources"].str.split("|").map(lambda names: development_source in names)]
    selection_fit = fit[~fit.index.isin(development.index)]
    if development.empty:
        development = validation
    report = {
        "created_utc": datetime.now(timezone.utc).isoformat(), "seed": seed,
        "sklearn_version": sklearn.__version__,
        "source_sha256": {str(p): file_digest(p) for p in data_paths},
        "data_audit": emails.attrs, "sizes": {"fit": len(fit), "validation": len(validation),
          "calibration": len(calibration), "test": len(test), "development_source": len(development)},
        "split_method": "Normalized-content groups, stratified 60/10/10/20 fit/validation/calibration/test",
        "selection_policy": "Mean macro F1 of internal validation and development source, then lower validation FPR, then smaller model. External labels never used for selection.",
        "development_source": development_source, "candidates": {},
    }
    if resume and (output / "results.json").is_file():
        previous = json.loads((output / "results.json").read_text())
        if previous["source_sha256"] != report["source_sha256"] or previous["seed"] != seed:
            raise ValueError("Cannot resume: data or seed changed.")
        report["candidates"] = previous["candidates"]
    def write():
        (output / "results.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    for name in model_names or BUILDERS:
        if name in report["candidates"]:
            continue
        started = perf_counter()
        model = BUILDERS[name]().fit(selection_fit["text"], selection_fit["label"])
        val, dev = measure(model, validation, "internal_validation"), measure(model, development, "development_source")
        score = (val["macro_f1"] + dev["macro_f1"]) / 2
        import pickle
        report["candidates"][name] = {"validation": val, "development_source": dev,
            "selection_score": score, "fit_seconds": perf_counter() - started,
            "serialized_bytes": len(pickle.dumps(model)), "configuration": str(model)}
        print(name, "validation", val["accuracy"], "development", dev["accuracy"], flush=True)
        write()
    selected = max(report["candidates"], key=lambda n: (
        report["candidates"][n]["selection_score"],
        -report["candidates"][n]["validation"]["false_positive_rate"],
        -report["candidates"][n]["serialized_bytes"]))
    report["selected_model"] = selected
    final_fit = pd.concat([fit, validation]).sort_index()
    model = BUILDERS[selected]().fit(final_fit["text"], final_fit["label"])
    calibrated = CalibratedClassifierCV(FrozenEstimator(model), method="sigmoid", cv=2).fit(calibration["text"], calibration["label"])
    # Calibration is chosen using internal cross-validation on the calibration
    # partition, rather than comparing fitted calibration scores to themselves.
    ca, cb = split_emails(calibration, test_size=0.5, seed=seed)
    trial = CalibratedClassifierCV(FrozenEstimator(model), method="sigmoid", cv=2).fit(ca["text"], ca["label"])
    raw_check = measure(model, cb, "calibration_check_raw") if hasattr(model, "predict_proba") else None
    calibrated_check = measure(trial, cb, "calibration_check_sigmoid")
    use_calibration = raw_check is None or calibrated_check["brier_score"] < raw_check["brier_score"]
    deployed = calibrated if use_calibration else model
    report["calibration"] = {"method": "sigmoid on disjoint calibration partition",
        "raw_check": raw_check, "sigmoid_check": calibrated_check, "selected": use_calibration,
        "claim": "Calibration fit internally; performance on an unfamiliar distribution is not guaranteed."}
    report["final_test"] = measure(deployed, test, "untouched_mixed_source_test")
    baseline = BUILDERS["logistic_regression"]().fit(final_fit["text"], final_fit["label"])
    report["baseline_same_split"] = measure(baseline, test, "same_split_baseline")
    report["per_source_test"] = {str(name): measure(deployed, f, str(name)) for name, f in test.groupby("source")}
    report["external"] = {}
    for name, path in (external or {}).items():
        frame = load_emails(path, require_both_classes=False)
        overlap = overlap_report(frame["text"], emails["text"])
        frame = frame[~overlap_mask(frame["text"], emails["text"])].copy()
        report["external"][name] = {"source_sha256": file_digest(path), "overlap": overlap,
            "template_audit": template_report(frame["text"]),
            "baseline": measure(baseline, frame, name) if len(frame) else None,
            "selected": measure(deployed, frame, name) if len(frame) else None}
    predictions = deployed.predict(test["text"])
    errors = test.assign(prediction=predictions)
    report["error_analysis"] = {}
    for name, mask in {"false_positives": (errors.label == 0) & (errors.prediction == 1),
                       "false_negatives": (errors.label == 1) & (errors.prediction == 0)}.items():
        f = errors[mask]
        report["error_analysis"][name] = {"count": len(f), "source_counts": f.source.value_counts().to_dict(),
            "short_under_100_chars": int(f.text.str.len().lt(100).sum()),
            "long_over_10000_chars": int(f.text.str.len().gt(10000).sum()),
            "record_fingerprints": f.fingerprint.head(20).tolist()}
    joblib.dump(deployed, output / "selected.joblib")
    joblib.dump(baseline, output / "baseline.joblib")
    info = {"schema_version": 2, "source_files": [str(Path(p).resolve()) for p in data_paths],
            "source_sha256": {str(Path(p).resolve()): file_digest(p) for p in data_paths},
            "unique_emails": len(emails), "text_column": None, "label_column": None,
            "seed": seed, "selected_model": selected, "calibrated": use_calibration,
            "train_fingerprints": pd.concat([final_fit, calibration] if use_calibration else [final_fit])["text"].map(fingerprint).tolist(),
            "test_fingerprints": test["text"].map(fingerprint).tolist(),
            "selection_validation_fingerprints": validation["text"].map(fingerprint).tolist(),
            "calibration_fingerprints": calibration["text"].map(fingerprint).tolist(),
            "risk_thresholds": {"low_below": 0.35, "high_at_least": 0.75},
            "label_policy": "Positive labels include source-annotated phishing, fraud, or spam.",
            "report": str(output / "results.json")}
    (output / "selected.json").write_text(json.dumps(info, indent=2) + "\n")
    import numpy as np
    write()
    save_report(report["final_test"], np.array([[report["final_test"]["confusion_matrix"][k] for k in ["true_legit_pred_legit", "true_legit_pred_phish"]],
               [report["final_test"]["confusion_matrix"][k] for k in ["true_phish_pred_legit", "true_phish_pred_phish"]]]), output / "test")
    write()
    return report


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data", nargs="+", default=list(RECOMMENDED_DATA))
    p.add_argument("--output", required=True, help="New run directory; existing runs are never overwritten")
    p.add_argument("--models", nargs="+", choices=list(BUILDERS))
    p.add_argument("--external", nargs="*", default=[], metavar="NAME=PATH")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--resume", action="store_true", help="Resume candidate results from an interrupted run with identical data and seed")
    args = p.parse_args()
    report = run(args.data, args.output, args.models, args.seed, dict(x.split("=", 1) for x in args.external), resume=args.resume)
    print("Selected:", report["selected_model"], "test accuracy:", report["final_test"]["accuracy"])


if __name__ == "__main__":
    main()
