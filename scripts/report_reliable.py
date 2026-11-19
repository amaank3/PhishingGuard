"""Generate local tables and figures from a completed measured experiment."""
import argparse
import json
from pathlib import Path
import shutil

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

from phishguard.audit import overlap_mask, template_signature
from phishguard.data import load_emails
from phishguard.evaluation import evaluate_model
from phishguard.text import file_digest
from phishguard.train import load_combined


def generate(directory, install=False):
    directory = Path(directory)
    r = json.loads((directory / "results.json").read_text())
    model = joblib.load(directory / "selected.joblib")
    table = []
    for name, candidate in r["candidates"].items():
        for split in ["validation", "development_source"]:
            m = candidate[split]
            table.append({"model": name, "evaluation": split,
                          **{k: m[k] for k in ["accuracy", "precision_phishing", "recall_phishing", "f1_phishing", "false_positive_rate", "brier_score"]}})
    pd.DataFrame(table).to_csv(directory / "comparison.csv", index=False)
    fig, axes = plt.subplots(1, 2, figsize=(12, 4), layout="constrained")
    names = list(r["candidates"])
    axes[0].barh(names, [r["candidates"][n]["development_source"]["accuracy"] for n in names], color="#184f95")
    axes[0].set(xlim=(0, 1), xlabel="Accuracy", title="Development source (used for selection)")
    for label, metrics in [("Baseline, same split", r["baseline_same_split"]), ("Selected, final test", r["final_test"])]:
        bins = metrics["calibration_bins"]
        if bins:
            axes[1].plot([b["mean_score"] for b in bins], [b["positive_fraction"] for b in bins], "o-", label=label)
    axes[1].plot([0, 1], [0, 1], "--", color="gray")
    axes[1].set(xlim=(0, 1), ylim=(0, 1), xlabel="Mean model score", ylabel="Observed positive fraction", title="Final mixed-source test: reliability")
    axes[1].legend(fontsize=8)
    fig.savefig(directory / "comparison.png", dpi=160)
    plt.close(fig)
    from scripts.experiment_reliable import partition
    source = load_combined(list(r["source_sha256"]))
    fit, validation, calibration, test = partition(source, r["seed"])
    train_template_signatures = set(pd.concat([fit, validation]).text.map(template_signature))
    template_overlap = int(test.text.map(template_signature).isin(train_template_signatures).sum())
    (directory / "template_split_audit.json").write_text(json.dumps({
        "test_rows": len(test), "test_rows_with_masked_template_match_in_fit": template_overlap,
        "note": "Heuristic diagnostic only; normalized-content groups prevent formatting duplicates, not all related templates/campaigns."}, indent=2) + "\n")
    novel = test[~test.text.map(template_signature).isin(train_template_signatures)]
    baseline_model = joblib.load(directory / "baseline.joblib")
    novel_metrics = {name: evaluate_model(candidate, novel.text, novel.label, novel, 0,
                    "held-out test without heuristic masked-template matches")[0] if len(novel) else None
                    for name, candidate in [("baseline", baseline_model), ("selected", model)]}
    (directory / "template_novel_test.json").write_text(json.dumps(novel_metrics, indent=2) + "\n")
    from collections import Counter
    from phishguard.signals import top_phishing_terms, text_indicators
    predictions = model.predict(test.text)
    error_signals = {}
    for name, mask in {"false_positives": (test.label == 0) & (predictions == 1),
                       "false_negatives": (test.label == 1) & (predictions == 0)}.items():
        texts = test.loc[mask, "text"]
        error_signals[name] = {
            "indicator_counts": dict(Counter(signal for text in texts for signal in text_indicators(text))),
            "base_model_positive_feature_counts": dict(Counter(term for text in texts for term in top_phishing_terms(model, text)).most_common(15)),
            "note": "Descriptive feature counts; do not establish causal failure explanations."}
    (directory / "error_signals.json").write_text(json.dumps(error_signals, indent=2) + "\n")
    novel_comparison = (f"baseline accuracy {novel_metrics['baseline']['accuracy']:.4f}, selected accuracy {novel_metrics['selected']['accuracy']:.4f}"
                        if len(novel) else "no examples remain; no score is reported")
    rows = []
    for label, key in [("Baseline, same split", "baseline_same_split"), ("Selected model", "final_test")]:
        m = r[key]
        rows.append(f"| {label} | {m['accuracy']:.4f} | {m['recall_phishing']:.4f} | {m['false_positive_rate']:.4f} | {m['brier_score']:.4f} |")
    text = ["# Measured local experiment", "", f"Selected model: **{r['selected_model']}**. Calibration selected: **{r['calibration']['selected']}**.", "",
            "Model selection used internal validation and a held-out development source. External stress-test labels were excluded from model selection. Final mixed-source test emails were excluded from fitting and calibration.", "",
            "| Same final test | Accuracy | Positive recall | Legitimate FPR | Brier |", "|---|---:|---:|---:|---:|", *rows, "",
            "These are the new pipeline's matched comparisons, not comparisons against historical saved scores. Positive labels include spam and fraud as well as phishing.", "", "## External evaluation", ""]
    for name, result in r["external"].items():
        m = result["selected"]
        if m is None:
            text.append(f"- {name}: no non-overlapping messages remain; no score reported.")
            continue
        text.append(f"- {name}: {m['test_rows']} emails; selected accuracy {m['accuracy']:.4f}, recall {m['recall_phishing']:.4f}, FPR {m['false_positive_rate']:.4f}. Normalized overlap removed: {result['overlap']['normalized_or_body_matches']}.")
    text += ["", f"The mixed-source test contains {template_overlap} messages with heuristic masked-template matches in fitting data. On the remaining {len(novel)} test messages, {novel_comparison}. This filter does not establish semantic independence."]
    text += ["", "Risk bands remain provisional display thresholds (<0.35 Low, <0.75 Medium, otherwise High), not optimized operating points or guaranteed safety levels. Internal sigmoid calibration is not a guarantee of calibration on unfamiliar sources.", "",
             "Raw email text is not reproduced in this report. Error counts and hashed record references are in results.json. Template/campaign dependence and the age of the corpora remain limitations."]
    (directory / "SUMMARY.md").write_text("\n".join(text) + "\n")
    zenodo = Path("data/zenodo_v3/Phishing_validation_emails_v3.csv")
    if "zenodo_v3" in r["external"] and zenodo.is_file():
        raw = pd.read_csv(zenodo)
        meta = pd.read_csv(zenodo.with_name("phishing_v3_metadata.csv"))
        if len(raw) != len(meta) or not (raw["Email Type"] == meta["email_type"]).all():
            raise ValueError("Zenodo companion metadata row alignment failed.")
        emails = load_emails(zenodo, require_both_classes=False)
        if len(emails) != len(raw):
            raise ValueError("Zenodo rows changed during cleaning; template alignment needs explicit mapping.")
        reference = load_combined(list(r["source_sha256"]))
        kept = ~overlap_mask(emails.text, reference.text)
        pred = model.predict(emails.text)
        slices = meta.assign(correct=pred == emails.label.to_numpy(), retained=kept.to_numpy())
        template = slices[slices.retained].groupby("template_id").agg(rows=("correct", "size"), accuracy=("correct", "mean"))
        category = slices[slices.retained].groupby("source_category").agg(rows=("correct", "size"), accuracy=("correct", "mean"))
        template.to_csv(directory / "zenodo_templates.csv")
        category.to_csv(directory / "zenodo_source_categories.csv")
    if install:
        target = Path("models")
        target.mkdir(exist_ok=True)
        shutil.copy2(directory / "selected.joblib", target / "selected.joblib")
        info = json.loads((directory / "selected.json").read_text())
        info["model_sha256"] = file_digest(target / "selected.joblib")
        (target / "selected.json").write_text(json.dumps(info, indent=2) + "\n")
    return directory / "SUMMARY.md"


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--run", required=True)
    p.add_argument("--install", action="store_true", help="Use this trusted local run's model in the app/CLI")
    args = p.parse_args()
    print(generate(args.run, args.install))


if __name__ == "__main__":
    main()
