"""Draw one image that sums up how the model performs.

Reads the reports the training and experiment commands write, and saves a PNG
with three parts: the trained model on its own held-out emails, what adding LLM
emails to training changes, and how well the model carries over to a source it
has not seen.

    python -m scripts.plot_performance
"""

import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

SURFACE = "#fcfcfb"
INK = "#0b0b0b"
SECONDARY = "#52514e"
MUTED = "#898781"
GRID = "#e1e0d9"
AXIS = "#c3c2b7"
# One hue in two steps, for the two ends of each pair.
LIGHT = "#86b6ef"
DARK = "#184f95"

plt.rcParams["font.family"] = "sans-serif"
plt.rcParams["font.sans-serif"] = ["Helvetica Neue", "Helvetica", "Arial", "DejaVu Sans"]


def _load(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def _percent(value):
    return f"{100 * value:.1f}%"


def _pairs(ax, rows, light_name, dark_name):
    """Draw one row per item: a light dot and a dark dot on a shared accuracy scale.

    rows is a list of (label, note, light value or None, dark value), top row first.
    """
    for position, (label, note, light, dark) in enumerate(rows):
        y = len(rows) - 1 - position
        ax.text(-0.04, y + 0.13, label, transform=ax.get_yaxis_transform(), ha="right", va="center",
                fontsize=10.5, color=INK)
        ax.text(-0.04, y - 0.2, note, transform=ax.get_yaxis_transform(), ha="right", va="center",
                fontsize=8.5, color=MUTED)

        dark, light = 100 * dark, (None if light is None else 100 * light)
        if light is not None:
            ax.plot([light, dark], [y, y], color=AXIS, linewidth=2, solid_capstyle="round", zorder=1)
            ax.plot(light, y, "o", color=LIGHT, markersize=10, markeredgecolor=SURFACE, markeredgewidth=1.5, zorder=2)
        ax.plot(dark, y, "o", color=DARK, markersize=10, markeredgecolor=SURFACE, markeredgewidth=1.5, zorder=3)

        def value(x, side, bold, text=None):
            ax.annotate(text or f"{x:.1f}%", (x, y), xytext=(9 * side, 0), textcoords="offset points",
                        ha="left" if side > 0 else "right", va="center", fontsize=9.5,
                        color=INK if bold else SECONDARY, fontweight="bold" if bold else "normal")

        if light is None:
            value(dark, 1, True)
        elif abs(light - dark) < 0.5:
            value(dark, 1, True, f"{dark:.1f}% both")
        else:
            value(min(light, dark), -1, dark < light)
            value(max(light, dark), 1, dark > light)

    # The scale starts below the lowest value so a label left of a dot stays clear of the row names.
    ax.set_xlim(38, 110)
    ax.set_ylim(-0.6, len(rows) - 0.4)
    ticks = [40, 50, 60, 70, 80, 90, 100]
    ax.set_xticks(ticks, [f"{tick}%" for tick in ticks], fontsize=8.5, color=MUTED)
    ax.set_yticks([])
    ax.tick_params(axis="x", length=0, pad=6)
    for tick in ticks:
        ax.axvline(tick, color=GRID, linewidth=0.8, zorder=0)
    for side in ("left", "right", "top"):
        ax.spines[side].set_visible(False)
    ax.spines["bottom"].set_color(AXIS)
    ax.set_facecolor(SURFACE)

    handles = [
        Line2D([], [], marker="o", linestyle="", color=LIGHT, markersize=8, label=light_name),
        Line2D([], [], marker="o", linestyle="", color=DARK, markersize=8, label=dark_name),
    ]
    return handles


def draw(reports_dir="reports", output="reports/performance_summary.png"):
    reports_dir = Path(reports_dir)
    metrics = _load(reports_dir / "metrics.json")
    baseline = _load(reports_dir / "experiments" / "generalization.json")["results"]["baseline"]
    left_out = _load(reports_dir / "experiments" / "leave_one_out.json")
    within = _load(reports_dir / "experiments" / "within_dataset.json")

    fig = plt.figure(figsize=(12, 7.9), facecolor=SURFACE)

    # Heading
    files = [Path(name).name for name in metrics["source_file"].split(", ")]
    fig.text(0.04, 0.95, "How PhishingGuard performs", fontsize=18, fontweight="bold", color=INK)
    fig.text(0.04, 0.916, f"TF-IDF + logistic regression, trained on {metrics['train_rows']:,} emails",
             fontsize=10, color=SECONDARY)
    fig.text(0.04, 0.892, "Training files: " + ", ".join(files), fontsize=8.5, color=MUTED)

    # The trained model on its own held-out emails
    fig.text(0.04, 0.85, f"On its own {metrics['test_rows']:,} held-out test emails, never used for training",
             fontsize=11.5, fontweight="bold", color=INK)
    tiles = [
        ("Accuracy", metrics["accuracy"]),
        ("Precision", metrics["precision_phishing"]),
        ("Recall", metrics["recall_phishing"]),
        ("F1", metrics["f1_phishing"]),
    ]
    for index, (label, value) in enumerate(tiles):
        x = 0.04 + 0.125 * index
        fig.text(x, 0.81, label, fontsize=9.5, color=SECONDARY)
        fig.text(x, 0.745, _percent(value), fontsize=25, fontweight="bold", color=INK)
    matrix = metrics["confusion_matrix"]
    counts = [
        ("spam or phishing caught", matrix["true_phish_pred_phish"]),
        ("spam or phishing missed", matrix["true_phish_pred_legit"]),
        ("legitimate emails passed", matrix["true_legit_pred_legit"]),
        ("false alarms", matrix["true_legit_pred_phish"]),
    ]
    for index, (label, count) in enumerate(counts):
        x = 0.58 + 0.2 * (index // 2)
        y = 0.795 - 0.045 * (index % 2)
        fig.text(x + 0.05, y, f"{count:,}", fontsize=13, fontweight="bold", color=INK, ha="right")
        fig.text(x + 0.057, y, label, fontsize=9.5, color=SECONDARY)
    fig.add_artist(Line2D([0.04, 0.96], [0.695, 0.695], color=GRID, linewidth=1))

    # What adding LLM emails to training changes
    corpus_only, mixed = baseline["corpus_only"], baseline["mixed"]
    rows = [
        ("Corpus test emails", "held out from the training corpus",
         corpus_only["corpus_test"]["accuracy"], mixed["corpus_test"]["accuracy"]),
        ("LLM-written emails", "ChatGPT and WormGPT, held-out half",
         corpus_only["llm_holdout"]["accuracy"], mixed["llm_holdout"]["accuracy"]),
    ]
    if "subhajournal" in mixed:
        rows.append(("subhajournal", "shares most of its emails with the corpus",
                     corpus_only["subhajournal"]["accuracy"], mixed["subhajournal"]["accuracy"]))
    fig.text(0.04, 0.64, "Adding LLM emails to training", fontsize=11.5, fontweight="bold", color=INK)
    fig.text(0.04, 0.607, "Accuracy on each test set", fontsize=9.5, color=SECONDARY)
    ax = fig.add_axes([0.215, 0.3, 0.25, 0.235])
    handles = _pairs(ax, rows, "trained on the corpus only", "trained on the corpus + LLM emails")
    fig.legend(handles=handles, loc="upper left", bbox_to_anchor=(0.03, 0.598), ncol=2, frameon=False,
               fontsize=9, labelcolor=SECONDARY, handletextpad=0.2, columnspacing=1.4)
    before, after = rows[1][2], rows[1][3]
    fig.text(0.04, 0.2, f"Accuracy on LLM-written emails goes from {100 * before:.0f}% to {100 * after:.0f}%.\n"
             "The corpus result stays the same.", fontsize=9.5, color=SECONDARY, linespacing=1.5, va="top")

    # A source the model has not seen
    order = sorted(left_out, key=lambda name: left_out[name]["accuracy"], reverse=True)
    rows = [
        (name, "both kinds of email" if name in within else "phishing only",
         within[name]["accuracy"] if name in within else None, left_out[name]["accuracy"])
        for name in order
    ]
    fig.text(0.535, 0.64, "A source the model has not seen", fontsize=11.5, fontweight="bold", color=INK)
    fig.text(0.535, 0.607, "Accuracy on each of the six sources in the corpus", fontsize=9.5, color=SECONDARY)
    ax = fig.add_axes([0.675, 0.115, 0.27, 0.42])
    handles = _pairs(ax, rows, "trained and tested on that source", "that source left out of training")
    fig.legend(handles=handles, loc="upper left", bbox_to_anchor=(0.525, 0.598), ncol=2, frameon=False,
               fontsize=9, labelcolor=SECONDARY, handletextpad=0.2, columnspacing=1.4)

    fig.text(0.04, 0.035, "From reports/metrics.json and reports/experiments/. "
             "For a phishing-only source, accuracy is the share of its phishing that was caught.",
             fontsize=8.5, color=MUTED)

    output = Path(output)
    output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output, dpi=160, facecolor=SURFACE)
    plt.close(fig)
    return output


def main():
    parser = argparse.ArgumentParser(description="Draw a one-image summary of how the model performs")
    parser.add_argument("--reports-dir", default="reports")
    parser.add_argument("--output", default="reports/performance_summary.png")
    args = parser.parse_args()
    print(f"Saved {draw(args.reports_dir, args.output)}")


if __name__ == "__main__":
    main()
