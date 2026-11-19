# PhishingGuard

## Reproducible workflow

The project includes normalized-content grouping, file-hash provenance, separate model-selection/calibration steps, and an external template stress test. See [dataset decisions](docs/DATASETS.md) and [experiment results](reports/runs/reliable_v1/SUMMARY.md) for measured results and limitations. The original baseline, experiments, and historical results remain available.

Run these commands from the repository root after installing `uv` (installation instructions below).

```bash
uv sync --python 3.12
uv run phishguard-download
uv run python -m scripts.prep_llm_dataset
uv run python -m scripts.download_research --dataset zenodo
uv run phishguard-train
uv run python -m scripts.audit_data --external subhajournal=data/subhajournal/Phishing_Email.csv zenodo_v3=data/zenodo_v3/Phishing_validation_emails_v3.csv
uv run python -m scripts.experiment_reliable --output reports/runs/my_run --external zenodo_v3=data/zenodo_v3/Phishing_validation_emails_v3.csv
uv run python -m scripts.report_reliable --run reports/runs/my_run --install
uv run pytest -q
uv run phishguard-predict --text "Urgent: verify your password now"
uv run streamlit run phishguard/app.py
```

Use a new run-directory name for each experiment; `--resume` explicitly continues an interrupted run after checking the source files and seed. The app and CLI prefer `models/selected.joblib` when installed; the baseline remains `models/baseline.joblib` and can be requested with `--model models/baseline.joblib`. Training the baseline alone does not replace an installed selected model. CLI `--file` accepts text or plain-text MIME content from `.eml`; HTML and attachments are not executed.

The selection workflow uses a stratified normalized-group 60/10/10/20 fit/validation/calibration/test partition. Candidate selection uses validation and Enron as a held-out **development** source. It compares LR, NB, linear SVM, word+character, word+signals, and the combined robust model. Word/character/signals comparisons are ablations within the robust family; the original baseline's vectorizer settings differ slightly, so not every contrast isolates a single parameter. The chosen configuration is refit on fit+validation, keeping calibration and final test data separate. A separate half-calibration check chooses whether to apply sigmoid calibration; final calibration uses the entire calibration partition. Zenodo labels never select models, features, calibration, or thresholds.

The original risk thresholds are preserved: Low <0.35, Medium 0.35–<0.75, High >=0.75; the binary cutoff is 0.5. These display bands are provisional and have no claimed optimal security operating point. A Medium band can occur on either side of the binary cutoff. Positive labels can mean spam, fraud, or phishing; the UI says **Suspicious**, and no score establishes that a message is safe. Model feature contributions are distinguished from handcrafted text indicators. For calibrated models, explanations describe the base classifier's features, not additive contributions to calibrated probability.

New baseline reports go to `reports/current/`, leaving `reports/metrics.json` and `reports/experiments/` intact. A reliable run stores configuration, source SHA-256s, seed, sklearn version, validation and final metrics, per-source scores, error fingerprints, and model metadata. Serialized models, raw data and large split manifests stay excluded from Git. `scripts.report_reliable` generates figures/tables from measured results and checks Zenodo template metadata alignment. Inference timing includes prediction and score generation, so it is a workflow measurement rather than a pure single-call microbenchmark.

For external evaluation with normalized overlap removal:

```bash
uv run python -m phishguard.evaluate --model models/selected.joblib --data data/zenodo_v3/Phishing_validation_emails_v3.csv --reports-dir reports/current/zenodo
uv run python -m scripts.experiment_generalization --output reports/current/generalization.json
uv run python -m scripts.experiment_leave_one_out --output reports/current/leave_one_out.json
```

When training metadata is available, external evaluation loads the recorded source files and removes normalized full-content/body matches. Without provenance it explicitly reports overlap as unverified. Prefix/template diagnostics remain important: full-content matches alone do not catch all truncated or paraphrased copies. The explorer verifies source-file SHA-256s and saved normalized split fingerprints for current models. Legacy records use their older reconstruction method; they do not provide the same content-integrity guarantee.


A phishing email detector built on TF-IDF and logistic regression, with a focus
on how well it holds up on email it was not trained on.

Datasets (not committed, download steps below):

- [naserabdullahalam/phishing-email-dataset](https://www.kaggle.com/datasets/naserabdullahalam/phishing-email-dataset) — the training corpus
- [subhajournal/phishingemails](https://www.kaggle.com/datasets/subhajournal/phishingemails) — a second human-email dataset, used as a
  test set
- [francescogreco97/human-llm-generated-phishing-legitimate-emails](https://www.kaggle.com/datasets/francescogreco97/human-llm-generated-phishing-legitimate-emails) — LLM-written
  emails, used as an independent test set and as extra training data

# Project Proposal

-- https://textdata.org/submissions/6ac91745a8567d79c2f6f90d

# Project Pitch

-- https://textdata.org/submissions/6aab5524a8567d79c2f64e51

# Getting Started

PhishingGuard trains a phishing email classifier (TF-IDF + logistic regression) and serves it through a small web app. The project uses [uv](https://docs.astral.sh/uv/) to manage Python and its dependencies. Run every command below from the project folder.

## 1. Install uv

On macOS or Linux:

```bash
curl -LsSf https://astral.sh/uv/install.sh | sh
```

For Windows and other options, see the [uv installation guide](https://docs.astral.sh/uv/getting-started/installation/).

## 2. Install the dependencies

```bash
uv sync
```

This creates a `.venv/` folder with the exact package versions recorded in `uv.lock`. The project needs Python 3.11 or newer; uv downloads one if you don't have it. You never need to activate the environment, because `uv run` uses it automatically.

## 3. Download the data

The email data is not stored in this repository. Fetch it from Kaggle with:

```bash
uv run phishguard-download
uv run python -m scripts.prep_llm_dataset     # writes data/llm/llm_external.csv
```

The first command downloads all three datasets, about 320 MB. No Kaggle account is needed, and files that are already there are skipped. Each dataset goes into its own folder under `data/`:

| Folder | Dataset | Files | Used for |
|---|---|---|---|
| `data/naser/` | naserabdullahalam/phishing-email-dataset | `phishing_email.csv`: all six sources combined, about 82,500 emails. One file per source: `CEAS_08.csv`, `Enron.csv`, `Ling.csv`, `Nazario.csv`, `Nigerian_Fraud.csv`, `SpamAssasin.csv` | Training, and the leave-one-out comparison |
| `data/subhajournal/` | subhajournal/phishingemails | `Phishing_Email.csv` | A second test set of human-written email |
| `data/llm/` | francescogreco97/human-llm-generated-phishing-legitimate-emails | `llm-generated/` and `human-generated/`, each with `phishing.csv` and `legit.csv` | A test set of LLM-written email, and extra training data |

The second command turns the LLM-written emails into `data/llm/llm_external.csv`, which the training and evaluation commands can read.

The separate folders matter. The training corpus `phishing_email.csv` and subhajournal's `Phishing_Email.csv` differ only by capital letters, and macOS and Windows treat those as the same file name. In one shared folder, one would overwrite the other.

To fetch one dataset, add `--dataset`, for example `uv run phishguard-download --dataset naser`. To fetch one file, add `--file`, for example `uv run phishguard-download --file CEAS_08.csv`.

If you downloaded the data before the folders were introduced, the files sit directly in `data/`. Move them into the folders above, or run the download command again.

## 4. Train the model

```bash
uv run phishguard-train
```

This trains on the subject and body of every email in the six source files in `data/naser/`, plus the LLM-written emails in `data/llm/llm_external.csv`. Links in the body are kept. The LLM emails keep the model from flagging normal LLM-written mail; see [Cross-dataset generalization](#cross-dataset-generalization).

The combined file `phishing_email.csv` is left out of training on purpose. Its text was cleaned before it was published: common words such as "the" and "your" and all punctuation are removed, and for most rows the sender, recipient and date are merged into the text. An email pasted into the app has had none of that done to it, so a model trained on the combined file reads pasted email less well.

To train on other data, pass one or more CSVs with `--data`, for example `--data data/naser/phishing_email.csv`. Several files are merged before training. The loader finds the text and label columns by name, for example `text_combined` + `label`, `Email Text` + `Email Type`, or `subject` + `body` + `label`. If your CSV uses other names, pass them with `--text-column` and `--label-column`.

Training holds out 20% of the emails as a test set, prints the results, and writes four files:

| File | Contents |
|---|---|
| `models/baseline.joblib` | The trained model |
| `models/baseline.json` | A record of which files the model was trained on |
| `reports/current/metrics.json` | Accuracy, precision, recall, F1, ROC AUC, and confusion matrix counts |
| `reports/current/confusion_matrix.png` | The confusion matrix as a plot |

Baseline retraining replaces `models/baseline.*` and `reports/current/metrics.json`; use `--models-dir` and `--reports-dir` for a separate baseline run. Historical root reports are preserved.

## 5. Analyze emails

Start the web app, which opens in your browser:

```bash
uv run streamlit run phishguard/app.py
```

The app has two tabs:

- **Analyze an email** scores a subject and message you paste in. It shows the verdict (Phishing or Legitimate), a Low, Medium, or High risk band, and the signals behind the result.
- **Explore a dataset** runs the model over any CSV in the `data/` folders. It shows how many emails were true positives, false negatives, false positives, and true negatives, how the risk bands line up with the true labels, and a list of the emails that you can filter and open one at a time.

The explorer matches each email to the training data by its exact text. When you explore a file the model was trained on, it separates the held-out test emails from the training emails. Use the held-out results to judge the model, because it has already seen the correct answer for every training email. Emails it cannot match are listed as having no exact match in the training data. The same email in a different layout does not match, and the app says so.

Or analyze an email from the command line:

```bash
uv run phishguard-predict --text "Urgent: verify your password now"
uv run phishguard-predict --file path/to/email.txt
```

Both need the model from step 4.

## Running the tests

```bash
uv run pytest
```

## Changing dependencies

```bash
uv add <package>          # add a package the program needs
uv add --dev <package>    # add a development-only package
uv remove <package>       # remove a package
uv lock --upgrade         # move to the newest allowed versions
```

These commands update `pyproject.toml` and `uv.lock`. Commit both files together so everyone gets the same versions.

# Results at a glance

![How PhishingGuard performs](reports/performance_summary.png)

`uv run python -m scripts.plot_performance` redraws this image from the files in `reports/`. The sections below explain each part. The top row represents the historical saved model, not a newly trained model. The lower-left panel comes from the generalization experiment, which trains on the combined file `phishing_email.csv`.

# Cross-dataset generalization

The TF-IDF and logistic regression baseline scores very high on a held-out
split of its own training data, which makes it look better than it is. To get a
truer picture, a model trained on the corpus alone is scored on a different set
it never saw, made up of LLM-generated phishing and legitimate emails (ChatGPT
and WormGPT).

The experiments in this section were run on the combined file
`phishing_email.csv`, which is what the model was trained on before step 4 moved
to subject and body. The model from step 4 has also already learned from the LLM
emails. To reproduce the numbers below, retrain on the combined file alone
first, and rerun step 4 afterwards to put the recommended model back:

```bash
# 1. train on the combined file alone
uv run phishguard-train --data data/naser/phishing_email.csv

# 2. score that model on the LLM emails, with training overlap removed
uv run python -m phishguard.evaluate --data data/llm/llm_external.csv --train-data data/naser/phishing_email.csv
```

Accuracy falls from about 0.99 on the in-distribution split to about 0.54 on the
LLM emails, almost all of it from marking legitimate LLM-written emails as
phishing. Error analysis (`uv run python -m scripts.error_analysis`) shows the false
positives come from everyday polite wording like "dear", "best", "kindly" and
"please click" that happened to line up with phishing in the training data.

Two fixes were tested with `scripts/experiment_generalization.py`. Mixing about
1,000 LLM emails into training raises LLM accuracy from 0.54 to 0.96 (AUC 0.70
to 0.99) and leaves the original numbers alone, so that is the one that works. A
model with extra word, character and signal features
(`phishguard.features.make_robust_model`) does a little better on the original
data but does not close the gap by itself. For this task the training data
matters more than the features.

## A second human-email dataset: subhajournal

To tell whether the drop is about LLM text or just about any new dataset, the
baseline is also scored on subhajournal, a separate human-email set we agreed on
at the start. A provenance check (`uv run python -m scripts.check_overlap --data
data/subhajournal/Phishing_Email.csv`) finds only 8 of its 17,521 emails also
appear in the training data as exact text.

That figure understates the overlap. The same check also compares the emails on
letters and digits only, ignoring spacing, capitals and punctuation. On that
comparison 15,692 of the 17,521 emails (90%) match an email in the Enron,
SpamAssasin or Ling source files, which are all part of the training corpus. So
subhajournal is mostly the corpus's own emails in a different layout, and it is
not an independent test.

The baseline gets about 0.96 accuracy and 0.995 AUC on subhajournal, close to
its own test split, which is what shared emails would produce. Adding the LLM
emails to training costs a little here (subhajournal slips to about 0.94). The
leave-one-out results below are the better guide to how the model does on
human-written email it has not seen.

## Leave-one-out across the source datasets

The training set is built from six separate sources.
`scripts/experiment_leave_one_out.py` trains on five of them and tests on the
sixth, rotating through each one, to see how well the model carries over to a
source it has not seen.

| Held-out source | Accuracy | Phishing recall | ROC-AUC |
|---|---|---|---|
| Nigerian_Fraud | 0.99 | 0.99 | n/a (phishing only) |
| Ling | 0.96 | 0.91 | 0.99 |
| CEAS_08 | 0.92 | 0.94 | 0.97 |
| SpamAssasin | 0.92 | 0.96 | 0.99 |
| Enron | 0.84 | 0.87 | 0.93 |
| Nazario | 0.62 | 0.62 | n/a (phishing only) |

The model carries over well in some cases and poorly in others. It misses about
38% of Nazario phishing it never trained on and drops to 0.84 accuracy on Enron,
so how well it does depends a lot on how close the new source is to what it
trained on.

## In-distribution check: 80/20 within each source

Leave-one-out mixes two things: how hard a source is on its own, and how
different it is from the others. To separate them, each dataset is also split
80/20 and the model is trained and tested on that same dataset
(`scripts/experiment_within_dataset.py`). Only datasets with both classes are
included; Nazario and Nigerian_Fraud are phishing only, so a classifier can't be
trained on them alone.

| Dataset | In-source 80/20 accuracy | Transfer accuracy (unseen) |
|---|---|---|
| CEAS_08 | 1.00 | 0.92 |
| Enron | 0.99 | 0.84 |
| Ling | 0.99 | 0.96 |
| SpamAssasin | 0.98 | 0.92 |
| subhajournal | 0.98 | 0.96 |

For the four bundle sources the transfer number is leave-one-out (train on the
other five sources). For subhajournal, which isn't part of the bundle, it's the
external test from above (train on the naser corpus, test on subhajournal), and
most of its emails are in that corpus. Every dataset is easy on its own terms,
around 0.98 to 1.00, so the lower transfer numbers are mostly distribution shift
rather than hard data. Enron is the clearest: 0.99 trained on itself, 0.84 when
it has to transfer in from the other sources.

# Comparing classifiers

The proposal said we would compare more than one classification approach.
`scripts/experiment_models.py` trains three classifiers on the same TF-IDF
features and the same 80/20 split, so the classifier is the only thing that
changes.

| Model | Accuracy | Precision | Recall | F1 | ROC-AUC |
|---|---|---|---|---|---|
| Linear SVM | 0.994 | 0.993 | 0.996 | 0.994 | 1.000 |
| Logistic regression | 0.990 | 0.989 | 0.991 | 0.990 | 0.999 |
| Naive Bayes | 0.965 | 0.984 | 0.949 | 0.966 | 0.997 |

All three do well on in-distribution email. The linear SVM is slightly ahead of
logistic regression and naive Bayes trails on recall. Logistic regression remained
the historical shipped model because the app needed a probability for every email.
The Low, Medium and High risk bands are probability thresholds, and the verdict
comes from the same score. A linear SVM returns a decision score rather than a
probability, so using it would mean calibrating it first for a gap of about half
a point, which the original implementation did not attempt. The new selection workflow explicitly evaluates calibration and may select a calibrated SVM.

# Data and Attribution

This repository contains no datasets. The download command fetches three datasets from Kaggle. Each keeps its own license, and none is covered by this project's license.

| Dataset | Used for | License |
|---|---|---|
| [Phishing Email Dataset](https://www.kaggle.com/datasets/naserabdullahalam/phishing-email-dataset) by Naser Abdullah Alam | Training corpus | [CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/) |
| [Phishing Email Detection](https://www.kaggle.com/datasets/subhajournal/phishingemails) by Cyber Cop (subhajournal) | Second test set | [LGPL 3.0](https://www.gnu.org/licenses/lgpl-3.0.html) |
| [Human-LLM generated phishing-legitimate emails](https://www.kaggle.com/datasets/francescogreco97/human-llm-generated-phishing-legitimate-emails) by Francesco Greco | Independent test set, and extra training data | [CC BY-NC-SA 4.0](https://creativecommons.org/licenses/by-nc-sa/4.0/) |

The Phishing Email Dataset combines emails from the Enron, Ling, CEAS, Nazario, Nigerian Fraud, and SpamAssassin collections. Its authors ask that work using it cite:

> Al-Subaiey, A., Al-Thani, M., Alam, N. A., Antora, K. F., Khandakar, A., & Zaman, S. A. U. (2024, May 19). Novel Interpretable and Robust Web-based AI Platform for Phishing Email Detection. arXiv. https://arxiv.org/abs/2405.11619

The Human-LLM dataset was published with this paper:

> Greco, F., Desolda, G., Esposito, A., & Carelli, A. (2024). David versus Goliath: Can Machine Learning Detect LLM-Generated Text? A Case Study in the Detection of Phishing Emails. ITASEC 2024.

The Human-LLM dataset is licensed for non-commercial use only. `reports/external/error_analysis.json` quotes the first 200 characters of five emails from it.

If you train on a different dataset, check its terms and credit it here as well.

# License

The PhishingGuard code is licensed under the [Apache License 2.0](LICENSE). See [NOTICE](NOTICE) for the copyright and data attribution notices.
