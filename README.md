# PhishingGuard

A phishing email detector built on TF-IDF and logistic regression, with a focus
on how well it holds up on email it was not trained on.

Datasets (not committed, download steps below):

- [naserabdullahalam/phishing-email-dataset](https://www.kaggle.com/datasets/naserabdullahalam/phishing-email-dataset) — the training corpus
- [subhajournal/phishingemails](https://www.kaggle.com/datasets/subhajournal/phishingemails) — a separate human-email dataset, used as an
  independent test set
- [francescogreco97/human-llm-generated-phishing-legitimate-emails](https://www.kaggle.com/datasets/francescogreco97/human-llm-generated-phishing-legitimate-emails) — LLM-written
  emails, used as a second independent test set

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

The email data is not stored in this repository. Fetch the training corpus from Kaggle with:

```bash
uv run phishguard-download
```

This saves the [Phishing Email Dataset](https://www.kaggle.com/datasets/naserabdullahalam/phishing-email-dataset) into `data/`: about 260 MB in seven CSV files. No Kaggle account is needed, and files that are already there are skipped.

| File | Contents |
|---|---|
| `phishing_email.csv` | All six sources combined (about 82,500 emails), used for training |
| `CEAS_08.csv`, `Enron.csv`, `Ling.csv`, `Nazario.csv`, `Nigerian_Fraud.csv`, `SpamAssasin.csv` | One source each, used by the leave-one-out comparison further down |

To fetch a single file, add `--file`, for example `uv run phishguard-download --file CEAS_08.csv`.

### The two independent test sets

The generalization checks further down, and the recommended training command in step 4, use two more Kaggle datasets. Download them with the [Kaggle command-line tool](https://www.kaggle.com/docs/api), which needs a Kaggle account and an API token:

```bash
kaggle datasets download -d subhajournal/phishingemails -p data/subhajournal/ --unzip
kaggle datasets download -d francescogreco97/human-llm-generated-phishing-legitimate-emails -p data/ --unzip
uv run python -m scripts.prep_llm_dataset        # writes data/llm_external.csv
```

Keep subhajournal in its own folder. Its file is named `Phishing_Email.csv`, and macOS and Windows treat that as the same name as the training corpus `phishing_email.csv`. Unpacked straight into `data/`, it would overwrite the corpus.

The francescogreco97 download is the LLM-written set. It unpacks into `data/llm-generated/` and `data/human-generated/`, and `scripts.prep_llm_dataset` turns the LLM-written emails into `data/llm_external.csv`.

## 4. Train the model

```bash
uv run phishguard-train --data data/phishing_email.csv data/llm_external.csv
```

`--data` takes one or more CSVs and merges them before training. Training on the original corpus plus the LLM emails keeps the model from flagging normal LLM-written mail. Training on the corpus by itself still works (`--data data/phishing_email.csv`), but that model flags a lot of normal LLM-written mail as phishing. See [Cross-dataset generalization](#cross-dataset-generalization).

To train on a different CSV, pass its path to `--data`. The loader finds the text and label columns by name, for example `text_combined` + `label`, `Email Text` + `Email Type`, or `subject` + `body` + `label`. If your CSV uses other names, pass them with `--text-column` and `--label-column`.

Training holds out 20% of the emails as a test set, prints the results, and writes four files:

| File | Contents |
|---|---|
| `models/baseline.joblib` | The trained model |
| `models/baseline.json` | A record of which files the model was trained on |
| `reports/metrics.json` | Accuracy, precision, recall, F1, ROC AUC, and confusion matrix counts |
| `reports/confusion_matrix.png` | The confusion matrix as a plot |

Each run overwrites the files in `reports/`, which are tracked in git. To keep them, write somewhere else with `--reports-dir`.

## 5. Analyze emails

Start the web app, which opens in your browser:

```bash
uv run streamlit run phishguard/app.py
```

The app has two tabs:

- **Analyze an email** scores a subject and message you paste in. It shows the verdict (Phishing or Legitimate), a Low, Medium, or High risk band, and the signals behind the result.
- **Explore a dataset** runs the model over any CSV in `data/`. It shows how many emails were true positives, false negatives, false positives, and true negatives, how the risk bands line up with the true labels, and a list of the emails that you can filter and open one at a time.

The explorer matches each email to the training data by its exact text. When you explore a file the model was trained on, it separates the held-out test emails from the training emails. Use the held-out results to judge the model, because it has already seen the correct answer for every training email. Emails it cannot match are shown as not in the training data. The same email in a different form does not match, and the app says so when nothing in a file matches.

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

# Cross-dataset generalization

The TF-IDF and logistic regression baseline scores very high on a held-out
split of its own training data, which makes it look better than it is. To get a
truer picture, the trained model is scored on a different set it never saw, made
up of LLM-generated phishing and legitimate emails (ChatGPT and WormGPT).

```bash
# 1. turn the LLM dataset into data/llm_external.csv
uv run python -m scripts.prep_llm_dataset

# 2. score the saved model on it, with training overlap removed
uv run python -m phishguard.evaluate --data data/llm_external.csv --train-data data/phishing_email.csv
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

## A conventional dataset transfers fine: subhajournal

To tell whether the drop is about LLM text or just about any new dataset, the
baseline is also scored on subhajournal, a separate human-email set we agreed on
at the start. A provenance check (`uv run python -m scripts.check_overlap --data
data/subhajournal/Phishing_Email.csv`) finds only 8 of its 17,521 emails also appear in the
training data, so it is effectively independent.

The baseline gets about 0.96 accuracy and 0.995 AUC on subhajournal, close to
its own test split. So the model transfers fine to conventional independent
email, and the collapse to 0.54 is specific to LLM-written mail, not new data in
general. Adding the LLM emails to training costs a little here (subhajournal
slips to about 0.94), a reasonable trade for fixing the LLM case.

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
external test from above (train on the naser corpus, test on subhajournal). Every
dataset is easy on its own terms, around 0.98 to 1.00, so the lower transfer
numbers are mostly distribution shift rather than hard data. Enron is the
clearest: 0.99 trained on itself, 0.84 when it has to transfer in from the other
sources.

# Data and Attribution

This repository contains no datasets. The commands above download three datasets from Kaggle. Each keeps its own license, and none is covered by this project's license.

| Dataset | Used for | License |
|---|---|---|
| [Phishing Email Dataset](https://www.kaggle.com/datasets/naserabdullahalam/phishing-email-dataset) by Naser Abdullah Alam | Training corpus | [CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/) |
| [Phishing Email Detection](https://www.kaggle.com/datasets/subhajournal/phishingemails) by Cyber Cop (subhajournal) | Independent test set | [LGPL 3.0](https://www.gnu.org/licenses/lgpl-3.0.html) |
| [Human-LLM generated phishing-legitimate emails](https://www.kaggle.com/datasets/francescogreco97/human-llm-generated-phishing-legitimate-emails) by Francesco Greco | Independent test set, and extra training data | [CC BY-NC-SA 4.0](https://creativecommons.org/licenses/by-nc-sa/4.0/) |

The Phishing Email Dataset combines emails from the Enron, Ling, CEAS, Nazario, Nigerian Fraud, and SpamAssassin collections. Its authors ask that work using it cite:

> Al-Subaiey, A., Al-Thani, M., Alam, N. A., Antora, K. F., Khandakar, A., & Zaman, S. A. U. (2024, May 19). Novel Interpretable and Robust Web-based AI Platform for Phishing Email Detection. arXiv. https://arxiv.org/abs/2405.11619

The Human-LLM dataset was published with this paper:

> Greco, F., Desolda, G., Esposito, A., & Carelli, A. (2024). David versus Goliath: Can Machine Learning Detect LLM-Generated Text? A Case Study in the Detection of Phishing Emails. ITASEC 2024.

The Human-LLM dataset is licensed for non-commercial use only. `reports/external/error_analysis.json` quotes the first 200 characters of five emails from it.

If you train on a different dataset, check its terms and credit it here as well.

# License

The PhishingGuard code is licensed under the [Apache License 2.0](LICENSE). See [NOTICE](NOTICE) for the copyright and data attribution notices.
