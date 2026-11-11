# PhishingGuard

We are planning to explore these data sets:

-- https://www.kaggle.com/datasets/naserabdullahalam/phishing-email-dataset
-- https://www.kaggle.com/datasets/subhajournal/phishingemails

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
```

This saves the [Phishing Email Dataset](https://www.kaggle.com/datasets/naserabdullahalam/phishing-email-dataset) into `data/`: about 260 MB in seven CSV files. No Kaggle account is needed, and files that are already there are skipped.

| File | Contents |
|---|---|
| `phishing_email.csv` | All six sources combined (about 82,500 emails) |
| `CEAS_08.csv`, `Enron.csv`, `Ling.csv`, `Nazario.csv`, `Nigerian_Fraud.csv`, `SpamAssasin.csv` | One source each |

To fetch a single file, add `--file`, for example `uv run phishguard-download --file CEAS_08.csv`.

To train on a different CSV, pass its path to `--data` in the next step. The loader finds the text and label columns by name, for example `text_combined` + `label`, `Email Text` + `Email Type`, or `subject` + `body` + `label`. If your CSV uses other names, pass them with `--text-column` and `--label-column`.

## 4. Train the model

```bash
uv run phishguard-train --data data/phishing_email.csv
```

Training holds out 20% of the emails as a test set, prints the results, and writes four files:

| File | Contents |
|---|---|
| `models/baseline.joblib` | The trained model |
| `models/baseline.json` | A record of which file the model was trained on |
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

When you explore the file the model was trained on, the app separates the held-out test emails from the training emails. Use the held-out results to judge the model, because it has already seen the correct answer for every training email. For any other file the app cannot tell which emails the model saw in training, and it says so.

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

# Data and Attribution

This repository contains no email data. The download command fetches the [Phishing Email Dataset](https://www.kaggle.com/datasets/naserabdullahalam/phishing-email-dataset), published on Kaggle by Naser Abdullah Alam under the [CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/) license. It combines emails from the Enron, Ling, CEAS, Nazario, Nigerian Fraud, and SpamAssassin collections.

The dataset authors ask that work using it cite:

> Al-Subaiey, A., Al-Thani, M., Alam, N. A., Antora, K. F., Khandakar, A., & Zaman, S. A. U. (2024, May 19). Novel Interpretable and Robust Web-based AI Platform for Phishing Email Detection. arXiv. https://arxiv.org/abs/2405.11619

The dataset keeps its own license and is not covered by this project's license. If you train on a different dataset, check its terms and credit it here as well.

# License

The PhishingGuard code is licensed under the [Apache License 2.0](LICENSE). See [NOTICE](NOTICE) for the copyright and data attribution notices.
