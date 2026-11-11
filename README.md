# PhishingGuard

A phishing email detector built on TF-IDF and logistic regression, with a focus
on how well it holds up on email it was not trained on.

Datasets (not committed, download steps below):

- naserabdullahalam/phishing-email-dataset — the training corpus
- subhajournal/phishingemails — a separate human-email dataset, used as an
  independent test set
- francescogreco97/human-llm-generated-phishing-legitimate-emails — LLM-written
  emails, used as a second independent test set

# Project Proposal

-- https://textdata.org/submissions/6ac91745a8567d79c2f6f90d

# Project Pitch

-- https://textdata.org/submissions/6aab5524a8567d79c2f64e51

# Setup and training

```bash
pip install -r requirements.txt

# Datasets are not committed. Download them into data/ with the Kaggle CLI.
kaggle datasets download -d naserabdullahalam/phishing-email-dataset -p data/ --unzip
kaggle datasets download -d subhajournal/phishingemails -p data/ --unzip
kaggle datasets download -d francescogreco97/human-llm-generated-phishing-legitimate-emails -p data/ --unzip
python -m scripts.prep_llm_dataset        # writes data/llm_external.csv

# Train on the original corpus plus the LLM emails. Training on both keeps the
# model from flagging normal LLM-written mail. --data takes one or more CSVs.
python -m phishguard.train --data data/phishing_email.csv data/llm_external.csv

# Check a single email from the command line, or start the web app.
python -m phishguard.predict --text "Verify your password now at http://example.test"
streamlit run phishguard/app.py
```

The first download (naserabdullahalam) is itself a merge of six older phishing
corpora. It unpacks into the combined `phishing_email.csv` used for training and
the six individual source files (`CEAS_08.csv`, `Enron.csv`, `Ling.csv`,
`Nazario.csv`, `Nigerian_Fraud.csv`, `SpamAssasin.csv`) used by the leave-one-out
comparison further down. The second download (francescogreco97) is the
LLM-written set that `scripts.prep_llm_dataset` turns into `data/llm_external.csv`.

Training on the corpus by itself still works (`--data data/phishing_email.csv`),
but that model flags a lot of normal LLM-written mail as phishing. See below.

# Cross-dataset generalization

The TF-IDF and logistic regression baseline scores very high on a held-out
split of its own training data, which makes it look better than it is. To get a
truer picture, the trained model is scored on a different set it never saw, made
up of LLM-generated phishing and legitimate emails (ChatGPT and WormGPT).

```bash
# 1. turn the LLM dataset into data/llm_external.csv
python -m scripts.prep_llm_dataset

# 2. score the saved model on it, with training overlap removed
python -m phishguard.evaluate --data data/llm_external.csv --train-data data/phishing_email.csv
```

Accuracy falls from about 0.99 on the in-distribution split to about 0.54 on the
LLM emails, almost all of it from marking legitimate LLM-written emails as
phishing. Error analysis (`python -m scripts.error_analysis`) shows the false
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
at the start. A provenance check (`python -m scripts.check_overlap --data
data/Phishing_Email.csv`) finds only 8 of its 17,521 emails also appear in the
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
