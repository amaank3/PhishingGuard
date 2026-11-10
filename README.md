# PhishingGuard

We are planning to explore these data sets:

-- https://www.kaggle.com/datasets/naserabdullahalam/phishing-email-dataset
-- https://www.kaggle.com/datasets/subhajournal/phishingemails

# Project Proposal

-- https://textdata.org/submissions/6ac91745a8567d79c2f6f90d

# Project Pitch

-- https://textdata.org/submissions/6aab5524a8567d79c2f64e51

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
