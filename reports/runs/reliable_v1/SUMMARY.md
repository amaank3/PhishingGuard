# Measured local experiment

Selected model: **linear_svm**. Calibration selected: **True**.

Model selection used internal validation and a held-out development source. External stress-test labels were excluded from model selection. Final mixed-source test emails were excluded from fitting and calibration.

| Same final test | Accuracy | Positive recall | Legitimate FPR | Brier |
|---|---:|---:|---:|---:|
| Baseline, same split | 0.9875 | 0.9862 | 0.0111 | 0.0140 |
| Selected model | 0.9922 | 0.9922 | 0.0078 | 0.0059 |

These are the new pipeline's matched comparisons, not comparisons against historical saved scores. Positive labels include spam and fraud as well as phishing.

## External evaluation

- zenodo_v3: 2000 emails; selected accuracy 0.9355, recall 0.9740, FPR 0.1030. Normalized overlap removed: 0.

The mixed-source test contains 1534 messages with heuristic masked-template matches in fitting data. On the remaining 15134 test messages, baseline accuracy is 0.9864 and selected accuracy is 0.9914. This filter does not establish semantic independence.

Risk bands remain provisional display thresholds (<0.35 Low, <0.75 Medium, otherwise High), not optimized operating points or guaranteed safety levels. Internal sigmoid calibration is not a guarantee of calibration on unfamiliar sources.

Raw email text is not reproduced in this report. Error counts and hashed record references are in results.json. Template/campaign dependence and the age of the corpora remain limitations.
