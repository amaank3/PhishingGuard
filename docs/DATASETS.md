# Dataset decisions

This project predicts a **source-defined suspicious-email label**, not a verified universal phishing label. Historic corpora include generic spam and fraud. `original_label` is preserved; `label=1` maps the source's spam/phishing/fraud annotation to the positive class. A source lacking fine-grained annotations cannot support phishing-only performance claims. Sender and URL metadata are not silently inferred or fetched.

## Existing sources

The six Naser collection sources plus Greco's generated emails remain the recommended training data. Existing README/NOTICE attribution and CC BY-SA 4.0 / CC BY-NC-SA 4.0 restrictions remain applicable. Greco's internal numeric labels describe human/generated origin; the preparer derives legitimate/phishing labels from the filename. The prepared file now retains the source group. The combined Naser file remains available for historical experiments, rather than recommended app training.

Subhajournal remains **rejected as an independent test**: the original project's 120-character prefix comparison found roughly 90% overlap. Full-content matching finds fewer matches because truncation and reformatting change the remaining text. The audit reports both methods; neither a low full-content match count nor a new filename establishes independence. Its original license claim is retained, not interpreted as permission to relicense upstream emails.

## New candidates

| Candidate | Provenance / labels / fields | License and decision |
|---|---|---|
| [Phishing validation emails v3](https://zenodo.org/records/23954793), Miltchev, Rangelov, Genchev | 2,000 English email-body texts, 1,000 per class; 95% generated from 52 templates and 100 real email/SMS examples. Includes record/template metadata. | CC BY 4.0, verified through the version-pinned publisher API. **Accepted for external stress testing only**, excluded from training, calibration and model selection. Not 2,000 independently authored real-world emails. |
| [SpaPhish v5](https://data.mendeley.com/datasets/hz2d6gz7pc/5), Bustio-Martinez and coauthors | Publisher describes 1,395 Spanish emails, 664 legitimate / 731 phishing, subject/body and 47 fields; anonymized inbox communications, expert annotations. | Publisher states CC BY 4.0. **Suitable for a separate out-of-language evaluation**, not English training. Download APIs returned HTTP 401/502 during this run, so no measurements or measured overlap are claimed. Manual version-5 CSV download is supported; retain source metadata. |
| [TREC 2005–2007](https://trec.nist.gov/data/spam.html), NIST / Waterloo | Historical spam/ham labels; not phishing labels. TREC 2005 uses Enron legitimate messages, already represented here. | **Excluded**: source overlap and task mismatch; NIST says 2006/2007 are no longer distributed due to PII concerns. No third-party mirror used to bypass withdrawal. |

No additional English training source passed these checks. Adding more rows would not by itself improve the research design. The accepted new data adds a distinct evaluation setting instead.

## Loading and provenance

`load_emails` accepts comma- or semicolon-separated CSVs, recognizes common text/subject/body/label columns, rejects explicit nonexistent column names, and preserves subject, body, original label, source, source row index, language when provided, and a full normalized-content SHA-256 fingerprint. Unknown language remains unknown; the known SpaPhish directory is marked Spanish. Raw source record identifiers are retained as CSV row indices when no standardized identifier is supplied; they are not invented message IDs.

Cleaning records invalid labels, unusable rows, normalized duplicates and conflicting-label groups. Conflicting groups are excluded before retaining one representative. `sources` records cross-file membership. Normalization uses Unicode NFKC, case folding and alphanumerics; it can merge punctuation-only differences and is a heuristic, not semantic identity. Source files remain unchanged.

Splitting groups equivalent normalized content before stratifying and fits vectorizers on fitting data only. Body-only matching additionally flags subject-layout differences for external evaluation. A separate 120-character prefix audit investigates truncated near-duplicates; URL/address/number masking investigates template-like repetitions. These are diagnostics, not exhaustive semantic near-duplicate clustering. Related campaigns/templates can still cross partitions: random-split scores may remain optimistic.

Zenodo template IDs are preserved in the downloaded companion file. No templates from that dataset enter fitting, so evaluation is disjoint from its templates by construction. Template-level scores and real/generated slices can be generated with `scripts.report_reliable`. Correlated template examples should not be interpreted as independent trials or used to compute naive confidence intervals.

SpaPhish CSVs are semicolon-separated. Save the official CSV under `data/spaphish/`, then use `--external 'spaphish=data/spaphish/Spaphish dataset - DiB.csv'`. The text model ignores persuasion annotations and technical columns so target-related annotations cannot leak into its features.

Raw datasets and serialized model files stay excluded from Git. Reports contain aggregate errors and hashed record identifiers rather than newly copied private email excerpts. Existing historical excerpts and their attribution are preserved.
