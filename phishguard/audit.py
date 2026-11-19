"""Overlap diagnostics without downloading links contained in email content."""
import re
from collections import Counter

from phishguard.text import fingerprint, normalized_text


def signatures(text):
    text = str(text)
    variants = {fingerprint(text), fingerprint(re.sub(r"^Subject:\s*", "", text, flags=re.IGNORECASE))}
    lines = text.splitlines()
    if len(lines) > 1:
        body = "\n".join(lines[1:]).strip()
        if len(normalized_text(body)) >= 80:
            variants.add(fingerprint(body))
    return variants


def overlap_mask(candidate, reference):
    seen = set()
    for text in reference:
        seen.update(signatures(text))
    return candidate.map(lambda text: bool(signatures(text) & seen))


def overlap_report(candidate, reference):
    exact = candidate.isin(set(reference))
    normalized = overlap_mask(candidate, reference)
    return {"candidate_rows": len(candidate), "exact_matches": int(exact.sum()),
            "normalized_or_body_matches": int(normalized.sum()),
            "policy": "Full Unicode-normalized alphanumeric hashes plus subject-stripped bodies >=80 characters; near-duplicate templates not excluded."}


def template_signature(text):
    text = str(text).casefold()
    text = re.sub(r"https?://\S+|[\w.+-]+@[\w.-]+|\d+", " TOKEN ", text)
    return fingerprint(text)


def template_report(texts):
    counts = Counter(map(template_signature, texts))
    return {"template_like_groups": sum(v > 1 for v in counts.values()),
            "rows_in_template_like_groups": sum(v for v in counts.values() if v > 1),
            "method": "Heuristic masking of URLs, email addresses and numbers; not exhaustive near-duplicate detection."}
