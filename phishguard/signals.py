import re

from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS


SIGNALS = (
    (r"\b(urgent|immediately|within 24 hours|final warning|act now)\b", "Urgency language"),
    (r"\b(verify (your )?(account|password)|confirm (your )?identity|reset (your )?password|enter your password)\b", "Credential request"),
    (r"\b(account.{0,35}(suspended|locked|disabled)|suspended account)\b", "Account warning"),
    (r"\b(gift card|wire transfer|send payment|bank details)\b", "Payment request"),
    (r"https?://\S+", "Contains a link"),
)


def text_indicators(message):
    found = []
    for pattern, label in SIGNALS:
        if re.search(pattern, message, flags=re.IGNORECASE):
            found.append(label)
    return found


def top_phishing_terms(model, message, limit=5):
    if hasattr(model, "calibrated_classifiers_"):
        model = model.calibrated_classifiers_[0].estimator
    if hasattr(model, "estimator") and not hasattr(model, "named_steps"):
        model = model.estimator
    if not hasattr(model, "named_steps"):
        return []
    vectorizer = model.named_steps.get("tfidf", model.named_steps.get("features"))
    if vectorizer is None:
        return []
    classifier = model.named_steps["classifier"]
    from scipy.sparse import csr_matrix
    features = csr_matrix(vectorizer.transform([message]))
    terms = vectorizer.get_feature_names_out()
    if not hasattr(classifier, "coef_"):
        return []
    weights = classifier.coef_[0]
    contributions = []

    for index, value in zip(features.indices, features.data):
        term = str(terms[index])
        if all(part in ENGLISH_STOP_WORDS for part in term.split()):
            continue
        contribution = float(value * weights[index])
        if contribution > 0:
            contributions.append((contribution, term))

    contributions.sort(reverse=True)
    return [term for _, term in contributions[:limit]]
